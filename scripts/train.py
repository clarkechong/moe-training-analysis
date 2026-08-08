"""Run one MaxText training step config and record everything needed to trust the result.

    python scripts/train.py configs/qwen3-30b-a3b-mi300x.yml
    python scripts/train.py configs/qwen3-30b-a3b-h100.yml --steps 30 --profile

Launching MaxText is the easy part. What this wrapper is really for is landing a run
directory that still means something in six months: the config that produced it, the
pre-optimization HLO, the software stack, the hardware inventory, and a sampled clock and
power series so that a slow step can be told apart from a throttled one.

Stage 1 and Stage 2 of docs/plan.md, in other words. The frozen-artifact export and the
replay harness are separate scripts that consume this one's output.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
MAXTEXT_ENTRY = "maxtext.trainers.pre_train.train"


def _flags_module():
    """Load scripts/flags.py by path, so this works however train.py was invoked."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_mta_flags", REPO / "scripts" / "flags.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# MaxText logs exactly one of these per step. The absl prefix is captured because its
# timestamp is the only thing that ties a step to the sampled clock and power series; see
# stepping_window().
STEP_RE = re.compile(
    r"(?:I(?P<mmdd>\d{4})\s+(?P<clock>\d{2}:\d{2}:\d{2}\.\d+)\s+\d+\s+\S+\]\s+)?"
    r"completed step:\s*(?P<step>\d+),\s*seconds:\s*(?P<seconds>[\d.]+),"
    r"\s*TFLOP/s/device:\s*(?P<tflops>[\d.]+)"
    r"(?:,\s*Tokens/s/device:\s*(?P<tps>[\d.]+))?",
    re.IGNORECASE,
)

# Logged once, after the last step: the analytic FLOP count MaxText divides by step time to
# get the TFLOP/s it reports. Recorded because every MFU in this project needs its
# denominator *and* its numerator stated, and because that count excludes the one-hot
# dispatch work the module actually executes.
TFLOPS_RE = re.compile(
    r"Per train step:\s*\n\s*Total TFLOPs:\s*([\d.]+)\s*\n"
    r"(?:\s*split as\s*([\d.]+)%\s*learnable weight flops and\s*([\d.]+)%\s*attention flops)?",
    re.IGNORECASE,
)

# Peak bf16 matrix rates, and the clock each assumes.
#
# `bf16_datasheet` is the vendor number at a boost clock neither part holds under sustained
# matmul. `bf16_sustained` is the rate at the clock a sustained dense matmul settles to,
# where we have measured one. Neither is right for an arbitrary workload, which is why the
# useful figure is computed from the clock the run actually held: see `measured` in
# summarise(). The three can differ by enough to change a conclusion, so every MFU this
# script prints says which denominator it used.
ROOFLINE = {
    "rocm": {
        "name": "MI300X",
        "bf16_datasheet": 1307.4e12,
        "bf16_sustained": 990e12,
        "boost_mhz": 2100.0,
    },
    "cuda": {
        "name": "H100 SXM",
        "bf16_datasheet": 989.4e12,
        "bf16_sustained": None,
        "boost_mhz": 1980.0,
    },
}


# --------------------------------------------------------------------------- platform


def detect_platform() -> str:
    """Return 'rocm' or 'cuda' from what is actually on the machine."""
    if _which("rocm-smi") and _run(["rocm-smi", "--showid", "--csv"])[0] == 0:
        return "rocm"
    if _which("nvidia-smi") and _run(["nvidia-smi", "-L"])[0] == 0:
        return "cuda"
    raise SystemExit("neither rocm-smi nor nvidia-smi answered; cannot identify the platform")


def _which(binary: str) -> str | None:
    import shutil

    return shutil.which(binary)


def _run(cmd: list[str], timeout: int = 60) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as e:  # noqa: BLE001 - a missing tool must not abort the run
        return 127, f"<{type(e).__name__}: {e}>"


def _capture(label: str, cmd: list[str]) -> dict[str, Any]:
    code, out = _run(cmd)
    return {"command": " ".join(cmd), "returncode": code, "output": out.strip()}


# --------------------------------------------------------------------------- metadata


def software_metadata(maxtext: str) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "uname": platform.uname()._asdict(),
    }
    try:
        import jax
        import jaxlib

        meta["jax"] = jax.__version__
        meta["jaxlib"] = jaxlib.__version__
        meta["jax_backend"] = jax.default_backend()
        meta["jax_device_count"] = jax.device_count()
        meta["jax_devices"] = [str(d) for d in jax.devices()]
    except Exception as e:  # noqa: BLE001
        meta["jax_error"] = f"{type(e).__name__}: {e}"

    meta["pip_freeze"] = _run([sys.executable, "-m", "pip", "freeze"])[1].splitlines()
    meta["os_release"] = Path("/etc/os-release").read_text() if Path("/etc/os-release").exists() else None

    # The MaxText path comes from --maxtext rather than a hardcoded /workspace/maxtext, which
    # silently recorded nothing on any host that laid the tree out differently. Every H100 run
    # before this branch has no maxtext_commit for exactly that reason, so its MaxText version
    # survives only in the run directory's name.
    for name, path in (("maxtext", str(maxtext)), ("primus", "/workspace/Primus")):
        p = Path(path)
        if not (p / ".git").exists():
            meta[f"{name}_commit"] = None
            meta[f"{name}_path_checked"] = path
            continue
        meta[f"{name}_commit"] = _run(["git", "-C", path, "rev-parse", "HEAD"])[1].strip()
        meta[f"{name}_branch"] = _run(["git", "-C", path, "rev-parse", "--abbrev-ref", "HEAD"])[1].strip()
        meta[f"{name}_dirty"] = bool(_run(["git", "-C", path, "status", "--porcelain"])[1].strip())
    if meta.get("maxtext_commit") is None:
        print(f"  WARNING no git tree at {maxtext}; the MaxText version will not be recorded")
    return meta


def hardware_metadata(plat: str) -> dict[str, Any]:
    """Static inventory. Everything here is fixed for the duration of the run."""
    meta: dict[str, Any] = {"platform": plat}
    if plat == "rocm":
        meta["rocm_smi_showhw"] = _capture("hw", ["rocm-smi", "--showhw", "--csv"])
        # SPX/CPX and NPS1/NPS4 change both the visible device count and the memory
        # behaviour. A result without these recorded cannot be reproduced.
        meta["partition"] = _capture(
            "partition", ["rocm-smi", "--showcomputepartition", "--showmemorypartition", "--csv"]
        )
        meta["topology"] = _capture("topo", ["rocm-smi", "--showtopo"])
        meta["firmware"] = _capture("fw", ["rocm-smi", "--showfw", "--csv"])
        meta["vbios"] = _capture("vbios", ["rocm-smi", "--showvbios", "--csv"])
        meta["serials"] = _capture("serial", ["rocm-smi", "--showserial", "--csv"])
        meta["power_cap"] = _capture("powercap", ["rocm-smi", "--showmaxpower", "--csv"])
        meta["perf_level"] = _capture("perf", ["rocm-smi", "--showperflevel", "--csv"])
        meta["driver"] = _capture("driver", ["cat", "/sys/module/amdgpu/version"])
        meta["rocminfo"] = _capture("rocminfo", ["rocminfo"])
    else:
        meta["nvidia_smi_query"] = _capture(
            "query",
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,serial,pci.bus_id,vbios_version,driver_version,"
                "memory.total,persistence_mode,mig.mode.current,ecc.mode.current,"
                "clocks.max.sm,clocks.max.memory,power.limit,power.max_limit",
                "--format=csv",
            ],
        )
        meta["topology"] = _capture("topo", ["nvidia-smi", "topo", "-m"])
        meta["nvlink"] = _capture("nvlink", ["nvidia-smi", "nvlink", "-s"])
        meta["full_query"] = _capture("full", ["nvidia-smi", "-q"])

    meta["lscpu"] = _capture("lscpu", ["lscpu"])
    meta["numa"] = _capture("numa", ["numactl", "--hardware"])
    meta["kernel_cmdline"] = Path("/proc/cmdline").read_text().strip()
    meta["meminfo_total_kb"] = next(
        (l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal")),
        None,
    )
    return meta


class Sampler(threading.Thread):
    """Poll clock, power and temperature once a second for the life of the run.

    This is the cheapest insurance in the whole pipeline. MI300X settles well below its
    boost clock under sustained matmul and it is power-limited rather than thermally
    throttled when it does, so without a series here a slow kernel and a small power
    budget look identical after the fact.
    """

    def __init__(self, plat: str, interval: float = 1.0):
        super().__init__(daemon=True)
        self.plat = plat
        self.interval = interval
        self.samples: list[dict[str, Any]] = []
        # Not _stop: threading.Thread already has a _stop() method and shadowing it
        # breaks join().
        self._stop_evt = threading.Event()

    def _cmd(self) -> list[str]:
        if self.plat == "rocm":
            return ["rocm-smi", "--showgpuclocks", "--showpower", "--showtemp", "--csv"]
        return [
            "nvidia-smi",
            "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,"
            "temperature.memory,utilization.gpu,clocks_throttle_reasons.active",
            "--format=csv,noheader",
        ]

    def run(self) -> None:
        cmd = self._cmd()
        while not self._stop_evt.is_set():
            t = time.time()
            code, out = _run(cmd, timeout=10)
            self.samples.append({"t": t, "returncode": code, "raw": out.strip()})
            self._stop_evt.wait(self.interval)

    def stop(self) -> list[dict[str, Any]]:
        self._stop_evt.set()
        self.join(timeout=10)
        return self.samples


# nvidia-smi's clocks_event_reasons bitmask. The thermal and power-brake bits are the ones
# that turn a result into a hardware report rather than a measurement.
THROTTLE_BITS = {
    0x1: "GpuIdle",
    0x2: "ApplicationsClocksSetting",
    0x4: "SwPowerCap",
    0x8: "HwSlowdown",
    0x10: "SyncBoost",
    0x20: "SwThermalSlowdown",
    0x40: "HwThermalSlowdown",
    0x80: "HwPowerBrakeSlowdown",
}
SERIOUS_THROTTLE = ("HwSlowdown", "SwThermalSlowdown", "HwThermalSlowdown", "HwPowerBrakeSlowdown")


def _parse_sample_line(line: str, plat: str) -> dict[str, Any] | None:
    """One sampler line as a dict, or None for headers and blanks."""
    line = line.strip()
    if plat == "rocm":
        m = re.match(r"card(\d+),", line)
        if not m:
            return None
        c = re.search(r"\((\d+)Mhz\)", line)
        floats = re.findall(r"(\d+\.\d+)", line)
        # Column order on this build, verified against a raw sample:
        # `card0,47.0,44.0,1 (1783Mhz),180.0` -> junction temp, memory temp, sclk, power.
        # If a future rocm-smi appends another float this silently shifts, so re-check on
        # upgrade. rocm-smi exposes no throttle-reason field in this query.
        return {
            "index": int(m.group(1)),
            "sclk": float(c.group(1)) if c else None,
            "power": float(floats[-1]) if floats else None,
            "temp": float(floats[0]) if floats else None,
            "util": None,
            "throttle": None,
        }
    m = re.match(r"(\d+)\s*,", line)
    if not m:
        return None
    # index, clocks.sm, clocks.mem, power.draw, temperature.gpu, temperature.memory,
    # utilization.gpu, clocks_throttle_reasons.active
    parts = [x.strip() for x in line.split(",")]
    out: dict[str, Any] = {"index": int(m.group(1)), "sclk": None, "power": None,
                           "temp": None, "util": None, "throttle": None}
    with contextlib.suppress(ValueError, IndexError):
        out["sclk"] = float(parts[1].split()[0])
        out["power"] = float(parts[3].split()[0])
        out["temp"] = float(parts[4])
        out["util"] = float(parts[6].split()[0])
        out["throttle"] = int(parts[7], 16)
    return out


def _series(
    plat: str,
    samples: list[dict[str, Any]],
    since: float | None,
    until: float | None,
    devices: int | None,
) -> dict[int, list[dict[str, Any]]]:
    """Per-device (t, sclk, power) inside the window.

    `devices` matters as much as the window. Both `rocm-smi` and `nvidia-smi` report every
    card on the host regardless of the visibility mask, so a one-device run on an eight-card
    node has seven idle cards in every sample and the median lands on an idle one. The
    visible devices are always the first N, matching what --devices sets.
    """
    out: dict[int, list[dict[str, Any]]] = {}
    for s in samples:
        if since is not None and s["t"] < since:
            continue
        if until is not None and s["t"] > until:
            continue
        for line in s["raw"].splitlines():
            parsed = _parse_sample_line(line, plat)
            if parsed is None:
                continue
            if devices is not None and parsed["index"] >= devices:
                continue
            parsed["t"] = s["t"]
            out.setdefault(parsed["index"], []).append(parsed)
    return out


def _stats(xs: list[float]) -> dict[str, float] | None:
    if not xs:
        return None
    return {
        "min": min(xs),
        "median": statistics.median(xs),
        "mean": statistics.fmean(xs),
        "max": max(xs),
        "n": len(xs),
    }


def summarise_samples(
    plat: str,
    samples: list[dict[str, Any]],
    since: float | None = None,
    until: float | None = None,
    devices: int | None = None,
) -> dict[str, Any]:
    """Clock and power statistics, plus integrated energy, over a time window.

    The window is the whole point. Without one the statistics are dominated by the compile
    phase, during which the devices are idle: a run whose steps draw 740 W reports a median
    near 190 W over the whole series. With a *wrong* one they are worse than useless, which
    is why `until` exists — see `stepping_window`.
    """
    per_device = _series(plat, samples, since, until, devices)
    clocks = [s["sclk"] for v in per_device.values() for s in v if s["sclk"] is not None]
    powers = [s["power"] for v in per_device.values() for s in v if s["power"] is not None]
    return {
        "sclk_mhz": _stats(clocks),
        "power_w": _stats(powers),
        "energy_j": integrate_energy(per_device),
        "devices_seen": sorted(per_device),
        "per_device": per_device_summary(per_device),
        "stragglers": find_stragglers(per_device),
        "window": {"since": since, "until": until},
        "samples": len(samples),
    }


def per_device_summary(per_device: dict[int, list[dict[str, Any]]]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for dev, rows in sorted(per_device.items()):
        reasons: dict[str, int] = {}
        for r in rows:
            if r.get("throttle"):
                for bit, name in THROTTLE_BITS.items():
                    if r["throttle"] & bit:
                        reasons[name] = reasons.get(name, 0) + 1
        def med(key: str) -> float | None:
            xs = [r[key] for r in rows if r.get(key) is not None]
            return statistics.median(xs) if xs else None
        out[dev] = {
            "sclk_mhz_median": med("sclk"),
            "power_w_median": med("power"),
            "temp_c_median": med("temp"),
            "util_pct_median": med("util"),
            "throttle_reasons": reasons,
            "n": len(rows),
        }
    return out


def find_stragglers(per_device: dict[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Devices that were not keeping up with their peers, and why if the vendor will say.

    This is here because the omission was expensive. Every H100 8-GPU result this project
    recorded was gated by one card on `rocm-ccs-aus-d03-13` that thermally throttles to
    448 MHz at 90 C while its seven peers hold 1955-1972 MHz at 41-46 C. It runs the
    identical kernels roughly three times slower, so every collective waits on it and the
    other seven spin in RING_LL. The 4-device tier looked healthy only because it uses
    devices 0-3 and excludes the broken one. The evidence was in every `device_samples.json`
    from the first run onward, in a field nothing parsed.

    A collective is as fast as its slowest participant, so a per-device clock outlier
    invalidates the run rather than degrading it. Clock spread is the portable signal; the
    throttle bitmask is CUDA-only and says which fault it is.
    """
    summary = per_device_summary(per_device)
    clocks = {d: v["sclk_mhz_median"] for d, v in summary.items() if v["sclk_mhz_median"]}
    if len(clocks) < 2:
        return []
    peak = max(clocks.values())
    out = []
    for dev, v in summary.items():
        clk = v["sclk_mhz_median"]
        serious = [r for r in v["throttle_reasons"] if r in SERIOUS_THROTTLE]
        if (clk and clk < 0.7 * peak) or serious:
            out.append({
                "device": dev,
                "sclk_mhz_median": clk,
                "peer_max_mhz": peak,
                "fraction_of_peer_max": round(clk / peak, 3) if clk else None,
                "temp_c_median": v["temp_c_median"],
                "throttle_reasons": v["throttle_reasons"],
            })
    return out


def integrate_energy(per_device: dict[int, list[dict[str, Any]]]) -> float | None:
    """Joules over the window, summed across devices, trapezoidal on the sampled series.

    Energy is what a power comparison actually wants and a median watt figure cannot give
    it: two runs can hold the same median and differ in total draw because one of them took
    longer. Reported alongside tokens so the derived figure is tokens per joule.
    """
    total = 0.0
    got = False
    for v in per_device.values():
        pts = [(r["t"], r["power"]) for r in v if r.get("power") is not None]
        pts.sort()
        for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
            total += (p0 + p1) / 2.0 * (t1 - t0)
            got = True
    return total if got else None


# --------------------------------------------------------------------------- the run


def _log_epoch_utc(mmdd: str, clock: str, started: datetime) -> float | None:
    """absl's log prefix read as if it were UTC. The real offset is fixed by align_log_clock.

    The prefix carries no year, so it is taken from the run's start, with a guard for a run
    that crosses new year.
    """
    with contextlib.suppress(ValueError):
        hh, mm, ss = clock.split(":")
        whole = int(float(ss))
        micro = int(round((float(ss) - whole) * 1e6))
        for year in (started.year, started.year - 1, started.year + 1):
            naive = datetime(
                year, int(mmdd[:2]), int(mmdd[2:]), int(hh), int(mm), whole, micro,
                tzinfo=timezone.utc,
            )
            if abs(naive.timestamp() - started.timestamp()) < 86400 * 2:
                return naive.timestamp()
    return None


def align_log_clock(steps: list[dict[str, Any]], t0: float, wall: float) -> float | None:
    """Put MaxText's log timestamps onto the sampler's clock, and return the offset applied.

    absl logs wall time in the *container's* local zone, which is not this process's zone and
    is not recorded anywhere: an H100 run logging 14:14:55 finished at 18:14 UTC. Rather than
    guess a timezone, the offset is measured. The last step line is written a few seconds
    before the child exits, so `(t0 + wall) - last_log_time` is the offset plus a small
    teardown error, and rounding to the nearest quarter hour removes the error while
    recovering any real zone difference exactly.
    """
    ts = [s["t"] for s in steps if s.get("t") is not None]
    if not ts:
        return None
    offset = round(((t0 + wall) - max(ts)) / 900.0) * 900.0
    if abs(offset) > 26 * 3600:
        return None
    for s in steps:
        if s.get("t") is not None:
            s["t"] += offset
    return offset


def parse_steps(log: str, started: datetime | None = None) -> list[dict[str, Any]]:
    steps = []
    for m in STEP_RE.finditer(log):
        g = m.groupdict()
        t = None
        if started is not None and g["mmdd"] and g["clock"]:
            t = _log_epoch_utc(g["mmdd"], g["clock"], started)
        steps.append(
            {
                "step": int(g["step"]),
                "seconds": float(g["seconds"]),
                "tflops_per_device": float(g["tflops"]),
                "tokens_per_second_per_device": float(g["tps"]) if g["tps"] else None,
                "t": t,
            }
        )
    return steps


def parse_analytic_tflops(log: str) -> dict[str, float] | None:
    m = TFLOPS_RE.search(log)
    if not m:
        return None
    out = {"total_tflops_per_step": float(m.group(1))}
    if m.group(2):
        out["learnable_weight_pct"] = float(m.group(2))
        out["attention_pct"] = float(m.group(3))
    return out


def stepping_window(steps: list[dict[str, Any]], skip: int) -> tuple[float | None, float | None, str]:
    """The interval the devices were genuinely busy in, from MaxText's own log clock.

    Anchoring this to the end of the run instead — wall minus the measured steps' duration —
    is wrong and was wrong here for months. Teardown after the last step is around six
    seconds, and a ladder tier only accumulates three to five seconds of measured steps, so
    the window landed entirely inside an idle period: a run reporting 141 TFLOP/s per device
    had a 'stepping' window showing 139 W and 0% utilisation. The step lines' timestamps are
    the fix, because they are on the same clock as the sampler.
    """
    measured = [s for s in steps if s["step"] >= skip]
    if not measured:
        return None, None, f"no steps at or past {skip}"
    timed = [s for s in measured if s.get("t") is not None]
    if not timed:
        return None, None, "step lines carried no parsable absl timestamp"
    return timed[0]["t"] - timed[0]["seconds"], timed[-1]["t"], "ok"


def summarise(steps: list[dict[str, Any]], skip: int, plat: str) -> dict[str, Any]:
    measured = [s for s in steps if s["step"] >= skip]
    if not measured:
        return {"error": f"no steps at or past {skip}", "steps_seen": len(steps)}
    times = [s["seconds"] for s in measured]
    tflops = [s["tflops_per_device"] for s in measured]
    median_t = statistics.median(times)
    median_f = statistics.median(tflops)
    out: dict[str, Any] = {
        "steps_measured": len(measured),
        "first_measured_step": measured[0]["step"],
        "step_s_median": median_t,
        "step_s_mean": statistics.fmean(times),
        "step_s_min": min(times),
        "step_s_max": max(times),
        # A gap between median and mean is the signal that something intermittent is
        # happening; a clean run holds this well under a percent.
        "median_mean_gap_pct": (statistics.fmean(times) - median_t) / median_t * 100.0,
        "tflops_per_device_median": median_f,
    }
    roof = ROOFLINE.get(plat, {})
    if roof.get("bf16_datasheet"):
        out["mfu_vs_datasheet"] = median_f * 1e12 / roof["bf16_datasheet"]
    if roof.get("bf16_sustained"):
        out["mfu_vs_sustained_clock"] = median_f * 1e12 / roof["bf16_sustained"]
    out["roofline"] = roof.get("name")
    return out


def add_measured_roofline(summary: dict[str, Any], plat: str, median_clock_mhz: float | None) -> None:
    """Add the MFU figure computed against the clock the run actually held.

    The other two denominators are constants and both are wrong for an arbitrary workload.
    Measured on this hardware: a full-depth 8-device MoE step holds about 1390 MHz on its
    750 W cap, while a 5-layer ladder tier holds about 1940 MHz because its duty cycle is
    far lower. Those imply peak rates ~350 TFLOP/s apart, so a fixed denominator moves MFU
    by several points between tiers of the same experiment. Peak scales with clock for a
    matrix-unit-bound workload, so deriving it is a one-line correction.
    """
    roof = ROOFLINE.get(plat, {})
    boost = roof.get("boost_mhz")
    peak = roof.get("bf16_datasheet")
    tflops = summary.get("tflops_per_device_median")
    if not (boost and peak and tflops and median_clock_mhz):
        return
    peak_at_clock = peak * median_clock_mhz / boost
    summary["measured_clock_mhz"] = median_clock_mhz
    summary["peak_at_measured_clock_tflops"] = peak_at_clock / 1e12
    summary["mfu_vs_measured_clock"] = tflops * 1e12 / peak_at_clock


def add_efficiency(result: dict[str, Any], plat: str, devices: int | None) -> None:
    """Derive the roofline and energy figures once the window is known.

    Two things are deliberately separated here. The MFU numbers use MaxText's *analytic*
    FLOP count, which is the textbook 6*N_active*T and excludes the one-hot dispatch and
    combine work the module actually issues, so on the capacity-dispatch paths it understates
    executed arithmetic by roughly 2.1x. That is fine as long as it is labelled, which is what
    `mfu_numerator` is for; the executed-FLOP figure comes from scripts/analyze_module.py
    against the dumped module, because only the HLO knows what was really run.

    Tokens per joule is the end-to-end power metric and needs energy rather than a median
    watt figure, since two runs can hold the same median and differ in total draw.
    """
    summary = result["summary"]
    stepping = result.get("device_state_stepping", {})
    clock = (stepping.get("sclk_mhz") or {}).get("median")
    add_measured_roofline(summary, plat, clock)
    summary["mfu_numerator"] = "maxtext analytic tflops (excludes dispatch/combine work)"

    n_dev = devices or len(stepping.get("devices_seen") or []) or None
    measured = [s for s in result["steps"] if s["step"] >= summary.get("first_measured_step", 0)]
    tps = [s for s in measured if s.get("tokens_per_second_per_device")]
    if n_dev and tps:
        tokens = sum(s["tokens_per_second_per_device"] * s["seconds"] for s in tps) * n_dev
        summary["tokens_measured"] = tokens
        summary["tokens_per_second_per_device_median"] = statistics.median(
            s["tokens_per_second_per_device"] for s in tps
        )
        energy = stepping.get("energy_j")
        if energy:
            summary["energy_j_measured_window"] = energy
            summary["tokens_per_joule"] = tokens / energy
            summary["joules_per_million_tokens"] = energy / tokens * 1e6


def run_child(cmd: list[str], cwd: str, env: dict[str, str], timeout: int) -> tuple[int, str]:
    """Run MaxText in its own session so a timeout never orphans it.

    A MaxText process that outlives its parent keeps every device's memory allocated and
    the next run fails with an out-of-memory error from somewhere completely unrelated.
    """
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env=env,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, out or ""
    except subprocess.TimeoutExpired:
        return 124, "<timed out>"
    finally:
        if proc.poll() is None:
            with contextlib.suppress(Exception):
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=30)
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("config", help="path to a config under configs/")
    p.add_argument("--maxtext", default="/workspace/maxtext", help="MaxText checkout")
    p.add_argument("--runs-dir", default=str(REPO / "runs"))
    p.add_argument("--tag", default=None, help="run directory suffix; defaults to the config stem")
    p.add_argument("--steps", type=int, default=None, help="override the config's step count")
    p.add_argument("--skip-steps", type=int, default=10, help="steps discarded before measuring")
    p.add_argument("--profile", action="store_true", help="capture an xplane trace")
    p.add_argument("--no-dump-hlo", action="store_true", help="skip the --xla_dump_to HLO dump")
    p.add_argument(
        "--devices",
        type=int,
        default=None,
        help="restrict to the first N devices, for the 1/4/8 GPU tiers. Sets "
        "HIP_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES; the config's parallelism degrees "
        "must already match N",
    )
    p.add_argument(
        "--flags",
        type=Path,
        default=None,
        help="compiler configuration to apply, e.g. configs/flags/rocm.txt. Defaults to the "
        "file for the detected platform. Pass --flags=none to compile at whatever the "
        "environment already sets, which is what every pre-two-track run did",
    )
    p.add_argument("--timeout", type=int, default=5400)
    p.add_argument(
        "--sample-interval",
        type=float,
        default=0.5,
        help="seconds between clock/power samples. The default suits the ladder tiers, "
        "whose measured window can be only a few seconds; 1.0 is plenty for a full-depth "
        "run and costs less",
    )
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="additional MaxText override, repeatable",
    )
    return p


def main() -> int:
    args = build_parser().parse_args()
    config = Path(args.config).resolve()
    if not config.is_file():
        raise SystemExit(f"no such config: {config}")

    plat = detect_platform()

    if args.devices is not None:
        # Set on this process, not just the child's env, and before anything imports JAX.
        # software_metadata() initialises a backend to record the device list, and until this
        # moved here that happened unmasked: a one-device tier run recorded
        # jax_device_count: 8 and left a ~530 MiB context resident on all eight cards for the
        # whole run, visible in the harness's own nvidia-smi capture.
        #
        # Masking rather than asking JAX for a subset, because the mask is the only mechanism
        # both vendors' runtimes and both profilers agree on. The first N are taken: on
        # MI300X every GPU on a baseboard has the same seven xGMI links so any contiguous
        # subset is topologically equivalent, but on a NVSwitch-less host it would not be.
        os.environ["HIP_VISIBLE_DEVICES" if plat == "rocm" else "CUDA_VISIBLE_DEVICES"] = ",".join(
            str(i) for i in range(args.devices)
        )

    started_at = datetime.now(timezone.utc)
    tag = args.tag or config.stem
    run_dir = Path(args.runs_dir) / f"{started_at:%Y%m%d-%H%M%S}-{tag}"
    # MaxText writes device_info.json into base_output_directory before creating it, so
    # both of these have to exist up front.
    (run_dir / "hlo").mkdir(parents=True, exist_ok=True)
    (run_dir / "maxtext").mkdir(parents=True, exist_ok=True)

    overrides = [f"base_output_directory={run_dir / 'maxtext'}"]
    if args.steps is not None:
        overrides.append(f"steps={args.steps}")
    if args.profile:
        overrides += [
            "profiler=xplane",
            f"skip_first_n_steps_for_profiler={args.skip_steps}",
            "profiler_steps=5",
        ]
    overrides += args.set

    cmd = [sys.executable, "-m", MAXTEXT_ENTRY, str(config), *overrides]

    env = dict(os.environ)  # already carries the visibility mask set above
    env.setdefault("JAX_PLATFORMS", plat)
    # The default preallocation leaves too little room at this model size, and the
    # failure mode is an allocator error rather than anything informative.
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.92")

    # Compiler configuration comes from a committed file, so that it is reviewable, diffable
    # between platforms and assertable against the dump afterwards with
    # `scripts/flags.py --verify`. Before this it arrived invisibly from the container image,
    # which is how MI300X ended up compiling with autotuning and Triton GEMM disabled while
    # H100 had both.
    flag_file = args.flags if args.flags is not None else REPO / "configs" / "flags" / f"{plat}.txt"
    flag_text = ""
    if str(flag_file).lower() != "none":
        if not Path(flag_file).is_file():
            raise SystemExit(f"no such flag file: {flag_file}")
        flag_text = _flags_module().as_xla_flags(_flags_module().load(Path(flag_file)))
        env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + flag_text).strip()

    if not args.no_dump_hlo:
        # Driven from here rather than through MaxText's dump_hlo, which always tries to
        # upload to GCS. The module filter keeps this to the train step; without it the
        # dump also picks up initialisation and metric jits and runs to hundreds of files.
        dump_flags = (
            f"--xla_dump_to={run_dir / 'hlo'} "
            "--xla_dump_hlo_module_re=jit_train_step "
            "--xla_dump_hlo_as_text"
        )
        env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + dump_flags).strip()

    record: dict[str, Any] = {
        "run_id": run_dir.name,
        "started_at_utc": started_at.isoformat(),
        "devices_requested": args.devices,
        "config_path": str(config),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "config_text": config.read_text(),
        "command": " ".join(cmd),
        "overrides": overrides,
        "env": {k: v for k, v in env.items() if not any(s in k.upper() for s in ("TOKEN", "KEY", "SECRET"))},
        "flag_file": str(flag_file) if flag_text else None,
        "flag_file_sha256": hashlib.sha256(Path(flag_file).read_bytes()).hexdigest() if flag_text else None,
        "xla_flags_applied": flag_text or None,
        "software": software_metadata(args.maxtext),
        "hardware": hardware_metadata(plat),
    }
    (run_dir / "metadata.json").write_text(json.dumps(record, indent=2, default=str))

    print(f"  {run_dir}")
    print(f"  {plat}: {' '.join(cmd[3:])}")

    sampler = Sampler(plat, interval=args.sample_interval)
    sampler.start()
    t0 = time.time()
    returncode, log = run_child(cmd, cwd=args.maxtext, env=env, timeout=args.timeout)
    wall = time.time() - t0
    samples = sampler.stop()

    (run_dir / "maxtext.log").write_text(log)
    (run_dir / "device_samples.json").write_text(json.dumps(samples, indent=2))

    steps = parse_steps(log, started_at)
    log_clock_offset = align_log_clock(steps, t0, wall)
    window_start, window_end, window_note = stepping_window(steps, args.skip_steps)
    result = {
        "run_id": run_dir.name,
        "returncode": returncode,
        "devices_requested": args.devices,
        "wall_seconds": wall,
        "steps": steps,
        "analytic_flops": parse_analytic_tflops(log),
        "summary": summarise(steps, args.skip_steps, plat),
        "stepping_window": {
            "start": window_start,
            "end": window_end,
            "status": window_note,
            "log_clock_offset_s": log_clock_offset,
        },
        "device_state_stepping": summarise_samples(
            plat, samples, since=window_start, until=window_end, devices=args.devices
        ),
        "device_state_whole_run": summarise_samples(plat, samples, devices=args.devices),
        "hlo_files": sorted(p.name for p in (run_dir / "hlo").glob("*")),
    }
    # Wall minus every step line. Note this is NOT compile time: MaxText folds compilation
    # into step 0's reported seconds, so compile is inside the subtrahend. This is client
    # startup, the profiler dump and teardown. Step 0 minus the median step is the compile
    # estimate, and the log's own timing lines are better still.
    if steps:
        result["non_step_seconds"] = wall - sum(s["seconds"] for s in steps)
        result["step0_minus_median_seconds"] = steps[0]["seconds"] - result["summary"].get(
            "step_s_median", steps[0]["seconds"]
        )

    add_efficiency(result, plat, args.devices)
    (run_dir / "results.json").write_text(json.dumps(result, indent=2))

    if returncode != 0:
        tail = "\n".join(log.strip().splitlines()[-30:])
        print(f"\n  FAILED (exit {returncode}) after {wall:.0f}s\n{tail}")
        return returncode

    s = result["summary"]
    if "error" in s:
        print(f"  {s}")
        return 1
    print(
        f"  step {s['step_s_median'] * 1e3:.0f} ms median over {s['steps_measured']} steps, "
        f"{s['tflops_per_device_median']:.1f} TFLOP/s/device"
    )
    for key, label in (
        ("mfu_vs_datasheet", "data sheet"),
        ("mfu_vs_sustained_clock", "sustained-matmul clock"),
    ):
        if s.get(key):
            print(f"  MFU {s[key]:.1%} of the {label} roofline")
    if s.get("mfu_vs_measured_clock"):
        print(
            f"  MFU {s['mfu_vs_measured_clock']:.1%} of the roofline at the clock this run "
            f"held ({s['peak_at_measured_clock_tflops']:.0f} TFLOP/s at "
            f"{s['measured_clock_mhz']:.0f} MHz), against MaxText's analytic FLOP count"
        )
    d = result["device_state_stepping"]
    if d.get("sclk_mhz"):
        print(f"  clock {d['sclk_mhz']['median']:.0f} MHz median while stepping, peak {d['sclk_mhz']['max']:.0f} MHz")
    if d.get("power_w"):
        print(f"  power {d['power_w']['median']:.0f} W median while stepping, peak {d['power_w']['max']:.0f} W")
    if s.get("tokens_per_joule"):
        print(
            f"  {s['tokens_per_second_per_device_median']:.0f} tokens/s/device, "
            f"{s['tokens_per_joule']:.0f} tokens/J "
            f"({s['energy_j_measured_window']:.0f} J over the measured window)"
        )
    print(f"  {result.get('non_step_seconds', 0):.0f} s outside the measured steps")

    # Two things that make every number above untrustworthy if they fire, so they are loud
    # rather than buried in results.json.
    warnings = []
    if result["stepping_window"]["status"] != "ok":
        warnings.append(
            f"clock/power window unavailable ({result['stepping_window']['status']}); "
            "the device-state figures cover the whole run including idle compile"
        )
    for st in d.get("stragglers") or []:
        warnings.append(
            f"device {st['device']} was not keeping up: {st['sclk_mhz_median']:.0f} MHz median "
            f"against {st['peer_max_mhz']:.0f} MHz on its peers "
            f"({st['fraction_of_peer_max']:.0%}), {st['temp_c_median']:.0f} C"
            + (f", {'/'.join(st['throttle_reasons'])}" if st["throttle_reasons"] else "")
            + ". A collective is as fast as its slowest participant, so this INVALIDATES the "
            "run rather than slowing it: report the node and re-run elsewhere"
        )
    gap = s.get("median_mean_gap_pct")
    if gap is not None and abs(gap) > 1.0:
        warnings.append(
            f"step time is not stationary: median/mean gap {gap:+.1f}% over "
            f"{s['steps_measured']} steps. A clean run holds this under 0.3%. Do not quote "
            "a median from this run; re-run with more steps and check for interference"
        )
    for w in warnings:
        print(f"  WARNING {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
