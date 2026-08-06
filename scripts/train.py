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

# MaxText logs exactly one of these per step.
STEP_RE = re.compile(
    r"completed step:\s*(\d+),\s*seconds:\s*([\d.]+),\s*TFLOP/s/device:\s*([\d.]+)"
    r"(?:,\s*Tokens/s/device:\s*([\d.]+))?",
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


def software_metadata() -> dict[str, Any]:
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

    for name, path in (("maxtext", "/workspace/maxtext"), ("primus", "/workspace/Primus")):
        p = Path(path)
        if not (p / ".git").exists():
            continue
        meta[f"{name}_commit"] = _run(["git", "-C", path, "rev-parse", "HEAD"])[1].strip()
        meta[f"{name}_branch"] = _run(["git", "-C", path, "rev-parse", "--abbrev-ref", "HEAD"])[1].strip()
        meta[f"{name}_dirty"] = bool(_run(["git", "-C", path, "status", "--porcelain"])[1].strip())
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


def _card_index(line: str, plat: str) -> int | None:
    """Device index from one sampler line, or None if the line is a header or blank."""
    line = line.strip()
    if plat == "rocm":
        m = re.match(r"card(\d+),", line)
        return int(m.group(1)) if m else None
    # nvidia-smi --format=csv,noheader puts the index first.
    m = re.match(r"(\d+)\s*,", line)
    return int(m.group(1)) if m else None


def summarise_samples(
    plat: str,
    samples: list[dict[str, Any]],
    since: float | None = None,
    devices: int | None = None,
) -> dict[str, Any]:
    """Pull clock and power out of the raw series so a reader does not have to.

    Two filters, and the numbers are misleading without both.

    `since` restricts the time window. Without it the statistics are dominated by the
    compile phase, during which the devices are idle: a run whose steps draw 740 W reports
    a median near 190 W over the whole series.

    `devices` restricts which cards count. Both `rocm-smi` and `nvidia-smi` report every
    card on the host regardless of the visibility mask, so a one-device tier run on an
    eight-card node has seven idle cards in every sample, and the median lands on an idle
    one. The visible devices are always the first N, matching what --devices sets.
    """
    clocks: list[float] = []
    powers: list[float] = []
    for s in samples:
        if since is not None and s["t"] < since:
            continue
        for line in s["raw"].splitlines():
            index = _card_index(line, plat)
            if index is None or (devices is not None and index >= devices):
                continue
            if plat == "rocm":
                m = re.search(r"\((\d+)Mhz\)", line)
                if m:
                    clocks.append(float(m.group(1)))
                p = re.findall(r"(\d+\.\d+)\s*$", line)
                if p:
                    powers.append(float(p[-1]))
            else:
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 4:
                    with contextlib.suppress(ValueError):
                        clocks.append(float(parts[1].split()[0]))
                        powers.append(float(parts[3].split()[0]))

    def stats(xs: list[float]) -> dict[str, float] | None:
        if not xs:
            return None
        return {
            "min": min(xs),
            "median": statistics.median(xs),
            "mean": statistics.fmean(xs),
            "max": max(xs),
            "n": len(xs),
        }

    return {"sclk_mhz": stats(clocks), "power_w": stats(powers), "samples": len(samples)}


# --------------------------------------------------------------------------- the run


def parse_steps(log: str) -> list[dict[str, Any]]:
    return [
        {
            "step": int(m.group(1)),
            "seconds": float(m.group(2)),
            "tflops_per_device": float(m.group(3)),
            "tokens_per_second_per_device": float(m.group(4)) if m.group(4) else None,
        }
        for m in STEP_RE.finditer(log)
    ]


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

    env = dict(os.environ)
    env.setdefault("JAX_PLATFORMS", plat)

    if args.devices is not None:
        # Masking devices rather than asking JAX to use a subset, because the mask is the
        # only mechanism both vendors' runtimes and both profilers agree on. The first N
        # are taken rather than a chosen subset: on MI300X every GPU on a baseboard has
        # the same seven xGMI links, so any contiguous subset is topologically equivalent,
        # but on a NVSwitch-less host it would not be and the choice would matter.
        var = "HIP_VISIBLE_DEVICES" if plat == "rocm" else "CUDA_VISIBLE_DEVICES"
        env[var] = ",".join(str(i) for i in range(args.devices))
    # The default preallocation leaves too little room at this model size, and the
    # failure mode is an allocator error rather than anything informative.
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.92")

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
        "software": software_metadata(),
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

    steps = parse_steps(log)
    # The measured steps are the last ones to run, so the tail of the series covering
    # their combined duration is the window the devices were genuinely busy in. Only the
    # measured steps count: MaxText folds compilation into step 0's reported time, so
    # including every step drags the window back over an idle compile and halves the
    # apparent power draw.
    measured_seconds = sum(s["seconds"] for s in steps if s["step"] >= args.skip_steps)
    stepping_started = (t0 + wall - measured_seconds) if measured_seconds else None
    result = {
        "run_id": run_dir.name,
        "returncode": returncode,
        "devices_requested": args.devices,
        "wall_seconds": wall,
        "steps": steps,
        "summary": summarise(steps, args.skip_steps, plat),
        "device_state_stepping": summarise_samples(
            plat, samples, since=stepping_started, devices=args.devices
        ),
        "device_state_whole_run": summarise_samples(plat, samples, devices=args.devices),
        "hlo_files": sorted(p.name for p in (run_dir / "hlo").glob("*")),
    }
    # Wall minus stepping is compile plus client startup plus the profiler dump. It is a
    # real operational cost, it is large for MoE models, and it is free to record.
    if steps:
        result["non_step_seconds"] = wall - sum(s["seconds"] for s in steps)

    clock = (result["device_state_stepping"].get("sclk_mhz") or {}).get("median")
    add_measured_roofline(result["summary"], plat, clock)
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
            f"{s['measured_clock_mhz']:.0f} MHz)  <- the one to quote"
        )
    d = result["device_state_stepping"]
    if d.get("sclk_mhz"):
        print(f"  clock {d['sclk_mhz']['median']:.0f} MHz median while stepping, peak {d['sclk_mhz']['max']:.0f} MHz")
    if d.get("power_w"):
        print(f"  power {d['power_w']['median']:.0f} W median while stepping, peak {d['power_w']['max']:.0f} W")
    print(f"  {result.get('non_step_seconds', 0):.0f} s outside the measured steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
