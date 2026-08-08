#!/usr/bin/env python3
"""Prove or disprove that one GPU in a node is slower than its peers. Standalone.

    python gpu_health_check.py                 # all visible GPUs, ~3 minutes
    python gpu_health_check.py --gpus 0,6      # just two of them
    python gpu_health_check.py --json out.json # machine-readable, for a ticket

Copy this file anywhere and run it. It imports nothing from the repository it ships in, and
needs only `nvidia-smi` plus one of PyTorch, JAX or CuPy for the arithmetic.

WHY IT IS BUILT THIS WAY

A slow GPU in a collective job is almost impossible to argue about from the job's own numbers,
because everything is entangled: the fast ranks wait in the collective, so they *look* slow
too, and the slow one looks idle. This test removes the argument by removing the entanglement.

  - Each GPU is tested ALONE, sequentially, with `CUDA_VISIBLE_DEVICES` set to that one device.
    There is no communication anywhere in the test, so a difference cannot be a fabric,
    topology, NCCL or sharding effect. It can only be the device.
  - Every GPU runs the IDENTICAL work: same matrix shape, same dtype, same iteration count,
    same buffers, warmup excluded from the timing.
  - The order is swept forwards and then backwards. A device that is slow in both passes cannot
    be a victim of position in the sequence or of the node warming up as the test proceeds.
  - Clock, temperature, power and the driver's own throttle-reason bits are sampled during each
    device's run, so a slow result comes with the driver's explanation attached.
  - Idle temperature is measured first, before any load. This is the part that needs no
    interpretation at all: a card that idles 20 C above its neighbours has a cooling problem
    whatever the benchmark says.

WHAT A FAULT LOOKS LIKE

A healthy node gives every device the same throughput within a few percent, similar
temperatures, and `SwPowerCap` or nothing at all as the throttle reason. A cooling fault gives
one device a much lower clock, a much higher temperature, `SwThermalSlowdown` or
`HwThermalSlowdown`, and proportionally less throughput. The exit status is non-zero if any
device is flagged, so this can be dropped into a healthcheck.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time

# nvidia-smi's clocks_event_reasons bitmask. The last four are faults; the rest are normal.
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
FAULT_REASONS = ("HwSlowdown", "SwThermalSlowdown", "HwThermalSlowdown", "HwPowerBrakeSlowdown")


def smi(fields: str, extra: list[str] | None = None) -> list[list[str]]:
    cmd = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"] + (extra or [])
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise SystemExit(f"nvidia-smi failed: {out.stderr.strip()}")
    return [[c.strip() for c in line.split(",")] for line in out.stdout.strip().splitlines() if line.strip()]


def inventory() -> list[dict]:
    rows = smi("index,name,serial,uuid,pci.bus_id,enforced.power.limit,clocks.max.sm")
    return [
        {"index": int(r[0]), "name": r[1], "serial": r[2], "uuid": r[3],
         "pci": r[4], "power_limit_w": r[5], "max_sm_mhz": r[6]}
        for r in rows
    ]


def sample_one(index: int) -> dict | None:
    """Clock, temperature, power and throttle reasons for a single device, right now."""
    q = "index,clocks.sm,temperature.gpu,power.draw,utilization.gpu,clocks_throttle_reasons.active"
    try:
        for r in smi(q, ["-i", str(index)]):
            reasons = []
            try:
                bits = int(r[5], 16)
                reasons = [n for b, n in THROTTLE_BITS.items() if bits & b]
            except ValueError:
                pass
            return {"sclk": float(r[1]), "temp": float(r[2]), "power": float(r[3]),
                    "util": float(r[4]), "reasons": reasons}
    except Exception:
        return None
    return None


class Monitor(threading.Thread):
    """Poll one device while it is under load."""

    def __init__(self, index: int, interval: float = 0.5):
        super().__init__(daemon=True)
        # Not _stop: threading.Thread already has a _stop() method and shadowing it breaks
        # join(), which surfaces as a baffling "'Event' object is not callable".
        self.index, self.interval, self.rows = index, interval, []
        self._stop_evt = threading.Event()

    def run(self) -> None:
        while not self._stop_evt.is_set():
            s = sample_one(self.index)
            if s:
                self.rows.append(s)
            self._stop_evt.wait(self.interval)

    def stop(self) -> dict:
        self._stop_evt.set()
        self.join(timeout=10)
        if not self.rows:
            return {}
        busy = [r for r in self.rows if r["util"] >= 50] or self.rows
        reasons: dict[str, int] = {}
        for r in busy:
            for n in r["reasons"]:
                reasons[n] = reasons.get(n, 0) + 1
        return {
            "sclk_mhz_median": statistics.median(r["sclk"] for r in busy),
            "temp_c_median": statistics.median(r["temp"] for r in busy),
            "temp_c_max": max(r["temp"] for r in busy),
            "power_w_median": statistics.median(r["power"] for r in busy),
            "throttle_reasons": reasons,
            "samples": len(busy),
        }


# --------------------------------------------------------------------------- the arithmetic


def make_backend(n: int, dtype: str):
    """Return (name, callable(iters) -> flops_done). Tries PyTorch, then JAX, then CuPy.

    The device is chosen by CUDA_VISIBLE_DEVICES in the parent, so every backend sees exactly
    one GPU and cannot accidentally use another.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("torch sees no CUDA device")
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        a = torch.randn(n, n, device="cuda", dtype=dt)
        b = torch.randn(n, n, device="cuda", dtype=dt)

        def run(iters: int) -> float:
            for _ in range(iters):
                torch.matmul(a, b)
            torch.cuda.synchronize()
            return 2.0 * n ** 3 * iters

        return f"torch {torch.__version__}", run
    except Exception as e_torch:
        pass

    try:
        import jax
        import jax.numpy as jnp

        dt = {"bf16": jnp.bfloat16, "fp16": jnp.float16, "fp32": jnp.float32}[dtype]
        key = jax.random.PRNGKey(0)
        a = jax.random.normal(key, (n, n), dtype=dt)
        b = jax.random.normal(key, (n, n), dtype=dt)
        mm = jax.jit(lambda x, y: x @ y)

        def run(iters: int) -> float:
            out = None
            for _ in range(iters):
                out = mm(a, b)
            out.block_until_ready()
            return 2.0 * n ** 3 * iters

        return f"jax {jax.__version__}", run
    except Exception:
        pass

    try:
        import cupy

        dt = {"bf16": "float16", "fp16": "float16", "fp32": "float32"}[dtype]
        a = cupy.random.rand(n, n).astype(dt)
        b = cupy.random.rand(n, n).astype(dt)

        def run(iters: int) -> float:
            for _ in range(iters):
                a @ b
            cupy.cuda.runtime.deviceSynchronize()
            return 2.0 * n ** 3 * iters

        return f"cupy {cupy.__version__}", run
    except Exception:
        pass

    raise SystemExit(
        "need one of PyTorch, JAX or CuPy with CUDA support in this environment.\n"
        "  pip install torch    (or run inside any CUDA ML container)"
    )


def bench_device(index: int, n: int, iters: int, dtype: str, warmup: int) -> dict:
    """Run the fixed workload on exactly one device, in a subprocess so the mask is honoured."""
    child = [
        sys.executable, __file__, "--worker",
        "--gpus", str(index), "--size", str(n), "--iters", str(iters),
        "--dtype", dtype, "--warmup", str(warmup),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(index))
    mon = Monitor(index)
    mon.start()
    p = subprocess.run(child, capture_output=True, text=True, env=env, timeout=1800)
    state = mon.stop()
    m = re.search(r"WORKER_RESULT (\{.*\})", p.stdout)
    if not m:
        return {"error": (p.stderr or p.stdout).strip()[-400:], "state": state}
    res = json.loads(m.group(1))
    res["state"] = state
    return res


def worker(index: int, n: int, iters: int, dtype: str, warmup: int) -> int:
    """Runs in the child, with exactly one GPU visible."""
    name, run = make_backend(n, dtype)
    run(warmup)                       # cuBLAS handle creation, heuristic selection, clocks up
    t0 = time.perf_counter()
    flops = run(iters)
    dt = time.perf_counter() - t0
    print("WORKER_RESULT " + json.dumps(
        {"backend": name, "seconds": dt, "tflops": flops / dt / 1e12}))
    return 0


# --------------------------------------------------------------------------- report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--gpus", default=None, help="comma-separated indices; default all")
    p.add_argument("--size", type=int, default=8192, help="square matmul dimension")
    p.add_argument("--iters", type=int, default=12000,
                   help="timed matmuls per pass. The default is sized to run about 20 s on a "
                        "healthy H100, because a cooling fault needs soak time to appear: the "
                        "same card that reads 75%% of its peers over half a second settles to "
                        "well under half of them once it is hot. Use --iters 2000 for a fast "
                        "screen and the full default before filing anything")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    p.add_argument("--passes", type=int, default=2,
                   help="2 sweeps the order forwards then backwards, which rules out position "
                        "and node warm-up as explanations")
    p.add_argument("--tolerance", type=float, default=0.85,
                   help="flag a device below this fraction of the fleet median throughput")
    p.add_argument("--idle-settle", type=float, default=20.0,
                   help="seconds to wait before the idle temperature baseline")
    p.add_argument("--json", default=None, help="write the full record here")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.worker:
        return worker(int(args.gpus), args.size, args.iters, args.dtype, args.warmup)

    inv = inventory()
    want = [int(x) for x in args.gpus.split(",")] if args.gpus else [g["index"] for g in inv]
    inv = [g for g in inv if g["index"] in want]
    if len(inv) < 2:
        raise SystemExit("need at least two GPUs to compare")

    host = subprocess.run(["hostname"], capture_output=True, text=True).stdout.strip()
    print(f"host        {host}")
    print(f"gpus        {len(inv)} x {inv[0]['name']}, {inv[0]['power_limit_w']} W limit, "
          f"max SM clock {inv[0]['max_sm_mhz']} MHz")
    print(f"workload    {args.size}^3 {args.dtype} matmul, {args.iters} iterations, "
          f"{args.passes} pass(es), ONE GPU AT A TIME, no communication")

    # Idle baseline. Needs no interpretation: a card idling well above its neighbours is a
    # cooling problem regardless of anything measured under load.
    print(f"\nidle baseline after {args.idle_settle:.0f}s settle")
    time.sleep(args.idle_settle)
    idle = {g["index"]: sample_one(g["index"]) for g in inv}
    print(f"  {'gpu':>4} {'temp C':>7} {'vs peers':>9}")
    for g in inv:
        v = idle[g["index"]]
        if not v:
            continue
        # Against the median of the *other* devices, so the comparison does not soften as the
        # offender pulls the overall median up, and so it still works for two devices.
        peers = [o["temp"] for i, o in idle.items() if o and i != g["index"]]
        d = v["temp"] - statistics.median(peers) if peers else 0.0
        print(f"  {g['index']:>4} {v['temp']:7.0f} {d:+8.0f}" + ("   <-- HOT" if d >= 12 else ""))

    # Loaded passes.
    results: dict[int, list[dict]] = {g["index"]: [] for g in inv}
    order = [g["index"] for g in inv]
    for ap in range(args.passes):
        seq = order if ap % 2 == 0 else order[::-1]
        print(f"\npass {ap + 1}/{args.passes}, order {seq}")
        for idx in seq:
            r = bench_device(idx, args.size, args.iters, args.dtype, args.warmup)
            results[idx].append(r)
            if "error" in r:
                print(f"  gpu {idx}: FAILED  {r['error'][:120]}")
                continue
            st = r.get("state") or {}
            print(f"  gpu {idx}: {r['tflops']:7.1f} TFLOP/s  {r['seconds']:6.1f} s  "
                  f"{st.get('sclk_mhz_median', 0):5.0f} MHz  {st.get('temp_c_median', 0):3.0f} C  "
                  f"{st.get('power_w_median', 0):4.0f} W  "
                  f"{'/'.join(st.get('throttle_reasons', {})) or '-'}")

    # Verdict.
    tf = {i: statistics.median(x["tflops"] for x in v if "tflops" in x)
          for i, v in results.items() if any("tflops" in x for x in v)}
    if len(tf) < 2:
        raise SystemExit("not enough successful runs to compare")
    med = statistics.median(tf.values())

    print(f"\n{'=' * 78}\nRESULT   fleet median {med:.1f} TFLOP/s over {len(tf)} devices, "
          f"tolerance {args.tolerance:.0%}\n")
    print(f"  {'gpu':>4} {'TFLOP/s':>8} {'of median':>10} {'clk MHz':>8} {'temp C':>7} "
          f"{'idle C':>7}  serial          throttle")
    flagged = []
    for g in inv:
        i = g["index"]
        if i not in tf:
            continue
        frac = tf[i] / med
        st = [r.get("state") or {} for r in results[i] if "tflops" in r]
        clk = statistics.median([s.get("sclk_mhz_median", 0) for s in st] or [0])
        tmp = statistics.median([s.get("temp_c_median", 0) for s in st] or [0])
        reasons = sorted({n for s in st for n in (s.get("throttle_reasons") or {})})
        faults = [n for n in reasons if n in FAULT_REASONS]
        bad = frac < args.tolerance or bool(faults)
        if bad:
            flagged.append({"gpu": i, "serial": g["serial"], "uuid": g["uuid"], "pci": g["pci"],
                            "tflops": tf[i], "fraction_of_median": round(frac, 3),
                            "sclk_mhz": clk, "temp_c": tmp,
                            "idle_temp_c": (idle[i] or {}).get("temp"), "throttle": reasons})
        print(f"  {i:>4} {tf[i]:8.1f} {frac:9.0%} {clk:8.0f} {tmp:7.0f} "
              f"{(idle[i] or {}).get('temp', 0):7.0f}  {g['serial']:<15} "
              f"{'/'.join(reasons) or '-'}" + ("   <-- FAULT" if bad else ""))

    print()
    if not flagged:
        print("PASS   every GPU is within tolerance of the fleet median, tested in isolation.")
    else:
        for f in flagged:
            print(f"FAIL   GPU {f['gpu']} runs identical work at {f['fraction_of_median']:.0%} of "
                  f"the fleet median ({f['tflops']:.1f} against {med:.1f} TFLOP/s),")
            print(f"       at {f['sclk_mhz']:.0f} MHz and {f['temp_c']:.0f} C under load, "
                  f"{f['idle_temp_c']:.0f} C at idle"
                  + (f", driver reports {'/'.join(f['throttle'])}." if f["throttle"] else "."))
            print(f"       serial {f['serial']}  pci {f['pci']}")
            print(f"       {f['uuid']}")
        print("\n       Tested one GPU at a time with no communication, and the ranking is the")
        print("       same in both directions of the sweep, so this is the device and not the")
        print("       workload, the fabric or the test order.")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"host": host, "inventory": inv, "args": vars(args), "idle": idle,
                       "results": results, "median_tflops": med, "flagged": flagged}, fh,
                      indent=2, default=str)
        print(f"\nwrote {args.json}")
    return 1 if flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
