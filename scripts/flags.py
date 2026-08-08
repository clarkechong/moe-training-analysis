"""Read a committed compiler configuration and either apply it or check that it applied.

    python scripts/flags.py configs/flags/rocm.txt --emit xla_flags
    python scripts/flags.py configs/flags/rocm.txt --emit textproto -o rocm.debugoptions.txt
    python scripts/flags.py configs/flags/rocm.txt --verify runs/<run>

One reviewed file per platform, two channels out of it: an XLA_FLAGS string for MaxText
runs and a DebugOptions text proto for hlo_runner_main replay. The point is that the
compiler configuration stops being a shell string in somebody's srun wrapper and becomes an
artifact that can be diffed between platforms and asserted against a dump.

--verify exists because a flag that silently failed to apply is worse than a flag that was
never set: the command-buffer A/B in docs/runs.md measured nothing for exactly that reason
and only the thunk sequence revealed it. XLA's dumped `debug_options` lists non-default
values only, so absence there is ambiguous and the behavioural checks below are what
actually settle whether codegen flags took effect.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def load(path: Path) -> list[tuple[str, str]]:
    """Parse `--flag=value` lines, dropping comments and blanks."""
    out: list[tuple[str, str]] = []
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if not line.startswith("--") or "=" not in line:
            raise SystemExit(f"{path}:{lineno}: expected --flag=value, got {line!r}")
        name, value = line[2:].split("=", 1)
        out.append((name.strip(), value.strip()))
    return out


def as_xla_flags(flags: list[tuple[str, str]]) -> str:
    return " ".join(f"--{k}={v}" for k, v in flags)


def as_textproto(flags: list[tuple[str, str]]) -> str:
    """DebugOptions in text-proto form, which is the format XLA dumps.

    An empty value clears a repeated field, and a cleared repeated field is simply absent
    from a text proto, indistinguishable from never having been set. Those flags are
    therefore skipped with a warning rather than emitted wrongly: pass them through
    XLA_FLAGS, where clearing is expressible.
    """
    lines = []
    for k, v in flags:
        if v == "":
            print(f"  note: {k} clears a repeated field and cannot be expressed here", file=sys.stderr)
            continue
        if v in ("true", "false") or re.fullmatch(r"-?\d+", v):
            lines.append(f"{k}: {v}")
        else:
            lines.append(f'{k}: "{v}"')
    return "\n".join(lines) + "\n"


def parse_dumped(text: str) -> dict[str, str]:
    d = {}
    for line in text.splitlines():
        m = re.match(r"\s*([a-z0-9_]+):\s*(.*?)\s*$", line)
        if m:
            d[m.group(1)] = m.group(2).strip('"')
    return d


def verify(flags: list[tuple[str, str]], run_dir: Path) -> int:
    hlo = run_dir / "hlo"
    if not hlo.is_dir():
        raise SystemExit(f"no hlo/ under {run_dir}")

    problems = 0

    dumped_files = sorted(hlo.glob("*.jit_train_step.debug_options"))
    if not dumped_files:
        print("  MISSING  no *.debug_options dumped; cannot check the declared set")
        problems += 1
    else:
        dumped = parse_dumped(dumped_files[0].read_text())
        print(f"declared flags vs {dumped_files[0].name}")
        for k, v in flags:
            if v == "":
                print(f"  unknowable {k:52} cleared repeated field, absent either way")
                continue
            got = dumped.get(k)
            if got is None:
                # XLA dumps non-default values only, so absence is ambiguous: the flag may
                # already be at the value we asked for. For the codegen flags the
                # behavioural checks below resolve it, so absence is only counted as a
                # failure for the collective thresholds, whose defaults are small and whose
                # effect is not otherwise observable in the dump.
                hard = k.endswith("_combine_threshold_bytes")
                print(f"  {'NOT APPLIED' if hard else 'default?   '} {k:52} want {v}")
                problems += 1 if hard else 0
            elif got != v:
                print(f"  MISMATCH   {k:52} want {v}, got {got}")
                problems += 1
            else:
                print(f"  ok         {k:52} {v}")

    print("\nbehavioural checks (these are what settle the codegen flags)")

    # Autotuning off leaves an essentially empty results file: 11 bytes on the v26.5
    # MI300X runs. A tuned compile writes one entry per autotuned fusion.
    tune = sorted(hlo.glob("*.autotune_results.pbtxt"))
    if not tune:
        print("  MISSING  no autotune_results.pbtxt")
        problems += 1
    else:
        size = tune[0].stat().st_size
        verdict = "ok" if size > 1024 else "SUSPECT"
        if size <= 1024:
            problems += 1
        print(f"  {verdict:8} autotune_results.pbtxt is {size} B "
              f"({'tuned' if size > 1024 else 'looks like autotune_level=0'})")

    opt = sorted(hlo.glob("*_after_optimizations.txt"))
    if not opt:
        print("  MISSING  no after_optimizations dump")
        problems += 1
    else:
        text = opt[0].read_text()
        # enable_triton_gemm gates GEMM emission only, so counting the string "triton" is
        # useless: Triton softmax fusions appear with the flag off. A dot that survived
        # into a fusion computation is codegen having handled it; a __cublas$ custom call
        # is the library having handled it. That split is the signal.
        codegen = len(re.findall(r"\sdot\(", text))
        lib = len(re.findall(r'custom_call_target="__cublas', text))
        kinds = re.findall(r'calls=%(triton_\w+?)(?:_computation)?[.\d]', text)
        print(f"  info     {lib} GEMMs to the library, {codegen} dots emitted as code")
        print(f"  info     triton fusions by kind: "
              f"{dict((k, kinds.count(k)) for k in sorted(set(kinds))) or 'none'}")
        if codegen == 0:
            print("           every GEMM went to the library; enable_triton_gemm did not take effect")
            problems += 1

    thunks = sorted(hlo.glob("*.thunk_sequence.txt"))
    if thunks:
        n = len(re.findall(r"kCommandBuffer", thunks[0].read_text()))
        print(f"  info     {n} kCommandBuffer thunks "
              f"({'as decided' if n == 0 else 'unexpected: command buffers are meant to be off'})")

    print(f"\n{problems} problem(s)")
    return 1 if problems else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("flag_file", type=Path)
    p.add_argument("--emit", choices=("xla_flags", "textproto"))
    p.add_argument("-o", "--out", type=Path)
    p.add_argument("--verify", type=Path, metavar="RUN_DIR")
    args = p.parse_args()

    flags = load(args.flag_file)
    if args.verify:
        return verify(flags, args.verify)
    if not args.emit:
        p.error("pass --emit or --verify")
    text = as_xla_flags(flags) if args.emit == "xla_flags" else as_textproto(flags)
    if args.out:
        args.out.write_text(text if text.endswith("\n") else text + "\n")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
