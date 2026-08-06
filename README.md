# MoE training analysis: MI300X and H100

A cross-platform study of where a mixture-of-experts training step spends its time, set
up so that the model definition is a committed artifact rather than a configuration
somebody re-derives per platform.

**The claim this is built to support:** given a byte-identical model definition and
sharding, here is what each compiler and each GPU does with it, and here is where the
step time goes on each. It is deliberately *not* "which platform trains this faster",
which would need a per-platform parallelism search and a much larger review burden.

Read [docs/plan.md](docs/plan.md) for the artifact pipeline and the metadata schema, and
[docs/model-selection.md](docs/model-selection.md) for why the workload is the one it is.

## The workload

DeepSeek-V2-Lite (`deepseek2-16b`) under MaxText: 15.7B parameters, 2.4B active, 27
layers, multi-head latent attention, 64 routed experts at top-6 plus 2 shared experts.
Eight-way expert parallelism on one node, sequence 4096, per-device batch 4, AdamW with
fp32 moments, synthetic data.

Sized by bisecting XLA's own memory report rather than by estimate: **61.19 GiB peak per
device**, against 79.6 GiB usable on an 80 GB H100 and 192 GiB on MI300X. The first
choice was Qwen3-30B-A3B and it does not fit on 8x H100 at any batch size; that config
survives as an MI300X-only workload and as phase two's first target.

## Layout

```
configs/
  common.yml                          every decision about the experiment, not the model
  deepseek2-16b-h100.yml              the primary. The frozen artifact comes from here
  deepseek2-16b-mi300x.yml            inherits the above; overrides run_name and nothing else
  deepseek2-16b-mi300x-headroom.yml   spends MI300X's spare memory. Not comparable across platforms
  qwen3-30b-a3b-mi300x.yml            MI300X only. Does not fit 8x H100
scripts/
  train.py                            runs one config, captures metadata, dumps HLO
docs/
  plan.md                             stages, artifacts, metadata schema, multi-node follow-up
  model-selection.md                  the memory probe series and the model decision
runs/                                 one directory per run, gitignored
```

The config inheritance chain is deliberate. `common.yml` holds parallelism, MoE dispatch,
attention, optimizer and data, so a platform file cannot silently diverge on any of them;
`deepseek2-16b-mi300x.yml` inherits the H100 config wholesale and overrides only
`run_name`. If a platform file grows an override, it needs a comment saying what forced it.

## Running

```bash
python scripts/train.py configs/deepseek2-16b-mi300x.yml
python scripts/train.py configs/deepseek2-16b-h100.yml --steps 30 --profile
python scripts/train.py configs/deepseek2-16b-h100.yml --steps 1 --set per_device_batch_size=8
```

The launcher detects ROCm or CUDA from what answers on the machine, creates a timestamped
run directory, and lands:

| File | What it is |
|---|---|
| `metadata.json` | software stack, GPU inventory, partition modes, topology, firmware, full env, config text and hash |
| `results.json` | per-step times, medians, MFU against both rooflines, sampled clock and power, compile time |
| `device_samples.json` | the raw 1 Hz clock, power and temperature series |
| `maxtext.log` | full stdout |
| `hlo/` | the XLA dump, see below |

The clock and power series is not optional decoration. MI300X settles well below its
boost clock under sustained matmul and is power-limited rather than thermally throttled
when it does, so without it a slow kernel and a small power budget look identical after
the fact. `results.json` reports the series twice, once over the whole run and once
restricted to the stepping window, because averaging over an idle compile phase produces
a number that is worse than none.

## What the HLO dump gives you

`--xla_dump_to` is driven from the launcher rather than through MaxText's `dump_hlo`,
which calls `gcs_utils.upload_dump()` unconditionally and dies with a credentials error
anywhere outside Google Cloud. Doing it ourselves turns out to hand over most of the
artifact pipeline for free. Per compiled `jit_train_step` module:

| Artifact | Stage it serves |
|---|---|
| `jit_train_step_<ts>/module.mlir` | the StableHLO PJRT received. Stage 1 |
| `*.before_optimizations.txt` | the replay input `hlo_runner_main` consumes. Stage 1 |
| `*.after_spmd_partitioner.txt` | post-partitioning, with collectives materialised |
| `*_after_optimizations.txt` | fusion, layout and async collective placement. Stage 2 evidence |
| `*.autotune_results.pbtxt` | the autotuner's choices, pinned. Dumped on ROCm despite `xla.proto` marking the standalone dump flag CUDA-only |
| `*.gpu_target_config.pbtxt` | the target description deviceless compilation needs |
| `*.debug_options` | the `DebugOptions` proto, which is the flag set as data rather than a shell string |
| `*-memory-usage-report.txt`, `*-buffer-assignment.txt`, `*-live-range.txt` | peak memory and where it went. This is what sized the config |
| `*.ir-with-opt.ll`, `*.thunk_sequence.txt` | generated code and the launch sequence |

About 14 MB per run at present. The `--xla_dump_hlo_module_re` filter restricts the HLO
modules but not the PJRT-level `jit_*/` directories, so the dump still picks up
initialisation and metric jits; tightening that is a to-do.

## Status

Done: model chosen and validated against measured memory, config tree, launcher with
metadata and sampling, HLO dump confirmed to contain every artifact the plan calls for.
DeepSeek-V2-Lite runs on 8x MI300X at 1850 ms per step and 145.4 TFLOP/s per device,
reproducing to a tenth of a percent across two runs.

The sampler has already earned its place: during the measured steps the card holds about
1390 MHz and sits on its 750 W cap, well under the 1590 MHz a sustained dense matmul
settles at. That moves the achievable roofline for this workload from 990 to about
865 TFLOP/s and the MFU from 14.7% to 16.8%, on the denominator alone.

`runs/` holds exactly one run, `20260806-113833-deepseek2-16b-mi300x`, from
`configs/deepseek2-16b-mi300x.yml`. That is the MI300X half of the controlled
comparison. Sizing probes for other models and batch sizes were run and deleted; they
are not part of the comparison and each is 14 to 20 MB of HLO.
[docs/model-selection.md](docs/model-selection.md) records their numbers and the command
to regenerate any of them.

Not done: **no profiling of any kind has run yet.** No `rocprofv3`, no Nsight, and not
even an XProf capture: `profiler` is empty in `common.yml` and `--profile` has never
been passed, so every run so far is HLO, logs, metadata and the device sample series and
nothing else. The approach is decided and written up in
[docs/plan.md](docs/plan.md#profiling-three-passes-one-tool-each-never-two-at-once):
XPlane first and as the only cross-platform basis, then separate per-platform kernel
traces, then counter tools on isolated kernels, never two tools in one process.
Nothing has run on H100 either, so the H100 config is sized from MI300X
buffer assignment and is unverified on the target. `jax.export` has not been exercised,
so Stage 1's StableHLO artifact is currently the incidental `module.mlir` from the dump
rather than a versioned portable artifact. No replay through `hlo_runner_main`, and none
of the day-one de-risking items in [docs/plan.md](docs/plan.md) have been worked
through.
