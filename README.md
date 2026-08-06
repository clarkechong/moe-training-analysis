# MoE training analysis: finding XLA:ROCm gaps against CUDA

**What this is for:** finding actionable gaps in JAX/XLA on ROCm by comparing against the
CUDA backend on identical input. The working assumption is that ROCm is somewhat behind,
and the output is a ranked list of work items — kernel quality, communication and compute
overlap, scheduler decisions, cost-model calibration — each with an upstream-ready
reproducer attached.

**It is not a benchmark**, and no number in it answers "which platform is faster". The
frozen module exists for *attribution*, not for fairness: byte-identical input to both
backends means a difference in the output is a compiler decision rather than a
configuration artifact, and a compiler decision is something you can go and change.

The deliverable is therefore a **diff**, not a table: two `after_optimizations` modules
from the same input, where every divergence is a candidate work item. See
[docs/plan.md](docs/plan.md) for the pipeline, the deliverables and the ranked hypotheses,
and [docs/model-selection.md](docs/model-selection.md) for why the workload is the one it
is.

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
  models/deepseek-custom.yml          DeepSeek-V2-Lite cut to 5 layers, for the ladder
  tier-1gpu.yml                       5 layers, 1 device, zero collectives. The control
  tier-4gpu.yml                       5 layers, 4 devices, expert parallel
  tier-8gpu.yml                       5 layers, 8 devices, expert parallel
  deepseek2-16b-h100.yml              full 27 layers, 8 devices. Frozen artifact source
  deepseek2-16b-mi300x.yml            inherits the above; overrides run_name and nothing else
  deepseek2-16b-mi300x-headroom.yml   spends MI300X's spare memory. Not comparable across platforms
  qwen3-30b-a3b-mi300x.yml            MI300X only. Does not fit 8x H100
scripts/
  train.py                            runs one config, captures metadata, dumps HLO
docs/
  plan.md                             stages, deliverables, the ladder, metadata, multi-node
  model-selection.md                  the memory probe series and the model decision
  runs.md                             what every run is for and what it showed
runs/                                 one directory per run, selectively tracked
  archive/                            probes, negative A/B results, superseded runs
```

`runs/` is tracked, because the HLO and the StableHLO are the point of the project. Two
heavy and regenerable things are excluded, which takes a run from 19.7 MB to about 9 MB:
LLVM IR (`*.ll`, 6.5 MB per run, recoverable by recompiling the tracked
`before_optimizations` module) and the per-value buffer-assignment dump (2.5 MB, whose
readable summaries are tracked). Profiler output is excluded up front as well, since a
five-step XSpace capture on eight devices runs to 28 MB and belongs behind git-lfs. See
`.gitignore` for the measured breakdown, and force-add anything a specific investigation
needs.

## The device-count ladder

The same 5-layer model runs at 1, 4 and 8 devices so that codegen gaps and communication
gaps can be told apart. One device has no collectives at all, so a platform difference
there is kernels, fusion, layout or library dispatch; anything that only appears at 4 or 8
is communication or the scheduling around it. Measured on MI300X:

| Rung | Step | TFLOP/s/device | Clock | MFU at that clock | Peak per device | Collective starts |
|---|---|---|---|---|---|---|
| 1 GPU | 381 ms | 174.4 | 1640 MHz | 17.1% | 64.58 GiB | 0 |
| 4 GPU | 430 ms | 154.3 | 1710 MHz | 14.5% | 27.73 GiB | 57 |
| 8 GPU | 399 ms | 166.3 | 1910 MHz | 14.0% | 21.47 GiB | 57 |

The 49 ms between 1 and 4 devices is the cost of introducing communication, isolated, and it
is not extractable from an 8-device capture on its own.

The MFU column is normalised against the peak at each rung's own measured clock, and it has
to be: read raw TFLOP/s and the 8-device rung looks more efficient than the 4-device one,
when in fact it simply held a higher clock. Normalised, efficiency falls monotonically as
devices are added, which is what communication overhead should look like. `docs/plan.md` has
the caveat on the 4-to-8 rung and the reason this configuration turns out to contain no
all-to-all at all.

Run a rung with `--devices`, which sets the visibility mask and scopes the sampler to the
cards in use:

```bash
python scripts/train.py configs/tier-1gpu.yml --devices 1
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

**DeepSeek-V2-Lite now also runs on 8x H100**, under MaxText `release/v26.6` in NVIDIA's
`nvcr.io/nvidia/jax:26.05-maxtext-py3`. The config's sizing is confirmed on the target:
XLA reports 61.12 GiB peak per device against the 61.19 GiB predicted from the MI300X
buffer assignment. Normalised against each part's own roofline, H100 is 1.39x more
efficient at one device, 1.71x at four and at parity at eight, and is behind only on the
full-depth config, where a depth sweep locates a threshold between 21 and 39 GB per device
past which efficiency halves and then stays flat. None of it is a cross-platform claim
yet, because the MI300X side is still on v26.5.

`runs/` holds the results those findings rest on; `runs/archive/` holds probes, negative
A/B results and superseded runs. [docs/runs.md](docs/runs.md) says what every one of them
is for, what it showed, and how the H100 runs were invoked. Sizing probes for other models
and batch sizes were run and deleted; they are not part of the comparison and each is 14 to
20 MB of HLO. [docs/model-selection.md](docs/model-selection.md) records their numbers and
the command to regenerate any of them.

Two MaxText traps found and worked around, both recorded in the files that hit them.
`dump_hlo` always tries to upload to GCS, so the launcher drives `--xla_dump_to` itself.
And configuration resolves as `merge(base_yml_chain, model_config, cli_overrides)`, so an
architectural key set in one of our config files is *silently* overwritten by the model
config: `base_num_decoder_layers: 5` in a tier file resolved to 27, which is why the layer
count lives in `configs/models/deepseek-custom.yml` instead. MaxText's own
`gpu/models/mixtral_8x1b.yml` appears to have exactly that bug.

Profiling has started, barely: two pass-1 XPlane captures exist, at 4 and 8 devices on
H100 under v26.5, and they are what identified the collective and overlap behaviour at
eight devices. No `rocprofv3`, no Nsight, nothing on MI300X, and no capture on v26.6. The
approach is decided and written up in
[docs/plan.md](docs/plan.md#profiling-three-passes-one-tool-each-never-two-at-once):
XPlane first and as the only cross-platform basis, then separate per-platform kernel
traces, then counter tools on isolated kernels, never two tools in one process.
`jax.export` has not been exercised,
so Stage 1's StableHLO artifact is currently the incidental `module.mlir` from the dump
rather than a versioned portable artifact. No replay through `hlo_runner_main`, and none
of the day-one de-risking items in [docs/plan.md](docs/plan.md) have been worked
through.
