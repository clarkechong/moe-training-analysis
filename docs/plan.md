# Frozen-frontend cross-platform training analysis: plan

Draft, 6 August 2026.

**The claim this project is designed to support:** given a byte-identical model
definition and sharding, here is what each compiler and each GPU does with it, and here
is where the step time goes on each. It is deliberately *not* "which platform trains
this model faster", because that would require a per-platform parallelism search and a
much larger review burden.

**The workload is DeepSeek-V2-Lite**, 15.7B total and 2.4B active, MLA plus 64 routed
experts at top-6 and 2 shared experts, at per-device batch 4 and sequence 4096. See
[model-selection.md](model-selection.md); the short version is that it peaks at
61.19 GiB per device against 79.6 GiB of usable H100 HBM, and that the first choice
(Qwen3-30B-A3B) turned out not to fit on 8x H100 at any batch size.

## Two corrections to the four-step sketch

**1. StableHLO and `.before_optimizations.txt` are different artifacts, and you need
both.** StableHLO is the MLIR-dialect portable artifact that `jax.export` serializes,
and it is the one with a compatibility guarantee (6 months backward, per the JAX export
docs). `*.before_optimizations.txt` is XLA's own HLO text, produced *after* lowering out
of StableHLO, and it has no cross-version stability guarantee at all.

They are not interchangeable, and the replay tool forces the issue:
`hlo_runner_main --input_format` accepts only `text`, `proto_text`, `proto_binary`,
`snapshot_proto_binary`, `unoptimized_snapshot_proto_binary` and
`unoptimized_snapshot_proto_text`. There is **no MLIR/StableHLO input format**.
(`--compile_as_stablehlo` goes the other way: it converts an HLO input *to* StableHLO
before handing it to PjRt.)

So: StableHLO is the archival checkpoint, pre-optimization HLO is the runner-ready
rehydration of it, and a committed script plus a hash check keeps the two honest.

**2. Replaying optimized HLO is supported, and it is better than I said earlier.**
`hlo_runner_main` has `--run_xla_backend_only`, documented as "Call only XLA's
RunBackend during the compilation. This is used to run a post-optimization HLO module
(dumped as `xxx.after_optimizations.hlo.xxx`)". Paired with
`--is_spmd_partitioned_module` (which also disables all HLO passes and sets
`use_spmd_partitioning`), you can replay a post-optimization, post-partitioning module
directly.

This matters more than it looks. GPU autotuning happens in the HLO optimization
pipeline, so the autotuner's choices are already baked into the `after_optimizations`
module's backend configs. Replaying that module therefore skips autotuning entirely and
is deterministic: the autotuner ran once, on the node, and its decisions are now a
committed artifact you can read. That gives the reproducibility the plan was reaching
for without any of the brittleness of a serialized executable.

Keep both paths, because if they disagree that is itself a finding:

- **Path A, cold:** pre-optimization HLO in, full pipeline including autotuning, profile.
  This is what a real run does.
- **Path B, pinned:** committed `after_optimizations` HLO in with
  `--run_xla_backend_only --is_spmd_partitioned_module`, profile. Deterministic,
  and the A/B against Path A bounds how much of your number is autotuner variance.

## Stages

### Stage 0: workload source (committed, platform-neutral)

- MaxText pinned by commit, recorded as a submodule or a vendored tree plus patch series.
- The config as a file, not a command line.
- `export.py`: builds the train step, calls `jax.export.export(...)` under an explicit
  `Mesh`, writes the artifacts in Stage 1.
- One decision to make explicitly and write down, because it determines whether one
  frozen module can serve both platforms:

  **Attention.** A fused-attention config (`cudnn_flash_te`) emits a platform-specific
  custom call, and the target differs between the NVIDIA TE/cuDNN path and AMD's TE
  port. `jax.export` will also refuse to serialize custom call targets outside its
  guaranteed-stable list without `DisabledSafetyCheck.custom_call(...)`. AMD's own
  `hlo_eval_tools` sidestepped this: their committed `jit_train_step` module contains
  only `Sharding` and `xla.sdy.FuncResultSharding` custom calls and 49 plain `dot` ops,
  i.e. XLA-native attention, at sequence 2048. The options are (a) XLA-native attention
  and one portable module, giving up realism; (b) two modules, one per platform, plus a
  committed diff proving the delta is only the attention call; (c) multi-platform export
  (`platforms=['cuda','rocm']`), which needs both plugins' lowering rules available in
  one process. Recommend (b), and publish the diff.

- Also decide up front: bf16 only for the shared module. fp8 cannot be shared, because
  `float8_e4m3fnuz` and `float8_e4m3fn` are different types in the module. fp8 becomes a
  per-platform variant, not a frozen one.

- Freeze a small **matrix** (2 to 4 sharding configs), not a single config. The optimal
  sharding is platform-specific, and one frozen config silently handicaps one side.

### Stage 1: frozen frontend (committed, one set per config in the matrix)

| Artifact | Purpose |
|---|---|
| `<cfg>.stablehlo.bin` | `Exported.serialize()`. The archival checkpoint. |
| `<cfg>.stablehlo.mlir` | Human-readable, diffable, review artifact. |
| `<cfg>.before_optimizations.txt` | Runner-ready HLO. Rehydrated from the above. |
| `<cfg>.manifest.json` | sha256 of each of the above, plus the Stage 0 metadata. |

Assertions to run in CI on this stage:

- Every custom call target in the module is either on `jax.export`'s guaranteed-stable
  list or explicitly listed in the manifest as an accepted exception, with a reason.
- `num_partitions` matches the intended device count.
- The Shardy mesh in `frontend_attributes` matches the intended axis assignment.
- Zero collectives present. Pre-partitioning modules should have none; the partitioner
  inserts them at replay. If collectives appear, you froze the wrong stage.
- Parameter donation survived, visible as `input_output_alias={... may-alias}` on the
  module header. Without it the memory profile will not match a real run.

### Stage 2: per-platform compile on the node (committed outputs)

One invocation per platform per config, `--compile_only`, with `--xla_dump_to`.

Commit:

- `after_optimizations` HLO text (this is the evidence: fusion decisions, layout
  assignment, async collective placement, which GEMMs went to a library vs codegen)
- buffer assignment / memory usage summary
- the generated code as text: PTX on NVIDIA, amdgcn ISA on ROCm
- autotune results. `--xla_gpu_dump_autotune_results_to` and
  `--xla_gpu_load_autotune_results_from` are documented in `xla.proto` as **CUDA only**;
  `--xla_gpu_per_fusion_autotune_cache_dir` carries no such note. Verify which works on
  ROCm on day one, because if the per-fusion cache works it is the single most valuable
  determinism artifact in this project.
- compile wall time and peak host RSS during compile (this is a real operational number
  and nobody publishes it)
- the full metadata record below

### Stage 3: replay and profile on the node

Runner flags that matter, with the reasoning:

- `--num_partitions=8 --use_shardy_partitioner`. JAX lowers with Shardy, so the module
  carries `xla.sdy.*` calls and the GSPMD path `RET_CHECK`s on them.
- `--hlo_argument_mode=use_random_normal_inputs --random_seed=<fixed>`. **Not
  `uninitialized`.** Uninitialized buffers are fine for dense GEMMs and wrong for MoE,
  where routing is data-dependent and garbage router logits give an unrepresentative
  expert distribution. A fixed seed makes it reproducible.
- `--num_repeats=<>=20>`, warmup skipped by the runner. Two repeats is one measured
  execution and is not enough.
- `--profile_execution --append_profile_to_csv_file=<path>` for the per-module timing row.
- `--xla_gpu_dump_xspace_to=<dir>`. The runner can dump XSpace directly, which means the
  existing `tools/parse_xplane.py` (phase breakdown, scope breakdown, overlap and hidden
  fraction) works on runner output unchanged. Verify this path works on ROCm early;
  `xla_gpu_rocm_max_trace_events` existing in `xla.proto` suggests it is wired up.
- `--output_mode=not_return_outputs` to drop the device-to-host copy from the timing.
- `--debug_options_file=<path>`. Commit a serialized `DebugOptions` proto rather than a
  shell string of `XLA_FLAGS`. Documented precedence is
  command-line flags > `XLA_FLAGS` > `debug_options_file` > defaults, so pick one channel
  and record it as data.
- Do **not** use `--while_execution_count` on a training step: flattening the
  scan-over-layers while loop changes the work being measured.
- Note `--enable_mock_nccl` and `--run_single_shard_id` exist for simulating multi-host.
  Useful later for projections, but mock collectives mean the communication timing is
  fabricated, so it can never appear in a measured claim.

#### Profiling: three passes, one tool each, never two at once

**Decided.** Profiling happens in three separate passes over the same config. The tools
are never combined in one process, and only the first pass produces numbers that may be
compared across platforms.

**Pass 1, and the only cross-platform one: `jax.profiler` / XPlane, both platforms.**
Set `profiler: xplane` with `skip_first_n_steps_for_profiler: 10` and
`profiler_steps: 5`, or `--xla_gpu_dump_xspace_to` under the replay harness. XSpace is
the only artifact with the same schema, the same HLO op attribution and the same event
structure on both backends, so it is the only one on which an apples-to-apples
comparison can be built. The whole first-pass deliverable is computable from it: phase
breakdown, scope breakdown, collective timing, overlap and hidden fraction, idle
fraction. A working implementation of all of that already exists in the sibling project
at `scale-your-amd/tools/parse_xplane.py` and should be ported rather than rewritten;
this repository does not have it yet.

**Derive every number from the raw events, never from XProf's summary pages.** This is
not a stylistic preference. On ROCm, verified against `rocm/jax-training:maxtext-v26.5`
with XProf 2.23.0 on 8x MI300X in SPX/NPS1: the Overview page reports
"No step time measured" because device events carry no `group_id` and
`StepTraceAnnotation` does not fix it; Roofline reports a peak of 0 GFLOP/s
(`Unsupported device vendor AMD`); TensorCore utilization reads 0 because the
kernel-name classifier only knows NVIDIA patterns; op times are summed across devices
without normalising, so eight GPUs read 7.07x; HBM bandwidth reads exactly half.
**All of those work correctly on NVIDIA.** Reading dashboards on one side and computing
by hand on the other builds the asymmetry into the methodology, and the comparison stops
meaning anything. Same code, both platforms, raw events.

One consequence to solve during pass 1: with no `group_id` on AMD there is no device
step timeline at all, so step boundaries have to come from elsewhere, most likely
MaxText's per-step log lines plus the known `profiler_steps` count.

**Pass 2, per-platform, a separate run: kernel trace.** `rocprofv3 --kernel-trace
--stats` on MI300X, Nsight Systems (or MaxText's `profiler: nsys`) on H100. Not
escalation-only, and not conditional on pass 1 finding something, because XPlane has a
guaranteed blind spot rather than a possible one: XProf's Kernel Stats reports occupancy,
registers per thread and LDS as zero for every kernel on ROCm because the collector never
writes those fields, and a previous Llama 3 capture had 5.1% of device kernel time in
kernels with an *empty* Op Name. Pass 2 resolves the unnamed kernels, provides the symbol
join for register and LDS figures, and cross-checks total kernel time against a
vendor-native timeline. Its outputs are per-platform diagnosis and never a cross-platform
number, because the two tools do not share counter definitions.

**Pass 3, targeted and last: `rocprof-compute` and `ncu`, on isolated kernels.** Both
replay each kernel several times to collect every counter set, which is slow and
unwieldy against a whole scanned-MoE training step. They belong on a single kernel named
by passes 1 and 2, ideally extracted and run standalone; `hlo_runner_main` fed a single
module is the natural way to do that.

**Why the tools are never combined in one process.** CUPTI permits exactly one
subscriber per process, JAX's CUDA profiler is a CUPTI client and so is Nsight Systems'
CUDA tracing, so that pair conflicts by construction. `rocprofiler-sdk` has the same
single-session design and XLA's ROCm collector sits on top of it; verify the exact
behaviour on your build, but expect the same conflict.

**And even where it works, it would be the wrong measurement.** `rocprofv3` serialises
kernel dispatches when collecting counters, and serialisation destroys concurrency.
Overlap and hidden fraction are the headline metrics of this project, so a counter run
and an overlap run are mutually exclusive views of the same execution. Pure
`--kernel-trace` does not serialise and is safe, which is why pass 2 is restricted to it.

**Separate runs are fine here because the workload is stable.** Median-to-mean step gap
runs 0.03% to 0.26%, and two runs of the identical config reproduced to 145.3 against
145.4 TFLOP/s per device. Nothing is lost by profiling twice.

**Two operational notes.** Profiling perturbs timing, which perturbs the power and clock
envelope, and this workload already sits on its 750 W cap at about 1390 MHz: keep the
sampler running during profiled runs, and quote step time from the unprofiled run rather
than the traced one. And keep captures to 3 to 5 steps; five steps of a dense 8B model on
eight devices was already 28 MB of xplane plus 12 MB of `trace.json.gz`, and the
`rocprofv3` SQLite output is larger.

**Command buffers.** AMD's own suite disables them globally
(`--xla_gpu_enable_command_buffer=`) to dodge a `RocmCommandBuffer::LaunchGraph` SIGSEGV
in `libamdhip64` on ROCm 7.2.4. If you have to do the same, note that NVIDIA runs with
them on by default, so leaving them off on one side only is a launch-overhead asymmetry
baked into every number. Either disable on both and say so, or fix/avoid the crash.

### Stage 4: analysis

From pass 1, and therefore comparable across platforms:

- Per-platform MFU against a per-platform roofline you compute yourself, stating the
  clock the denominator assumes. Not vendor peak numbers, and not XProf's, which reports
  zero for AMD. The clock is per-workload, not per-part: this MoE step holds about
  1390 MHz where a sustained dense matmul settles at 1590, which moves the achievable
  peak from 990 to roughly 865 TFLOP/s and the MFU by two points on the denominator alone.
- Phase and scope breakdown from XSpace, always reported alongside the overlap /
  hidden-fraction figure. A collective share without an overlap figure is not
  interpretable: 19% exposed and 12% hidden means something completely different from
  11.6% share with 74% hidden.
- Optimized-HLO diff between platforms as a first-class deliverable: fusion counts,
  where each backend placed async collective start/done, which dots became library calls.
- Compile time and autotune time per platform.

From passes 2 and 3, and therefore per-platform only:

- What the kernels XPlane leaves unnamed actually are, and what share of the step they
  hold.
- Occupancy, register and LDS figures, which XProf reports as zero on ROCm.
- Counter-level explanations for any specific kernel the pass-1 diff flags.

These may be used to explain a difference that pass 1 established. They may not be used
to establish one, because `rocprofv3` and Nsight do not share counter definitions.

## Metadata schema

One `run.json` per invocation, plus a raw sample series. Collect programmatically; a
field you have to remember to fill in is a field that will be wrong.

### Identity

- `run_id` (ULID), UTC timestamp, local timestamp with timezone, operator, hostname
- `harness_git_sha` + dirty-tree flag; `maxtext_commit`; patch series hash
- sha256 of every input artifact consumed (StableHLO, pre-opt HLO, debug options proto,
  autotune cache)
- config name from the matrix, and the stage (compile / replay-cold / replay-pinned)

### Software stack

- container image **digest**, not tag; `/etc/os-release`; `uname -a`; glibc version
- full `pip freeze`, committed verbatim
- jax and jaxlib versions; `jax.export` calling-convention version; StableHLO target
  version used for serialization; whether Shardy or GSPMD lowered the module
- the XLA revision actually linked into jaxlib (for ROCm, the `ROCm/xla` branch and
  commit; upstream, the `openxla/xla` commit)
- ROCm: ROCm release, HIP runtime, HSA runtime, rocBLAS, hipBLASLt, MIOpen, RCCL,
  Tensile, `amdgpu` kernel module version (`/sys/module/amdgpu/version`), `rocminfo` dump
- CUDA: driver version, CUDA runtime, cuBLAS/cuBLASLt, cuDNN, NCCL, Transformer Engine

### Hardware and topology

- GPU model, gfx target / compute capability, count, PCI bus IDs, **serial numbers per
  device** (individual parts vary and you will want to know which one was slow)
- VBIOS and firmware versions (`rocm-smi --showfw`, `nvidia-smi -q`)
- HBM capacity per device; ECC mode and current error counts
- interconnect matrix: `rocm-smi --showtopo` / `nvidia-smi topo -m`, plus link counts and
  per-link speeds (`nvidia-smi nvlink -s`)
- **MI300X compute and memory partitioning mode** (`rocm-smi --showcomputepartition
  --showmemorypartition`): SPX vs CPX and NPS1 vs NPS4 change both the device count and
  the performance envelope. Omitting this makes a result unreproducible.
- **MIG mode on H100** (should be off) and persistence mode
- host: CPU model, `lscpu`, NUMA layout (`numactl --hardware`), RAM, CPU governor
- host BIOS version and the settings that move GPU numbers: IOMMU state (`/proc/cmdline`),
  above-4G decoding, PCIe ACS, SR-IOV
- `num_nodes = 1`, recorded explicitly rather than implied

### Runtime state, sampled

This is the section that usually gets skipped and that decides whether the numbers mean
anything.

- clock policy: whether clocks were pinned, and how (`rocm-smi --setperfdeterminism`,
  `nvidia-smi -lgc` / `-lmc`), with the requested targets
- power cap setting
- sampled at 1 Hz for the duration of the run, raw series committed plus
  min/median/max: SCLK, MCLK, power draw, edge/junction/memory temperature, fan, and any
  throttle-reason bits the tool exposes
- other processes resident on any GPU at start (should be empty; record the process list
  as proof)
- free HBM per device at start

Rationale worth writing into the doc so nobody removes it later: MI300X settles around
1590 MHz under sustained dense matmul, power-limited at 750 W rather than thermally
throttled. Without pinned clocks and a sampled series, "this kernel is slower" is
indistinguishable from "this part had less power budget at that moment", and the
cross-vendor comparison becomes uninterpretable.

### Experiment configuration

- the complete runner argv
- the `DebugOptions` proto (committed as a file, hashed in the manifest)
- the complete environment, dumped and redacted: `XLA_FLAGS`, `NCCL_*`, `RCCL_*`,
  `HSA_*` (including `HSA_XNACK`, `HSA_FORCE_FINE_GRAIN_PCIE`), `HIP_*`,
  `GPU_MAX_HW_QUEUES`, `HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES`
- `num_repeats`, argument mode, random seed, `num_partitions`, partitioner choice
- command buffers on or off, and the reason
- autotune level; autotune cache path and a hash of its contents

### Outputs

- exit status; compiler warnings; compile wall time; peak host RSS
- paths and sha256 of: `after_optimizations` HLO, buffer assignment, PTX/ISA, XSpace,
  rocprof/Nsight traces, timing CSV
- derived numbers with their denominators spelled out: step time, TFLOP/s per device, MFU
  and which clock the roofline assumed, collective share, hidden fraction
- the FLOP count used for MFU and how it was derived

### Session bracketing

Run one reference config first and last in every session and record both. The delta
bounds drift within the session and is the cheapest possible check that nothing moved
underneath you.

## Storage

Rough sizes: a training-step `after_optimizations` HLO is megabytes of text, ISA dumps
tens of megabytes, and an XSpace capture of five steps of Llama 3 8B on 8 devices was
28 MB. Times two platforms, times the config matrix, times every re-run. Put the large
binaries behind git-lfs or an object store with hashes recorded in git, and keep only
text artifacts (HLO, MLIR, metadata, CSVs) in the repo proper. Decide this before the
first commit, not after the repo becomes unclonable.

## Day-one de-risking, in order

Each of these can invalidate a later stage, so spend the day.

1. `jax.export` round-trips a MaxText train step at all. Two layers, tiny shapes.
   Then grep the module for `custom_call` and see what is actually in there.
2. Rehydrate: StableHLO artifact → pre-optimization HLO → `hlo_runner_main --compile_only`
   on both platforms. This is the step where the missing MLIR input format bites.
3. `--xla_gpu_dump_xspace_to` produces a readable XSpace on ROCm, and `parse_xplane.py`
   can consume it.
4. Which autotune-cache mechanism works on ROCm.
5. Whether `--run_xla_backend_only --is_spmd_partitioned_module` actually replays your
   own `after_optimizations` module, and whether its timing matches the cold path.
6. Whether command buffers can stay enabled on your ROCm build.

## Follow-up: multi-node, and the models that need it

Everything above is one node of eight GPUs, and that ceiling is what caps the model at
30B. A second phase should extend the same frozen-module method across nodes over RDMA,
because the interesting frontier models start above a single baseboard and because the
inter-node fabric is where the single-node result stops predicting anything.

**Why it is a genuinely different measurement, not just a bigger one.** Everything the
single-node study measures is intra-node: xGMI on MI300X, NVLink and NVSwitch on H100,
both an order of magnitude faster than the network. Adding nodes introduces a second
tier with different bandwidth, different latency and a different failure surface: eight
400 Gbps NICs per node in AMD's reference architecture, RoCE or InfiniBand, rail-optimised
leaf-spine, and a RDMA stack (libfabric or UCX, and the RCCL or NCCL plugin on top of it)
that has no single-node equivalent. A collective that was free inside the node is not
free across the fabric, and the hierarchical algorithm each library picks becomes the
thing under test.

**What changes in the pipeline.** Very little, structurally, which is the point of
freezing the frontend:

- The frozen module gains a DCN axis. MaxText separates `ici_*` (intra-node) from
  `dcn_*` (inter-node) parallelism, so the natural extension of the single-node config
  is `ici_expert_parallelism=8` unchanged with `dcn_data_parallelism` or
  `dcn_fsdp_parallelism` across nodes. AMD's own Primus recipe already sets
  `dcn_data_parallelism: -1`, so the two-tier layout is the published one.
- `hlo_runner_main` already supports it: `--num_nodes`, `--task_id` and `--address` for a
  real distributed run, one process per node with a coordinator on task 0. The
  `--append_profile_to_csv_file` writer prefixes the task id so each node writes its own
  CSV without collisions on a shared filesystem.
- `--enable_mock_nccl` and `--run_single_shard_id` let you compile and shape-check a
  multi-node module on one node before booking the cluster. Useful for de-risking, but
  mock collectives fabricate the communication timing, so nothing measured that way can
  appear in a result.
- The metadata schema needs a network section it does not have yet: NIC model, firmware
  and driver, port speed and link state per NIC, the RDMA transport (RoCEv2 vs IB) and
  for RoCE the PFC and ECN configuration, switch model and topology, rail assignment of
  GPU to NIC, MTU, and the `NCCL_*` / `RCCL_*` variables that select the network plugin
  and algorithm (`NCCL_NET_PLUGIN`, `NCCL_IB_HCA`, `NCCL_ALGO`, `NCCL_PROTO`,
  `NCCL_CROSS_NIC`). A run without those recorded is not reproducible on anyone else's
  cluster.
- Clock and power pinning matters more, not less, because a straggler node now stalls
  every other node at the next collective. The sampled clock series should be collected
  per node and aligned on a common time base.

**Models this unlocks, in order of how much new architecture they introduce.**

Node counts below are from `16P/8N` bytes per device, which
[model-selection.md](model-selection.md) shows is a lower bound that under-counts by
around 20%. Treat them as "at least this many" and get the real figure from a memory
report before booking anything.

| Model | Params | At least, H100 / MI300X | What it adds over DeepSeek-V2-Lite |
|---|---|---|---|
| `qwen3-30b-a3b` | 30.5B | 2 nodes / 1 node | Nothing architectural, and it already runs single-node on MI300X. The cheapest first multi-node target, and the one that turns the MI300X-only config into a controlled comparison. |
| `deepseek2-236b` | 236B | 6 nodes / 3 nodes | The same architecture as the phase-one baseline at 15x the size. The cleanest possible scaling rung: any difference is scale and fabric. |
| `qwen3-235b-a22b` | 235B | 6 nodes / 3 nodes | 128 experts at top-8 without MLA or shared experts, as a contrast to the DeepSeek line. |
| `llama4-17b-16e` | 107.7B | 3 nodes / 2 nodes | Top-1 routing, interleaved NoPE layers, chunked attention. |
| `deepseek3-671b` | 671B | 14 nodes / 6 nodes | 256 experts plus a shared expert, node-limited routing groups, multi-token prediction. The full frontier architecture, and the first model where routing is deliberately topology-aware. |

`qwen3-30b-a3b` is the right first target because it is already built and already runs
on one MI300X node, so the only new variable is the fabric. `deepseek2-236b` is the more
interesting second one, because it is the phase-one model scaled up with nothing else
changed. `deepseek3-671b` is the eventual destination and the first model whose routing
is explicitly designed around node boundaries, which makes it the one where multi-node
measurement stops being a scaling exercise and starts being the point, but it needs at
least six MI300X nodes before activations and should not shape decisions made now.

**One thing to decide before starting phase two, not during it:** whether the frozen
module is re-exported per node count, or exported once with the DCN axis parameterised.
Re-exporting per node count is simpler and means the artifact set grows linearly with the
cluster sizes you test; it is probably the right answer, but it means "the frozen
frontend" becomes a family rather than a single file and the manifest has to say so.

## Known limits to state in the writeup rather than be asked about

- One node, eight devices. Multi-node changes the collectives, which are in the module.
  `--enable_mock_nccl` can simulate but cannot measure.
- Frozen sharding means neither platform is individually tuned. Hence the matrix, and
  hence reporting per-platform best alongside the controlled comparison.
- If two attention variants are needed, one module is not byte-identical across
  platforms and the diff must be published.
- Replayed modules exclude the input pipeline, host dispatch and checkpointing. That is
  a feature for isolating the compiled artifact and a limitation for any end-to-end
  claim.
- rocprofv3 and Nsight do not share counter definitions, which is why the profiling
  passes are stratified: everything comparable comes from XSpace in pass 1, and the
  vendor tools explain rather than establish. The comparable metric set is wall step
  time, per-kernel duration, collective duration and overlap, and HBM bytes. Anything
  else is per-platform and must be reported as such.
- XProf's derived pages work on NVIDIA and are broken in six documented ways on AMD, so
  every comparable number is computed from raw XSpace events by the same code on both
  sides. If a number in the writeup cannot be traced to that code, it does not belong in
  a comparison.
