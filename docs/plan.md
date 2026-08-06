# Frozen-frontend cross-platform training analysis: plan

Draft, 6 August 2026.

**What this project is for.** Finding actionable gaps in JAX/XLA on ROCm by comparing
against the CUDA backend on identical input. The working assumption is that ROCm is
somewhat behind, and the output is a ranked list of work items with an upstream-ready
reproducer attached to each: kernel quality, communication and compute overlap, scheduler
decisions, cost-model calibration.

**It is not a benchmark, and no number in it answers "which platform is faster."** The
frozen module exists for *attribution*, not for fairness. Byte-identical input to both
backends means a difference in the output is a compiler decision rather than a
configuration artifact, and a compiler decision is something you can go and change.

**The workload is DeepSeek-V2-Lite**, 15.7B total and 2.4B active, MLA plus 64 routed
experts at top-6 and 2 shared experts, at per-device batch 4 and sequence 4096, run at
three device counts. See [model-selection.md](model-selection.md) for the sizing; the
short version is that the full 27-layer model peaks at 61.19 GiB per device on eight
devices against 79.6 GiB of usable H100 HBM, and that the first choice (Qwen3-30B-A3B)
turned out not to fit on 8x H100 at any batch size.

## Deliverables

Naming these up front because the temptation is to produce a performance table, and a
performance table is not useful to someone whose job is fixing the compiler.

**Primary: the optimized-HLO diff.** Two `after_optimizations` modules from
byte-identical pre-optimization input. Every divergence is a compiler decision that went
differently on ROCm, and therefore a candidate work item: a fusion that did not happen,
a collective the latency-hiding scheduler left synchronous, a dot that fell back to a
library call where the other backend generated Triton, a differing layout assignment.
This is the artifact, not a supporting exhibit.

**Secondary: the per-op paired table.** A join on `hlo_op` across the two XPlane
captures, giving each op's duration on both platforms. The frozen module is what makes
the op names correspond, and therefore what makes the join meaningful at all.

**Output: a ranked work list**, sorted by roofline-normalised gap weighted by each op's
share of step time, each row carrying the module, the flag set and the device count
needed to reproduce it in isolation.

## The device-count ladder

**Every experiment runs at 1, 4 and 8 devices on the same model at the same depth**, and
this is the design decision that does the most work in the whole project.

The reason is attribution. A single 8-GPU capture cannot separate "the kernels are slower
on ROCm" from "the collectives are slower on ROCm", because both are in it and both land
on the same timeline. Running the identical model on one device removes communication
entirely, so the ladder splits the two:

```
1 GPU        no RCCL, no NCCL, no async collectives, no scheduling decisions
             -> every platform gap here is codegen: kernels, fusion, layout, library dispatch

1 -> 4       the cost of introducing collectives at all
             -> a gap that appears only here is RCCL, the latency-hiding scheduler,
                or the cost model driving it

4 -> 8       how that cost scales with participant count
             -> catches a bad algorithm choice or mis-tuned threshold that looks fine
                at either count in isolation
```

**What is held fixed across the ladder, and why each one matters.** The model, the layer
count, the per-device batch and the remat policy. Per-device compute is therefore constant
and the only thing changing is device count and the expert-parallel degree. Change the
depth and you have altered the work rather than the sharding; change the per-device batch
and you have introduced a confound; change the remat policy and you have changed the FLOP
count via recompute.

**Depth is set by the one-GPU tier, and it is set by truncation rather than substitution.**
Five layers of the real DeepSeek-V2-Lite, not a different smaller model. This is MaxText's
own idiom: `src/maxtext/configs/gpu/models/mixtral_8x1b.yml` is `mixtral-8x7b` with
`base_num_decoder_layers` cut to 5, and `8x2b` is the same at 10. Truncation keeps every
kernel at its real shape, so a per-kernel result at one GPU transfers directly to the
deeper tiers. Substituting a genuinely smaller model would change `emb_dim`, the expert
count and `moe_mlp_dim`, and the per-op join across tiers would be meaningless.

**The MoE kernels are still exercised at one GPU**, which is the non-obvious benefit. All
64 experts are local, so the router, the dispatch and the expert GEMM all run; only the
communication is absent. Verified: the one-device module holds twelve
`bf16[64,2048,1408]` expert GEMMs and zero collectives of any kind. That splits "the MoE
kernels are slow" from "the MoE communication is slow", and those have different owners
and different fixes.

**Measured on MI300X, all three rungs, 5 layers, per-device batch 4 at sequence 4096, 12
measured steps each:**

| Rung | Step | TFLOP/s/device | Clock | MFU at that clock | Peak per device | Experts/device | Collective starts |
|---|---|---|---|---|---|---|---|
| 1 GPU | 381 ms | 174.4 | 1640 MHz | **17.1%** | 64.58 GiB | 64 | **0** |
| 4 GPU | 430 ms | 154.3 | 1710 MHz | **14.5%** | 27.73 GiB | 16 | 57 |
| 8 GPU | 399 ms | 166.3 | 1910 MHz | **14.0%** | 21.47 GiB | 8 | 57 |

**1 to 4 costs 49 ms of step time and 20.1 TFLOP/s per device**, which is the price of
introducing communication, isolated. That is the number the ladder exists to produce and it
is not extractable from an 8-device capture alone.

**The clock column is why the roofline has to be derived rather than assumed, and this is a
worked example of the rule.** Read the raw TFLOP/s and the 8-device rung looks *more*
efficient than the 4-device one, 166.3 against 154.3. It is not: it held 1910 MHz where the
4-device rung held 1710, and once each is measured against the peak at its own clock the
efficiency declines monotonically as devices are added, 17.1% to 14.5% to 14.0%, which is
what communication overhead should look like. **A fixed denominator inverts the conclusion.**

The clocks themselves are the opposite of intuition and worth noting: the single-device rung
runs the *lowest* clock at 1640 MHz and the highest power at 480 W median with 751 W peaks,
because one card is doing all the work and reaches its cap; spread over eight, each card is
lightly enough loaded to boost to 1910 MHz at 239 W.

**4 to 8 is 31 ms faster, and that needs a caveat rather than a celebration.** The
collective *count* is identical at both rungs, so only message size and participant count
change, which is what was wanted. But the expert-parallel degree also sets how many experts
live on each device, 16 against 8. Per-device expert FLOPs are unchanged, because the global
token count grows with the device count, but the GEMM shapes differ
(`bf16[16,2048,1408]` against `bf16[8,2048,1408]`) and kernel efficiency with them. **So the
4-to-8 delta is communication scaling plus a GEMM-shape change, not communication alone.**
If that needs separating, build a second ladder that holds the expert count fixed by using
FSDP rather than expert parallelism, so all 64 experts stay local at every rung and only
weight-gathering communication is added.

**And a correction to the premise worth knowing about: this configuration contains no
all-to-all.** The collectives are all-gather, all-reduce and reduce-scatter. The dense
one-hot dispatch path keeps the `expert` mesh axis on the MoE batch dimension
(`moe_dispatch_no_expert_sharding: false`, the default), so dispatch is an all-gather of the
full expert set rather than an all-to-all, which is why the sharded modules carry both
`bf16[16,2048,1408]` and `bf16[64,2048,1408]` expert weights. **The configuration both
vendors publish does not exercise MoE all-to-all at all.** Getting it needs
`moe_dispatch_no_expert_sharding: true` or the sparse path, and that belongs in the matrix
as its own axis.

**Near-term availability.** Only 4x H100 is on hand, so the 1- and 4-device tiers are the
cross-platform comparisons that can run today and the 8-device tier is MI300X-only for
now. Run it anyway: the MI300X 4-to-8 curve is useful on its own and it is what the H100
curve gets checked against later. The full 27-layer 8-GPU config
(`deepseek2-16b-*.yml`) stays as the realistically-sized workload, but it has no
cross-platform counterpart until 8x H100 appears, so nothing from it may be quoted
comparatively yet.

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

#### Normalise by roofline. Never compare raw time

**This is the rule that decides whether the analysis finds anything.** MI300X has about
1.32x H100's bf16 matrix peak (1307 against 989 TFLOP/s) and about 1.58x its HBM
bandwidth (5.3 against 3.35 TB/s). So on identical work:

```
equal wall time on a compute-bound kernel   ~= 30% software deficit on ROCm
equal wall time on a memory-bound kernel    ~= 60% software deficit on ROCm
```

**A raw-time comparison therefore flatters ROCm and hides the best opportunities.** Every
per-op comparison is expressed as achieved fraction of that op's own roofline on each
platform, with the op classified compute- or memory-bound from its own shapes. The ranked
work list sorts on the gap in that fraction, weighted by the op's share of step time, so
that a large gap on a negligible kernel does not outrank a small gap on the dominant one.

The roofline denominator is per-workload, not per-part. This MoE step holds about
1390 MHz where a sustained dense matmul settles at 1590, moving the achievable peak from
990 to roughly 865 TFLOP/s and the MFU by two points on the denominator alone.

#### Cost-model residuals

**Probably the highest-leverage single target, because one fix moves every scheduling
decision rather than one kernel.** XLA's GPU latency-hiding scheduler and its fusion
choices run off analytical performance estimators. If those are calibrated against NVIDIA
and mis-predict on gfx942, every decision downstream is subtly wrong.

The experiment is direct: dump the scheduler's predicted times, join them against measured
XPlane durations for the same ops, and the residuals *are* the calibration error. Compare
against `xla_gpu_enable_analytical_sol_latency_estimator` as a second opinion.

#### Overlap consistency, not just overlap share

Prior captures show Mixtral at 8-way expert parallelism with 19% collective share and only
12% of it hidden, against DeepSeek-V2 at 11.6% share with 74% hidden. **The
inconsistency is the signal**, not either number: a mis-calibrated latency estimate is
exactly what produces good overlap on one model and poor overlap on another. Read this
against the device ladder, since a hiding failure that appears at 4 devices and worsens at
8 points at the algorithm choice rather than at the estimate.

#### Diff taxonomy

Classify every optimized-HLO divergence and count the classes. The counts are the shape of
the gap and they are what a triage conversation needs:

- fusion decisions that differ
- layout assignments that differ
- async collective start/done placement
- library call versus generated code for the same dot
- anything present on one platform's module and absent from the other

#### Per-platform, from passes 2 and 3

What the kernels XPlane leaves unnamed actually are and what share they hold; occupancy,
register and LDS figures, which XProf reports as zero on ROCm; counter-level explanations
for a specific kernel the pass-1 diff already flagged.

**These explain a difference. They cannot establish one**, because `rocprofv3` and Nsight
do not share counter definitions.

#### Compile and autotune time

Reported per platform, per tier. Prior runs showed 168 s of non-step time for DeepSeek-V2
against 69 s for Llama 3 8B, which is an operational cost nobody publishes and a plausible
place for ROCm to be losing badly without anyone noticing.

### Where to look first: ranked hypotheses

Not conclusions. These are the candidates the analysis above is designed to confirm or
kill, ordered by leverage rather than by confidence.

**1. Cost-model calibration on gfx942.** Broad leverage: one fix affects every fusion and
scheduling decision. Evidence for looking: the overlap inconsistency above, and the
tensor-parallel result below.

**2. MoE dispatch.** `jax.lax.ragged_dot` measured at 1.6% MFU and 60.7 s/step, and
`megablox: true` silently selecting a TPU Pallas kernel that runs in interpret mode on a
GPU mesh with no config validator objecting. Both already identified, both unowned, and
both enormous. The one-GPU tier isolates these from the all-to-all.

**3. RCCL algorithm and threshold selection against NCCL.** Including the measured
212 GB/s that activation-sized tensor-parallel messages actually reach against the
320 GB/s the cost model assumes, which is what made tensor parallelism 1.7x worse than
pure FSDP on MI300X. The 4-to-8 rung of the ladder is the instrument for this.

**4. Command buffers.** HIP graphs crash in `RocmCommandBuffer::LaunchGraph`, so launch
overhead is never amortised on ROCm while NVIDIA gets that win by default. Fixing the
crash is worth whatever the launch overhead is; until then, every comparison has to
disable them on both sides to stay honest.

**5. Library versus Triton dispatch.** Which dots reach hipBLASLt/Tensile and which get
generated code, and whether the tile choices are competitive. A 4096-cubed bf16 GEMM in
isolation reaches 93% of the achievable roofline with one workgroup per compute unit
because the chosen tile uses 97% of available LDS, which is a deliberate trade and worth
knowing whether it is the right one at the shapes this model actually uses.

**6. Compile and autotune cost**, as above.

### What is deprioritised, and why

**The capacity study.** Whether MI300X's 192 GiB is worth anything to a buyer is a
purchasing question and it produces no work items for a compiler engineer.
`deepseek2-16b-mi300x-headroom.yml` stays and is cheap to run, but it does not compete for
attention.

**The narrow version that is worth keeping is compiler-shaped rather than
throughput-shaped:** are XLA's memory-sensitive heuristics — rematerialisation scheduling,
buffer assignment, async-collective slicing — making worse decisions on ROCm when given
more headroom, because they are tuned against smaller HBM? That is fixable. "Larger batch
is faster" is not.

## Metadata schema

One `run.json` per invocation, plus a raw sample series. Collect programmatically; a
field you have to remember to fill in is a field that will be wrong.

**What this is for, given the goal.** Not defending a published benchmark against
challenge. Two concrete uses: re-running a config after a compiler change to see whether a
fix actually landed, and attaching a reproducer to an upstream issue or PR. The second is
why the detail level is worth it — "here is the module, here is the flag set, here is the
device count, here is what the CUDA backend does with the same input" is exactly what an
XLA reviewer needs and almost never gets.

### Identity

- `run_id` (ULID), UTC timestamp, local timestamp with timezone, operator, hostname
- `harness_git_sha` + dirty-tree flag; `maxtext_commit`; patch series hash
- sha256 of every input artifact consumed (StableHLO, pre-opt HLO, debug options proto,
  autotune cache)
- config name from the matrix, the device count (the ladder rung), and the stage
  (compile / replay-cold / replay-pinned)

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

**Match ROCm/xla's artifact format where it is cheap to do so.**
`perf_tools/hlo_eval_tools` on the `rocm-dev-infra` branch exists for exactly this kind of
per-module regression tracking: checked-in `before_optimizations` modules, replayed through
`multihost_hlo_runner`, timings appended to a dated CSV per model and workload. Aligning
with it means findings from this project are adoptable by the team that would merge the
fixes, rather than arriving in a private format. Two things worth knowing about it: its
`--hlo_argument_mode=uninitialized` default is wrong for MoE, because routing is
data-dependent and garbage router logits give an unrepresentative expert distribution; and
its 8-GPU MaxText training modules all SIGSEGV at execution on the validated build, which
is a live bug nobody owns and a plausible first contribution.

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

- One node, at most eight devices. Multi-node changes the collectives, which are in the
  module. `--enable_mock_nccl` can simulate but cannot measure.
- **Sweeping is encouraged, not forbidden.** The frozen config is the attribution
  baseline, not a rule against varying anything. A configuration that is optimal on one
  platform and not the other is itself a finding: the tensor-parallelism result was
  disproportionately bad on MI300X because activation-sized messages reach 212 GB/s
  against the 320 GB/s the cost model assumes, and that was found by sweeping, not by
  freezing. Freeze to attribute, sweep to discover, and never mix the two in one number.
- The 8-device tier has no H100 counterpart yet, so nothing from it is comparative.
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
