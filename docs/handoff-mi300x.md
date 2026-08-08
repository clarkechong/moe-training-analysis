# Handoff: what to do next on the MI300X node

Written 8 August 2026 at the end of the H100 session, for whoever picks up the MI300X side.
Read section 0 before touching anything, because there are two divergent working copies of this
repository and merging them wrongly loses work.

---

## 0. The repository is currently split in two, and neither half is pushed

There are two working copies with different commits, on different filesystems, and `origin/main`
has neither.

**This copy (Austin home, reachable from `smci250-ccs-aus-alola-login-05..08`)** is on branch
`two-track`, seven commits ahead of `main`:

| commit | contents |
|---|---|
| `9581bf9` | `configs/flags/{rocm,cuda}.txt`, `scripts/flags.py`, `train.py` P0 fixes, `docs/decisions.md`, `runs/` removed |
| `da03c16` | first H100 runs under verified flags |
| `7d35c44` | NCCL sweep, all negative |
| `9109cb8` | a correction to `da03c16`'s writeup |
| `04874f6` | Nsight finds the cause; `train.py` gains straggler detection |
| `6b40036` | XPlane captures; path C measured |
| `7d765a6` | `scripts/gpu_health_check.py` and the GPU 6 evidence |

**The MI300X copy** has work that does not exist here at all: `scripts/analyze_module.py`,
`scripts/probe_ragged_dot.py`, `docs/dispatch-paths.md`, the committed A/B/C dispatch configs,
and edits to `plan.md` and `runs.md`.

**Reconcile before doing anything else.** Both halves touch `docs/runs.md`, and `train.py` is
heavily modified here, so a careless merge will silently drop one side. Suggested order: push
both branches to `origin`, then merge on a third checkout where you can read the conflicts
properly. Expect conflicts in `docs/runs.md` (both sides edited it) and possibly `train.py`.
`docs/decisions.md` references `dispatch-paths.md` as though present; that resolves on merge.

Also note `docs/runs.md` in this copy still documents the 17 pre-branch runs, which `9581bf9`
deleted from the branch. They remain on `main`. Either trim `runs.md` to point at `main` for the
historical set, or keep it and say where they live.

---

## 1. What the project is now, in one page

It was one thing and is now deliberately two, because it was being asked two questions with
incompatible rules. Full reasoning in `docs/decisions.md`; the short version:

| | attribution track | benchmark track |
|---|---|---|
| question | where is XLA:ROCm losing, and to what | which node trains this model faster and cooler |
| workload | **path B** | **path C** |
| config | identical on both platforms | per-platform optimum, own batch and sharding |
| frozen StableHLO module | yes | no |
| outputs | optimized-HLO diff, per-op paired table, ranked work list | tokens/s, tokens/J, largest batch, compile time |

**No number crosses between tracks.**

The three dispatch paths and their roles:

- **A** — dense one-hot dispatch, expert axis on the MoE batch dimension. The recipe both
  vendors publish, kept as the control. Contains **no all-to-all**: every device all-gathers the
  full expert set and runs all 64 experts on its own tokens.
- **B** — A plus `moe_dispatch_no_expert_sharding: true`. Real token routing, 8 expert groups of
  M=12288 rather than 64 of M=1536. Free on both platforms at the tiers where it can be measured.
  Still carries the one-hot dispatch tax at 1.45x the expert compute, and still cannot reach
  sequence 8192, so **B must never carry a representativeness claim**.
- **C** — `sparse_matmul: true, megablox: false`, the ragged grouped-GEMM path. Dropless like the
  real model, correct FLOP proportions, reaches long context. The only path that is honestly
  frontier-shaped.

Quote the **1.45x ratio** rather than a share of total FLOPs: the share is depth-dependent
(31.8% at five layers, 45% at 27, as the fixed logits cost amortises) but the ratio is not.

---

## 2. Settled decisions — do not relitigate without a measurement

1. **Two tracks, two config sets, no shared numbers.**
2. **MaxText v26.5 at `a7c6c7e5` on both platforms.** H100 was re-run onto v26.5 for this. v26.6
   zeroes `moe_lb_loss` (0.006 to 0.000 at step 0 on an identical config), which is a fidelity
   regression nobody has explained, so it is not the pin.
3. **Autotuning and Triton GEMM on, both platforms.** They were off on ROCm for a reason that has
   expired — Triton was less mature than hipBLASLt/rocBLAS, and because the autotuner only tunes
   within the backend already chosen for a dot, enabling Triton meant tuning Triton tiles instead
   of comparing against the library. Later XLA reportedly fixed the comparison. **The two flags
   are not independent**, so a Triton-on/off x autotune-on/off 2x2 is required before any speedup
   is attributed to one of them.
4. **Command buffers off on both**, so launch-overhead amortisation is not something one side gets
   and the other cannot.
5. **Roles, not a winner**: A control, B attribution, C benchmark.
6. **The pre-branch runs are archived, not current.** They were path A, compiled under asymmetric
   flags, and measured with a broken device-state window.

---

## 3. What changed here that the MI300X side must adopt

### `configs/flags/rocm.txt` — the compiler configuration, committed

Applied automatically by `scripts/train.py` (it picks the file matching the detected platform)
and checkable afterwards. Recovered from a v26.5 dump, here is what every earlier MI300X run
actually compiled under, against what the file now sets:

| flag | was | now |
|---|---|---|
| `xla_gpu_autotune_level` | **0** | 4 |
| `xla_gpu_enable_triton_gemm` | **false** | true |
| `xla_gpu_enable_latency_hiding_scheduler` | true | true |
| `xla_gpu_all_gather_combine_threshold_bytes` | 8 GiB | 8 GiB |
| `xla_gpu_reduce_scatter_combine_threshold_bytes` | 8 GiB | 8 GiB |
| `xla_gpu_all_reduce_combine_threshold_bytes` | **not set** | 8 GiB |
| `xla_gpu_enable_command_buffer` | (from container) | cleared |

Two corrections to `runs.md` fell out of that dump. The all-reduce combine threshold was never
set on either platform despite the 27-layer module carrying six all-reduces. And
`memory_limit_slop_factor=95`, which `runs.md` credits to MI300X, does not appear in the dump at
all, so that claim is unverified and the flag is deliberately left unset.

### `scripts/flags.py` — apply and verify

```bash
python scripts/flags.py configs/flags/rocm.txt --emit xla_flags     # what train.py applies
python scripts/flags.py configs/flags/rocm.txt --emit textproto      # for hlo_runner_main replay
python scripts/flags.py configs/flags/rocm.txt --verify runs/<run>   # did it actually apply
```

`--verify` exists because XLA dumps non-default values only, so absence in `debug_options` is
ambiguous. It therefore also runs behavioural checks, and those are what settle the codegen
flags: `autotune_results.pbtxt` size (11 bytes means `autotune_level=0`; a tuned H100 compile
writes 237 KB), and the count of dots emitted as code versus sent to the library. Before this
change ROCm sent **75 of 75** GEMMs to hipBLASLt with **zero** emitted as code. If Triton is
genuinely on now, that number must be non-zero — **this is the single most important thing to
check on the first run.**

### `scripts/train.py` — five fixes, all of which change recorded numbers

1. **The device-state window comes from MaxText's step-line timestamps**, not `wall` minus the
   measured steps' duration. The old anchor assumed zero teardown; teardown is about six seconds
   and a ladder tier only accumulates three to five seconds of measured steps, so the window sat
   in an idle period. Note the log's timestamps are in the *container's* timezone, which is
   recorded nowhere, so the offset is measured against process exit and rounded to the nearest
   quarter hour. It came out +0 s on MI300X and +14400 s on H100.
2. **The visibility mask is applied before JAX is imported.** Previously `software_metadata()`
   initialised a backend unmasked, so a one-device run recorded `jax_device_count: 8` and left a
   ~530 MiB context on all eight cards for the whole run.
3. **`--maxtext` drives the git lookup**, not a hardcoded `/workspace/maxtext`. That silently
   recorded nothing on the H100 host, which is why no pre-branch H100 run has a `maxtext_commit`.
4. **Energy and tokens per joule** are derived by integrating power over the window. A median watt
   figure cannot give energy, since two runs can hold the same median and differ in total draw.
5. **Straggler detection and loud warnings.** See section 4 — this is the one that matters most.

### `scripts/gpu_health_check.py` — node health, but CUDA-only

Standalone proof that one GPU in a node is slow: each device tested alone with no communication,
identical work, order swept both directions, driver throttle bits sampled, idle temperature
first. **It uses `nvidia-smi` and will not run on MI300X.** Porting it is task 1.

---

## 4. The finding that should change how you work: verify the node first

The H100 session spent hours characterising a "4 to 8 device collapse" — 277 ms becoming 817 ms
at constant per-device work, power halving while clocks rose, step time oscillating 375 to
1015 ms — and ruled out the sampler, the combine thresholds, NCCL algorithm and protocol, the
transport, throttling and process count, before Nsight showed the cause:

**GPU 6 on `rocm-ccs-aus-d03-13` thermally throttles to 345 MHz at 88 C** while its seven peers
hold 1320 to 1391 MHz. Tested alone it does identical work at **28% of the fleet median**. Every
collective waited on it and the other seven spun in `RING_LL`, which is why NCCL looked guilty.
The 4-device tier looked healthy only because it uses devices 0 to 3 and excludes the broken card.

**The evidence was in the first `device_samples.json` ever recorded, in a field nothing parsed.**
`train.py` was already querying `clocks_throttle_reasons.active` and no code read it. The same
parse of the 6 August run shows GPU 6 at 712 MHz and 90 C, so every 8-device H100 number this
project ever recorded was gated by a broken card.

Two consequences for you:

- **`train.py` now flags this automatically.** `find_stragglers` fires when any device's median
  clock falls below 70% of its peers' maximum, or when a serious throttle reason appears, and the
  warning says the run is *invalidated* rather than slowed — a collective is as fast as its
  slowest participant. `results.json` also carries a `per_device` breakdown. Validated on both
  platforms: it flags GPU 6 at 18.6% of peer clock and passes both the 4-device H100 tier and an
  8-device MI300X run.
- **On ROCm the clock-spread half works but the throttle half does not**, because the `rocm-smi`
  query in `train.py` exposes no throttle-reason field. Closing that is task 1.

---

## 5. What the H100 side established, and which comparisons are legitimate

All H100 numbers below are v26.5, `configs/flags/cuda.txt` verified applied, 5 layers except
where noted, per-device batch 4, sequence 4096, 30 steps with the first 10 discarded. MFU is
against MaxText's analytic FLOP count, which excludes the dispatch work the module actually
issues, so it is a relative figure only.

| L | gpu | path | step ms | TFLOP/s/dev | MFU | clock | power | tok/s/dev | tok/J | usable? |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 1 | A | 291 | 228.5 | 26.7% | 1710 MHz | 685 W | 56375 | 111 | **yes** |
| 5 | 1 | B | 290 | 228.7 | 26.8% | 1710 MHz | 687 W | 56425 | 108 | **yes** |
| 5 | 4 | A | 277 | 239.6 | 26.2% | 1830 MHz | 682 W | 59102 | 109 | **yes** |
| 5 | 4 | B | 273 | 243.1 | 28.8% | 1688 MHz | 686 W | 59964 | 106 | **yes** |
| 5 | 8 | A | 817 | 81.3 | 8.3% | 1965 MHz | 330 W | 20053 | 67 | no, GPU 6 |
| 5 | 8 | B | 940 | 70.6 | 7.1% | 1980 MHz | 320 W | 17412 | 61 | no, GPU 6 |
| 27 | 8 | A | 4402 | 61.1 | 6.2% | 1980 MHz | 320 W | 3722 | 13 | no, GPU 6 |
| 27 | 8 | B | 4562 | 58.9 | 6.0% | 1980 MHz | 318 W | 3591 | 12 | no, GPU 6 |

**So the cross-platform comparison is anchored at 1 and 4 devices only.** The 27-layer
configuration — the realistically sized workload — has no valid H100 counterpart and will not
until GPU 6 is replaced. MI300X 8-device data remains perfectly good *within* MI300X.

The 8-device **HLO is still valid** even though the timings are not: a thermal fault does not
change what the compiler emits. So the optimized modules, buffer assignments and memory reports
for the 8-device tiers are usable for the HLO diff, and do not need re-running.

### Path B is proven equivalent

Step-0 loss is **identical** between A and B at both depths: 12.038 / 12.032 / `moe_lb_loss`
0.006 at 27 layers, 12.042 / 12.036 / 0.006 at 5. So B is purely a sharding change. The 5-layer
figures also match the MI300X v26.5 run exactly, which means cross-platform numerical agreement
holds when the MaxText version is fixed — a good invariant to keep asserting.

Structurally, from the optimized 8-device modules:

| | all-to-all | all-gather | reduce-scatter | all-reduce | expert weight shapes |
|---|---|---|---|---|---|
| A | **0** | 6 | 3 | 6 | `bf16[64,2048,1408]` and `bf16[8,...]` |
| B | **6** | 6 | 3 | 6 | `bf16[8,2048,1408]` only |

### Path C is the surprise, and it is your highest-value target

C **will not run** on 80 GB at per-device batch 4: `RESOURCE_EXHAUSTED` on a 24 GiB
`bf16[393216,16,2048]` transpose, where 393216 is the whole mesh's token-expert assignments
(65536 global tokens x 6). That is the MaxText buffer sizing found on MI300X, where 192 GB made it
merely wasteful (40.5 GiB of all-to-all) and 80 GB makes it fatal.

Shrink the batch until it fits and C runs, but badly. Path A was re-run at the same batches so
the comparison is matched:

| per-device batch | A step | A TFLOP/s | C step | C TFLOP/s | C slower by | C energy/token worse by |
|---|---|---|---|---|---|---|
| 2 | 161 ms | 206.3 | 2227 ms | 14.9 | **13.8x** | 22.3x |
| 1 | 114 ms | 145.9 | 952 ms | 17.4 | **8.4x** | 9.8x |

**On MI300X the ragged path costs about 2.1x the dense one. On H100 it costs 8 to 14x.** If that
survives scrutiny, ROCm handles grouped GEMM far better than CUDA does, which is the opposite of
this project's founding assumption and easily its most publishable result. It is not quotable yet
for two reasons, both cheap to fix and both on your list: the MI300X figure was taken at 8 devices
and batch 4 so the platforms are not matched, and nobody has separated the ragged kernel from the
oversized buffer on the H100 side.

---

## 6. Tasks, in order

### Task 1 — port the health check to ROCm, and run it before anything else

`scripts/gpu_health_check.py` is CUDA-only. Port it, or write the equivalent, so that the MI300X
node is verified healthy *before* re-running the ladder. Given how the H100 session went, this is
not optional overhead: it is the cheapest possible insurance against spending days attributing a
hardware fault to a compiler.

Keep the properties that make the CUDA version decisive: one device at a time via
`HIP_VISIBLE_DEVICES` so there is no communication in the test, identical work, order swept both
directions, idle temperature taken first, and a non-zero exit on failure. The compute path already
falls back through PyTorch, JAX and CuPy, so probably only the `nvidia-smi` calls need replacing.

While you are there, find out whether `rocm-smi` or `amd-smi` exposes a throttle-status field. If
it does, add it to the sampler query in `train.py` so `find_stragglers` has the same evidence on
both platforms rather than clock spread alone. Also re-verify the `rocm-smi` CSV column order that
`_parse_sample_line` depends on (`card0,47.0,44.0,1 (1783Mhz),180.0` — junction temp, memory temp,
sclk, power); a version bump that appends a float silently turns the power series into something
else.

### Task 2 — re-run the reference and the ladder on v26.5 with the committed flags

This gates every comparative number in the project. Match the H100 side exactly: per-device batch
4, sequence 4096, 30 steps, `--skip-steps 10`.

```bash
# in rocm/jax-training:maxtext-v26.5, with MaxText v26.5 at a7c6c7e5 bind-mounted
python scripts/train.py configs/tier-1gpu.yml --devices 1 --steps 30 --skip-steps 10 \
    --maxtext <path> --tag mi300x-5L-1gpu-mt26.5-pathA
python scripts/train.py configs/tier-4gpu.yml --devices 4 ... --tag mi300x-5L-4gpu-mt26.5-pathA
python scripts/train.py configs/tier-8gpu.yml --devices 8 ... --tag mi300x-5L-8gpu-mt26.5-pathA
python scripts/train.py configs/deepseek2-16b-mi300x.yml --devices 8 ... --tag mi300x-27L-8gpu-mt26.5-pathA
# then the same four with path B
--set moe_dispatch_no_expert_sharding=true
```

Then, on the first run and before trusting anything:

```bash
python scripts/flags.py configs/flags/rocm.txt --verify runs/<first-run>
```

**Check three things and stop if any of them is wrong.** `autotune_results.pbtxt` must be far
larger than 11 bytes. Dots emitted as code must be greater than zero, because it was 0 of 75 with
Triton disabled and that is the whole point of the flag change. And no stragglers may be flagged.

Expect the numbers to move, possibly a lot, since this is the first MI300X compile with autotuning
and Triton enabled. Also expect the corrected window to change every clock and power figure. For
reference, re-deriving the *old* path-A ladder with the fixed window gave:

| rung | TFLOP/s/dev | clock as recorded | corrected | MFU as recorded | corrected | tok/J |
|---|---|---|---|---|---|---|
| 1 GPU | 174.4 | 1640 MHz | 1334 MHz | 17.1% | 21.0% | 89 |
| 4 GPU | 154.3 | 1710 MHz | 1404 MHz | 14.5% | 17.6% | 73 |
| 8 GPU | 166.3 | 1910 MHz | 1336 MHz | 14.0% | 20.0% | 81 |

Those are corrections to the record, not results — old flags, path A — but note what they
overturn. The monotonic efficiency decline that `plan.md` reads as "what communication overhead
should look like" is not monotonic once the window is right: 21.0, 17.6, 20.0, with the 4-device
rung worst. And no rung boosts; all three sit on the power cap between 1334 and 1404 MHz. The
claim that the 8-device rung is "lightly enough loaded to boost to 1910 MHz at 239 W" was idle
cards sampled after the steps finished. Both conclusions need rewriting from the new data.

### Task 3 — close the ragged-path question

The most interesting result available, and cheap.

1. Run `probe_ragged_dot.py` on the H100 side to separate the ragged kernel from the oversized
   dispatch buffer, as was already done for MI300X. Without this the 8-14x cannot be attributed
   to codegen.
2. Run MI300X path C **and** path A at per-device batch 1 and 2 at 4 devices, so the platforms are
   compared at matched batch and device count rather than 8-device batch 4 against 4-device batch 1.
3. Run the Triton-on/off x autotune-on/off 2x2 on the ragged probe, so the upstream report names
   the right flag instead of crediting "the flags" as a pair.

### Task 4 — file the two upstream reports

**The dispatch buffer.** Now much stronger: the ask is a bound on the buffer, and the evidence is
"unrunnable on the most common 80 GB part" rather than "wasteful on a 192 GB one". Phrase it as a
bound-the-imbalance question rather than a sizing bug until someone has read the code, because in
a dropless path there is no limit on how many tokens can route to one expert, so sizing for the
worst case may be a deliberate correctness guarantee. That is exactly the problem DeepSeek-V3's
node-limited routing groups exist to solve, and the distinction decides whether the report gets
fixed or closed as working-as-intended.

**The ROCm `ragged_dot` flag finding**, with `probe_ragged_dot.py` as the reproducer, once task 3
has named the responsible flag.

### Task 5 — pass-1 XPlane on MI300X to pair with the H100 captures

Four captures exist on the H100 side: 1 and 4 devices, paths A and B, 5 profiled steps from step
10, under the committed flags. Take the matching four on MI300X so the per-op paired table has
both halves. Profiling overhead is negligible at these tiers (290 against 291 ms at one device),
but energy per token does move under the profiler, so quote tokens/J from the unprofiled runs.

Then port `parse_xplane.py` from the sibling `scale-your-amd` project into this repository as the
**single** canonical extraction script. Two ad-hoc paths over one trace already disagreed
threefold on collective share, 22.5% against 70%, and `plan.md` documents six ways XProf's derived
pages are broken on AMD but fine on NVIDIA — so every comparable number must come from raw XSpace
events computed by the same code on both sides.

### Task 6 — then, and only then, the frozen artifact

`scripts/export.py` producing `stablehlo.bin`, `stablehlo.mlir`, `before_optimizations.txt` and
`manifest.json`, plus the Stage 1 CI assertions already written in `plan.md`. This is deliberately
last: it is only needed for the attribution track, and there is no point freezing a module before
the flags and the workload are settled.

---

## 7. Environment notes and traps

- **MI300X partitioning must be recorded and must not change**: SPX/CPX and NPS1/NPS4 alter both
  the visible device count and the memory behaviour. `train.py` captures
  `--showcomputepartition --showmemorypartition`; check it matches the historical runs.
- **The recorded MI300X reference has `maxtext_dirty: True`.** The clean checkouts are therefore
  not byte-identical to what produced the original numbers. Establish what the local diff is, or
  accept that the old numbers are not exactly reproducible and say so.
- **`jax_cache_dir=""` is mandatory on CUDA** and harmless on ROCm. On CUDA, XLA points the
  per-fusion autotune cache at `$jax_cache_dir/...` and hard-fails when the directory is absent
  rather than creating it. It also guarantees a cold compile, which is what we want to measure.
- **Compile time is not `non_step_seconds`.** MaxText folds compilation into step 0's reported
  seconds, so it is inside the subtrahend. `step0_minus_median_seconds` is the better estimate and
  `train.py` now records it.
- **MaxText's config merge order is `merge(base_yml_chain, model_config, cli_overrides)`**, so an
  architectural key set in a base config is silently overwritten by the model config. This is why
  the 5-layer depth lives in `configs/models/deepseek-custom.yml` and why the name is forced.
- **Each run dumps `jit_train_step` twice** under two module IDs, differing only in the
  source-location table. If you freeze one as a Stage 1 artifact, record which, because they are
  not byte-identical.
- **`runs/*/hlo/jit_*/` is gitignored**: those per-call-site directories are JAX cache junk the
  `--xla_dump_hlo_module_re` filter does not suppress, and were 648 of 1137 files in one session.

## 8. Invariants worth asserting rather than remembering

- Per-device expert-GEMM FLOPs are a closed form in `d_model`, `d_moe`, `top_k`, tokens per device,
  layer count and the remat factor, and are **identical across all three dispatch paths**. Make
  `analyze_module.py` assert against the formula rather than cross-checking empirically, so it
  catches the shard_map class of error automatically when the sharding changes for multi-node.
- Shapes inside a `shard_map` body are already per-device; mixing them with surrounding global
  shapes gives a FLOP total wrong by the mesh size.
- Step-0 loss must agree between paths A and B, and between platforms on the same MaxText version.
- A run with a flagged straggler, or with `median_mean_gap_pct` above about 1%, is not a slow
  result. It is not a result.

## 9. Open questions nobody has answered

- Is the ragged path really 4 to 7x worse on CUDA than on ROCm, and is it the kernel or the buffer?
- Does the MI300X ladder still show a monotonic efficiency decline once the window is fixed and the
  flags are symmetric? The corrected old data says no.
- The H100 depth knee between 5 and 15 layers: void, since every point was gated by GPU 6. Does an
  equivalent exist on MI300X with 192 GB, and does it survive correct flags?
- What does `autotune_level: 0` in the ROCm container actually protect against? Nobody has
  established whether it was crash avoidance, and that determines whether enabling it is safe
  beyond these configs.
- Storage: `plan.md` says decide before the first commit and it was never decided. This session
  left 242 MB of Nsight captures, roughly 345 MB of HLO and PTX, and four XPlane captures
  gitignored on the Austin filesystem only.
