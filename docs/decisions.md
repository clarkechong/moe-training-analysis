# Decisions, and what they commit us to

8 August 2026. Opened with the `two-track` branch. `plan.md` says what the project is for;
this file says what was decided when the first review found the workload was not
representative and the two platforms were not comparably configured. Anything settled here
should not be relitigated without a measurement.

## 1. Two tracks, two config sets, no shared numbers

The project was documented as an attribution study — "no number in it answers which platform
is faster" — and is also being asked which node trains a given model quicker and on less
power. Both are legitimate and they have opposite rules: attribution needs byte-identical
input and forbids per-platform tuning, benchmarking needs each platform at its own optimum.

So they are separate tracks with separate configs, and **no number crosses between them**.

| | attribution track | benchmark track |
|---|---|---|
| question | where is XLA:ROCm losing, and to what | which node trains this model faster / cooler |
| workload | path B | path C |
| config | identical on both platforms | per-platform optimum: own batch, own sharding |
| frozen module | yes, StableHLO | no |
| outputs | optimized-HLO diff, per-op paired table, ranked work list | tokens/s, tokens/J, largest batch, compile time |

## 2. Dispatch paths: roles, not a winner

Three committed paths, each with a job. See `dispatch-paths.md` for how they were measured.

- **A**, dense one-hot dispatch with the expert axis on the MoE batch dimension. The
  published recipe from both vendors, and therefore the control: it is what everyone else
  measures. Contains no all-to-all; every device computes all 64 experts on its own tokens.
- **B**, the same with `moe_dispatch_no_expert_sharding: true`. Real token routing, 8 expert
  groups of M=12288 instead of 64 of M=1536, and free — 393 ms against A's 398, which is
  inside run-to-run variation for two different modules, so the claim is "no worse" and not
  "faster". It moves 6x the collective bytes (9.00 GiB against 1.49) and still costs
  nothing, which is the interesting part and is exactly what will stop being true across
  nodes. **Primary for the attribution track**, because its dispatch artifact appears
  identically on both platforms and cancels in a diff.
- **C**, ragged grouped GEMM. Dropless like the real model, no one-hot mask, correct FLOP
  proportions, and the only path that reaches sequence 8192. **Primary for the benchmark
  track**, because it is the only one that can honestly be called a frontier-shaped step.

B still carries the one-hot dispatch tax at 1.45x the expert compute and still cannot reach
long context, so B is not representative and must never carry a representativeness claim.
The 1.45x ratio is the figure to quote rather than a share of total FLOPs, because the share
is depth-dependent (31.8% at five layers, 45% at 27, as the fixed logits cost amortises).

Two things gate this arrangement and are not yet done: A-versus-B step-0 loss equivalence
(they compute the same mathematics with different sharding, so they should agree to bf16
rounding), and C under skewed routing, since both its probe and its end-to-end number were
measured with a reused synthetic batch and therefore near-uniform expert groups.

## 3. Compiler configuration is committed, per platform

`configs/flags/rocm.txt` and `configs/flags/cuda.txt`, applied by `scripts/train.py` and
checkable afterwards with `scripts/flags.py --verify <run>`. Before this the flags arrived
from the container image and nothing in the repo recorded them.

**Autotuning and Triton GEMM are on, on both.** They were off on ROCm, and the reason had
expired rather than being arbitrary: Triton was historically less mature there than
hipBLASLt/rocBLAS, and because the autotuner only tunes within the backend already chosen
for a dot, enabling Triton meant tuning Triton tiles rather than comparing Triton against
the library. Later XLA is reported to have fixed the comparison. The two flags are therefore
**not independent**, so the 2x2 is needed before the ragged speedup is attributed to either
of them.

**Command buffers are off on both**, by decision, so launch-overhead amortisation is not
something one side gets and the other cannot. ROCm crashes in
`RocmCommandBuffer::LaunchGraph`, and on this workload they never formed anyway.

Recovered from a v26.5 dump, the asymmetry that every pre-branch number was compiled under:

| | MI300X | H100 |
|---|---|---|
| `autotune_level` | 0 | default (on) |
| `enable_triton_gemm` | false | default (on) |
| autotune results written | 11 B | 241 KB |
| GEMMs emitted as code | 0 of 75 | 10 of 75 |
| all-reduce combine threshold | not set | not set |

The missing all-reduce threshold is a third finding: `runs.md` describes MI300X as running
"8 GiB combine thresholds", but only all-gather and reduce-scatter were set, while the
27-layer module carries six all-reduces. Corrected in both flag files, and it is a behaviour
change from every earlier run.

`memory_limit_slop_factor=95` is *not* set. `runs.md` claims MI300X ran it; it does not
appear in the recovered `debug_options`, so the claim is unverified.

## 4. MaxText v26.5 on both platforms

H100 gets re-run rather than MI300X. v26.6 zeroes `moe_lb_loss` (0.006 to 0.000 at step 0 on
an identical config), which is a fidelity regression in the auxiliary balance loss and not
something to standardise on until it is understood. Diffing `moe.py` between the trees is
also how the all-to-all question gets settled: the container's own tree emitted two
all-to-all where the pinned tree emits none.

## 5. The cross-platform comparison waits for 8x H100

Only 4x H100 is on hand. The 8-device rung is where expert parallelism is actually
interesting, so rather than publish a 4-device comparison as the headline, the comparative
deliverable waits. Everything else — flags, the ladder on MI300X, C's characterisation, the
upstream filings — proceeds now.

## 6. The pre-branch runs are gone from this branch

`runs/` is removed here and lives on `main`. They were path A, compiled under the asymmetric
flags above, and measured with a clock/power window that was landing in teardown. Keeping
them alongside new results would invite exactly the comparison that cannot be made.

### What the window bug cost, since it is the reason for the clean slate

`train.py` anchored the device-state window to the end of the run, `wall` minus the measured
steps' duration. Teardown is about six seconds and a ladder tier accumulates three to five
seconds of measured steps, so the window sat in an idle period. Re-derived from MaxText's own
step-line timestamps, the five-layer MI300X ladder becomes:

| rung | TFLOP/s/dev | clock as recorded | clock corrected | MFU as recorded | MFU corrected | tokens/J |
|---|---|---|---|---|---|---|
| 1 GPU | 174.4 | 1640 MHz | **1334 MHz** | 17.1% | **21.0%** | 89 |
| 4 GPU | 154.3 | 1710 MHz | **1404 MHz** | 14.5% | **17.6%** | 73 |
| 8 GPU | 166.3 | 1910 MHz | **1336 MHz** | 14.0% | **20.0%** | 81 |

Two documented conclusions do not survive this.

**"Efficiency declines monotonically as devices are added, which is what communication
overhead should look like."** It does not. The corrected series is 21.0, 17.6, 20.0: the
4-device rung is the worst and the 8-device rung recovers to near the single-device figure.
The 1-to-4 cost of introducing collectives survives and is larger than reported; the 4-to-8
step now needs an explanation, and the GEMM-shape confound already documented in
`tier-8gpu.yml` (16 experts per device against 8) is the first place to look.

**"The single-device rung runs the lowest clock and the highest power, and spread over eight
each card is lightly enough loaded to boost to 1910 MHz at 239 W."** No rung boosts. All
three sit on the power cap between 1334 and 1404 MHz at 702 to 748 W. The 1910 MHz and 239 W
figures were idle cards sampled after the steps had finished.

The full-depth 27-layer run corrects the other way and lands where the docs already said:
1372 MHz at 742 W, against the 1390 MHz and 738 W quoted in `model-selection.md`. That
agreement is the check that the new window is right.

These numbers are corrections to the record, not results: they were produced under the old
asymmetric flags, on path A, and are not to be quoted. They are here to say which
conclusions were resting on the bug.
