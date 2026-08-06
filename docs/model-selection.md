# Choosing the workload

The constraint that decides this is 8x H100 SXM at 80 GB, which is 640 GB of aggregate
HBM against 1.5 TiB on 8x MI300X. The frozen module has to be identical on both
platforms, so the smaller box picks the model.

**Answer: DeepSeek-V2-Lite (`deepseek2-16b`) at per-device batch 4, sequence 4096.**
Measured peak 61.19 GiB per device. The first choice was Qwen3-30B-A3B and the compiler
said no; the arithmetic that got it wrong is kept below, because the size of the error
is the useful part.

## The a priori ledger, and why it under-counts

MaxText's defaults are `dtype: bfloat16` for activations and `weight_dtype: float32` for
parameters, with `mu_dtype` inheriting from `weight_dtype`. AdamW therefore costs, per
parameter:

```
parameters   4 bytes (fp32)
Adam mu      4 bytes (fp32)
Adam nu      4 bytes (fp32)
gradients    4 bytes (fp32)
            --
            16 bytes per parameter, resident at peak
```

Everything in that ledger sits on the `embed` and `exp` logical axes, both of which
shard across all eight devices under this layout, so the prediction is `16 * P / 8`
bytes per device plus activations. For Qwen3-30B-A3B that is 61 GB, which looked like it
left about 19 GB of activation budget on an 80 GB card.

**It was wrong by 16 GB.** Measured, the batch-independent footprint of that model is
about 71.4 GiB, not 61 GB. The ledger accounts for the parameters and the optimizer and
nothing else: not the optimizer update's temporaries, not the collective scratch buffers
(`s8[79691776]` appears many times in the buffer assignment), not the constants. Treat
`16P/8` as a lower bound that tells you which models are obviously impossible, and get
the real number from the compiler.

## What the compiler actually said

Every row below is `Total bytes` from
`module_*.jit_train_step.gfx942_gpu_after_optimizations-memory-usage-report.txt`, dumped
by `--xla_dump_to` on 8x MI300X at sequence 4096 with expert parallelism 8,
`save_dot_with_context_except_mlp` and `capacity_factor 1.0`. Buffer assignment is a
function of shapes and sharding, not of vendor, so these transfer to H100 closely enough
to size a config with.

| Model | Per-device batch | Peak per device | Fits 8x H100 (79.6 GiB usable)? |
|---|---|---|---|
| `qwen3-30b-a3b` | 2 | 87.25 GiB | no |
| `qwen3-30b-a3b` | 1 | 79.32 GiB | no, zero margin |
| `deepseek2-16b` | 2 | 49.34 GiB | yes |
| **`deepseek2-16b`** | **4** | **61.19 GiB** | **yes, ~18 GiB spare** |
| `deepseek2-16b` | 8 | 84.90 GiB | no |
| `gpt-oss-20b` | any | — | config rejected, see below |

**The probe runs themselves were not kept**, because they are not part of the comparison
and each one is 14 to 20 MB of HLO. Only the primary run is retained under `runs/`. Any
row above regenerates in two to four minutes:

```bash
python scripts/train.py configs/deepseek2-16b-h100.yml --steps 1 --tag probe \
    --set model_name=qwen3-30b-a3b --set per_device_batch_size=2
grep 'Total bytes' runs/*probe/hlo/*_after_optimizations-memory-usage-report.txt
```

Two slopes fall out of that, and they are worth keeping because they make the next
sizing decision arithmetic rather than another compile:

```
qwen3-30b-a3b:  7.93 GiB per unit of per-device batch,  71.4 GiB batch-independent
deepseek2-16b:  5.93 GiB per unit of per-device batch,  37.5 GiB batch-independent
```

The batch-independent term is the wall. **Qwen3-30B-A3B does not fit on 8x H100 at any
batch size**, because 71.4 GiB of parameter and optimizer state is already 90% of the
card before a single activation. Cutting sequence length does not help either: it moves
the same slope, not the intercept.

`gpt-oss-20b` never got as far as a memory report. MaxText's config validator rejects
it: *"GPT-OSS MoE only supports dropless (capacity_factor=-1) with dense matmul."* It
could be run on the dropless path, but then it is on a different dispatch implementation
from everything else and is no longer comparable within the matrix.

## Why DeepSeek-V2-Lite is a good outcome and not a consolation prize

15.7B parameters, 2.4B active, 27 layers with the first dense, `emb_dim` 2048, 64 routed
experts at top-6 plus 2 shared experts, `moe_mlp_dim` 1408, and multi-head latent
attention with `kv_lora_rank` 512.

**It is the architecturally richest model of the feasible set.** Qwen3-30B-A3B is a
larger model but a simpler one: plain GQA and plain top-8 routing. DeepSeek-V2-Lite adds
MLA and shared experts, which are the two structural ideas the rest of the frontier
copied. If the point of choosing MoE over dense is to stress the parts of the stack a
dense model never touches, this touches more of them.

**Fine-grained routing survives the downsize.** 64 experts at top-6 with `F_moe` 1408 is
still firmly in the fine-grained regime where dispatch is a first-order cost rather than
a rounding error, which is the property that made MoE worth choosing. A coarse MoE like
Mixtral (8 experts, top-2, `F` 14336) would mostly measure matmul throughput again.

**It leaves a real activation budget.** 18 GiB spare on H100 means the profiler capture,
allocator fragmentation and the collective scratch all have somewhere to live. The
Qwen3 configuration at batch 1 had none of that, and a config that fits with nothing to
spare fails on the run that matters.

**The memory asymmetry is still the experiment.** 18 GiB spare on H100 against roughly
145 GiB on MI300X, for the identical model. `deepseek2-16b-mi300x-headroom.yml` spends
it and the step-time-per-token delta is the answer to whether the extra HBM buys
anything.

**Qwen3 is not discarded, it is promoted.** `qwen3-30b-a3b-mi300x.yml` stays as an
MI300X-only workload, which is a stronger form of the headroom result than a larger
batch: a model the smaller box cannot run at all. And `qwen3-235b-a22b` is the same
`qwen3_moe` block with the same 128 experts at top-8, so the Qwen3 line is the ladder
phase two climbs. See [plan.md](plan.md), "Follow-up: multi-node".

## First measured step, for orientation

`deepseek2-16b` at batch 4 on 8x MI300X, expert parallelism 8, from
`runs/20260806-113208-ds2-pdbs4`:

```
1850 ms median step over 8 measured steps
145.4 TFLOP/s/device
MFU 11.1% against the data sheet roofline, 14.7% against 990 TFLOP/s
1390 MHz median clock while stepping (min 1316, max 2025)
738 W median power while stepping, 755 W peak, against a 750 W cap
123 s outside the measured steps (compile, client startup, dump)
```

Two runs of the same config gave 145.3 and 145.4 TFLOP/s per device, so the harness
reproduces to about a tenth of a percent.

**The clock number is the one to look at, and it is why the sampler exists.** This
workload holds about 1390 MHz, not the 1590 MHz that a sustained dense matmul settles at
and nowhere near the 2100 MHz boost the data sheet's peak assumes. The card is sitting
on its 750 W power cap the entire time. So the 990 TFLOP/s "sustained clock" roofline,
which is derived from 1590 MHz, is itself too generous for this workload: at 1390 MHz
the achievable peak is nearer `1307.4 * 1390 / 2100 = 865` TFLOP/s, which puts the real
MFU at about 16.8% rather than 14.7%.

That is a 2-point swing from the denominator alone, before anything about the code is
discussed, and it is exactly the confound the clock series is there to remove. It also
means the roofline constant has to be per-workload rather than per-part, which is a
correction the analysis stage needs to carry.

Nothing has been tuned and no conclusion should be drawn from the MFU yet. It is here as
the baseline the frozen-artifact pipeline has to reproduce.

## Sizing the device-count ladder

The ladder needs a depth that fits **unsharded on one 80 GB H100**, since the one-device
rung is the control that has no communication in it. Sizing by truncation rather than by
substituting a smaller model: same `emb_dim` 2048, same 64 routed experts at top-6, same
`moe_mlp_dim` 1408, same MLA, only fewer layers. That keeps every kernel at its real shape
so a per-kernel result at the one-device rung transfers to the full model.

5 layers, which is 1 dense plus 4 MoE. Measured peaks on gfx942 at per-device batch 4 and
sequence 4096:

| Rung | Peak per device | Experts/device | Step | TFLOP/s/device | Clock | MFU at that clock |
|---|---|---|---|---|---|---|
| 1 GPU | **64.58 GiB** | 64 | 381 ms | 174.4 | 1640 MHz | 17.1% |
| 4 GPU | 27.73 GiB | 16 | 430 ms | 154.3 | 1710 MHz | 14.5% |
| 8 GPU | 21.47 GiB | 8 | 399 ms | 166.3 | 1910 MHz | 14.0% |

64.58 GiB against 79.6 GiB usable leaves about 15 GiB, enough for a profiler capture. It is
the tightest rung by a wide margin, which is expected: one device holds the entire model and
the entire optimizer with nothing sharded.

5 also happens to be the depth MaxText itself picked for `mixtral_8x1b`, mild reassurance
that it is a sensible unit rather than a number we invented.

**The clock differs per rung, and reading raw TFLOP/s instead inverts the conclusion.** The
8-device rung posts the higher throughput of the two sharded rungs, 166.3 against 154.3, and
looks more efficient. It is not: it held 1910 MHz where the 4-device rung held 1710. Against
the peak at each rung's own clock, efficiency falls monotonically as devices are added,
17.1% to 14.5% to 14.0%, which is what communication overhead should look like.

The clocks are the opposite of intuition. The single-device rung runs the *lowest* clock at
1640 MHz and the highest power at 480 W median with 751 W peaks, because one card is doing
all the work and hits its cap; spread over eight, each card is lightly enough loaded to
boost to 1910 MHz at 239 W. Meanwhile the full-depth 27-layer 8-device run holds about
1390 MHz pinned at 740 W.

So the roofline denominator is a property of the run, not of the part.
`scripts/train.py` derives `mfu_vs_measured_clock` from the sampled median clock, and that
is the figure to quote. It also means **the earlier 1390 MHz observation was specific to the
full-depth run** and should not be carried over to the ladder.

One methodological note this exposed: the first pass at these numbers was wrong because the
sampler averaged over all eight cards regardless of the visibility mask, and sampled too
slowly to get more than two readings inside a 1.5 s measured window. Both are fixed
(`_card_index` filtering and a 0.5 s default interval), and the lesson is that a sampled
series needs its own sanity check before anything is derived from it.

## What we give up

No model in the feasible set is a genuine frontier-scale run; 15.7B on one node is a
scaled-down stand-in and the writeup has to say so rather than imply otherwise.
DeepSeek-V2-Lite also has no multi-token prediction head and no routing groups, both of
which V3 uses and both of which change the communication pattern. Those arrive with the
multi-node phase or not at all.
