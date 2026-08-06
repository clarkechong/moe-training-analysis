# The runs: what each one is for and what it showed

6 August 2026. Covers the first H100 session and the MI300X runs it is read against.

`runs/` holds the results that findings depend on. `runs/archive/` holds the rest: probes
that established the environment works, A/B tests whose answer was "no difference", and
runs superseded by a later one. Nothing is deleted, because a negative result you cannot
point at is a negative result you will re-run by accident.

**The headline caveat, before any number below is used.** The H100 results are MaxText
`release/v26.6` and the MI300X results are `release/v26.5`. That is a real version skew
and it is not yet closed. Nothing here is quotable as a cross-platform claim until the
MI300X side is re-run on v26.6. The one thing that *is* safely comparable is the shape of
each platform's own curve across device count and depth, because each curve is internally
consistent.

## How the H100 runs were produced

Everything ran on `rocm-ccs-aus-d03-13`, 8x H100 80GB HBM3, driver 590.48.01 / CUDA 13.1,
persistence on, MIG off, full NV18 NVSwitch mesh. Allocated with SLURM and entered through
pyxis:

```bash
salloc --no-shell -p defq -w rocm-ccs-aus-d03-13 --exclusive \
       --gres=gpu:H10080GBHBM3:8 -t 04:00:00

srun --jobid=<id> --overlap -N1 -n1 \
  --container-image=$HOME/images/nvidia-jax-26.05-maxtext.sqsh \
  --container-mounts=$HOME/work:/root/work \
  bash -c 'export HOME=/root
           export PYTHONPATH=/root/work/maxtext-v26.6/src:$PYTHONPATH
           export XLA_FLAGS="$XLA_FLAGS --xla_gpu_enable_command_buffer="
           cd /root/work/moe-training-analysis
           python scripts/train.py configs/deepseek2-16b-h100.yml \
             --maxtext /root/work/maxtext-v26.6 --steps 14 --skip-steps 6 \
             --set jax_cache_dir=""'
```

Three parts of that are not obvious and all three are required.

**`nvcr.io/nvidia/jax:26.05-maxtext-py3`** is the CUDA counterpart of the
`rocm/jax-training:maxtext-v26.5` image behind the MI300X runs, same 26.05 monthly
release. It supplies JAX, Transformer Engine 2.15 and CUDA 13.2.1; the node's older 13.1
driver is bridged by the container's compat libraries. MaxText comes from a bind-mounted
tree, not from the image, which is what makes the version pinning possible at all.

**`HOME=/root`** because SLURM propagates the submitting user's `HOME` into the container,
where that path does not exist. MaxText's `base.yml` sets `jax_cache_dir: "~/jax_cache"`
and expands it, so a non-existent home silently breaks the cache path.

**`jax_cache_dir=""`** because on CUDA, JAX points XLA's per-fusion autotune cache at
`$jax_cache_dir/xla_gpu_per_fusion_autotune_cache_dir` and XLA hard-fails when that
directory is absent rather than creating it — `NOT_FOUND: Failed to get configs for: 11
out of 11 instructions`. ROCm never exercises this path. Disabling the cache also gives a
genuinely cold compile, which is what we want to measure.

MaxText trees live outside this repo: `~/work/maxtext` at `a7c6c7e5` (ROCm
`release/v26.5`) and `~/work/maxtext-v26.6` at `59a87dca` (ROCm `release/v26.6`, a git
worktree sharing the first one's object store).

## Primary runs

### MI300X reference (MaxText v26.5, `rocm/jax-training:maxtext-v26.5`)

Pre-existing, and the baseline everything else is read against.

| Run | Config | Step | TFLOP/s/dev | MFU |
|---|---|---|---|---|
| `20260806-113833-deepseek2-16b-mi300x` | 27 layers, 8 GPU | 1850 ms | 145.4 | 12.2% |
| `20260806-152219-tier-1gpu-verify` | 5 layers, 1 GPU | 381 ms | 174.4 | 17.1% |
| `20260806-152445-tier-4gpu-verify` | 5 layers, 4 GPU | 430 ms | 154.3 | 14.5% |
| `20260806-152803-tier-8gpu-verify` | 5 layers, 8 GPU | 399 ms | 166.3 | 14.0% |

### H100 on MaxText v26.6 — the current result set

| Run | Config | Step | TFLOP/s/dev | MFU |
|---|---|---|---|---|
| `20260806-181544-tier1-v266` | 5 layers, 1 GPU | 284 ms | 234.4 | 23.7% |
| `20260806-181729-tier4-v266` | 5 layers, 4 GPU | 272 ms | 244.5 | 24.7% |
| `20260806-181251-tier8-v266` | 5 layers, 8 GPU | 474 ms | 141.5 | 14.3% |
| `20260806-181928-deepseek2-16b-h100-v266` | 27 layers, 8 GPU | 4364 ms | 61.6 | 6.2% |

Read against the MI300X ladder and **normalised against each part's own roofline**, which
is the rule `plan.md` insists on: H100 is 1.39x more efficient at one device, 1.71x at
four, and at parity (1.02x) at eight. It takes 1.19x longer in wall time at eight devices
only because it has 0.76x the bf16 peak. The raw-time reading, which makes H100 look
broken at this rung, is the exact error the plan warns about in reverse.

The 27-layer config is the one genuine deficit: 6.2% MFU against 12.2%.

### The depth sweep — where the 27-layer deficit comes from

8 GPUs, v26.6, `override_model_config=true base_num_decoder_layers=N`. The 5-layer point
is `tier8-v266` above; the 27-layer point reproduces `deepseek2-16b-h100-v266` through a
different config path and lands within 2%, which is a useful cross-check.

| Run | Layers | Step | TFLOP/s/dev | ms/layer | Est. memory |
|---|---|---|---|---|---|
| (`tier8-v266`) | 5 | 474 ms | 141.5 | 94.8 | 20.8 GB |
| `20260806-191929-depth10` | 10 | 1378 ms | 81.6 | 137.8 | 29.7 GB |
| `20260806-192144-depth15` | 15 | 2546 ms | 62.2 | 169.7 | 39.1 GB |
| `20260806-192416-depth20` | 20 | 3200 ms | 63.9 | 160.0 | 48.0 GB |
| `20260806-192657-depth27` | 27 | 4446 ms | 60.5 | 164.6 | 60.6 GB |

**This is the most useful result in the set.** Efficiency does not decay smoothly with
depth, it falls off a cliff between 5 and 15 layers and then flattens completely: beyond
15 layers, cost per layer is constant at 160 to 170 ms. The knee sits somewhere between
21 and 39 GB per device, which is roughly half of the 73 GiB the allocator is given, so it
is not an out-of-memory effect. A threshold at half of capacity is the signature of a
scheduler or allocator heuristic with a budget fraction.

Note this also invalidates an earlier conclusion drawn from
`archive/*-ds16b-v266-bs2`: halving the batch at 27 layers left efficiency flat, which
looked like memory being ruled out, but it only moved the footprint from 61 to 49 GB and
never crossed back over the knee.

### MaxText version evidence

Why the container's own MaxText cannot be used for this comparison. Its tree is
AI-Hypercomputer `083293fc`, commit-dated 2026-04-15; the pinned ROCm `a7c6c7e5` is
commit-dated 2026-06-23. Roughly two months and 745 commits apart, with `moe.py` alone
differing by 1401 lines. Use commit dates, not author dates, which are misleading on
these branches.

| Run | MaxText | Step | TFLOP/s | Module |
|---|---|---|---|---|
| `20260806-165024-deepseek2-16b-h100` | container `083293fc` | 7148 ms | 37.6 | 26 all-gather, **2 all-to-all**, 68.87 GiB |
| `20260806-170542-deepseek2-16b-h100-combined` | v26.5 `a7c6c7e5` | 4162 ms | 64.6 | 6 all-gather, **0 all-to-all**, 61.12 GiB |
| `20260806-171835-tier-8gpu-h100` | v26.5, 5 layers 8 GPU | 680 ms | 97.7 | — |

The container tree emits an all-to-all where the pinned tree does not, and `plan.md`
establishes that this configuration contains none. The two were never the same workload.
The `-combined` run additionally carries the 8 GiB collective-combine thresholds, which is
what brings its all-gather count to 6 and matches MI300X structurally: same collectives,
same expert GEMM shapes, and 61.12 GiB peak against the 61.19 GiB predicted from the
MI300X buffer assignment. **That agreement validates the config sizing across platforms**
and is the strongest single piece of evidence that `deepseek2-16b-h100.yml` is correctly
sized.

`tier-8gpu-h100` is kept as the v26.5 counterpart of `tier8-v266`: 680 ms against 474 ms
is the MaxText version's effect on that rung in isolation.

### XPlane captures

v26.5, 5 layers, 5 profiled steps. The only traces taken so far.

| Run | Devices | Collective | Compute | Concurrency |
|---|---|---|---|---|
| `20260806-173013-tier-4gpu-h100-prof` | 4 | 105 ms (6.7%) | 1469 ms | 1.20x |
| `20260806-172757-tier-8gpu-h100-prof` | 8 | 855 ms (22.5%) | 2938 ms | 1.11x |

Collective time grows 8.1x from 4 to 8 devices while the launch count is flat (140 to
135), so each collective costs more rather than there being more of them, and all of it is
`RING_LL`, NCCL's small-message protocol. Non-collective kernels inflate too at identical
launch counts — `reduce_sum` goes from 1.2 ms to 118.3 ms across the same 85 launches —
which is SM contention from spin-waiting LL kernels rather than any change to those
kernels. Overlap degrades exactly when there is more to hide.

Parse them with `gpu-profiling/tools/parse_xplane.py`, which needs pandas and so is
easiest to run inside the container.

## Archived runs

Kept because each one closes a door.

### Environment probes

| Run | Purpose | Outcome |
|---|---|---|
| `164329-...-probe` | first attempt | Failed: `jax_cache_dir` under a propagated `HOME` |
| `164524-...-probe` | with `HOME=/root` | Failed the same way; the cache dir itself is the problem |
| `164702-...-probe` | with `jax_cache_dir=""` | Compiled and ran 1 step, 68.87 GiB peak. Established the config fits |

### Flag and library A/B tests, all negative

| Run | Tested | Result |
|---|---|---|
| `165557-...-cmdbuf` | command buffers at NVIDIA default vs disabled | 7171 vs 7148 ms. **Unverified**: the flag never appears in the dumped `debug_options`, and as a repeated field, cleared is indistinguishable from default. Treat as inconclusive |
| `173434-tier8-baseline` | control for the NCCL tests | 678 ms |
| `173645-tier8-proto_simple` | `NCCL_PROTO=Simple` | 703 ms, slightly worse |
| `173854-tier8-algo_nvls` | `NCCL_ALGO=NVLS` | 703 ms, slightly worse |
| `172203-...-nccldbg` | `NCCL_DEBUG=INFO` at 8 GPUs | NVLS multicast available on all 8 devices, rings connected, single node. Fabric is healthy |
| `184517` / `191103-ds16b-v266-recipe` | MaxText's full 13-flag NVIDIA recipe | 4306 and 4458 ms vs 4364 stock. No help. Flags verified applied, including `while_loop_double_buffering` |
| `184746` / `191325-...-recipe-noremat` | same, minus `--xla_disable_hlo_passes=rematerialization` | 4646 and 4588 ms. No help |
| `193134-depth27-slop95` | `--xla_gpu_memory_limit_slop_factor=95`, a flag MI300X has and H100 does not | 4384 vs 4446 ms. No help |

The two recipe runs are duplicated because the first `srun` hit a transient SLURM
`can't find address` error and was retried; both executions completed. The pairs agree to
3.5%, which doubles as a repeatability check.

### Collective combining

| Run | Config | Result |
|---|---|---|
| `175624-tier8-base2` | 8 GPU control | 797 ms |
| `175836-tier8-combine` | 8 GPU, 8 GiB thresholds | 660 ms, **17% better** |
| `180051-tier4-combine` | 4 GPU, 8 GiB thresholds | 276 ms, unchanged from 275 |

Combining helps only at 8 devices, which is consistent with the small-message latency
penalty at higher participant counts. It is the largest single flag effect measured, and
MI300X had it from the start while H100 did not.

### Superseded

| Run | Why archived |
|---|---|
| `170119-...-pinned` | First pinned-source run, 4243 ms. `-combined` supersedes it |
| `171437-tier-1gpu-h100` | v26.5, 286 ms. v26.6 gives 284 ms; the version does not matter at this rung |
| `171625-tier-4gpu-h100` | v26.5, 275 ms. v26.6 gives 272 ms; same |
| `182350-ds16b-v266-bs2` | `per_device_batch_size=2`, 2096 ms at 64.2 TFLOP/s. Intended to test memory pressure; the depth sweep later showed 49 GB is still past the knee, so it tested the wrong side of the threshold |
| `182555-ds16b-v266-mem98` | Interrupted, no `results.json` |

## What is not established

- **No cross-platform claim is currently supported.** H100 is v26.6, MI300X is v26.5.
- **The flag sets are not matched.** MI300X runs `autotune_level: 0`,
  `enable_triton_gemm: false`, 8 GiB combine thresholds and
  `memory_limit_slop_factor=95`. H100 runs stock XLA plus the latency-hiding scheduler.
  Neither is a tuned frontier configuration; they are tuned in opposite directions, H100
  on codegen and MI300X on collectives. Worth noting that MaxText's own NVIDIA recipe also
  sets `enable_triton_gemm=false` and disables command buffers, so those two AMD choices
  are not AMD-specific quirks. `autotune_level: 0` appears in neither vendor's recipe.
- **The jaxlib builds necessarily differ**, `0.10.0+rocm7.14.0` against a 0.10.0 CUDA dev
  build. Unavoidable, but it is not "the same XLA".
- **The mechanism behind the depth knee is unidentified.** Excluded by measurement:
  MaxText version, the full NVIDIA flag recipe, `memory_limit_slop_factor`, batch size,
  collective combining, NCCL algorithm and protocol, fabric bandwidth, NUMA placement,
  command buffers, host CPU availability.
- **MaxText's dirty tree is not reproduced.** The MI300X run records
  `maxtext_dirty: True`; our clones are clean, so they are not byte-identical to what ran
  there.

## Next

1. **Repeat the depth sweep on MI300X with v26.6.** This is the highest-value run
   available and it decides the framing. With 192 GB, MI300X may show no knee at all,
   making this an H100-capacity-driven scheduling effect; or it may show one at
   proportionally higher depth, making it general XLA behaviour and a much more
   interesting upstream finding.
2. **XPlane at depth 10 versus depth 20**, either side of the knee, on both platforms.
   Whether the plateau coincides with overlap collapsing is directly readable from the
   traces, and this repository has no v26.6 captures yet.
3. **Re-run the MI300X reference on v26.6** so the primary tables become comparable.
