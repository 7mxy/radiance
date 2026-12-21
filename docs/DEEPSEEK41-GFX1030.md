# DeepSeek-V4.1-Flash-1214 on gfx1030 (4× 32 GiB TP4)

This guide covers building, serving, and tuning [Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD) (`deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad`, 270.5 GB / 251.94 GiB, MIT license, recipe `deepseek41-1214-yoco-rco-w3-f0.40.recipe`) on four 32 GiB `gfx1030` (RDNA2) GPUs without PCIe P2P (`can_access_peer = 0`).

The shipped sample configuration is [deepseek41-tp4-gfx1030.radiance.yaml](../deploy/compose/deepseek41-tp4-gfx1030.radiance.yaml).

## Architecture and loader support

`deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` mixes quantization rates per routed expert and includes Wave 4 DSpark drafter and vision tensors. Supporting it on `gfx1030` requires:

- **Wave 4 multi-rate IQR-V4 loader (`arch/deepseek41`, `arch/common`):** `ep_order_build` tensor-parallel expert dealing for per-expert rate layouts, `GlmRouter` / `MoeQ` `row_order` permutation, rotated INT8 `attn_output_a.g*` `i8a8h` staging fallback, `RADIANCE_DS41_COUPLE_QTEMP` / `RADIANCE_DS41_DSPARK_CAND` hooks, and the `engram.vision_patch_embed_padded` patch-embedding fallback.
- **High-priority collective overlap stream (`core/runtime/ctx.cpp`):** creating `lane1_` at priority `1` (`rad_stream_create(&lane1_, 1)`, adapted from `Pearcenator/RadianceDeepSeek41` `36b85555`) so TP4 all-reduce grids dispatch in lockstep rather than queuing behind normal compute work on `lane0`.

## Storage and memory sizing (256 GiB host RAM, NVMe Engram)

1. **Engram PLE table on fast NVMe (`ngram-placement: disk`):** The ~103 GiB per-layer Engram table is consulted only twice per forward pass (`blk.1` and `blk.14`). Combining `runtime` rank-sharded `madvise` (extended to decode as well as prefill) with `libavx` AVX2 decoding and rank-quarter slice ordering in `embed_lookup_planes` eliminates cross-rank `folio_lock` contention and cuts decode read-ahead syscalls by ~73%.
2. **VRAM reclamation for 768K KV cache + `copyless-residents`:** Reserving `gpu-headroom-mib: 96`, `queue-reserve: 4`, and `RADIANCE_PREFILL_RING_SCALE=1.5` reclaims VRAM while keeping an overflow-free prefill staging ring. Enabling `copyless-residents: true` with `host-pool-mib: 149504` (`~146 GiB`) and `prefix-cache-mib: 4096` (`4 GiB`) seeds 100% of movable resident copies in pinned host memory (`0.00 GiB` D2H eviction traffic), supports **786,432** tokens (`786,758` slots in `fp8`), and leaves ~76 GiB of host RAM available for Linux page cache (`~90 s` server load).
3. **Safe `MPOL_BIND` NUMA placement (`core/device/aql.cpp`):** When one NUMA node holds heavy clean file page cache, `prefer_numa_node` checks available reclaimable headroom and binds cleanly so `0.00 GiB` of pinned host pool spills across sockets (eliminating >43 GiB cross-node spill measured earlier).

## Tuning findings on 4× Radeon PRO V620

Initial configuration sweeps (`T0`–`Final-768K`) were measured at **150 W** card cap; subsequent kernel, collective, DMA, and runtime optimizations (`Tracks A/B/C`) were measured on the same 4× Radeon PRO V620 node (`gfx1030`, 32 GiB each, PCIe Gen3 `{x16, x8, x16, x16}`, `p2p: "off"`, ROCm 10.2.0, Linux kernel 6.8 / KFD 1.14, `251 GiB` DDR4-2400) at **180 W** card cap (`temp=1.0`, `top_p=0.95`, `top_k=20`, `tp-wire: exact`).

### Kernel & runtime optimizations

- **`libgfx1030` attention, indexer & MoE (`r2d_ds41_sparse.hip`, `r2d_moe_iqr.hip`, `r2d_moe_mxfp4.hip`, `r2d_gemm_nt_f32.hip`, `r2d_ds41_elem.hip`):** LDS-tiled Q slice & E4M3 LUT and direct score/`P*V` in `ds41_attn_sparse_sink`; LDS-tiled `ds41_index_score` + `H=32` `tiled8` (`h+=8` batched LDS loads, `-13.1%` microbench / `-12.3%` on-model); vectorized `B=2` trellis continuation & double-buffered IQR prefill LDS; native wave32 F32 decode path for DSpark `moe_gemm_mxfp4a8`; `M>=8, N>=8` tiled `gemm_nt_f32`; vectorized `mhc_post_collapse_rmsnorm_vec8` & split `mix_vec8`.
- **Host-staged TP4 collectives at `--p2p off` (`r2d_ar_twoshot_*`, `r2d_ar_mhc_pcn.hip`, `r2d_ar_entry.hip`):** Coalesced uint4 coded 4-rank AR, shared host mailbox & cache-line-padded rendezvous flags (`-72.9%` collective wire time), shard weights for asymmetric links (`w64, w0, w64, w64`), auto piecing, and host broadcast.
- **KFD SDMA fallback (`core/device/aql.cpp`):** Adds `KFD_IOC_QUEUE_TYPE_SDMA` ioctl fallback on KFD `< 1.17` kernels so hardware SDMA queues replace blit compute shaders on host↔card streaming.
- **2D load-balanced EP expert dealing & prefill staging (`arch/deepseek41/deepseek41.cpp`, `core/place/xstats.cpp`):** Prefill+decode 2D LPT expert dealing, non-EP `skip_tail` graph hash fix, and `RADIANCE_PREFILL_RING_SCALE`.
- **Host Engram gather (`core/runtime/`, `libavx/avx_gemm.cpp`):** AVX2 vectorized `embed_lookup_planes`, `131072`-entry dedup scratch, decode+prefill rank-sharded `row_prefetch`, and rotating rank-quarter slice execution in `embed_planes_impl`.

### Environment knobs

| Knob | Value | Effect on `gfx1030` | Disposition |
|---|---|---|---|
| `RADIANCE_DS41_CHAIN` | `0` (`1` tested) | Enabling `1` regressed decode and prefill | **Keep `0`** |
| `RADIANCE_DS41_STEP_TRIM` | `7` | Trims DSpark draft tree width | **Kept** |
| `RADIANCE_DS41_DEDUP_Q` | `1` | Deduplicates verify query work | **Kept** |
| `RADIANCE_DS41_DSPARK_CAND`, `RADIANCE_DS41_COUPLE_QTEMP` | `32`, `0.95` | Adaptive depth 5 DSpark acceptance (`~0.58–0.64`) | **Kept** |
| `RADIANCE_PREFILL_RING_SCALE` | `1.5` | Balances coalesced prefill staging against VRAM resident count (`1.0` overflows stager; `1.7` evicts residents) | **Kept** |

### Collective wire threshold (`tp-wire: exact` vs `wht6`)

After adding host shared-mailbox rendezvous, 4-rank coalesced exact transfers, `RADIANCE_PREFILL_RING_SCALE=1.5`, and `copyless-residents`, keeping lossless **`tp-wire: exact`** with `num-speculative-tokens: 5` and `draft-depth: adaptive` delivers the highest concurrent decode throughput without quantization loss on collective hops.

### Asymmetric PCIe links (`--profile-ops` and `expert-split`)

When one rank runs on a narrower PCIe link (`8.0 GT/s x8`) while the remaining three ranks run at `8.0 GT/s x16`, shifting routed-expert host allocation off the slower rank with `expert-split: "104,72,104,104"` keeps >70% of Rank 1's experts permanently VRAM-resident (`5.17 GiB` off-card vs `15.6–15.9 GiB` on `x16` ranks) and minimizes single-stream step latency and concurrent PCIe contention. Re-sweeping `100,84,100,100` (`1344.2 tok/s` prefill) and `98,90,98,98` (`1347.3 tok/s` prefill) showed `+7 ms` single-stream step latency regression (`69.8 -> 76.9 ms`); `"104,72,104,104"` remains the best balanced default for `3× x16 + 1× x8`. Symmetric `x16` rigs do not need `expert-split`.

## Observed benchmark progression

| Configuration / Milestone | Card Cap | Context / Wire | Decode `w_eng` (tok/s) | Step (`ms`) | 16K Prefill (`pp16k_eng`) | `c=4` Agg (tok/s) | `c=4` Step (`ms`) |
|---|---|---|---:|---:|---:|---:|---:|
| 150 W Baseline (`T0` stock) | 150 W | 131K / `exact` | 30.54 (`w4`: 31.60) | — | 776.6 | 56.03 | — |
| 150 W PR #28 Tuned (`Final-768K`) | 150 W | 768K / `wht6` | 31.32 | — | 864.8 | 60.08 | — |
| 180 W Baseline (before kernel opt) | 180 W | 768K / `exact` | 32.70 | 82.8 | 796.5 | 50.56 | — |
| + `C1–C12` (`KFD SDMA`, `mailbox AR`, `2D LPT`, `attn/MoE`) | 180 W | 768K / `exact` | ~34.0 | 69.2 | 1,300.7 | ~65.0 | — |
| + `C13–C15` (`tiled8 index_score`, `copyless`, `RING_SCALE=1.5`) | 180 W | 768K / `exact` | 34.05 | 71.3 | 1,321.4 | **70.80** | 124.4 |
| + **`C16a` (final, decode shard + slice Engram)** | **180 W** | **768K / `exact`** | **35.18** | **69.8** | **1,334.0** | **70.32** | **128.4** |

Across 180 W baseline -> final promoted build, **16K prefill improved `+67.5%` (`796.5 -> 1,334.0 tok/s`)**, **4-stream concurrent decode improved `+39.1%` (`50.56 -> 70.32 tok/s`, peaking at `70.80 tok/s`)**, and **single-stream step time dropped `-15.7%` (`82.8 -> 69.8 ms`)** while eliminating `43.9 GiB` of NUMA spill and `2.85 GiB/card` of D2H expert evictions.

## Verification

- **Static & schema checks:** `python3 tests/gpu_kernel_audit.py .` (`573` kernel files clean), `kernel_table_selftest`, `plugin_symbols`, `deepseek41_test` (`3,361` checks across `11` cases).
- **Host AVX oracle (`rad-avx-check --op embed_lookup_planes`):** `0.000e+00` worst relative L2 across scalar, AVX, and AVX2 (`4`-thread byte-identical determinism).
- **`r2d_selftest` on 4× V620 (`gfx1030`, `p2p: off`):** `ds41_attn_sparse_sink_d512_bf16`, `ds41_index_score_d128_bf16`, `ds41_rope_rows_bf16`, `ds41_vit_rope2d_bf16`, `gemm_nt_f32_bf16`, `mhc_post_collapse_rmsnorm_bf16`, `mhc_mix_bf16`, `moe_gemm_mxfp4a8`, `moe_gemm_iqr`, `ar_twoshot_4rank_exact_host`, `ar_twoshot_4rank_exact_lane_host`, `ar_gather_4rank_host`, `--perfar4` (`EXACT`), and `--perfds41` (`attn_sparse_sink` `19.4 ms`, `index_score` `50.3 ms`).
- **End-to-end 768K gates:** `/health` 200, canary exact-match gate, `VmSwap = 0`, `0.00 GiB` NUMA cross-node spill, `fn-fault = clean`.

## Exact long-context prefill experiment

Two independent changes were tested together on four Radeon PRO V620s, each at 180 W, using ROCm 7.2.4, TP4, P2P enabled, the 1214 IQR model, an 8192-token batch cap, a 70 GiB host pool, and speculation disabled. The historical matched build was rooted at `5fc51f52c3384cc4316b2a21080fa375ce229563` with the local serving compatibility work, including the BF16 compressor support in [PR #53](https://github.com/opengfx1030/radiance/pull/53). The performance table below refers to that matched experimental build. PR #53 is a prerequisite to serving this model on the current upstream gfx1030 kernel.

- `RADIANCE_DS41_INDEX_SHARDQ=1` enables query-row partitioning for single-sequence TP4 prefill with H32/D128/top512, 256-row score runs, and live widths above 2048. Each rank scores and selects 64 contiguous rows using the existing kernels. An exact all-gather concatenates 512 selected I32 indices per row. The candidate-producing layer continues to run on every rank. Smaller, ragged, mixed, multi-sequence, speculative, and decode steps use the existing path. The feature is disabled by default. `RADIANCE_DS41_INDEX_SHARDQ_TRACE=1` enables per-step dispatch counts for qualification.
- The IQR MoE specialization uses complete 128-column tiles within a 256-row B2/L15 trellis run, group128 activations, two equal weight classes, skip-tail routing, 78–96 local experts and top6. It is restricted to the measured gate/up `(M=2048, N=4608, K=5120, parts=2)` and sorted down `(M=12288, N=5120, K=2304, parts=1)` projections on gfx1030. It removes the dead predecessor-sharing LDS path and weight-wave boundary checks while retaining the original direct predecessor fetch and arithmetic.

The index fixture passed all 20 full F32 score and I32 top-k byte comparisons, including masked and unmasked selection, permuted cache pages, independent CPU score samples, and padding checks. The slowest of four sequentially measured 64-row virtual ranks reduced local score-plus-select latency by 66.38–74.43% against the original 256-row run. The model test includes the actual TP4 gather cost. Routed expert fixtures passed complete BF16 output equality, untouched unowned rows, and unchanged activations/scales. Across pinned host, device, mixed-residency, and steady interleaved runs, measured MoE latency improvements were about 1.3–3.1% on the favorable cases. The steady balanced device-resident run favored the candidate in all ten paired rounds for both projections.

| Prompt tokens | Control (tok/s) | Combined (tok/s) | Change |
|---:|---:|---:|---:|
| 512 | 1287.56 | 1170.03 | -9.13% |
| 1024 | 1493.96 | 1468.72 | -1.69% |
| 4096 | 1474.97 | 1462.15 | -0.87% |
| 8192 | 1456.63 | 1492.33 | +2.45% |
| 32768 | 1345.76 | 1444.22 | +7.32% |
| 131072 | 1014.64 | 1255.35 | +23.72% |
| 204800 | 854.16 | 1154.67 | +35.18% |

All 11 uncached requests returned the same 64 generated token IDs as their prompt-matched references. The 8K and 32K rows are medians of three requests, including the 8K warmups. Other rows are single samples with differing prior thermal history. The shorter-prompt differences need repeated matched measurements. Concurrent serving and the updated source's end-to-end throughput remain to be qualified.

### Current-source regression and full-vocabulary quality

Native builds at upstream `1b0653e9a233b35d9f6e135be29c66ee51c40190` and PR head `b3adf62c8c4058f421f5466547ecbceec104d929` completed matched coverage of all 678 gfx1030 selftest rows. The baseline parent crashed partway, so the remaining 599 rows were run independently following its matched 79-row prefix. The reconstructed baseline and candidate logs contained the same 13,631 ordered result markers, including 78 existing failure subchecks in the IQR logits and W4A8 MoE paths and 246 skip subchecks. All seven targeted isolated reruns also matched. No additional failure or coverage loss was found. The 20 ShardQ and 12 routed IQR focused fixtures again passed full byte parity and actual shader dispatch on the native builds.

For the model KLD test, both arms incorporated the exact four commits from PR #53. The unmodified upstream base had aborted on the first compressor GEMM because the existing gfx1030 launcher refused its BF16 weights. Both compatibility kernels passed the exact M2048/N1024/K5120 benchmark, pitched small-M forms, and native BF16/F32 selftests. The matched compatible model used TP4, P2P enabled, speculation disabled, single-sequence 2048-token batches and the same full-vocabulary teacher-forced corpus of five documents.

| Quality measure | Result |
|---|---:|
| Scored positions | 9,293 |
| Vocabulary size | 129,280 |
| Raw F32 logits compared | 1,201,399,040 |
| Bit-different values | 0 |
| Maximum absolute logit difference | 0 |
| Independent F64 KL divergence (both directions) | 0 |
| Argmax agreement | 100% |
| Nonfinite logits | 0 |
| Independent perplexity (both arms) | 1.5906984523 |

Both raw logit matrices have SHA-256 `c2fb956b9185ea1b681753ea1ff26c37529490f7ede1f73dbe2cbaed57ac672d`. The native KLD report, which stores the reference log-probabilities in F16, reported mean `3.63044e-8` and maximum `1.22199e-6`. The exact raw F32 comparison establishes that the nonzero native measurement comes from the reference representation. The candidate exercised 176 ShardQ runs per rank and 960 actual `CompleteRun=true` MoE launches per rank. Results are scoped to the tested model, corpus and chunk geometry.

### Reproduce the focused comparisons

Build the control and candidate with identical flags and target gfx1030. Run the following commands from the source root on a dedicated test GPU, with `CONTROL_SO` and `CANDIDATE_SO` pointing to their respective `libgfx1030.so` files. The fixture inputs are seeded synthetic data and require no model checkpoint.

```sh
for fixture in gfx1030_index_shardq gfx1030_moe_run256; do
    c++ -std=c++17 -O2 -ffp-contract=off -D__HIP_PLATFORM_AMD__=1 \
        -Iabi -I/opt/rocm/include tests/benchmarks/$fixture.cpp \
        -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -ldl -o /tmp/$fixture
done
/tmp/gfx1030_index_shardq "$CONTROL_SO"
for projection in gate down; do
    for residency in host device; do
        /tmp/gfx1030_moe_run256 "$CONTROL_SO" "$CANDIDATE_SO" "$projection" 90 "$residency"
    done
done
```

Each fixture aborts on parity failure. The index fixture reports three six-launch timing samples for the full run and each of four virtual ranks. The MoE fixture reports five six-launch samples for each control/candidate/control arm and three routing distributions. Append `--dispatch-only` with `AMD_LOG_LEVEL=4` to verify the actual selected shader names. The index fixture expects `ds41_index_score_tiled8_h32_kernel` and the same unsplit top-k selector for all five launches. The MoE fixture expects the 16/32/64-row prefill kernels, instantiated with `CompleteRun=true` only in its candidate arm.

For an engine comparison, use the same model, settings, and token-ID prompts in every arm. Send one uncached request at a time to `/v1/completions` with raw prompt IDs, `temperature=0`, `seed=0`, `ignore_eos=true`, `max_tokens=64`, `return_token_ids=true`, and streaming usage enabled. Between requests, wait until idle, reset the prefix cache and verify zero cached tokens in the response. Run three 8192/32768 alternating pairs followed by 131072, 204800, 512, 1024 and 4096. Compute prefill throughput from prompt tokens divided by time to first token and compare the full returned token-ID arrays. Repeat long and short workloads with matched warmup order for stronger timing evidence. Run `ctest --test-dir build -R 'deepseek41_test|gfx1030_moe_complete_run_test'` for the graph and selector regression tests.
