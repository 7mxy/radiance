# DeepSeek-V4.1-Flash-1214 on gfx1030 (4× 32 GiB TP4)

This guide covers building, serving, and tuning [Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD) (`deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad`, 270.5 GB / 251.94 GiB, MIT license, recipe `deepseek41-1214-yoco-rco-w3-f0.40.recipe`) on four 32 GiB `gfx1030` (RDNA2) GPUs without PCIe P2P (`can_access_peer = 0`).

The shipped sample configuration is [deepseek41-tp4-gfx1030.radiance.yaml](../deploy/compose/deepseek41-tp4-gfx1030.radiance.yaml).

## Architecture and loader support

`deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` mixes quantization rates per routed expert and includes Wave 4 DSpark drafter and vision tensors. Supporting it on `gfx1030` requires:

- **Wave 4 multi-rate IQR-V4 loader (`arch/deepseek41`, `arch/common`):** `ep_order_build` tensor-parallel expert dealing for per-expert rate layouts, `GlmRouter` / `MoeQ` `row_order` permutation, rotated INT8 `attn_output_a.g*` `i8a8h` staging fallback, `RADIANCE_DS41_COUPLE_QTEMP` / `RADIANCE_DS41_DSPARK_CAND` hooks, and the `engram.vision_patch_embed_padded` patch-embedding fallback.
- **High-priority collective overlap stream (`core/runtime/ctx.cpp`):** creating `lane1_` at priority `1` (`rad_stream_create(&lane1_, 1)`, adapted from `Pearcenator/RadianceDeepSeek41` `36b85555`) so TP4 all-reduce grids dispatch in lockstep rather than queuing behind normal compute work on `lane0`.

## Storage and memory sizing (256 GiB host RAM, NVMe Engram)

1. **Engram PLE table on fast NVMe (`ngram-placement: disk`):** The ~103 GiB per-layer Engram table is consulted only twice per forward pass (`blk.1` and `blk.14`) via `pread`. Placing it on fast NVMe avoids consuming host pool memory while letting the OS page cache keep hot pages resident once warmed.
2. **VRAM reclamation for 768K KV cache:** Replacing coarse `gpu-memory-mib` caps with `gpu-headroom-mib: 192` and `queue-reserve: 4` reclaims ~850 MiB per 32 GiB card, expanding KV capacity from 131K/262K to **786,432** tokens (`786,758` slots in `fp8`) with ~350 MiB free VRAM headroom per card.
3. **Host RAM balance (768K vs 1M ceiling):** On a 256 GiB host (`251 GiB` usable), pinning `host-pool-mib: 106496` (104 GiB) + `prefix-cache-mib: 16384` (16 GiB) at `max-model-len: 786432` leaves ~107 GiB free (`108 GiB` buff/cache) with `VmSwap = 0`. Pushing to `max-model-len: 1048576` (`1M`, `host-pool-mib: 110592`) loads (`1,048,902` KV tokens, `VmSwap = 0`), but moves `16.71 GiB` of routed experts to host RAM and squeezes page cache down to the ~103 GiB Engram footprint, reducing decode and `c=4` throughput.

## Tuning findings on 4× Radeon PRO V620

All experiments below were measured on 4× AMD Radeon PRO V620 (`gfx1030`, 32 GiB each, `p2p: "off"`, ROCm 10.2.0, `251 GiB` DDR4-2400) intentionally power-capped at **150 W** per card for cooling (`temp=1.0`, `top_p=0.95`, `top_k=20`, `seed=42`).

### Environment knobs

| Knob | Tested Value | Effect on `gfx1030` | Disposition |
|---|---|---|---|
| `RADIANCE_DS41_DSPARK_CAND`, `RADIANCE_DS41_COUPLE_QTEMP` | `32`, `0.95` | Raised draft acceptance (`0.3335` -> `0.3467` quick acc) and 4-category decode | **Kept** |
| `RADIANCE_DS41_CHAIN` | `1` | `-13%` decode (`27.49` vs `31.60` w4), slower `c=4` (`50.13` vs `56.03`) | **Reverted** |
| `RADIANCE_DS41_STEP_TRIM` | `7` | Regressed decode (`30.92`), prefill (`733.3`), and `c=4` (`51.68`) | **Reverted** |
| `RADIANCE_DS41_DEDUP_Q` | `1` | Regressed decode (`29.26`) and `c=4` (`47.94`) | **Reverted** |
| `max-num-batched-tokens` / `busy-prefill-chunk` | `8192` | Shifted `+2.12 GiB` experts off-card, slowed steps (`92.50 ms`) and `64K` prefill | **Reverted to `4096`** |

### Collective wire threshold (`tp-wire: wht6` + `tp-wire-min-kb: 1024`)

Enabling `tp-wire: wht6` boosts large prefill (`714.8` -> `776.5 tok/s` @ 16K), but its default `tp-wire-min-kb: 128` threshold causes concurrent decode at `c=4` (`24` rows × `10 KiB` ≈ `240 KiB` > `128 KiB`) to cross into `ti8` and drop `c=4` aggregate decode (`52.84` -> `44.65 tok/s`). Setting **`tp-wire-min-kb: 1024`** keeps decode (`c <= 8`) on lossless `exact` wire while using `ti8` on large prefill chunks (`c=4` recovered to `56.86 tok/s`, and `60.08 tok/s` in the final tuned configuration).

### Asymmetric PCIe links (`--profile-ops` and `expert-split`)

When one rank runs on a narrower PCIe link (`8.0 GT/s x8`) while the remaining three ranks run at `8.0 GT/s x16`, `--profile-ops` shows the x8 rank spending `4,565.4 ms` in `moe_gemm_q` vs `2,482.9–2,779.1 ms` on the x16 ranks, stalling the fast ranks for ~36% of runtime in `ar_mhc_post_collapse_rmsnorm` and ~8–10% in `all_reduce`. Shifting routed-expert host allocation off the x8 rank with `expert-split: "104,72,104,104"` leaves only `2.02 GiB` of routed experts on host RAM for the slower rank and lifts 4-category decode (`32.69` -> `33.58 tok/s`) and 16K prefill (`760.6` -> `784.7 tok/s`). Symmetric `x16` rigs do not need `expert-split`.

## Observed benchmark progression

- `w4_eng`: weighted engine decode across 4 quick categories (`code`, `json`, `prose`, `math`).
- `w6_eng`: weighted engine decode across all 6 full-suite categories (adds `reasoning` and `summarization`).

| Run | Key Setting | Context | Suite | Decode `w_eng` (tok/s) | 16K Prefill (tok/s) | `c=4` Agg Client (tok/s) | `c=4` Mean Eng (tok/s) |
|---|---|---:|---|---:|---:|---:|---:|
| `T0` | Stock baseline | 131K / 4 | Full (6) | 30.54 (`w4`: 31.60) | 776.62 | 56.03 | 14.93 |
| `T6-v1` | Tuned env + 262K | 262K / 8 | Full (6) | 31.19 (`w4`: 30.88) | 789.25 | 58.69 | 16.05 |
| `P1` | `gpu-headroom-mib: 192`, `queue-reserve: 4` | 512K / 8 | Quick (4) | 31.05 | 714.82 | 52.84 | 14.73 |
| `P2` | + `tp-wire: wht6` (`128 KiB` default floor) | 512K / 8 | Quick (4) | 31.49 | 776.48 | 44.65 | 12.06 |
| `P2b` | + `tp-wire-min-kb: 1024` | 512K / 8 | Quick (4) | 32.69 | 760.64 | 56.86 | 15.02 |
| `P5c` | + `expert-split: "104,72,104,104"` | 512K / 8 | Quick (4) | 33.58 | 784.69 | 56.48 | 15.40 |
| `P6` | + `lane1_=1` rebuild (`exp2`) | 512K / 8 | Quick (4) | 33.11 | 765.59 | 55.60 | 15.72 |
| `P7-1m` | Context sweep `1048576` (`1M`) | 1M / 8 | Quick (4) | 31.86 | 742.68 | 50.39 | 13.67 |
| `P7-768k` | Context sweep `786432` (`768K`) | 768K / 8 | Quick (4) | 34.06 | 786.06 | 55.46 | 15.01 |
| **`Final-768K`** | **`786432`, `lane1_=1`, `wht6` 1M, balanced split** | **768K / 8** | **Full (6)** | **31.32** (`cli` 31.44) | **864.83** | **60.08** | **16.15** |

Full cold-prefill curve at 768K (`T0` 131K -> `Final` 768K):
- `2K` (`1,963` tok): `767.42` -> **`867.25 tok/s`** (`+13.0%`)
- `8K` (`7,741` tok): `760.32` -> **`860.30 tok/s`** (`+13.1%`)
- `16K` (`15,463` tok): `776.62` -> **`864.83 tok/s`** (`+11.4%`)
- `32K` (`30,880` tok): `758.67` -> **`800.43 tok/s`** (`+5.5%`)
- `64K` (`61,741` tok): `698.45` -> **`722.24 tok/s`** (`+3.4%`)

## Verification

- **Host & unit suites:** `206/206` host CTests passed (`TEST_EXCLUDE='^plugin_test$'`, ROCm 10.2.0 toolchain build).
- **`r2d_selftest`:** `3,031` single-card `ok` assertions (`0` failures); targeted DeepSeek-V4.1 & 4-rank host-collective `--case` suite passed (`0` failures outside P2P-only `ar_gather_4rank`, as expected when `can_access_peer=0`; `ar_gather_4rank_host` passed).
- **End-to-end 768K gates:** Smoke (`25.74 tok/s`, `4/5` draft accept), thinking toggle (`reasoning_tokens` on vs off), DSML tool calling (2-turn `get_weather`), seed determinism (`474` chars exact match), 32-layer ViT vision nonce (`213` prompt tokens, exact recognition), and 115K multi-turn KV prefix cache recall (`114,835` prefilled @ `608.8 tok/s`, `114,688` cached @ `99.9%` hit, `0.95–2.37 s` follow-up TTFT, up to `47.09 tok/s`).
