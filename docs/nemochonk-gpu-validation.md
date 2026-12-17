# Mistral 5 / NemoChonk on `gfx1030` — GPU Validation Handoff Guide

This runbook provides copy-paste commands to validate Mistral's NemoChonk family (**`mistralai/NemoChonk-Nano-95B-A7B-Preview`** and **`mistralai/NemoChonk-Flash-422B-A24B-Preview`**) on `gfx1030` (RDNA2, e.g. 4× Radeon PRO V620 on `fogbox` or `chardis`) on branch `feat/nemochonk`.

---

## 0. Build on a `gfx1030` Host & Run Host/Schema Pre-Checks

```bash
git checkout feat/nemochonk

cmake -S . -B build-gfx1030 -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_HIP=ON \
  -DRAD_GPU_TARGETS=gfx1030 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DRAD_WITH_FFMPEG=OFF

cmake --build build-gfx1030 -j$(nproc) \
  --target radiance rad-convert rad-info rad-kbench rad-schemas \
           libref libavx libgfx1030 libgeneric nemochonk \
           nemochonk_test r2d_selftest

# 1. Static GPU kernel audit & cross-library op schema sync
python3 tests/gpu_kernel_audit.py .
tests/kernel_schema_sync.sh build-gfx1030/bin/rad-schemas \
  build-gfx1030/radiance_home/kernels/libref.so \
  build-gfx1030/radiance_home/kernels/libavx.so \
  build-gfx1030/radiance_home/kernels/libgfx1030.so \
  build-gfx1030/radiance_home/kernels/libgeneric.so

# 2. CPU unit tests (Tekken v15, Nano-95B & Flash-422B declare at world=1 & world=4,
#    closed-form libref math for GDP, DSA, Sparse MQA, Wide Residual, MXFP4 MoE)
ctest --test-dir build-gfx1030 -R "^(nemochonk_test|abi_layout_test|kernel_contract_test|tokenizer_test)$" --output-on-failure
```

---

## 1. Stage 1 — HIP Kernel Micro-Tests (`libgfx1030` vs CPU `libref`)

Run `rad-kbench` on a single `gfx1030` GPU (`ROCR_VISIBLE_DEVICES=0`) to compare every NemoChonk `libgfx1030` kernel against its `libref` CPU reference at both synthetic and production Nano/Flash shapes. This catches `wave32` DPP16/shuffle bugs, LDS bank/sync issues, FP8/BF16 rounding drift, and NaNs before touching full weights.

```bash
HOME_DIR=build-gfx1030/radiance_home
KBENCH=build-gfx1030/bin/rad-kbench

# Wide Residual (Nano D=3072, Flash D=5632, S=3)
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op wide_res_init          --param M=17,n=3072,streams=3,dtype=bf16
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op wide_res_read_rmsnorm  --param M=17,n=3072,streams=3,eps=1e-5,dtype=bf16
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op wide_res_read_rmsnorm  --param M=5,n=5632,streams=3,eps=1e-5,dtype=bf16
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op wide_res_write         --param M=17,n=3072,streams=3,max_forget=0.1,dtype=bf16

# Clamped Squared-ReLU (C=16.0)
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op clamped_relu2          --param M=32,n=4096,clamp_scale=16.0,dtype=bf16

# Gated DeltaProduct (GDP): conv + 3-step Householder recurrence (Nano unclamped & Flash LB=-20) + Mamba2 gated RMSNorm
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op gdp_conv_step          --param M=32,channels=3072,width=4,seqs=2,dtype=bf16
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op gdp_recurrence         --param M=16,n_heads=24,k_dim=128,v_dim=64,num_householder=3,seqs=2,has_lower_bound=0,lower_bound=-20.0,dtype=bf16
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op gdp_recurrence         --param M=16,n_heads=40,k_dim=128,v_dim=64,num_householder=3,seqs=2,has_lower_bound=1,lower_bound=-20.0,dtype=bf16
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op gdp_rmsnorm_gated      --param M=16,n_heads=24,head_dim=64,eps=1e-5,dtype=bf16

# Lightning Indexer & NoPE Sparse MQA (Nano H_q=16, H_idx=4; Flash H_q=32, H_idx=8; BF16 & FP8 KV)
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op quant_fp8_pow2         --param M=64,n=128,dtype=bf16
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op dsa_index_store        --param M=32,n=128,block_size=16
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op dsa_token_score        --param M=8,n=128,heads=4,window=0,block_size=16,seqs=2
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op dsa_token_score        --param M=8,n=128,heads=8,window=0,block_size=16,seqs=2
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op dsa_token_select       --param M=8,topk=2048,window=0,block_size=16,seqs=2
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op sparse_mqa_attn        --param M=8,n_head=16,head_dim=256,max_sel=64,block_size=16,scale=0.0625,dtype=bf16,kv_dtype=bf16
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op sparse_mqa_attn        --param M=8,n_head=32,head_dim=256,max_sel=64,block_size=16,scale=0.0625,dtype=bf16,kv_dtype=fp8_e4m3

# Router (512 experts, top-10, score bias vs logit bias) & Direct OCP MXFP4 Routed MoE GEMM (parts=1)
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op router_sigmoid_topk    --param M=16,n_expert=512,top_k=10,norm=1,route_scale=3.16,dtype=f32,bias_space=0
ROCR_VISIBLE_DEVICES=0 $KBENCH --home $HOME_DIR --kernels libgfx1030 --ref libref --check \
  --op router_sigmoid_topk    --param M=16,n_expert=512,top_k=10,norm=1,route_scale=3.16,dtype=f32,bias_space=1
ROCR_VISIBLE_DEVICES=0 build-gfx1030/bin/r2d_selftest \
  build-gfx1030/radiance_home/kernels/libgfx1030.so \
  --filter router_sigmoid_topk_f32 --filter moe_gemm_mxfp4a8
```

---

## 2. Stage 2 — Synthetic `.rad` End-to-End GPU Smoke Test & CPU-vs-GPU KLD Parity

Generate the tiny synthetic `"M-*E"` NemoChonk `.rad` (exercises GDP, Dense FFN, DSA Sparse MQA, and Shortcut Latent OCP MXFP4 MoE in 4 blocks), record a CPU `libref` baseline, and verify `libgfx1030` GPU logits match CPU `libref` across both single-GPU and 4-GPU EP:

```bash
rm -rf /tmp/nc_gpu_smoke
python3 scripts/test_nemochonk_synthetic.py \
  --build-dir build-gfx1030 \
  --keep-dir /tmp/nc_gpu_smoke

cat > /tmp/nc_gpu_smoke/corpus.jsonl << 'EOF'
{"prompt": "Hello world 123456 78901234 NemoChonk testing multi chunk prefill and linear state continuity across 16 token blocks!"}
EOF

# 1. Record CPU libref reference log-probs
cat > /tmp/nc_gpu_smoke/cpu_ref.yaml << 'EOF'
server:
  radiance-home: build-gfx1030/radiance_home
  kernels: libref
  debug-accept-reference-kernels: true
models:
  synth:
    model: /tmp/nc_gpu_smoke/nemochonk_synth.rad
    max-model-len: 128
    max-num-batched-tokens: 64
    max-num-seqs: 2
    kld-corpus: /tmp/nc_gpu_smoke/corpus.jsonl
    kld-record: /tmp/nc_gpu_smoke/kld_cpu_ref
EOF
ROCR_VISIBLE_DEVICES=99 RADIANCE_HOST_VRAM_MIB=1024 \
  build-gfx1030/bin/radiance --config /tmp/nc_gpu_smoke/cpu_ref.yaml

# 2. Score single-GPU libgfx1030 against CPU libref (expect KLD mean < 1e-3, top-1 ~ 100%)
cat > /tmp/nc_gpu_smoke/gpu1_check.yaml << 'EOF'
server:
  radiance-home: build-gfx1030/radiance_home
  kernels: libgfx1030,libgeneric
cards: [0]
models:
  synth:
    model: /tmp/nc_gpu_smoke/nemochonk_synth.rad
    max-model-len: 128
    max-num-batched-tokens: 64
    max-num-seqs: 2
    kld-ref: /tmp/nc_gpu_smoke/kld_cpu_ref
EOF
build-gfx1030/bin/radiance --config /tmp/nc_gpu_smoke/gpu1_check.yaml

# 3. Also test chunked prefill (16-tok chunks) and FP8 KV cache on GPU
sed 's/max-num-batched-tokens: 64/max-num-batched-tokens: 16\n    kv-cache-dtype: fp8_e4m3/' \
  /tmp/nc_gpu_smoke/gpu1_check.yaml > /tmp/nc_gpu_smoke/gpu1_fp8kv.yaml
build-gfx1030/bin/radiance --config /tmp/nc_gpu_smoke/gpu1_fp8kv.yaml

# 4. Test 4-GPU EP (4x V620 with p2p: off)
cat > /tmp/nc_gpu_smoke/gpu4_check.yaml << 'EOF'
server:
  radiance-home: build-gfx1030/radiance_home
  kernels: libgfx1030,libgeneric
cards: [0, 1, 2, 3]
models:
  synth:
    model: /tmp/nc_gpu_smoke/nemochonk_synth.rad
    max-model-len: 128
    max-num-batched-tokens: 64
    max-num-seqs: 2
    p2p: "off"
    kld-ref: /tmp/nc_gpu_smoke/kld_cpu_ref
EOF
build-gfx1030/bin/radiance --config /tmp/nc_gpu_smoke/gpu4_check.yaml
```

---

## 3. Stage 3 — Full `NemoChonk-Nano-95B-A7B-Preview` Conversion, Sanity & Benchmark

### 3.1 Download & Convert (Direct OCP MXFP4 + BF16, Language-Only)

Nano-95B is ~59 GiB native (`MXFP4` routed experts + `BF16` trunk). Direct repacking preserves 100% of original weight precision with zero re-quantization loss:

```bash
# Download checkpoint (adjust target directory as appropriate, e.g. /ai/models/)
huggingface-cli download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir /ai/models/NemoChonk-Nano-95B-A7B-Preview

# Convert to .rad (skips vision_encoder, vision_language_adapter, and mtp_layers cleanly)
build-gfx1030/bin/rad-convert \
  --home build-gfx1030/radiance_home \
  --kernels libgfx1030,libgeneric,libref \
  --language-model-only \
  --max-tok 2048 \
  --max-ctx 131072 \
  /ai/models/NemoChonk-Nano-95B-A7B-Preview \
  -o /ai/models/nemochonk-nano-95b-mxfp4.rad

# Verify metadata, Tekken v15 vocab (262,144 tokens), and direct MXFP4 encoding
build-gfx1030/bin/rad-info /ai/models/nemochonk-nano-95b-mxfp4.rad
build-gfx1030/bin/rad-info --vocab /ai/models/nemochonk-nano-95b-mxfp4.rad
```

### 3.2 Serve & Sanity Check on 4× Radeon PRO V620 (128 GiB Total VRAM)

Nano-95B (~59 GiB) fits comfortably in 4× 32 GiB VRAM with 4-way expert parallelism (`128` experts/rank) + vocab sharding (`65,536` rows/rank):

```bash
cat > /tmp/nemochonk-nano-tp4.yaml << 'EOF'
server:
  radiance-home: build-gfx1030/radiance_home
  kernels: libgfx1030,libgeneric
  host: 127.0.0.1
  port: 8080
cards: [0, 1, 2, 3]
models:
  nemochonk-nano:
    model: /ai/models/nemochonk-nano-95b-mxfp4.rad
    max-model-len: 131072
    max-num-batched-tokens: 2048
    max-num-seqs: 8
    kv-cache-dtype: bf16
    p2p: "off"
    gpu-headroom-mib: 128
EOF

# Start server (check startup log: 0 ops on libref, VRAM budget, KV capacity)
build-gfx1030/bin/radiance --config /tmp/nemochonk-nano-tp4.yaml
```

In a second terminal, run prompt sanity & reasoning checks (verifying Tekken v15 encoding, `[THINK]`...`[/THINK]` reasoning, digit grouping, and UTF-8):

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nemochonk-nano",
    "messages": [
      {"role": "user", "content": "Compute 123456 * 789012 step by step, then give the exact integer answer."}
    ],
    "temperature": 0.0,
    "max_tokens": 512
  }' | jq .
```

### 3.3 Measure VRAM, Prefill, and Decode Throughput

Use Radiance's built-in `diagnose:` mode to capture step times, prefill tok/s, decode tok/s, and VRAM/host pool breakdown:

```bash
cat > /tmp/nemochonk-nano-diag.yaml << 'EOF'
server:
  radiance-home: build-gfx1030/radiance_home
  kernels: libgfx1030,libgeneric
cards: [0, 1, 2, 3]
models:
  nemochonk-nano:
    model: /ai/models/nemochonk-nano-95b-mxfp4.rad
    max-model-len: 131072
    max-num-batched-tokens: 2048
    max-num-seqs: 8
    kv-cache-dtype: bf16
    p2p: "off"
    diagnose: /tmp/nemochonk-nano-diag-out
EOF

build-gfx1030/bin/radiance --config /tmp/nemochonk-nano-diag.yaml
cat /tmp/nemochonk-nano-diag-out/diagnose.md
```

### 3.4 Notes for `NemoChonk-Flash-422B-A24B-Preview` (~258 GB)

The same `nemochonk.so` plugin and `libgfx1030` kernels support `NemoChonk-Flash-422B-A24B-Preview` (`D=5632`, 92L / 52 blocks, `H_q=32`, `H_gdp=40`, `H_idx=8`, `D_lat=1536`, `D_exp=7168`, `router_bias_space=logit`, `gdp.decay.lower_bound=-20.0`). On a 4× 32 GiB `gfx1030` host with 256 GiB RAM, configure `host-pool-mib` (e.g. `180000`) and `kv-cache-dtype: fp8_e4m3` so the trunk + hot MXFP4 experts stay VRAM-resident while cold experts stream over PCIe/SDMA from pinned host RAM.

---

## 4. First-Look Risky GPU Kernel Spots & Known TODOs

Inspect these first if Stage 1 or Stage 2 shows any numerical mismatch, hang, or throughput cliff on live `gfx1030` silicon:

1. **`gdp_recurrence_kernel<8, 4>` (`libgfx1030/r2d_nemochonk.hip`):**
   - Compiled cleanly with `100` VGPRs, `0` B scratch, `0` VGPR spills, `9` waves/SIMD, but `19` SGPRs spill to VGPR lanes due to 64-bit stride arguments in `GdpRecMeta`. If decode latency is bottlenecked in GDP, pack row/col strides into `int32_t` (keeping `int64_t` only for `st0`).
   - Also currently loops sequentially over tokens `t = t0..t1-1` (fast for decode and short prefill, O(T) serial per head for long prefill); chunked parallel scan (WY / block Householder) is a natural follow-up optimization for >4K prefill throughput.
2. **`dsa_token_select_kernel` (`libgfx1030/r2d_nemochonk.hip`):**
   - Ported from `libr4d`'s 4-pass radix select with `wave32` `__shfl_up` / `__shfl_down` scans (`nc_wave_prefix_u32` / `nc_wave_suffix_u32`) and `window = 0`. Verify exact slot-set parity against `libref` at `rem_end > topk` (e.g. `seq_len = 4096, topk = 2048`) AND tie-breaking when multiple tokens share equal scores.
3. **`dsa_token_score_kernel` (`libgfx1030/r2d_nemochonk.hip`):**
   - Uses software E4M3 decode (`r2d_fp8::e4m3`) on `wave32` with `H * n` dynamic LDS (`512` B for Nano `H=4`, `1024` B for Flash `H=8`). Verify long-context (`>32K`) performance; a 256-entry LDS E4M3 LUT or multi-key tiling can accelerate long-context scoring if it shows up in `--profile-ops`.
4. **`sparse_mqa_attn_kernel` (`libgfx1030/r2d_nemochonk.hip`):**
   - `1` wave32 per `(m, h)` (`49` VGPRs, `16` waves/SIMD, `0` LDS for `head_dim=256`). At decode (`M=1`, `H=16`, `max_sel=2048`), only `16` waves launch (`4` workgroups); adding split-KV across `max_sel` for small `M` is the #1 decode speedup opportunity once correctness is verified.
5. **Direct OCP MXFP4 MoE (`moe_gemm_mxfp4a8`, `parts=1`) at NemoChonk shapes:**
   - Verify `r2d_moe_mxfp4.hip` at `K=768, N=4096` (Nano `w1`) and `K=4096, N=768` (Nano `w2`), plus `K=1536, N=7168` (Flash) with `parts=1`, `a_order="token"` and `"sorted"`, `n_expert=128` (4-way EP) and `512` (1-GPU).
6. **Deferred items (out of scope for language-only bring-up):**
   - Vision encoder (`vision_encoder.*`, `vision_language_adapter.*`) and MTP speculative heads (`mtp_layers.*`) are cleanly ignored by `--language-model-only`.
   - Chat template / reasoning-tag (`[THINK]`/`[/THINK]`) parser integration in `core/text/chatparse*` can be wired once prompt formatting is confirmed on Nano-95B.
