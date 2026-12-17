/* r2d_ds41_ggml.hip -- the GEMMs over llama.cpp's own GGUF blocks, which a model whose weights are
 * GGUF blocks declares (deepseek41, nemotronh): gemm_nt_ggml, moe_gemm_ggml, logits_gemm_ggml and
 * embed_lookup_ggml (libref/ref_ggml.cpp is the oracle).
 *
 * The weight is the type's native blocks, rows back to back as r2d_ds41_ggml_layout.cpp (libref's
 * layout) writes them, K / block * block_bytes bytes a row; the engine hands it as u8 with the
 * DECLARED shape [N, K], so the row stride comes from the type, never from the operand. A float
 * [N, K] weight is the logical form (rad-kbench's random operands) and is read as it is.
 *
 * Arithmetic, as libref: every weight value is dequantised to f32 exactly as llama.cpp's
 * dequantize_row_<type> computes it (libquant/lq_ggml_dequant.cpp: the same operations in the same
 * order, d widened from f16 exactly), multiplied by the bf16 activation widened to f32 (a rounded
 * product, no FMA: the unit is -ffp-contract=off) and summed in f32, then rounded once to the
 * output dtype. Only the order of the sum differs from libref's index order.
 *
 * Two paths a op, picked by the row band:
 *   gemv  (M <= 16): the weight streamed once. A wave owns 1 or 2 weight rows; its lanes walk the
 *         row's 32-value units (lane = unit mod 32), each unit decoded into registers and dotted
 *         with every activation row, the activation chunk staged once a block in LDS as f32. A
 *         wave butterfly closes each sum. Up to 8 activation rows a pass, 16 in two.
 *   WMMA  (above the decode bands; every block type but iq4_nl): gg_wm_kernel, RDNA4's
 *         v_wmma_f32_16x16x16_bf16 on bf16-exact unscaled grid values with each scale group's f32
 *         scale applied once to the group's f32 partial (see its section): libref's weight values,
 *         another summation order.
 *   tiled (the rest: the float form, IQ4_NL, K not a multiple of 128): 128 x 128 output tiles, the
 *         weight tile dequantised into LDS once a 32-value slab and reused by 128 activation rows,
 *         the next slab's raw blocks prefetched into registers; f32 multiply-add on 8 x 8 register
 *         tiles.
 * A unit is 32 values of one block in four groups of 8 consecutive values; for the K-quants its
 * groups follow llama.cpp's own bit layout (Q6_K: one l-range of 8 over the four quarter planes of
 * a half), so every byte a lane loads is used once.
 *
 * Block formats and the I-quant grids follow ggml (ggml-common.h, ggml-quants.c) and llama.cpp's
 * ggml-cuda mmvq/mmq (MIT, the ggml authors), used as a design reference; the grid tables below
 * are generated from libquant/lq_ggml_tables.cpp (ggml-common.h's, verbatim; IQ1_S's stored as
 * grid + 1 so a value is an unsigned byte).
 */
#define R2D_GG_HOST_ONLY 1
#include "r2d_ds41_ggml_impl.h"

namespace {

using namespace r2d_gg;

/* The activation rows staged whole in LDS: a row is K floats plus a pad of 4 every 32 (XR), and
 * as many rows as fit 36 KiB, at most `xm` (0 when one row does not fit). Past that a pass's rows
 * are staged in chunks of KC values, a multiple of 1024 (32 units of 32), as many as fit the same
 * 36 KiB for `xm` rows. Returns the buffer's floats. */
long long gg_xbuf(int xm, long long K, int* xlm, int* xr, int* kc) {
    *xr = (int)(K + K / 8);
    const long long f = 9216 / (K + K / 8);
    *xlm = (int)(f < xm ? f : xm);
    long long c = 9216 / ((long long)xm * 1152);
    if (c < 1) c = 1;
    const long long kr = (K + 1023) / 1024 * 1024;
    *kc = (int)(1024LL * c < kr ? 1024LL * c : kr);
    const long long whole = (long long)*xlm * *xr, chunk = (long long)xm * (*kc + *kc / 8);
    return *xlm >= xm ? whole : (whole > chunk ? whole : chunk);
}

bool gg_inner1(const RadTensor* t) { return t->rank < 2 || t->shape[t->rank - 1] == 1 || t->stride[t->rank - 1] == 1; }
bool gg_al16(const void* p, long long ld) { return ((uintptr_t)p & 15u) == 0 && ld % 8 == 0; }


int gg_launch_gemv(RadStream s, int ty, int rpw, bool moe, bool f32out, const GgGemvArgs& A,
                   unsigned grid, unsigned lds, bool chain) {
    switch (ty) {
    case GG_Q8_0: return launch_gemv_q8_0(s, rpw, moe, f32out, A, grid, lds, chain);
    case GG_Q5_K: return launch_gemv_q5_k(s, rpw, moe, f32out, A, grid, lds, chain);
    case GG_Q6_K: return launch_gemv_q6_k(s, rpw, moe, f32out, A, grid, lds, chain);
    case GG_IQ4_NL: return launch_gemv_iq4_nl(s, rpw, moe, f32out, A, grid, lds, chain);
    case GG_IQ2_XXS: return launch_gemv_iq2_xxs(s, rpw, moe, f32out, A, grid, lds, chain);
    case GG_IQ1_S: return launch_gemv_iq1_s(s, rpw, moe, f32out, A, grid, lds, chain);
    case GG_IQ3_XXS: return launch_gemv_iq3_xxs(s, rpw, moe, f32out, A, grid, lds, chain);
    case GG_F32: return launch_gemv_f32(s, rpw, moe, f32out, A, grid, lds, chain);
    default: return R2D_NO(RAD_E_DTYPE);
    }
}

int gg_launch_mdd(RadStream s, int ty, int UK, int xmx, const GgMdArgs& A, unsigned grid, unsigned lds,
                  bool chain) {
    if (ty == GG_IQ1_S) return launch_mdd_iq1_s(s, UK, xmx, A, grid, lds, chain);
    if (ty == GG_IQ2_XXS) return launch_mdd_iq2_xxs(s, UK, xmx, A, grid, lds, chain);
    return R2D_NO(RAD_E_DTYPE);
}

int gg_launch_md(RadStream s, int ty, int UK, int xmx, const GgMdArgs& A, unsigned grid, unsigned lds,
                 bool chain) {
    switch (ty) {
    case GG_Q8_0: return launch_md_q8_0(s, UK, xmx, A, grid, lds, chain);
    case GG_Q5_K: return launch_md_q5_k(s, UK, xmx, A, grid, lds, chain);
    case GG_Q6_K: return launch_md_q6_k(s, UK, xmx, A, grid, lds, chain);
    case GG_IQ4_NL: return launch_md_iq4_nl(s, UK, xmx, A, grid, lds, chain);
    case GG_IQ2_XXS:
        if (UK <= 96) return launch_md_iq2_xxs_r4f3(s, xmx, A, grid, lds, chain);
        if (UK <= 160) return launch_md_iq2_xxs_r4f5(s, xmx, A, grid, lds, chain);
        return launch_md_iq2_xxs_r2f8(s, xmx, A, grid, lds, chain);
    case GG_IQ1_S:
        if (chain) {
            if (UK <= 96) return launch_md_iq1_s_chain_r4f3(s, xmx, A, grid, lds);
            if (UK <= 160) return launch_md_iq1_s_chain_r4f5(s, xmx, A, grid, lds);
            return launch_md_iq1_s_chain_r2f8(s, xmx, A, grid, lds);
        }
        if (UK <= 96) return launch_md_iq1_s_r4f3(s, xmx, A, grid, lds);
        if (UK <= 160) return launch_md_iq1_s_r4f5(s, xmx, A, grid, lds);
        return launch_md_iq1_s_r2f8(s, xmx, A, grid, lds);
    case GG_IQ3_XXS: return launch_md_iq3_xxs(s, UK, xmx, A, grid, lds, chain);
    case GG_F32: return launch_md_f32(s, UK, xmx, A, grid, lds, chain);
    default: return R2D_NO(RAD_E_DTYPE);
    }
}

/* The device's compute units, once a device. */
int gg_cu_count() {
    static int cache[64];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 64;
    if (cache[dev] <= 0) {
        int v = 0;
        if (hipDeviceGetAttribute(&v, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || v <= 0) v = 64;
        cache[dev] = v;
    }
    return cache[dev];
}


int gg_launch_tiled(RadStream s, int ty, int bm, bool moe, bool f32out, const GgTiledArgs& A,
                    dim3 grid, unsigned lds) {
    switch (ty) {
    case GG_Q8_0: return launch_tiled_q8_0(s, bm, moe, f32out, A, grid, lds);
    case GG_Q5_K: return launch_tiled_q5_k(s, bm, moe, f32out, A, grid, lds);
    case GG_Q6_K: return launch_tiled_q6_k(s, bm, moe, f32out, A, grid, lds);
    case GG_IQ4_NL: return launch_tiled_iq4_nl(s, bm, moe, f32out, A, grid, lds);
    case GG_IQ2_XXS: return launch_tiled_iq2_xxs(s, bm, moe, f32out, A, grid, lds);
    case GG_IQ1_S: return launch_tiled_iq1_s(s, bm, moe, f32out, A, grid, lds);
    case GG_IQ3_XXS: return launch_tiled_iq3_xxs(s, bm, moe, f32out, A, grid, lds);
    case GG_F32: return launch_tiled_f32(s, bm, moe, f32out, A, grid, lds);
    default: return R2D_NO(RAD_E_DTYPE);
    }
}

int gg_launch_embed(RadStream s, int ty, const int32_t* tok, const uint8_t* w, long long w_ld,
                    uint16_t* x, long long x_ld, int M, int E, int V, long long voff, float mult, bool chain) {
    const unsigned grid = (unsigned)(M < 4096 ? M : 4096);
    const unsigned lds = (unsigned)gg_r16(gg_tab_bytes(ty));
    switch (ty) {
    case GG_Q8_0: return launch_embed_q8_0(s, tok, w, w_ld, x, x_ld, M, E, V, voff, mult, grid, lds, chain);
    case GG_Q5_K: return launch_embed_q5_k(s, tok, w, w_ld, x, x_ld, M, E, V, voff, mult, grid, lds, chain);
    case GG_Q6_K: return launch_embed_q6_k(s, tok, w, w_ld, x, x_ld, M, E, V, voff, mult, grid, lds, chain);
    case GG_IQ4_NL: return launch_embed_iq4_nl(s, tok, w, w_ld, x, x_ld, M, E, V, voff, mult, grid, lds, chain);
    case GG_IQ2_XXS: return launch_embed_iq2_xxs(s, tok, w, w_ld, x, x_ld, M, E, V, voff, mult, grid, lds, chain);
    case GG_IQ1_S: return launch_embed_iq1_s(s, tok, w, w_ld, x, x_ld, M, E, V, voff, mult, grid, lds, chain);
    case GG_IQ3_XXS: return launch_embed_iq3_xxs(s, tok, w, w_ld, x, x_ld, M, E, V, voff, mult, grid, lds, chain);
    case GG_F32: return launch_embed_f32(s, tok, w, w_ld, x, x_ld, M, E, V, voff, mult, grid, lds, chain);
    default: return R2D_NO(RAD_E_DTYPE);
    }
}

/* The weight operand of a linear: native blocks (u8, [N, K] declared or [N, row bytes]) or the
 * float logical form [N, K]. Sets the kernel type and the row stride in bytes. */
int gg_weight2(const RadTensor* w, const GgType* gt, long long N, long long K, int* ty, long long* ld) {
    if (!w || !w->data || w->rank != 2 || w->shape[0] != N) return R2D_NO(RAD_E_SHAPE);
    const long long rb = K / gt->qk * gt->bb;
    if (w->dtype == RAD_U8) {
        if (w->shape[1] != rb && w->shape[1] != K) return R2D_NO(RAD_E_SHAPE);
        if (gt->t == GG_Q5_K && ((uintptr_t)w->data & 3u)) return R2D_NO(RAD_E_STRIDE);
        if ((uintptr_t)w->data & 1u) return R2D_NO(RAD_E_STRIDE);
        *ty = gt->t;
        *ld = rb;
        return RAD_OK;
    }
    if (w->dtype == RAD_F32) {
        if (w->shape[1] != K || !gg_inner1(w) || ((uintptr_t)w->data & 3u)) return R2D_NO(RAD_E_SHAPE);
        *ty = GG_F32;
        *ld = (long long)w->stride[0] * 4;
        return RAD_OK;
    }
    return R2D_NO(RAD_E_DTYPE);
}

/* gemm_nt_ggml and logits_gemm_ggml: y[M, N] = x[M, K] . w[N, K]^T. */
int gg_gemm(const RadArgs* a, RadStream s, const char* nN, const char* nK, bool logits, bool gemv) {
    if (!a || a->n_t < 3) return R2D_NO(RAD_E_INVAL);
    const RadTensor *x = r2d_opt(a, 0), *w = r2d_opt(a, 1), *y = r2d_opt(a, 2);
    if (!x || !w || !y || !x->data || !w->data || !y->data) return R2D_NO(RAD_E_INVAL);
    const GgType* gt = gg_type(r2d_gets(a, "type"));
    if (!gt) return R2D_NO(RAD_E_DTYPE);
    const long long N = r2d_geti_or(a, nN, 0), K = r2d_geti_or(a, nK, 0);
    if (N <= 0 || K <= 0 || K % gt->qk || N > 0x7fffffffLL || K > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if (x->rank != 2 || x->dtype != RAD_BF16 || x->shape[1] != K || !gg_inner1(x)) return R2D_NO(RAD_E_SHAPE);
    const long long M = x->shape[0], Mb = r2d_geti_or(a, "M", 0);
    if (M <= 0 || M > 0x7fffffffLL || (Mb > 0 && M > Mb)) return R2D_NO(RAD_E_SHAPE);
    if (y->rank != 2 || y->dtype != (logits ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16) ||
        y->shape[1] != N || y->shape[0] < M || !gg_inner1(y))
        return R2D_NO(RAD_E_SHAPE);
    int ty = 0;
    long long w_ld = 0;
    const int rc = gg_weight2(w, gt, N, K, &ty, &w_ld);
    if (rc != RAD_OK) return rc;
    const long long x_ld = M > 1 ? x->stride[0] : K, y_ld = M > 1 ? y->stride[0] : N;
    const int x_al = gg_al16(x->data, x_ld) ? 1 : 0;
    const long long tb = gg_r16(gg_tab_bytes(ty));
    /* The row's `chain` parameter (RadKernelChainFn): the decode band's kernels in their chained forms. */
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && r2d_chain_rows_ok(M);
    /* Every pass of up to kGgDecodeRows rows runs the decode kernel, whichever row (gemv or tiled)
     * the engine picked: a row's outputs are then the same bits whatever else is in the pass
     * (decode, a speculative verify pass and a short prefill agree); the tiled kernel sums in
     * another order. */
    (void)gemv;
    if (M <= kGgDecodeRows) {
        /* The multi-row form (r2d_ds41_ggml_mr.hip) at the shapes its measured table names (unless
         * r2d_gg_mr_set(0) turned it off) or when pinned; it declines the rest to the stock kernel below; the
         * same bits. */
        if (r2d_gg_mr_on()) {
            const R2dGgMrCall c{ ty, logits, (const uint16_t*)x->data, x_ld, x_al, (const uint8_t*)w->data, w_ld,
                                 y->data, y_ld, (int)M, (int)N, (int)K, chain };
            const int mr = r2d_gg_mr_gemm(s, c);
            if (mr != R2D_GG_MR_DECLINE) return mr;
        }
        GgGemvArgs A{};
        A.x = (const uint16_t*)x->data; A.x_ld = x_ld;
        A.w = (const uint8_t*)w->data; A.wtab = nullptr; A.w_ld = w_ld; A.w_es = 0;
        A.y = y->data; A.y_ld = y_ld;
        A.M = (int)M; A.N = (int)N; A.K = (int)K;
        A.XM = (int)(M < kGgXM ? M : kGgXM);
        const long long xbuf = gg_xbuf(A.XM, K, &A.XLM, &A.XR, &A.KC);
        const int rpw = (M >= 3 && ty != GG_F32 && (N + 15) / 16 >= 128) ? 2 : 1;
        const long long nrg = (N + 8 * rpw - 1) / (8 * rpw);
        A.rgpi = 1; A.ipe = (int)nrg;
        A.x_al = x_al;
        A.live_off = (int)tb; A.x_off = (int)tb;
        const long long lds = tb + xbuf * 4;
        /* A block per row group, not capped: a decode pass over more blocks is faster than one capped at 256
         * blocks, and a cap of 64 is clearly slower. The rows are independent, so the bits do not change. */
        const unsigned grid = (unsigned)nrg;
        return gg_launch_gemv(s, ty, rpw, false, logits, A, grid, (unsigned)lds, chain);
    }
    GgTiledArgs A{};
    A.x = (const uint16_t*)x->data; A.x_ld = x_ld;
    A.w = (const uint8_t*)w->data; A.wtab = nullptr; A.w_ld = w_ld; A.w_es = 0;
    A.y = y->data; A.y_ld = y_ld;
    A.M = (int)M; A.N = (int)N; A.K = (int)K;
    A.x_al = x_al; A.tab_bytes = (int)tb;
    const long long gy = (N + kTN - 1) / kTN;
    if (gy > 65535) return R2D_NO(RAD_E_SHAPE);
    const int bm = M <= 64 ? 32 : 128;
    const dim3 grid((unsigned)((M + bm - 1) / bm), (unsigned)gy);
    return gg_launch_tiled(s, ty, bm, false, logits, A, grid, (unsigned)(tb + 32 * (kTP + bm + 4) * 4));
}

/* moe_gemm_ggml: y[i] = a[row(i)] . w[e(i)]^T over the expert-sorted rows. */
int gg_moe(const RadArgs* a, RadStream s, bool gemv) {
    if (!a || a->n_t < 5) return R2D_NO(RAD_E_INVAL);
    const RadTensor *A_ = r2d_opt(a, 0), *W = r2d_opt(a, 1), *so = r2d_opt(a, 2), *of = r2d_opt(a, 3),
                    *Y = r2d_opt(a, 4);
    if (!A_ || !W || !so || !of || !Y || !A_->data || !W->data || !so->data || !of->data || !Y->data)
        return R2D_NO(RAD_E_INVAL);
    const GgType* gt = gg_type(r2d_gets(a, "type"));
    if (!gt) return R2D_NO(RAD_E_DTYPE);
    const long long N = r2d_geti_or(a, "N", 0), K = r2d_geti_or(a, "K", 0);
    const long long ne = r2d_geti_or(a, "n_expert", 0), top_k = r2d_geti_or(a, "top_k", 0);
    const char* ord = r2d_gets(a, "a_order");
    const bool a_sorted = ord && !std::strcmp(ord, "sorted");
    if (ord && !a_sorted && std::strcmp(ord, "token")) return R2D_NO(RAD_E_UNSUPPORTED);
    if (N <= 0 || K <= 0 || K % gt->qk || ne <= 0 || ne > kGgMaxExpert || top_k <= 0 ||
        N > 0x7fffffffLL || K > 0x7fffffffLL)
        return R2D_NO(RAD_E_SHAPE);
    if (A_->rank != 2 || A_->dtype != RAD_BF16 || A_->shape[1] != K || !gg_inner1(A_)) return R2D_NO(RAD_E_SHAPE);
    if (Y->rank != 2 || Y->dtype != RAD_BF16 || Y->shape[1] != N || !gg_inner1(Y)) return R2D_NO(RAD_E_SHAPE);
    const long long T = Y->shape[0], AR = A_->shape[0];
    if (T <= 0 || AR <= 0 || T > 0x7fffffffLL || AR > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if ((so->dtype != RAD_I32 && so->dtype != RAD_U32) || (of->dtype != RAD_I32 && of->dtype != RAD_U32) ||
        !r2d_contig(so) || !r2d_contig(of))
        return R2D_NO(RAD_E_DTYPE);
    if (r2d_numel(so) < T || r2d_numel(of) < ne + 1) return R2D_NO(RAD_E_SHAPE);
    if (W->rank != 3 || W->shape[0] < ne || W->shape[1] != N) return R2D_NO(RAD_E_SHAPE);
    const long long rb = K / gt->qk * gt->bb;
    int ty = 0;
    long long w_ld = 0, w_es = 0;
    const bool table = W->stride[0] == 0;
    if (W->dtype == RAD_U8) {
        if (W->shape[2] != rb && W->shape[2] != K) return R2D_NO(RAD_E_SHAPE);
        ty = gt->t;
        w_ld = rb;
        w_es = N * rb;
        if (!table && ((uintptr_t)W->data & (gt->t == GG_Q5_K ? 3u : 1u))) return R2D_NO(RAD_E_STRIDE);
    } else if (W->dtype == RAD_F32) {
        if (W->shape[2] != K || W->stride[2] != 1) return R2D_NO(RAD_E_SHAPE);
        ty = GG_F32;
        w_ld = (long long)W->stride[1] * 4;
        w_es = (long long)W->stride[0] * 4;
    } else {
        return R2D_NO(RAD_E_DTYPE);
    }
    const long long x_ld = AR > 1 ? A_->stride[0] : K, y_ld = T > 1 ? Y->stride[0] : N;
    const long long tb = gg_r16(gg_tab_bytes(ty));
    const long long tokens = a_sorted ? (T + top_k - 1) / top_k : AR;
    const long long L = ne < T ? ne : T;       /* experts that can have rows */
    /* Chain routed GGML experts only at low decode heights (<= 4 tokens): at higher concurrency
     * their launched-ahead blocks hold compute units needed by wider kernels in front of them. */
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && tokens <= 4 && r2d_chain_rows_ok(tokens);
    /* The decode kernel (gg_md_kernel) when the routing fits its lists and a row fits LDS (64 KiB). */
    /* The I-quants' dot path: bf16 rows, each with its unit sums for IQ1_S. */
    /* Every pass whose sorted rows fit the decode kernels' lists takes them, whichever row (gemv or
     * tiled) the engine picked: a token's outputs are then the same bits whatever else is in the
     * pass (decode, a speculative verify pass and a short prefill agree). */
    if (T <= kMdMaxT && (ty == GG_IQ1_S || ty == GG_IQ2_XXS)) {
        const long long tbd = gg_r16(ty == GG_IQ1_S ? kMddTab1 : kMddTab2);
        const long long meta = gg_r16(8LL * kMdMaxT + 4LL * (3 * kMdMaxT + 1 + 3));
        const long long temp = gg_r16(8 * ne + 4 * (ne + 1) + 12 * T);
        const long long rowb = 2 * K + 4 * (K / 32) + 4;    /* bf16 row, unit sums, flag */
        long long xb = kMdLds > tbd + meta + 16 ? (kMdLds - tbd - meta - 16) / rowb : 0;
        if (xb > T) xb = T;
        const long long xbytes = gg_r16(xb * rowb) > temp ? gg_r16(xb * rowb) : temp;
        if (xb >= 1 && tbd + meta + xbytes <= kMdLds) {
            GgMdArgs A{};
            A.x = (const uint16_t*)A_->data; A.x_ld = x_ld;
            A.w = table ? nullptr : (const uint8_t*)W->data;
            A.wtab = table ? (const uint8_t* const*)W->data : nullptr;
            A.w_ld = w_ld; A.w_es = w_es;
            A.y = (uint16_t*)Y->data; A.y_ld = y_ld;
            A.sorted = (const int32_t*)so->data; A.off = (const int32_t*)of->data;
            A.T = (int)T; A.N = (int)N; A.K = (int)K;
            A.n_expert = (int)ne; A.top_k = (int)top_k; A.a_sorted = a_sorted ? 1 : 0; A.AR = (int)AR;
            A.x_al = gg_al16(A_->data, x_ld) ? 1 : 0;
            A.XB = (int)xb;
            /* A row a segment: an expert with r live rows streams r times (the decode routing gives
             * most live experts one row; the repeats mostly hit L2), every task on the one-row
             * pipelined form, no straggling multi-row tasks. */
            const int xmx = 1;
            A.XM = 1;
            A.meta_off = (int)tbd;
            A.x_off = (int)(tbd + meta);
            A.xs_off = (int)(tbd + meta + xb * 2 * K);
            A.raw_off = -1;
            A.raw_wave = 0;
            const unsigned lds = (unsigned)(tbd + meta + xbytes);
            /* Blocks a CU: as many as its LDS holds (a WGP's 128 KiB), at most two. */
            long long bpc = 131072 / lds;
            if (bpc > 2) bpc = 2;
            if (bpc < 1) bpc = 1;
            /* One token's routed rows: one block a CU is faster than two (1.25 and 1.5 a CU are slower than
             * either). A verify or prefill pass has the rows to use the second block and keeps it; one block a
             * CU slows it. */
            const long long gq = (long long)gg_cu_count() * (tokens <= 1 ? 1 : bpc);
            return gg_launch_mdd(s, ty, (int)(K / 32), xmx, A, (unsigned)gq, lds, chain);
        }
    }
    if (T <= kMdMaxT) {
        const long long meta = gg_r16(8LL * kMdMaxT + 4LL * (3 * kMdMaxT + 1 + 3));
        const long long temp = gg_r16(8 * ne + 4 * (ne + 1) + 12 * T);
        const long long room = kMdLds - tb - meta;
        /* One token: f32 rows (no widening in the loop), a segment a row. More: bf16 rows, up to
         * kMdXM a segment, as many staged together as fit. */
        const long long xbf = room > 0 ? room / (2 * K) : 0;
        const bool bf = tokens >= 2 && xbf >= 2;
        long long xb = room > 0 ? room / ((bf ? 2 : 4) * K) : 0;
        if (xb > T) xb = T;
        /* The I-quants' chunk buffers (md_step_stg): RPW rows of 4 blocks a wave, 16 waves. */
        const long long uk_ = K / gt->qk * (gt->qk == 256 ? 8 : 1);
        const bool iq = ty == GG_IQ1_S || ty == GG_IQ2_XXS;
        const long long rwave = iq ? (uk_ <= 160 ? 4 : 2) * ((4 * gt->bb + 15) / 16 * 16) : 0;
        const long long rbytes = rwave * 16;
        if (rbytes && xb > 1 && tb + meta + xb * (bf ? 2 : 4) * K + rbytes > kMdLds) {
            const long long r2 = (kMdLds - tb - meta - rbytes) / ((bf ? 2 : 4) * K);
            if (r2 >= (bf ? 2 : 1)) xb = r2;
        }
        const long long xbytes = xb * (bf ? 2 : 4) * K > temp ? xb * (bf ? 2 : 4) * K : temp;
        const bool stg = rbytes && tb + meta + xbytes + rbytes <= kMdLds;
        if (xb >= 1 && tb + meta + xbytes <= kMdLds) {
            GgMdArgs A{};
            A.x = (const uint16_t*)A_->data; A.x_ld = x_ld;
            A.w = table ? nullptr : (const uint8_t*)W->data;
            A.wtab = table ? (const uint8_t* const*)W->data : nullptr;
            A.w_ld = w_ld; A.w_es = w_es;
            A.y = (uint16_t*)Y->data; A.y_ld = y_ld;
            A.sorted = (const int32_t*)so->data; A.off = (const int32_t*)of->data;
            A.T = (int)T; A.N = (int)N; A.K = (int)K;
            A.n_expert = (int)ne; A.top_k = (int)top_k; A.a_sorted = a_sorted ? 1 : 0; A.AR = (int)AR;
            A.x_al = gg_al16(A_->data, x_ld) ? 1 : 0;
            A.XB = (int)xb;
            long long xm = bf ? (xb < kMdXM ? xb : kMdXM) : 1;
            if (xm > tokens) xm = tokens < 1 ? 1 : tokens;
            A.XM = (int)xm;
            A.meta_off = (int)tb;
            A.x_off = (int)(tb + meta);
            A.raw_off = stg ? (int)(tb + meta + xbytes) : -1;
            A.raw_wave = (int)rwave;
            const unsigned lds = (unsigned)(tb + meta + xbytes + (stg ? rbytes : 0));
            const int per_cu = (int)(65536 / lds);
            const long long gq = (long long)gg_cu_count() * (per_cu < 1 ? 1 : per_cu);
            const unsigned grid = (unsigned)(gq < 1 ? 1 : gq);
            const int UK = (int)(K / gt->qk * (gt->qk == 256 ? 8 : 1));
            const int ukf = ty == GG_F32 ? (int)(K / 32) : UK;
            const int xmx = bf ? kMdXM : 1;
            return gg_launch_md(s, ty, ukf, xmx, A, grid, lds, chain);
        }
    }
    if (gemv && tokens <= 16) {
        GgGemvArgs A{};
        A.x = (const uint16_t*)A_->data; A.x_ld = x_ld;
        A.w = table ? nullptr : (const uint8_t*)W->data;
        A.wtab = table ? (const uint8_t* const*)W->data : nullptr;
        A.w_ld = w_ld; A.w_es = w_es;
        A.y = Y->data; A.y_ld = y_ld;
        A.sorted = (const int32_t*)so->data; A.off = (const int32_t*)of->data;
        A.M = (int)T; A.N = (int)N; A.K = (int)K;
        /* An expert's run is at most a row a token under a valid routing (top-k picks distinct
         * experts); a longer one takes more passes. */
        A.XM = (int)(tokens < kGgXM ? (tokens < 1 ? 1 : tokens) : kGgXM);
        const long long xbuf = gg_xbuf(A.XM, K, &A.XLM, &A.XR, &A.KC);
        /* Two weight rows a wave on wide experts of the multi-word unit types (twice the loads in
         * flight); the I-quants' three-word units already keep eight in flight a lane. */
        const int rpw = (ty != GG_F32 && ty != GG_IQ1_S && ty != GG_IQ2_XXS && N >= 1024) ? 2 : 1;
        const long long nrg = (N + 8 * rpw - 1) / (8 * rpw);
        long long rgpi = (L * nrg + 255) / 256;
        if (rgpi < 1) rgpi = 1;
        const long long ipe = (nrg + rgpi - 1) / rgpi;
        A.rgpi = (int)rgpi; A.ipe = (int)ipe;
        A.n_expert = (int)ne; A.top_k = (int)top_k; A.a_sorted = a_sorted ? 1 : 0; A.AR = (int)AR;
        A.x_al = gg_al16(A_->data, x_ld) ? 1 : 0;
        A.live_off = (int)tb;
        A.x_off = (int)(tb + gg_r16(ne * 4));
        const long long lds = A.x_off + xbuf * 4;
        const long long items = L * ipe;
        const unsigned grid = (unsigned)(items < 256 ? items : 256);
        return gg_launch_gemv(s, ty, rpw, true, false, A, grid, (unsigned)lds, chain);
    }
    GgTiledArgs A{};
    A.x = (const uint16_t*)A_->data; A.x_ld = x_ld;
    A.w = table ? nullptr : (const uint8_t*)W->data;
    A.wtab = table ? (const uint8_t* const*)W->data : nullptr;
    A.w_ld = w_ld; A.w_es = w_es;
    A.y = Y->data; A.y_ld = y_ld;
    A.sorted = (const int32_t*)so->data; A.off = (const int32_t*)of->data;
    A.M = (int)T; A.N = (int)N; A.K = (int)K;
    A.n_expert = (int)ne; A.top_k = (int)top_k; A.a_sorted = a_sorted ? 1 : 0; A.AR = (int)AR;
    A.x_al = gg_al16(A_->data, x_ld) ? 1 : 0;
    A.tab_bytes = (int)tb;
    /* 32-row tiles while the experts' runs average under 64 rows (prefill over many experts). */
    const int bm = T < 64 * L ? 32 : 128;
    const long long gx = (T + bm - 1) / bm + L, gy = (N + kTN - 1) / kTN;
    if (gy > 65535 || gx > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    return gg_launch_tiled(s, ty, bm, true, false, A, dim3((unsigned)gx, (unsigned)gy),
                           (unsigned)(tb + 32 * (kTP + bm + 4) * 4));
}

}  // namespace

extern "C" int r2d_rad_gemm_nt_ggml_gemv(const RadArgs* a, RadStream s) { return gg_gemm(a, s, "N", "K", false, true); }
extern "C" int r2d_rad_gemm_nt_ggml_tiled(const RadArgs* a, RadStream s) { return gg_gemm(a, s, "N", "K", false, false); }
extern "C" int r2d_rad_logits_gemm_ggml_gemv(const RadArgs* a, RadStream s) {
    return gg_gemm(a, s, "n_vocab", "n_embd", true, true);
}
extern "C" int r2d_rad_logits_gemm_ggml_tiled(const RadArgs* a, RadStream s) {
    return gg_gemm(a, s, "n_vocab", "n_embd", true, false);
}
extern "C" int r2d_rad_moe_gemm_ggml_gemv(const RadArgs* a, RadStream s) { return gg_moe(a, s, true); }
extern "C" int r2d_rad_moe_gemm_ggml_tiled(const RadArgs* a, RadStream s) { return gg_moe(a, s, false); }

/* embed_lookup_ggml: the id's row dequantised, times `mult`, rounded once. A negative id or one
 * outside [vocab_offset, vocab_offset + n_vocab) writes a zero row (libref also refuses an id past
 * the vocabulary on a rank holding all of it, which a device launch cannot see). */
extern "C" int r2d_rad_embed_lookup_ggml(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return R2D_NO(RAD_E_INVAL);
    const RadTensor *tok = r2d_opt(a, 0), *w = r2d_opt(a, 1), *x = r2d_opt(a, 2);
    if (!tok || !w || !x || !tok->data || !w->data || !x->data) return R2D_NO(RAD_E_INVAL);
    const GgType* gt = gg_type(r2d_gets(a, "type"));
    if (!gt) return R2D_NO(RAD_E_DTYPE);
    const long long E = r2d_geti_or(a, "n_embd", 0), V = r2d_geti_or(a, "n_vocab", 0);
    const long long voff = r2d_geti_or(a, "vocab_offset", 0);
    if (E <= 0 || V <= 0 || voff < 0 || E % gt->qk || E > 0x7fffffffLL || V > 0x7fffffffLL)
        return R2D_NO(RAD_E_SHAPE);
    if (tok->dtype != RAD_I32 || !r2d_contig(tok)) return R2D_NO(RAD_E_DTYPE);
    if (x->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (!w->data || w->rank != 2 || w->shape[0] < V) return R2D_NO(RAD_E_SHAPE);
    const long long rb = E / gt->qk * gt->bb;
    int ty = 0;
    long long w_ld = 0;
    if (w->dtype == RAD_U8) {
        if (w->shape[1] != rb && w->shape[1] != E) return R2D_NO(RAD_E_SHAPE);
        if ((uintptr_t)w->data & (gt->t == GG_Q5_K ? 3u : 1u)) return R2D_NO(RAD_E_STRIDE);
        ty = gt->t;
        w_ld = rb;
    } else if (w->dtype == RAD_F32) {
        if (w->shape[1] != E || !gg_inner1(w)) return R2D_NO(RAD_E_SHAPE);
        ty = GG_F32;
        w_ld = (long long)w->stride[0] * 4;
    } else {
        return R2D_NO(RAD_E_DTYPE);
    }
    long long M = 0;
    const long long x_ld = r2d_rows_pitch(x, E, &M);
    if (x_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || M > 0x7fffffffLL || r2d_numel(tok) < M) return R2D_NO(RAD_E_SHAPE);
    const float mult = (float)r2d_getf(a, "mult", 1.0);
    return gg_launch_embed(s, ty, (const int32_t*)tok->data, (const uint8_t*)w->data, w_ld,
                           (uint16_t*)x->data, x_ld, (int)M, (int)E, (int)V, voff, mult,
                           r2d_geti_or(a, "chain", 0) != 0 && r2d_chain_rows_ok(M));
}
