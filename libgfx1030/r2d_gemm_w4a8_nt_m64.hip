/* Derived from libr4d/r4d_gemm_w4a8_nt_m64.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gemm_w4a8_nt_m64.hip - r2d_gemm_w4a8_nt_m64: 4-bit-weight, 8-bit-activation skinny GEMM for
// M up to 64, gfx1151.  C[M,N] = A[M,K] @ dequant(Wq)[N,K]^T with A quantised per row.
//
// Complements r2d_gemm_w4a16_nt_m64, which is at the DRAM roofline at M=8 but capped by the f16
// matrix instruction at M=64 (72-78 TF/s against a 207 TF/s issue ceiling; removing the unpack
// barely helps). Every 8-bit form runs at twice the f16 rate:
//
//     v_wmma_f32_16x16x16_f16       207 TF/s      5.95 cyc/instr
//     v_wmma_f32_16x16x16_fp8_fp8   412           2.99
//     v_wmma_i32_16x16x16_iu8       407           3.03
//     v_wmma_i32_16x16x32_iu4       830           2.97
//
// The unpack is three instructions with no zero point. The weight is a 4-bit two's complement code
// placed in the high half of its byte: for q in -8..7 the byte 16*q is the signed int8 of 16*q:
//
//     lo = (w << 4) & 0xF0F0F0F0     bytes <- nibbles 0,2,4,6      (elements 0..3)
//     hi =  w       & 0xF0F0F0F0     bytes <- nibbles 1,3,5,7      (elements 4..7)
//
// Two v_and_b32 and one v_lshlrev_b32 per eight weights (eleven on the f16 route); the factor 16 is
// removed at the store. A symmetric grid needs no per-group row sum of A for a zero point.
//
// The weight is shared byte for byte with r2d_gemm_w4a16_nt_m64. Its f16 unpack pairs nibble 2b
// into element b and 2b+1 into element 4+b, the order the two masks above produce, and with a
// constant zero point 8 it computes the same n-8. Only the low half (the scale) of the
// (scale, -(1024+zero)) dword is read here. Small M stays on the f16 kernel, which needs no
// activation-quantiser launch.
//
// The activation is shuffled within each k step. Fragment element e of lane l is
// A[row][16s + 8*(e>>2) + 4*(l>>4) + (e&3)], two dwords eight bytes apart in a row-major A. The
// quantiser writes each step's sixteen bytes as [half 0's eight][half 1's eight], so a fragment is
// one global_load_b64 (32 loads per group instead of 64).
//
// Do not lay A out as two planes ([2][M][K/2]): it allows global_load_b128 but is slower, because
// one instruction then spans two distant regions and touches twice the cache lines. The shuffle
// keeps a wave within the same sixteen rows.
//
// The per-row activation scale is constant over n and groups, so it is applied once at the store.
// The loop keeps one v_cvt_f32_i32 per accumulator element per group. A wider group would suit this
// kernel alone; 128 keeps enough legal split-K counts for the f16 kernel at M=8 (one artifact
// feeds every W4 kernel).
#include "r2d_gemm_w4a8_nt_m64_impl.h"

static void r2d_gemm_w4a8_impl(long a, long ascale, long wq, long ws, long asum, long c,
                               int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                               bool asym, long stream, bool chain = false) {
  if (M < 1 || M > R2D_GEMM_W4A8_MAX_M)
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: M out of range");
  if (N % 16) throw std::runtime_error("r4d gemm_w4a8_nt_m64: N must be a multiple of 16");
  if (K % (SK * R2D_GEMM_W4A8_GROUP))
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: K must be divisible by SK*group");
  if (WV * SK * WAVE32 > R2D_W4A8_BOUNDS(MB, NPW))
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: WV*SK*32 exceeds this tile's launch bound");
  if (MB < 1 || MB > 4) throw std::runtime_error("r4d gemm_w4a8_nt_m64: MB must be 1..4");
  if (NPW != 1 && NPW != 2 && NPW != 4 && NPW != 8)
    throw std::runtime_error("r4d gemm_w4a8_nt_m64: NPW must be 1, 2, 4 or 8");
  const int ntiles = N / 16, mtiles = (M + 15) / 16;
  const int ncols = WV * NPW;
  dim3 grid((ntiles + ncols - 1) / ncols, (mtiles + MB - 1) / MB), block(WV * SK * WAVE32);
  size_t smem = (size_t)ncols * SK * 256 * sizeof(float);
  if (smem > 64 * 1024) throw std::runtime_error("r4d gemm_w4a8_nt_m64: WV*NPW*SK too large");
  auto Ap = (const signed char*)a;
  auto Sp = (const float*)ascale;
  auto Wp = (const unsigned*)wq;
  auto Zp = (const unsigned*)ws;
  auto Up = (const float*)asum;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
  if (asym) {
    r2d_w4a8_detail::launch_asym(grid, block, smem, st, Ap, Sp, Wp, Zp, Up, Cp, M, K, N, WV, SK, MB, NPW, NT, chain);
  } else {
    R2D_W4A8_DISPATCH(false);
  }
}

void r2d_gemm_w4a8_nt_m64(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          int WV, int SK, int MB, int NPW, int NT, long stream) {
  r2d_gemm_w4a8_impl(a, ascale, wq, ws, 0, c, M, K, N, WV, SK, MB, NPW, NT, false, stream);
}

// Asymmetric grid: the nibble is read unsigned and the zero point is corrected with the per-row
// per-group activation sums from r2d_quant_act_i8_asum. `asum` is [K/group][Mpad] float,
// Mpad = ceil(M/16)*16 (see the kernel). Allocate it zeroed.
void r2d_gemm_w4a8_asym_nt_m64(long a, long ascale, long wq, long ws, long asum, long c,
                               int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                               long stream) {
  if (!asum) throw std::runtime_error("r4d gemm_w4a8_asym_nt_m64: asum is required");
  r2d_gemm_w4a8_impl(a, ascale, wq, ws, asum, c, M, K, N, WV, SK, MB, NPW, NT, true, stream);
}

int r2d_gemm_w4a8_nt_m64_max_m(void) { return R2D_GEMM_W4A8_MAX_M; }
int r2d_gemm_w4a8_nt_m64_group(void) { return R2D_GEMM_W4A8_GROUP; }

// ============================================================== the plugin ABI entry points
//
// The operand reader and the split law are in r2d_gemm_args.h; see libr2d/r2d_args.h.
/* ------------------------------------------------------------------ int8-activation grids */

/* The multi-user verify heights (33 to 64 rows: five to eight users of a DFlash2 verify, 8 rows a
 * user). The law's point there covers every row tile in one block at one N tile a wave (mb = all,
 * npw = 1), which re-reads the activation once a 16-column tile and holds MT accumulators a wave;
 * on 4x R9700 (one card, the 31B's per-card trunk shapes, every point byte-identical to the law's)
 * it ran a layer's four GEMMs in 259 us at 64 rows against 157 us here:
 *
 *                 q|k|v 3584x5376   o_proj 5376x2048   gate_up 10752x5376   down 5376x5376
 *   40 rows  law  46.4              27.4               67.1                 36.4
 *            here 22.0 (mb1 npw2)   21.1 (mb1 npw2)    58.8 (mb1 npw4)      30.8 (mb1 npw2)
 *   48 rows  law  31.4              30.4               71.9                 42.4
 *            here 22.2              21.2               58.9                 31.6
 *   56 rows  law  56.8              35.0               94.2                 62.4
 *            here 24.0 (mb1 npw2)   22.3 (mb2 npw1)    69.0 (mb2 npw4)      43.0 (mb1 npw2)
 *   64 rows  law  58.6              37.3               97.6                 65.2
 *            here 24.7              22.7               69.6                 44.0
 *
 * Neither axis moves a byte: the split stays the law's (a point whose wider block cannot hold it
 * is not taken, since a smaller split would regroup the K partials), and every output element
 * keeps its accumulation order. Only where neither `mb` nor `npw` was tuned. */
static void multi_user_point(const RadArgs* a, long long M, long long N, long long K, Cfg* c) {
    if (M <= 32 || M > 64) return;
    R2dGemmCfg cv;
    r2d_cfg_gemm(a, &cv);
    if (cv.mb > 0 || cv.npw > 1) return;
    int mb, npw;
    if (M <= 48)          { mb = 1; npw = N >= 8192 ? 4 : 2; }
    else if (N >= 8192)   { mb = 2; npw = 4; }
    else if (K <= 2048)   { mb = 2; npw = 1; }
    else                  { mb = 1; npw = 2; }
    if (c->wv * c->sk * WAVE32 > block_bound(BR_W4A8, mb, npw)) return;
    if ((size_t)c->wv * npw * c->sk * 256 * sizeof(float) > 64 * 1024) return;
    c->mb = mb;
    c->npw = npw;
}

/* The asymmetric grid is selected by `dtype`, not by the presence of a_sum (see is_asym). */

extern "C" int r2d_rad_gemm_w4a8_m64(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return R2D_NO(RAD_E_SHAPE);
    if (g.M > r2d_gemm_w4a8_nt_m64_max_m()) return R2D_NO(RAD_E_SHAPE);
    if (!g.ascale) return R2D_NO(RAD_E_INVAL);
    const int group = r2d_gemm_w4a8_nt_m64_group();
    Cfg c;
    rc = cfg_for(a, g.K, g.M, group, BR_W4A8, &c);
    if (rc != RAD_OK) return rc;
    multi_user_point(a, g.M, g.N, g.K, &c);

    /* the engine's chained launch (RadKernelChainFn), at decode heights only */
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && g.M <= 64;
    if (is_asym(a)) {
        if (!g.asum) return R2D_NO(RAD_E_INVAL);      /* the entry point throws "asum is required" */
        R2D_TRY("gemm_w4a8_asym_nt_m64",
            r2d_gemm_w4a8_impl(r2d_addr(g.a), r2d_addr(g.ascale), r2d_addr(g.b),
                               r2d_addr(g.bscale), r2d_addr(g.asum), r2d_addr(g.y),
                               (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw,
                               c.nt, true, (long)(uintptr_t)s, chain));
        return RAD_OK;
    }
    R2D_TRY("gemm_w4a8_nt_m64",
        r2d_gemm_w4a8_impl(r2d_addr(g.a), r2d_addr(g.ascale), r2d_addr(g.b),
                           r2d_addr(g.bscale), 0, r2d_addr(g.y),
                           (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw, c.nt,
                           false, (long)(uintptr_t)s, chain));
    return RAD_OK;
}

