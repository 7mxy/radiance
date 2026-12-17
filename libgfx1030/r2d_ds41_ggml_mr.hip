/* r2d_ds41_ggml_mr.hip -- gemm_nt_ggml / logits_gemm_ggml's decode band (M <= 48 activation rows)
 * in a multi-row form: every weight block read and dequantised ONCE for all the call's activation rows, with
 * each output's floating-point operations exactly those of the stock kernel (gg_gemv_kernel), so the bytes are
 * the same. On at the measured table's shapes (r2d_ds41_ggml_mr.h); gg_gemm calls it ahead of the stock launch.
 *
 * ---- why the stock decode band's cost grows with M (r2d_ds41_ggml.hip, gg_gemm's M <= 48 band)
 *
 *  (a) A pass takes at most kGgXM = 8 activation rows. Each block walks its weight row group once a pass, so
 *      above 8 rows the group is re-read (from L2) and re-dequantised ceil(M / 8) times: at M = 24 three times,
 *      at 48 six.
 *  (b) The activation rows are staged as f32 in a 36 KiB buffer (gg_xbuf, 9216 floats with a pad of 4 every
 *      32). A whole row of K = 5120 takes 5760 floats: one row fits (K 4096: 2, 2048: 4, 1280: 6, 768: 10). A
 *      pass with more rows than fit runs "chunked": K in chunks of 1024 values (2048 at 3-4 rows), restaged
 *      for EVERY row group (8 or 16 weight rows), each chunk between two block barriers around ONE unit a lane
 *      (a chunk is 32 units, lane = unit mod 32). The chunk's weight loads are issued only after its barrier,
 *      so every chunk of every row group exposes a DRAM round trip, and mc x KC activations are re-read from
 *      L2 and widened a row group. That is the jump from M = 1 to M = 2-4 at K >= 4096 and the slope to 8.
 *  (c) Inside a pass the decode IS shared by the pass's rows (gg_unit dequantises a unit's group once, then
 *      loops the rows), but each row costs a mul + an add a weight value (no FMA: -ffp-contract=off), two LDS
 *      float4 reads per 8 values, and a 5-level butterfly an output. At K = 1280 (attn_q_b, 40 units a row)
 *      lane = unit mod 32 gives lanes 0-7 two units and the other 24 one (62.5 % of the lanes busy), at K = 768
 *      (shexp_down, 24 units) 75 %, at 512 50 %.
 *  So the stock band neither keeps one weight read for all rows (a, b) nor keeps its lanes busy at short K (c).
 *
 * ---- the form (gg_mr_kernel<T, H, R, MT>)
 *
 *  - A wave holds H weight rows side by side, 32 / H lanes (LPR) a row, and each lane R rows of its own (R
 *    consecutive rows dequantised from the same staged activations). A "stage" is LPR units of every row: lane
 *    i of a row slot takes unit U = s * LPR + i. With H = 4 a stage is one 256-value block of a K-quant row, and
 *    K = 1280 / 768 / 512 split evenly (5 / 3 / 2 units a lane).
 *  - The block (WN waves, WN * H * R weight rows) stages MT activation rows (its slice of M; M > MT splits M
 *    over grid.y) for SS stages at a time as f32 in LDS, in the lanes' read order ([stage][row][group][half]
 *    [lane][4]: a lane's eight values of a group are two float4 at consecutive lanes' addresses, no bank
 *    conflicts, and the H row slots read the same addresses). Two barriers a slab, not a chunk a row group.
 *  - A lane dequantises its unit of each of its R rows ONCE a stage (all four groups into registers), issues
 *    the loads of the stage PD ahead into the raw words it just freed (PD buffers, the stage loop unrolled PD
 *    times: 1 to 4 stages in flight, more when MT x R makes a stage's arithmetic short), then applies the 32
 *    values to all MT rows (2 LDS float4 a group a row, 8 R mul + 8 R add). Weight loads stay in flight across
 *    the slabs' barriers.
 *  - The weight words are the bytes Gg<T>::load reads, in fewer, wider loads (mr_load: 8-byte loads at 2-byte
 *    alignment, as the stock IQ load_w forms do), so the dequantised values are the same.
 *
 * ---- exactness: each output (row n, activation row m) is the same sequence of operations as gg_gemv_kernel's
 *
 *  Stock: lane p (0..31) of the wave owning row n sums, from acc = 0.0f, its units U = p, p + 32, p + 64, ...
 *  (gg_row: U = U0 + lane, step 32, the UF units in flight accumulated in ascending V; K chunks in ascending
 *  order; the bits do not depend on M, XM, RPW, the grid or whether K was staged whole -- r2d_ds41_ggml.hip
 *  says so and the selftest checks it), each unit as four groups G = 0..3 of eight values t = 0..7:
 *  acc += x[k] * w[k], x the bf16 widened to f32 (exact), w = Gg<T>::dec<G> of the unit's words, the product
 *  rounded on its own (no contraction in either unit: CMakeLists compiles every unit -ffp-contract=off). Then
 *  r2d_wave_sum: v += xor16, then xor 8, 4, 2, 1 (DPP), and lane 0 rounds once (gg_put).
 *  Here: partial p of row n lives in the lane of n's row slot with i = p mod LPR, as its partial j = p / LPR.
 *  Stage s feeds unit U = s LPR + i, so p = U mod 32 = (s mod H) LPR + i: partial j = s mod H gets units
 *  U = p, p + 32, ... in ascending order (stages ascend), each unit by the same dec<G> and the same G, t order,
 *  from 0.0f, with the same x values. acc[r][m][0] is always the current stage's partial: after each stage the
 *  H partials rotate one slot (register moves, no arithmetic), and the stage count is padded to a multiple of H
 *  with rotations only, so slot j ends holding partial j. The butterfly: its first log2(H) levels (xor 16 down
 *  to xor LPR) pair partials that sit in one lane (p and p + X are partials j and j + X / LPR of lane i), the
 *  rest (xor LPR / 2 .. 1) are r2d_dpp_xor_add inside the row slot's LPR lanes (DPP row_xmask stays inside a
 *  row of 16, so slots never mix). Each level adds the same two values as the stock level does, the lower
 *  partial's value first, so the sum is the same IEEE operation (an IEEE add is commutative, every bit, for
 *  any non-NaN operands; only two NaN payloads could depend on the order). H = 1 calls r2d_wave_sum itself.
 *  Lane i = 0 of the slot rounds once with gg_put. Activation rows past M are staged as zeros and never
 *  stored; weight rows past N read row N - 1 and are never stored; units past the row (a partial last stage)
 *  are skipped by their lanes, as gg_row's V < U1 test skips them.
 *
 *  r2d_selftest --mrcheck byte-compares this form against the stock path at every DeepSeek-V4.1 dense TP4
 *  shape, q5_K / q6_K / q8_0, M = 1..48; tests/r2d_emu's ds41mr runs both kernels on the host emulator.
 */
#define R2D_GG_MR_HOST_ONLY 1
#include "r2d_ds41_ggml_mr_impl.h"

namespace {

using namespace r2d_gg;
using namespace r2d_gg_mr;

int mr_launch(RadStream s, int ty, bool f32out, int H, int R, int MT, const GgMrArgs& A, dim3 grid, unsigned thr,
              unsigned lds, bool chain = false) {
    if (f32out) return ty == GG_Q6_K ? mr_launch_q6_k_f32(s, H, R, MT, A, grid, thr, lds, chain) : R2D_GG_MR_DECLINE;
    switch (ty) {
    case GG_Q5_K: return mr_launch_q5_k(s, H, R, MT, A, grid, thr, lds, chain);
    case GG_Q6_K: return mr_launch_q6_k_bf16(s, H, R, MT, A, grid, thr, lds, chain);
    case GG_Q8_0: return mr_launch_q8_0(s, H, R, MT, A, grid, thr, lds, chain);
    default: return R2D_GG_MR_DECLINE;
    }
}

[[maybe_unused]] int mr_cu_count() {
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

/* ------------------------------------------------------------------ the switch, the pin, the rule */
/* The multi-row form runs at the measured table's shapes (r2d_ds41_gg_mr_forms.h) and declines to the stock
 * kernel everywhere else. Every form has the stock kernel's per-output arithmetic, so the bytes are the same
 * whichever runs. r2d_gg_mr_set(0) (r2d_selftest's stock reference) runs the stock kernel throughout. */
int g_mr_on = 1;                          /* the table's forms; r2d_gg_mr_set(0) the stock kernel */
int g_mr_pin_h = 0, g_mr_pin_r = 0, g_mr_pin_mt = 0, g_mr_pin_wn = 0;   /* 0: no pin; h -1: the rule, forced */
thread_local char g_mr_last[160];        /* the last launch's form, for the bench's lines */

struct MrForm {
    int H, R, MT, WN, SS, gx, gy;
    unsigned lds;
};

/* The form for a call: the pin's (H, R, MT cap, WN, wave64), else the rule. MT is the smallest of the pair's
 * values that holds ceil(M / tiles) rows, tiles = ceil(M / MT cap); WN halves from 8 while the grid has under two
 * blocks a CU (wave64: at least 2, a whole wave); SS fills the slab budget (16 waves a CU's 64 KiB), whole groups
 * of the kernel's prefetch depth where more than one fits, at least one stage. false: not taken. */
/* The measured forms (r2d_ds41_gg_mr_forms.h, generated by tools/gg_mr_forms.py from r2d_selftest --perfmr's
 * MRPERF lines): an entry names (type, output f32 or bf16, N, K, an M band) and the wave32 form (H, R, MT cap, WN;
 * 0 = the rule's) that beat the STOCK kernel there with the stock kernel's bytes. With the form switched on
 * only a call with an entry takes the multi-row form; every other call declines to the stock kernel, and the
 * form's own rule, which would run at every shape, is reached only through a pin. Every form has the same per-output arithmetic (the exactness argument above), so an entry moves speed only. */
struct MrTab {
    int ty, f32, N, K, m_lo, m_hi;
    int H, R, MT, WN;
};
#include "r2d_ds41_gg_mr_forms.h"

bool mr_tab(const R2dGgMrCall& c, int* H, int* R, int* cap, int* WN) {
    for (const MrTab& t : kMrForms)
        if (t.H > 0 && t.ty == c.ty && t.f32 == (c.f32out ? 1 : 0) && t.N == c.N && t.K == c.K && c.M >= t.m_lo &&
            c.M <= t.m_hi) {
            *H = t.H; *R = t.R > 0 ? t.R : 1; *cap = t.MT; *WN = t.WN;
            return true;
        }
    return false;
}

bool mr_pick(const R2dGgMrCall& c, MrForm* f) {
    int H = 4, R = c.N >= 4096 ? 2 : 1, cap = 0, WN = 0;
    /* The switch (no pin): the table's form, or decline to the stock kernel. A pin, and the bench's forced rule
     * (h -1), keep their own form. */
    if (g_mr_pin_h == 0 && !mr_tab(c, &H, &R, &cap, &WN)) return false;
    if (g_mr_pin_h > 0) {
        H = g_mr_pin_h;
        R = g_mr_pin_r > 0 ? g_mr_pin_r : 1;
        cap = g_mr_pin_mt;
        WN = g_mr_pin_wn;
    }
    int mts[16];
    const int nmt = mr_mts(H, R, mts);
    if (nmt == 0) return false;
    if (cap <= 0 || cap > mts[nmt - 1]) cap = mts[nmt - 1];
    const int tiles = (c.M + cap - 1) / cap, need = (c.M + tiles - 1) / tiles;
    int MT = 0;
    for (int k = 0; k < nmt; ++k)
        if (mts[k] >= need && mts[k] <= cap) { MT = mts[k]; break; }
    if (MT == 0) return false;
    const int LPR = 32 / H, VPS = 32 * LPR, PD = MT * R >= 24 ? 1 : (MT * R >= 8 ? 2 : 4);   /* = mr_pd<MT, R>() */
    const long long sb = (long long)MT * VPS * 4;
    if (sb > kMrLdsMax) return false;
    const int gy = (c.M + MT - 1) / MT;
    const long long rw = (long long)H * R, nwv = (c.N + rw - 1) / rw;
    if (WN <= 0) {
        const long long want = 2LL * mr_cu_count();
        WN = 8;
        while (WN > 1 && ((nwv + WN - 1) / WN) * gy < want) WN >>= 1;
    }
    if (WN != 1 && WN != 2 && WN != 4 && WN != 8) return false;
    const long long gx = (nwv + WN - 1) / WN;
    if (gx > 0x7fffffffLL || gy > 65535) return false;
    const int Q = c.ty == GG_Q8_0 ? 32 : 256, UPB = c.ty == GG_Q8_0 ? 1 : 8;
    const int UK = c.K / Q * UPB, NS = (UK + LPR - 1) / LPR;
    const long long budget = 4096LL * WN;     /* 64 KiB a CU over 16 waves */
    long long SS = budget / sb;
    if (SS > PD) SS = SS / PD * PD;           /* whole groups of the kernel's unrolled stages */
    if (SS < 1) SS = 1;
    if (SS >= NS) SS = NS;                    /* one slab */
    if (SS * sb > 65536) return false;
    f->H = H; f->R = R; f->MT = MT; f->WN = WN; f->SS = (int)SS; f->gx = (int)gx; f->gy = gy;
    f->lds = (unsigned)(SS * sb);
    return true;
}

}  // namespace

int r2d_gg_mr_on() { return g_mr_pin_h != 0 ? 1 : g_mr_on; }

extern "C" void r2d_gg_mr_set(int on) { g_mr_on = on ? 1 : 0; }

int r2d_gg_mr_gemm(RadStream s, const R2dGgMrCall& c) {
    if (c.ty != GG_Q5_K && c.ty != GG_Q6_K && c.ty != GG_Q8_0) return R2D_GG_MR_DECLINE;
    if (c.M < 1 || c.M > kMrMaxM || c.N < 1 || c.K < 1) return R2D_GG_MR_DECLINE;
    if (c.ty == GG_Q5_K && ((uintptr_t)c.w & 3u)) return R2D_GG_MR_DECLINE;
    MrForm f{};
    if (!mr_pick(c, &f)) return R2D_GG_MR_DECLINE;
    GgMrArgs A{};
    A.x = c.x; A.x_ld = c.x_ld; A.w = c.w; A.w_ld = c.w_ld; A.y = c.y; A.y_ld = c.y_ld;
    A.M = c.M; A.N = c.N; A.K = c.K;
    const int Q = c.ty == GG_Q8_0 ? 32 : 256, UPB = c.ty == GG_Q8_0 ? 1 : 8;
    A.UK = c.K / Q * UPB;
    A.NS = (A.UK + 32 / f.H - 1) / (32 / f.H);
    A.SS = f.SS;
    A.x_al = c.x_al;
    std::snprintf(g_mr_last, sizeof g_mr_last, "H%d R%d MT%d WN%d SS%d grid %dx%d lds %u", f.H, f.R, f.MT, f.WN,
                  f.SS, f.gx, f.gy, f.lds);
    return mr_launch(s, c.ty, c.f32out, f.H, f.R, f.MT, A, dim3((unsigned)f.gx, (unsigned)f.gy), 32u * f.WN, f.lds,
                     c.chain);
}

/* r2d_gg_mr_pin (bench / test hook, r2d_selftest --mrcheck / --perfmr): h 0 clears the pin (r2d_gg_mr_set
 * decides: the table's shapes unless it was set to 0), -1 forces the rule, 1 / 2 / 4 pins H with R rows a lane (1 or 2), MT cap `mt` (0: the
 * pair's largest) and WN waves a block (0: the rule's). */
extern "C" void r2d_gg_mr_pin(int h, int r, int mt, int wn) {
    g_mr_pin_h = (h == -1 || h == 1 || h == 2 || h == 4 || h == 8) ? h : 0;
    g_mr_pin_r = r;
    g_mr_pin_mt = mt;
    g_mr_pin_wn = wn;
}

/* The last launch's form ("H4 R2 MT8 WN8 SS4 grid 256x1 lds 32768"), for the bench's lines. */
extern "C" const char* r2d_gg_mr_last() { return g_mr_last; }
