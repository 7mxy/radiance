/* Derived from libr4d/r4d_gen.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_conv2d_nhwc.hip -- the image decoder's convolution, gfx1151: an implicit GEMM over
// (tap, channel) with the weight stored tap-major, plus the direct form for an input whose channel
// count is not a multiple of eight.
//
// The implicit GEMM is libr4d's, with the two gfx11 fragment changes r2d_gdn_wmma.h states:
//
//   * the fragment pointer loses `4 * (lane >> 4)`: on RDNA 3.5 a lane holds the WHOLE 16-wide k
//     run (32 bytes), on RDNA4 only its half's 8 values 16 bytes apart. `fragP` is therefore one
//     dwordx4 pair at the un-split k offset.
//   * the accumulator's element e is D[2e + (lane>>4)][lane & 15], not D[8*(lane>>4) + e][lane&15].
//     The blocked store below is unchanged in SHAPE because `accPack` exchanges the two halves'
//     rows first (four v_permlanex16), putting the tile's sixteen consecutive channels back in one
//     lane -- so the fail-safe is 16 bytes a lane, as libr4d writes it.
//
// Arithmetic is untouched: f32 accumulation, one WMMA per 16 K in ascending order, bias added
// after the product, RTNE bf16 stores (libref/ref_gen.cpp's conv2d_nhwc).
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_gdn_wmma.h"

#include <cstdint>
#include <cstring>

namespace {

constexpr int kCvT = 256;

inline int cv_st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE); }
inline unsigned cv_blocks_for(int64_t n) { return (unsigned)((n + kCvT - 1) / kCvT); }
inline bool cv_is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }

// A dense [H, W * c] image operand; `pitched` allows a row pitch wider than the row.
inline bool cv_image_of(const RadTensor* t, long long c, long long* H, long long* W,
                        bool pitched = false) {
    if (!t || t->rank != 2 || c <= 0 || t->shape[1] % c || t->stride[1] != 1 ||
        (pitched ? t->stride[0] < t->shape[1] : t->stride[0] != t->shape[1]))
        return false;
    *H = t->shape[0];
    *W = t->shape[1] / c;
    return true;
}

// ---------------------------------------------------------------------------- conv2d_nhwc (non-DPP fdot2)
// 128x64x64 non-DPP v_dot2c_f32_f16 implicit GEMM (4x2 waves, 8x4 thread tile, 24 KiB LDS ->
// 8 waves/SIMD on gfx1030). Amortizes weight reads over 128 pixels with full 128-byte coalesced
// K bursts (crucial both in VRAM and when --vision-tower-placement ram streams weights over PCIe).
typedef unsigned int cv_v4u __attribute__((ext_vector_type(4)));
typedef _Float16     cv_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ unsigned int cv_bf2_to_f16x2(unsigned int w) {
    return __builtin_bit_cast(unsigned int,
        (cv_f16x2)__builtin_amdgcn_cvt_pkrtz(__uint_as_float(w << 16),
                                             __uint_as_float(w & 0xffff0000u)));
}
__device__ __forceinline__ float cv_fdot2(unsigned int a, unsigned int b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(cv_f16x2, a),
                                  __builtin_bit_cast(cv_f16x2, b), c, false);
}

template <int KS, int UP>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void conv_igemm_fdot2_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ y, int Hv, int Wv, int cin, int Wo,
    int cout, int k, int stride, int up, int pt, int pl, int x_ld, int y_ld, int Mpx, int K) {
    constexpr int CV_BK64 = 64;
    __shared__ __attribute__((aligned(16))) unsigned int sA[32][128];
    __shared__ __attribute__((aligned(16))) unsigned int sW[32][64];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 1, wn = wave & 1;
    const int lm = lane >> 3, ln = lane & 7;

    // L2-friendly swizzle: group kGroupM=16 pixel tiles per weight tile (grid.y = channel tiles <= 65535).
    constexpr unsigned kGroupM = 16;
    const unsigned nx = gridDim.x, ny = gridDim.y;
    const unsigned lin = blockIdx.y * nx + blockIdx.x;
    const unsigned per = kGroupM * ny;
    const unsigned first = (lin / per) * kGroupM, rem = lin % per;
    const unsigned gm = min(nx - first, kGroupM);
    const int p0 = (int)(first + rem % gm) * 128;
    const int c0 = (int)(rem / gm) * 64;

    const int kq = KS ? KS : k, kk2 = kq * kq;

    const int ar_base = tid >> 3, ak = tid & 7;
    const int sw_w = (ak & 3) << 3;
    const int e_init = ak * 8;
    int a_t = e_init / cin, a_ci = e_init % cin;

    int a_oy[4], a_ox[4], acol[4];
    bool a_ok[4];
    #pragma unroll
    for (int ia = 0; ia < 4; ++ia) {
        const int ar = ar_base + ia * 32;
        const int m_px = p0 + ar;
        a_ok[ia] = m_px < Mpx;
        const int mm = a_ok[ia] ? m_px : 0;
        a_oy[ia] = mm / Wo;
        a_ox[ia] = mm % Wo;
        acol[ia] = ar ^ sw_w;
    }

    size_t woff[2];
    int wcol[2];
    bool wok[2];
    #pragma unroll
    for (int iw = 0; iw < 2; ++iw) {
        const int wr = ar_base + iw * 32;
        wok[iw] = c0 + wr < cout;
        woff[iw] = (size_t)(wok[iw] ? (c0 + wr) : 0) * K + ak * 8;
        wcol[iw] = wr ^ sw_w;
    }

    const r2d_u32x4 zero = {0u, 0u, 0u, 0u};
    auto loadA = [&](int ia) -> r2d_u32x4 {
        if (!a_ok[ia] || a_t >= kk2) return zero;
        const int kh = a_t / kq, kw = a_t - kh * kq;
        const int iy = a_oy[ia] * stride + kh - pt, ix = a_ox[ia] * stride + kw - pl;
        if (iy < 0 || iy >= Hv || ix < 0 || ix >= Wv) return zero;
        const int sy = UP == 1 ? iy : UP == 2 ? (iy >> 1) : iy / up;
        const int sx = UP == 1 ? ix : UP == 2 ? (ix >> 1) : ix / up;
        return *(const r2d_u32x4*)(x + (size_t)sy * x_ld + (size_t)sx * cin + a_ci);
    };
    auto loadW = [&](int iw, int kt) -> r2d_u32x4 {
        if (!wok[iw] || kt * CV_BK64 + ak * 8 >= K) return zero;
        return *(const r2d_u32x4*)(w + woff[iw] + (size_t)kt * CV_BK64);
    };

    const int a_col0 = wm * 32 + lm * 4;
    const int a_col1 = a_col0 + 16;
    const int w_col0 = wn * 32 + ln * 4;

    float acc[8][4];
    #pragma unroll
    for (int im = 0; im < 8; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in) acc[im][in] = 0.0f;

    const int nk = (K + CV_BK64 - 1) / CV_BK64;
    r2d_u32x4 ra[4], rw[2];
    if (nk > 0) {
        #pragma unroll
        for (int ia = 0; ia < 4; ++ia) ra[ia] = loadA(ia);
        #pragma unroll
        for (int iw = 0; iw < 2; ++iw) rw[iw] = loadW(iw, 0);
    }

    for (int kt = 0; kt < nk; ++kt) {
        lds_barrier();
        #pragma unroll
        for (int ia = 0; ia < 4; ++ia) {
            #pragma unroll
            for (int d = 0; d < 4; ++d) sA[ak * 4 + d][acol[ia]] = cv_bf2_to_f16x2(ra[ia][d]);
        }
        #pragma unroll
        for (int iw = 0; iw < 2; ++iw) {
            #pragma unroll
            for (int d = 0; d < 4; ++d) sW[ak * 4 + d][wcol[iw]] = cv_bf2_to_f16x2(rw[iw][d]);
        }
        lds_barrier();

        if (kt + 1 < nk) {
            a_ci += CV_BK64;
            while (a_ci >= cin) { a_ci -= cin; ++a_t; }
            #pragma unroll
            for (int ia = 0; ia < 4; ++ia) ra[ia] = loadA(ia);
            #pragma unroll
            for (int iw = 0; iw < 2; ++iw) rw[iw] = loadW(iw, kt + 1);
        }

        #pragma unroll 1
        for (int kg = 0; kg < 8; ++kg) {
            const int sw = (kg & 3) << 3;
            const unsigned int* pa0 = &sA[kg * 4][a_col0 ^ sw];
            const unsigned int* pa1 = &sA[kg * 4][a_col1 ^ sw];
            const unsigned int* pw  = &sW[kg * 4][w_col0 ^ sw];
            cv_v4u av0 = *(const cv_v4u*)pa0;
            cv_v4u av1 = *(const cv_v4u*)pa1;
            cv_v4u wv  = *(const cv_v4u*)pw;
            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                const unsigned int au[8] = {
                    av0[0], av0[1], av0[2], av0[3],
                    av1[0], av1[1], av1[2], av1[3]
                };
                const unsigned int wu[4] = { wv[0], wv[1], wv[2], wv[3] };
                if (kh + 1 < 4) {
                    av0 = *(const cv_v4u*)(pa0 + (kh + 1) * 128);
                    av1 = *(const cv_v4u*)(pa1 + (kh + 1) * 128);
                    wv  = *(const cv_v4u*)(pw  + (kh + 1) * 64);
                }
                #pragma unroll
                for (int im = 0; im < 8; ++im)
                    #pragma unroll
                    for (int in = 0; in < 4; ++in)
                        acc[im][in] = cv_fdot2(au[im], wu[in], acc[im][in]);
            }
        }
    }

    const int mbase0 = p0 + a_col0;
    const int mbase1 = p0 + a_col1;
    const int ncol0  = c0 + w_col0;
    float bval[4];
    #pragma unroll
    for (int in = 0; in < 4; ++in)
        bval[in] = (ncol0 + in < cout) ? bf16_to_f32(bias[ncol0 + in]) : 0.0f;

    const bool full_c = (ncol0 + 4 <= cout);
    const bool vec_ok = full_c && (((uintptr_t)y & 7u) == 0u) && ((y_ld & 3) == 0) && ((cout & 3) == 0);
    auto pk = [](float a, float b) -> uint32_t {
        return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
    };
    #pragma unroll
    for (int im = 0; im < 8; ++im) {
        const int px = (im < 4) ? (mbase0 + im) : (mbase1 + (im - 4));
        if (px >= Mpx) continue;
        const int oy = px / Wo, ox = px % Wo;
        uint16_t* dst = y + (size_t)oy * y_ld + (size_t)ox * cout;
        if (vec_ok) {
            *(uint2*)(dst + ncol0) = make_uint2(
                pk(acc[im][0] + bval[0], acc[im][1] + bval[1]),
                pk(acc[im][2] + bval[2], acc[im][3] + bval[3]));
        } else {
            #pragma unroll
            for (int in = 0; in < 4; ++in)
                if (ncol0 + in < cout) dst[ncol0 + in] = f32_to_bf16(acc[im][in] + bval[in]);
        }
    }
}

// The direct form, for an input whose channel count is not a multiple of eight (an RGBA image into
// the first layer): a thread an output element, f32 over (tap, cin), the same tap-major weight.
__global__ __launch_bounds__(kCvT) void conv_direct_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ y, int Hv, int Wv, int cin, int Wo,
    int cout, int k, int stride, int up, int pt, int pl, int x_ld, int y_ld, int64_t total) {
    const int64_t t = (int64_t)blockIdx.x * kCvT + threadIdx.x;
    if (t >= total) return;
    const int co = (int)(t % cout);
    const int64_t px = t / cout;
    const int oy = (int)(px / Wo), ox = (int)(px % Wo);
    const int K = k * k * cin;
    float acc = 0.0f;
    for (int kh = 0; kh < k; ++kh) {
        const int iy = oy * stride + kh - pt;
        if (iy < 0 || iy >= Hv) continue;
        for (int kw = 0; kw < k; ++kw) {
            const int ix = ox * stride + kw - pl;
            if (ix < 0 || ix >= Wv) continue;
            const uint16_t* xp = x + (size_t)(iy / up) * x_ld + (size_t)(ix / up) * cin;
            const uint16_t* wp = w + (size_t)co * K + (size_t)(kh * k + kw) * cin;
            for (int ci = 0; ci < cin; ++ci) acc += bf16_to_f32(wp[ci]) * bf16_to_f32(xp[ci]);
        }
    }
    y[(size_t)oy * y_ld + (size_t)ox * cout + co] = f32_to_bf16(acc + bf16_to_f32(bias[co]));
}

}  // namespace

// ============================================================== the plugin ABI entry point
extern "C" int r2d_rad_conv2d_nhwc(const RadArgs* a, RadStream s) {
    const RadTensor *x = r2d_opt(a, 0), *w = r2d_opt(a, 1), *b = r2d_opt(a, 2),
                    *y = r2d_opt(a, 3);
    if (!x || !w || !b || !y) return R2D_NO(RAD_E_INVAL);
    if (!cv_is_bf16(x) || !cv_is_bf16(w) || !cv_is_bf16(b) || !cv_is_bf16(y))
        return R2D_NO(RAD_E_DTYPE);
    const long long cin = r2d_geti_or(a, "cin", 0), cout = r2d_geti_or(a, "cout", 0);
    const long long k = r2d_geti_or(a, "k", 0), stride = r2d_geti_or(a, "stride", 1);
    const long long up = r2d_geti_or(a, "up", 1);
    const char* pad = r2d_gets(a, "pad");
    const bool down = pad && !std::strcmp(pad, "down");
    const bool causal = pad && !std::strcmp(pad, "causal");
    if (pad && !down && !causal && std::strcmp(pad, "same")) return R2D_NO(RAD_E_INVAL);
    if (cin <= 0 || cout <= 0 || k <= 0 || stride <= 0 || up <= 0) return R2D_NO(RAD_E_SHAPE);
    long long Hin = 0, Win = 0, Ho = 0, Wo = 0;
    /* y may be a column slice of wider rows (a channel written into its own columns): both kernels
     * store at its row pitch. */
    if (!cv_image_of(x, cin, &Hin, &Win) || !cv_image_of(y, cout, &Ho, &Wo, true))
        return R2D_NO(RAD_E_SHAPE);
    const long long Hv = Hin * up, Wv = Win * up;
    /* Rows padded above `pt` and below `pb`, columns `pl` left and `pr` right. */
    const long long pt = down ? 0 : causal ? k - 1 : k / 2, pb = down ? 1 : causal ? 0 : k / 2;
    const long long pl = down ? 0 : k / 2, pr = down ? 1 : k / 2;
    if ((Hv + pt + pb - k) / stride + 1 != Ho || (Wv + pl + pr - k) / stride + 1 != Wo)
        return R2D_NO(RAD_E_SHAPE);
    const long long K = k * k * cin;
    if (r2d_numel(w) < cout * K || r2d_numel(b) < cout) return R2D_NO(RAD_E_SHAPE);
    const long long Mpx = Ho * Wo;
    if (Mpx <= 0 || Mpx >= (1ll << 31) || (long long)Ho * Wo * cout >= (1ll << 40))
        return R2D_NO(RAD_E_SHAPE);
    hipStream_t st = (hipStream_t)s;
    if (cin % 8 || ((uintptr_t)x->data & 15) || ((uintptr_t)w->data & 15)) {
        const long long total = Mpx * cout;
        hipLaunchKernelGGL(conv_direct_kernel, dim3(cv_blocks_for(total)), dim3(kCvT), 0, st,
                           (const uint16_t*)x->data, (const uint16_t*)w->data,
                           (const uint16_t*)b->data, (uint16_t*)y->data, (int)Hv, (int)Wv,
                           (int)cin, (int)Wo, (int)cout, (int)k, (int)stride, (int)up, (int)pt,
                           (int)pl, (int)x->stride[0], (int)y->stride[0], (int64_t)total);
        return cv_st_of(hipGetLastError());
    }
    const long long gx = (Mpx + 127) / 128;
    const long long gy = (cout + 63) / 64;
    if (gx <= 0 || gx > 0x7fffffffLL || gy <= 0 || gy > 65535LL) return R2D_NO(RAD_E_SHAPE);
#define R2D_CONV_F(KS, UP)                                                                       \
    hipLaunchKernelGGL((conv_igemm_fdot2_kernel<KS, UP>),                                        \
                       dim3((unsigned)gx, (unsigned)gy),                                         \
                       dim3(256), 0, st, (const uint16_t*)x->data, (const uint16_t*)w->data,     \
                       (const uint16_t*)b->data, (uint16_t*)y->data, (int)Hv, (int)Wv, (int)cin, \
                       (int)Wo, (int)cout, (int)k, (int)stride, (int)up, (int)pt, (int)pl,       \
                       (int)x->stride[0], (int)y->stride[0], (int)Mpx, (int)K)
    if (k == 3 && up == 1)      R2D_CONV_F(3, 1);
    else if (k == 3 && up == 2) R2D_CONV_F(3, 2);
    else if (k == 1 && up == 1) R2D_CONV_F(1, 1);
    else                        R2D_CONV_F(0, 0);
#undef R2D_CONV_F
    return cv_st_of(hipGetLastError());
}
