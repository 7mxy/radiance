#ifndef R2D_DS41_GGML_MR_IMPL_H
#define R2D_DS41_GGML_MR_IMPL_H

#ifdef R2D_GG_MR_HOST_ONLY
#define R2D_GG_HOST_ONLY 1
#else
#define R2D_GG_BLOCKS_ONLY 1
#endif
#include "r2d_ds41_ggml_impl.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace r2d_gg_mr {

using namespace r2d_gg;

constexpr int kMrThreads = 256;          /* WN <= 8 waves a block */
constexpr int kMrLdsMax = 49152;         /* one stage of MT rows at most */
constexpr int kMrMaxM = 48;              /* = kGgDecodeRows */

struct GgMrArgs {
    const uint16_t* x;
    long long x_ld;                      /* elements */
    const uint8_t* w;
    long long w_ld;                      /* bytes a weight row */
    void* y;
    long long y_ld;                      /* elements */
    int M, N, K;
    int UK;                              /* units a row */
    int NS;                              /* stages a row (the last may be partial) */
    int SS;                              /* stages a slab */
    int x_al;
};


/* ------------------------------------------------------------------ forms
 * (H, R, MT): H weight rows a wave side by side, R a lane, MT activation rows a block. MT is the accumulator
 * count's third factor (R x MT x H floats a lane, <= 96) and one stage of MT rows must fit kMrLdsMax. */
#define MR_FORMS(X)                                                                                        \
    X(1, 1, 1) X(1, 1, 2) X(1, 1, 3) X(1, 1, 4) X(1, 1, 6) X(1, 1, 8) X(1, 1, 12)                           \
    X(2, 1, 1) X(2, 1, 2) X(2, 1, 3) X(2, 1, 4) X(2, 1, 6) X(2, 1, 8) X(2, 1, 12) X(2, 1, 16) X(2, 1, 24)   \
    X(2, 2, 1) X(2, 2, 2) X(2, 2, 3) X(2, 2, 4) X(2, 2, 6) X(2, 2, 8) X(2, 2, 12) X(2, 2, 16) X(2, 2, 24)   \
    X(4, 1, 1) X(4, 1, 2) X(4, 1, 3) X(4, 1, 4) X(4, 1, 6) X(4, 1, 8) X(4, 1, 12) X(4, 1, 16) X(4, 1, 24)   \
    X(4, 2, 1) X(4, 2, 2) X(4, 2, 3) X(4, 2, 4) X(4, 2, 6) X(4, 2, 8) X(4, 2, 12)

/* The MT values a (H, R) pair has, ascending; their count. */
inline int mr_mts(int H, int R, int* out) {
    int n = 0;
#define MR_MT(h, r, mt) if (H == h && R == r) out[n++] = mt;
    MR_FORMS(MR_MT)
#undef MR_MT
    return n;
}


__attribute__((visibility("hidden"))) int mr_launch_q5_k(RadStream s, int H, int R, int MT, const GgMrArgs& A, dim3 grid, unsigned thr, unsigned lds, bool chain);
__attribute__((visibility("hidden"))) int mr_launch_q6_k_bf16(RadStream s, int H, int R, int MT, const GgMrArgs& A, dim3 grid, unsigned thr, unsigned lds, bool chain);
__attribute__((visibility("hidden"))) int mr_launch_q6_k_f32(RadStream s, int H, int R, int MT, const GgMrArgs& A, dim3 grid, unsigned thr, unsigned lds, bool chain);
__attribute__((visibility("hidden"))) int mr_launch_q8_0(RadStream s, int H, int R, int MT, const GgMrArgs& A, dim3 grid, unsigned thr, unsigned lds, bool chain);

}  // namespace r2d_gg_mr

#ifndef R2D_GG_MR_HOST_ONLY

namespace {

using namespace r2d_gg;
using namespace r2d_gg_mr;

/* ------------------------------------------------------------------ weight words
 * Gg<T>::load's dwords, the same bytes in the same order, by 8-byte loads at the blocks' 2-byte (q6_K, q8_0) or
 * 4-byte (q5_K) alignment: the device runs with unaligned access enabled, as Gg<IQ2_XXS>::load_w relies on. */
__device__ __forceinline__ void mr_b64(const uint8_t* p, uint32_t* r) {
    const gg_u32x2 v = *(gg_gu64a2)(const void*)p;
    r[0] = v.x;
    r[1] = v.y;
}
template <int T>
__device__ __forceinline__ void mr_load(const uint8_t* b, int u, uint32_t* r) {
    if constexpr (T == GG_Q8_0) {
        r[0] = gg_u16(b);
        mr_b64(b + 2, r + 1);
        mr_b64(b + 10, r + 3);
        mr_b64(b + 18, r + 5);
        mr_b64(b + 26, r + 7);
    } else if constexpr (T == GG_Q6_K) {
        const int h = u >> 2, l0 = 8 * (u & 3);
        mr_b64(b + 64 * h + l0, r);
        mr_b64(b + 64 * h + 32 + l0, r + 2);
        mr_b64(b + 128 + 32 * h + l0, r + 4);
        mr_b64(b + 192 + 8 * h, r + 6);
        r[8] = gg_u16(b + 208);
    } else if constexpr (T == GG_Q5_K) {
        const int jp = u >> 2, l0 = 8 * (u & 3);
        mr_b64(b, r);
        mr_b64(b + 8, r + 2);
        mr_b64(b + 16 + l0, r + 4);
        mr_b64(b + 48 + 64 * jp + l0, r + 6);
        mr_b64(b + 80 + 64 * jp + l0, r + 8);
    } else {
        Gg<T>::load(b, u, r);
    }
}

/* The unit U and group G whose eight values start at K position k (a multiple of 8): Gg<T>::goff inverted. */
template <int T>
__device__ __forceinline__ void mr_piece(int k, int& U, int& G) {
    if constexpr (Gg<T>::QK == 32) {                  /* q8_0, iq4_nl, the float form: goff = 8 g */
        U = k >> 5;
        G = (k >> 3) & 3;
    } else if constexpr (T == GG_Q5_K || T == GG_Q6_K) {
        /* goff = 128 (u >> 2) + 32 g + 8 (u & 3) (Q5_K's 64 (g >> 1) + 32 (g & 1) is 32 g) */
        const int q = (k >> 3) & 31;
        U = 8 * (k >> 8) + 4 * (q >> 4) + (q & 3);
        G = (q >> 2) & 3;
    } else {                                          /* the I-quants: goff = 32 u + 8 g */
        const int q = (k >> 3) & 31;
        U = 8 * (k >> 8) + (q >> 2);
        G = q & 3;
    }
}

/* Stages [s0, s1) of activation rows m0 .. m0 + MT - 1 (rows from mc on, and values past K, as zeros) into the
 * slab: [stage][row][group][half][lane][4] f32, VPS floats a stage a row. */
template <int T, int H, int MT>
__device__ __forceinline__ void mr_stage(const GgMrArgs& A, float* xs, int m0, int mc, int s0, int s1) {
    constexpr int LPR = 32 / H, VPS = 32 * LPR, PPS = VPS / 8;
    const int np = (s1 - s0) * MT * PPS;
    for (int idx = (int)threadIdx.x; idx < np; idx += (int)blockDim.x) {
        const int q = idx % PPS, rest = idx / PPS;
        const int m = rest % MT, ss = rest / MT;
        const int s = s0 + ss, k = s * VPS + 8 * q;
        float v[8];
        if (m < mc && k < A.K) {
            gg_x8(A.x + (long long)(m0 + m) * A.x_ld + k, A.x_al != 0, v);
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) v[t] = 0.0f;
        }
        int U = 0, G = 0;
        mr_piece<T>(k, U, G);
        const int i = U - s * LPR;
        float* d = xs + (ss * MT + m) * VPS;
        *(float4*)(d + ((2 * G) * LPR + i) * 4) = make_float4(v[0], v[1], v[2], v[3]);
        *(float4*)(d + ((2 * G + 1) * LPR + i) * 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
}

/* The butterfly of one output over its H partials in this lane (slot j = partial j, p = j LPR + i) and the row
 * slot's LPR lanes: r2d_wave_sum's levels xor 16, 8, 4, 2, 1 with the same operands. */
template <int H>
__device__ __forceinline__ float mr_reduce(const float (&a)[H]) {
    if constexpr (H == 1) {
        return r2d_wave_sum(a[0]);
    } else {
        constexpr int LPR = 32 / H;
        float v[H];
#pragma unroll
        for (int j = 0; j < H; ++j) v[j] = a[j];
        /* in-lane levels: xor X pairs partial j with j + X / LPR (the lower p first, as the stock lane p keeps
         * its own value first); after them v[0] is the stock's level-(xor LPR) value of lane p = i */
#pragma unroll
        for (int X = 16; X >= LPR; X >>= 1) {
            const int D = X / LPR;
#pragma unroll
            for (int j = 0; j < D; ++j) v[j] = v[j] + v[j + D];
        }
        float r = v[0];
        if constexpr (LPR >= 16) r = r2d_dpp_xor_add<0x168>(r);
        if constexpr (LPR >= 8) r = r2d_dpp_xor_add<0x164>(r);
        if constexpr (LPR >= 4) r = r2d_dpp_xor_add<0x162>(r);
        if constexpr (LPR >= 2) r = r2d_dpp_xor_add<0x161>(r);
        return r;
    }
}

/* Stages of weight words in flight ahead of the one computed (the stage loop is unrolled this many times, a
 * buffer a stage, so no word moves between registers while its load is pending): enough stages of arithmetic to
 * cover a DRAM round trip (~2 us) at a few waves a SIMD, as MT x R shrinks the arithmetic a stage. */
template <int MT, int R>
constexpr int mr_pd() { return MT * R >= 24 ? 1 : (MT * R >= 8 ? 2 : 4); }

/* CH `r4dchain`: the chained form (r2d_chain.h); no block returns before its add. */
template <int T, int H, int R, int MT, typename OT, class CH = R2dUnchained>
__global__ __launch_bounds__(kMrThreads) void gg_mr_kernel(GgMrArgs A) {
    using Q = Gg<T>;
    if (CH::on) r2d_chain_wait();
    static_assert(H == 1 || H == 2 || H == 4 || H == 8, "row slots a wave");
    constexpr int LPR = 32 / H, VPS = 32 * LPR, PD = mr_pd<MT, R>();
    extern __shared__ __attribute__((aligned(16))) float mr_xs[];
    float* const xs = mr_xs;
    const int lane = (int)threadIdx.x & 31, wave = (int)threadIdx.x >> 5, nw = (int)blockDim.x >> 5;
    const int g = lane / LPR, i = lane - g * LPR;
    const int nl = ((int)blockIdx.x * nw + wave) * (H * R) + g * R;   /* this lane's first weight row */
    const int m0 = (int)blockIdx.y * MT, mc = min(MT, A.M - m0);
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = A.w + (long long)min(nl + r, A.N - 1) * A.w_ld;

    float acc[R][MT][H];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int j = 0; j < H; ++j) acc[r][m][j] = 0.0f;

    /* stage s's words live in raw[s % PD], loaded PD stages ahead */
    uint32_t raw[PD][R][Q::NR];
    auto load = [&](int s, uint32_t (&rw)[R][Q::NR]) {
        const int U = s * LPR + i;
        if (s < A.NS && U < A.UK) {
            const int b = U / Q::UPB;
#pragma unroll
            for (int r = 0; r < R; ++r) mr_load<T>(wr[r] + (long long)b * Q::BB, U - b * Q::UPB, rw[r]);
        }
    };
#pragma unroll
    for (int k = 0; k < PD; ++k) load(k, raw[k]);

    auto rotate = [&]() {
        if constexpr (H > 1) {
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const float t0 = acc[r][m][0];
#pragma unroll
                    for (int j = 0; j + 1 < H; ++j) acc[r][m][j] = acc[r][m][j + 1];
                    acc[r][m][H - 1] = t0;
                }
        }
    };
    /* one stage: dequantise this lane's unit of its R rows once (all four groups), put the stage PD ahead in
     * flight in the words just freed, apply the 32 values to the MT staged rows, rotate the partials */
    auto stage = [&](int s, const float* xb, uint32_t (&rw)[R][Q::NR]) {
        const int U = s * LPR + i;
        const bool act = U < A.UK;
        const int u = U - (U / Q::UPB) * Q::UPB;
        float w[R][32];
        if (act) {
#pragma unroll
            for (int r = 0; r < R; ++r)
                gg_for<4>([&](auto gi) {
                    constexpr int G = decltype(gi)::value;
                    Q::template dec<G>(rw[r], u, nullptr, &w[r][8 * G]);
                });
        }
        load(s + PD, rw);
        if (act) {
#pragma unroll
            for (int G = 0; G < 4; ++G) {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const float* xp = xb + m * VPS;
                    const float4 a = *(const float4*)(xp + ((2 * G) * LPR + i) * 4);
                    const float4 c = *(const float4*)(xp + ((2 * G + 1) * LPR + i) * 4);
                    const float xv[8] = { a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w };
#pragma unroll
                    for (int r = 0; r < R; ++r)
#pragma unroll
                        for (int t = 0; t < 8; ++t) acc[r][m][0] += xv[t] * w[r][8 * G + t];
                }
            }
        }
        rotate();
    };

    for (int s0 = 0; s0 < A.NS; s0 += A.SS) {
        const int s1 = min(s0 + A.SS, A.NS);
        lds_barrier();
        mr_stage<T, H, MT>(A, xs, m0, mc, s0, s1);
        lds_barrier();
        /* groups of PD stages from a multiple of PD, so stage s is raw[s % PD] whatever the slab's start */
#pragma unroll 1
        for (int sb = s0 - s0 % PD; sb < s1; sb += PD) {
#pragma unroll
            for (int k = 0; k < PD; ++k)
                if (sb + k >= s0 && sb + k < s1) stage(sb + k, xs + (sb + k - s0) * MT * VPS, raw[k]);
        }
    }
    if constexpr (H > 1) {
        /* the stage count padded to a multiple of H: rotations only, so slot j holds partial j */
        const int pad = (H - A.NS % H) % H;
#pragma unroll 1
        for (int e = 0; e < pad; ++e) rotate();
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int n = nl + r;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float v = mr_reduce<H>(acc[r][m]);
            if (i == 0 && m < mc && n < A.N) gg_put((OT*)A.y + (long long)(m0 + m) * A.y_ld + n, v);
        }
    }
    if (CH::on) r2d_chain_done();
}


template <int T, typename OT, class CH = R2dUnchained>
int mr_launch_t(RadStream s, int H, int R, int MT, const GgMrArgs& A, dim3 grid, unsigned thr, unsigned lds) {
#define MR_CASE(h, r, mt)                                                                                  \
    if (H == h && R == r && MT == mt) return R2D_EMIT(s, (gg_mr_kernel<T, h, r, mt, OT, CH>), grid, dim3(thr), lds, A);
    MR_FORMS(MR_CASE)
#undef MR_CASE
    return R2D_GG_MR_DECLINE;
}


}  // namespace

#define R2D_GG_MR_DEFINE(SUF, T, OT)                                                                \
namespace r2d_gg_mr {                                                                               \
int mr_launch_##SUF(RadStream s, int H, int R, int MT, const GgMrArgs& A, dim3 grid, unsigned thr,  \
                    unsigned lds, bool chain) {                                                     \
    return chain ? mr_launch_t<T, OT, r4dchain>(s, H, R, MT, A, grid, thr, lds)                     \
                 : mr_launch_t<T, OT>(s, H, R, MT, A, grid, thr, lds);                              \
}                                                                                                   \
}

#endif  /* R2D_GG_MR_HOST_ONLY */

#endif  /* R2D_DS41_GGML_MR_IMPL_H */
