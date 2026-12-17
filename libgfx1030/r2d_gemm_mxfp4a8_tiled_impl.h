#ifndef R2D_GEMM_MXFP4A8_TILED_IMPL_H
#define R2D_GEMM_MXFP4A8_TILED_IMPL_H

#include "r2d.h"
#include "r2d_gemm_args.h"
#include "r2d_common.h"
#include "r2d_fp8_wmma.h"
#include "r2d_mxfp4.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <stdexcept>

#define R2D_MXT_TM    4         // 16-row fragments per wave
#define R2D_MXT_WM    4         // waves along M
#define R2D_MXT_WN    2         // waves along N
#define R2D_MXT_PAD   8         // LDS row pad, in bf16 elements, and 8 because the staged weight is
                                 // read and written as 16-byte vectors: every row must start on a
                                 // 16-byte boundary. (LBK+8)*2 B per row also turns by 16 B an
                                 // element row, so the gather's 16 lanes stay bank-staggered.
#define R2D_MXT_NTHR  (R2D_MXT_WM * R2D_MXT_WN * 32)
#define R2D_MXT_BMF   (R2D_MXT_WM * R2D_MXT_TM * 16)
#define R2D_MXT_KUNIT 64        // the narrowest K slab, so K must be a multiple of it
#define R2D_MXT_TN4_MIN_M 1024  // tn=0's crossover, see above
#define R2D_MXT_GROUP 32        // K per E8M0 exponent (the OCP MX group)

typedef int      mxt_v2i  __attribute__((ext_vector_type(2)));
typedef unsigned mxt_u2   __attribute__((ext_vector_type(2)));
typedef unsigned mxt_u4   __attribute__((ext_vector_type(4)));
typedef int      mxt_v4i  __attribute__((ext_vector_type(4)));

typedef _Float16 mxt2_f16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float mxt2_fdot2(float acc, uint32_t a, uint32_t b) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(mxt2_f16x2, a),
                                __builtin_bit_cast(mxt2_f16x2, b), acc, false);
}
__device__ __forceinline__ uint32_t mxt2_pk_f16(float a, float b) {
  return __builtin_bit_cast(uint32_t, (mxt2_f16x2)__builtin_amdgcn_cvt_pkrtz(a, b));
}
__device__ __forceinline__ void mxt2_deq16_f16(const uint32_t* __restrict__ w4, uint32_t* out) {
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const v2f p0 = r2d_fp8::e4m3_pk<false>(w4[d]);
    const v2f p1 = r2d_fp8::e4m3_pk<true>(w4[d]);
    out[d * 2]     = mxt2_pk_f16(p0.x, p0.y);
    out[d * 2 + 1] = mxt2_pk_f16(p1.x, p1.y);
  }
}

/* One e2m1 code and its block's (exp - ref) as a bf16 bit pattern (m64's mx_e2m1_bf16). NOTE the
 * argument is exp MINUS ref, as m64's mx_frag16x passes it -- NOT the e4m3 table's d = ref - exp
 * (r2d_mxfp4_fold_d), whose sign is the other way because there the fold divides the magnitude
 * by 2^d. Passing the table's d here flips every staged exponent. */
/* Eight e2m1 codes (one dword) to four bf16-pair dwords, branchless, four codes a pass: one perm
 * spreads two bytes to [b, b, b', b'], so masks give each code's magnitude (the table selector)
 * and sign a byte; two table perms give the four codes' low and high bf16 bytes at ediff 0
 * (magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6; v_perm_b32 selects bytes 0-3 from its SECOND operand),
 * two perms interleave them into bf16 pairs, one packed 16-bit add shifts the exponents by ediff
 * (magnitude 0's entry is -(ediff << 7), which the add returns to zero), and the signs land at
 * bits 15 and 31 by one more perm each. Bit-identical to the scalar mxt_e2m1_bf16 (and to the
 * byte-a-pass perm form it replaces) for every code and every ediff with
 * 0 <= E + ediff + 126 <= 255: host-verified for every byte value at every position over that
 * range. About 40% fewer VALU than the byte-a-pass form; the skinny, decode and gated kernels
 * carry the same function. */
typedef unsigned short mxt_us2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ void mxt_frag8(unsigned dw, int ediff, uint32_t* out) {
  const uint32_t ed = (uint32_t)(ediff << 7) & 0xFFFFu;
  const mxt_us2 ED2 = __builtin_bit_cast(mxt_us2, ed | (ed << 16));
  const uint32_t z = (0u - ed) & 0xFFFFu;
  const uint32_t T_LO = 0xC0800000u | (z & 0xFFu), T_HI = 0x3F3F3F00u | (z >> 8);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t x = __builtin_amdgcn_perm(dw, dw, h ? 0x03030202u : 0x01010000u);
    const uint32_t mag = (x & 0x00070007u) | ((x >> 4) & 0x07000700u);
    const uint32_t sg = ((x << 4) & 0x00800080u) | (x & 0x80008000u);
    const uint32_t lo = __builtin_amdgcn_perm(0xC0804000u, T_LO, mag);
    const uint32_t hi = __builtin_amdgcn_perm(0x40404040u, T_HI, mag);
    const mxt_us2 p0 = __builtin_bit_cast(mxt_us2, __builtin_amdgcn_perm(hi, lo, 0x05010400u)) + ED2;
    const mxt_us2 p1 = __builtin_bit_cast(mxt_us2, __builtin_amdgcn_perm(hi, lo, 0x07030602u)) + ED2;
    out[2 * h]     = __builtin_bit_cast(uint32_t, p0) | __builtin_amdgcn_perm(0u, sg, 0x010C000Cu);
    out[2 * h + 1] = __builtin_bit_cast(uint32_t, p1) | __builtin_amdgcn_perm(0u, sg, 0x030C020Cu);
  }
}

__device__ __forceinline__ unsigned mxt_e2m1_bf16(unsigned code, int ediff) {
    const unsigned mag = code & 7u;
    if (!mag) return (code & 8u) << 12;
    unsigned E = mag >> 1, m = mag & 1u;
    if (mag == 1) m = 0;   /* the subnormal 0.5: (1 + 0) * 2^-1, not (1 + 1/2) * 2^-1 */
    const unsigned ef = E + (unsigned)(ediff + 126);
    return ((code & 8u) << 12) | (ef << 7) | (m << 6);
}

// The re-tile: one thread per 8-byte slot of the fragment-ordered plane; the slot map is r4d's

#define MXT2_BK    64
#define MXT2_PITCH (MXT2_BK + 8)

#define MXT2_PLANE_CAP (256ll << 20)

namespace r2d_mxt2_detail {
__attribute__((visibility("hidden"))) int launch_small(
    const unsigned char* A, const uint16_t* Adq, const float* As,
    const unsigned char* W, const unsigned char* Ws, const unsigned char* Wref,
    __hip_bfloat16* C, int M, int K, int N, int lda, bool ablk, int as_rs,
    int ldws, int ldc, int Ks, hipStream_t st);
__attribute__((visibility("hidden"))) int launch_big(
    const unsigned char* A, const uint16_t* Adq, const float* As,
    const unsigned char* W, const unsigned char* Ws, const unsigned char* Wref,
    __hip_bfloat16* C, int M, int K, int N, int lda, bool ablk, int as_rs,
    int ldws, int ldc, int Ks, hipStream_t st);
}  // namespace r2d_mxt2_detail

#ifdef R2D_MXT2_KERNELS
template <int WMW, int TM, int TN, int PD, bool APLANE, bool ABLK, bool SPLIT, bool PART>
__global__ __launch_bounds__(256) void r2d_gemm_mxfp4a8_tiled2_kernel(
    const unsigned char* __restrict__ A, const uint16_t* __restrict__ Adq,
    const float* __restrict__ As, const unsigned char* __restrict__ W,
    const unsigned char* __restrict__ Ws, const unsigned char* __restrict__ Wref,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int lda, int as_rs, int ldws, int ldc,
    int Ks) {
  constexpr int WNW = 8 / WMW;
  constexpr int BM = WMW * TM * 16, BN = WNW * TN * 16;
  constexpr int ACH = APLANE ? 8 : 16;                  // activation elements a 16-byte chunk
  constexpr int CPR = MXT2_BK / ACH;                    // ... chunks a row
  constexpr int ACN = BM * CPR;                         // chunks a tile
  constexpr int AL = (ACN + 255) / 256;                 // ... a thread (a small tile: the low threads)
  constexpr int WCH = BN * MXT2_BK / 2 / 16;            // 16-byte weight chunks a tile
  constexpr int WL = (WCH + 255) / 256;                  // ... a thread (a 64-wide tile: half)
  static_assert(WMW * WNW == 8 && (WCH % 256 == 0 || WCH < 256), "a tile is whole chunks");
  __shared__ __attribute__((aligned(16))) unsigned short sA[BM * MXT2_PITCH];
  __shared__ __attribute__((aligned(16))) unsigned short sW[BN * MXT2_PITCH];
  __shared__ __attribute__((aligned(16))) float sS[ABLK ? BM : 1];
  __shared__ __attribute__((aligned(16))) uint8_t sE[2][BN];
  (void)Wref;

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave / WNW, wn = wave % WNW;
  constexpr unsigned kGroupM = 8;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, rr = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + rr % gm) * BM, n0 = (int)(rr / gm) * BN;
  const int ksteps = K / 16, ntmax = N / 16 - 1;

  /* Each thread's loads are a 32-bit byte offset off a slab base that is uniform over the block
   * (SGPRs), so a ring slot costs its data registers alone, not a 64-bit address a slab. */
  unsigned aoff[AL];
  unsigned short* adst[AL];
#pragma unroll
  for (int i = 0; i < AL; ++i) {
    /* A thread past the tile's chunks (a 16- or 48-row tile) loads a real one and stores none. */
    const int c = (tid + 256 * i) % ACN, r = c / CPR, e = (c % CPR) * ACH;
    const int gr = m0 + r < M ? m0 + r : M - 1;
    aoff[i] = APLANE ? ((unsigned)gr * (unsigned)K + e) * 2u : (unsigned)gr * (unsigned)lda + e;
    adst[i] = sA + r * MXT2_PITCH + e;
  }
  /* Weight chunk c: n tile c >> 5 of the block (clamped to the last real one, as m64 clamps),
   * dwords d0 .. d0+3 of its 512-byte four-step run: step d0 >> 5, rows (d0 & 15) .. +3, k run
   * 8 * ((d0 >> 4) & 1). */
  unsigned woff[WL];
  unsigned short* wdst[WL];
#pragma unroll
  for (int i = 0; i < WL; ++i) {
    const int c = WCH < 256 ? tid % WCH : tid + 256 * i, t = c >> 5, d0 = (c & 31) * 4;
    const int s = d0 >> 5, l0 = d0 & 31;
    int gt = (n0 >> 4) + t;
    gt = gt < ntmax ? gt : ntmax;
    woff[i] = (((unsigned)gt * (unsigned)ksteps + s) * 32u + l0) * 4u;
    wdst[i] = sW + (t * 16 + (l0 & 15)) * MXT2_PITCH + s * 16 + (l0 >> 4) * 8;
  }
  const int eb_blk = tid / BN, eb_col = tid % BN;
  const int egt = ((n0 >> 4) + (eb_col >> 4)) < ntmax ? ((n0 >> 4) + (eb_col >> 4)) : ntmax;
  const unsigned eeoff = (tid < 2 * BN)
      ? (unsigned)eb_blk * (unsigned)ldws + (unsigned)(egt * 16 + (eb_col & 15))
      : 0u;
  const int srow = tid < BM ? (m0 + tid < M ? m0 + tid : M - 1) : 0;
  const unsigned soff = (unsigned)srow * (unsigned)as_rs * 4u;

  /* PART: this wave's fragments that hold a row below M, wave-uniform; past them (the padding of
   * a block the M edge cuts) the WMMAs and folds are skipped and the rows dropped at the store. */
  const int live = PART ? __builtin_amdgcn_readfirstlane(
                              min(TM, max(0, (M + 15) / 16 - (m0 / 16 + wm * TM))))
                        : TM;
  const int ly = lane >> 2, lx = lane & 3;

  float acc[TM][TN][2][4], v[SPLIT ? TM : 1][SPLIT ? TN : 1][2][4];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[i][j][r][c] = 0.f;
  if constexpr (SPLIT) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int c = 0; c < 4; ++c) v[i][j][r][c] = 0.f;
  }

  r2d_u32x4 ra[PD][AL], rw[PD][WL];
  uint8_t re_b[PD];
  float rs[PD];
  const int nk = K / MXT2_BK;
  auto fetch = [&](int d, int kt) {
    const int kc = kt < nk ? kt : nk - 1, k = kc * MXT2_BK;
    const char* ab = APLANE ? (const char*)(Adq + k) : (const char*)(A + k);
    const char* wb = (const char*)W + (size_t)kc * 4 * 32 * 4;
    const unsigned char* eb = Ws + (size_t)(k / R2D_MXT_GROUP) * ldws;
#pragma unroll
    for (int i = 0; i < AL; ++i) ra[d][i] = *(const r2d_u32x4*)(ab + aoff[i]);
    if constexpr (ABLK) rs[d] = *(const float*)((const char*)(As + (k >> 7)) + soff);
#pragma unroll
    for (int i = 0; i < WL; ++i) rw[d][i] = *(const r2d_u32x4*)(wb + woff[i]);
    re_b[d] = eb[eeoff];
  };

#pragma unroll
  for (int d = 0; d < PD; ++d) fetch(d, d);
  const int fps = Ks / R2D_MXT_GROUP;
  int fc = 0;

  auto slab = [&](const int d, const int kt) {
    __builtin_amdgcn_sched_barrier(0);
    lds_barrier();
#pragma unroll
    for (int i = 0; i < AL; ++i) {
      if (ACN % 256 && tid + 256 * i >= ACN) break;
      if constexpr (APLANE) {
        *(r2d_u32x4*)adst[i] = ra[d][i];
      } else {
        uint32_t u[8];
        mxt2_deq16_f16((const uint32_t*)&ra[d][i], u);
        *(r2d_u32x4*)adst[i]       = (r2d_u32x4){ u[0], u[1], u[2], u[3] };
        *(r2d_u32x4*)(adst[i] + 8) = (r2d_u32x4){ u[4], u[5], u[6], u[7] };
      }
    }
#pragma unroll
    for (int i = 0; i < WL; ++i)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (WCH < 256 && tid >= WCH) break;
        union { uint32_t u[4]; r2d_u32x4 v; } pk;
        r2d_mx_frag8_f16(rw[d][i][q], pk.u);
        *(r2d_u32x4*)(wdst[i] + q * MXT2_PITCH) = pk.v;
      }
    if (tid < 2 * BN) sE[eb_blk][eb_col] = re_b[d];
    if constexpr (ABLK) {
      if (tid < BM) sS[tid] = rs[d];
    }
    lds_barrier();
    fetch(d, kt + PD);
    for (int blk = 0; blk < 2; ++blk) {
      float ef[TN][4];
#pragma unroll
      for (int j = 0; j < TN; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          ef[j][c] = r2d_mx_e8m0_f32((int)sE[blk][(wn * TN + j) * 16 + lx * 4 + c]);
      float tmp[TM][TN][2][4];
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        const int ko = blk * 32 + k8 * 8;
        uint4 a0[TM], a1[TM], bv[TN][4];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          if (PART && i >= live) break;
          a0[i] = *(const uint4*)(sA + ((wm * TM + i) * 16 + ly * 2 + 0) * MXT2_PITCH + ko);
          a1[i] = *(const uint4*)(sA + ((wm * TM + i) * 16 + ly * 2 + 1) * MXT2_PITCH + ko);
        }
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
          for (int c = 0; c < 4; ++c)
            bv[j][c] = *(const uint4*)(sW + ((wn * TN + j) * 16 + lx * 4 + c) * MXT2_PITCH + ko);
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          if (PART && i >= live) break;
#pragma unroll
          for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              float t0 = (k8 == 0) ? 0.f : tmp[i][j][0][c];
              float t1 = (k8 == 0) ? 0.f : tmp[i][j][1][c];
              t0 = mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(t0, a0[i].x, bv[j][c].x), a0[i].y, bv[j][c].y), a0[i].z, bv[j][c].z), a0[i].w, bv[j][c].w);
              t1 = mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(t1, a1[i].x, bv[j][c].x), a1[i].y, bv[j][c].y), a1[i].z, bv[j][c].z), a1[i].w, bv[j][c].w);
              tmp[i][j][0][c] = t0;
              tmp[i][j][1][c] = t1;
            }
        }
      }
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        if (PART && i >= live) break;
        const float as0 = ABLK ? sS[(wm * TM + i) * 16 + ly * 2 + 0] : 1.f;
        const float as1 = ABLK ? sS[(wm * TM + i) * 16 + ly * 2 + 1] : 1.f;
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float f0 = ABLK ? ef[j][c] * as0 : ef[j][c];
            const float f1 = ABLK ? ef[j][c] * as1 : ef[j][c];
            acc[i][j][0][c] = fmaf(tmp[i][j][0][c], f0, acc[i][j][0][c]);
            acc[i][j][1][c] = fmaf(tmp[i][j][1][c], f1, acc[i][j][1][c]);
          }
      }
      if constexpr (SPLIT) {
        if (++fc == fps) {
          fc = 0;
#pragma unroll
          for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
#pragma unroll
              for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  v[i][j][r][c] += acc[i][j][r][c];
                  acc[i][j][r][c] = 0.f;
                }
        }
      }
    }
  };

  int kt0 = 0;
  for (; kt0 + PD <= nk; kt0 += PD) {
#pragma unroll
    for (int d = 0; d < PD; ++d) slab(d, kt0 + d);
  }
#pragma unroll
  for (int d = 0; d < PD - 1; ++d)
    if (kt0 + d < nk) slab(d, kt0 + d);

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int m = m0 + (wm * TM + i) * 16 + ly * 2 + r;
      if (m >= M) continue;
      const float as_m = ABLK ? 1.f : As[m];
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int n = n0 + (wn * TN + j) * 16 + lx * 4;
        if (n >= N) continue;
        __hip_bfloat16 h[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float res = SPLIT ? v[SPLIT ? i : 0][SPLIT ? j : 0][r][c] : acc[i][j][r][c];
          h[c] = (__hip_bfloat16)(res * as_m);
        }
        *(uint2*)(C + (size_t)m * ldc + n) = *(const uint2*)h;
      }
    }
}


#define MXT2_GO(WMW, TM, TN, PD, P, B, S, PT) hipLaunchKernelGGL(                                 \
    (r2d_gemm_mxfp4a8_tiled2_kernel<WMW, TM, TN, PD, P, B, S, PT>), grid, dim3(256), 0, st, A,  \
    Adq, As, W, Ws, Wref, C, M, K, N, lda, as_rs, ldws, ldc, Ks)
#define MXT2_AB(WMW, TM, TN, PD, P) do {                                                          \
    if (ablk) MXT2_GO(WMW, TM, TN, PD, P, true, true, false);                                     \
    else      MXT2_GO(WMW, TM, TN, PD, P, false, true, false); } while (0)
#define MXT2_AB1(WMW, TM, TN, PD, P) do {                                                         \
    if (part) { if (ablk) MXT2_GO(WMW, TM, TN, PD, P, true, false, true);                        \
                else      MXT2_GO(WMW, TM, TN, PD, P, false, false, true); }                     \
    else      { if (ablk) MXT2_GO(WMW, TM, TN, PD, P, true, false, false);                       \
                else      MXT2_GO(WMW, TM, TN, PD, P, false, false, false); } } while (0)
#endif  /* R2D_MXT2_KERNELS */

#endif  /* R2D_GEMM_MXFP4A8_TILED_IMPL_H */
