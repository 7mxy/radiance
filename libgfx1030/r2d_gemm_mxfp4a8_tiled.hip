/* Derived from libr4d/r4d_gemm_mxfp4a8_tiled.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gemm_mxfp4a8_tiled.hip - r2d_gemm_mxfp4a8_tiled: the OCP-MXFP4 x fp8 GEMM for prefill row
// counts, gfx1151. C[M,N] = A[M,K] @ dequant(Wq)[N,K]^T with the operands, weight layout and fold
// of r2d_gemm_mxfp4a8_nt_m64 and r2d_gemm_mxfp4a8_decode, for the band above theirs.
//
// The decode kernels cover at most 128 rows per block, so at prefill they would re-read the weight
// ceil(M/128) times. Here a block is a 256 x (32*TN) tile and each weight byte is unpacked once per
// K slab into LDS, shared by the block's four row-waves.
//
// A goes from global straight into registers. A WMMA A fragment (gfx1151: lane l holds row l%16 and
// the whole 16-wide k run -- r2d_wmma.h) spans 16 rows of a row-major plane, and staging it
// through LDS would cost a write, a barrier and a second read. So A is first re-tiled into the op's
// scratch in fragment order:
//
//     AT[(m/16) * (K/16) * 256 + (k/16) * 256 + (m%16) * 16 + k%16] = A[m][k]
//
// (libr4d writes row m%16 to slot (m%16) + 16*((k/8)%2), the gfx12 fragment's half-split layout;
// on gfx1151 the lane's k run is consecutive, so a fragment is sixteen consecutive fp8 bytes of one
// row and a fragment is 256 contiguous bytes.) A lane's fragment bytes are one aligned 16-byte
// load, so a slab's A fragments issue back to back off a wave-uniform SGPR base (SADDR form). The
// re-tile costs one read and write of A, far less than it saves on large projections, and is
// internal to the op. Rows past M in the last fragment are written as zeros.
//
// The same plane serves the w4a8i8/w5a8i8 rows (their int8 fragments want the same 16 consecutive
// bytes; fp8 and int8 are both one byte per element), which is why this op owns the scratch hook
// their rows declare.
//
// Weight and fold as in the skinny kernel: the fragment-order weight from r2d_layout.cpp, its
// e2m1 codes unfolded to EXACT bf16 (m64's mx_e2m1_bf16 arithmetic, the (exp - ref) difference
// folded per 32-block), staged as bf16 pairs in LDS. On gfx1201 the staged form is the folded e4m3
// byte and the fp8 WMMA consumes it; gfx1151 has no fp8 WMMA, and since the gather must
// dequantise anyway, the staging dequantises once instead -- which also makes this row's
// accumulation the skinny kernel's exact-product arithmetic (no e4m3 re-rounding of 2^-d for
// d >= 9; the table's ties are gone). The per-row factor 2^(Wref[n]-127) is applied at the
// epilogue, exactly m64's.
//
// Tile: 8 waves as 4 (M) x 2 (N), each owning TM=4 x TN fragments, so a block covers BMF = 256
// rows and BNF = 2*TN*16 columns. TN=4 halves the column-block count and wins from M = 1024 on
// (on the reference part at a 27B's per-rank weights, mixed below), so tn=0 picks TN=4 from
// M >= 1024. The K slab is 128 at TN=2 (64 if K % 128 != 0) and 64 at TN=4, which holds twice the
// accumulators. TN does not change an output's bits: each fragment runs the same WMMAs in the same
// K order, and the staged bf16 weight does not depend on TN.
//
// Barriers fence LDS only: __syncthreads() also drains the global load counter, and nothing in
// global memory is shared between the waves, so the next slab's A loads stay in flight.
//
// The weight words and exponents a thread stages are loaded a slab ahead, into registers, right
// after the staging barrier, so their DRAM round trip runs under the slab's WMMAs instead of in
// front of the next unpack (+1 VGPR at TN=4). Loading the A fragments a slab ahead too is slower
// (and here impossible at bf16 width); the A load of step s+1 issues under step s's WMMAs (one
// step of lookahead, two 16-byte fragments a row in flight).
//
// A thin last row of blocks (1..160 rows, under 1024 rows in all) runs a second kernel whose
// blocks of that row skip the WMMAs of their padding fragments past M. Every other M runs the
// plain kernel, whose body declares its own LDS: a guard inside the one kernel, or the body
// taking the LDS by pointer, slows the full blocks.
//
// Staging is clamped, never predicated: a predicated load gets its own exec-mask region and the
// compiler cannot carry a counted s_wait_loadcnt across the merge. Clamped loads (tile past M ->
// last real tile, row past N -> last aligned group) issue back to back; the epilogue drops them.
//
// The accumulator is the direct C: the WMMA takes the activation as A and the weight as B, so a
// lane's accumulator slot e holds row 2e + (lane>>4) (accRow) and column lane&15 -- the skinny
// kernel's own store mapping, one single-bf16 store per slot, the per-column 2^(Wref-127) hoisted
// per lane (gfx1151 gives each lane one column, where gfx12's transposed store gave it eight
// consecutive ones and read the reference per slot).
//
// Two activation scale grids: one f32 per row (ABLK=false) or one per (row, 128 of K) (ABLK=true,
// as every fused producer in arch/common writes). With ABLK the accumulator is carried in units of
// the current block's scale: at each 128 boundary every row is multiplied by s_prev / s_next
// (~K/128 fp32 ulps of extra rounding), and the epilogue applies the last scale. Thread t owns row
// t of the block, loads the next boundary's two scales a boundary early and writes the ratio to
// LDS; a lane reads one ratio per slot row (accRow, not a lane constant as on gfx12).
//
// Benchmarking note: as for the skinny kernel, a looped weight stays Infinity-Cache resident.
#include "r2d_gemm_mxfp4a8_tiled_impl.h"

// (slot s of a fragment = row s&15, k-bytes 8*(s>>4)..+8 of the 16-wide step), so the reads keep
// r4d's schedule; only the store lands at gfx1151's consecutive-k slot.
__global__ __launch_bounds__(256) void r2d_mxfp4a8_tile_a_kernel(
    const unsigned char* __restrict__ A, unsigned char* __restrict__ AT, int M, int K,
    long long slots, int lda) {
  const long long o = (long long)blockIdx.x * 256 + threadIdx.x;
  if (o >= slots) return;
  const int ks = K / 16;
  const int lane = (int)(o & 31);
  const long long f = o >> 5;
  const int mt = (int)(f / ks), kst = (int)(f % ks);
  const int r = mt * 16 + (lane & 15), k = kst * 16 + (lane >> 4) * 8;
  mxt_u2 v = { 0u, 0u };
  if (r < M) v = *(const mxt_u2*)(A + (size_t)r * lda + k);
  *(mxt_u2*)(AT + f * 256 + (lane & 15) * 16 + (lane >> 4) * 8) = v;
}

// The kernel's body. OWN: it declares its LDS arrays itself (the plain kernel); otherwise it takes
// the caller's (the two-body kernel, one set for both bodies). PART: a block the M edge cuts,
// which skips the WMMAs of its padding fragments past M.
template <int TN, int LBK, bool ABLK, bool PART, bool OWN>
__device__ __forceinline__ void r2d_gemm_mxfp4a8_tiled_body(
    const unsigned char* __restrict__ AT, const float* __restrict__ As,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ Ws,
    const unsigned char* __restrict__ Wref, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int as_rs, int ldws, int ldc, unsigned short* __restrict__ sW_in,
    float* __restrict__ sR_in) {
  constexpr int TM = R2D_MXT_TM, WN = R2D_MXT_WN, NTHR = R2D_MXT_NTHR, BMF = R2D_MXT_BMF;
  constexpr int NS = LBK / 16, STR = LBK + R2D_MXT_PAD, BNF = WN * TN * 16;
  constexpr int NTILES_T = BNF / 16, TOT_SLOTS = NTILES_T * NS * 32;
  // 4 weight slots (one 16 B read) wherever the tile has enough of them, else 2 (8 B), else 1.
  constexpr int WSLOTS = (TOT_SLOTS >= NTHR * 4) ? 4 : (TOT_SLOTS >= NTHR * 2 ? 2 : 1);
  constexpr int NW = TOT_SLOTS / (NTHR * WSLOTS);
  static_assert(NW * NTHR * WSLOTS == TOT_SLOTS, "the W tile must split evenly over the block");
  __shared__ unsigned short sW_own[OWN ? BNF * STR : 1];
  __shared__ float sR_own[OWN && ABLK ? BMF : 1];
  __shared__ float sF[(LBK / 32) * BNF];
  unsigned short* __restrict__ sW = OWN ? sW_own : sW_in;
  float* __restrict__ sR = OWN ? sR_own : sR_in;

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave / WN, wn = wave % WN;
  const int ly = lane >> 2, lx = lane & 3;
  const int m0 = blockIdx.y * BMF, n0 = blockIdx.x * BNF;
  const int ksteps = K / 16, Mt = (M + 15) >> 4;
  const int live = PART ? __builtin_amdgcn_readfirstlane(min(TM, max(0, Mt - ((m0 >> 4) + wm * TM))))
                        : TM;

  const unsigned char* abase[TM];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    int mt = (m0 >> 4) + wm * TM + i;
    mt = mt < Mt - 1 ? mt : Mt - 1;
    abase[i] = AT + (size_t)__builtin_amdgcn_readfirstlane(mt * ksteps * 256);
  }
  const unsigned int aoff0 = (unsigned int)(ly * 2 + 0) * 16;
  const unsigned int aoff1 = (unsigned int)(ly * 2 + 1) * 16;

  int wrow[NW], wkloc[NW], wrc[NW], wkst[NW], wlanec[NW];
  unsigned int wref[NW];
#pragma unroll
  for (int it = 0; it < NW; ++it) {
    const int sl = it * NTHR * WSLOTS + tid * WSLOTS;
    const int lane_ = sl & 31, rest = sl >> 5;
    const int kst = rest % NS, ntl = rest / NS;
    wrow[it] = ntl * 16 + (lane_ & 15);
    wkloc[it] = kst * 16 + (lane_ >> 4) * 8;
    const int gn = n0 + wrow[it];
    wrc[it] = gn < N - WSLOTS ? gn : N - WSLOTS;
    wlanec[it] = (lane_ & 16) | (wrc[it] & 15);
    wkst[it] = kst;
    wref[it] = WSLOTS == 4 ? *(const unsigned int*)(Wref + wrc[it])
             : WSLOTS == 2 ? *(const unsigned short*)(Wref + wrc[it])
                           : Wref[wrc[it]];
  }

  float acc[TM][TN][2][4];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[i][j][r][c] = 0.f;

  const int trow = m0 + tid < M ? m0 + tid : M - 1;
  const float* __restrict__ asrow = As + (size_t)trow * as_rs;
  float ns = 0.f, np = 0.f;
  const unsigned int* __restrict__ Wp = (const unsigned int*)W;

  float rf[TN][4];
#pragma unroll
  for (int j = 0; j < TN; ++j)
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int gn = n0 + wn * TN * 16 + j * 16 + lx * 4 + c;
      rf[j][c] = __int_as_float((int)Wref[gn < N ? gn : N - 1] << 23);
    }

  unsigned int wqn[NW][WSLOTS], wswn[NW];
  auto wload = [&](int k0) {
    const int kstep0 = k0 / 16;
#pragma unroll
    for (int it = 0; it < NW; ++it) {
      const unsigned int* src =
          &Wp[((size_t)(wrc[it] >> 4) * ksteps + kstep0 + wkst[it]) * 32 + wlanec[it]];
      const int blk = (k0 + wkst[it] * 16) / R2D_MXT_GROUP;
      if constexpr (WSLOTS == 4) {
        const mxt_u4 v = *(const mxt_u4*)src;
        wqn[it][0] = v[0]; wqn[it][1] = v[1]; wqn[it][2] = v[2]; wqn[it][3] = v[3];
        wswn[it] = *(const unsigned int*)(Ws + (size_t)blk * ldws + wrc[it]);
      } else if constexpr (WSLOTS == 2) {
        const mxt_u2 v = *(const mxt_u2*)src;
        wqn[it][0] = v[0]; wqn[it][1] = v[1];
        wswn[it] = *(const unsigned short*)(Ws + (size_t)blk * ldws + wrc[it]);
      } else {
        wqn[it][0] = *src;
        wswn[it] = Ws[(size_t)blk * ldws + wrc[it]];
      }
    }
  };
  wload(0);

  mxt_v4i af_buf[2][TM][2];
  auto aload = [&](int step, int kb) {
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      af_buf[step & 1][i][0] =
          *(const mxt_v4i*)(abase[i] + aoff0 + (unsigned int)(kb * 16) + (unsigned int)(step * 256));
      af_buf[step & 1][i][1] =
          *(const mxt_v4i*)(abase[i] + aoff1 + (unsigned int)(kb * 16) + (unsigned int)(step * 256));
    }
  };
  aload(0, 0);

  for (int k0 = 0; k0 < K; k0 += LBK) {
    const bool bnd = ABLK && k0 && (k0 & 127) == 0;
    if constexpr (ABLK) {
      if (bnd)
        sR[tid] = ns > 0.f ? (np > 0.f ? np : r2d_mxfp4_carried(asrow, (k0 >> 7) - 2)) / ns : 1.f;
    }
#pragma unroll
    for (int it = 0; it < NW; ++it) {
#pragma unroll
      for (int q = 0; q < WSLOTS; ++q) {
        const int ed = (int)((wswn[it] >> (8 * q)) & 0xFF) - (int)((wref[it] >> (8 * q)) & 0xFF);
        union { uint32_t u[4]; mxt_u4 v; } pk;
        r2d_mx_frag8_f16(wqn[it][q], pk.u);
        *(mxt_u4*)(&sW[(wrow[it] + q) * STR + wkloc[it]]) = pk.v;
        if ((wkloc[it] & 31) == 0)
          sF[(wkloc[it] >> 5) * BNF + wrow[it] + q] = __int_as_float((ed + 127) << 23);
      }
    }
    lds_barrier();
    if (k0 + LBK < K) wload(k0 + LBK);

    if constexpr (ABLK) {
      if (bnd) {
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const float sr = sR[wm * TM * 16 + i * 16 + ly * 2 + r];
#pragma unroll
            for (int j = 0; j < TN; ++j)
#pragma unroll
              for (int c = 0; c < 4; ++c) acc[i][j][r][c] *= sr;
          }
      }
      if ((k0 & 127) == 0 && k0 + 128 < K) {
        ns = asrow[(k0 >> 7) + 1];
        np = asrow[k0 >> 7];
      }
    }

    float tmp[TM][TN][2][4];
#pragma unroll
    for (int step = 0; step < NS; ++step) {
      uint32_t a0[TM][8], a1[TM][8];
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        mxt2_deq16_f16((const uint32_t*)&af_buf[step & 1][i][0], a0[i]);
        mxt2_deq16_f16((const uint32_t*)&af_buf[step & 1][i][1], a1[i]);
      }
      __builtin_amdgcn_sched_barrier(0);
      if (step + 1 < NS) aload(step + 1, k0);
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        if (PART && i >= live) break;
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const uint32_t* wp = (const uint32_t*)&sW[(wn * TN * 16 + j * 16 + lx * 4 + c) * STR + step * 16];
            const uint4 w0 = *(const uint4*)wp;
            const uint4 w1 = *(const uint4*)(wp + 4);
            float t0 = (step & 1) ? tmp[i][j][0][c] : 0.f;
            float t1 = (step & 1) ? tmp[i][j][1][c] : 0.f;
            t0 = mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(t0, a0[i][0], w0.x), a0[i][1], w0.y), a0[i][2], w0.z), a0[i][3], w0.w);
            t0 = mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(t0, a0[i][4], w1.x), a0[i][5], w1.y), a0[i][6], w1.z), a0[i][7], w1.w);
            t1 = mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(t1, a1[i][0], w0.x), a1[i][1], w0.y), a1[i][2], w0.z), a1[i][3], w0.w);
            t1 = mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(mxt2_fdot2(t1, a1[i][4], w1.x), a1[i][5], w1.y), a1[i][6], w1.z), a1[i][7], w1.w);
            tmp[i][j][0][c] = t0;
            tmp[i][j][1][c] = t1;
          }
      }
      if (step & 1) {
        const int blk = step >> 1;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          if (PART && i >= live) break;
#pragma unroll
          for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const float f = sF[blk * BNF + wn * TN * 16 + j * 16 + lx * 4 + c];
              acc[i][j][0][c] = fmaf(tmp[i][j][0][c], f, acc[i][j][0][c]);
              acc[i][j][1][c] = fmaf(tmp[i][j][1][c], f, acc[i][j][1][c]);
            }
        }
      }
    }
    if (k0 + LBK < K) aload(0, k0 + LBK);
    lds_barrier();
  }

  float sc[TM][2];
  if constexpr (ABLK) {
    sR[tid] = r2d_mxfp4_carried(asrow, (K - 1) >> 7);
    lds_barrier();
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int r = 0; r < 2; ++r)
        sc[i][r] = sR[wm * TM * 16 + i * 16 + ly * 2 + r];
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int m = m0 + wm * TM * 16 + i * 16 + ly * 2 + r;
      if (m >= M) continue;
      const float s = ABLK ? sc[i][r] : As[(size_t)m * as_rs];
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int nb = n0 + wn * TN * 16 + j * 16 + lx * 4;
        if (nb >= N) continue;
        __hip_bfloat16 h[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) h[c] = (__hip_bfloat16)(acc[i][j][r][c] * rf[j][c] * s);
        *(uint2*)(C + (size_t)m * ldc + nb) = *(const uint2*)h;
      }
    }
}

// The plain kernel: every block the unguarded body, over the body's own LDS.
template <int TN, int LBK, bool ABLK>
__global__ __launch_bounds__(R2D_MXT_NTHR) void r2d_gemm_mxfp4a8_tiled_kernel(
    const unsigned char* __restrict__ AT, const float* __restrict__ As,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ Ws,
    const unsigned char* __restrict__ Wref, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int as_rs, int ldws, int ldc) {
  r2d_gemm_mxfp4a8_tiled_body<TN, LBK, ABLK, false, true>(AT, As, W, Ws, Wref, C, M, K, N, as_rs,
                                                           ldws, ldc, nullptr, nullptr);
}

// The two-body kernel, for a thin last row of blocks: a block of that row takes the guarded body,
// every other block the unguarded one, uniform over the block, over one set of LDS arrays.
template <int TN, int LBK, bool ABLK>
__global__ __launch_bounds__(R2D_MXT_NTHR) void r2d_gemm_mxfp4a8_tiled_part_kernel(
    const unsigned char* __restrict__ AT, const float* __restrict__ As,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ Ws,
    const unsigned char* __restrict__ Wref, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int as_rs, int ldws, int ldc) {
  constexpr int BNF = R2D_MXT_WN * TN * 16, STR = LBK + R2D_MXT_PAD;
  __shared__ unsigned short sW[BNF * STR];
  __shared__ float sR[ABLK ? R2D_MXT_BMF : 1];
  if ((int)(blockIdx.y + 1) * R2D_MXT_BMF > M)
    r2d_gemm_mxfp4a8_tiled_body<TN, LBK, ABLK, true, false>(AT, As, W, Ws, Wref, C, M, K, N,
                                                             as_rs, ldws, ldc, (unsigned short*)sW,
                                                             sR);
  else
    r2d_gemm_mxfp4a8_tiled_body<TN, LBK, ABLK, false, false>(AT, As, W, Ws, Wref, C, M, K, N,
                                                              as_rs, ldws, ldc,
                                                              (unsigned short*)sW, sR);
}

extern "C" int r2d_gemm_mxfp4a8_tiled_group(void) { return R2D_MXT_GROUP; }

extern "C" long r2d_mxfp4a8_tile_a_bytes(int M, int K) {
  return M < 1 || K < 16 ? 0 : (long)((M + 15) / 16) * 16 * K;
}

extern "C" void r2d_mxfp4a8_tile_a(long a, long at, int M, int K, long stream, int lda) {
  if (!lda) lda = K;
  if (M < 1) throw std::runtime_error("r2d mxfp4a8_tile_a: M must be >= 1");
  if (K < 16 || K % 16) throw std::runtime_error("r2d mxfp4a8_tile_a: K must be a multiple of 16");
  const long long slots = (long long)((M + 15) / 16) * (K / 16) * 32;
  hipLaunchKernelGGL(r2d_mxfp4a8_tile_a_kernel, dim3((unsigned)((slots + 255) / 256)), dim3(256),
                     0, (hipStream_t)stream, (const unsigned char*)a, (unsigned char*)at, M, K,
                     slots, lda);
}

extern "C" void r2d_gemm_mxfp4a8_tiled(long at, long ascale, long wq, long ws, long wref, long c,
                                        int M, int K, int N, int TN, int as_group, int as_rs,
                                        long stream, int ldws, int ldc) {
  if (!ldws) ldws = N;
  if (!ldc) ldc = N;
  if (M < 1) throw std::runtime_error("r2d gemm_mxfp4a8_tiled: M must be >= 1");
  if (N < 16 || N % 16) throw std::runtime_error("r2d gemm_mxfp4a8_tiled: N must be a multiple of 16");
  if (K < R2D_MXT_KUNIT || K % R2D_MXT_KUNIT)
    throw std::runtime_error("r2d gemm_mxfp4a8_tiled: K must be a multiple of 64");
  // tn=0: TN=4 from the M crossover on, unless its 128-wide tile leaves fewer than 128 blocks
  // (narrow N), where TN=2's extra blocks win.
  if (TN == 0)
    TN = M >= R2D_MXT_TN4_MIN_M && (long)((N + 127) / 128) * ((M + R2D_MXT_BMF - 1) / R2D_MXT_BMF) >= 128
             ? 4 : 2;
  if (TN != 2 && TN != 4) throw std::runtime_error("r2d gemm_mxfp4a8_tiled: TN must be 2 or 4");
  if (as_group != 0 && as_group != 128)
    throw std::runtime_error("r2d gemm_mxfp4a8_tiled: the activation scale is per row or per 128 of K");
  const bool ablk = as_group == 128;
  if (ablk && as_rs < (K + 127) / 128)
    throw std::runtime_error("r2d gemm_mxfp4a8_tiled: activation scale rows shorter than ceil(K/128)");
  const bool wide_slab = TN == 2 && K % 128 == 0;
  const int bnf = R2D_MXT_WN * TN * 16;
  dim3 grid((N + bnf - 1) / bnf, (M + R2D_MXT_BMF - 1) / R2D_MXT_BMF), block(R2D_MXT_NTHR);
  auto Ap = (const unsigned char*)at;
  auto Sp = (const float*)ascale;
  auto Wp = (const unsigned char*)wq;
  auto Zp = (const unsigned char*)ws;
  auto Rp = (const unsigned char*)wref;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
  // The two-body kernel only for a thin last row of blocks (1..160 rows) under 1024 rows; see the
  // header.
  const int rem = M % R2D_MXT_BMF;
  const bool part = rem > 0 && rem <= 160 && M < 1024;
#define MXT_LAUNCH(TNv, LBKv, ABv) do {                                                          \
    if (part)                                                                                     \
      hipLaunchKernelGGL((r2d_gemm_mxfp4a8_tiled_part_kernel<TNv, LBKv, ABv>), grid, block, 0, st,\
                         Ap, Sp, Wp, Zp, Rp, Cp, M, K, N, as_rs, ldws, ldc);                       \
    else                                                                                          \
      hipLaunchKernelGGL((r2d_gemm_mxfp4a8_tiled_kernel<TNv, LBKv, ABv>), grid, block, 0, st, Ap, \
                         Sp, Wp, Zp, Rp, Cp, M, K, N, as_rs, ldws, ldc);                           \
  } while (0)
  if (TN == 4)        { if (ablk) MXT_LAUNCH(4, 64, true);  else MXT_LAUNCH(4, 64, false); }
  else if (wide_slab) { if (ablk) MXT_LAUNCH(2, 128, true); else MXT_LAUNCH(2, 128, false); }
  else                { if (ablk) MXT_LAUNCH(2, 64, true);  else MXT_LAUNCH(2, 64, false); }
#undef MXT_LAUNCH
}

// ============================================================== the LDS-staged row kernel
//
// What the row launches, and what the gemv rows launch past one row tile on a wide weight. The
// kernel above keeps the activation in fp8 and every wave re-runs the exact e4m3 decode (~180 VALU
// a fragment) for each of its row fragments at every k step -- about three times the WMMA work it
// feeds -- and spills at every instantiation on gfx1151. This one is r2d_gemm_fp8a8.hip's prefill
// tile: eight waves stage a BM x 64 activation tile and a BN x 64 weight tile through LDS as exact
// bf16, the next tiles' loads in flight under the current one's WMMAs. The activation comes from a
// bf16 plane the launch decodes once (mxt2_adq_kernel, when the op's scratch holds it) or is
// decoded while staging; the weight is unpacked once a block with mxt_frag8.
//
// Contract: byte-identical to gemm_mxfp4a8_nt_m64 at the same split (one, for the tiled row; the
// gemv split law's, for the gemv rows). Each 32-block runs its two 16-K WMMAs from zero, then folds
// with fmaf(tmp, 2^(ref-127) [* As(row, k/128)], acc) in K order, each split's chain from zero and
// the chains summed from zero in split order, and the store is m64's (ABLK ? v : v * As[m]); the A
// values are mx_deq16_exact's, the weight values mx_frag16x's. Only where operands sit changes.
//
// The weight's fragment order (r2d_layout.cpp): per (16-row tile, 16-k step), 32 dwords, dword l
// row l & 15 with k 8*(l >> 4) .. +8 in nibble order. Four steps are 512 contiguous bytes, so a
// thread's 16-byte chunk is one k run of four adjacent rows, whose exponents and reference
// exponents are four adjacent bytes.
#define MXT2_BK    64
__global__ __launch_bounds__(256) void mxt2_adq_kernel(const unsigned char* __restrict__ A,
                                                       uint16_t* __restrict__ Adq, int M, int K,
                                                       int lda) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long long)M * (K / 16)) return;
  const int r = (int)(idx / (K / 16)), c = (int)(idx % (K / 16)) * 16;
  const mxt_v4i av = *(const mxt_v4i*)(A + (size_t)r * lda + c);
  uint32_t u[8];
  mxt2_deq16_f16((const uint32_t*)&av, u);
  uint4* dst = (uint4*)(Adq + (size_t)r * K + c);
  dst[0] = make_uint4(u[0], u[1], u[2], u[3]);
  dst[1] = make_uint4(u[4], u[5], u[6], u[7]);
}


static int mxt2_launch(const unsigned char* A, const uint16_t* Adq, const float* As,
                       const unsigned char* W, const unsigned char* Ws, const unsigned char* Wref,
                       __hip_bfloat16* C, int M, int K, int N, int lda, bool ablk, int as_rs,
                       int ldws, int ldc, int tn, int Ks, hipStream_t st) {
  if (M > 16 && M <= 64 && Adq) {
    return r2d_mxt2_detail::launch_small(A, Adq, As, W, Ws, Wref, C, M, K, N, lda, ablk, as_rs,
                                         ldws, ldc, Ks, st);
  }
  const long long g128 = (long long)((N + 127) / 128) * ((M + 127) / 128);
  const bool big = tn == 4 || (tn != 2 && g128 >= 72);
  if (big) {
    return r2d_mxt2_detail::launch_big(A, Adq, As, W, Ws, Wref, C, M, K, N, lda, ablk, as_rs,
                                       ldws, ldc, Ks, st);
  }
  return r2d_mxt2_detail::launch_small(A, Adq, As, W, Ws, Wref, C, M, K, N, lda, ablk, as_rs,
                                       ldws, ldc, Ks, st);
}

/* Every part of a gemm_nt_q MXFP4 launch through mxt2_launch at split length K / sk. The
 * activation plane is decoded into the op's scratch when it fits (else each block decodes while
 * staging). */
static int mxt2_run(const RadArgs* a, RadStream s, const GemmOps& g, const MxParts& mp,
                    int as_group, int as_rs, int tn, int sk) {
    const long long plane = g.M * g.K * 2;
    uint16_t* adq = (a->scratch && a->scratch_bytes >= plane) ? (uint16_t*)a->scratch : nullptr;
    const long kb = (long)((g.K + 127) / 128);
    hipStream_t st = (hipStream_t)s;
    for (int p = 0; p < mp.n; ++p) {
        const long long n0 = mp.n0[p], np = mp.n1[p] - mp.n0[p];
        const int lda = (int)(mp.lda ? mp.lda : g.K);
        const unsigned char* ap = (const unsigned char*)r2d_addr(g.a) + p * g.K;
        if (adq) {
            const long long total = g.M * (g.K / 16);
            hipLaunchKernelGGL(mxt2_adq_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0,
                               st, ap, adq, (int)g.M, (int)g.K, lda);
        }
        if (mxt2_launch(ap, adq, (const float*)(r2d_addr(g.ascale) + p * kb * 4),
                        (const unsigned char*)r2d_addr(g.b) + n0 * g.K / 2,
                        (const unsigned char*)r2d_addr(g.bscale) + n0,
                        (const unsigned char*)r2d_addr(g.bref) + n0,
                        (__hip_bfloat16*)(r2d_addr(g.y) + n0 * 2), (int)g.M, (int)g.K, (int)np,
                        lda, as_group == 128, as_rs, (int)g.N, (int)g.N, tn, (int)(g.K / sk), st))
            return R2D_NO(RAD_E_DEVICE);
    }
    return RAD_OK;
}

/* nt_m64's bytes at `sk` splits, past one row tile of the decode band: the gemv rows at the gemv
 * split law's SK (r2d_gemm_mxfp4a8_gemv.hip) and the decode rows at one split
 * (r2d_gemm_mxfp4a8_decode.hip). RAD_E_UNSUPPORTED when this kernel does not take the shape or
 * the scratch holds no plane (the caller then runs its own kernel). */
int r2d_mxfp4a8_tiled_split(const RadArgs* a, RadStream s, const GemmOps& g, const MxParts& mp,
                             int as_group, int as_rs, int sk) {
    if (g.M > 64 || sk < 1 || g.K % MXT2_BK || g.K % ((long long)sk * R2D_MXT_GROUP) ||
        !a->scratch || a->scratch_bytes < g.M * g.K * 2)
        return RAD_E_UNSUPPORTED;
    return mxt2_run(a, s, g, mp, as_group, as_rs, 0, sk);
}

// ============================================================== the plugin ABI entry point
// For a partitioned weight (mx_parts), each part's activation copy is decoded and multiplied in
// turn. The `tn` tunable now picks the tile (see mxt2_launch); it never changes the bytes.
extern "C" int r2d_rad_gemm_mxfp4a8_tiled(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1, /*parts=*/1);
    if (rc != RAD_OK) return rc;
    if (g.N < 16 || g.N % 16) return R2D_NO(RAD_E_SHAPE);
    if (!g.ascale) return R2D_NO(RAD_E_INVAL);
    if (!g.bref) return R2D_NO(RAD_E_INVAL);
    MxParts mp;
    rc = mx_parts(a, &g, &mp);
    if (rc != RAD_OK) return rc;
    if (g.K % R2D_MXT_KUNIT) return R2D_NO(RAD_E_SHAPE);
    int as_group = 0, as_rs = 1;
    rc = mx_ascale_grid(g, &as_group, &as_rs, mp.n);
    if (rc != RAD_OK) return rc;
    return mxt2_run(a, s, g, mp, as_group, as_rs, (int)r2d_geti_or(a, "tn", 0), 1);
}

/* The row's scratch: the exact bf16 activation plane, M * K * 2, at the band's widest M, while it
 * fits MXT2_PLANE_CAP (one plane serves every part: parts run in order on the op's stream). */
extern "C" int64_t r2d_rad_gemm_mxfp4a8_tiled_plane_scratch(const RadArgs* a) {
    const long long M = r2d_geti_or(a, "M", 0), K = r2d_geti_or(a, "K", 0);
    if (M < 1 || K < 1) return 0;
    const long long b = M * K * 2;
    return b <= MXT2_PLANE_CAP ? b : 0;
}

/* The fp8 fragment plane r2d_mxfp4a8_tile_a writes, in whole 16-row fragments: what the
 * w4a8i8/w5a8i8 tiled rows size with this hook (the mxfp4 row itself now asks for
 * r2d_rad_gemm_mxfp4a8_tiled_plane_scratch). */
extern "C" int64_t r2d_rad_gemm_mxfp4a8_tiled_scratch(const RadArgs* a) {
    const long long M = r2d_geti_or(a, "M", 0), K = r2d_geti_or(a, "K", 0);
    return (int64_t)r2d_mxfp4a8_tile_a_bytes((int)M, (int)K);
}
