/* Split compilation unit for r2d_gemm_mxfp4a8_tiled (decode band & 64x64 prefill tile). */
#define R2D_MXT2_KERNELS 1
#include "r2d_gemm_mxfp4a8_tiled_impl.h"

namespace r2d_mxt2_detail {
int launch_small(const unsigned char* A, const uint16_t* Adq, const float* As,
                 const unsigned char* W, const unsigned char* Ws, const unsigned char* Wref,
                 __hip_bfloat16* C, int M, int K, int N, int lda, bool ablk, int as_rs,
                 int ldws, int ldc, int Ks, hipStream_t st) {
  if (M > 16 && M <= 64 && Adq) {
    const int mt = (M + 15) / 16;
    if (mt == 2) {
      const dim3 grid((unsigned)((N + 127) / 128), 1);
      MXT2_AB(1, 2, 1, 4, true);
    } else if (mt == 3) {
      const dim3 grid((unsigned)((N + 127) / 128), 1);
      MXT2_AB(1, 3, 1, 4, true);
    } else {
      const dim3 grid((unsigned)((N + 63) / 64), 1);
      MXT2_AB(2, 2, 1, 1, true);
    }
  } else {
    const int bt = 64;
    const bool part = M % bt != 0;
    const dim3 grid((unsigned)((N + bt - 1) / bt), (unsigned)((M + bt - 1) / bt));
    if (Adq) MXT2_AB1(2, 2, 1, 1, true); else MXT2_AB1(2, 2, 1, 1, false);
  }
  return hipGetLastError() == hipSuccess ? 0 : -5;
}
}  // namespace r2d_mxt2_detail
