/* Split compilation unit for r2d_gemm_mxfp4a8_tiled (128x128 prefill tile). */
#define R2D_MXT2_KERNELS 1
#include "r2d_gemm_mxfp4a8_tiled_impl.h"

namespace r2d_mxt2_detail {
int launch_big(const unsigned char* A, const uint16_t* Adq, const float* As,
               const unsigned char* W, const unsigned char* Ws, const unsigned char* Wref,
               __hip_bfloat16* C, int M, int K, int N, int lda, bool ablk, int as_rs,
               int ldws, int ldc, int Ks, hipStream_t st) {
  const int bt = 128;
  const bool part = M % bt != 0;
  const dim3 grid((unsigned)((N + bt - 1) / bt), (unsigned)((M + bt - 1) / bt));
  if (Adq) MXT2_AB1(2, 4, 2, 1, true); else MXT2_AB1(2, 4, 2, 1, false);
  return hipGetLastError() == hipSuccess ? 0 : -5;
}
}  // namespace r2d_mxt2_detail
