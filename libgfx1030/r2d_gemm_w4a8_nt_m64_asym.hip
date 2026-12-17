/* Split compilation unit for r2d_gemm_w4a8_nt_m64 (asymmetric path). */
#include "r2d_gemm_w4a8_nt_m64_impl.h"

namespace r2d_w4a8_detail {
void launch_asym(dim3 grid, dim3 block, size_t smem, hipStream_t st,
                 const signed char* Ap, const float* Sp, const unsigned* Wp, const unsigned* Zp,
                 const float* Up, __hip_bfloat16* Cp, int M, int K, int N, int WV, int SK, int MB,
                 int NPW, int NT, bool chain) {
    R2D_W4A8_DISPATCH(true);
}
}  // namespace r2d_w4a8_detail
