/* Split compilation unit for r2d_attn_paged_window (HD=256 normal, GQA=1,2). */
#include "r2d_attn_paged_window_impl.h"

extern "C" {
R2D_WIN_DEF(256, 1) R2D_WIN_DEF(256, 2)
}  /* extern "C" */
