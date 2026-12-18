/* Split compilation unit for r2d_attn_paged_window (HD=256 normal, GQA=4,8). */
#include "r2d_attn_paged_window_impl.h"

extern "C" {
R2D_WIN_DEF(256, 4) R2D_WIN_DEF(256, 8)
}  /* extern "C" */
