/* Split compilation unit for r2d_attn_paged_window (HD=256 ahead). */
#include "r2d_attn_paged_window_impl.h"

extern "C" {
R2D_WIN_AHEAD_DEF(256, 1) R2D_WIN_AHEAD_DEF(256, 2) R2D_WIN_AHEAD_DEF(256, 4) R2D_WIN_AHEAD_DEF(256, 8)
}  /* extern "C" */
