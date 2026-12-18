/* Split compilation unit for r2d_attn_paged_window (HD=256 tree & anchor). */
#include "r2d_attn_paged_window_impl.h"

extern "C" {
R2D_WIN_TREE_DEF(256, 1) R2D_WIN_TREE_DEF(256, 2) R2D_WIN_TREE_DEF(256, 4) R2D_WIN_TREE_DEF(256, 8)
R2D_WIN_ANCHOR_DEF(256, 1) R2D_WIN_ANCHOR_DEF(256, 2) R2D_WIN_ANCHOR_DEF(256, 4) R2D_WIN_ANCHOR_DEF(256, 8)
}  /* extern "C" */
