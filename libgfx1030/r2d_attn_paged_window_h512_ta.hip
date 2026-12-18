/* Split compilation unit for r2d_attn_paged_window (HD=512 tree & anchor). */
#include "r2d_attn_paged_window_impl.h"

extern "C" {
R2D_WIN_TREE_DEF(512, 1) R2D_WIN_TREE_DEF(512, 2) R2D_WIN_TREE_DEF(512, 4) R2D_WIN_TREE_DEF(512, 8)
R2D_WIN_ANCHOR_DEF(512, 1) R2D_WIN_ANCHOR_DEF(512, 2) R2D_WIN_ANCHOR_DEF(512, 4) R2D_WIN_ANCHOR_DEF(512, 8)
}  /* extern "C" */
