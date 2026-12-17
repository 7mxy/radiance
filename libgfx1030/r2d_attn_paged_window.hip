/* Windowed paged attention (HD=64, HD=128, and scratch hooks; HD=256/512 split into sibling TUs). */
#include "r2d_attn_paged_window_impl.h"

extern "C" {

R2D_WIN_DEF(128, 1) R2D_WIN_DEF(128, 4)
R2D_WIN_DEF2(64, 7) R2D_WIN_DEF2(128, 16)
R2D_WIN_ANCHOR_DEF(128, 1)
R2D_WINSINK_DEF(128, 8) R2D_WINSINK_DEF(128, 16)

/* Called at declare with no tensors. Partials are capped at kPartBudget (tile, head, split)
 * triples for any batch, so the size is a constant. */
int64_t r2d_rad_attn_window_h64_scratch(const RadArgs*) { return r2d_win::scratch_need<64>(); }
int64_t r2d_rad_attn_window_h128_scratch(const RadArgs*) { return r2d_win::scratch_need<128>(); }
int64_t r2d_rad_attn_window_h256_scratch(const RadArgs*) { return r2d_win::scratch_need<256>(); }
int64_t r2d_rad_attn_window_h512_scratch(const RadArgs*) { return r2d_win::scratch_need<512>(); }

}  /* extern "C" */
