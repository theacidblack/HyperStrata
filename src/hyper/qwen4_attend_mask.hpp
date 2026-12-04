// src/hyper/qwen4_attend_mask.hpp - Qwen4's sparse attention: the dense attention restricted to the blocks the
// QSA indexer selected for each query, plus the trailing incomplete block.
//
// The selection is the attention mask itself (R-A-ARCH.md section 4): a selected complete block makes its four
// tokens visible, the trailing block makes tail_first..tail_last visible, and every other position is masked.
// Each query row has its own selection, so the mask is per row, not per layer.
//
// q4_0 and q8_0 keys and values are read directly from the attention cache.  A position's value is
// (code - 8) * scale for q4_0 and code * scale for q8_0, as the engine stores them.
#pragma once

#include <cstdint>

namespace strata::poly::qwen4 {

/// rows queries from position `pos`.  sel_block is rows x sel_stride ascending complete-block ids (at most
/// sel_stride a row); sel_tail is rows x 2 {first, last} of the trailing block, with last < first when the
/// position ends on a block boundary.  `dim` is the head width, `n_head` the query heads and `n_kv` the
/// key/value heads (n_head is a whole multiple of n_kv).  out is rows x n_head x dim.
void attend_mask_q4(const float* q, const uint8_t* kq, const uint16_t* ks, const uint8_t* vq, const uint16_t* vs,
                    int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                    int sel_stride, const int32_t* sel_tail, float* out, void* stream);

void attend_mask_q8(const float* q, const int8_t* kc, const uint16_t* ksc, const int8_t* vc, const uint16_t* vsc,
                    int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                    int sel_stride, const int32_t* sel_tail, float* out, void* stream);

}  // namespace strata::poly::qwen4
