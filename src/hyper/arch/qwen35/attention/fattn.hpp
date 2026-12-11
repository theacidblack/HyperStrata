// src/hyper/arch/qwen35/attention/fattn.hpp - a prompt batch's attention with llama.cpp's flash-attention MMA kernel (fattn_mma.cuh, MIT)
// over a q8_0, q4_0 or fp16 cache: heads of 256 values, 8 or 16 heads a group.
// The keys go in blocks: under q8_0 or q4_0 each block's K and V are dequantized to fp16 in the scratch, the kernel
// attends to them with the causal mask computed from the positions, and the blocks' results are merged by their
// softmax max and sum.  An fp16 cache is read where it lies, but for the last block (the batch's own rows), which is
// copied.  On wherever it fits unless HYPER_FATTN=0 (Qwen35::attn); a q4_0 cache only with HYPER_FATTN_Q4 left on.
// fdec_q8(), fdec_q4() and fdec_f16() are the decode side (a few tokens), a kernel of this project's own: on from
// 4,096 positions unless HYPER_FDEC=0, from the first with =1.
//
// Every call enqueues on the given CUDA stream.  Pointers are device pointers.
#pragma once

#include "kernels/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace hyper {

/// This build has the kernel for heads of `dim` values, n_head / kv_heads heads a group, on the current card, and a
/// scratch of scratch_floats floats holds a block for batches of up to `rows` tokens: fattn_q8(), fattn_q4() and
/// fattn_f16() then take every such batch.
bool fattn_fits(int dim, int n_head, int kv_heads, int rows, size_t scratch_floats);

/// Causal attention of the n tokens from position pos to the cache rows 0 to pos + n - 1, as attend_batch()
/// (no window, no ring): q and out n_head * dim floats a token.  scratch (scratch_floats floats) holds a block's
/// results and its K and V; false, with nothing enqueued, when it cannot hold a block of n + 32 rows.
bool fattn_q8(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n, float* out, int dim, int n_head, int kv_heads,
              float scale, float* scratch, size_t scratch_floats, void* stream);

/// fattn_q8() over a q4_0 cache (Kvq4: n / 2 bytes of nibbles and n / 32 scales a row), dequantized in the scratch as
/// the decode kernel reads it: the same tiling, grid, softmax and merge as the q8_0 batch.
bool fattn_q4(const float* q, Kvq4 kq4, Kvq4 vq4, int64_t pos, int n, float* out, int dim, int n_head, int kv_heads,
              float scale, float* scratch, size_t scratch_floats, void* stream);

/// fattn_q8() over an fp16 cache (keys and vals, kv_heads * dim halves a row).
bool fattn_f16(const float* q, const uint16_t* keys, const uint16_t* vals, int64_t pos, int n, float* out, int dim,
               int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream);

/// This build has the decode kernel for this shape on the current card (Ampere or later), and a scratch of
/// scratch_floats floats holds its splits for `rows` cache rows: fdec_q8() and fdec_f16() then take every call up to
/// that many.
bool fdec_fits(int dim, int n_head, int kv_heads, int rows, size_t scratch_floats);

/// attend() for n tokens (fewer than kStageRows) with no window, ring or `whole`, over a q8_0 cache: token t
/// attends the rows 0 to pos + t, with the position from `at` on the card when it is given, and the launch sized
/// for `room` rows then (a recorded launch).  The keys go in splits of 1,024 rows on the tensor cores, read once
/// for up to 4 tokens (group 8) or 2 (group 16), and the splits are merged; a token gets the same bits alone or
/// with others. scratch holds the splits' results; false, with nothing enqueued, where fdec_fits() is false.
bool fdec_q8(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n, const long long* at, int room, float* out,
             int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream);

/// fdec_q8() over a q4_0 cache (Kvq4: n / 2 bytes of nibbles and n / 32 scales a row), converted in registers.
bool fdec_q4(const float* q, Kvq4 kq4, Kvq4 vq4, int64_t pos, int n, const long long* at, int room, float* out,
             int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream);

/// fdec_q8() over an fp16 cache (keys and vals, kv_heads * dim halves a row), read where it lies.
bool fdec_f16(const float* q, const uint16_t* keys, const uint16_t* vals, int64_t pos, int n, const long long* at,
              int room, float* out, int dim, int n_head, int kv_heads, float scale, float* scratch,
              size_t scratch_floats, void* stream);

// 3-tier KV range attend (docs/kv-cache-3tier-blueprint-2026-12-11.md §6): a chunked decode that
// streams key ranges through a small VRAM slab. The range [r0, r0+rows_in_slab) of the logical
// cache is staged in the slab whose base plane pointer is `slab_base`+plane_offset; the kernel's
// split index is window-local and every pointer is offset by r0 rows. The causal mask still sees
// absolute positions. Partials (out-part, max, sum) are written into scratch partitions the caller
// supplies per chunk call - the merge is the caller's running update (see fdec_merge_range).
struct FdecRangeScratch {
    float* part = nullptr;   ///< splits_part floats, layout [split][grp][kDecRows][dim]
    float* ml = nullptr;     ///< 2 * splits * kv_heads * kDecRows floats (idx*2 = max, sum)
    int splits = 0;          ///< ceil(rows_in_slab / 1024); rows_in_slab <= splits * 1024
};

/// Fits when rows_in_slab's splits hold in scratch_floats, same card/predicate as fdec_fits.
bool fdec_range_fits(int dim, int n_head, int kv_heads, int rows_in_slab, size_t scratch_floats);

/// One chunk of a chunked decode attend over a slab window. rows_in_slab is the number of key
/// rows staged in the slab (<= splits*1024). acc/max_run/sum_run are the running fold state
/// (acc n*n_head*dim floats, max/sum n*n_head floats): init=1 starts it from this chunk, init=0
/// folds this chunk into it. fdec_finalize_range() divides acc by sum_run into out.
bool fdec_q4_range(const float* q, Kvq4 kq4slab, Kvq4 vq4slab, int64_t pos, int n, int r0, int rows_in_slab,
                   float* acc, float* max_run, float* sum_run, int init, int dim, int n_head, int kv_heads,
                   float scale, FdecRangeScratch sc, void* stream);
bool fdec_q8_range(const float* q, Kvq8 kq8slab, Kvq8 vq8slab, int64_t pos, int n, int r0, int rows_in_slab,
                   float* acc, float* max_run, float* sum_run, int init, int dim, int n_head, int kv_heads,
                   float scale, FdecRangeScratch sc, void* stream);
bool fdec_f16_range(const float* q, const uint16_t* keys_slab, const uint16_t* vals_slab, int64_t pos, int n,
                    int r0, int rows_in_slab, float* acc, float* max_run, float* sum_run, int init, int dim,
                    int n_head, int kv_heads, float scale, FdecRangeScratch sc, void* stream);

/// out = acc / sum_run (acc n*n_head*dim, sum_run n*n_head). False when the shape is refused.
bool fdec_finalize_range(const float* acc, const float* sum_run, int n, float* out, int dim, int n_head,
                         void* stream);

}  // namespace hyper
