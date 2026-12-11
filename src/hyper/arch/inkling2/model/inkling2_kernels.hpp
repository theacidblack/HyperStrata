// src/hyper/arch/inkling2/model/inkling2_kernels.hpp - the kernels only Inkling 2's layers use (inkling2.cpp): the mix over the residual
// streams, the loop controllers, the short convolutions, the clips, the attention and SiTU.  CUDA only for now.
#pragma once

#include "kernels/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace hyper {

/// Which of a layer's applications ("slots") a checkpoint writes.  A save inside read() (a mark) is written once
/// per application, when that application has run every token before the mark: only the slot under way holds the
/// state at the mark's position, and a pass of a looped core that ran later in the same read already holds the
/// read's end.  A save at a request's end (save_state()) comes after every application and writes them all
/// (`current` -1).  Its one caller is Inkling2::save_slots().
inline bool ink_saves_slot(int slot, int current) { return current < 0 || slot == current; }

/// The residual streams a mix reads: the earlier blocks' inputs and the current stream, a row a token each.
struct InkStates {
    static constexpr int kMax = 6;
    const float* p[kMax] = {};
    int n = 0;
};

/// The model's attention over the depth: each of a token's n states is RMS-normed (eps 1e-6, no weight), scored
/// against a learned query (their dot product over sqrt(n_embd)), and the softmax of the scores weighs the normed
/// states' sum.  `query` holds n_query queries of n_embd; out[j] gets query j's rows.
void ink_mix(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
             void* stream);

/// out = [rms_norm(cur) | rms_norm(msg)] a token (eps 1e-6, no weight): what a loop controller's down matrix takes.
void ink_cat_norm(const float* cur, const float* msg, float* out, int n_embd, int rows, void* stream);

/// out = cur - tanh(forget) * cur + tanh(gain) * msg, n values.  out may be cur.
void ink_gate(const float* cur, const float* msg, const float* gain, const float* forget, float* out, size_t n,
              void* stream);

/// The causal short convolution with its residual, for `rows` tokens of `channels` values:
/// out = (x[t] + sum_j x[t - taps + 1 + j] * w[j]) * norm, and each row's `taps - 1` inputs before the next one.
/// `state` holds the taps - 1 inputs before the first token, oldest first, a row of channels each, and is left
/// holding the last taps - 1 of this call's.  out is not x.  With snap, the state after each token t of the call
/// that snap_bits names (bit t) also goes to snap, the j-th such state at snap + j * snap_stride floats (a window's
/// snapshots: Engine::snap_at_).
void ink_conv(const float* x, float* state, const float* w, const float* dyn, float* out, int channels, int heads,
              int taps, int rows, void* stream, float* snap = nullptr, size_t snap_stride = 0,
              unsigned snap_bits = 0);

/// ink_conv() of both sides of the attention cache in one launch: K (0) and V (1), each with its own input,
/// state, taps and dynamic taps.  One row only: the conv kernel writes each side's state itself, as ink_conv()
/// does for one row.  Other row counts fall back to two ink_conv() calls.  The values are ink_conv()'s.
void ink_conv2(const float* x0, float* state0, const float* w0, const float* dyn0, float* out0, const float* x1,
               float* state1, const float* w1, const float* dyn1, float* out1, int channels, int heads, int taps,
               int rows, void* stream, float* snap0 = nullptr, float* snap1 = nullptr, size_t snap_stride = 0,
               unsigned snap_bits = 0);

/// One token's ink_conv() (no dyn, one head) and its state, out written, then the stream acc updated: mode 0
/// acc = acc + out * a (axpy()), mode 1 keep = acc and then acc = out, mode 2 acc = out.  The same bits.
void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode,
                  int channels, int taps, void* stream);

/// The attention's four post passes in one launch: the query's clip (and its rotation), the key's clip, the
/// value's head RMS, and the relative values' clip.  A head's values are times its scale (null: none), brought
/// down to an L2 norm of at most its threshold (the norm has 1e-6 added), then times
/// tau = 1 + alpha * log(max(1, (pos + row + 1) / floor)) when alpha > 0.  With `at` (a recorded launch), row
/// t's position is what the card holds at at[2 * t] when it runs.  Every pass keeps the arithmetic and the
/// one-head-a-block shape this file's clip and head-RMS code has: one launch instead of four.
struct InkPost {
    float* q = nullptr;              ///< rows * n_head * dim
    const float* q_scale = nullptr;  ///< n_head * dim
    float* k = nullptr;              ///< rows * n_kv * dim
    float* v = nullptr;              ///< rows * n_kv * dim
    float* r = nullptr;              ///< rows * n_head * n_rel
    const float* r_scale = nullptr;  ///< n_head * n_rel
    int rows = 0, n_head = 0, n_kv = 0, dim = 0, n_rel = 0;
    int64_t pos = 0;
    float qk_thr = 0.f, rel_thr = 0.f, alpha = 0.f, floor = 1.f, rms_eps = 0.f;
    const long long* at = nullptr;   ///< a recorded launch's positions
    bool rotate = false;             ///< --kv-rotate: the query is rotated after its clip
};
void ink_post(const InkPost& p, void* stream);

/// Three RMS norms in one launch: one block a row, one input after the other, with rms_norm()'s arithmetic
/// and block size.  The inputs and outputs are independent; y may be x.
void ink_norm3(const float* x0, const float* w0, const float* x1, const float* w1, const float* x2,
               const float* w2, float* y0, float* y1, float* y2, int n, int rows, float eps, void* stream);

/// Both sides of a q4_0 cache row in one launch: K and V, each 32-value block with store_q4()'s math.
/// A full slot writes at `pos`; a window slot at its place in the ring (`ring` > 0).  `at` is a recorded
/// launch's position, read on the card.  The caller uses this only without --kv-rotate.
void ink_store_kv_q4(const float* k, const float* v, uint8_t* kq, uint16_t* ks, uint8_t* vq, uint16_t* vs,
                     int width, int64_t pos, int rows, int ring, const long long* at, void* stream);

/// logits[i] = cap * tanh(logits[i] / cap) for the first n_keep, -infinity for the rest of n_all, a row each.
void ink_softcap(float* logits, int n_keep, int n_all, int rows, float cap, void* stream);

/// The routed experts' SiTU: h = beta * tanh(gate / beta) * sigmoid(gate) * (lb * tanh(up / lb)), the gate and up
/// rows of `gu` (n_ff each a row), with ExpertScales' per-expert products first, as swiglu_clamp_rows() takes them.
/// With lb 0 the up value is not bounded.
void situ_rows(const float* gu, float* h, int n_ff, int rows, float beta, float lb, void* stream,
               const ExpertScales* es = nullptr);

/// The format of Inkling 2's attention cache (--kv): q4_0 (the default), q8_0, fp16.  All three take the
/// prompt-batch flash kernels: q4_0's bytes are staged and expanded, q8_0's codes and fp16's halves are read
/// in the expand step.  A row of the cache is read where it lies in every format.
enum class InkKvFmt : int { kQ4_0 = 0, kQ8_0 = 1, kFp16 = 2 };

/// The attention of `rows` tokens from position pos over the keys and values of a cache in `fmt`.  A key at
/// distance d = the query's position - its own scores scale * q.k + bias(d) - sink, where bias(d) is the dot
/// product of the query's n_rel values (r) with rel_bias's column d, and 0 from `extent` on; a softmax with one
/// more term of score 0 weighs the values.  With `window` > 0 only the keys at distances under it are read.  The
/// cache's row of a position is the position, or its remainder by `ring` when ring > 0.  Head h reads the keys
/// of head h / (n_head / n_kv).  `score` is scratch of ink_attend_floats() a token.  A row is read where it lies:
/// no expansion into a side workspace.  `keys`/`vals` carry the row addresses whatever the format: for q8_0 the
/// int8 codes in `quants` and their scales in `scales`; for fp16 the halves in `quants`, `scales` null.
struct InkAttn {
    const float* q = nullptr;        ///< rows * n_head * dim
    const float* r = nullptr;        ///< rows * n_head * n_rel
    const float* sink = nullptr;     ///< rows * n_head
    Kvq4 keys;                       ///< n_kv * dim values a cache row: the format's bytes, and its scales
    Kvq4 vals;
    InkKvFmt fmt = InkKvFmt::kQ4_0;  ///< how a row of keys and vals is laid out
    const float* rel_bias = nullptr; ///< n_rel values a distance, `extent` distances
    const float* gate = nullptr;     ///< rows * n_head * dim: out times sigmoid(gate); null: none
    /// --kv-rotate: the cache holds K, V and the query in the orthonormal Hadamard basis, so `out` comes out of the
    /// kernels still rotated and the gate is the caller's to apply after it un-rotates the result (every gate site
    /// here skips it when this is set).  False: every kernel is exactly as it was.
    bool rotate = false;
    float* out = nullptr;            ///< rows * n_head * dim
    float* score = nullptr;
    size_t score_n = 0;
    int64_t pos = 0;
    /// A recorded launch: token t's position is what the card holds at at[2 * t] when the launch runs, and `room`
    /// is the most rows such a token reads (what the launches are sized for).
    const long long* at = nullptr;
    int room = 0;
    int rows = 0, n_head = 0, n_kv = 0, dim = 0, n_rel = 0, extent = 0, window = 0, ring = 0;
    float scale = 1.f;
    /// The host KV tier's chunk fold (cache/kv_host): this launch reads keys [key_lo, key_hi) at cache
    /// rows key - row_base. key_lo < 0 keeps today's derivation (lo from window and pos, hi = pos + 1 a
    /// token) and row_base 0 keeps row = key: the tier off is today's launches statement for statement.
    /// The flash batch refuses a bounded launch (key_lo >= 0) and the caller runs ink_attend().
    long long row_base = 0;
    long long key_lo = -1, key_hi = -1;
    /// INKLING2_Q4_CHECK=1 (debug): compare each read row with a scalar reference in register, once a site, and
    /// report the largest difference through `check` (3 maxima, then 3 unsigned long long counts).
    bool q4_check = false;
    float* check = nullptr;
};
void ink_attend(const InkAttn& a, void* stream);
/// The host KV tier's fold (cache/kv_host): ink_attend_chunk_splits() runs one gathered chunk's splits
/// into a.score (rows == 1; the caller offsets score a chunk a time and points keys/vals at the chunk's
/// slab half with key_lo/key_hi/row_base its range), ink_attend_foldmerge() folds nchunks partial sets
/// over the score-0 term into a.out. Refused by name off one token or 128-value heads.
void ink_attend_chunk_splits(const InkAttn& a, void* stream);
void ink_attend_foldmerge(const InkAttn& a, int nchunks, void* stream);
/// ink_attend() of a prompt batch on the tensor cores, FlashAttention-2's way: heads of 128 values, up to 4 on a key
/// head, 16 relative values, positions on the host.  True when it launched; false where it does not take them, and
/// the caller runs ink_attend().
bool ink_attend_batch(const InkAttn& a, void* stream);

/// The floats of scratch ink_attend() needs for a token that reads up to `keys` keys.
size_t ink_attend_floats(int n_head, int n_kv, int dim, int64_t keys);

// ---- the DSpark drafter (Inkling2's guess block) ----
/// The four features of `rows` rows (tap + k * tap_stride, n values a row) mixed four ways: mix j =
/// rms(sum_k alpha[j][k] f_k) * norm[j]; mixes 0..2 to out (j * rows + t rows on), mix 3 to the ring row of the
/// row's position pos0 + t.
void ds_mix(const float* tap, size_t tap_stride, const float* alpha, const float* const* norm, float* out, float* ring,
            int ring_rows, int64_t pos0, int n_embd, int rows, float eps, void* stream);
/// Each head of `dim` values of `rows` rows of x RMS-normed with w and rotated at its row's position (NeoX halves,
/// base theta), in place.
void ds_rope(float* x, int heads, int rows, const float* w, float eps, float theta, int64_t pos0, void* stream);
/// Each of `rows` q4_0 rows of `width` values stored at cell (pos0 + t) % cap, and a window layer's tags there.
void ds_store_rows(const float* x, int width, uint8_t* quants, uint16_t* scales, int64_t pos0, int rows, int64_t cap,
                   long long* tags, void* stream);
/// The block's attention over a q4_0 cache, read in registers: each query row (blockIdx.x) and head (blockIdx.y)
/// attends the positions [p0 - window, p0 + nb) (all of them with window 0), a cell whose tag holds another
/// position left out.  Values of a head are `dim` (128) wide; a thread owns one value.
void ds_attend(const float* q, Kvq4 keys, Kvq4 vals, const long long* tags, int64_t cap, int64_t p0, int nb,
               int window, int n_head, int n_kv, int dim, float scale, float* out, void* stream);
/// The block's inputs beside its first row: rows 1 .. nb - 1 of x the mask; the Markov head's state zeros, its
/// token the anchor, and its context the ring row of the position before the block's.
void ds_block_in(float* x, const float* mask, int n, int nb, int64_t p0, const int32_t* token, float* state, int rank,
                 int32_t* prev, const float* ring, int ring_rows, float* ctx, void* stream);
/// in = [state ; w1's row of the token *prev] (rank values each).
void ds_markov_in(const float* state, const uint16_t* w1, const int32_t* prev, float* in, int rank, void* stream);
/// raw = a + b + c + d; gate = sigmoid(raw[0:r]), state = gate * state + (1 - gate) * tanh(raw[r:2r]),
/// latent = tanh(raw[2r:3r]).
void ds_markov_step(const float* ctx_h, const float* ctx_f, const float* bias, const float* sp, float* state,
                    float* latent, int rank, void* stream);

}  // namespace hyper
