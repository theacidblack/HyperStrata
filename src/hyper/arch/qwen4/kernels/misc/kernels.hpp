// include/hyper/hyper/kernels.hpp - the float kernels of the forward passes.
//
// Every call enqueues on the given CUDA stream and returns; nothing here but blas_create allocates or waits.
// Pointers are device pointers.  The math follows llama.cpp's graphs and the ggml ops they build, which are
// the reference the engine is checked against.
//
// A call works on `rows` tokens at consecutive positions.  A buffer of per-token values holds them row after row,
// each row as long as the one-token case describes.
#pragma once

#include <cstddef>
#include <cstdint>

namespace hyper {

/// y[o] = sum_i w[o * n_in + i] * x[(o / rows_per_x) * n_in + i], o in [0, n_out).  With rows_per_x == n_out it is
/// a plain matrix-vector product; a smaller value gives each group of rows its own input (the per-head MLA
/// projections), so a token's x is n_in * n_out / rows_per_x long.
void gemv_f32(const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream);
void gemv_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows,
               void* stream);
/// The layer head's one-column Q8_0 GEMV with `rows` (4 or 8) weight rows a block: y[o] = sum_i w[o * n_in + i] *
/// x[i], x already in Q8_1.  It is native_mmvq(8, ...) with the *same* thread-to-block mapping and the *same*
/// per-row accumulation order, plus a loop over `rows` consecutive output rows whose activation block is read once
/// and used `rows` times - so every output is bitwise the one-row launch's, while the activation bytes a row pays
/// for fall to 1 / rows.  `rows` a one-column decode product only (ncols > 1 already amortises the activation in
/// native_mmvq's multi-column kernel).  false, with nothing enqueued: a shape this launch does not take (n_in not a
/// multiple of 32, `rows` not 4 or 8), and the caller keeps native_mmvq().
bool q8_0_head_tile(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int rows, void* stream);
/// The same for the many rows of a prompt batch, as a cuBLAS product on the stream of `blas` (blas_create), one
/// for each group of rows_per_x outputs.  It sums in another order than gemv_f32, so a row does not come out
/// to the last bit as it does there.  Throws std::runtime_error.
void gemm_f32(void* blas, const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows);
/// n BF16 values as floats, for gemm_f32.
void bf16_to_f32(const uint16_t* w, float* out, size_t n, void* stream);
/// Before a Q8_1 quantization whose blocks keep their sums in halves (llama.cpp's MMQ for Q4_K, Q5_K, Q2_K, Q4_1,
/// Q5_1 and IQ1_S rows; Mmq::half_sums()): each of the rows of x (ld floats apart, width values) whose sums or
/// values would leave a half's range is divided by a power of two, and factor[r] holds it (1 for the others).  A
/// SwiGLU's output can be that large: the compiled shape's reaches 45,000, and a block of 32 summed past 65,504 is infinite.
/// The products of the divided rows are the true ones divided by the same power, to the bit: scale_rows() puts
/// them back.
void guard_half_sums(float* x, int64_t ld, int width, int rows, float* factor, void* stream);
/// The rows of y (ld floats apart, row r at row place[r] when place is given) multiplied by factor[r], or divided
/// by it; a row whose factor is 1 is not touched.
void scale_rows(float* y, int64_t ld, int width, int rows, const int32_t* place, const float* factor, bool divide,
                void* stream);

/// RMS norm over each of `rows` groups of n values: y = x / sqrt(mean(x^2) + eps) * w.  `w` (n values, shared by the
/// rows) may be null.  A row of y starts y_stride values after the one before it (0: n), so two calls can fill
/// the two halves of rows twice as long.
void rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, void* stream, int y_stride = 0);
/// The threads of a block that sums over n values (rms_norm()'s among them).
int sum_threads(int n);
/// y = (x - mean) / sqrt(var + eps) * w + b.
void layer_norm(const float* x, const float* w, const float* b, float* y, int n, int rows, float eps, void* stream);

/// Stores the tokens' MLA latents (n values each) as fp16 from row `pos` of the layer's cache.
void store_f16(const float* x, uint16_t* cache, int n, int64_t pos, int rows, void* stream, int rotate_width = 0);
/// The same from the row the card holds at `at` when the launch runs; with `ring`, a row is its number % ring.
void store_f16_at(const float* x, uint16_t* cache, int n, const long long* at, int rows, int ring, void* stream,
                  int rotate_width = 0);
/// Stores the tokens' rows as ggml Q8_0 (one fp16 scale a 32-value block of int8 codes) from row `pos`.
/// codes: n int8 a row; scales: n/32 fp16 a row.  n must be a multiple of 32 (QK8_0).
void store_q8(const float* x, int8_t* codes, uint16_t* scales, int n, int64_t pos, int rows, void* stream,
              int rotate_width = 0);
/// The same from the row the card holds at `at` when the launch runs; with `ring`, a row is its number % ring.
void store_q8_at(const float* x, int8_t* codes, uint16_t* scales, int n, const long long* at, int rows, int ring,
                 void* stream, int rotate_width = 0);
/// Stores the tokens' rows as ggml Q4_0 (one fp16 scale a 32-value block; two 4-bit codes a byte) from row `pos`.
/// quants: n/2 bytes a row; scales: n/32 fp16 a row.  n must be a multiple of 32 (QK4_0).
void store_q4(const float* x, uint8_t* quants, uint16_t* scales, int n, int64_t pos, int rows, void* stream,
              int rotate_width = 0);
/// The same from the row the card holds at `at` when the launch runs; with `ring`, a row is its number % ring.
void store_q4_at(const float* x, uint8_t* quants, uint16_t* scales, int n, const long long* at, int rows, int ring,
                 void* stream, int rotate_width = 0);
/// A cuBLAS handle that enqueues on `stream`, for gemm_f32.  Throws std::runtime_error.
void* blas_create(void* stream);
void blas_destroy(void* blas);
/// TRIM_STACK pack (94c421f4cb, PolyStrata 2026-12-08): an explicit 4 MiB cuBLAS workspace instead of the
/// default pool, with CUBLAS_WORKSPACE_CONFIG=:16:8 set before the handle's first product.  The caller owns
/// `ws` (cudaMalloc) and frees it before blas_destroy; both throw std::runtime_error on failure.
void* blas_workspace_alloc(size_t bytes);
void blas_set_workspace(void* blas, void* ws, size_t bytes);

/// out = silu(min(gate, limit)) * clamp(up, -limit, limit).
void swiglu_clamp(const float* gate, const float* up, float* out, int n, float limit, void* stream);
/// The global scales of NVFP4 routed experts converted from NVIDIA's checkpoints (the GGUF's ffn_gate_exps.scale
/// and ffn_up_exps.scale, one an expert), on the card.  Row r of an activation is expert ids[r]'s, or e[r]'s when
/// ids is null: its gate values are multiplied by gate[that expert] and its up values by up[it] first.
struct ExpertScales {
    const float* gate = nullptr;   ///< null: none (1)
    const float* up = nullptr;     ///< null: none (1)
    const int32_t* ids = nullptr;
    int32_t e[32] = {};
};
/// swiglu_clamp for rows that each hold n gate values and then n up values; out has n values a row.
void swiglu_clamp_rows(const float* gate_up, float* out, int n, int rows, float limit, void* stream,
                       const ExpertScales* scales = nullptr);
/// S10 (q81-epilogue-s10-design.md): swiglu_clamp_rows and native_quantize_q8_1 in one launch.  The epilogue
/// writes q8_1 directly, `native_q8_1_bytes(n)` a row, block for block and bit for bit what the pair produces; `out`
/// is written only when write_out is set (out may be null then).  Needs n % 32 == 0 and a multiple of 32 a row.
void experts_act_q8_1(const float* gate_up, float* out, void* q8_1, int n, int rows, float limit,
                      const ExpertScales& scales, bool write_out, void* stream);
/// out = gelu(gate) * up, with the tanh form of GELU that ggml's CUDA backend computes.
void geglu(const float* gate, const float* up, float* out, int n, void* stream);
/// geglu for rows that each hold n gate values and then n up values; out has n values a row.
void geglu_rows(const float* gate_up, float* out, int n, int rows, void* stream, const ExpertScales* scales = nullptr);
/// w[r] *= scale[ids[r]] for `rows` weights: the down scales of ExpertScales' experts, on their routing weights.
void expert_weights(float* w, const float* scale, const int32_t* ids, int rows, void* stream);
/// The routing of `rows` tokens from their router scores (n_expert a token, times in_scale), as an architecture's
/// route() does it on the host: probabilities by `gate` (0 softmax, 1 sigmoid, 2 sqrt(softplus), 3 sigmoid with the
/// pick on the bare scores), the n_used largest of the probabilities plus `bias` (null: none), the lower expert
/// first among equals; their weights are the probabilities, with `norm` divided by their sum (ggml's floor under
/// it), times escale[expert] (null: none), times w_scale (0: not).  ids and w: n_used a token, on the card.  Gate 3
/// is llama.cpp's SIGMOID_LOGIT_ADD, Kolibri 1's: the weights are sigmoid(scores) and the pick is scores + bias.
/// Throws std::invalid_argument past 512 experts.
void route_rows(const float* logits, int n_expert, int n_used, int rows, int gate, float in_scale, const float* bias,
                const float* escale, bool norm, float w_scale, int32_t* ids, float* w, void* stream);
/// acc[t] += sum over k < n_used of w[t * n_used + k] * x[t * n_used + k], for rows of n values: a token's
/// weighted experts added to its row.
void moe_sum(const float* x, const float* w, float* acc, int n, int n_used, int rows, void* stream);
/// A prompt batch's MoE row table on the card, from the routing that already ran there: for each expert e, the
/// places whose id is e are its rows, consecutive from first[e] and in place order; tok/place/ex hold the row's
/// token, place and expert, and w holds the weight of each place, times the layer's down scale when `down` is not
/// null.  This is the row layout experts/qwen4_row_table.hpp states, which the host builder of the shapes the card
/// cannot serve uses too; the two must agree row for row.
void moe_rows_table(const int32_t* ids, const float* wts, int rr, int n_used, int n_expert, const int32_t* first,
                    const float* down, int32_t* tok, int32_t* place, float* w, int32_t* ex, void* stream);
/// F3 S1 shadow hist (RAW/ref/qwen4-upstream-2026-12-10/gpu-grouping-f3-design.md section 2, K1): the per-expert
/// counts of `rr` device-resident routed ids into `count` [n_expert] on the stream, zeroed by the call itself.
/// One block a 256 picks: a shared hist[256] when n_expert <= 256 (block-end atomicAdd into count), global
/// atomics a pick past that.  An out-of-range id is not counted and sets *err (null: no word) to 1.  Observe
/// only: the caller still groups from the host counts; S2-S4 consume this buffer when they land.
void moe_route_hist(const int32_t* ids, int rr, int n_expert, int32_t* count, int32_t* err, void* stream);
/// F3 S2 shadow offsets (gpu-grouping-f3-design.md section 2, K2): one block, one thread, replicating the
/// host grouping order (experts/moe_group.hpp build_groups/assign_group_rows, rows.cpp's cb/tb/rel loops and
/// the slot-contiguous runs' most) from the S1 device counts and device copies of the host-known,
/// ids-independent tables (chan order, ahead list, sent/on_cpu/slot-present flags, segment starts, the tile
/// ladders).  Writes group/first/bounds/rel/cb/tb/most and scalars {n_cached, n_group, n_seg, n_round, rg,
/// rc} into shadow buffers only; the caller still launches from the host plan.  cb's row stride is
/// n_expert+1 and most's is n_thresh+1 classes.  Refused (no launch) past 1024 experts, the row table's cap.
void moe_route_groups(const int32_t* count, int n_expert, const int32_t* chan, int n_chan, const int32_t* ahead,
                      int n_ahead, const int32_t* sent, const int32_t* on_cpu, const int32_t* slot_present,
                      const int32_t* seg_starts, int n_seg, const int32_t* thresh, int n_thresh,
                      const int32_t* sthresh, int n_sthresh, int per_round, int tile_row, int tb_elems,
                      int32_t* group, int32_t* first, int32_t* bounds, int32_t* rel, int32_t* cb, int32_t* tb,
                      int32_t* most, int32_t* scalars, void* stream);
/// acc = x * a, or acc += x * a when `add`.
void axpy(const float* x, float a, float* acc, int n, bool add, void* stream);

// ---- the grouped expert path's fused pair (HYPER_QWEN4_MOE_FUSED=1, off by default) ----------------------------
//
// Two launches for a group of routed entries, where the sequence it replaces is four to six:
//   1. moe_gu: every entry's gate and up rows, SwiGLU with the clamp, and the Q8_1 image of the result, one launch.
//   2. moe_down: every entry's down rows into that entry's rows of `out`, one launch.
// The routing combine stays moe_sum()/add_scaled(): it is the caller's own sum order, so the fused pair's numbers are
// the unfused sequence's bits.  An entry is one expert applied to one token, and the entries with one expert id are
// one group (`grp_start` gives the group's first entry, `grp_expert` its id), so a group's weight rows are read once
// for the group's entries.  Q8_0, IQ4_XS, Q4_K and Q5_K weights only (each row the type's native_mmvq() bits): a
// layer of another type, or a mixed gate/up layer, keeps today's path.
struct MoeFusedArgs {
    int gu_type = 8;                      ///< GGML type id of the gate and up rows (moe_fused_supported)
    int d_type = 8;                       ///< GGML type id of the down rows
    const void* const* table = nullptr;   ///< device: a routed expert's blob, its gate at +0 and its up at +up_off
    const int32_t* grp_expert = nullptr;  ///< device: the expert id of each group [n_groups]
    const int32_t* grp_start = nullptr;   ///< device: the group's first entry [n_groups + 1]
    const int32_t* ent_tok = nullptr;     ///< device: the token row of each entry [count]
    const int32_t* ent_slot = nullptr;    ///< device: where the entry's down row goes in out/hq [count]
    const void* xq = nullptr;             ///< device: the call's Q8_1 activations, n_embd / 32 blocks a token
    void* hq = nullptr;                   ///< device: scratch, n_ff / 32 Q8_1 blocks an entry (native_q8_1_bytes a row)
    float* out = nullptr;                 ///< device: scratch, n_embd floats an entry
    int n_groups = 0;                     ///< the groups this launch covers
    int n_embd = 0;                       ///< the gate/up reduction width, a multiple of 32
    int n_ff = 0;                         ///< an expert's intermediate width, a multiple of 32
    std::size_t up_off = 0;               ///< the up matrix's byte offset in the blob
    std::size_t gu_row = 0;               ///< the gate's (and the up's) bytes a row
    std::size_t down_off = 0;             ///< the down matrix's byte offset in the blob
    std::size_t d_row = 0;                ///< the down's bytes a row
    float limit = 0.0f;                   ///< SwiGLU's clamp limit
};

/// True when the fused pair takes this layer: Q8_0, IQ4_XS, Q4_K or Q5_K gate, up and down weights, each width a
/// whole number of that type's blocks (32 values for Q8_0, 256 for the K-quants and IQ4_XS) and of Q8_1 blocks.
bool moe_fused_supported(int gu_type, int d_type, int n_embd, int n_ff) noexcept;
/// The fused pair.  False, with nothing launched, where a shape is outside the contract; the caller then runs the
/// unfused sequence exactly as before.
bool moe_fused_q8_0(const MoeFusedArgs& args, void* stream);
/// The launches the last accepted moe_fused_q8_0() call enqueued: 2, or 0 for a refused one.  For the test.
int moe_fused_last_launches();
/// y = x for two runs of 4-byte words, n0 and n1 of them, in one launch.  Pinned host memory is the card's to read
/// and write too, and a kernel's copy to or from it has none of the wait that a copy engine's has on Windows,
/// some 25 microseconds between it and the launches beside it.
void copy2(const void* x0, void* y0, int n0, const void* x1, void* y1, int n1, void* stream);
/// The DMTP tap's row copy (TODO.md R3 slice 2; RAW/ref/qwen4-upstream-2026-12-10/dmtp-tap-slice2-design.md
/// section 3): a call's `rows` rows of `width` floats copied into a tap ring, row r landing at
/// (at ? *at : pos) + r, modulo `ring`.  dst points at the target layer's slot block (k * ring * width).  The
/// destination row is read from the card when `at` is given because a decode group's launches are captured and
/// a copy node cannot carry a per-round host address.  It copies floats and computes nothing: the tap never
/// writes the trunk.
void dmtp_tap_copy(const float* src, float* dst, int width, int rows, const long long* at, int64_t pos, int ring,
                   void* stream);
/// Up to 32 vectors of n values, each times its weight into its own sum, one after the other: acc[k] += x[k] * w[k]
/// for k = 0, 1, ...  Two of them may have the same sum.
struct ScaledRows {
    const float* x[32];
    float* acc[32];
    float w[32];
};
void add_scaled(const ScaledRows& rows, int count, int n, void* stream);
/// acc[row] += b for each of the rows of n values.
void add_bias(const float* b, float* acc, int n, int rows, void* stream);

// ---- attention over a key and value cache (dense and grouped-query), and the gated delta net with one decay a head

/// For `rows` tokens of `heads` heads each: a head's RMS norm with the weights w (dim values, the same for every
/// head; null: none), then ggml's rotary embedding on its first n_rot values in the NeoX pairing: value i goes
/// with value i + n_rot / 2, and the pair turns by position * theta_scale^i, divided by freq[i] when freq is
/// given.  A head's input starts x_stride floats after the one before it; y has dim values a head.
/// The position is the token's place in the call counted from `pos`.  With `axes` (three numbers a token) it is
/// the token's position on one of three axes instead: pair i takes axis (i % sections) % 3, ggml's interleaved
/// rope_multi, which is how a picture's rows get a line and a column.
/// With `at`, the first token's position is not `pos` but what the card holds at `at` when the launch runs: a
/// launch recorded once can then be replayed for every position (attend() and store_f16_at() take it too).
void head_norm_rope(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot,
                    float theta_scale, int64_t pos, int rows, float eps, void* stream, const float* freq = nullptr,
                    const int32_t* axes = nullptr, int sections = 1, const long long* at = nullptr,
                    bool rotate = false);
/// An attention cache stored as ggml Q8_0: a row is `n` int8 codes and `n / 32` fp16 scales with
/// `n = kv_heads * dim`, row-major (`codes[row * n + blk * 32 + j]`, `scales[row * (n / 32) + blk]`).
/// A q8 read is active wherever `codes` is not null.  The value a block holds is
/// `(float)codes[..] * __half2float(scales[..])` with one scale a 32-value block.
struct Kvq8 {
    const int8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
};

/// An attention cache stored as ggml Q4_0: a row is `n / 2` packed nibble bytes and `n / 32` fp16 scales with
/// `n = kv_heads * dim`, row-major (`quants[row * (n / 2) + blk * 16 + (j & 15)]`, `scales[row * (n / 32) + blk]`).
/// Values j and j + 16 share byte j as the low and high nibbles, and a block dequantizes as
/// `(nibble - 8) * __half2float(scales[..])`.  A q4 read is active wherever `quants` is not null.
struct Kvq4 {
    const uint8_t* quants = nullptr;
    const uint16_t* scales = nullptr;
};

/// Causal attention for the tokens from position `pos`: token t attends the rows 0 to pos + t, or with `window`
/// only the last `window` of them.  q: n_head * dim a token.  kcache and vcache: fp16, kv_heads * dim a row; the
/// heads read a row's keys and values in turn, n_head / kv_heads heads each.  With `ring`, the sequence's row p
/// is cache row p % ring.  out: n_head * dim a token.  It takes `chunk` tokens a launch, which read the caches
/// once between them, and score is scratch of chunk * n_head floats for each row a launch's tokens attend
/// between them: pos + rows, or window - 1 + chunk if that is less.  A token comes out the same whatever tokens
/// the call has beside it.  Queries and keys are read four values at a time: dim is a multiple of 4, q lies at
/// a multiple of 16 bytes and kcache of 8, or it throws std::invalid_argument.
/// With `whole` the call's tokens see each other: each attends up to the call's last row, so a token can attend
/// window - 1 + rows of them.
/// With `at`, the tokens start at the position the card holds there; the launches are sized for `room` rows,
/// which must be no fewer than a launch's tokens attend between them, and score has room for them.  With `whole`
/// too the call is one launch: rows is no more than chunk.
/// score_floats: the floats score holds, when more than the above.  Heads of 64 values in groups of 4, or of 128 in
/// groups of 8, over the whole conversation then take a launch block each block of rows, a launch as many tokens as
/// score has room for those blocks' sums of at the longest the call can attend (attend_split_floats() for chunk of
/// them); the results differ from the other kernels' in the last bits.
/// With `kq8` or `vq8` (codes not null) that cache is read as Q8_0 rather than fp16: its codes/scale pointers
/// follow the same row and head index the fp16 cache would, and a block of 32 values dequantizes as
/// `(float)codes[..] * __half2float(scales[..])`.  The fp16 path is unchanged where they are left null.
/// With `kq4` or `vq4` (quants not null) that cache is read as Q4_0 instead: a 32-value block's nibble
/// dequantizes as `(nibble - 8) * __half2float(scales[..])`.  A cache is q8 or q4, never both.
/// With `sinks` (n_head floats on the card), each head's softmax has one more logit, its sink, which
/// weighs no value: it only takes weight from the rows.
void attend(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows, float* score,
            int chunk, float* out, int dim, int n_head, int kv_heads, float scale, void* stream, int window = 0,
            int ring = 0, bool whole = false, const long long* at = nullptr, int room = 0, size_t score_floats = 0,
            Kvq8 kq8 = {}, Kvq8 vq8 = {}, const float* sinks = nullptr, size_t part_floats = 0,
            Kvq4 kq4 = {}, Kvq4 vq4 = {});
/// The floats of score that attend()'s blocks of rows take for calls of up to chunk tokens attending up to max_rows
/// rows (score_floats): with that much a model's every call takes them.
size_t attend_split_floats(int chunk, int n_head, int max_rows, int dim);
/// attend() for a prompt batch: the same attention with cuBLAS products on the tensor cores, several times
/// faster on many tokens.  The products read the cache's halves where they lie, take the queries and the
/// softmax's weights rounded to halves, and sum floats.  A token's result depends on the tokens beside it, so
/// the windows of guessed tokens use attend().
/// It takes the call's tokens together and the rows they attend a block at a time: as many rows as have their
/// scores and weights, 6 bytes for each of a token's n_head heads, in the score_floats floats of `score`, which
/// must hold 2 * n_head floats.  work: rows * n_head * (dim + dim / 2 + 3) + 1 floats.  Throws
/// std::runtime_error.
/// Heads of 64 values in groups of 4 over the whole conversation take one kernel instead, which keeps the scores in
/// registers, on NVIDIA cards from Turing on; it uses neither blas, score nor work.  So do heads of 128 values in
/// groups of 8, with a window, a ring and sinks too, from Ampere on; a token's keys go in blocks of 64 counted from
/// the cache's first row, so its result is the same whatever tokens the call has beside it.  That kernel also reads a
/// q4_0 or q8_0 cache: each row dequantizes in registers as dequant_q4_kernel()/dequant_q8_kernel() would, so a
/// quantized batch of those heads skips the workspace and the products (HYPER_FATTN_Q4=0 keeps the old path).
/// With `kq8` or `vq8` (codes not null) that cache is read as Q8_0 like attend(): before each block of `m` keys
/// the product reads, its rows are dequantized into the fp16 workspace `kwork` / `vwork`, and the products then
/// read that exactly as they read an fp16 cache, so the results match attend()'s q8 read.  Each workspace holds
/// work_halves halves, `work_halves / (kv_heads * dim)` rows at most: a block of keys larger than that is split,
/// taking more products.  The fp16 path (both null) is unchanged and reads the caches where they lie.
/// `kq4` / `vq4` are read as Q4_0 the same way: each block's rows are dequantized into the same workspace.
/// `sinks` as attend()'s: the sink joins each token's sum after the last block of rows.
void attend_batch(void* blas, const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows,
                  float* score, size_t score_floats, float* work, float* out, int dim, int n_head, int kv_heads,
                  float scale, void* stream, int window = 0, int ring = 0, bool whole = false, Kvq8 kq8 = {},
                  Kvq8 vq8 = {}, uint16_t* kwork = nullptr, uint16_t* vwork = nullptr, size_t work_halves = 0,
                  const float* sinks = nullptr, Kvq4 kq4 = {}, Kvq4 vq4 = {});
/// x = cap * tanh(x / cap).
void softcap(float* x, size_t n, float cap, void* stream);
/// The first of the largest of n logits and the softmax's probability of it, summed without the logits more than
/// 20 below it.
struct Likeliest {
    int32_t token;
    float prob;
};
void likeliest(const float* logits, int n, Likeliest* out, void* stream);
/// Fused decode pick (2026-12-10): one block a row over `rows` logit rows in device memory.  Greedy
/// (temp <= 0) is the exact argmax likeliest() takes (smallest id on a tie).  Sampling draws from the
/// temperature-scaled softmax restricted by the top-p nucleus (found on the same -log2 bins as the
/// MTP draft pick, so the cut can differ from the host sampler's token-exact cumulative by one bin)
/// and the min-p logit floor, with one host uniform a row.  Writes the picked id per row and the
/// row's maximum logit (non-finite when the row holds a NaN or +inf: the caller's nonfinite arm).
/// rows is any count the caller runs: a verify window's rows, or one row a batch slot (1..8 racers).
void fused_pick_rows(const float* logits, int rows, int n, float temperature, float top_p, float min_p, int top_k,
                     const float* uniforms, int32_t* out_ids, float* out_max, void* stream);
/// The split arm of the fused pick (2026-12-10): HYPER_QWEN4_PICK_SPLIT=1 spreads each row's maximum and
/// tie scan over that row's blocks, one (value, index) partial each, and the block that draws the row's last
/// ticket merges them in id order - the larger value, and on equality the lower index, so the id is the
/// one-block pick's, ties and NaN included.  One block a row leaves a one-row window on one SM of the card;
/// the grid is sized from the card's SM count and the vocabulary, never a constant.  The histogram, the cut
/// and the draw stay in the one block, so sampler semantics do not move.  ON by default (2026-12-10 speed
/// pass: greedy identity vs the one-block kernel is the port's own claim, ties included); only `=0` runs
/// fused_pick_rows' one-block kernel.  A shape the split cannot carry (more rows than a window, a vocabulary
/// too short to slice) also keeps the one-block kernel, so the answer never depends on the arm.
/// The rule is here, not in the .cu, so `--defaults` prints the arm's own answer without a link to the kernel.
inline bool pick_split_parse(const char* value) {
    if (value == nullptr || value[0] == '\0') return true;
    return !(value[0] == '0' && value[1] == '\0');
}
bool pick_split_enabled();
/// acc[r][i] *= sigmoid(g[r][i]) for `rows` groups of n values; group r's gates start r * g_stride floats into g.
/// With one_gate a group has one gate for all its values.
void mul_sigmoid(float* acc, const float* g, int n, int rows, int g_stride, bool one_gate, void* stream,
                 bool rotate = false);
/// A causal convolution of four taps over each of `channels` channels, and its SiLU.  x and out: `channels` values
/// a token.  state: 3 past inputs a channel, oldest first, advanced here by `rows` tokens.  w: (4, channels).
/// With snap, the state as it is after some of the call's tokens is also written there, for a window of guessed
/// tokens to go back to (gdn_step too): `snaps` has a bit for each token that leaves it, and the states lie in
/// the tokens' order, `stride` floats apart.
void conv4_silu(const float* x, float* state, const float* w, float* out, int channels, int rows, void* stream,
                float* snap = nullptr, size_t stride = 0, unsigned snaps = 0);
/// The delta-rule step of every value head and its gated output, token after token: ggml's gated_delta_net op
/// with one decay a head.  qkv: a token's conv outputs, the k_heads key heads' q, their k, then the n_head value
/// heads' v, dim values each; value head h reads key head h % k_heads.  alpha and beta: n_head a token, as their
/// projections give them.  dt, a: n_head.  The state decays by exp(softplus(alpha + dt) * a) and takes
/// sigmoid(beta) of the error.  s: n_head * dim * dim, updated.  z: n_head * dim a token.
/// out = rms_norm(o) * o_norm * silu(z), n_head * dim values a token.  qkv, alpha and beta are overwritten.
void gdn_step(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s,
              const float* z, const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows,
              float norm_eps, void* stream, float* snap = nullptr, size_t stride = 0, unsigned snaps = 0);

}  // namespace hyper
