// src/hyper/arch/qwen4/runtime/multi/seq_state.hpp - the per-sequence state table for concurrent runners.
//
// ARCH.md names three pieces of state as the concurrency blocker ("true 2-3 runner concurrency needs
// per-sequence state before batch_heads() may open"); the engine has since made parts of them per-sequence
// (seq_alloc buffers replayed by a bind, state_ parked per sequence), and this table is their one host shape:
//   - the GDN recurrent state and its short-conv history (model/qwen4.cpp: recurrent_floats(), and the
//     per-layer spans CachePlan carries: past = 3 * conv_dim floats, s = v_heads * s_dim * s_dim floats),
//   - the PLE position ring and its newest-rows history (qwen4.hpp: kPleRingRows rows, ple_hist_rows_
//     rows, each row hc * n_embd floats, addressed by slot = position % kPleRingRows).
// This table is the host-side shape of that state, one row a sequence: the pointers a caller owns, the
// exact byte size of each piece, the PLE ring cursor, a ready flag and a generation counter. It allocates
// nothing and touches no card. The swap API publishes and rebinds pointers exactly as Engine::park_bound()
// / take_bound() do today; a caller that needs bytes moved copies them itself, on its own stream, using
// the sizes in the row. Not wired into the engine yet: HYPER_QWEN4_SEQ_STATE (default off) is the arm the
// wiring will read, and the table's own laws hold whether or not the arm is set.
//
// Shapes (MODEL.md sections 2, 8 and 10; model/loader.cpp):
//   GDN state   32 value heads x 128 x 128 floats a layer, 30 layers   = 62,914,560 B a sequence
//   conv history 3 taps (kernel 4 less the current row) over the 8192-wide q|k|v, 30 layers
//                                                                     =  2,949,120 B a sequence
//   PLE history 9 rows ((4-1) taps x ngram 3) x 8192 floats           =    294,912 B a sequence
//   PLE ring    32 rows x 8192 floats                                  =  1,048,576 B a sequence
//   fixed total, independent of context                                = 67,207,168 B a sequence
// The recurrent state is ONE allocation a sequence in the engine (state_, with each layer's past|s span
// interleaved at CachePlan offsets), so the row carries one recurrent base pointer and the two sub-sizes
// inside it. A separate conv pointer would name 30 scattered spans as if they were one buffer.
//
// Sizing at a run context adds the context-sized terms q4_0 by default: attention KV 576 B a token a
// attention layer and the indexer cache 90 B a token a layer (72 raw + 18 pooled), over 11 attention
// blocks (6336 and 990 B a token over all 11). Those terms are reported separately from the
// fixed state, because only they grow with context; the fixed state is the same at 131072 and 262144.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace hyper::qwen4 {

// ---------------------------------------------------------------------------------------------- shape
inline constexpr int kSeqStateMaxSeqs = 8;        ///< table capacity: the ladder runs 1-4 on an 8 GB card and up
                                                  ///< to 8 on a card with the VRAM to hold them; the budget, not this
                                                  ///< constant, decides admission, and a ninth is refused by name
inline constexpr int kSeqStateGdnLayers = 30;     ///< recurrent (GDN) blocks of the 40 trunk blocks
inline constexpr int kSeqStateAttnLayers = 11;    ///< full-attention blocks, block 40 among them
inline constexpr int kSeqStateVHeads = 32;        ///< GDN value heads (ssm.time_step_rank)
inline constexpr int kSeqStateHeadDim = 128;      ///< GDN head width (ssm.state_size)
inline constexpr int kSeqStateConvDim = 8192;     ///< q 2048 + k 2048 + v 4096, the convolution width
inline constexpr int kSeqStateConvHistTaps = 3;   ///< kernel 4 less the current row: the history the state keeps
inline constexpr int kSeqStateHc = 4;             ///< hyper-connection streams
inline constexpr int kSeqStateHidden = 2048;      ///< hidden width (n_embd)
inline constexpr int kSeqStatePleHistRows = 9;    ///< (ple taps 4 - 1) x ngram 3, model/loader.cpp
inline constexpr int kSeqStatePleRingRows = 32;   ///< qwen4.hpp: kPleRingRows
inline constexpr size_t kSeqStateKvBytesPerTokenPerLayer = 576;    ///< q4_0: K and V, 512 values a head-row
inline constexpr size_t kSeqStateIdxBytesPerTokenPerLayer = 90;    ///< q4_0 indexer: 72 raw + 18 pooled

/// HYPER_QWEN4_SEQ_STATE: "1" arms the per-sequence table, everything else (unset included) is off, so a
/// run that never names it keeps today's one bound sequence exactly. Pure, so a test pins the rule.
inline bool seq_state_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
/// The arm as this process read it (read once).
bool seq_state_on();

// ---------------------------------------------------------------------------------------------- sizing
/// The exact bytes one table of `n_seq` sequences at run `context` needs. The fixed terms do not depend
/// on context; only kv_bytes and indexer_bytes do. An invalid count or context (<= 0) sizes to zero.
struct SeqStateSizes {
    int n_seq = 0;
    int64_t context = 0;
    size_t gdn_state_bytes = 0;    ///< per sequence: 30 x 32 x 128 x 128 floats
    size_t gdn_conv_bytes = 0;     ///< per sequence: 30 x 3 x 8192 floats
    size_t ple_hist_bytes = 0;     ///< per sequence: 9 x 8192 floats
    size_t ple_ring_bytes = 0;     ///< per sequence: 32 x 8192 floats
    size_t fixed_state_bytes = 0;  ///< per sequence: the four terms above
    size_t kv_bytes = 0;           ///< per sequence at context: q4_0 attention KV
    size_t indexer_bytes = 0;      ///< per sequence at context: q4_0 indexer cache
    size_t per_sequence_bytes = 0; ///< fixed + kv + indexer, one sequence
    size_t total_bytes = 0;        ///< per_sequence_bytes x n_seq
};

SeqStateSizes seq_state_sizes(int n_seq, int64_t context);

/// Empty when (n_seq, context) is admitted under budget_bytes (0 = no budget supplied, count cap only);
/// otherwise the named refusal, with the numbers. Pure: prints nothing.
std::string seq_state_admission_refusal(int n_seq, int64_t context, uint64_t budget_bytes);
bool seq_state_admitted(int n_seq, int64_t context, uint64_t budget_bytes);

// ------------------------------------------------------------------------------------------------- rows
/// The bound pointers a caller swaps out of and back into a row. recurrent is the sequence's state_
/// base (each layer's conv past and delta state at CachePlan offsets inside it).
struct SeqStatePointers {
    void* recurrent = nullptr;
    void* ple_ring = nullptr;
    void* ple_hist = nullptr;
    uint64_t ple_ring_cursor = 0;  ///< ple_pos % kSeqStatePleRingRows
    int64_t ple_pos = -1;          ///< absolute position after the last PLE row written; -1: none yet
};

/// One sequence. Sizes are fixed at construction from the shape above; generation starts at 0, rises on
/// every admit and swap_out, and a caller presenting an older generation is refused, never handed the row.
struct SeqStateRow {
    int index = -1;
    void* recurrent = nullptr;
    void* ple_ring = nullptr;
    void* ple_hist = nullptr;
    size_t recurrent_bytes = 0;    ///< gdn_state_bytes + gdn_conv_bytes, inside the one base allocation
    size_t gdn_state_bytes = 0;
    size_t gdn_conv_bytes = 0;
    size_t ple_hist_bytes = 0;
    size_t ple_ring_bytes = 0;
    uint64_t ple_ring_cursor = 0;
    int64_t ple_pos = -1;
    bool ready = false;
    uint64_t generation = 0;
};

/// At most kSeqStateMaxSeqs rows. Refusals fill `err` and print one line to stderr: never silent.
class SeqStateTable {
public:
    SeqStateTable();

    int capacity() const { return kSeqStateMaxSeqs; }
    int admitted() const;  ///< rows currently ready
    const SeqStateRow* row(int index) const;

    /// Admit sequence `index` (0..3) with its pointers. A fifth sequence, a null pointer or a cursor
    /// that disagrees with ple_pos is refused by name and changes nothing.
    bool admit(int index, const SeqStatePointers& p, std::string& err);
    /// The count/context/budget check (seq_state_admission_refusal) for a caller about to admit
    /// n_seq rows: prints the refusal on failure, admits nothing by itself.
    bool admit_count(int n_seq, int64_t context, uint64_t budget_bytes, std::string& err);

    /// Publish the bound pointers into the row (the park half). expected_generation must be the row's
    /// current generation; on success the generation rises and generation_out carries the new value,
    /// which is the only token a later swap_in may present.
    bool swap_out(int index, uint64_t expected_generation, const SeqStatePointers& bound,
                  uint64_t& generation_out, std::string& err);
    /// Rebind the row's pointers into bound_out (the take half). A stale generation or a row that is
    /// not ready is refused by name and bound_out is left untouched.
    bool swap_in(int index, uint64_t expected_generation, SeqStatePointers& bound_out, std::string& err) const;

    /// Record that the sequence's next PLE row lands at absolute position `pos`: ple_pos = pos and the
    /// ring cursor = pos % kSeqStatePleRingRows. Generation-checked like the swaps.
    bool advance_ple_ring(int index, uint64_t expected_generation, int64_t pos, std::string& err);

    /// Forget the row's pointers and readiness, and rise its generation so any token a caller holds
    /// for it is stale at once.
    void invalidate(int index);

private:
    SeqStateRow rows_[kSeqStateMaxSeqs];
};

}  // namespace hyper::qwen4
