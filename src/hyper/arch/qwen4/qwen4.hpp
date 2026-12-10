// src/hyper/arch/qwen4/qwen4.hpp - Qwen4-35B-A3B (llama.cpp architecture "qwen4exp").
//
// A hybrid: 30 gated-delta-net layers and 11 full-attention layers (3, 7, ..., 39 and block 40, the MTP
// block).  Every layer routes to 256 experts (top 8) beside a gated shared expert, and every layer carries
// four hyper-connection residual streams.  The metadata is read by qwen4_layout.hpp; every number comes from
// qwen4-plan/FACTS.md, not from the 2560-wide variant the tree's inherited kernels
// were written for.
//
// Phase 3: dense prefill and decode.  The four hyper-connection streams are the unit's own read/write: the
// grouped 2048 RMSNorm with the folded 8192 gamma, the 256-rank gate, the mean over streams, and the
// 2*sigmoid inject (qwen4_hc.hpp/cu).  QSA selection (the indexer), the PLE n-gram table and the MTP
// drafter are later phases; below 2051 tokens QSA's selection is the whole causal prefix, so dense attention
// is exact there, and the draft block is turned off until phase 8.
//
// Overridden virtuals:
//   load_geometry()        reads and validates the qwen4exp metadata through read_qwen4_shape().
//   load_layer()           loads a block's tensors from FACTS.md into this unit's own Dev buffers.
//   load_drafter()         block 40's nextn tensors would be loaded by load_layer(); the draft is off.
//   check_draft_block()    block 40 must be full attention with a MoE FFN, never a GDN block.
//   begin_pass()           sizes this unit's block table (the base calls it before every load pass).
//   recurrent_floats()     the 30 GDN layers' convolution and delta state.
//   alloc_caches()         per-attention KV (q4_0 default, 6,336 B a token), GDN state, indexer pool.
//   assign_scratch()       the GDN and attention scratch, one arena (a layer is one or the other).
//   widest()               8192: the GDN convolution width.
//   streams()              4: the four hyper-connection residual streams.
//   save_layer()           a GDN layer's convolution and delta state.
//   card_row_bytes()       one row of every attention cache and its indexer cache, in the selected KV format.
//   save_card_rows()       a session's KV rows and each attention layer's raw and pooled indexer rows.
//   load_card_rows()       the same in reverse; a state saved before the indexer rows existed is refused by
//                          its row stride.
//   sees()/reads_picture_rows()/read_axes()  --images answers: a prompt's picture rows are read by read(), and
//                          their three-axis rotary positions are built once for the whole read.
//   output_norm_name()     "output_hc_norm.weight": the final norm is four streams wide, not n_embd.
//   output_norm_width()    4 * n_embd; output_rows() reads its first n_embd lanes.
//   layer_head()/layer_tail()/output_rows()  the trunk's read, write and final norm.
//   route()/moe_shared()   256 experts, top 8, softmax, renormalized, plus the gated shared expert.
//
// Block 40 (the MTP drafter) is not part of the trunk: n_layer_ is 40, and its rows, its KV cache and its MoE
// belong to this unit's own draft path.  Its weight set, its nextn tensors and the two kernels it needs beyond
// the base (qwen4_mtp.*) are this unit's.  Its attention is QSA like a trunk attention layer and now takes n rows
// at once (block_attend()); the MoE, the nextn.hc_head mixer and the logits still run a row at a time in
// draft_step().
//
// A batched guess (HYPER_QWEN4_BATCH_HEADS=1, default off) batches step()'s head rows for concurrent decode.
// --batch-mtp runs through it: draft_rows_of() feeds block 40's rows per sequence, and the GDN trunk leaves each
// step row's recurrent snapshot (rows_snaps()) for keep_step() to undo a rejected guess.  See batch_heads().
#pragma once

#include "runtime/engine.hpp"
#include "model/qwen4_layout.hpp"
#include "model/qwen4_meta.hpp"
#include "ple/qwen4_ple.hpp"
#include "attention/qwen4_qsa.hpp"
#include "attention/qsa/raw_store.hpp"
#include "attention/qsa/tier.hpp"
#include "model/qwen4_replay.hpp"
#include "model/qwen4_profile.hpp"
#include "runtime/cache_plan.hpp"
#include "runtime/ple_rows.hpp"
#include "vision/qwen4_mrope.hpp"

#include <cstdlib>
#include <stdexcept>

namespace hyper {

/// The QSA selection's host span.  dense() fills it and copies it to the card on the launch stream, and that
/// call runs inside a graph capture in the replay path: a capture may only copy from page-locked memory, so
/// the span is bound once at load to hmalloc()'d storage (Qwen4::assign_scratch) and a resize never allocates.
/// It keeps the std::vector surface the eager selector and the host KV tier already use (data/size/resize/
/// operator[]), so there is one copy of the selection for every reader, captured or eager.  A call wider than
/// the load-sized capacity is a sizing defect and is refused by name rather than reallocating under a capture.
class IdxSelSpan {
public:
    void bind(int32_t* p, size_t cap) {
        p_ = p;
        cap_ = cap;
        n_ = 0;
    }
    int32_t* data() { return p_; }
    const int32_t* data() const { return p_; }
    size_t size() const { return n_; }
    bool empty() const { return n_ == 0; }
    int32_t& operator[](size_t i) { return p_[i]; }
    const int32_t& operator[](size_t i) const { return p_[i]; }
    void resize(size_t n) {
        if (n > cap_)
            throw std::runtime_error("hyper: qwen4exp: the indexer selection span is smaller than this call's "
                                     "rows (load sizing bug)");
        n_ = n;
    }

private:
    int32_t* p_ = nullptr;
    size_t cap_ = 0;
    size_t n_ = 0;
};

/// Qwen4's own knobs.  The host parser has no per-arch flag group, so load_geometry() seeds these from
/// HYPER_QWEN4_PLE_CACHE_MB and HYPER_QWEN4_QSA_TOP; wiring a CLI flag means calling set_options() from
/// main.cpp, which is owned by another agent.  Both defaults are the unit's published constants.
struct Qwen4Options {
    size_t ple_cache_bytes = qwen4::kPleDefaultCacheBytes;  ///< PLE row cache budget (608 MiB by default)
    int qsa_top_blocks = qwen4::kQsaTopBlocks;             ///< complete blocks the mask keeps (512 by default)
    qwen4::QsaCacheFmt idx_fmt = qwen4::kQsaCacheDefault;  ///< indexer cache storage (q4_0 by default)
};

class Qwen4 final : public Engine {
public:
    /// Set the unit's knobs before load().  Unset fields keep the published defaults.
    void set_options(const Qwen4Options& o) { qopt_ = o; }
    const Qwen4Options& options() const { return qopt_; }
    /// Census-only byte figures: const, no allocation, no card.  See Engine::census_classes().
    size_t idx_raw_census_bytes() const;      ///< every attention block's raw indexer keys (or the raw store's rows)
    size_t idx_pooled_census_bytes() const;   ///< every attention block's seq_alloc pooled indexer pool
    size_t ple_mapped_census_bytes() const;   ///< the PLE shard's read-only file mapping, 0 on the positioned path
    bool idx_raw_tiered() const { return idx_tier_; }  ///< raw keys live in the host RawStore, not a VRAM slab
    ~Qwen4() override;   ///< frees the device selection workspace

    size_t card_row_bytes() const override;
    /// The indexer basis a session's saved cache is written in and must be read back in: the rotation arm's
    /// decision for this run's indexer format.  cache/conversations.hpp compares it with the file's field.
    int indexer_basis() const override { return qwen4::qsa_idx_basis(qopt_.idx_fmt); }
    /// The snapshot quantum (Engine::snapshot_quantum): 4 (the indexer's block ratio) when the lossless KV
    /// snapshot pack is armed, so a parked blob never splits a pooled block, and 1 otherwise.  Defined beside
    /// the packed row code in model/attend_store.cpp, which reads the arm once.
    size_t snapshot_quantum() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    /// This architecture reads pictures: --mmproj loads the qwen3vl_merger encoder that vision_registry.hpp
    /// names, and a prompt's picture rows are read by read() like text.  Qwen3.6's contract (qwen35.hpp:20-22)
    /// for the same kind of row set the same encoder writes.
    bool sees() const override { return true; }
    bool reads_picture_rows() const override { return true; }
    /// Every row's position on the three rotary axes, once for the whole read, from the grid the encoder
    /// reported (t on the first axis, the line on the second, the column on the third: llama.cpp's mtmd rule).
    void read_axes(int64_t pos, int n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void load_drafter() override;
    void load_dflash2();   ///< slice 2: DFlash2 sidecar plan + lane gate, no weight upload
    void check_draft_block() override;
    void begin_pass() override;
    size_t recurrent_floats() const override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 4; }
    /// A prompt read may keep a second staging slice, so the layer after the one running can be copied while it
    /// computes (stage_read_*).  The read takes the extra slice from free VRAM only; if the card has none, the
    /// ring stays one slice and the read stages exactly as it did.
    int stage_layers() const override { return 2; }
    int stage_layer(int il) const override { return il % 2; }
    /// The halves path is not exact for this arch.  A window's two halves go through the layers from two host threads
    /// at once, and the order the launches reach the stream decides when each half's gated delta state is written; the
    /// state a guess window keeps then depends on timing, and the token after it repeats a word ("one one short
    /// paragraph").  The whole path is exact and, measured on the archived prompt, not slower: the halves are off.
    /// HYPER_WINDOW_HALVES=1 forces them back for the A/B.
    bool window_halves() const override { return false; }
    /// step()'s rows leave their sequence's recurrent state after a row (step() with guesses), so a guess rejected
    /// by keep_step() is undone from the per-row snapshot. Granted only when the engine allocated the step snapshot
    /// (the same place the base class gates it), so a run without --batch-mtp answers false exactly as before.
    bool rows_snaps() const override { return step_snap_ != nullptr; }
    /// HYPER_QWEN4_BATCH_HEADS=1 (default off): report that step() may run all its rows through one layer_head()
    /// call a layer, so every projection reads its weight rows once for the whole step.  Off, the engine keeps the
    /// per-row path and every launch it makes today.  attn() selects and reads each row's own sequence, and
    /// idx_run()/seq_buf()/seq_state() map a row's buffers on the host, so the batched head is never recorded
    /// (graphs.cpp).  The conditions below are the ones that make one call safe; each is named in the body.
    bool batch_heads() const override;
    /// No shift_rows() override: Engine::shift_rows() already moves pos_ and every buffer a row, so this unit
    /// reads the shifted pos() directly.  Adding the shift a second time would run a window's second half at
    /// the wrong RoPE position, KV row and indexer row.
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    size_t extra_bytes() const override;
    void load_extra(const uint8_t* src, int64_t pos) override;

    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    /// An attention layer's recorded head is numbered by the room() it was sized for (Engine::room_key): the
    /// sparse mask's launches and the dense attention's are sized for that band, so a recording from one band
    /// must never replay in another.  A gated delta net's key is 0, as before.
    int head_key(int il, int n) const override;
    void output_rows(int first, int rows, float* h) override;
    /// The vocabulary head: at up to eight rows it takes the tiled Q8_0 launch the layer head uses, on the rows'
    /// own Q8_1 image built here; every other row count is the base's lin().
public:
    void output_lin(const Dev& w, const float* x, float* y, int n) override;
    /// The draft half of the output head.  The rows only propose a guess, so with HYPER_QWEN4_HEAD_SUBSET armed
    /// they may score the conversation's own recent rows (drafter/qwen4_mtp.hpp) instead of the whole 540 MB head.
    /// A row below kHeadSubsetMin, a head the kernel cannot take, or the flag unset is output_lin() exactly.
    void output_lin_draft(const Dev& w, const float* x, float* y, int n);
    /// The one entry the engine's output sites call: `draft` true routes to output_lin_draft(), false is the
    /// final sample and always takes the full head.  Static so the draft paths, which live in Engine::, reach a
    /// member of this unit without a downcast at every call.
    static void output_head(Engine& e, const Dev& w, const float* x, float* y, int n, bool draft);
protected:
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    /// The prompt batch's route on the card, the same rule route() runs on the host: a softmax over all 256
    /// experts, the top 8, renormalised, ties to the lower expert.  moe_card() needs this override or it refuses
    /// and every layer routes on the host even when every expert is resident in VRAM (TODO W14).
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    void block_attend(int64_t pos, int n) override;
    void draft_rows(const int32_t* tokens, int first, int n) override;
    void draft_step(int32_t token, int i) override;
    /// Queue the sampled token's PLE rows before the guessers run (Engine::prefetch_token).  The gather at layer 1
    /// then finds the pages in flight instead of paying a demand fault a page on the compute thread.
    void prefetch_token(int32_t token) override;
    /// Queue a draft guess's PLE rows (Engine::prefetch_guess).  Its row hash takes the guess window's own two
    /// predecessors, which the position ring does not hold yet; the same advisory arm as prefetch_token().
    void prefetch_guess(int32_t token, int32_t prev1, int32_t prev2) override;
    /// Queue every row of the verify window about to be fed (Engine::prefetch_window).  Row 0 is the sampled
    /// token, already queued at the sample; rows 1..t-1 follow it, each hashed with the window's own two
    /// predecessors in the order ple_apply() will hash them.  A lookup window never calls draft(), so this is
    /// the only queue it gets.  Same advisory arm as prefetch_token().
    void prefetch_window(const int32_t* tokens, int t) override;

    const char* output_norm_name() const override { return "output_hc_norm.weight"; }
    int output_norm_width() const override { return n_embd_ * 4; }
    /// The census's PLE row: the bounded row cache only, 0 when no table is open.  Never the mapping.
    size_t net_ple_cache_bytes() const override { return ple_on_ ? ple_.cache_bytes() : 0; }

private:
    using Engine::draft_rows;   ///< the base's no-argument vocabulary width beside this unit's row writer
    struct Block;
    /// The shared tail of prefetch_token() and prefetch_guess(): the arm, the head count, the row hash, the queue.
    void ple_prefetch(int32_t tok, int32_t prev1, int32_t prev2);
    /// The one row list both issue points hand the pool: `n` ids from `base_pos`, each hashed with the two
    /// predecessors ple_apply_span() will use at that position (the ring's pair, then the span's own tokens).
    /// Advisory only; false when the table refused the batch.  One builder, so the early issue and the head's
    /// issue cannot drift into different pages.
    bool ple_issue_rows(const int32_t* tokens, int64_t base_pos, int n);
    /// HYPER_QWEN4_PLE_EARLY_ISSUE=1: the same advisory issue at the top of the call, before the embed and
    /// layer 0 (Engine::ple_early_issue).  Declines and answers false when the arm is off, the ids are not a
    /// single sequence's span, or the span is wider than the block's scratch; the head's issue then runs as
    /// it always did.  `cover` is the prompt read's whole span: it is recorded, so the calls that read makes
    /// afterwards (each inside it) do not hand the pool a second batch.  A call's own decode issue never
    /// records a span: its position is its own.  Marks ple_early_issued_ so layer 0's head does not issue.
    bool ple_early_issue(const int32_t* tokens, int n, bool cover) override;
    void gdn(Block& B, int n);
    void attn(Block& B, int64_t pos, int n);
    void attn_store(Block& B, int64_t pos, int n);
    /// The same store with the call's rotary positions already built (turns()): `first` is the position the
    /// call's first row turns at, `axes` its rows' three axis values on the card, or null for text alone.
    /// When Engine::rows_of_ holds exactly this call's rows (a batched head), each row's KV row is written to
    /// that row's own sequence (seq_buf()) at that row's own position; every other call, including m = 1, uses
    /// the bound sequence and `pos` as before.
    void attn_store(Block& B, int64_t pos, int n, const int32_t* axes, int64_t first);
    /// The host KV tier's store: pack the rows into the device stage, copy them to the pinned host stage,
    /// append them to the authoritative host planes and place the rows the slab already holds.
    void kv_store_host(Block& B, int64_t pos, int n, int vrot);
    /// Copy one whole block from the host arena into its slab slot, plane by plane.  `stream` is the
    /// device stream the copies and the ring fixups queue on: null keeps the compute stream (st_),
    /// and the BasinKV gather passes its own stream so the prefetch and the fixups stay in its order.
    void kv_place_block(int ord, int block, int slot, void* stream = nullptr);
    /// The deferred-ring half of kv_place_block, split out so the BasinKV gather seam can run it
    /// after the gather. Self-gates on the ring being absent, off, or short of this layer.
    void kv_place_ring_fixups(int ord, int block, int slot, void* stream = nullptr);
    /// The gather seam's ring gate: true unless the opened append ring's live window belongs to
    /// another sequence (ring.seq(ord) < 0 || ring.seq(ord) == seq).
    bool kv_gather_ring_ok(int ord, int seq);
    /// Queues the PLE pages of a whole prompt read before its first batch: the pool faults them while the
    /// earlier batches compute, so the first token does not wait on the table.  No copy, advisory only.
    void read_ids(const int32_t* tokens, int n) override;
    /// The four-stream read: Xh from resid (n rows, stream-major), h0 the branch input, b the inject (null: none).
    /// h0_q8, when given, receives the Q8_1 image of h0 in the same launch as the gated mean, so the call this
    /// read feeds does not need a separate quantize. xh_in, when given, is the read's norm already computed and
    /// its image already in xq_ (hc_combine_norm_q8 wrote both), so the norm launch is skipped.
    void hc_mix(const float* resid, const Dev& norm, const Dev& down_inject, const Dev& up, float* b, float* h0,
                int n, void* h0_q8 = nullptr, const float* xh_in = nullptr);
    /// Names a norm that a write-back already ran into hc_xh_ and xq_, with its rows, so the read that needs
    /// it skips that launch.  Two writers: layer_tail names il + 1 for the trunk head (HYPER_QWEN4_TAIL_FUSE=0
    /// restores the pair), and block_attend's HC merge-inject write-back names n_layer_ for block 40's FFN
    /// read, which only draft_step() consumes; a batched MTP caller clears it.  Any other reader clears it.
    int hc_tail_il_ = -1, hc_tail_rows_ = 0;
    /// Q8_1 forms of xn_ for the branch and the router.
    void quant_xn(int n);
    /// A layer-head product: the tiled Q8_0 launch at a one-column decode call, else lin() unchanged.
    void lin_head(const Dev& w, const float* x, float* y, int n, const void* xq);
    /// The per-layer embedding for `n` rows from pos_: gather rows (head-slowest), key/value, the grouped
    /// norm, the gate, the conv and the add into r_ (block 1 only).
    void ple_apply(int n);
    /// The same block for n rows of ONE sequence: `seq`'s own history and position ring (seq_buf), `p0` its first
    /// position, `tok` its rows' tokens and `row0` the call's first row in r_.  ple_apply() runs this once for a
    /// call of one sequence, and once a row when a batched call's rows cross sequences, so every row hashes
    /// against its own predecessors and keeps its own conv history.
    void ple_apply_span(int n, int seq, int64_t p0, const int32_t* tok, int row0);
    /// Advisory early issue of this call's single-chunk PLE rows (decode/window sizes): issued at the
    /// call's first layer so the pages fault while layer 0 runs, instead of blocking ple_apply() at
    /// layer 1.  ahead() is advisory — gather() reaps what landed in the row cache and reads the rest
    /// itself — so a wrong predecessor here costs pages, never an answer.
    void ple_issue_ahead(int n);
    /// The cache's shape: every size a layer asks for, the recurrent state's layout and the per-block reports.
    /// Derived once (HYPER_QWEN4_FAST_BIND=1); on every bind before that arm, exactly as alloc_caches() did.
    void derive_caches();
    /// The bind: point every Block field and the PLE pair at the bound sequence's buffers, from the plan.
    void install_caches();
    /// One plan request's granted buffer into the field it names.
    void set_cache(const qwen4::CacheRequest& q, void* p);
    /// A row's rotary position on the three axes, from llama.cpp's mtmd rule (qwen4::mrope_axes).
    void turn_of(int64_t row, int32_t* thw) const;
    /// The sequence's pictures as the host rule's spans; rebuilt when images() changes the list.
    void mrope_rebuild() const;
    /// A call's positions from row `pos`: null for text alone, else the map on the card that covers the call.
    const int32_t* turns(int64_t pos, int n, int64_t* first);
    /// The position a recorded launch turns a row at (Engine::turn): the first axis.
    int64_t turn(int64_t row) const override;
    /// The id the PLE n-gram hashes at a row: a picture's row hashes as the image token the prompt stood it in
    /// for, because main's take_pictures() writes those ids below zero and a negative id hashes a row the model
    /// never saw.
    int32_t ple_id(int64_t row, int32_t tok) const;
    /// The QSA indexer for an attention layer: store the raw keys, pool the blocks that complete in this call,
    /// score every complete block and select per row.  Fills the mask used by attn() above 2048 tokens.
    /// host_selection is true when this call's attention reads the selection on the host (the KV host tier):
    /// the host copy idx_hsel_ is then the one that must be filled, and the card selector is not used.
    void idx_run(Block& B, int64_t pos, int n, bool host_selection);
    void idx_store_keys(Block& B, int64_t pos, int n);   ///< raw indexer keys for n rows: the projection and the store
    void idx_pool(Block& B, int64_t pos, int n);         ///< the pooled key of each block those rows complete
    /// Each attention layer's indexer cache, cell for cell, after the KV rows of a saved state: n raw rows, then
    /// the complete blocks whose last token is in the rows, pooled and packed.  Returns the bytes written.
    uint8_t* save_indexer_rows(int64_t first, int64_t n, uint8_t* dst) const;
    /// The reverse of save_indexer_rows(): restored from the piece [from, from + count) into rows [first, first + n).
    const uint8_t* load_indexer_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n);
    /// Block 40's input for n rows: each token's embedding and the trunk's four-stream residual through enorm /
    /// hnorm and nextn.eh_proj, chunked so the concatenation buffer stays small.  `store_only` keeps the rows'
    /// keys and values in the block's cache (the prefix a later guess attends); otherwise the caller gets the
    /// block's four-stream residual in mtp_x_.
    void mtp_input(const int32_t* tokens, int64_t base_row, int n, const float* h4, bool store_only);
    /// The DMTP tap (TODO.md R3 slice 2): one read-only device copy of this layer's post-HC-mix xn_ into the
    /// ring's target slot, queued on st_ after hc_mix wrote it and before the branch split reads it.  Called
    /// only while qwen4::dmtp_tap_enabled().  The gate is also a target list read at load, and no
    /// target_layer_ids source exists in this tree, so the list is empty: the call refuses by name once and
    /// captures nothing, and the trunk's bytes stay what they were.  The FFN twin at the second hc_mix is
    /// never tapped - the design takes the block input and refuses the other reading by name.
    void dmtp_tap(int il, int n);
    /// The DFlash2 tap (TODO.md R2 slice 2c): one read-only device copy of this layer's post-HC-mix xn_
    /// into its slot block of df2_tap_, queued on st_ after the attn hc_mix wrote it and before the
    /// branch split reads it (the DMTP tap's site, a different buffer/stride). Called only while
    /// qwen4::dflash2_enabled(). No plan is silent; an fc tap count other than kDflash2Count (or no
    /// buffer) refuses by name once and captures nothing. The slot is derived there (il == target+1).
    void dflash2_tap(int il, int n);
    /// One sequence's n-gram predecessors, kept so a decode step hashes against the real two tokens.
    struct PleSeq {
        int64_t pos = -1;      ///< the position after the last token hashed
        int32_t tok[2] = {-1, -1};  ///< the tokens at pos-2 and pos-1; below 0 means absent
    };

    /// A layer's weights beyond the Layer base, the GDN state pointers and the KV cache.
    struct Block {
        bool gdn = false;   ///< gated delta net; else full attention over the cache
        int attn_ord = -1;  ///< attention ordinal among this card's layers (block order): the host KV tier's id
        // Gated delta net: q, k, v and the output gate are one [2048, 12288] matrix, split at load into
        // its first 8192 rows (q|k|v) and its last 4096 (z).  beta|alpha are one [2048, 64] matrix split
        // the same way, beta's 32 rows first.
        Dev wqkv, wz, conv, alpha, beta, a, dt, norm, wo;
        float* past = nullptr;   ///< the convolution's: 3 * conv_dim
        float* s = nullptr;      ///< v_heads * s_dim * s_dim
        // Full attention: q is [query(256) | gate(256)] per head.
        Dev wq, wk, wv, wo_attn, q_norm, k_norm;
        // Indexer (QSA): BF16 projections and the two 128-wide norms.  idx_pool is the f16 indexer cache the
        // layout in qwen4_qsa.hpp sizes: raw keys per token, then pooled keys per complete block.
        Dev idx_q, idx_k, idx_qn, idx_kn;
        uint8_t* idx_pool = nullptr;
        size_t idx_raw_bytes = 0;
        int64_t idx_pool_rows = 0;
        // Hyper-connections: two branch ups, two down/inject matrices, two norms (phase 5).
        Dev hc_attn_up, hc_attn_down_inject, hc_attn_norm;
        Dev hc_ffn_up, hc_ffn_down_inject, hc_ffn_norm;
        // Per-layer embedding (block 1 only); the 10.73 GiB table itself is never touched here (phase 7).
        Dev ple_key, ple_value, ple_conv, ple_norm_key, ple_norm_query, ple_norm_conv;
        // Block 40's MTP tensors (phase 8).
        Dev nextn_eh_proj, nextn_enorm, nextn_hnorm, nextn_hc_up, nextn_hc_down, nextn_hc_norm;
        Dev sh_gate_inp;   ///< the shared expert's gate
        // KV cache, under the field names the engine's Block uses (q4_0 default, q8_0 and fp16 opt-in).
        uint16_t* keys = nullptr;
        uint16_t* vals = nullptr;
        int8_t* k_codes = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        uint8_t* k_quants = nullptr;
        uint16_t* k_qscales = nullptr;
        uint8_t* v_quants = nullptr;
        uint16_t* v_qscales = nullptr;
    };

    std::vector<Block> blocks_;
    /// The cache's shape: the request list a bind replays, the recurrent state's layout, and how often the shape
    /// was derived.  See runtime/cache_plan.hpp and alloc_caches().
    qwen4::CachePlan plan_;
    Qwen4Shape shape_;
    Dev output_hc_up_, output_hc_down_;   ///< the final mix's projections (output_hc_norm is out_norm_)
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float attn_scale_ = 0.f, theta_scale_ = 0.f;
    int s_dim_ = 0, k_heads_ = 0, v_heads_ = 0, d_inner_ = 0, conv_dim_ = 0;
    int n_gdn_ = 0, n_attn_ = 0;
    // The host KV tier (Options::kv_host_mib): the slab's planes per attention layer (by ordinal), the plane
    // geometry, the pinned stage and the page table's call counter.  Empty when the arm is off.
    std::vector<uint8_t*> kv_slab_[4];       ///< [plane][ordinal]: kv_slots_ blocks of plane_block bytes
    int kv_slots_ = 0;                      ///< slab blocks a layer
    int kv_planes_ = 0;                     ///< 4 for q4_0/q8_0 (kq, ks, vq, vs), 2 for fp16 (keys, vals)
    size_t kv_plane_row_[4] = {0, 0, 0, 0};  ///< bytes of one row in each plane
    void* kv_stage_host_ = nullptr;         ///< pinned, kv_stage_bytes_: where the store's D2H lands
    std::vector<kv_host::Claim> kv_claims_;  ///< the store's claim scratch
    unsigned long long kv_epoch_ = 0;       ///< the page table's call number, one a resolve
    bool gdn_fused_ = true;          ///< take the fused GDN step at few rows (HYPER_QWEN4_GDN=0 is the A/B)
    bool gdn_mma_ready_ = false;     ///< chunked GDN MMA is built and this shape/card fits it

    // Device scratch.  One arena holds the gated delta net's buffers and the attention's; a layer is one or
    // the other, so the two families may lie on top of each other (the offsets are in assign_scratch()).
    float* arena_ = nullptr;
    float *proj_ = nullptr, *qkv_ = nullptr, *z_ = nullptr, *alpha_ = nullptr, *beta_ = nullptr,
          *gated_ = nullptr, *ones_ = nullptr;
    float *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr;
    float* score_ = nullptr;
    float* sg_ = nullptr;   ///< the shared expert's gate, n values a call
    int chunk_ = 1;   ///< rows of attention one launch of attend() takes
    int64_t dense_ctx_ = 0;  ///< positions the dense attend() score buffer spans: max_context only when a run forces
                             ///< the dense path at any length; else the dense prefix, kQsaSparseAbove (2048)
    // Hyper-connection scratch: the normalized streams, the merged 260-row product, its SiLU, the up gate,
    // and the two injects (one per module).  Held for all rows.
    float *hc_xh_ = nullptr, *hc_u_ = nullptr, *hc_lo_ = nullptr, *hc_gate_ = nullptr;
    float *hc_b_attn_ = nullptr, *hc_b_ffn_ = nullptr;
    /// S9 (HYPER_QWEN4_HC_MERGE_INJECT): the read hc_mix() ran last left its raw inject gate rows in hc_u_
    /// (u[t*hc_raw_stride_ + hc_lr + s]), so the write-back may form b from them instead of reading hc_b_*.
    /// Only the reads whose down product lands in hc_u_ leave it; the two fused reads fold that product into
    /// their own blocks, clear this, and the write-back keeps the stored b.  hc_mix() resets it every call, so a
    /// stale flag can only cost the fusion, never a wrong row: the sites also require the same row count.
    bool hc_raw_ok_ = false;
    int hc_raw_rows_ = 0;
    int hc_raw_stride_ = 0;

    // The PLE block (block 1).  The table itself is never here: ple_ streams 16 rows a token from the shard.
    /// The most rows the fused hyper-connection read takes.  Above it the two products are GEMMs over a prompt
    /// batch and the card's tiles win; at or below it they are GEMVs and one kernel beats five calls.
    static constexpr int kHcFusedRows = 8;
    static constexpr int kPleChunk = qwen4::kPleChunkRows;  ///< rows the block's scratch holds at once
    static constexpr int kPleTaps = 4;      ///< ple.conv_kernel
    qwen4::PleTable ple_;
    bool ple_on_ = false;
    bool ple_batch_ = true;   ///< the block runs a chunk a launch; HYPER_QWEN4_PLE_BATCH=0 is the per-token A/B arm
    /// True while this call's rows are already in the one ahead() batch: the early issue set it, layer 0's
    /// head consumes it instead of issuing a second batch (a second ahead() reaps the first, which waits).
    bool ple_early_issued_ = false;
    /// The sequence and positions the prompt read's batch covers, [pos, end); a call of that sequence inside
    /// it is already issued.  Only Engine::read() records one: it issues the whole span and then makes its
    /// calls one by one, so a call must not re-issue the batch it is part of.  A decode call records nothing
    /// (a window that keeps fewer rows than it fed would otherwise leave a span that no longer fits).  The
    /// sequence is compared because two requests' prompts both start near 0.  Advisory only.
    int ple_early_seq_ = -1;
    int64_t ple_early_pos_ = -1, ple_early_end_ = -1;
    int ple_dim_ = 0;      ///< values in one n-gram row (the tensor's ne0)
    int ple_in_ = 0;       ///< the projection's input width: n_head * ple_dim_
    float* ple_emb_ = nullptr;    ///< 2 * kPleChunk * ple_in_: the gathered rows, one slot a chunk so the next
                                  ///< chunk's upload is issued beside the current chunk's kernels
    float* ple_pin_[2] = {nullptr, nullptr};  ///< kPleChunk * ple_in_ pinned, one staging slot a chunk
    float* ple_value_ = nullptr;  ///< kPleChunk * n_embd_
    int ple_hist_rows_ = 0;       ///< (taps - 1) * dilation
    float* ple_hist_ = nullptr;   ///< the conv's history, ple_hist_rows_ * hc * n_embd_
    float* ple_normbuf_ = nullptr;  ///< (hist_rows + kPleChunk) rows of hc * n_embd_
    // The PLE history by position: a guess is verified, so a window that keeps n of its t tokens must leave the
    // history as a run without guesses would.  A ring of the last kPleRingRows positions gives the conv its
    // history and the hash its two predecessors from the positions actually kept, not from the last call.
    static constexpr int kPleRingRows = 32;   ///< > hist_rows + a window, a power of two for the modulo
    float* ple_ring_ = nullptr;   ///< kPleRingRows * hc * n_embd, the bound sequence's rows by position
    struct PleRing {
        std::vector<float> rows;    ///< kPleRingRows * hc * n_embd, this sequence's saved rows
        std::vector<int64_t> tag;   ///< the absolute position in each slot, -1 empty
        std::vector<int32_t> tok;   ///< the token at that position, -1 unknown
    };
    std::vector<PleRing> ple_ring_seq_;   ///< one ring a sequence
    int ple_ring_owner_ = -1;             ///< the bound sequence whose ring is on the card
    float *ple_key_ = nullptr, *ple_keyn_ = nullptr, *ple_qn_ = nullptr, *ple_gated_ = nullptr,
          *ple_conv_ = nullptr;
    std::vector<PleSeq> ple_seq_;   ///< a sequence's predecessors, by bound index
    std::vector<std::vector<float>> ple_hist_host_;  ///< a copy a sequence switch restores
    int ple_hist_owner_ = -1;       ///< the bound sequence whose history is on the card
    // The "PLE io" window: the reader's counters at the last printed line and the tokens since it.  The window
    // closes where the bytes are taken, so hits, misses, page_reads, bytes and B/token all describe that span.
    qwen4::PleTable::Stats ple_io_before_;
    uint64_t ple_tokens_ = 0;

    // The rotary positions of a read's rows, three axis values each: built once for the whole read (read_axes())
    // and pointed into by every call and every layer.  Text alone builds nothing and uploads nothing.
    int sections_ = 32;            ///< 11+11+10+0: the sum ggml's IMROPE takes, not the first section
    int32_t* axes_ = nullptr;      ///< read_rows_ * 3 int32 on the card
    size_t axes_rows_ = 0;         ///< the rows axes_ was sized for
    std::vector<int32_t> h_axes_;  ///< the same rows on the host, filled once a read
    int64_t axes_pos_ = -1;        ///< the call axes_ holds: its first row, its rows, the list it was made for
    int axes_n_ = 0;
    uint64_t axes_set_ = 0;
    int64_t axes_read_pos_ = -1;   ///< the read-wide map in axes_: its first row
    int axes_read_n_ = 0;          ///< its rows; 0: none
    uint64_t axes_read_set_ = 0;   ///< the pictures it was made for (images_set_)
    mutable std::vector<qwen4::MropeSpan> mrope_im_;  ///< images_ as the host rule's spans
    mutable uint64_t mrope_set_ = ~0ull;              ///< the images_set_ mrope_im_ was built for

    // The profile's read snapshot: the engine's counters at the read's first layer, so the last layer can hand
    // the whole read's delta in.  Written only while the profile is armed.
    int64_t prof_cached0_ = 0, prof_staged0_ = 0;
    size_t prof_moved0_ = 0;
    double prof_route0_ = 0.0, prof_cpums0_ = 0.0;

    Qwen4Options qopt_;   ///< the unit's own knobs (PLE cache budget, QSA top-block override)

    // The QSA indexer (10 trunk attention layers).  0: off, 1: on, mask above 2048 (the task's rule),
    // 2: force the mask at any length (the short-context equivalence A/B).
    int qsa_mode_ = 1;
    float *idx_kraw_ = nullptr, *idx_qraw_ = nullptr, *idx_q_ = nullptr, *idx_score_ = nullptr;
    int32_t *idx_sel_ = nullptr, *idx_tail_ = nullptr;
    /// The split sparse-attention scratch (attend_flash_q4_split_scratch), grown on demand outside a capture.
    void* flash_scratch_ = nullptr;
    size_t flash_scratch_bytes_ = 0;
    int64_t idx_score_rows_ = 0;    ///< rows the score buffer holds at once
    std::vector<float> idx_hscore_;     ///< one group's scores, on the host selector path
    /// The selection the mask reads: page-locked, bound once at load (IdxSelSpan).  dense()'s fill and its
    /// two copies are capture-legal because of the lock; the eager selector and the host KV tier read the
    /// same span.
    int32_t* idx_hsel_pin_ = nullptr;   ///< the pinned backing of idx_hsel_: rows_ x kQsaTopBlocks
    int32_t* idx_htail_pin_ = nullptr;  ///< the pinned backing of idx_htail_: rows_ x 2
    IdxSelSpan idx_hsel_;               ///< rows x kQsaTopBlocks, -1 unused
    IdxSelSpan idx_htail_;              ///< rows x 2
    // P1: the selection stays on the card.  qsa_select_device writes a QsaSelection a row into idx_dsel_, then
    // two strided copies pack its block ids and its tail into the same idx_sel_/idx_tail_ the mask reads.
    // HYPER_QWEN4_QSA_SELECT=0 keeps the host selector as the control arm.
    qwen4::QsaSelectWorkspace idx_ws_;
    uint8_t* idx_dsel_ = nullptr;       ///< rows_ QsaSelection results, from fbuf()
    bool idx_host_select_ = false;      ///< the host selector was asked for, or the workspace would not init
    // HYPER_QWEN4_IDX_TIER=1: the per-token raw indexer keys live in the three-tier host store instead of a
    // VRAM slab, while the pooled block keys stay in VRAM where the score kernel reads them every token.
    // A raw key is written once and read once, at pooling, so the store's ring covers it and nothing on the
    // score path ever reads a raw key.  Off by default: every byte and every call is exactly what it was.
    bool idx_tier_ = false;
    qwen4::RawStore idx_raw_store_;       ///< the raw tier's ring, host arena and cold spill
    qwen4::IdxPlan idx_tier_plan_;        ///< the split the store was sized from, for the alloc line
    uint8_t* idx_tier_stage_ = nullptr;   ///< device scratch: raw rows in, pooled rows out
    size_t idx_tier_stage_bytes_ = 0;
    std::vector<uint8_t> idx_tier_host_;  ///< the D2H stage an append copies from

    // Block 40, the MTP drafter.  It is a QSA layer like the trunk's, over its own KV and indexer pool
    // (qwen4_qsa.hpp: qsa_selection_runs and mtp_qsa_enabled).  mtp_h_ keeps the trunk's pre-final-mixer
    // four-stream residual of the last output_rows() call, one row a token, because the block conditions on that
    // and not on the final mixer's 2048 wide output.
    static constexpr int kMtpChunk = 16;   ///< rows the input projection's scratch holds at once
    float* mtp_hr_ = nullptr;     ///< kMtpChunk * n_embd pinned: the drafter's own input copy, never h_r_
    float* mtp_h_ = nullptr;      ///< rows_ * hc * n_embd, the last call's trunk residual
    float* mtp_own_ = nullptr;    ///< hc * n_embd, the block's own four-stream state for guess 2 and on
    float* mtp_cur_ = nullptr;    ///< kMtpChunk * n_embd, the call's token embeddings
    float* mtp_en_ = nullptr;     ///< kMtpChunk * n_embd, enorm(embedding)
    float* mtp_hn_ = nullptr;     ///< kMtpChunk * hc * n_embd, hnorm per stream
    float* mtp_cat_ = nullptr;    ///< kMtpChunk * hc * 2 * n_embd, [en | hn[s]] per row
    float* mtp_x_ = nullptr;      ///< kMtpChunk * hc * n_embd, eh_proj's four streams
    int mtp_rows_ = 0;            ///< the rows mtp_h_ holds for the last output_rows() call
    bool mtp_dense_ = false;      ///< true while block 40 runs: its attention is QSA above 2048 (mtp_qsa.hpp's
                                  ///< control keeps it dense), and no other layer sees this flag
    // DMTP (TODO.md R3, slice 2): the tap ring, upstream's kTapRows x N targets x n_embd fp32 a lane
    // (qwen4-upstream/dmtp-tap-slice2-design.md section 2).  N = len(target_layer_ids)
    // is read from the drafter's own config.json, and this tree carries no such source, so nothing is
    // allocated here: dmtp_tap_ stays null, dmtp_targets_ 0 and the slot map empty, and the arm refuses by
    // name at its first tap.  The ring lands with that config source, from fbuf() beside mtp_h_, sized
    // exactly kDmtpRows * dmtp_targets_ * n_embd_ * sizeof(float) (2048 x N x 2048 x 4 = 128 MiB at N=8,
    // 80 MiB at N=5) and freed with the rest when the arm is off.  Never a hardcoded layer list: N and the
    // slot map are the config's, not this file's.
    static constexpr int kDmtpRows = 2048;   ///< upstream's kTapRows: the rolling tap window, never the context
    float* dmtp_tap_ = nullptr;   ///< kDmtpRows * N * n_embd, one slot block a target; null until a list is read
    int dmtp_targets_ = 0;        ///< N, len(target_layer_ids); 0 = no list, so the arm is inert
    int dmtp_rows_ = 0;           ///< rows the ring holds; 0 = none captured
    std::vector<int> dmtp_slot_;  ///< dmtp_slot_[il] = the fc column k of target layer il, -1 for every other layer
    Dflash2Plan df2_plan_;        ///< slice 2: validated sidecar plan (81 tensors); empty until armed + a
                                  ///< sidecar path, and no DFlash2 weight is uploaded in slice 2
    float* df2_tap_ = nullptr;    ///< slice 2c: rows_ x 5 x n_embd_ slot-major tap buffer ([slot][row][2048]);
                                  ///< null unless armed + a validated plan whose fc tap count is 5
    int df2_rows_ = 0;            ///< rows df2_tap_ was sized for (rows_ at assign_scratch time); 0 = none
};

// The DMTP tap's arm (TODO.md R3 slice 2).  session.hpp reads the same exact word "1" for its own seam,
// and this unit reads it here because the tap site lives in model/, which cannot see the cli: one rule, two
// readers, both exact-1 so they cannot drift.  Unset, empty and every other word leave the tap off, and the
// site then pays one cached bool a layer and nothing else.
namespace qwen4 {
inline bool dmtp_tap_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
inline bool dmtp_tap_enabled() {
    static const bool on = dmtp_tap_armed(std::getenv("HYPER_QWEN4_DMTP"));
    return on;
}
}  // namespace qwen4

// The one-call head's arm.  Read once, so an unset environment costs one bool test and changes nothing.
// HYPER_QWEN4_BATCH_HEADS=1 is the arm; anything else, unset included, is the per-row path.
inline bool batch_heads_armed(const char* v) {
    // Owner order 2026-12-10: the one-call head is the default; HYPER_QWEN4_BATCH_HEADS=0 keeps the per-row path.
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}
// Each refused condition would let the one call read or write a place that belongs to one sequence:
// - HYPER_QWEN4_QSA=2: mode 1 leaves the dense attention path below 2048, and that path reads the bound
//   sequence's cache for every row; the per-row sparse route (mode 2 forces it at any length) is exact.
// - an indexer pool: attn() refuses a pool-less attention layer for the host tier for the same reason.
// - a PLE table is allowed (2026-12-10): ple_apply() hashes each row from that row's own sequence's position ring
//   and that row's own previous tokens, addressed through seq_buf(), so a call's rows may cross sequences.  The
//   conv and the ring stay one launch a row at layer 1 (ple_apply_span), the same single-row call the per-row
//   path makes; every layer above it takes all the rows in one call.
// - no active decode profile window: its stages describe one call, so the arm keeps that report's per-row path.
// --batch-mtp is allowed: block_attend() binds each draft row's own sequence, and step() leaves every row's own
//   recurrent snapshot (Row::snap), so a batched guess writes and reads only its own sequence.  step()'s guess
//   gate no longer asks about this arm (2026-12-09, runtime/engine/guesses_gate.hpp): with the arm off it takes
//   the per-row head, one call a row, which is slower but exact.  This arm is now only the fast path.
// The host KV tier is allowed: attn() selects each row on its own sequence, resolves its claims on that
// sequence's row table at that row's position, and reads the row's slab through it, so a row never touches
// the bound sequence's table.  m = 1 is exact: one row, its own sequence, no crossing.
inline bool Qwen4::batch_heads() const {
    static const bool arm = batch_heads_armed(std::getenv("HYPER_QWEN4_BATCH_HEADS"));
    if (!arm || qsa_mode_ != 2) return false;
    if (qwen4::Profile::get().decode_armed()) return false;
    for (const Block& b : blocks_)
        if (!b.gdn && b.idx_pool != nullptr) return true;
    return false;
}

// The raw indexer bytes: the per-layer raw array the VRAM slab holds, or, under HYPER_QWEN4_IDX_TIER,
// the rows the host RawStore still holds across its three tiers at the indexer's key width.
inline size_t Qwen4::idx_raw_census_bytes() const {
    size_t bytes = 0;
    for (const Block& b : blocks_) bytes += b.idx_raw_bytes;
    if (idx_tier_) {
        const qwen4::RawStats st = idx_raw_store_.stats();
        const size_t key = (size_t) qwen4::qsa_key_bytes(qwen4::kQsaDim, qopt_.idx_fmt);
        bytes += (size_t) (st.ring_rows + st.ram_rows + st.nvme_rows) * key;
    }
    return bytes;
}

// The pooled indexer bytes: each block's idx_pool allocation is the layout's n_blocks keys, and
// idx_pool_rows is that count plus one spare row, so (idx_pool_rows - 1) keys is the allocation.
inline size_t Qwen4::idx_pooled_census_bytes() const {
    const size_t key = (size_t) qwen4::qsa_key_bytes(qwen4::kQsaDim, qopt_.idx_fmt);
    size_t bytes = 0;
    for (const Block& b : blocks_) {
        if (b.gdn || b.idx_pool == nullptr || b.idx_pool_rows < 1) continue;
        bytes += (size_t) (b.idx_pool_rows - 1) * key;
    }
    return bytes;
}

// The PLE shard mapping's extent: rows * stride, never the private row cache.  The positioned path
// (HYPER_PLE_MMAP=0) has no mapping and reports 0.
inline size_t Qwen4::ple_mapped_census_bytes() const {
    if (!ple_on_ || !ple_.is_mapped()) return 0;
    const qwen4::PleTableMeta& m = ple_.meta();
    return (size_t) m.rows * (size_t) m.stride();
}

}  // namespace hyper
