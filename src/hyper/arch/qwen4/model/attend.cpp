// src/hyper/arch/qwen4/model/attend.cpp - Qwen4-35B-A3B: the attention layer.
//
// The rotary position rules, the PLE row id, the full attention block and its dense and sparse
// launches, and the QSA indexer's store, pool and selection.  Split out of model/qwen4.cpp with every
// body verbatim (owner order 2026-12-09).

#include "qwen4.hpp"

#include "model/geometry.hpp"
#include "kernels/gdn/gdn_mma.hpp"
#include "gdn/qwen4_gdn.hpp"
#include "hyper_connections/qwen4_hc.hpp"
#include "hyper_connections/qwen4_hc2.hpp"
#include "qwen4_math.hpp"
#include "qwen4_meta.hpp"
#include "drafter/qwen4_mtp.hpp"
#include "experts/qwen4_shexp.hpp"
#include "ple/qwen4_ple.hpp"
#include "ple/qwen4_ple_block.hpp"
#include "cache/kv_host/gather.hpp"  // basinkv_gather_armed() (hyper::kv_host)
#include "attention/qwen4_attend_mask.hpp"
#include "attention/qwen4_attend_flash.hpp"
#include "attention/qwen4_qsa.hpp"
#include "cache/kv_host/append_ring.hpp"
#include "cache/kv_host/gather.hpp"
#include "cache/kv_host/prefetch.hpp"
#include "qwen4_profile.hpp"

#include "runtime/runtime.hpp"
#include "runtime/ple_rows.hpp"
#include "platform/cpu_relax.hpp"
#include "platform/device.hpp"
#include "platform/gpu_tier.hpp"
#include "kernels/misc/kernels.hpp"
#include "kernels/native/native_mmvq.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace hyper {

namespace {

using qwen4::Profile;
using qwen4::Stage;

// The attention's scores, as the scratch buffer sizes them: the score buffer is chunk_ rows wide, and
// a launch asks dense_row_chunk() how many of those rows it needs for this call's positions.
constexpr size_t kScoreFloats = size_t(16) << 20;

// One arena.  A layer is a gated delta net or an attention block, never both, so the attention's buffers lie
// over the delta net's; each family's own buffers within the arena do not overlap.
// The indexer's score buffer: 16 MiB of floats, independent of the context, because the group size is derived
// from each call's own block count and group * blocks never exceeds this.  File-local so no header changes.
static constexpr int64_t kIdxScoreCap = 4ll << 20;

// HYPER_QWEN4_SEL_ASYNC=1: the QSA selection the host tier reads comes down a mapped pinned block and the host
// polls the event that follows it with a bound, instead of blocking the driver on the stream.  The selection is
// small (a decode row is 2 KiB of block ids), so the block is sized once for the widest batched window and a
// larger call keeps today's copy.  The event is the doorbell: it is answered only after the copy engine has
// written this block, so a row is never read before the card has published it.  Structure from
// runtime/doorbell.hpp, with the copy engine as the publisher because this file may carry no device kernel.
constexpr int kSelRows = 16;                          // the widest batched head a decode step publishes rows for
constexpr size_t kSelScoreFloats = size_t(1) << 20;   // 4 MiB of scores: a decode row's window fits, a chunk does not
constexpr unsigned kSelSpinBound = 1u << 16;          // the router doorbell's own host budget

// HYPER_QWEN4_BASINKV_GATHER (K1, engine TODO R5): one line a run naming why an armed gather kept
// today's per-block host copies.  The reason is a literal, so the pointer is the identity and no
// string compare runs on the attention path.
void basin_gather_fallback(const char* why) {
    static const char* said = nullptr;
    if (said == why) return;
    said = why;
    std::fprintf(stderr, "hyper: qwen4exp: BasinKV gather: %s; today's per-block host copies this run\n",
                 why);
}

// K1 slice 3 (HYPER_QWEN4_BASINKV_GATHER=1, off by default): the gather's own non-blocking stream and the
// two event pairs the one-step-ahead pipeline needs.  It is one lane an engine: created on the first armed
// call, cached for the run, never a token.  ev_pre says "the compute stream has enqueued everything that
// may still touch the slots this gather is about to overwrite"; ev_gather says "this chunk's rows are in
// the slab".  Two of each, because chunk N's read waits ev_gather while chunk N+1 records into the other.
// A lane that cannot be created is remembered as failed and the gather issues in-call, exactly as slice 2
// left it: an armed run never gains a synchronisation it did not have, and never loses a chunk.
struct BasinGatherLane {
    const void* owner = nullptr;
    cudaStream_t st = nullptr;
    cudaEvent_t ev_pre[2] = {nullptr, nullptr};
    cudaEvent_t ev_gather[2] = {nullptr, nullptr};
    bool ok = false;
};

std::vector<BasinGatherLane>& basin_gather_lanes() {
    static std::vector<BasinGatherLane> lanes;
    return lanes;
}

// The engine's lane, or one opened now.  Open failure is one named line and a lane that stays failed for
// the life of the engine, so the armed path falls back to the in-call issue and never retries a token.
BasinGatherLane* basin_gather_lane(const void* owner) {
    for (BasinGatherLane& l : basin_gather_lanes())
        if (l.owner == owner) return &l;
    basin_gather_lanes().emplace_back();
    BasinGatherLane& l = basin_gather_lanes().back();
    l.owner = owner;
    cudaError_t err = cudaStreamCreateWithFlags(&l.st, cudaStreamNonBlocking);
    for (int i = 0; err == cudaSuccess && i < 2; ++i)
        err = cudaEventCreateWithFlags(&l.ev_pre[i], cudaEventDisableTiming);
    for (int i = 0; err == cudaSuccess && i < 2; ++i)
        err = cudaEventCreateWithFlags(&l.ev_gather[i], cudaEventDisableTiming);
    l.ok = err == cudaSuccess;
    if (!l.ok) {
        // A refused creation is a fallback, not a device fault: clear the sticky error, drop whatever did
        // open, and say once why the gather stays in-call.
        (void) cudaGetLastError();
        for (int i = 0; i < 2; ++i) {
            if (l.ev_gather[i] != nullptr) (void) cudaEventDestroy(l.ev_gather[i]), l.ev_gather[i] = nullptr;
            if (l.ev_pre[i] != nullptr) (void) cudaEventDestroy(l.ev_pre[i]), l.ev_pre[i] = nullptr;
        }
        if (l.st != nullptr) (void) cudaStreamDestroy(l.st), l.st = nullptr;
        std::fprintf(stderr,
                     "hyper: qwen4exp: BasinKV gather: the gather stream or its events did not open (%s); "
                     "the gather issues in-call this run\n", cudaGetErrorString(err));
    } else {
        std::fprintf(stderr,
                     "hyper: qwen4exp: BasinKV gather: one chunk ahead on its own stream "
                     "(HYPER_QWEN4_BASINKV_GATHER=1)\n");
    }
    return &l;
}


struct SelDoorbell {
    bool ok = false;
    int rows = 0;
    size_t score_floats = 0;
    int32_t* h_sel = nullptr;
    int32_t* d_sel = nullptr;
    int32_t* h_tail = nullptr;
    int32_t* d_tail = nullptr;
    float* h_score = nullptr;
    float* d_score = nullptr;
    cudaEvent_t ev = nullptr;
};

bool sel_alloc(void** h, void** d, size_t bytes) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess) {
        cudaFreeHost(*h);
        *h = nullptr;
        *d = nullptr;
        return false;
    }
    std::memset(*h, 0, bytes);
    return true;
}

SelDoorbell& sel_doorbell() {
    // One block a thread: a window's halves may run two callers at once, and each must own the rows it polls.
    static thread_local SelDoorbell s = [] {
        SelDoorbell b;
        int can_map = 0;
        if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0) != cudaSuccess || !can_map) return b;
        b.rows = kSelRows;
        b.score_floats = kSelScoreFloats;
        const size_t sel = (size_t) b.rows * (size_t) qwen4::kQsaTopBlocks * sizeof(int32_t);
        const size_t tail = (size_t) b.rows * 2 * sizeof(int32_t);
        const size_t score = b.score_floats * sizeof(float);
        if (!sel_alloc((void**) &b.h_sel, (void**) &b.d_sel, sel) ||
            !sel_alloc((void**) &b.h_tail, (void**) &b.d_tail, tail) ||
            !sel_alloc((void**) &b.h_score, (void**) &b.d_score, score) ||
            cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming) != cudaSuccess) {
            if (b.h_sel) cudaFreeHost(b.h_sel);
            if (b.h_tail) cudaFreeHost(b.h_tail);
            if (b.h_score) cudaFreeHost(b.h_score);
            if (b.ev) cudaEventDestroy(b.ev);
            return SelDoorbell{};
        }
        b.ok = true;
        std::fprintf(stderr, "hyper: qwen4exp: QSA selection doorbell armed (%d rows mapped)\n", b.rows);
        return b;
    }();
    return s;
}

// Read once, on the first selection the host needs.  The mapped pinned selection is the default; an explicit
// HYPER_QWEN4_SEL_ASYNC=0 (or off/no) is the control arm and leaves every launch, wait, byte and result exactly as
// they were before the arm existed.
inline bool sel_async_armed() {
    static const bool armed = [] {
        const char* v = std::getenv("HYPER_QWEN4_SEL_ASYNC");
        if (v == nullptr || v[0] == '\0') return true;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
    }();
    return armed;
}

// True once the event has completed, bounded.  A miss is the caller's give-up: it takes today's blocking wait,
// which both answers the copy and keeps the same bytes, so no unanswered selection ever reaches attention.
inline bool sel_ready(cudaEvent_t ev) {
    for (unsigned i = 0; i < kSelSpinBound; ++i) {
        const cudaError_t e = cudaEventQuery(ev);
        if (e == cudaSuccess) return true;
        if (e != cudaErrorNotReady) return false;
        hyper::platform::cpu_relax();
    }
    return cudaEventQuery(ev) == cudaSuccess;
}

// Say once, on the record, that a give-up ran today's wait: a silent fallback would hide a card that never
// answers the doorbell.
inline void sel_giveup_note() {
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "hyper: qwen4exp: QSA selection doorbell gave up; the blocking copy ran\n");
    }
}

}  // namespace

// A row's rotary position on the three axes, as llama.cpp's mtmd counts a picture: text has the same value on
// all three and counts up past the positions the pictures before it did not take; a picture's rows share the
// position the picture starts at on the first axis and add their line and column on the other two.
void Qwen4::mrope_rebuild() const {
    if (mrope_set_ == images_set_) return;
    mrope_im_.clear();
    mrope_im_.reserve(images_.size());
    for (const Image& im : images_) mrope_im_.push_back({im.at, im.n, std::max(1, im.nx)});
    mrope_set_ = images_set_;
}

void Qwen4::turn_of(int64_t row, int32_t* thw) const {
    mrope_rebuild();
    qwen4::mrope_axes(mrope_im_.data(), (int) mrope_im_.size(), row, thw);
}

int64_t Qwen4::turn(int64_t row) const {
    int32_t thw[3];
    turn_of(row, thw);
    return thw[0];
}

// A read's rows, pictures among them: every row's position on the three axes, built once and uploaded once, so
// each call of each layer only points into it.  A read without a picture's row uploads nothing and leaves the
// call path exactly as it was.
void Qwen4::read_axes(int64_t pos, int n) {
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    if (!pictures) return;
    if (n > read_rows_) throw std::logic_error("read_axes: a read's rotary positions overflow their buffer");
    if (h_axes_.size() < (size_t) n * 3) h_axes_.resize((size_t) n * 3);
    for (int t = 0; t < n; ++t) turn_of(pos + t, h_axes_.data() + (size_t) t * 3);
    // the launches that read the positions of the call before this one have to be through
    ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
    // a plain copy: the source is pageable and rewritten by the next call, so no staged async copy of it
    ck(cudaMemcpy(axes_, h_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
       "rotary positions");
    // the map is also the call cache, so turns() finds the window whole; any rebuild elsewhere moves
    // axes_pos_/axes_n_ off the window, and a stale axes_ is never taken for it
    axes_pos_ = pos;
    axes_n_ = n;
    axes_set_ = images_set_;
    axes_read_pos_ = pos;
    axes_read_n_ = n;
    axes_read_set_ = images_set_;
}

// The rotary positions of n rows from row `pos`.  Rows of text alone count up from *first, and the result is
// null.  With a picture's rows among them the result is the positions of each row on the three axes, on the card.
const int32_t* Qwen4::turns(int64_t pos, int n, int64_t* first) {
    // A read primed the whole window (read_axes()): every call of every layer only points into it, with no
    // rebuild and no synchronise.  The call cache must still hold that map; a later eval() that rebuilt it
    // leaves axes_pos_ or axes_n_ off the window.
    if (axes_read_n_ > 0 && axes_read_set_ == images_set_ && axes_pos_ == axes_read_pos_ &&
        axes_n_ == axes_read_n_ && pos >= axes_read_pos_ && pos + n <= axes_read_pos_ + axes_read_n_) {
        const int32_t* a = axes_ + (size_t) (pos - axes_read_pos_) * 3;
        *first = h_axes_[(size_t) (pos - axes_read_pos_) * 3];
        return a;
    }
    int32_t thw[3];
    turn_of(pos, thw);
    *first = thw[0];
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    if (!pictures) return nullptr;
    if (axes_pos_ != pos || axes_n_ != n || axes_set_ != images_set_) {
        if (h_axes_.size() < (size_t) n * 3) h_axes_.resize((size_t) n * 3);
        for (int t = 0; t < n; ++t) turn_of(pos + t, h_axes_.data() + (size_t) t * 3);
        // the launches that read the positions of the call before this one have to be through
        ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
        ck(cudaMemcpy(axes_, h_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
           "rotary positions");
        axes_pos_ = pos;
        axes_n_ = n;
        axes_set_ = images_set_;
    }
    return axes_;
}

// The id the PLE n-gram hashes at a row.  A picture's rows carry negative ids (main's take_pictures()), and the
// hash must see the image token they stand in for: that is also what makes a picture cheap here, because every
// interior row of one picture then names the same 16 table rows.
int32_t Qwen4::ple_id(int64_t row, int32_t tok) const {
    if (tok >= 0 || images_.empty()) return tok;
    return qwen4::ple_token_for(tok, image_at(row) != nullptr, shape_.ple_image);
}

void Qwen4::attn(Block& B, int64_t pos, int n) {
    // A recorded launch reads every position from the card (at_), never from the host's pos: the graph is replayed
    // for the tokens that follow and a baked-in position would store and attend at the wrong row.
    const long long* at = recording_ ? at_ : nullptr;
    // A picture's rows turn at the positions of its grid (turns()).  Text alone counts up from pos, so first ==
    // pos and axes is null, and every launch below reads exactly the numbers it read before.
    int64_t first = pos;
    const int32_t* axes = turns(pos, n, &first);
    {
        Profile::Dev dev(Stage::AttnStore, st_, n);
        lin(B.wq, xn_, qg_, n, xq_);
        head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n,
                       rms_eps_, st_, nullptr, axes, sections_, at, opt_.kv_rotate);
        attn_store(B, pos, n, axes, first);
    }
    // The indexer runs after the rows are stored: its raw keys are the same input's projection, and a block
    // pools four rows that this call may have just written.  Below 2048 tokens the selection is the whole
    // causal prefix, so the rule keeps the dense path and the indexer is not run (mode 2 forces it for the
    // short-context equivalence A/B).
    const int64_t end = pos + n;
    // HYPER_ATTEND_GUARD (2026-12-10): prevent crash when n is invalid.
    if (n < 0) {
        std::fprintf(stderr, "hyper: qwen4: attention: n=%d < 0, refusing\n", n);
        return;
    }
    if (n == 0) return;
    // Block 40 is a QSA layer like the trunk's: above kQsaSparseAbove it selects the indexer's top blocks, which
    // is the layer it was trained as.  HYPER_QWEN4_MTP_QSA=0 keeps the drafter dense over the whole prefix, the
    // arm it ran before 2026-12-05.  Every other layer sees mtp_dense_ false and is unaffected.
    // Store and pool the indexer keys on every call that runs the indexer, not only once the selection is
    // sparse.  These used to live inside idx_run(), which itself only runs above kQsaSparseAbove, so a prompt
    // shorter than 2048 never wrote pooled blocks 0..511; at the crossing the first sparse score read the
    // uninitialised pool.  Pooling a partial block is a no-op (b0 == b1).
    if (qsa_mode_ != 0 && n > 0 && B.idx_pool != nullptr) {
        {
            Profile::Dev dev(Stage::IdxStore, st_, n);
            idx_store_keys(B, pos, n);
        }
        {
            Profile::Dev dev(Stage::IdxPool, st_, n);
            idx_pool(B, pos, n);
        }
    }
    const bool host_arm = kv_host_.on();
    if (host_arm && (qsa_mode_ == 0 || qsa_mode_ == 3 || B.idx_pool == nullptr))
        throw std::runtime_error("the host KV tier needs the QSA indexer's block selection; "
                                 "HYPER_QWEN4_QSA=0 (dense) and =3 (dense selection) leave none");
    // A batched head's rows may belong to different sequences (Engine::rows_of_): one row's QSA selection, its
    // claims and its sparse read must run against that row's own indexer cache and KV at that row's own
    // position, never the bound sequence's.  The host tier keys its row table, arena and slab by sequence, so
    // the per-row route below resolves and reads each row on its own sequence too; only a call whose published
    // rows are exactly its own takes it, and every other call keeps the bound path unchanged.
    const bool per_row = rows_of_ != nullptr && n > 0 && n_rows_of_ == n;
    // The host arm always takes the sparse path: the slab is block-addressed and only QSA's selection names
    // the blocks to resolve.  A short context selects the whole prefix, the documented equivalence.
    const bool sparse = host_arm || qwen4::qsa_selection_runs(mtp_dense_, end, qsa_mode_, B.idx_pool != nullptr,
                                                              qwen4::mtp_qsa_enabled());
    if (sparse) {
        Profile::Dev dev(Stage::Idx, st_, n);
        if (per_row && host_arm) {
            // The host tier resolves claims on the host, so this call's selection must be down before the
            // read.  A sync a row would be n syncs a layer; instead each row selects into row 0 of the shared
            // device buffers, its selection is copied to its own row there, and one copy brings the whole call
            // down at the end: one sync a call, not one a row.  Each row scores its own sequence's indexer
            // cache (seq_buf) from its own xn_/xq_ at its own position, exactly as the device route does.
            // (The HYPER_QWEN4_QSA_SELECT=0 control arm already syncs a row inside idx_run's host selector, so
            // there the copies batch but the syncs do not: a control run, never the default.)
            const size_t top = (size_t) qwen4::kQsaTopBlocks;
            for (int r = 0; r < n; ++r) {
                Block Bb = B;
                Bb.idx_pool = (uint8_t*) seq_buf(rows_of_[r].seq, B.idx_pool);
                float* const save_xn = xn_;
                void* const save_xq = xq_;
                long long* const save_at = at_;
                xn_ = xn_ + (size_t) r * (size_t) n_embd_;
                if (xq_ != nullptr) xq_ = (uint8_t*) xq_ + (size_t) r * kernels::native_q8_1_bytes(n_embd_);
                if (at_ != nullptr) at_ = at_ + 2 * (size_t) r;
                {
                    Profile::Dev idev(Stage::Idx, st_, 1);
                    idx_run(Bb, rows_of_[r].pos, 1, false);
                }
                xn_ = save_xn;
                xq_ = save_xq;
                at_ = save_at;
                // Row 0's selection already sits in its own row; a later row's is moved up beside it.
                if (r > 0) {
                    ck(cudaMemcpyAsync(idx_sel_ + (size_t) r * top, idx_sel_, top * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, cs(st_)),
                       "qwen4 indexer selection");
                    ck(cudaMemcpyAsync(idx_tail_ + (size_t) r * 2, idx_tail_, 2 * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, cs(st_)),
                       "qwen4 indexer tail");
                }
            }
            idx_hsel_.resize((size_t) n * top);
            idx_htail_.resize((size_t) n * 2);
            // HYPER_QWEN4_SEL_ASYNC=1: the call's selection lands in the mapped pinned block and the host polls
            // the event that follows it, so the copies and their wait never enter the driver's blocking path.
            // Unset, a batched window above the block, or a recorded launch (an event inside a capture is
            // illegal) takes today's two copies and blocking wait, byte for byte; the block is not even allocated
            // for an unarmed call.
            SelDoorbell* sbp = nullptr;
            if (sel_async_armed() && !recording_) {
                SelDoorbell& sb = sel_doorbell();
                if (sb.ok && n <= sb.rows) sbp = &sb;
            }
            if (sbp != nullptr) {
                SelDoorbell& sb = *sbp;
                ck(cudaMemcpyAsync(sb.h_sel, idx_sel_, (size_t) n * top * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "qwen4 indexer selection to the host");
                ck(cudaMemcpyAsync(sb.h_tail, idx_tail_, (size_t) n * 2 * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "qwen4 indexer tail to the host");
                ck(cudaEventRecord(sb.ev, cs(st_)), "qwen4 indexer selection doorbell");
                if (!sel_ready(sb.ev)) {
                    // Give-up: take today's wait.  It answers the copies above, so the same selection is used.
                    sel_giveup_note();
                    ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer selection to the host");
                }
                std::memcpy(idx_hsel_.data(), sb.h_sel, (size_t) n * top * sizeof(int32_t));
                std::memcpy(idx_htail_.data(), sb.h_tail, (size_t) n * 2 * sizeof(int32_t));
            } else {
                ck(cudaMemcpyAsync(idx_hsel_.data(), idx_sel_, (size_t) n * top * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "qwen4 indexer selection to the host");
                ck(cudaMemcpyAsync(idx_htail_.data(), idx_tail_, (size_t) n * 2 * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "qwen4 indexer tail to the host");
                ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer selection to the host");
            }
        } else if (!per_row) {
            // The host tier reads idx_hsel_ below: the card selector runs here and idx_run() copies its rows to
            // the host before this call returns (the CPU selector is the HYPER_QWEN4_QSA_SELECT=0 control arm).
            // A batched head selects each row on its own sequence in the sparse block below, one row a launch.
            idx_run(B, pos, n, host_arm);
        }
    }
    const size_t part = (size_t) chunk_ * n_head_ * (size_t) dense_ctx_;
    // The mask kernel's two shape guards are pinned at load, so they are not re-tested here: read_qwen4_shape
    // refuses attention.head_count != 16 and attention.head_count_kv != 2 (model/qwen4_layout.hpp, the two
    // expect() calls right before "attention.key_length"), hence 16 % 2 == 0, and it refuses
    // attention.key_length != 256, hence head_dim == 256.  Those refusals are the guarantee; this comparison
    // only needs to know whether the sparse selection ran.
    const bool use_mask = sparse;
    if (use_mask) {
        Profile::Dev dev(Stage::Sparse, st_, n);
        // The tiled tensor-core kernel is the default.  HYPER_QWEN4_FLASH=0 selects the older
        // position-at-a-time mask kernel as the control arm.  Both read the same selection and
        // answer within fp16 rounding (qwen4_attend_flash_test).  Every KV format has both arms.
        static const bool flash_on = [] {
            const char* v = std::getenv("HYPER_QWEN4_FLASH");
            const bool on = v == nullptr || std::atoi(v) != 0;
            std::fprintf(stderr, "hyper: qwen4exp: sparse attention kernel: %s\n",
                         on ? "tiled flash (HYPER_QWEN4_FLASH=0 for the mask kernel)"
                            : "mask (HYPER_QWEN4_FLASH=0)");
            return on;
        }();
        // The split arm cuts the selected blocks over the card's SMs and merges the partials: the one-launch
        // kernel runs two blocks for a decode row, which is a latency measurement, not a bandwidth one.
        // Measured 2026-12-06: rows 1, 16 heads, 2 KV heads, 512 selected blocks.  HYPER_QWEN4_FLASH_SPLIT=0
        // is the same-binary control arm.
        static const bool split_on = [] {
            const char* v = std::getenv("HYPER_QWEN4_FLASH_SPLIT");
            return !(v != nullptr && std::atoi(v) == 0);
        }();
        // HYPER_QWEN4_ATTN_FAST: the split's launch shape.  ON gives every query head its own merge CTA (16 CTAs
        // at decode instead of 2) and lets a one-slice call skip the merge and its scratch round trip entirely;
        // the merge's arithmetic is element for element the control arm's, so the answer is unchanged.  OFF is the
        // same-binary control: today's two-CTA merge and today's second launch, byte for byte.  Read once, here,
        // so the run says which arm it used; the kernels ask the same static through the header.
        static const bool attn_fast_note = [] {
            const bool on = qwen4::attn_fast_enabled();
            std::fprintf(stderr, "hyper: qwen4exp: split attention merge: %s\n",
                         on ? "a head a CTA (HYPER_QWEN4_ATTN_FAST=0 for the old pair)"
                            : "one CTA a (row, KV head) (HYPER_QWEN4_ATTN_FAST=0)");
            return on;
        }();
        (void) attn_fast_note;
        const bool mma = flash_on && qwen4::attend_flash_q4_supported(head_dim_, n_head_, n_kv_);
        const size_t need = mma ? qwen4::attend_flash_q4_split_scratch(n, n_head_, n_kv_, head_dim_) : 0;
        const bool split = mma && split_on && need > 0 && need <= flash_scratch_bytes_ && flash_scratch_ != nullptr;
        // One of the two calls, never an early return: the gate and the output projection below are this
        // function's remainder and they run for every arm.  (A return here skipped both, and the text was
        // garbage at every context above the sparse threshold.)
        if (host_arm) {
            const int ord = B.attn_ord;
            std::vector<kv_host::Claim> resolved((size_t) qwen4::kQsaTopBlocks + 1);
            std::vector<int32_t> ext((size_t) qwen4::kQsaTopBlocks + 1);
            // K1 (HYPER_QWEN4_BASINKV_GATHER=1, off): the chunk's claim lists, staged for one gather.
            std::vector<int32_t> gblocks((size_t) qwen4::kQsaTopBlocks + 1);
            std::vector<int32_t> gslots((size_t) qwen4::kQsaTopBlocks + 1);
            // K1 slice 2: the staging ring.  When the arm is on, the sequence's slab quota is split
            // into kStagingStages contiguous halves, one chunk's blocks are pinned into the half its
            // chunk index names, and that half is released exactly when the chunk that used it is
            // reused (kStagingStages chunks later).  So while attention reads chunk N, chunk N+1's
            // blocks are already resolved and pinned, and the next resolve cannot take either half.
            // The chunk width is cut to one half below; arm off keeps one stage, today's width.
            const bool hold_pins = kv_host::basinkv_gather_armed() && !recording_;
            const int ring = hold_pins ? kv_host::kStagingStages : 1;
            std::vector<std::vector<int32_t>> stage_blocks(
                (size_t) kv_host_.max_sequences() * (size_t) ring);
            std::vector<int32_t> chunk_blocks;
            chunk_blocks.reserve((size_t) qwen4::kQsaTopBlocks + 1);
            std::vector<int> chunk_no((size_t) kv_host_.max_sequences(), 0);
            // K1 slice 3: the gather moves to its own stream, exactly one chunk ahead of the reader.
            // The pin law slice 2 landed is what makes the issue legal: while chunk N's attention reads
            // its stage, chunk N+1's gather writes the other stage and neither can be evicted.  The
            // depth is the ring and nothing more (kStagingStages stages, one ahead of the reader); a
            // deeper queue would need more pins than the quota holds and is never attempted here.
            // A lane that cannot open, or a recorded launch (an event inside a capture is illegal),
            // keeps slice 2's in-call issue: the reader then takes no wait at all.
            BasinGatherLane* lane = hold_pins ? basin_gather_lane(this) : nullptr;
            const bool async_ok = lane != nullptr && lane->ok;
            const cudaStream_t gst = async_ok ? lane->st : cs(st_);
            // The tier reads the selection here, so idx_run must have filled it on the host.  A card
            // selection writes idx_sel_ only; reading it as a host vector was the 2026-12-09 crash.
            if (idx_hsel_.size() < (size_t) n * (size_t) qwen4::kQsaTopBlocks ||
                idx_htail_.size() < (size_t) n * 2)
                throw std::runtime_error(
                    "hyper: qwen4exp: the host KV tier needs the indexer selection on the host, but the "
                    "selector ran on the card; HYPER_QWEN4_QSA_SELECT=0 or HYPER_KV_HOST=0 avoids it");
            // One chunk's selection union must fit the sequence's own slab quota, so chunk_rows leaves one
            // slot spare for the trailing block.  The quota, not the whole slab, is the bound: a sequence may
            // only claim inside its range and may only evict its own blocks.  With the staging ring armed
            // the width is cut to one stage's half of that quota, because two chunks are live at once.
            const int quota = kv_host_.slots_per_sequence();
            const int chunk_rows =
                std::max(1, (quota / ring - 1) / (qwen4::kQsaTopBlocks + 1));
            // A batched head's rows may belong to different sequences, and the tier keys its row table, its
            // page table and its arena by sequence, so a row resolves on its own sequence's table at its own
            // position.  A call with no row table keeps the bound sequence and counts up from pos, exactly as
            // it did before, so m = 1 and a prompt chunk are unchanged.
            const auto row_seq = [&](int r) { return per_row ? rows_of_[r].seq : bound(); };
            const auto row_pos = [&](int r) { return per_row ? rows_of_[r].pos : pos + (int64_t) r; };
            // A chunk is a run of consecutive rows of ONE sequence at consecutive positions: one launch walks
            // one sequence's row table from the chunk's first position, so a run never spans two sequences and
            // never carries a gap.  Within the run the chunk is still bounded by the quota above.
            // The descriptor list is built first, device-free: a chunk is one run of consecutive rows of
            // ONE sequence at consecutive positions, bounded by the quota.  The slice-3 pipeline then
            // prepares descriptor i+1 before it reads descriptor i, so the gather for the next chunk is in
            // flight while this chunk's attention runs.
            struct Chunk {
                int seq = 0;
                int c0 = 0;
                int cr = 0;
                int stage = 0;
                int32_t* rs = nullptr;   // this sequence's row table: what the sparse read translates through
            };
            std::vector<Chunk> chunks;
            for (int r0 = 0; r0 < n;) {
                const int seq = row_seq(r0);
                int run = 1;
                while (r0 + run < n && row_seq(r0 + run) == seq && row_pos(r0 + run) == row_pos(r0) + run) ++run;
                // This sequence's row table: what the sparse read translates a position through.  The tier
                // refuses a sequence it has no table for, so the refusal names it rather than reading -1 rows.
                int32_t* rs = kv_host_.row_slot(ord, seq);
                if (rs == nullptr)
                    throw std::runtime_error("the host KV tier has no row table for this attention block");
                for (int c0 = r0; c0 < r0 + run; c0 += chunk_rows) {
                    const int cr = std::min(chunk_rows, r0 + run - c0);
                    const int stage_idx = seq * ring + (chunk_no[(size_t) seq] % ring);
                    ++chunk_no[(size_t) seq];
                    Chunk job;
                    job.seq = seq;
                    job.c0 = c0;
                    job.cr = cr;
                    job.stage = stage_idx;
                    job.rs = rs;
                    chunks.push_back(job);
                }
                r0 += run;
            }
            // One chunk, two halves.  do_read == false is the prefetch half: the gather is issued on the
            // gather stream and pinned; do_read == true is the reader, which waits that gather's event on
            // the compute stream before the attention launch reads a staged block.  With the lane off
            // (arm off, a capture, or a failed stream) the same call does both halves in slice 2's order
            // on the compute stream, and the reader takes no wait.
            const auto run_chunk = [&](const Chunk& job, bool do_read, size_t idx) {
                const int seq = job.seq;
                const int c0 = job.c0;
                const int cr = job.cr;
                const int stage_idx = job.stage;
                int32_t* rs = job.rs;
                const bool do_prepare = !do_read || !async_ok;
                if (do_prepare) {
                if (async_ok) {
                    // The gather may overwrite a slot a read is still using.  This record names everything
                    // the compute stream has enqueued so far, which includes the read of the chunk `ring`
                    // before this one -- the only earlier read that shared this stage -- so the gather
                    // cannot start before that read is done.  It does not include this chunk's own read,
                    // which is enqueued after this prepare: that gap is the overlap, exactly one chunk.
                    ck(cudaEventRecord(lane->ev_pre[idx % 2], cs(st_)), "the BasinKV gather stream");
                    ck(cudaStreamWaitEvent(gst, lane->ev_pre[idx % 2], 0), "the BasinKV gather stream");
                }
                    if (hold_pins) {
                        // This chunk's stage is the one the chunk `ring` before it used.  Its read was
                        // enqueued first on the compute stream, and the record at the top of this prepare
                        // names it, so on the gather stream the read is provably done before the gather
                        // below touches that stage.  Releasing before the resolve is what makes the half
                        // available; the other stage stays pinned, so the next chunk's blocks still
                        // cannot be taken.
                        std::vector<int32_t>& old = stage_blocks[(size_t) stage_idx];
                        kv_host_.unpin(ord, old.data(), (int) old.size(), seq);
                        old.clear();
                    }
                    chunk_blocks.clear();
                    for (int r = 0; r < cr; ++r) {
                        const int rr = c0 + r;
                        const int64_t rp = row_pos(rr);
                        const int32_t* rowsel = idx_hsel_.data() + (size_t) rr * (size_t) qwen4::kQsaTopBlocks;
                        int m = 0;
                        while (m < qwen4::kQsaTopBlocks && rowsel[m] >= 0) ext[(size_t) m] = rowsel[m], ++m;
                        // The trailing incomplete block is not in the selection, so hand it to resolve() too.
                        // sel is authoritative in the tier: every block it names gets all its positions mapped
                        // to its live slab row (never a stale row left by an earlier eviction).
                        const int32_t tf = idx_htail_[(size_t) rr * 2], tl = idx_htail_[(size_t) rr * 2 + 1];
                        if (tl >= tf) ext[(size_t) m++] = tf / 4;
                        if (m == 0) {
                            // The dense rule (a prefix shorter than one block): the walk reads the whole prefix.
                            const int last = (int) (rp / 4);
                            if (last + 1 > (int) ext.size())
                                throw std::runtime_error("the host KV tier cannot hold a dense selection");
                            for (int b = 0; b <= last; ++b) ext[(size_t) m++] = b;
                        }
                        if (hold_pins)
                            chunk_blocks.insert(chunk_blocks.end(), ext.begin(), ext.begin() + m);
                        // HYPER_QWEN4_KV_PREFETCH (off by default; the scheduler exists only when armed).  The
                        // scheduler records each block resolve() actually places (land() at the fetch below), so
                        // its residency stays exact.  The forecast call that used to run here was dead: it
                        // computed a prefetch plan, discarded it, and left phantom pending entries for copies
                        // that never happened, so it is gone.  The copy itself is the gather below, issued on
                        // the gather stream one chunk ahead by K1 slice 3.
                        kv_host::PrefetchScheduler* pf = kv_host_.prefetch_scheduler(ord, seq);
                        const int got = kv_host_.resolve(ord, ext.data(), m, 0, (int32_t) rp, ++kv_epoch_, rs,
                                                         resolved.data(), (int) resolved.size(),
                                                         kv_host::CallKind::Unknown, 0, seq);
                        // resolve() resets the page table's overflow count at its own begin_call, so a
                        // non-zero count here is exactly this row's: a block it could not place either way.
                        if (kv_host_.page_table(ord, seq).overflow() > 0)
                            throw std::runtime_error("the host KV tier overflowed its slab at position " +
                                                     std::to_string(rp) + "; the slab cannot hold this selection");
                        if (got > (int) resolved.size())
                            throw std::runtime_error("the host KV tier claimed more blocks than its scratch holds");
                        // K1 slice 2 (engine TODO R5, HYPER_QWEN4_BASINKV_GATHER=1, off by default):
                        // one fused gather over the whole chunk in place of the per-block, per-plane
                        // arena copies below, then the ring fixups after it (pick A: the gather
                        // replaces only the plane copies; rows still in the deferred append ring
                        // stay a D2D pass after the gather, ordered on the gather stream). The kernel moves what
                        // the host arena already holds, so the seam must prove the arena
                        // page-locked (Arena::pinned) and the ring gate: if the ring is opened for
                        // this engine, its live window is not another sequence's --
                        // ring.seq(ord) < 0 || ring.seq(ord) == seq (kv_gather_ring_ok()) -- so
                        // row() cannot answer -1 over stale arena rows. An armed call that cannot
                        // prove both, or whose gather refuses, keeps today's loop for the chunk,
                        // byte for byte; the slab slot is the same one resolve() named, so the
                        // answer cannot move and the KV format is untouched.
                        bool gathered = false;
                        if (kv_host::basinkv_gather_armed() && !recording_ && got > 0) {
                            if (quota <= 0 || kv_planes_ < 1 || kv_planes_ > 4) {
                                basin_gather_fallback("the host KV tier is not shaped for a gather");
                            } else {
                                bool fits = true;
                                for (int pl = 0; pl < kv_planes_; ++pl)
                                    if (!kv_host_.arena(ord, pl, seq).pinned()) fits = false;
                                if (!fits) {
                                    basin_gather_fallback("the host arena is pageable, not page-locked");
                                } else {
                                    const int arena_blocks = kv_host_.arena(ord, 0, seq).blocks();
                                    for (int c = 0; c < got && fits; ++c) {
                                        const kv_host::Claim& cl = resolved[(size_t) c];
                                        fits = cl.block >= 0 && cl.block < arena_blocks && cl.slot >= 0 &&
                                               cl.slot < kv_host_.slots_per_layer() && cl.slot / quota == seq;
                                    }
                                    if (!fits) {
                                        basin_gather_fallback(
                                            "a claim sits outside this sequence's arena or slab");
                                    } else if (!kv_gather_ring_ok(ord, seq)) {
                                        basin_gather_fallback(
                                            "the append ring's live window is another sequence's");
                                    } else {
                                        kv_host::GatherPlan plan{};
                                        plan.n_planes = kv_planes_;
                                        plan.rows_per_block = 4;  // a Qwen4 KV block is four rows
                                        plan.row_slot_d = nullptr;  // resolve() filled the host row table
                                        for (int pl = 0; pl < kv_planes_; ++pl) {
                                            plan.host_planes[pl] =
                                                kv_host_.arena(ord, pl, seq).aligned_base();
                                            plan.slab_planes[pl] = kv_slab_[(size_t) pl][(size_t) ord];
                                            plan.plane_row_bytes[pl] = kv_plane_row_[pl];
                                        }
                                        for (int c = 0; c < got; ++c) {
                                            gblocks[(size_t) c] = resolved[(size_t) c].block;
                                            gslots[(size_t) c] = resolved[(size_t) c].slot;
                                        }
                                        gathered = kv_host::kv_host_gather_claims(
                                            plan, gblocks.data(), gslots.data(), got, gst);
                                        if (!gathered)
                                            basin_gather_fallback("the gather refused the chunk's plan");
                                    }
                                }
                            }
                        }
                        // Pick A: the gather wrote the arena rows; rows still in the deferred ring
                        // are overwritten from the card now, per claim in claim order, on this
                        // stream (the helper no-ops with the ring off, so with
                        // HYPER_QWEN4_KV_ASYNC=0 this is exactly slice 1's path). A refused gather
                        // launched nothing, so the fallback below never double-writes.
                        if (gathered)
                            for (int c = 0; c < got; ++c)
                                kv_place_ring_fixups(ord, resolved[(size_t) c].block, resolved[(size_t) c].slot, gst);
                        if (!gathered)
                            for (int c = 0; c < got; ++c)
                                // kv_place_block() reads the sequence back from the claim's absolute slab slot, so
                                // it places a block in the arena that owns it.
                                kv_place_block(ord, resolved[(size_t) c].block, resolved[(size_t) c].slot, gst);
                        // K1 slice 3 placed the gather here: the prepare half of this chunk issues it on the
                        // gather stream, and the reader waits its event before the attention launch.  The
                        // depth is one chunk (the ring's other stage); resolve() still owns the slab slot,
                        // so the gather and the read agree on it, and the pins hold it across the wait.
                        if (pf != nullptr) {
                            for (int c = 0; c < got; ++c) pf->land(resolved[(size_t) c].block);
                        }
                    }
                    if (async_ok)
                        // The chunk's rows are in the slab: every copy of this prepare (the gather, the
                        // ring fixups, a refused gather's per-block fallback) is enqueued above on the
                        // gather stream, so one record answers all of them on the compute stream.
                        ck(cudaEventRecord(lane->ev_gather[idx % 2], gst), "the BasinKV gather stream");
                    if (hold_pins) {
                        // Everything this chunk resolved (resident + freshly claimed) is held until its
                        // stage is reused `ring` chunks later.  The list is exactly what the row tables
                        // of this chunk point at, so a later resolve can neither evict one of these slots
                        // nor remap a position of this chunk's read onto another block.
                        std::vector<int32_t>& stage = stage_blocks[(size_t) stage_idx];
                        stage.assign(chunk_blocks.begin(), chunk_blocks.end());
                        kv_host_.pin(ord, stage.data(), (int) stage.size(), seq);
                    }
                    chunk_blocks.clear();
                }
                chunk_blocks.clear();
                if (!do_read) return;
                if (async_ok)
                    ck(cudaStreamWaitEvent(cs(st_), lane->ev_gather[idx % 2], 0), "the BasinKV gather stream");
                const int64_t cpos = row_pos(c0);
                const size_t rowoff = (size_t) c0 * (size_t) n_head_ * (size_t) head_dim_;
                    const float* cq = q_ + rowoff;
                    float* cout = att_ + rowoff;
                    const int32_t* csel = idx_sel_ + (size_t) c0 * (size_t) qwen4::kQsaTopBlocks;
                    const int32_t* ctail = idx_tail_ + (size_t) c0 * 2;
                    const long long* cat = at ? at + 2 * (size_t) c0 : nullptr;
                    if (opt_.kv_format == KvFmt::kQ4_0) {
                        if (mma && split)
                            qwen4::attend_flash_q4_split(cq, B.k_quants, B.k_qscales, B.v_quants, B.v_qscales, cpos, cr,
                                                        head_dim_, n_head_, n_kv_, attn_scale_, csel,
                                                        qwen4::kQsaTopBlocks, ctail, cout, flash_scratch_, st_, cat, rs);
                        else if (mma)
                            qwen4::attend_flash_q4(cq, B.k_quants, B.k_qscales, B.v_quants, B.v_qscales, cpos, cr,
                                                   head_dim_, n_head_, n_kv_, attn_scale_, csel, qwen4::kQsaTopBlocks,
                                                   ctail, cout, st_, cat, rs);
                        else
                            qwen4::attend_mask_q4(cq, B.k_quants, B.k_qscales, B.v_quants, B.v_qscales, cpos, cr,
                                                  head_dim_, n_head_, n_kv_, attn_scale_, csel, qwen4::kQsaTopBlocks,
                                                  ctail, cout, st_, cat, rs);
                    } else if (opt_.kv_format == KvFmt::kQ8_0) {
                        if (mma && split)
                            qwen4::attend_flash_q8_split(cq, B.k_codes, B.k_scales, B.v_codes, B.v_scales, cpos, cr,
                                                        head_dim_, n_head_, n_kv_, attn_scale_, csel,
                                                        qwen4::kQsaTopBlocks, ctail, cout, flash_scratch_, st_, cat, rs);
                        else if (mma)
                            qwen4::attend_flash_q8(cq, B.k_codes, B.k_scales, B.v_codes, B.v_scales, cpos, cr, head_dim_,
                                                   n_head_, n_kv_, attn_scale_, csel, qwen4::kQsaTopBlocks, ctail, cout,
                                                   st_, cat, rs);
                        else
                            qwen4::attend_mask_q8(cq, B.k_codes, B.k_scales, B.v_codes, B.v_scales, cpos, cr, head_dim_,
                                                  n_head_, n_kv_, attn_scale_, csel, qwen4::kQsaTopBlocks, ctail, cout,
                                                  st_, cat, rs);
                    } else {
                        if (mma && split)
                            qwen4::attend_flash_f16_split(cq, B.keys, B.vals, cpos, cr, head_dim_, n_head_, n_kv_,
                                                          attn_scale_, csel, qwen4::kQsaTopBlocks, ctail, cout,
                                                          flash_scratch_, st_, cat, rs);
                        else if (mma)
                            qwen4::attend_flash_f16(cq, B.keys, B.vals, cpos, cr, head_dim_, n_head_, n_kv_, attn_scale_,
                                                    csel, qwen4::kQsaTopBlocks, ctail, cout, st_, cat, rs);
                        else
                            qwen4::attend_mask_f16(cq, B.keys, B.vals, cpos, cr, head_dim_, n_head_, n_kv_, attn_scale_,
                                                   csel, qwen4::kQsaTopBlocks, ctail, cout, st_, cat, rs);
                    }
                };
            // One chunk ahead, never two: descriptor i+1 is prepared while descriptor i is read, so the
            // gather for the next chunk is in flight (or done) when this chunk's attention starts, and
            // the gather stream never runs more than one chunk ahead of the reader.
            if (async_ok && !chunks.empty()) run_chunk(chunks[0], false, 0);
            for (size_t ci = 0; ci < chunks.size(); ++ci) {
                if (async_ok && ci + 1 < chunks.size())
                    run_chunk(chunks[(size_t) ci + 1], false, (size_t) ci + 1);
                run_chunk(chunks[ci], true, ci);
            }
            if (hold_pins) {
                // The call leaves no pin behind: every stage is released after the last chunk's
                // attention was enqueued on this stream, so the next call's resolve starts from the
                // same eviction state the arm-off path leaves.
                for (int si = 0; si < (int) stage_blocks.size(); ++si) {
                    std::vector<int32_t>& sb = stage_blocks[(size_t) si];
                    kv_host_.unpin(ord, sb.data(), (int) sb.size(), si / ring);
                    sb.clear();
                }
            }
        } else {
            // One row's sparse read from a cache pointer set and a position.  The bound path hands it this
            // call's own cache at pos; a batched head's row hands it that row's sequence cache at that row's
            // position, so the row runs the launches and the bytes the bound call's own row would have run.
            const auto sparse_read = [&](const Block& Bx, int64_t p, int rows, const float* qp, float* outp,
                                         const int32_t* sel, const int32_t* tail, const long long* atp,
                                         const qwen4::RowTabWord* drows) {
                if (opt_.kv_format == KvFmt::kQ4_0) {
                    if (mma && split)
                        qwen4::attend_flash_q4_split(qp, Bx.k_quants, Bx.k_qscales, Bx.v_quants, Bx.v_qscales, p,
                                                     rows, head_dim_, n_head_, n_kv_, attn_scale_, sel,
                                                     qwen4::kQsaTopBlocks, tail, outp, flash_scratch_, st_, atp,
                                                     nullptr, drows);
                    else if (mma)
                        qwen4::attend_flash_q4(qp, Bx.k_quants, Bx.k_qscales, Bx.v_quants, Bx.v_qscales, p, rows,
                                               head_dim_, n_head_, n_kv_, attn_scale_, sel, qwen4::kQsaTopBlocks,
                                               tail, outp, st_, atp, nullptr, drows);
                    else
                        qwen4::attend_mask_q4(qp, Bx.k_quants, Bx.k_qscales, Bx.v_quants, Bx.v_qscales, p, rows,
                                              head_dim_, n_head_, n_kv_, attn_scale_, sel, qwen4::kQsaTopBlocks,
                                              tail, outp, st_, atp);
                } else if (opt_.kv_format == KvFmt::kQ8_0) {
                    if (mma && split)
                        qwen4::attend_flash_q8_split(qp, Bx.k_codes, Bx.k_scales, Bx.v_codes, Bx.v_scales, p, rows,
                                                     head_dim_, n_head_, n_kv_, attn_scale_, sel,
                                                     qwen4::kQsaTopBlocks, tail, outp, flash_scratch_, st_, atp);
                    else if (mma)
                        qwen4::attend_flash_q8(qp, Bx.k_codes, Bx.k_scales, Bx.v_codes, Bx.v_scales, p, rows,
                                               head_dim_, n_head_, n_kv_, attn_scale_, sel, qwen4::kQsaTopBlocks,
                                               tail, outp, st_, atp);
                    else
                        qwen4::attend_mask_q8(qp, Bx.k_codes, Bx.k_scales, Bx.v_codes, Bx.v_scales, p, rows,
                                              head_dim_, n_head_, n_kv_, attn_scale_, sel, qwen4::kQsaTopBlocks,
                                              tail, outp, st_, atp);
                } else {
                    if (mma && split)
                        qwen4::attend_flash_f16_split(qp, Bx.keys, Bx.vals, p, rows, head_dim_, n_head_, n_kv_,
                                                      attn_scale_, sel, qwen4::kQsaTopBlocks, tail, outp,
                                                      flash_scratch_, st_, atp);
                    else if (mma)
                        qwen4::attend_flash_f16(qp, Bx.keys, Bx.vals, p, rows, head_dim_, n_head_, n_kv_,
                                                attn_scale_, sel, qwen4::kQsaTopBlocks, tail, outp, st_, atp);
                    else
                        qwen4::attend_mask_f16(qp, Bx.keys, Bx.vals, p, rows, head_dim_, n_head_, n_kv_,
                                               attn_scale_, sel, qwen4::kQsaTopBlocks, tail, outp, st_, atp);
                }
            };
            if (!per_row) {
                // S4d slice D1 (qwen4-upstream/s4d-attention-device-read-design.md section 4):
                // the q4_0 flash pair reads each row's place from word1 of the S4a row table on the card, instead
                // of the baked-consecutive `at[0] + row`.  The gate mirrors S4c's (model/block.cpp: the table live,
                // its rows the published Row list) plus the design's two: no recording, and the arm - implied by
                // d_rowtab_, which graphs.cpp allocates only under qwen4::graph_split::armed().  Any gate fail
                // passes nullptr and the kernels keep today's expression byte for byte, and the per-row loop below
                // stays null: one row a launch gains nothing from the table.  The one-sequence law is kept.
                // S4d slice D2 (proof-only) makes the freshness explicit: graphs.cpp publishes rows_of_ only
                // after the same step's row-table copy2 is enqueued on st_, so the rows_of_ term below is itself
                // the proof that d_rowtab_ holds this step's words for these n rows, stream-ordered ahead of this
                // launch.  No term is added; a call that never reached that fill sees rows_of_ null and takes the
                // nullptr expression, and the per-row loop stays null until D3.
                static_assert(sizeof(qwen4::RowTabWord) == sizeof(RowTabRow),
                              "S4d kernel word and Engine::RowTabRow must agree");
                static_assert(offsetof(qwen4::RowTabWord, pos) == offsetof(RowTabRow, pos),
                              "S4d pos is word1 of both layouts");
                const bool rowtab_pos =
                    !recording_ && d_rowtab_ != nullptr && rows_of_ != nullptr && n_rows_of_ == n;
                sparse_read(B, pos, n, q_, att_, idx_sel_, idx_tail_, at,
                            rowtab_pos ? (const qwen4::RowTabWord*) (const void*) d_rowtab_ : nullptr);
            } else {
                // Each row takes its own sequence's indexer cache and KV (seq_buf) and its own position, and
                // writes only its own output row; the selection lands in row 0 of the shared buffer and is
                // consumed before the next row, so two rows' selections are never merged across sequences.
                for (int r = 0; r < n; ++r) {
                    Block Bb = B;
                    const int s = rows_of_[r].seq;
                    const int64_t rp = rows_of_[r].pos;
                    Bb.idx_pool = (uint8_t*) seq_buf(s, B.idx_pool);
                    if (opt_.kv_format == KvFmt::kQ4_0) {
                        Bb.k_quants = (uint8_t*) seq_buf(s, B.k_quants);
                        Bb.k_qscales = (uint16_t*) seq_buf(s, B.k_qscales);
                        Bb.v_quants = (uint8_t*) seq_buf(s, B.v_quants);
                        Bb.v_qscales = (uint16_t*) seq_buf(s, B.v_qscales);
                    } else if (opt_.kv_format == KvFmt::kQ8_0) {
                        Bb.k_codes = (int8_t*) seq_buf(s, B.k_codes);
                        Bb.k_scales = (uint16_t*) seq_buf(s, B.k_scales);
                        Bb.v_codes = (int8_t*) seq_buf(s, B.v_codes);
                        Bb.v_scales = (uint16_t*) seq_buf(s, B.v_scales);
                    } else {
                        Bb.keys = (uint16_t*) seq_buf(s, B.keys);
                        Bb.vals = (uint16_t*) seq_buf(s, B.vals);
                    }
                    // idx_run() reads row 0 of xn_/xq_ and its own pos, so point both at row r for this row's
                    // selection and come back: the row then selects exactly as it would have on its own.
                    float* const save_xn = xn_;
                    void* const save_xq = xq_;
                    long long* const save_at = at_;
                    xn_ = xn_ + (size_t) r * (size_t) n_embd_;
                    if (xq_ != nullptr) xq_ = (uint8_t*) xq_ + (size_t) r * kernels::native_q8_1_bytes(n_embd_);
                    if (at_ != nullptr) at_ = at_ + 2 * (size_t) r;
                    {
                        Profile::Dev idev(Stage::Idx, st_, 1);
                        idx_run(Bb, rp, 1, false);
                    }
                    xn_ = save_xn;
                    xq_ = save_xq;
                    at_ = save_at;
                    const size_t rowoff = (size_t) r * (size_t) n_head_ * (size_t) head_dim_;
                    sparse_read(Bb, rp, 1, q_ + rowoff, att_ + rowoff, idx_sel_, idx_tail_,
                                at ? at + 2 * (size_t) r : nullptr, nullptr);
                }
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        Profile::Dev dev(Stage::Sparse, st_, n);
        attend(q_, nullptr, nullptr, pos, n, score_,
               std::min(chunk_, qwen4::dense_row_chunk(n_head_, (long long) opt_.max_context, pos, n,
                                                       (long long) kScoreFloats, chunk_)),
               att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false, at, at ? room(n) : 0, 0, Kvq8{},
               Kvq8{}, nullptr, part, Kvq4{B.k_quants, B.k_qscales}, Kvq4{B.v_quants, B.v_qscales});
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        Profile::Dev dev(Stage::Sparse, st_, n);
        attend(q_, nullptr, nullptr, pos, n, score_,
               std::min(chunk_, qwen4::dense_row_chunk(n_head_, (long long) opt_.max_context, pos, n,
                                                       (long long) kScoreFloats, chunk_)),
               att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false, at, at ? room(n) : 0, 0,
               Kvq8{B.k_codes, B.k_scales}, Kvq8{B.v_codes, B.v_scales}, nullptr, part);
    } else {
        Profile::Dev dev(Stage::Sparse, st_, n);
        attend(q_, B.keys, B.vals, pos, n, score_,
               std::min(chunk_, qwen4::dense_row_chunk(n_head_, (long long) opt_.max_context, pos, n,
                                                       (long long) kScoreFloats, chunk_)),
               att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false, at, at ? room(n) : 0);
    }
    {
        Profile::Dev dev(Stage::Gate, st_, n);
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_, opt_.kv_rotate);
        lin(B.wo_attn, att_, ao_, n);
    }
}

// The QSA indexer for one attention layer.  Raw keys are stored as they are projected; a block's key is the
// mean of its four raw keys, then norm and rope at the block's position; each query scores every complete
// block with the rectified head sum; the top 512 blocks plus the trailing block are selected per row.  Below
// 2048 tokens every block is complete and selected, so attention stays dense there.
void Qwen4::idx_store_keys(Block& B, int64_t pos, int n) {
    if (n <= 0 || B.idx_pool == nullptr) return;
    const int dim = shape_.idx_key;
    // xq_ already holds xn_ in Q8_1 form from this layer's q projection, and nothing since has changed xn_:
    // reusing it drops a quantize launch a layer at decode.  A shape mismatch falls back to quantizing.
    lin(B.idx_k, xn_, idx_kraw_, n, B.idx_k.n_in == n_embd_ ? (const void*) xq_ : nullptr);
    // A batched head's rows may belong to different sequences (Engine::rows_of_): each row's raw key belongs to
    // that row's own sequence's indexer cache, at that row's own position, and one call must not pour every row
    // into the cache of the sequence the engine happens to have bound.  The route is taken only when the engine
    // published exactly this call's rows; a prompt chunk and a call with no table keep the bound path below.
    // seq_buf(bound(), p) is p itself, so a one-row call with the row's sequence bound lands on the same pointer
    // at the same position as the bound path, launch for launch.
    const bool per_row = rows_of_ != nullptr && n_rows_of_ == n;
    const long long* at = recording_ ? at_ : nullptr;
    if (!idx_tier_) {
        if (!per_row) {
            qwen4::qsa_store_raw_fmt(idx_kraw_, B.idx_pool, pos, n, dim, qopt_.idx_fmt, st_, at);
            return;
        }
        for (int r = 0; r < n; ++r) {
            auto* cache = (uint8_t*) seq_buf(rows_of_[r].seq, B.idx_pool);
            qwen4::qsa_store_raw_fmt(idx_kraw_ + (size_t) r * (size_t) dim, cache, rows_of_[r].pos, 1, dim,
                                     qopt_.idx_fmt, st_, at ? at + 2 * (size_t) r : nullptr);
        }
        return;
    }
    // The raw tier: the key is formatted into the shared device stage starting at row 0 (the store only
    // writes where this call's rows land, so the position baked in is the stage's, not the model's), copied
    // down, and appended to the store at its true position.  A raw key is written once and read once, when
    // its four-row block is pooled, so a host copy here replaces the VRAM slab with no second reader.
    const size_t kb = (size_t) qwen4::qsa_key_bytes(dim, qopt_.idx_fmt);
    const int per = (int) std::max<size_t>(1, idx_tier_stage_bytes_ / kb);
    if (per_row) {
        // One row a time: the shared stage is a scratch buffer, not a cache, so formatting row r there and
        // appending it under the row's own sequence keeps every sequence's ring fed from its own rows.  A raw
        // key is appended once and read once (at its block's pool), so the per-row stage copy is the same
        // traffic at m = 1 as the chunked bound path.
        const char* why = nullptr;
        for (int r = 0; r < n; ++r) {
            qwen4::qsa_store_raw_fmt(idx_kraw_ + (size_t) r * (size_t) dim, idx_tier_stage_, 0, 1, dim,
                                     qopt_.idx_fmt, st_, nullptr);
            ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer raw tier store");
            ck(cudaMemcpy(idx_tier_host_.data(), idx_tier_stage_, kb, cudaMemcpyDeviceToHost),
               "qwen4 indexer raw tier store");
            if (!idx_raw_store_.append(B.attn_ord, rows_of_[r].pos, 1, idx_tier_host_.data(), &why,
                                       rows_of_[r].seq))
                throw std::runtime_error(std::string("HYPER_QWEN4_IDX_TIER: the raw key store refused an append: ") +
                                         (why != nullptr ? why : "?"));
        }
        return;
    }
    for (int off = 0; off < n; off += per) {
        const int m = std::min(per, n - off);
        qwen4::qsa_store_raw_fmt(idx_kraw_ + (size_t) off * (size_t) dim, idx_tier_stage_, 0, m, dim, qopt_.idx_fmt,
                                 st_, nullptr);
        // st_ is non-blocking, so a blocking copy would not wait for the store kernel: sync it first.
        ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer raw tier store");
        ck(cudaMemcpy(idx_tier_host_.data(), idx_tier_stage_, (size_t) m * kb, cudaMemcpyDeviceToHost),
           "qwen4 indexer raw tier store");
        const char* why = nullptr;
        if (!idx_raw_store_.append(B.attn_ord, pos + off, m, idx_tier_host_.data(), &why))
            throw std::runtime_error(std::string("HYPER_QWEN4_IDX_TIER: the raw key store refused an append: ") +
                                     (why != nullptr ? why : "?"));
    }
}

void Qwen4::idx_pool(Block& B, int64_t pos, int n) {
    if (n <= 0 || B.idx_pool == nullptr) return;
    const int64_t b0 = pos / (int64_t) qwen4::kQsaRatio;
    const int64_t b1 = (pos + n) / (int64_t) qwen4::kQsaRatio;
    const float theta = qwen4::qsa_theta_scale(qwen4::kQsaRopeBase, qwen4::kQsaRotary);
    // A pooled block key is the mean of four raw keys of ONE sequence, so a block never pools across rows of
    // different sequences: a row that completes a block (its position is a block's last) pools that block in its
    // own sequence's cache, from raw keys that this call or an earlier one wrote for that same sequence.  The
    // rows of one call never share a block, so no block is pooled twice.  m = 1 takes the bound path below
    // unchanged; both pool the same block at the same position when the row is the bound sequence's.
    const bool per_row = rows_of_ != nullptr && n_rows_of_ == n;
    if (!idx_tier_) {
        if (!per_row) {
            qwen4::qsa_pool_fmt(B.idx_pool, B.idx_raw_bytes, qwen4::kQsaRatio, qwen4::kQsaRotary, fp(B.idx_kn),
                                theta, b0, (int) (b1 - b0), rms_eps_, st_, recording_ ? at_ : nullptr, n,
                                qopt_.idx_fmt);
            return;
        }
        for (int r = 0; r < n; ++r) {
            const int64_t p = rows_of_[r].pos;
            if (p % (int64_t) qwen4::kQsaRatio != (int64_t) qwen4::kQsaRatio - 1) continue;
            const int64_t b = p / (int64_t) qwen4::kQsaRatio;
            const void* cache = seq_buf(rows_of_[r].seq, B.idx_pool);
            // One block, this row's completed block b: first_block b, n_blocks 1.  Passing b+1 here pooled
            // blocks b..2b, O(position) a token and writing pooled keys past the block it owns; the bound
            // path above passes a count, and this is the same count.  (Audit 2026-12-10.)
            qwen4::qsa_pool_fmt(cache, B.idx_raw_bytes, qwen4::kQsaRatio, qwen4::kQsaRotary, fp(B.idx_kn), theta,
                                b, 1, rms_eps_, st_, recording_ ? at_ + 2 * (size_t) r : nullptr, 1,
                                qopt_.idx_fmt);
        }
        return;
    }
    if (b1 <= b0) return;
    // The raw tier: fetch each block's four raw rows from the store, pool them on the card into the shared
    // stage, then copy the pooled keys into their VRAM array.  This is correct because a raw key is written
    // once and read once, here, when its block is pooled: the ring covers it until this read, and nothing on
    // the score path reads a raw key (the score kernel reads only the pooled array).
    const int kb = qwen4::qsa_key_bytes(shape_.idx_key, qopt_.idx_fmt);
    const int ratio = qwen4::kQsaRatio;
    if (per_row) {
        // A block's four raw rows come from its own sequence's store slice, and its pooled key goes into that
        // sequence's pooled cache; the row that completes the block is the one that pools it, so a sequence's
        // ring is drained by its own rows and never by another's.
        for (int r = 0; r < n; ++r) {
            const int64_t p = rows_of_[r].pos;
            if (p % (int64_t) ratio != (int64_t) ratio - 1) continue;
            const int64_t b = p / (int64_t) ratio;
            const int s = rows_of_[r].seq;
            const void* rows = nullptr;
            const char* why = nullptr;
            if (!idx_raw_store_.fetch(B.attn_ord, b * (int64_t) ratio, b * (int64_t) ratio + (int64_t) ratio - 1,
                                      &rows, &why, s))
                throw std::runtime_error(std::string("HYPER_QWEN4_IDX_TIER: the raw key store could not fetch a "
                                                     "block row: ") + (why != nullptr ? why : "?"));
            const size_t raw_bytes = (size_t) ratio * (size_t) kb;
            ck(cudaMemcpy(idx_tier_stage_, rows, raw_bytes, cudaMemcpyHostToDevice),
               "qwen4 indexer raw tier fetch");
            const uint8_t* cache = idx_tier_stage_ - (size_t) b * (size_t) ratio * (size_t) kb;
            const size_t pooled_off = raw_bytes + (size_t) b * (size_t) (ratio - 1) * (size_t) kb;
            qwen4::qsa_pool_fmt(cache, pooled_off, ratio, qwen4::kQsaRotary, fp(B.idx_kn), theta,
                                b, 1, rms_eps_, st_, nullptr, 0, qopt_.idx_fmt);
            auto* pooled = (uint8_t*) seq_buf(s, B.idx_pool);
            ck(cudaMemcpyAsync(pooled + (size_t) b * (size_t) kb, idx_tier_stage_ + raw_bytes, (size_t) kb,
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "qwen4 indexer raw tier pool");
            ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer raw tier pool");
            idx_raw_store_.drop_pooled(B.attn_ord, p, s);
        }
        return;
    }
    const int64_t per =
        std::max<int64_t>(1, (int64_t) (idx_tier_stage_bytes_ / (size_t) ((ratio + 1) * kb)));
    for (int64_t bc = b0; bc < b1; bc += per) {
        const int nb = (int) std::min<int64_t>(per, b1 - bc);
        const int64_t first_row = bc * (int64_t) ratio;
        const int64_t last_row = first_row + (int64_t) nb * (int64_t) ratio - 1;
        const void* rows = nullptr;
        const char* why = nullptr;
        if (!idx_raw_store_.fetch(B.attn_ord, first_row, last_row, &rows, &why))
            throw std::runtime_error(std::string("HYPER_QWEN4_IDX_TIER: the raw key store could not fetch a block "
                                                 "row: ") + (why != nullptr ? why : "?"));
        const size_t raw_bytes = (size_t) nb * (size_t) ratio * (size_t) kb;
        ck(cudaMemcpy(idx_tier_stage_, rows, raw_bytes, cudaMemcpyHostToDevice), "qwen4 indexer raw tier fetch");
        // The pool kernel addresses raw rows and pooled blocks by their absolute block id, so the stage is
        // handed to it with the fetched window shifted down to row 0: cache + b*ratio*kb lands on the window's
        // raw bytes, and cache + pooled_off + b*kb lands on the pooled bytes written after them.
        const uint8_t* cache = idx_tier_stage_ - (size_t) bc * (size_t) ratio * (size_t) kb;
        const size_t pooled_off = raw_bytes + (size_t) bc * (size_t) (ratio - 1) * (size_t) kb;
        qwen4::qsa_pool_fmt(cache, pooled_off, ratio, qwen4::kQsaRotary, fp(B.idx_kn), theta, bc, nb, rms_eps_,
                            st_, nullptr, 0, qopt_.idx_fmt);
        ck(cudaMemcpyAsync(B.idx_pool + (size_t) bc * (size_t) kb, idx_tier_stage_ + raw_bytes,
                           (size_t) nb * (size_t) kb, cudaMemcpyDeviceToDevice, cs(st_)),
           "qwen4 indexer raw tier pool");
        // st_ is non-blocking: drain it before the next window reuses the stage and before the host fetch
        // below reads a store the pool no longer touches.
        ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer raw tier pool");
    }
    // Every row through the last complete block this call pooled has been read for the last time: free its
    // ring and host pages so the store never copies a dead row outward.
    idx_raw_store_.drop_pooled(B.attn_ord, b1 * (int64_t) ratio - 1);
}

void Qwen4::idx_run(Block& B, int64_t pos, int n, bool host_selection) {
    if (qsa_mode_ == 0 || n <= 0 || B.idx_pool == nullptr) return;
    // The dense selection: every row empty and tail 0..-1.  The mask path may already be chosen (mode 2 at any
    // length, mode 3's A/B), so every early return that leaves no sparse selection writes it.  Both buffers are
    // the page-locked IdxSelSpan (bound in assign_scratch), so the two copies below are legal inside a graph
    // capture: there is no pageable source and no allocation here, only a fill of fixed storage.
    const auto dense = [&] {
        const size_t sel = (size_t) n * (size_t) qwen4::kQsaTopBlocks;
        const size_t tail = (size_t) n * 2;
        idx_hsel_.resize(sel);
        idx_htail_.resize(tail);
        std::fill_n(idx_hsel_.data(), sel, -1);
        std::fill_n(idx_htail_.data(), tail, -1);
        qwen4::dense_selection(n, idx_hsel_.data(), qwen4::kQsaTopBlocks, idx_htail_.data());
        ck(cudaMemcpyAsync(idx_sel_, idx_hsel_.data(), sel * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 indexer selection");
        ck(cudaMemcpyAsync(idx_tail_, idx_htail_.data(), tail * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 indexer tail");
    };
    if (qsa_mode_ == 3) {
        dense();
        return;
    }
    const int dim = shape_.idx_key, heads = shape_.idx_heads;
    const int64_t end = pos + n;
    const int64_t nblk = end / (int64_t) qwen4::kQsaRatio;
    if (nblk <= 0) {
        // Fewer than one complete block: no block was stored or pooled yet, and the tail rule is the whole
        // prefix.  Mode 2 still reads idx_sel_, which the previous call left stale without this.
        dense();
        return;
    }
    // A recorded launch reads every position from the card.  Its launches are also sized for the room() of this
    // call, not for its own block count: room() doubles only where pos + n passes a power of two, so the same
    // recording serves a whole band of positions and a replayed graph has the grid its later tokens need.  The
    // blocks past a row's complete count are the -INFINITY sentinel the score kernels already write, and the
    // selector ranks that below every real score, so the selection is the one the call's own count gives.
    // An eager call has no baked grid, so it sizes to the blocks its own positions finish: room()'s band is up to
    // 1.33x the blocks a call ending just past a power of two can complete (a 16k read's last chunks), and the
    // score kernel would do that extra work for nothing.  qsa_score_stride() returns both rules from one call.
    // Slice C-3C: an eager call may hand the card its positions as well, so the long decode pair can take it.  The
    // gate is all host-known (the C-3 design, section 5): the arm on, the pair carried by this build, a published
    // row table of exactly this call's rows, a window of 1..8 rows, and rows consecutive in one sequence - the
    // pair reads p[0] + row, so consecutive is part of its contract, not an optimisation.  The arm off, or any
    // gate refusal, keeps today's nullptr and every launch below byte for byte.
    const bool pair_pos = qwen4::qsa_multi_arm() && qwen4::kQsaMultiKernels && rows_of_ != nullptr &&
                          n_rows_of_ == n && n >= 1 && n <= 8 && !qwen4::rows_cross(rows_of_, n);
    const long long* pos_at = (recording_ || pair_pos) ? at_ : nullptr;
    // One stride for the whole call: the score kernel's stride and its block bound are both blocks_room, and the
    // selector reads every row at blocks_room.  An earlier fix passed the call's own narrow count to the score
    // kernel while the selector kept the room() stride, so every row but the first was read from the wrong place -
    // wrong block selection in the middle of a prompt, not a decode step, and only in some position bands.  The
    // -INFINITY sentinel past a row's complete count is what makes the recorded path's wider field safe.
    const int64_t blocks_room = qwen4::qsa_score_stride(recording_, pos, n, (int64_t) room(n),
                                                        qwen4::kQsaRatio);
    const float scale = 1.f / std::sqrt((float) dim);

    {
        Profile::Dev dev(Stage::IdxQuery, st_, n);
        const float theta = qwen4::qsa_theta_scale(qwen4::kQsaRopeBase, qwen4::kQsaRotary);
        lin(B.idx_q, xn_, idx_qraw_, n, B.idx_q.n_in == n_embd_ ? (const void*) xq_ : nullptr);
        qwen4::qsa_query_f16(idx_qraw_, fp(B.idx_qn), pos, n, theta, rms_eps_, idx_q_, st_, pos_at);
    }

    const bool device_select = qwen4::qsa_device_select(host_selection, idx_host_select_, idx_ws_.ready(),
                                                        idx_dsel_ != nullptr);
    // The KV selection window, read once per call from the one constant (qsa_window_active).  With the arm off
    // this is 0/0 and both the host and the card select the control's blocks, byte for byte.  The window runs on
    // every lane the resolver names; a lane it cannot name is refused by name here, before any launch, instead
    // of the card silently selecting a different set.
    const qwen4::QsaWindow win = qwen4::qsa_window_active(qopt_.qsa_top_blocks);
    if (device_select && (win.sink > 0 || win.local > 0)) {
        const char* why = hyper::core::qsa_window_refusal(hyper::core::device_cc(hyper::core::primary_device()));
        if (why != nullptr) throw std::runtime_error(why);
    }
    // The score group for this call: the whole 16 MiB score buffer over this call's block stride (blocks_room), so
    // a short prompt scores many rows a launch instead of the 128 that the 131k worst case allows.  Every use below
    // (the host mirror's resize, the loop's group) reads this member, so it is set here and not at allocation.
    idx_score_rows_ = std::clamp<int64_t>(kIdxScoreCap / std::max<int64_t>(1, blocks_room), 1, (int64_t) rows_);
    if (!device_select) {
        if ((int) idx_hscore_.size() < (int) (idx_score_rows_ * blocks_room))
            idx_hscore_.resize((size_t) (idx_score_rows_ * blocks_room));
        idx_hsel_.resize((size_t) n * (size_t) qwen4::kQsaTopBlocks);
        idx_htail_.resize((size_t) n * 2);
    }
    const size_t sel_row = (size_t) qwen4::kQsaTopBlocks * sizeof(int32_t);
    for (int r = 0; r < n; r += (int) idx_score_rows_) {
        const int gm = std::min<int>((int) idx_score_rows_, n - r);
        const float* qg = idx_q_ + (size_t) r * (size_t) heads * (size_t) dim;
        {
            Profile::Dev dev(Stage::IdxScore, st_, n);
            qwen4::qsa_score_fmt(qg, (const uint8_t*) B.idx_pool + B.idx_raw_bytes, idx_score_,
                                 (int) blocks_room, gm, pos + r, (int) blocks_room, scale, st_, pos_at,
                                 qopt_.idx_fmt);
        }
        Profile::Dev sel(Stage::IdxSelect, st_, n);
        if (device_select) {
            // P4: the selector writes the mask's own rows and tails in one launch, so a decode step enqueues no
            // memset and no packing copy.  Unset runs it; HYPER_QWEN4_QSA_PACK=0 keeps the memset, the batched
            // selector and the three strided copies, so old and new can be A/B'd on one binary.
            static const bool pack_select = [] {
                const char* v = std::getenv("HYPER_QWEN4_QSA_PACK");
                return v == nullptr || std::atoi(v) != 0;
            }();
            if (pack_select &&
                qwen4::qsa_select_device_rows_packed(
                    idx_score_, (int) blocks_room, gm, pos + r, idx_sel_ + (size_t) r * (size_t) qwen4::kQsaTopBlocks,
                    qwen4::kQsaTopBlocks, idx_tail_ + (size_t) r * 2, &idx_ws_, qwen4::kQsaRatio,
                    qopt_.qsa_top_blocks, st_, pos_at, win.sink, win.local)) {
                continue;
            }
            // P1: the card selects.  The row buffers are pre-filled with -1, because qsa_select_device writes
            // only block[0..n_block); the 2D copies then take the whole row, ids and -1 padding, into idx_sel_,
            // and the two int64 tails into idx_tail_ (their low int32 is the value the mask reads).
            auto* dsel = (qwen4::QsaSelection*) idx_dsel_;
            ck(cudaMemsetAsync(dsel + r, 0xFF, (size_t) gm * sizeof(qwen4::QsaSelection), cs(st_)),
               "qwen4 indexer selections");
            // P2: the card selects a group's rows in one launch instead of one launch a row.  The row body is
            // the same, so the packed ids below are unchanged.  HYPER_QWEN4_QSA_ROWS=0 restores the loop.
            static const bool rows_select = [] {
                const char* v = std::getenv("HYPER_QWEN4_QSA_ROWS");
                return v == nullptr || std::atoi(v) != 0;
            }();
            bool rows_done = false;
            if (rows_select) {
                rows_done = qwen4::qsa_select_device_rows(idx_score_, (int) blocks_room, gm, pos + r, dsel + r,
                                                          &idx_ws_, qwen4::kQsaRatio, qopt_.qsa_top_blocks, st_,
                                                          pos_at, win.sink, win.local);
            }
            for (int g = 0; !rows_done && g < gm; ++g) {
                const int64_t row_pos = pos + r + g;
                // A recorded launch reads the row's place from the card, so the count it is given is the room()'s:
                // the blocks past the row's own complete count are -INFINITY in the score array and rank last.
                const int64_t nc = pos_at ? blocks_room : (int64_t) qwen4::qsa_complete_blocks(row_pos);
                qwen4::qsa_select_device(idx_score_ + (size_t) g * (size_t) blocks_room, (int) nc, row_pos,
                                         dsel + (r + g), &idx_ws_, qwen4::kQsaRatio, qopt_.qsa_top_blocks, st_,
                                         pos_at, win.sink, win.local);
            }
            ck(cudaMemcpy2DAsync(idx_sel_ + (size_t) r * (size_t) qwen4::kQsaTopBlocks, sel_row,
                                 (const char*) (dsel + r) + offsetof(qwen4::QsaSelection, block),
                                 sizeof(qwen4::QsaSelection), sel_row, (size_t) gm, cudaMemcpyDeviceToDevice,
                                 cs(st_)),
               "qwen4 indexer selection");
            ck(cudaMemcpy2DAsync(idx_tail_ + (size_t) r * 2, 2 * sizeof(int32_t),
                                 (const char*) (dsel + r) + offsetof(qwen4::QsaSelection, tail_first),
                                 sizeof(qwen4::QsaSelection), sizeof(int32_t), (size_t) gm, cudaMemcpyDeviceToDevice,
                                 cs(st_)),
               "qwen4 indexer tail first");
            ck(cudaMemcpy2DAsync(idx_tail_ + (size_t) r * 2 + 1, 2 * sizeof(int32_t),
                                 (const char*) (dsel + r) + offsetof(qwen4::QsaSelection, tail_last),
                                 sizeof(qwen4::QsaSelection), sizeof(int32_t), (size_t) gm, cudaMemcpyDeviceToDevice,
                                 cs(st_)),
               "qwen4 indexer tail last");
            continue;
        }
        const size_t score_n = (size_t) gm * (size_t) blocks_room;
        const float* hscore = idx_hscore_.data();
        // HYPER_QWEN4_SEL_ASYNC=1: the scores land in the mapped pinned block and the host polls the event that
        // follows them; the CPU selector then reads that block.  Unset, a window above the block, or a recorded
        // launch keeps today's copy and blocking wait, byte for byte, without even allocating the block.  A
        // give-up takes today's wait, so the selector never ranks a score the card has not published.
        SelDoorbell* sbp = nullptr;
        if (sel_async_armed() && !recording_) {
            SelDoorbell& sb = sel_doorbell();
            if (sb.ok && score_n <= sb.score_floats) sbp = &sb;
        }
        if (sbp != nullptr) {
            SelDoorbell& sb = *sbp;
            ck(cudaMemcpyAsync(sb.h_score, idx_score_, score_n * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
               "qwen4 indexer scores");
            ck(cudaEventRecord(sb.ev, cs(st_)), "qwen4 indexer score doorbell");
            if (!sel_ready(sb.ev)) {
                sel_giveup_note();
                ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer scores");
            }
            hscore = sb.h_score;
        } else {
            ck(cudaMemcpyAsync(idx_hscore_.data(), idx_score_, score_n * sizeof(float), cudaMemcpyDeviceToHost,
                               cs(st_)),
               "qwen4 indexer scores");
            ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer scores");
        }
        // The KV selection window is the one read above (qsa_window_active): with the arm off it is 0/0 and the
        // host selection is the control's, byte for byte.
        for (int g = 0; g < gm; ++g) {
            const int64_t row_pos = pos + r + g;
            const int nc = (int) qwen4::qsa_complete_blocks(row_pos);
            qwen4::QsaSelection sel;
            if (!qwen4::qsa_select(hscore + (size_t) g * (size_t) blocks_room, nc, row_pos, &sel,
                                   qwen4::kQsaRatio, qopt_.qsa_top_blocks, win.sink, win.local))
                throw std::runtime_error("qwen4exp: the indexer refused to select for position " +
                                         std::to_string(row_pos));
            int32_t* row = idx_hsel_.data() + (size_t) (r + g) * (size_t) qwen4::kQsaTopBlocks;
            for (int i = 0; i < qwen4::kQsaTopBlocks; ++i) row[i] = -1;
            for (int i = 0; i < sel.n_block; ++i) row[i] = sel.block[i];
            idx_htail_[(size_t) (r + g) * 2] = (int32_t) sel.tail_first;
            idx_htail_[(size_t) (r + g) * 2 + 1] = (int32_t) sel.tail_last;
        }
    }
    // The host KV tier resolves every selected block on the host, so the card's selection is copied back
    // before this call returns: the tier walks idx_hsel_ right after, and a copy left in flight would be the
    // 2026-12-09 null row again.  The transfer is n rows of kQsaTopBlocks ints (2 MiB for a 1024-token
    // chunk), one copy, against scoring and selecting every row on the CPU.
    if (host_selection) {
        idx_hsel_.resize((size_t) n * (size_t) qwen4::kQsaTopBlocks);
        idx_htail_.resize((size_t) n * 2);
        // HYPER_QWEN4_SEL_ASYNC=1: the selection lands in the mapped pinned block and the host polls the event
        // that follows it instead of blocking the driver.  Unset, a call above the block, or a recorded launch
        // (an event inside a capture is illegal) keeps today's two copies and blocking wait, byte for byte, and
        // allocates no block.
        SelDoorbell* sbp = nullptr;
        if (sel_async_armed() && !recording_) {
            SelDoorbell& sb = sel_doorbell();
            if (sb.ok && n <= sb.rows) sbp = &sb;
        }
        if (sbp != nullptr) {
            SelDoorbell& sb = *sbp;
            ck(cudaMemcpyAsync(sb.h_sel, idx_sel_,
                               (size_t) n * qwen4::kQsaTopBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
               "qwen4 indexer selection to the host");
            ck(cudaMemcpyAsync(sb.h_tail, idx_tail_, (size_t) n * 2 * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               cs(st_)),
               "qwen4 indexer tail to the host");
            ck(cudaEventRecord(sb.ev, cs(st_)), "qwen4 indexer selection doorbell");
            if (!sel_ready(sb.ev)) {
                // Give-up: take today's wait.  It answers the copies above, so the selection the host tier
                // resolves is the same one, never a stale or half-written row.
                sel_giveup_note();
                ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer selection to the host");
            }
            std::memcpy(idx_hsel_.data(), sb.h_sel,
                        (size_t) n * qwen4::kQsaTopBlocks * sizeof(int32_t));
            std::memcpy(idx_htail_.data(), sb.h_tail, (size_t) n * 2 * sizeof(int32_t));
        } else {
            ck(cudaMemcpyAsync(idx_hsel_.data(), idx_sel_,
                               (size_t) n * qwen4::kQsaTopBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
               "qwen4 indexer selection to the host");
            ck(cudaMemcpyAsync(idx_htail_.data(), idx_tail_, (size_t) n * 2 * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, cs(st_)),
               "qwen4 indexer tail to the host");
            ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer selection to the host");
        }
    }
    if (!device_select) {
        ck(cudaMemcpyAsync(idx_sel_, idx_hsel_.data(), (size_t) n * qwen4::kQsaTopBlocks * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 indexer selection");
        ck(cudaMemcpyAsync(idx_tail_, idx_htail_.data(), (size_t) n * 2 * sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "qwen4 indexer tail");
    }
}

}  // namespace hyper
