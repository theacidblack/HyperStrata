// src/hyper/arch/qwen4/runtime/engine/graphs.cpp - the graphs path of the Qwen4 engine, split out of engine.cpp.
#include "runtime/engine.hpp"
#include "runtime/engine/graph_split.hpp"
#include "runtime/engine/capture_probe.hpp"
#include "runtime/engine/experts/card_route.hpp"
#include "runtime/engine/guesses_gate.hpp"
#include "runtime/draft_sync.hpp"
#include "runtime/env_policy.hpp"
#include "runtime/net_load/report.hpp"
#include "runtime/halves_policy.hpp"
#include "runtime/read_policy.hpp"
#include "runtime/router_ahead.hpp"
#include "runtime/net_load/policy.hpp"
#include "experts/stage_copy.hpp"
#include "experts/stage_plan.hpp"
#include "experts/moe_group.hpp"
#include "experts/qwen4_row_table.hpp"
#include "experts/brain/heat_map.hpp"

#include "vision/vision_registry.hpp"
#include "kernels/mmq/mmq.hpp"
#include "qwen4.hpp"
#include "model/qwen4_profile.hpp"
#include "runtime/runtime.hpp"
#include "kernels/misc/kernels.hpp"
#include "runtime/batch_rows.hpp"
#include "runtime/family_split.hpp"
#include "runtime/hold_quota.hpp"
#include "runtime/tail_policy.hpp"
#include "runtime/window_budget.hpp"
#include "kernels/native/native_mmvq.hpp"
#include "platform/memory.hpp"
#include "platform/utf8_path.hpp"
#include "runtime/cli/defaults.hpp"

#include "ggml.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <platform/cpu_relax.hpp>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#ifdef __linux__
#include <sched.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <immintrin.h>
#include <psapi.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#endif

namespace hyper {

static_assert(kMaxUsed == kQwen4MaxUsed, "runtime.hpp kMaxUsed must equal the shape reader's kQwen4MaxUsed");

namespace {

// The CUDA calls of a card's engine go to its card: a split's engines share the caller's thread (but in read()),
// and the card is the thread's.  Back to the caller's card at the end.  One engine alone changes nothing.
class OnCard {
public:
    OnCard(int device, bool split) : split_(split) {
        if (!split_) return;
        cudaGetDevice(&was_);
        cudaSetDevice(device);   // a failure shows in the calls that follow
    }
    ~OnCard() {
        if (split_) cudaSetDevice(was_);
    }
    OnCard(const OnCard&) = delete;
    OnCard& operator=(const OnCard&) = delete;

private:
    bool split_;
    int was_ = 0;
};

// HYPER_QWEN4_GRAPH_LOG=1: one line a size class, printed at the call that first runs in it, saying how many
// recorded graphs the engine holds and how they are banded.  HYPER_QWEN4_GRAPH_PRUNE=1 also frees the bands a
// longer position has left behind.  Both are read once and are off by default, so the default path costs two
// cached bool reads a call and records and launches exactly what it always did.
bool graph_log_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_GRAPH_LOG");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

bool graph_prune_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_GRAPH_PRUNE");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// HYPER_QWEN4_HEAD_CAPTURE=1: exact 1 only, off by default, read once.  Armed, window()'s one-row output head
// is captured (capture_head below); unset, any other word, and 1 refused by name run today's eager head.
bool head_capture_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_HEAD_CAPTURE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// The room() band a call ending at `end` runs in: the count of doublings of 1024 from the band that first holds it.
// room_key(n) is this at pos() + n; a step() row ends at a position of its own.
int band_of(int64_t end) {
    int key = 0;
    for (int64_t r = 1024; r < end; r *= 2) ++key;
    return key;
}

// A pass key is {tokens, head_key(lo), ..., head_key(hi - 1)}: its band is the largest per-layer key it carries.
// Element 0 is the call's token count, signed for the draft block's pass, and names no band.
int pass_band(const std::vector<int>& key) {
    int band = 0;
    for (size_t i = 1; i < key.size(); ++i) band = std::max(band, key[i]);
    return band;
}

// S3's whole-window step graphs are kept in the bound sequence's passes_ map, as run()'s whole pass is, so a
// recorded graph can never be replayed for another sequence: it bakes that sequence's KV and state bases (the
// design's B1).  Element 0 is a marker no run() pass can hold - run() puts the call's token count there, +n or
// -n with n <= rows_, and these stay far below every count - and pass_band() reads from element 1, so the band
// is still the largest head_key the graph carries.
constexpr int kStepWindowPre = -(1 << 24);
constexpr int kStepWindowPost = -(1 << 25);

// rows_heads' key is {rows, sequence, head_key, snap} a row, so the layers' bands are every third element.
int rows_band(const std::vector<int>& key) {
    int band = 0;
    for (size_t i = 2; i < key.size(); i += 3) band = std::max(band, key[i]);
    return band;
}

// One band under the live one stays.  It has to: a window's halves end inside the same call, and with the window at
// 8 tokens at most (load.cpp) a half ends less than 1024 rows before the call, so it can sit one band down.  Two
// bands down is a sequence parked at a shorter position; it re-records on its next call.
constexpr int kKeepBandsBelow = 1;

// A whole pass and a step build the same key and row lists every call.  Reusing one buffer a thread keeps the
// heap out of the token path; each is cleared before it is filled and a throwing call leaves it sized for the next.
std::vector<int>& pass_key_scratch() {
    static thread_local std::vector<int> v;
    return v;
}

// step()'s batched head is keyed by {rows, sequence, head_key, snap id} a row (rows_band() reads every third
// element of exactly that), rebuilt once a layer.  Reused by the thread like the pass key, not allocated a layer.
std::vector<int>& rows_key_scratch() {
    static thread_local std::vector<int> v;
    return v;
}

std::vector<int>& step_seqs_scratch() {
    static thread_local std::vector<int> v;
    return v;
}

std::vector<int32_t>& step_toks_scratch() {
    static thread_local std::vector<int32_t> v;
    return v;
}

std::vector<int64_t>& step_at_scratch() {
    static thread_local std::vector<int64_t> v;
    return v;
}

std::vector<float*>& step_snap_scratch() {
    static thread_local std::vector<float*> v;
    return v;
}

std::vector<Engine::Row>& step_rows_scratch() {
    static thread_local std::vector<Engine::Row> v;
    return v;
}

}  // namespace

// The rows a recorded attention launch is sized for, for n tokens from pos(): the power of two from 1024 that
// holds their rows and the ones before them, or the context if that is less.  room_key() numbers the sizes.
int Engine::room(int n) const { return (int) std::min<int64_t>(int64_t(1024) << room_key(n), opt_.max_context); }

int Engine::room_key(int n) const {
    int key = 0;
    for (int64_t r = 1024; r < pos_ + n; r *= 2) ++key;
    return key;
}

// Records what `work` hands to the stream, as a graph that is launched with one call from then on.
template <class F>
void* Engine::record(F&& work) {
    cudaGraph_t g = nullptr;
    // capture_open_ (engine.hpp) is set before the capture begins and cleared only after EndCapture returns,
    // so a follower thread can never mistake the window between BeginCapture and EndCapture for a free stream
    // (its ThreadLocal status query can read None throughout).  A failed begin clears it again before throwing.
    // capture_m_ is held only across the set+BeginCapture instant below and across each clear after
    // EndCapture returns - never across work(), whose moe() takes swap_m_ inside the capture - so the
    // follower's check+record under the same lock is atomic against begin, and capture_m_ stays a leaf
    // lock in every lock order.  The flag alone was a TOCTOU (901 at the first decode launch, 2026-12-11).
    {
        std::lock_guard<std::mutex> cap(capture_m_);
        capture_open_.store(true, std::memory_order_release);
        try {
            ck(cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
        } catch (...) {
            capture_open_.store(false, std::memory_order_release);
            throw;
        }
    }
    recording_ = recorded_ = true;
    try {
        work();
    } catch (...) {
        recording_ = false;
        if (cudaStreamEndCapture(cs(st_), &g) == cudaSuccess && g) cudaGraphDestroy(g);
        {
            std::lock_guard<std::mutex> cap(capture_m_);
            capture_open_.store(false, std::memory_order_release);
        }
        cudaGetLastError();   // a capture the failure broke does not end cleanly: the work's exception says why
        throw;
    }
    recording_ = false;
    {   // diagnostic: an unchecked illegal call during work() leaves its code here (901 names capture trouble)
        const cudaError_t we = cudaGetLastError();
        if (we != cudaSuccess && we != cudaErrorNotReady)
            std::fprintf(stderr, "hyper: capture work left error %d %s\n", (int) we, cudaGetErrorString(we));
    }
    const cudaError_t end_err = cudaStreamEndCapture(cs(st_), &g);
    {
        std::lock_guard<std::mutex> cap(capture_m_);
        capture_open_.store(false, std::memory_order_release);   // the stream is free again, whatever EndCapture said
    }
    ck(end_err, "cudaStreamEndCapture");
    cudaGraphExec_t exec = nullptr;
    const cudaError_t made = cudaGraphInstantiateWithFlags(&exec, g, 0);
    cudaGraphDestroy(g);
    ck(made, "cudaGraphInstantiate");
    graphs_.push_back(exec);
    return exec;
}

// HYPER_QWEN4_HEAD_CAPTURE=1 (exact 1, off by default): window()'s output head as one recorded graph, the same
// capture discipline eval()'s tail_ graph uses (record() above, one graph, one launch on st_).  The split is
// named here because the head sits after run()'s profile span: CAPTURED, in order, output_rows() (the final
// mixer, with its mtp-residual D2D copy), lin() (the vocab GEMV), finish_logits() -- the base class's no-op in
// this engine (Qwen4 never overrides it, so nothing host-side hides inside; an override that read host data
// would have to stop the capture at wlogits_ before it).  OUTSIDE the capture, unchanged: the logits D2H copy
// to h_wlogits_ and its stream sync in window(), and every sample after them.  The graph bakes two pointers --
// h (the mixer output row) and r_ (what the mixer reads) -- and refuses by name if either has moved since the
// capture.  hc_mix's host scalars (hc_raw_*) run at capture time only, as they already do in eval()'s tail
// graph; every hc_mix resets them before any read, so a replay cannot leave a stale claim.  Only the launch
// overhead goes: the GEMV reads the same bytes a token either way.  A failed capture poisons the lane for the
// process and the caller runs today's eager head; nothing here changes a logit, a sample, or a stream order.
bool Engine::capture_head(float* h, int rows) {
    if (!head_capture_on() || head_poisoned_) return false;   // arm off / poisoned: today's eager head, byte for byte
    const auto refuse = [&](const char* why) {
        if (!head_told_) {
            head_told_ = true;
            std::fprintf(stderr, "hyper: qwen4 head capture refused (%s); the eager head runs\n", why);
        }
        return false;
    };
    if (rows != 1) {
        if (!head_told_) {
            head_told_ = true;
            std::fprintf(stderr,
                         "hyper: qwen4 head capture refused (rows=%d, the per-token graph takes one row); the "
                         "eager head runs\n",
                         rows);
        }
        return false;
    }
    if (recording_) return refuse("a capture is already recording");
    if (!opt_.graphs) return refuse("graphs are off");
    if (opt_.dump) return refuse("dump is on");
    if (qwen4::Profile::get().decode_armed() || qwen4::Profile::get().wants(rows))
        return refuse("a profile is armed for this call");
    if (head_ != nullptr && (head_h_ != h || head_r_ != r_))
        return refuse("a head buffer moved since the capture");
    if (head_ == nullptr) {
        try {
            head_ = record([&] {
                output_rows(0, 1, h);
                lin(output_, h, wlogits_, 1);
                finish_logits(wlogits_, 1);
            });
        } catch (const std::exception& e) {
            // The capture recorded nothing runnable: record() already ended it and took the error back, so the
            // eager head below this call is the first execution of the head this token.  Poisoned: never again.
            head_poisoned_ = true;
            std::fprintf(stderr, "hyper: qwen4 head capture refused (capture failed: %s); the eager head runs\n",
                         e.what());
            return false;
        }
        head_h_ = h;
        head_r_ = r_;
    }
    ck(cudaGraphLaunch((cudaGraphExec_t) head_, cs(st_)), "head graph");
    return true;
}

// C-1 capture legality probe (qwen4-upstream/c1-capture-legality-probe.md sections 2b/2c/3): the
// one fact the graph split rests on is that a captured route_card() + its mixed D2H copy and event record, launched,
// land the same picks one eager route + copy does, with the event set when the launch has returned.  This asks it on
// a throwaway graph - never a real pre slot, so a comparison can neither record nor poison one - and prints one line
// a process.  Off (the compiled default) it returns at the cached bool read, so the arm-off capture path is today's,
// byte for byte.  A finding is the poison word's third source, beside a buffer growth and a refused pre: the lane is
// one-way to moe_card_eager() and this call is rerun through it, so no post graph launches on state a graph did not
// write.  The reference is the probe's own eager route, synchronised before the graph is launched; route_rows is
// deterministic for one rl_ and weight set, so any difference is a capture difference, not sampling.
bool Engine::moe_card_probe(Layer& L, int il, int n) {
    if (!qwen4::capture_probe::armed() || probe_done_) return false;
    // The gates moe_card_plan() asks before it returns kMixed, asked here so a call that would keep today's body is
    // never captured.  The arm readers are this translation unit's because moe.cpp's are file-static; they read the
    // same environment and the same compiled defaults.
    if (L.card == 0 || n < 2 || all_cached()) return false;
    if (block_pass_ || recording_ || split_moe_ || split_stage_ != nullptr || opt_.dump || opt_.cache_bias > 0.f)
        return false;
    if (!kernels::native_mmvq_ids_supported((int) L.gu_type) ||
        !kernels::native_mmvq_ids_supported((int) L.u_type) ||
        !kernels::native_mmvq_ids_supported((int) L.d_type))
        return false;
    static const bool card_arm = [] {
        const char* v = std::getenv("HYPER_QWEN4_DEVICE_ROUTE");
        const bool device = v != nullptr ? !(v[0] == '0' && v[1] == '\0') : cli::kEnvDeviceRouteDefault;
        const char* c = std::getenv("HYPER_QWEN4_CARD_ROUTE");
        const bool legacy = c != nullptr && c[0] == '1' && c[1] == '\0';
        return device || legacy;
    }();
    static const bool mixed_arm = [] {
        const char* v = std::getenv("HYPER_QWEN4_MIXED_ROUTE");
        if (v != nullptr) return !(v[0] == '0' && v[1] == '\0');
        return cli::kEnvMixedRouteDefault;
    }();
    if (qwen4::card_route_layer(card_arm, n_expert_, L.slot.data(), n, n_used_, card_rows(), d_slots_ != nullptr))
        return false;   // the whole-layer card lane, not the mixed lane this probe is for
    int have = 0;
    for (int e = 0; e < n_expert_; ++e)
        if (L.slot[(size_t) e] != nullptr) ++have;
    if (!qwen4::mixed_route_layer(mixed_arm, d_slots_ != nullptr, n_expert_, n, n_used_,
                                  std::min(card_rows(), kMaxUsed), have))
        return false;
    if (!route_card(il, n, d_ids_, d_wts_)) return false;   // no capture to compare; a later call may still ask

    probe_done_ = true;   // one comparison a process: a recorded graph's bytes are fixed once it exists
    const int rr = n * n_used_;
    const size_t ib = (size_t) rr * sizeof(int32_t), wb = (size_t) rr * sizeof(float);
    ck(cudaHostAlloc(&probe_ids_, ib, cudaHostAllocDefault), "capture probe");
    ck(cudaHostAlloc(&probe_w_, wb, cudaHostAllocDefault), "capture probe");
    ck(cudaHostAlloc(&probe_ref_ids_, ib, cudaHostAllocDefault), "capture probe");
    ck(cudaHostAlloc(&probe_ref_w_, wb, cudaHostAllocDefault), "capture probe");
    ck(cudaEventCreateWithFlags((cudaEvent_t*) &probe_ev_, cudaEventDisableTiming), "capture probe");
    const auto drop = [&] {
        if (probe_ev_ != nullptr) {
            cudaEventDestroy((cudaEvent_t) probe_ev_);
            probe_ev_ = nullptr;
        }
        if (probe_ids_ != nullptr) cudaFreeHost(probe_ids_), probe_ids_ = nullptr;
        if (probe_w_ != nullptr) cudaFreeHost(probe_w_), probe_w_ = nullptr;
        if (probe_ref_ids_ != nullptr) cudaFreeHost(probe_ref_ids_), probe_ref_ids_ = nullptr;
        if (probe_ref_w_ != nullptr) cudaFreeHost(probe_ref_w_), probe_ref_w_ = nullptr;
    };

    // The reference: one eager route and the same copy shape moe_card_pre() makes, drained before the graph launches.
    copy2(d_ids_, probe_ref_ids_, rr, d_wts_, probe_ref_w_, rr, st_);
    ck(cudaStreamSynchronize(cs(st_)), "capture probe");

    // The throwaway capture: route_card(), the mixed copy, and this probe's own event, all inside one graph.
    void* const exec = record([&] {
        route_card(il, n, d_ids_, d_wts_);
        copy2(d_ids_, probe_ids_, rr, d_wts_, probe_w_, rr, st_);
        ck(cudaEventRecord((cudaEvent_t) probe_ev_, cs(st_)), "capture probe");
    });
    ck(cudaGraphLaunch((cudaGraphExec_t) exec, cs(st_)), "capture probe");
    // The query is OUTSIDE the capture, spinning exactly as the seam does: a set event after the launch returned is
    // the fact, not a second wait.  cudaGetLastError() reads the driver's view after the poll.
    for (unsigned long spins = 0; cudaEventQuery((cudaEvent_t) probe_ev_) == cudaErrorNotReady; ++spins) {
        if (spins < 20000ul) {
            _mm_pause();
        } else {
            SwitchToThread();
        }
    }
    const cudaError_t probe_q = cudaEventQuery((cudaEvent_t) probe_ev_);
    (void) cudaGetLastError();
    // The throwaway exec leaves graphs_ before it is destroyed: it is not a slot and must not enter the census.
    graphs_.erase(std::remove(graphs_.begin(), graphs_.end(), exec), graphs_.end());
    if (probe_q != cudaSuccess) {
        ck(cudaStreamSynchronize(cs(st_)), "capture probe");   // the exec may still be in flight before it goes
        cudaGraphExecDestroy((cudaGraphExec_t) exec);
        std::fprintf(stderr,
                     "hyper: qwen4 graph split: capture NOT legal, the landed event was not set after the launch "
                     "(cudaEventQuery %d); the eager lane stays\n",
                     (int) probe_q);
        card_split_poisoned_ = true;
        drop();
        return moe_card_eager(L, il, n);
    }
    cudaGraphExecDestroy((cudaGraphExec_t) exec);
    bool weights_differ = std::memcmp(probe_w_, probe_ref_w_, wb) != 0;
    int bad = 0, first_bad = -1;
    if (std::memcmp(probe_ids_, probe_ref_ids_, ib) != 0) {
        const int32_t* got = (const int32_t*) probe_ids_;
        const int32_t* ref = (const int32_t*) probe_ref_ids_;
        for (int i = 0; i < rr; ++i) {
            if (got[i] != ref[i]) {
                if (bad == 0) first_bad = i;
                ++bad;
            }
        }
    }
    if (bad != 0 || weights_differ) {
        std::fprintf(stderr,
                     "hyper: qwen4 graph split: capture NOT legal, %d of %d picks differ at first pick %d "
                     "(layer %d); the eager lane stays\n",
                     bad, rr, first_bad, il);
        card_split_poisoned_ = true;
        drop();
        return moe_card_eager(L, il, n);
    }
    std::fprintf(stderr,
                 "hyper: qwen4 graph split: capture legal, %d picks equal at layer %d; cudaEventQuery set after the "
                 "launch\n",
                 rr, il);
    drop();
    return false;
}

// A head's slot is banded by the room() band, and only an attention layer's key moves with the room()
// band: a gated delta net answers 0 at every call width (qwen4.hpp head_key()).  Asking the key at a width past
// every context separates the two here, so the sweep below never takes a gated delta net's live key-0 graph.
bool Engine::head_sized_by_room(int il) const {
    return head_key(il, std::max(opt_.max_context, 1 << 20)) != 0;
}

// HYPER_QWEN4_GRAPH_PRUNE=1: a call's rows have moved past the bands the earlier calls recorded, and a head graph a
// band below the keep window can only be launched again by a sequence back at that shorter position, where its
// slot misses and records again (`if (!made[key]) made[key] = record(work)`).  So those bands are destroyed here.
// Both callers have just synchronised the stream (run() and step() both do), so no exec being freed is in flight,
// and the band this call runs in -- however the key is computed -- is never below the keep window.  A tail graph is
// keyed by the replay slot, not by rows, and is never swept.  Returns how many graphs it freed.
int Engine::prune_graphs(int live) {
    if (live - kKeepBandsBelow <= 0) return 0;   // no band sits below the first one
    const size_t recs = hyper::core::window_replay_slots(opt_.window, opt_.batch);
    std::vector<void*> dead;
    for (size_t il = 0; il < layers_.size(); ++il) {
        Layer& L = layers_[il];
        if (!head_sized_by_room((int) il)) continue;   // key 0 in every band: its graph is always live
        const int keep = live - kKeepBandsBelow;
        for (size_t i = 0; i < L.heads.size(); ++i) {
            if (L.heads[i] && (int) (i / recs) < keep) {
                dead.push_back(L.heads[i]);
                L.heads[i] = nullptr;
            }
        }
    }
    // A parked sequence is swept by its own position: a lagging sequence keeps the bands its rows still launch.
    int64_t lag = live;   // the shortest band any sequence stands in
    for (Seq& q : seqs_) {
        const int qlive = (int) std::min<int64_t>(band_of(q.pos + 1), live);
        const int keep = qlive - kKeepBandsBelow;
        lag = std::min<int64_t>(lag, qlive);
        for (size_t il = 0; il < q.heads.size() && il < layers_.size(); ++il) {
            if (!head_sized_by_room((int) il)) continue;
            for (size_t i = 0; i < q.heads[il].size(); ++i) {
                if (q.heads[il][i] && (int) (i / recs) < keep) {
                    dead.push_back(q.heads[il][i]);
                    q.heads[il][i] = nullptr;
                }
            }
        }
        for (auto it = q.passes.begin(); it != q.passes.end();) {
            if (it->second && pass_band(it->first) < keep) {
                dead.push_back(it->second);
                it = q.passes.erase(it);
            } else {
                ++it;
            }
        }
    }
    // step()'s rows heads are the bound sequence's map, but a row can be a lagging sequence's, so a key is stale
    // only below the shortest position any sequence stands at.
    const int keep_rows = (int) lag - kKeepBandsBelow;
    for (size_t il = 0; il < layers_.size(); ++il) {
        Layer& L = layers_[il];
        if (!head_sized_by_room((int) il)) continue;
        for (auto it = L.rows_heads.begin(); it != L.rows_heads.end();) {
            if (it->second && rows_band(it->first) < keep_rows) {
                dead.push_back(it->second);
                it = L.rows_heads.erase(it);
            } else {
                ++it;
            }
        }
    }
    const int keep_pass = live - kKeepBandsBelow;
    for (auto it = passes_.begin(); it != passes_.end();) {
        if (it->second && pass_band(it->first) < keep_pass) {
            dead.push_back(it->second);
            it = passes_.erase(it);
        } else {
            ++it;
        }
    }
    if (dead.empty()) return 0;
    // graphs_ owns every exec record() made.  A pointer leaves that list before it is destroyed, so the
    // destructor's loop (engine.cpp) never meets a graph this sweep already freed; no slot outside the ones swept
    // here holds a copy, because each exec is stored in exactly one slot.
    const std::unordered_set<void*> gone(dead.begin(), dead.end());
    graphs_.erase(std::remove_if(graphs_.begin(), graphs_.end(),
                                 [&](void* p) { return gone.count(p) != 0; }),
                  graphs_.end());
    for (void* p : gone) cudaGraphExecDestroy((cudaGraphExec_t) p);
    graph_freed_ += (int) gone.size();
    return (int) gone.size();
}

// TRIM_STACK (94c421f4cb): whole-pass graphs past the cap are a VRAM floor.  Evict least-recently-launched
// passes_ entries down to max_keep.  Called only from note_graphs(), on an idle stream (run()/step() synced
// first), so no exec being destroyed is in flight; bookkeeping follows prune_graphs' graphs_ pattern above.
void Engine::evict_pass_graphs(size_t max_keep) {
    if (max_keep == 0 || passes_.size() <= max_keep) return;
    std::vector<std::vector<int>> order;
    order.reserve(passes_.size());
    for (const auto& kv : passes_) order.push_back(kv.first);
    std::sort(order.begin(), order.end(), [&](const std::vector<int>& a, const std::vector<int>& b) {
        const auto ua = pass_used_.find(a), ub = pass_used_.find(b);
        return (ua == pass_used_.end() ? 0 : ua->second) < (ub == pass_used_.end() ? 0 : ub->second);
    });
    std::vector<void*> dead;
    for (size_t i = 0; i + max_keep < order.size(); ++i) {
        auto it = passes_.find(order[i]);
        if (it == passes_.end() || !it->second) continue;
        dead.push_back(it->second);
        passes_.erase(it);
        pass_used_.erase(order[i]);
    }
    if (dead.empty()) return;
    const std::unordered_set<void*> gone(dead.begin(), dead.end());
    graphs_.erase(std::remove_if(graphs_.begin(), graphs_.end(),
                                 [&](void* p) { return gone.count(p) != 0; }),
                  graphs_.end());
    for (void* p : gone) cudaGraphExecDestroy((cudaGraphExec_t) p);
    graph_freed_ += (int) gone.size();
}

// The line HYPER_QWEN4_GRAPH_LOG=1 prints: the execs alive, by kind, and the classed ones by the room() band they
// were sized for (heads and passes carry a band; a shared expert's graph and the logits tail do not).
std::string Engine::graph_summary(int freed) const {
    const size_t recs = hyper::core::window_replay_slots(opt_.window, opt_.batch);
    std::map<int, int> bands;   // room() band -> graphs recorded for it
    long heads = 0, tails = 0, passes = 0, shared = 0;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        const bool roomed = head_sized_by_room((int) il);
        for (size_t i = 0; i < L.heads.size(); ++i) {
            if (!L.heads[i]) continue;
            ++heads;
            if (roomed) ++bands[(int) (i / recs)];
        }
        for (const auto& kv : L.rows_heads) {
            if (!kv.second) continue;
            ++heads;
            if (roomed) ++bands[rows_band(kv.first)];
        }
        for (void* p : L.shared)
            if (p) ++shared;
        for (void* p : L.card_moe)
            if (p) ++shared;
        for (void* p : L.card_pre)
            if (p) ++shared;
        for (void* p : L.card_post)
            if (p) ++shared;
    }
    for (const Seq& q : seqs_) {
        for (size_t il = 0; il < q.heads.size() && il < layers_.size(); ++il) {
            const bool roomed = head_sized_by_room((int) il);
            for (size_t i = 0; i < q.heads[il].size(); ++i) {
                if (!q.heads[il][i]) continue;
                ++heads;
                if (roomed) ++bands[(int) (i / recs)];
            }
        }
        if (q.tail) ++tails;
        for (const auto& kv : q.passes)
            if (kv.second) ++passes;
    }
    if (tail_) ++tails;
    if (head_) ++tails;   // HYPER_QWEN4_HEAD_CAPTURE's graph is a tail of the same kind (capture_head)
    for (const auto& kv : passes_)
        if (kv.second) ++passes;
    std::string s = "alive " + std::to_string(graphs_.size()) + " (heads " + std::to_string(heads) + ", tails " +
                    std::to_string(tails) + ", passes " + std::to_string(passes) + ", shared " +
                    std::to_string(shared) + "), size classes {";
    bool first = true;
    for (const auto& it : bands) {
        int64_t room = int64_t(1024) << it.first;
        if (room > (int64_t) opt_.max_context) room = opt_.max_context;
        if (!first) s += ", ";
        first = false;
        s += std::to_string(room) + ":" + std::to_string(it.second);
    }
    s += "}";
    if (freed > 0) s += ", freed " + std::to_string(freed) + " (total " + std::to_string(graph_freed_) + ")";
    return s;
}

// Called on an idle stream at the top of run() and step().  Off, it is two cached bool reads.  On, it sweeps the
// stale bands and, when `report` (a call whose launches may be recorded, so not a prompt batch's), prints one line
// the first time a call runs in a new band -- the band a prompt read leaves the answer in.  A long read's leftover
// graphs then show up as a number instead of as VRAM nobody accounts for.
void Engine::note_graphs(int live, bool report) {
    const bool log = graph_log_on(), prune = graph_prune_on();
    if (trim_stack_) evict_pass_graphs(pass_graph_cap_);   // the cap runs even with log/prune off
    if (!log && !prune) return;
    const int freed = prune ? prune_graphs(live) : 0;
    if (!log || !report) return;
    if (freed == 0 && live == graph_reported_class_) return;   // one line a band, not one a token
    graph_reported_class_ = live;
    std::fprintf(stderr, "hyper: qwen4 graphs: %s\n", graph_summary(freed).c_str());
}

// n tokens from pos() through every layer.  The sequence is not longer for it: the caller says by how much.
void Engine::run(const int32_t* tokens, int n) {
    if (n < 1 || n > rows_) throw std::logic_error("eval takes 1 to max_rows() tokens");
    // HYPER_ENGINE_GUARD (2026-12-10): context-full check before launching, to prevent crashes.
    // The old throw was too late: the card had already started the work.  Now it returns false
    // so the serve loop can handle the context-full gracefully without a crash dump.
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    cover(pos_ + n);
    // HYPER_QWEN4_PLE_EARLY_ISSUE=1: this call's PLE rows start their read here, before the embed and layer 0,
    // so the pool works while the previous call's card work drains (the sync below) and the embed uploads.
    // One call, one span: `cover` is false, because a window may keep fewer rows than it fed and the next
    // call's positions are then its own.  Unset, the unit answers false and the issue stays at layer 0's
    // head, byte for byte.
    (void) ple_early_issue(tokens, n, false);

    // h_r_ and h_cpu_ may still be the source of the previous call's copies
    ck(cudaStreamSynchronize(cs(st_)), "eval");
    // The card is idle here: the one point a call can count the graphs it holds and free the bands the rows have
    // left behind, because no recorded graph is in flight (HYPER_QWEN4_GRAPH_LOG / HYPER_QWEN4_GRAPH_PRUNE, off).
    // A prompt batch's call records nothing (n > window), so it sweeps without printing the census.
    note_graphs(room_key(n), n <= opt_.window);
    fold_card_ids();   // the card's routing a call before, its copies ordered by the sync just made
    // HYPER_EXPERT_CACHE=v2: the token-window predictor proposes, for the call's first token, the experts the same
    // window routed last time.  It reads a host table only; no extra forward pass and no device copy.  It runs
    // before follow(), so a proposal can turn an expert into a stage candidate for this call.
    if (policy_ && cache_gen_ >= 2 && !block_pass_ && !spec_hold_) {
        policy_->context_begin(tokens, n);
        if (pred_context_) policy_->context_predict();
    }
    // Greedy answers have to be a function of the request alone: which experts take the GPU path and which the
    // CPU one decides a layer's sums to the last bit (the two paths add in different orders), so the cache's
    // state at the first layer may not depend on whether an upload happened to have finished.  Every expert on
    // its way arrives here, and the followers' arrivals are claimed, before the first token reads the cache.
    // The cost is the upload a window still waits for, a millisecond or so of a token: under 5% of one.
    // HYPER_FREEZE_EXPERTS holds the split still for the whole request instead: the request's first token
    // claims the arrivals and asks for the trades, and the tokens after it see the cache as it was then.
    // follow() above takes the arrivals it finds, so the freeze only has to keep the later ones from asking.
    if (n_swap_ > 0) {
        // R04: under HYPER_EXPERT_PREFETCH=1 a copy is waited on at the expert's point of use (moe()), never here,
        // so a copy still in flight does not hold the whole pass up.  The ordinary path keeps the deterministic
        // claim of every arrival before the first token reads the cache.
        if (!prefetch_on_) settle_swaps();
        follow(n < kStageRows ? n : 0);
    }
    // One pass per call: the experts this call routes are never a swap victim while it is in flight (Least-Stale).
    // follow() above used the pass before this one; begin_pass() starts the pass whose routing follows.
    if (policy_) policy_->begin_pass();
    // HYPER_QWEN4_LAYER_BANDS=1: the step boundary.  Admissions the previous step deferred are executed here,
    // with eviction allowed, before this step routes; inside the step no slot's owner changes.
    (void) band_begin_step();
    // HYPER_EXPERT_FLOOR: the bound sequence's last routed experts are re-marked now, in this pass's generation,
    // so the other sequences' eviction cannot take a set this one is about to route again.  With one sequence the
    // arm is off and this is one bool read.
    floor_remark(bound_);
    tok_ = tokens;
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const float scale = embed_scale();
    if (pass_) {   // a later card: the card before it left the rows
        std::memcpy(h_r_, pass_ + (size_t) (pos_ - pass_at_) * r_row, (size_t) n * r_row * sizeof(float));
    } else {
        for (int t = 0; t < n; ++t) {
            float* r = h_r_ + (size_t) t * r_row;
            if (!input(tokens[t], pos_ + t, r) && scale != 1.f)
                for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
    }
    if (n < kStageRows) copy2(h_r_, r_, n * (int) r_row, nullptr, nullptr, 0, st_);
    else ck(cudaMemcpyAsync(r_, h_r_, (size_t) n * r_row * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");

    // A token alone, or a window of guessed ones, hands the card the same launches every time, some thirty a
    // layer up to the router, and they cost this thread more than the card.  They are recorded once, a graph a
    // layer and a number of tokens, and replayed with one call.  Only for the layers that can be (Layer::fixed).
    // What a launch needs of the position it reads at at_; an attention over the rows so far is recorded again
    // when the rows outgrow what it was sized for (head_key()).  A prompt's few tokens are not a window: they
    // leave no snapshots of the recurrent state, so their launches are others.
    // A profile records events on this stream (and creates them), and an event inside a capture is illegal,
    // so while the profile is live for this call the groups run straight instead of being recorded.
    // decode_armed() is the decode window; wants(n) adds the every-call modes (HYPER_QWEN4_PROFILE=all/2,
    // where wants(n) is true for every n) that decode_armed() alone missed - a profiled call captured with
    // its Dev scopes inside invalidated the graph.  Off, wants(n) is false and this is the one bool read a
    // call it always was: the capture decision is unchanged byte for byte.
    const bool prof_decode = qwen4::Profile::get().decode_armed() || qwen4::Profile::get().wants(n);
    bool replay = opt_.graphs && !prof_decode && n <= opt_.window && (windowed_ || block_pass_ || n == 1) && !opt_.dump;
    for (int t = 0; t < n && replay; ++t) replay = !image_at(pos_ + t);
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");
    };
    if (replay) {   // a pair a token: a window's tokens may go one by one, each from its own
        for (int t = 0; t < n; ++t) {
            h_at_[2 * t] = pos_ + t;
            h_at_[2 * t + 1] = turn(pos_ + t);
        }
        copy2(h_at_, at_, n * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);
    }
    // A layer's launches around its routed experts.  up(): to its router's copy, with the shared expert behind it.
    // tail(): what the layer does with the experts' sum.  `rec` numbers the recording of m tokens' launches: a
    // call's tokens together are [0, window) by their number, and a half of a window comes after those, by the
    // window's tokens and which half it is.  Which tokens leave their state is the window's, so its halves' too.
    const size_t wn = (size_t) opt_.window, recs = hyper::core::window_replay_slots(opt_.window, opt_.batch);   // step()'s rows after
    const auto up = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        const size_t head = (size_t) head_key(il, m) * recs + rec;
        if (replay && L.fixed) replayed(L.heads, head, [&] { layer_head(L, il, m); });
        else layer_head(L, il, m);
        if (!L.moe || batched(L, m)) return;
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        if (replay) replayed(L.shared, rec, [&] { moe_shared(L, il, m); });
        else moe_shared(L, il, m);
    };
    const auto tail = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        dbg("ffn", il, fo_, n_embd_);
        const size_t key = rec + (size_t) tail_key(il, m) * recs;
        if (replay && L.fixed) replayed(L.tail, key, [&] { layer_tail(L, il, m); });
        else layer_tail(L, il, m);
    };

    // A window's tokens, with experts on the CPU, go through the layers together or in two halves, one behind
    // the other (halves_, which window() sets).  Together, the card's part of a layer and the CPU's take turns:
    // the card waits out the CPU's experts and the CPU the card's layer.  In halves each has work while the
    // other is busy: this thread does nothing but route a half and compute its experts, half after half, and
    // while it does, one of the experts' threads hands the card the other half: its experts' sum, the rest of
    // its layer and the next layer up to the router.  That half's scores are there when its turn comes again.
    //
    // The card's part of a layer takes about as long for two tokens as for one: it reads the layer's dense
    // weights once for all of them, and its launches are the same.  So a window is two halves and not a part a
    // token, which had the card read every layer once for each token.  Halves have the card read it twice where
    // the tokens together have it read once, and that is what the choice between the two turns on.
    //
    // A half's launches are the ones its tokens have in a call of their own, at their rows of the buffers
    // (shift_rows()), so each token comes out as it would alone.
    // A call that runs a layer more than once takes no half or whole-call path: those run each layer once.
    const bool looped = visits() != hi_ - lo_;
    if (n > 1 && windowed_ && !all_cached() && halves_ && !looped) {
        const int first[3] = {0, (n + 1) / 2, n};   // half k is the tokens [first[k], first[k + 1])
        const unsigned bits = snap_bits_;           // the window's tokens that leave the recurrent state
        int at = 0;
        // The buffers at half k's rows, and its share of the window's states.  Returns the half's tokens.
        const auto half = [&](int k) {
            shift_rows(first[k] - at);
            at = first[k];
            const int m = first[k + 1] - at;
            snap_bits_ = bits >> at & ((1u << m) - 1u);
            snap_at_ = snap_ + size_t(std::popcount(bits & ((1u << at) - 1u))) * rec_n_;
            ev_ = ev_row_[k];
            return m;
        };
        // Half k on from layer il, whose experts it has (-1: from its start), to the next router's copy.
        const auto go_on = [&](int k, int il, bool add) {
            const int m = half(k);
            const size_t rec = wn + 2 * (size_t) (n - 1) + (size_t) k;
            if (il >= 0) {
                if (add) moe_add(m);
                tail(il, m, rec);
            }
            for (int j = il < 0 ? lo_ : il + 1; j < hi_; ++j) {
                up(j, m, rec);
                if (layers_[(size_t) j].moe) break;
            }
        };
        const auto back = [&] {
            shift_rows(-at);
            at = 0;
            ev_ = ev_row_[0];
            snap_bits_ = bits;
            snap_at_ = snap_;
        };
        struct {
            int k = -1, il = -1;
            bool add = false;
        } late;   // the half whose experts are computed and that has not gone on
        std::exception_ptr failed;
        // Built once, not once a layer and a half: the capture is by reference, so one object stands for every
        // (layer, half) and the halves path stops allocating a std::function on the token path.  k_now carries
        // which half it is; the call is synchronous inside moe(), so the loop cannot race the set.
        int k_now = 0;
        const std::function<void()> other = [&] {
            try {
                if (split_) cudaSetDevice(device_);
                go_on(late.k, late.il, late.add);
                half(k_now);
            } catch (...) {
                failed = std::current_exception();
            }
        };
        try {
            for (int k = 0; k < 2; ++k) go_on(k, -1, false);
            for (int il = lo_; il < hi_; ++il) {
                Layer& L = layers_[(size_t) il];
                if (!L.moe) continue;
                for (int k = 0; k < 2; ++k) {
                    // by another thread while this one computes: it must leave the rows as it found them
                    k_now = k;
                    const int m = half(k);
                    const bool add = moe(L, il, m, late.k >= 0 ? &other : nullptr);
                    if (failed) std::rethrow_exception(failed);
                    late = {k, il, add};
                }
            }
            if (late.k >= 0) go_on(late.k, late.il, late.add);
        } catch (...) {
            back();
            throw;
        }
        back();
        return;
    }
    // The routed experts on the card alone, when every one of them is in VRAM: recorded too, once a layer has
    // shown it routes there (Layer::card).
    const bool card = n < kStageRows && card_moe(n);
    // HYPER_QWEN4_GRAPH_SPLIT: whether this pass's mixed layers take the two-graph cut.  kSingle leaves every
    // path below exactly as it was; the decision is made once, after the facts are read, and used both here and
    // by the pass-plan gate further down.
    qwen4::graph_split::Cut split_cut = qwen4::graph_split::Cut::kSingle;
    const auto on_card = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        if (!card) return false;
        if (replay && L.card == 1) {
            replayed(L.card_moe, rec, [&] { moe_card(L, il, m); });
            // A replayed graph cannot be given a copy of its own routing: issue it after the launch, on the same
            // stream, where the graph's route_card() has already written d_ids_.
            if (card_learn_now_ && h_card_ids_) {
                const size_t cap = (size_t) kStageRows * (size_t) n_used_;
                ck(cudaMemcpyAsync(h_card_ids_ + (size_t) il * cap, d_ids_, (size_t) (m * n_used_) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "card routing");
                card_pending_ = m;
            }
        } else if (replay && L.card == 2 && split_cut == qwen4::graph_split::Cut::kTwo && !card_split_poisoned_) {
            // The two-graph cut's capture site (HYPER_QWEN4_GRAPH_SPLIT, runtime/engine/graph_split.hpp): plan's
            // host work runs first, the pre body is one graph (route_card through moe_sum, the landed event
            // inside it), the host seam runs between the launches, and the post body is a second graph (moe_add)
            // launched only when the seam found a miss.  A plan that refuses falls back to today's body.
            // The C-1 probe runs before the plan, so it sees the call that would make the first pre graph, and its
            // thrown-away capture can neither fill nor poison a real slot.  A failed probe already ran this call
            // through moe_card_eager(); the poison word says so, and nothing below may record.
            const bool probe_rerouted = moe_card_probe(L, il, m);
            if (card_split_poisoned_) {
                if (!probe_rerouted) return false;
            } else {
                const CardCut pc = moe_card_plan(L, il, m);
                if (pc != CardCut::kMixed) {
                    if (!moe_card_eager(L, il, m)) return false;
                } else {
                    if (L.card_pre.size() <= rec) L.card_pre.resize(rec + 1, nullptr);
                    if (!L.card_pre[rec]) L.card_pre[rec] = record([&] { moe_card_pre(L, il, m, CardCut::kMixed); });
                    // moe_card_pre() refuses before it enqueues anything and sets L.card = 0; moe.cpp's moe_card()
                    // takes moe_card_eager() at exactly that point.  The recording it left is empty, so its slot is
                    // dropped (graphs_ still owns the exec) and this layer keeps today's body, moe() + moe_add().
                    if (L.card == 0) {
                        L.card_pre[rec] = nullptr;
                        return false;
                    }
                    ck(cudaGraphLaunch((cudaGraphExec_t) L.card_pre[rec], cs(st_)), "graph split pre");
                    // The routing's copy-back cannot live in a capture (recording_ is true when the graph is made,
                    // and a replay never re-runs the host branch), so it is issued here, after the pre launch.
                    if (card_learn_now_ && h_card_ids_) {
                        const size_t cap = (size_t) kStageRows * (size_t) n_used_;
                        ck(cudaMemcpyAsync(h_card_ids_ + (size_t) il * cap, d_ids_,
                                           (size_t) (m * n_used_) * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
                           "card routing");
                        card_pending_ = m;
                    }
                    const int n_miss = moe_card_seam(L, il, m);
                    if (n_miss > 0) {
                        if (L.card_post.size() <= rec) L.card_post.resize(rec + 1, nullptr);
                        if (!L.card_post[rec]) L.card_post[rec] = record([&] { moe_card_post(m); });
                        ck(cudaGraphLaunch((cudaGraphExec_t) L.card_post[rec], cs(st_)), "graph split post");
                    }
                }
            }
        } else if (!moe_card(L, il, m)) {
            return false;
        }
        stats_.gpu_experts += m * n_used_;
        return true;
    };
    // Once every layer has shown that, a call's layers are one recording: on an RTX 5090 the card waited 2 to 4
    // microseconds from one layer's recording to the next, four of them a layer.  A call that copies its routing
    // back takes the per-layer path, so each layer's copy follows its own launch.
    bool whole = card && replay && !looped && !card_learn_now_;
    for (int il = lo_; il < hi_ && whole; ++il) {
        const Layer& L = layers_[(size_t) il];
        whole = L.fixed && (!L.moe || L.card == 1);
    }
    // HYPER_QWEN4_GRAPH_SPLIT=1 (off by default): ask where this pass's capture could be cut at the router,
    // so the host's CPU experts run between a pre graph and a post graph instead of costing the pass the
    // capture it cannot have while any expert is served on the CPU.  The facts are the lanes card_moe() just
    // chose; the decision returns today's single capture and names the blocker that keeps it single
    // (graph_split.hpp: the mixed lane's host seam is inside moe_card()).  With the arm off this is skipped
    // and nothing below moves; with it on the pass still records exactly today's graph, because a plan that
    // reported a two-graph cut could only withhold the single recording, never bake host work into one.
    if (qwen4::graph_split::armed()) {
        qwen4::graph_split::PassFacts facts;
        facts.rows = n;
        facts.block = block_pass_;
        facts.split = split_moe_;
        facts.split_stage = split_stage_ != nullptr;
        facts.dump = opt_.dump;
        facts.cache_bias = opt_.cache_bias > 0.f;
        for (int il = lo_; il < hi_; ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe) continue;
            ++facts.moe_layers;
            if (L.card == 2) ++facts.mixed_layers;
            else if (L.card != 1) ++facts.host_layers;
        }
        const qwen4::graph_split::Plan split = qwen4::graph_split::plan(facts);
        split_cut = split.cut;
        whole = whole && split.cut == qwen4::graph_split::Cut::kSingle;
        // The arm reports the boundary once a thread, so an A/B run says which side it took in its own log instead
        // of looking like a silent no-op (the CAPTURE_MISS precedent).  Nothing prints with the arm off.
        static thread_local bool told = false;
        if (!told) {
            told = true;
            if (split.cut == qwen4::graph_split::Cut::kTwo) {
                std::fprintf(stderr, "hyper: qwen4 graph split: two graphs, pre end %s; post start %s\n",
                             split.pre_end, split.post_start);
            } else if (split.blocker[0] != '\0') {
                std::fprintf(stderr, "hyper: qwen4 graph split: single, blocker: %s\n", split.blocker);
            }
        }
    }
    // A block of guesses is recorded whole or not at all: a layer's own recordings are a window's, of other kernels.
    if (block_pass_ && !whole) replay = false;
    if (whole) {
        std::vector<int>& key = pass_key_scratch();   // reused: the pass key is rebuilt every call
        key.clear();
        key.push_back(block_pass_ ? -n : n);
        for (int il = lo_; il < hi_; ++il) key.push_back(head_key(il, n));
        void*& pass = passes_[key];
        if (!pass)
            pass = record([&] {
                for (int il = lo_; il < hi_; ++il) {
                    Layer& L = layers_[(size_t) il];
                    layer_head(L, il, n);
                    if (!L.moe) continue;
                    moe_shared(L, il, n);
                    moe_card(L, il, n);
                    layer_tail(L, il, n);
                }
            });
        if (trim_stack_) pass_used_[key] = ++pass_clock_;
        ck(cudaGraphLaunch((cudaGraphExec_t) pass, cs(st_)), "layer graph");
        for (int il = lo_; il < hi_; ++il) stats_.gpu_experts += layers_[(size_t) il].moe ? n * n_used_ : 0;
        return;
    }
    for (int il = lo_, v = 0; v < visits(); ++v, il = next_layer(il)) {
        visit_ = v;
        Layer& L = layers_[(size_t) il];
        up(il, n, (size_t) n - 1);
        if (!L.moe) continue;
        if (batched(L, n)) moe_rows(L, il, n);
        else if (!on_card(il, n, (size_t) n - 1) && moe(L, il, n)) moe_add(n);
        tail(il, n, (size_t) n - 1);
    }
}

// A row a sequence.  A layer's head is the sequence's own: its row of the buffers (shift_rows()) with the sequence
// bound, recorded and replayed by sequence and row (the sequence's Layer::heads).  The router's copy, the experts
// and the layer's tail take the rows together, as a call of n tokens does: an expert two sequences route to is
// read once for both.  The draft block is not run: a sequence that guesses again later finds its block's rows of
// these tokens missing, which makes its guesses worse and its tokens no different.  On several cards each takes the
// rows from the one before it, a row a sequence in the same order (pass_ from its start), and the last one gives the
// logits.
void Engine::step(const int* seqs, const int32_t* tokens, int n) { step(seqs, tokens, n, nullptr); }

bool Engine::steps_guesses() const {
    // The rule lives in runtime/engine/guesses_gate.hpp so the host test can read it.  The batched-head
    // arm is not a term: it refuses PLE and every lane but the sparse-QSA arm, and with it false step()
    // takes the per-row head for every row, which is exact.  Only the batched head is given up.
    return qwen4::engine::guesses_gate(opt_.batch_mtp, draft_, step_h_ != nullptr, block_guess_,
                                       next_ != nullptr, pass_ != nullptr, rec_n_ == 0, rows_snaps(),
                                       step_snap_ != nullptr)
        .ok();
}

void Engine::step(const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    if (n < 1 || n > std::min(rows_, sequences())) throw std::logic_error("step takes 1 to sequences() tokens");
    if (guesses) {
        const auto gate = qwen4::engine::guesses_gate(opt_.batch_mtp, draft_, step_h_ != nullptr,
                                                      block_guess_, next_ != nullptr, pass_ != nullptr, rec_n_ == 0,
                                                      rows_snaps(), step_snap_ != nullptr);
        if (!gate.ok()) throw std::logic_error("step: guesses need " + gate.missing());
    }
    if (!step_seqs_.empty()) throw std::logic_error("step: the rows of the step before are not kept yet (keep_step())");
    // HYPER_ENGINE_GUARD (2026-12-10): context check before launching step.
    // Prevents crash when context is full: return early instead of launching empty steps.
    OnCard here(device_, split_);
    end_read();
    const int home = bound_;
    const auto use = [&](int s) { hold(s); };
    // the rows: each sequence's token, then its guess when it has one.  rseq tags every row with the sequence it
    // belongs to, so a step may mix sequences and every per-row loop below binds the row's own sequence, never the
    // one the step started from.
    std::vector<int>& rseq = step_seqs_scratch();   // reused across steps: one allocation, not one a step
    std::vector<int32_t>& rtok = step_toks_scratch();
    std::vector<int64_t>& at = step_at_scratch();
    std::vector<float*>& rsnap = step_snap_scratch();
    rseq.clear();
    rtok.clear();
    at.clear();
    rsnap.clear();
    for (int i = 0; i < n; ++i) {
        if (seqs[i] < 0 || seqs[i] >= sequences() || std::count(seqs, seqs + i, seqs[i]))
            throw std::logic_error("step: no such sequence, or one twice");
        use(seqs[i]);
        const int m = guesses && guesses[i] >= 0 ? 2 : 1;
        if (pos_ + m > opt_.max_context)
            throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
        cover(pos_ + m);
        for (int j = 0; j < m; ++j) {
            rseq.push_back(seqs[i]);
            rtok.push_back(j ? guesses[i] : tokens[i]);
            at.push_back(pos_ + j);
            rsnap.push_back(m == 2 && j == 0 && step_snap_ ? step_snap_ + (size_t) seqs[i] * rec_n_ : nullptr);
        }
    }
    const int R = (int) rseq.size();
    if (R > rows_) throw std::logic_error("step: more rows than a call takes");

    ck(cudaStreamSynchronize(cs(st_)), "step");
    // As run() does once a call: the step's rows end at their own positions, and its band is the longest of them.
    {
        int live = 0;
        for (int i = 0; i < R; ++i) live = std::max(live, band_of(at[(size_t) i] + 1));
        note_graphs(live, true);
    }
    fold_card_ids();   // the card's routing a call before, its copies ordered by the sync just made
    // step()'s guesses are not written tokens: the policy captures the routing and keeps its clock still, and
    // keep_step() feeds the rows each sequence keeps, once.
    struct SpecEnd {
        bool& hold;
        bool& capture;
        bool on;
        ~SpecEnd() {
            if (on) {
                hold = false;
                capture = false;
            }
        }
    } spec_end{spec_hold_, spec_capture_, guesses != nullptr};
    if (guesses) {
        spec_hold_ = true;
        spec_capture_ = policy_ != nullptr && n_swap_ > 0;
        spec_rows_ = R;
        spec_valid_ = false;
        if (spec_capture_) {
            const size_t need = layers_.size() * (size_t) R * (size_t) n_used_;
            if (spec_ids_.size() < need) spec_ids_.assign(need, -1);
            else std::fill(spec_ids_.begin(), spec_ids_.begin() + (ptrdiff_t) need, -1);
        }
    }
    if (n_swap_ > 0) follow(R);
    // One pass per step: the experts these rows route are never a swap victim while the step is in flight
    // (Least-Stale), as run() does once a call.  follow() above used the pass before this one.  step() runs its
    // own layer loop and never calls run(), and a later card's engine has its own policy, so this is once per
    // token of a sequence.
    if (policy_) policy_->begin_pass();
    // HYPER_QWEN4_LAYER_BANDS=1: the step boundary, as run() has one.  Deferrals from the token before are
    // executed here with eviction allowed; nothing changes an owner inside this step.
    (void) band_begin_step();
    // HYPER_EXPERT_FLOOR: re-mark every sequence in this step before its rows route.  begin_pass() has opened a
    // fresh generation, so one call a sequence (not a row) puts that worker's own last working set under the
    // existing in-use rule for the whole step; other sequences' eviction then cannot take it.
    for (int i = 0; i < R; ++i)
        if (!std::count(rseq.begin(), rseq.begin() + i, rseq[(size_t) i])) floor_remark(rseq[(size_t) i]);
    tok_ = rtok.data();
    windowed_ = false;
    snap_bits_ = 0;
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const float scale = embed_scale();
    if (pass_) std::memcpy(h_r_, pass_, (size_t) R * r_row * sizeof(float));   // a later card
    for (int i = 0; i < R; ++i) {
        use(rseq[(size_t) i]);
        float* r = h_r_ + (size_t) i * r_row;
        if (!pass_) {
            if (!input(rtok[(size_t) i], at[(size_t) i], r) && scale != 1.f)
                for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
        h_at_[2 * i] = at[(size_t) i];
        h_at_[2 * i + 1] = turn(at[(size_t) i]);
    }
    copy2(h_r_, r_, R * (int) r_row, nullptr, nullptr, 0, st_);
    copy2(h_at_, at_, R * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);

    const size_t wn = (size_t) opt_.window, recs = hyper::core::window_replay_slots(opt_.window, opt_.batch), rec = (size_t) R - 1;
    // A profile's events cannot be recorded inside a capture: step()'s groups run straight while the
    // profile is live for this step - decode_armed() for the decode window, wants(R) for the every-call
    // modes (all/2: wants is true for every row count) that decode_armed() alone missed.  Off, wants(R) is
    // false and this is the same bool the engine always read.
    const bool replay = opt_.graphs && !qwen4::Profile::get().decode_armed() && !qwen4::Profile::get().wants(R) && !opt_.dump;
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");
    };
    const bool card = R < kStageRows && card_moe(R);
    // HYPER_QWEN4_GRAPH_SPLIT: the pass-level cut, read once here before the layer loop, exactly as run() asks it
    // (graph_split.hpp, plan()).  The facts are the lanes card_moe() just chose; with the arm off this block is
    // skipped and split_cut stays kSingle, so every path below is today's, byte for byte.
    qwen4::graph_split::Cut split_cut = qwen4::graph_split::Cut::kSingle;
    if (qwen4::graph_split::armed()) {
        qwen4::graph_split::PassFacts facts;
        facts.rows = R;
        facts.block = block_pass_;
        facts.split = split_moe_;
        facts.split_stage = split_stage_ != nullptr;
        facts.dump = opt_.dump;
        facts.cache_bias = opt_.cache_bias > 0.f;
        for (int il = lo_; il < hi_; ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe) continue;
            ++facts.moe_layers;
            if (L.card == 2) ++facts.mixed_layers;
            else if (L.card != 1) ++facts.host_layers;
        }
        split_cut = qwen4::graph_split::plan(facts).cut;
    }
    // each row's sequence, position and snapshot, for the architecture and the MoE floor: the MoE path needs the
    // row's sequence even when the head is not batched, so rows_of_ is published for the whole step.
    std::vector<Row>& rows = step_rows_scratch();
    rows.clear();
    for (int i = 0; i < R; ++i) rows.push_back({rseq[(size_t) i], at[(size_t) i], rsnap[(size_t) i]});
    struct Clear {
        const Row*& p;
        ~Clear() { p = nullptr; }
    } clear{rows_of_};
    n_rows_of_ = R;
    // S4a (qwen4-upstream/verify-s4-device-tables-design.md sections 2-3): fill the
    // device row table from the host Row state built above, before any record below (S3's whole-window
    // graphs, S2's one-call head, S1's two-graph cut are the capture sites S4b will read it from).
    // Design producer: "step() after rseq/at/rsnap built ... and before any record: pack host row_table
    // from rseq/at/rsnap, one H2D copy2 on st_ (like h_at_ above)".  Layout is "4xuint64 = 32B/row"
    // (engine.hpp RowTabRow); S4a filled pos+seq_id, S4c words 2-3 (snap_offset and snap_bit).  Sizing is the
    // design's: "table alloc must bound by rows_ (4096) not verify width: 4096 rows *32B=128KiB
    // row_table ... allocate rows_-sized once, upload R rows/step", with rows_ itself
    // min(prompt_batch, max_context) at load (load/alloc.cpp).  The allocation is immortal - dmalloc()'d
    // once at the first armed step, sized by the load-final rows_, never realloc'd ("allocation must be
    // immortal (load-time dmalloc, never realloc; grow = new graph key)") - so its base is the stable
    // base a capture may bake from S4b on.  S4b reads seq/pos from it in graphs.cpp; S4c's gdn_fused_tab()
    // reads words 2-3 (snap_offset, snap_bit) on the card.  The arm is the existing
    // HYPER_QWEN4_GRAPH_SPLIT (graph_split.hpp): off, this block does not run - zero alloc, zero fill.
    if (qwen4::graph_split::armed()) {
        if (d_rowtab_ == nullptr) {
            d_rowtab_ = (RowTabRow*) dmalloc((size_t) rows_ * sizeof(RowTabRow), "step row table");
            h_rowtab_ = (RowTabRow*) hmalloc((size_t) rows_ * sizeof(RowTabRow), "pinned memory");
            rowtab_rows_ = rows_;
        }
        if (rowtab_rows_ < R)
            throw std::logic_error("step: S4a row table holds " + std::to_string(rowtab_rows_) +
                                   " rows, this step has " + std::to_string(R) +
                                   "; the table is never grown (design section 3), a bigger one is a new table");
        for (int i = 0; i < R; ++i) {
            RowTabRow& t = h_rowtab_[i];
            const Row& row = rows[(size_t) i];
            t.seq = (uint64_t) (uint32_t) row.seq;
            t.pos = (uint64_t) row.pos;
            // S4c (design section 4): "snap_offset+bit in row_table, gdn reads per-row; removes B3".  A row's
            // snapshot slot is its sequence's place in step_snap_ (rsnap[i] = step_snap_ + seq*rec_n_), so
            // word2 is the sequence id and -1 says the row leaves none; word3 bit 0 is the row's snap bit,
            // with the sequence id beside it (word0 keeps the full id).
            t.snap = row.snap != nullptr ? (uint64_t) (uint32_t) row.seq : ~0ull;
            t.packed = (row.snap != nullptr ? 1ull : 0ull) | ((uint64_t) (uint32_t) row.seq << 1);
        }
        copy2(h_rowtab_, d_rowtab_, R * (int) (sizeof(RowTabRow) / sizeof(uint32_t)), nullptr, nullptr, 0, st_);
    }
    // S4d slice D2 (qwen4-upstream/s4d-attention-device-read-design.md, the same-step fill
    // invariant): publish the Row list only now, after this step's row-table upload has been enqueued on st_.
    // A consumer that sees rows_of_ non-null therefore knows the table it reads was filled from exactly these
    // rows in this step, and the copy2 above is stream-ordered ahead of every launch, so no pointer to rows
    // whose words are not yet uploaded can be observed.  The arm-off path publishes here too; with no table the
    // D1 gate's table term is null and every consumer keeps today's host path byte for byte.  Any proof fail
    // at a consumer is that same null path.
    rows_of_ = rows.data();
    // S4b (design section 4): "seq_table (state/KV base per seq) for GDN+attention; removes B1. Fallback if
    // seq_buf offset not buffer-uniform: refuse rows_cross / multi-seq steps to per-row head." Producer:
    // seqtab_publish() in kv.cpp (bind()/hold() via park_bound()/take_bound(), version++ there). Consumer
    // here: under the S4a gate (HYPER_QWEN4_GRAPH_SPLIT on, both tables live) the captured-head decisions
    // below read seq/pos from the row table's pinned staging (filled from the published rows above, uploaded
    // to the device table) instead of host rseq/at; any gate fail keeps today's rseq/at path byte for byte,
    // and a rows_cross step keeps today's per-row head (the !s4b_cross terms on S3 and S2 below). Snap
    // stays host: design S4b carries no snap words (words 2-3 reserved, S4c owns snap_offset+bit), so
    // rsnap/snap_at_/snap_bits_ below are untouched. Kernels reading the device tables is S4c+.
    const bool s4b = qwen4::graph_split::armed() && d_rowtab_ != nullptr && d_seqtab_ != nullptr && h_rowtab_ != nullptr;
    bool s4b_cross = false;  // rows_cross over the table's seq words: any row naming another sequence
    if (s4b)
        for (int i = 1; i < R; ++i)
            if (h_rowtab_[(size_t) i].seq != h_rowtab_[0].seq) s4b_cross = true;
    // S3 (qwen4-upstream/verify-window-graph-design.md): one whole-window graph, the
    // all-resident lane only.  This is run()'s whole-pass gate extended to step()'s rows: when every layer can
    // be recorded (Layer::fixed) and every MoE layer's routed experts are all in VRAM (L.card == 1), a step is
    // two graphs - every layer below layer 1 - with layer 1's PLE gather, which reads the call's own token ids
    // on the host and so cannot live in a capture, run eager between their launches on the same stream.  It is
    // the only shape a step can take as one launch a segment; today's path launches a head, a shared expert, the
    // card's experts and a tail a layer.
    //
    // Every other case is today's per-group path byte for byte: the arm off (HYPER_QWEN4_GRAPH_SPLIT, off by
    // default), no replay, a capture already open, a block pass, a step whose rows are not one sequence (a
    // recording bakes that sequence's KV and state bases, B1), a row without the one sequence's snapshot place
    // (B3, and a two-row one-sequence step is the guess window), a host or mixed MoE layer (L.card != 1), a layer
    // that is not fixed other than layer 1 under the PLE gather (B4), a graph with no split to cut at (no PLE
    // gather, or layer 1 outside this pass), the routing learn copy (B8), and R < 2 (one row is not a window, and
    // run()'s per-layer replay already covers it).  Layer 1 is named, not tested for the PLE: the layer is the
    // one qwen4::layer_replays() holds back for the gather (loader.cpp), so with the PLE off layer 1 is fixed and
    // this gate simply keeps today's path.
    int window_split = -1;   // the one layer whose head a recording cannot hold: layer 1 with its PLE gather
    bool window_whole = qwen4::graph_split::armed() && replay && !recording_ && !block_pass_ && card &&
                        !card_learn_now_ && R > 1 && rsnap[0] != nullptr && !s4b_cross;
    for (int i = 1; i < R && window_whole; ++i)
        if (rseq[(size_t) i] != rseq[0]) window_whole = false;
    for (int il = lo_; il < hi_ && window_whole; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.fixed) {
            if (il == 1 && window_split < 0) window_split = il;
            else window_whole = false;
        }
        if (L.moe && L.card != 1) window_whole = false;
    }
    window_whole = window_whole && window_split > lo_;   // a pre graph must have a layer in it
    if (window_whole) {
        // The one sequence's snapshot place and bit, as the batched head sets them: gdn() takes one base for a
        // whole call and sets a bit a row, so both graphs bake the place and set only the first row's bit, and the
        // eager layer-1 head below sees the same.  They are set before the records: a recording bakes the bit it
        // is made with.  A two-row one-sequence step is always the guess window, so every replay of this key has
        // the same place and the same bit.
        snap_at_ = rsnap[0];
        snap_bits_ = 1u;
        std::vector<int>& key = pass_key_scratch();   // reused: both graphs' keys are rebuilt every call
        // The pre graph: every layer below the split, head through tail.
        key.clear();
        key.push_back(kStepWindowPre - R);
        for (int il = lo_; il < window_split; ++il) key.push_back(head_key(il, R));
        void*& pre = passes_[key];
        if (!pre)
            pre = record([&] {
                for (int il = lo_; il < window_split; ++il) {
                    Layer& L = layers_[(size_t) il];
                    layer_head(L, il, R);
                    if (L.moe) {
                        moe_shared(L, il, R);
                        moe_card(L, il, R);
                    }
                    layer_tail(L, il, R);
                }
            });
        if (trim_stack_) pass_used_[key] = ++pass_clock_;
        // The post graph: the split layer's experts and tail, then every layer after it, head through tail.
        key.clear();
        key.push_back(kStepWindowPost - R);
        for (int il = window_split; il < hi_; ++il) key.push_back(head_key(il, R));
        void*& post = passes_[key];
        if (!post)
            post = record([&] {
                for (int il = window_split; il < hi_; ++il) {
                    Layer& L = layers_[(size_t) il];
                    if (il != window_split) layer_head(L, il, R);   // the split layer's head ran eager between
                    if (L.moe) {
                        moe_shared(L, il, R);
                        moe_card(L, il, R);
                    }
                    layer_tail(L, il, R);
                }
            });
        if (trim_stack_) pass_used_[key] = ++pass_clock_;
        ck(cudaGraphLaunch((cudaGraphExec_t) pre, cs(st_)), "step window graph");
        // Layer 1's PLE gather reads this call's token ids on the host, so its head runs here, between the two
        // launches, on the same stream: today's eager head for that one layer, one call over the step's rows,
        // which are one sequence's and contiguous from the first row's position (run() feeds a window the same
        // way).  It is not captured, so recording_ is left as it is and the head reads the host position.
        pos_ = at[0];
        layer_head(layers_[(size_t) window_split], window_split, R);
        // Today's per-row loop leaves the last row's position behind; keep that, so nothing after the loop reads a
        // different pos_ than the path it replaces.
        pos_ = at[(size_t) R - 1];
        ck(cudaGraphLaunch((cudaGraphExec_t) post, cs(st_)), "step window graph");
        snap_bits_ = 0;
        snap_at_ = nullptr;
        for (int il = lo_; il < hi_; ++il) stats_.gpu_experts += layers_[(size_t) il].moe ? R * n_used_ : 0;
    }
    // Today's per-group path: unchanged, and the only path unless the arm above took the whole window.
    if (!window_whole)
    for (int il = lo_; il < hi_; ++il) {
        Layer& L = layers_[(size_t) il];
        // S2 (qwen4-upstream/verify-window-graph-design.md): the one-call head of
        // HYPER_QWEN4_BATCH_HEADS is recorded into its own slot, Layer::rows_heads, when the design's capture
        // conditions hold - "QSA=2 only" (batch_heads() is exactly the arm on, qsa_mode_ == 2, no decode profile
        // and an indexer pool: the one lane where the one call is exact), R > 1, the per-row head's own
        // replay && L.fixed law, no "row.snap" ("First cut accepts rows with no snapshot and falls back ... for
        // any row.snap"), and no capture already open.  The key is {R, then {sequence, head_key(il,R), snap id} a
        // row} (rows_band()'s shape), so a step re-records once per row list and band and replays with one launch.
        // Anything else is today's eager one-call head.
        if (batch_heads() && R > 1 && !s4b_cross) {  // S4b fallback: rows_cross/multi-seq -> per-row head below
            // HYPER_QWEN4_BATCH_HEADS=1: one head call for the whole step (R > 1; a single row keeps the
            // recorded per-row head, which bakes that one row's sequence correctly).  recording_ makes the head
            // read each row's position and rotary turn from at_ (the step's own rows) instead of counting up from
            // one sequence's pos, so a capture bakes the positions as a pointer, never as a value.  One sequence's
            // rows are its token and its guess: gdn() takes one snapshot base for a whole call, so point it at the
            // first row's slot (keep_step() restores it when the guess is wrong); rows of several sequences carry
            // their own snap through Row and gdn() writes each of them itself.
            bool one_seq = true;
            for (int i = 1; i < R; ++i)
                if (rseq[(size_t) i] != rseq[0]) one_seq = false;
            const auto eager_head = [&] {
                struct Eager {
                    bool& r;
                    bool was;
                    ~Eager() { r = was; }
                } eager{recording_, recording_};   // a head run outside a capture still reads at_, not pos_
                recording_ = true;
                snap_at_ = one_seq ? rsnap[0] : nullptr;
                snap_bits_ = snap_at_ ? 1u : 0u;
                layer_head(L, il, R);
                snap_bits_ = 0;
            };
            bool rows_capture = replay && L.fixed && !recording_;
            // S2/S4: with the S4 gate on (HYPER_QWEN4_GRAPH_SPLIT armed and the device row table live, the same
            // read S4a makes), the key also carries each row's published snap words (word2 offset, word3
            // bit|seq).  The captured head's GDN reads the device row table per row (S4c), so a snap that moves
            // must recapture rather than replay a head baked against the old snap.  Any gate fail keeps today's
            // key exactly: seq, head_key and the single 0 snap id below.
            const bool snap_key = qwen4::graph_split::armed() && d_rowtab_ != nullptr && h_rowtab_ != nullptr;
            std::vector<int>& key = rows_key_scratch();
            key.clear();
            key.push_back(R);
            for (int i = 0; i < R && rows_capture; ++i) {
                rows_capture = rsnap[(size_t) i] == nullptr;   // any row with a snapshot keeps the eager head
                key.push_back(s4b ? (int) (uint32_t) h_rowtab_[(size_t) i].seq : rseq[(size_t) i]);  // S4b: seq from row table
                key.push_back(head_key(il, R));
                key.push_back(0);   // the snap id: a row carrying one never reaches the slot
                if (snap_key) {     // S2/S4: the snap words too, so a snap change recaptures this head
                    key.push_back((int) (uint32_t) h_rowtab_[(size_t) i].snap);
                    key.push_back((int) (uint32_t) h_rowtab_[(size_t) i].packed);
                }
            }
            if (rows_capture) {
                snap_at_ = nullptr;
                snap_bits_ = 0;
                void*& made = L.rows_heads[key];
                if (!made) made = record([&] { layer_head(L, il, R); });
                ck(cudaGraphLaunch((cudaGraphExec_t) made, cs(st_)), "layer graph");
            } else {
                eager_head();
            }
        } else {
            // One row at a time, each with its own sequence bound: the head's attention rows, recurrent state and
            // recorded launch belong to that sequence (heads is parked and taken with it), so a step's rows from
            // different sequences each read and write their own buffers at their own position.
            for (int i = 0; i < R; ++i) {
                use(s4b ? (int) (uint32_t) h_rowtab_[(size_t) i].seq : rseq[(size_t) i]);  // S4b: seq/pos from row table
                shift_rows(i);
                pos_ = s4b ? (int64_t) h_rowtab_[(size_t) i].pos : at[(size_t) i];
                // A row bound to a sequence that carries a guess leaves that sequence's recurrent snapshot through
                // the same place/bit the window path uses (Qwen4::gdn() reads snap_at_/snap_bits_); the row's place
                // is the sequence's slot (rsnap[i]), so keep_step() can undo a rejected guess. It runs straight
                // because a recorded head baked the pointer and bit it was made with, and a sequence's slot is not
                // where another sequence's row left it. A row without a snapshot replays exactly as before.
                float* snap = rsnap[(size_t) i];
                snap_at_ = snap;
                snap_bits_ = snap ? 1u : 0u;
                const size_t head = (size_t) head_key(il, 1) * recs + 3 * wn + (size_t) i;
                if (replay && L.fixed && !snap) replayed(L.heads, head, [&] { layer_head(L, il, 1); });
                else layer_head(L, il, 1);
                snap_bits_ = 0;   // the step's rows leave nothing else; matches the value set before the loop
                shift_rows(-i);
                pos_ = s4b ? (int64_t) h_rowtab_[(size_t) i].pos : at[(size_t) i];
            }
        }
        if (!L.moe) continue;
        if (batched(L, R)) {
            moe_rows(L, il, R);
        } else {
            ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            if (replay) replayed(L.shared, rec, [&] { moe_shared(L, il, R); });
            else moe_shared(L, il, R);
            if (card && L.card == 1 && replay) {
                replayed(L.card_moe, rec, [&] { moe_card(L, il, R); });
                if (card_learn_now_ && h_card_ids_) {
                    const size_t cap = (size_t) kStageRows * (size_t) n_used_;
                    ck(cudaMemcpyAsync(h_card_ids_ + (size_t) il * cap, d_ids_, (size_t) (R * n_used_) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, cs(st_)),
                       "card routing");
                    card_pending_ = R;
                }
                stats_.gpu_experts += R * n_used_;
            } else if (card && L.card == 2 && replay && split_cut == qwen4::graph_split::Cut::kTwo &&
                       !card_split_poisoned_ && !recording_) {
                // The two-graph cut's step capture site (HYPER_QWEN4_GRAPH_SPLIT, runtime/engine/graph_split.hpp),
                // the same plan -> pre -> seam -> post run()'s on_card takes, keyed by the step region's row count.
                // The pre body is one graph (route_card through moe_sum, the landed event inside it), the host
                // seam runs between the launches, and the post body is a second graph (moe_add) launched only
                // when the seam found a miss.  A plan that refuses falls back to today's body.
                // The C-1 probe runs before the plan at this site too; its once-a-process flag means only the first
                // gated mixed call in the process (run()'s or this one) makes the comparison.
                const bool probe_rerouted = moe_card_probe(L, il, R);
                if (card_split_poisoned_) {
                    if (probe_rerouted) stats_.gpu_experts += R * n_used_;
                    else if (moe(L, il, R)) moe_add(R);
                } else {
                    const CardCut pc = moe_card_plan(L, il, R);
                    if (pc != CardCut::kMixed) {
                        if (moe_card_eager(L, il, R)) stats_.gpu_experts += R * n_used_;
                        else if (moe(L, il, R)) moe_add(R);
                    } else {
                        if (L.card_pre.size() <= rec) L.card_pre.resize(rec + 1, nullptr);
                        if (!L.card_pre[rec]) L.card_pre[rec] = record([&] { moe_card_pre(L, il, R, CardCut::kMixed); });
                        // The same refused pre as run()'s site: nothing was enqueued, so the empty recording's slot
                        // is dropped (graphs_ still owns the exec) and the layer keeps today's body, the one the
                        // else-if chain below runs when the plan refuses.
                        if (L.card == 0) {
                            L.card_pre[rec] = nullptr;
                            if (moe_card_eager(L, il, R)) stats_.gpu_experts += R * n_used_;
                            else if (moe(L, il, R)) moe_add(R);
                        } else {
                            ck(cudaGraphLaunch((cudaGraphExec_t) L.card_pre[rec], cs(st_)), "graph split pre");
                            // The routing's copy-back cannot live in a capture (recording_ is true when the graph is
                            // made, and a replay never re-runs the host branch), so it is issued here, after the pre
                            // launch.
                            if (card_learn_now_ && h_card_ids_) {
                                const size_t cap = (size_t) kStageRows * (size_t) n_used_;
                                ck(cudaMemcpyAsync(h_card_ids_ + (size_t) il * cap, d_ids_,
                                                   (size_t) (R * n_used_) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                                   cs(st_)),
                                   "card routing");
                                card_pending_ = R;
                            }
                            const int n_miss = moe_card_seam(L, il, R);
                            if (n_miss > 0) {
                                if (L.card_post.size() <= rec) L.card_post.resize(rec + 1, nullptr);
                                if (!L.card_post[rec]) L.card_post[rec] = record([&] { moe_card_post(R); });
                                ck(cudaGraphLaunch((cudaGraphExec_t) L.card_post[rec], cs(st_)), "graph split post");
                            }
                            stats_.gpu_experts += R * n_used_;
                        }
                    }
                }
            } else if (card && moe_card(L, il, R)) {
                stats_.gpu_experts += R * n_used_;
            } else if (moe(L, il, R)) {
                moe_add(R);
            }
        }
        if (replay && L.fixed) replayed(L.tail, rec, [&] { layer_tail(L, il, R); });
        else layer_tail(L, il, R);
    }

    if (next_) {
        float* h = pass_rows(R);
        ck(cudaMemcpyAsync(h, r_, (size_t) R * r_row * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "the next card");
        ck(cudaStreamSynchronize(cs(st_)), "the next card");
        next_->pass_ = h;
        next_->step(seqs, tokens, n);
    } else {
        output_rows(0, R, xn_);
        // The trunk's own sample.  Every row here is a written token, never a drafter's proposal: a guess row's
        // logits sample the token after an accepted guess, so it is a final sample too and must stay full head.
        Qwen4::output_head(*this, output_, xn_, wlogits_, R, false);
        finish_logits(wlogits_, R);
        ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) R * n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost,
                           cs(st_)),
           "logits");
        // with guesses: each row's output for its sequence's draft block, in its rows after the first, as window()
        // leaves them (draft_rows())
        if (guesses)
            for (int i = 0, j = 0; i < R; ++i, ++j) {
                if (i > 0 && rseq[(size_t) i] != rseq[(size_t) i - 1]) j = 0;
                ck(cudaMemcpyAsync(seq_state(rseq[(size_t) i], hn_) + (size_t) (1 + j) * e_row, xn_ + (size_t) i * e_row,
                                   e_row * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
                   "step");
            }
        ck(cudaStreamSynchronize(cs(st_)), "step");
    }
    if (guesses) {   // keep_step() settles the positions
        step_seqs_.assign(seqs, seqs + n);
        step_rows_.assign((size_t) n, 1);
        step_tok_.assign((size_t) 2 * n, 0);
        for (int i = 0; i < n; ++i) {
            step_rows_[(size_t) i] = guesses[i] >= 0 ? 2 : 1;
            step_tok_[(size_t) 2 * i] = tokens[i];
            step_tok_[(size_t) 2 * i + 1] = guesses[i];
        }
        use(home);
        return;
    }
    // Settle the rows by their own sequence ids, not the caller's list: a row names the sequence it was fed to, so
    // a step that carries rows from several sequences lands each position on the sequence that owns the row.  With
    // one row a sequence the two orders are the same and this is the rebind and position it always was.
    for (int i = 0; i < R; ++i) {
        use(rseq[(size_t) i]);
        pos_ = at[(size_t) i] + 1;
        ahead_pos_ = -1;
    }
    use(home);
    stats_.tokens += n;
}

void Engine::eval(const int32_t* tokens, int n, bool want_logits) {
    OnCard here(device_, split_);
    run(tokens, n);
    if (next_) {
        hand_on(pos_, n, pass_rows(n));
        next_->eval(tokens, n, want_logits);
        pos_ += n;
        stats_.tokens += n;
        return;
    }
    // The model's output: the last token's for the logits, and every token's for the draft block.
    if (want_logits || draft_) {
        // The tail group is recorded as a graph; a profile live for this call (decode_armed(), or wants(n)
        // in the every-call all/2 modes) keeps every capture off this stream so its events are legal.
        // Off, wants(n) is false and the decision is unchanged.
        const bool replay = opt_.graphs && !qwen4::Profile::get().decode_armed() && !qwen4::Profile::get().wants(n) && n == 1 && want_logits && !opt_.dump;
        const int m = draft_ ? n : 1;
        float* h = draft_ ? hn_ + n_embd_ : xn_;
        const auto tail = [&] {
            output_rows(n - m, m, h);
            dbg("out_norm", n_layer_, h, n_embd_);
            if (!want_logits) return;
            lin(output_, h + (size_t) (m - 1) * n_embd_, logits_, 1);
            finish_logits(logits_, 1);
            ck(cudaMemcpyAsync(h_logits_, logits_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost,
                               cs(st_)),
               "logits");
        };
        if (replay) {
            if (!tail_) tail_ = record(tail);
            ck(cudaGraphLaunch((cudaGraphExec_t) tail_, cs(st_)), "logits graph");
        } else {
            tail();
        }
        if (want_logits) ck(cudaStreamSynchronize(cs(st_)), "eval");
    }
    // behind the logits: the caller has them while the card does this
    if (draft_) draft_rows(tokens, ahead_pos_ == pos_ && tokens[0] == ahead_tok_ ? 1 : 0, n);
    pos_ += n;
    stats_.tokens += n;
    if (policy_ && cache_gen_ >= 2 && pred_context_) policy_->context_accept(tokens, n);
    win_check("eval");
}

}  // namespace hyper
