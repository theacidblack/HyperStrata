// src/hyper/arch/qwen4/runtime/engine/graphs.cpp - the graphs path of the Qwen4 engine, split out of engine.cpp.
#include "runtime/engine.hpp"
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
    ck(cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    recording_ = recorded_ = true;
    try {
        work();
    } catch (...) {
        recording_ = false;
        if (cudaStreamEndCapture(cs(st_), &g) == cudaSuccess && g) cudaGraphDestroy(g);
        cudaGetLastError();   // a capture the failure broke does not end cleanly: the work's exception says why
        throw;
    }
    recording_ = false;
    ck(cudaStreamEndCapture(cs(st_), &g), "cudaStreamEndCapture");
    cudaGraphExec_t exec = nullptr;
    const cudaError_t made = cudaGraphInstantiateWithFlags(&exec, g, 0);
    cudaGraphDestroy(g);
    ck(made, "cudaGraphInstantiate");
    graphs_.push_back(exec);
    return exec;
}

// A head slot is numbered head_key(il, m) * recs + rec, and only an attention layer's key moves with the room()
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
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    cover(pos_ + n);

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
    // A decode profile records events on this stream, and an event inside a capture is illegal, so while its
    // window is armed the groups run straight instead of being recorded.  Off, this is one bool read a call and
    // the capture decision is the one it always was.
    const bool prof_decode = qwen4::Profile::get().decode_armed();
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
    return opt_.batch_mtp && draft_ && step_h_ && !block_guess_ && !next_ && !pass_ && batch_heads() &&
           (rec_n_ == 0 || (rows_snaps() && step_snap_));
}

void Engine::step(const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    if (n < 1 || n > std::min(rows_, sequences())) throw std::logic_error("step takes 1 to sequences() tokens");
    if (guesses && !steps_guesses()) throw std::logic_error("step: guesses need --batch-mtp, a draft block and one card");
    if (!step_seqs_.empty()) throw std::logic_error("step: the rows of the step before are not kept yet (keep_step())");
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
    // A decode profile's events cannot be recorded inside a capture: step()'s groups run straight while the
    // profile's window is armed.  Off, this is the same bool the engine always read.
    const bool replay = opt_.graphs && !qwen4::Profile::get().decode_armed() && !opt_.dump;
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");
    };
    const bool card = R < kStageRows && card_moe(R);
    // each row's sequence, position and snapshot, for the architecture and the MoE floor: the MoE path needs the
    // row's sequence even when the head is not batched, so rows_of_ is published for the whole step.
    std::vector<Row>& rows = step_rows_scratch();
    rows.clear();
    for (int i = 0; i < R; ++i) rows.push_back({rseq[(size_t) i], at[(size_t) i], rsnap[(size_t) i]});
    struct Clear {
        const Row*& p;
        ~Clear() { p = nullptr; }
    } clear{rows_of_};
    rows_of_ = rows.data();
    n_rows_of_ = R;
    for (int il = lo_; il < hi_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (batch_heads() && R > 1) {
            // HYPER_QWEN4_BATCH_HEADS=1: one head call for the whole step (R > 1; a single row keeps the
            // recorded per-row head, which bakes that one row's sequence correctly).  recording_ makes the head
            // read each row's position and rotary turn from at_ (the step's own rows) instead of counting up from
            // one sequence's pos.  Nothing is captured: layer_head() runs the indexer (idx_run) and maps each
            // row's buffers by sequence (seq_buf/seq_state) on the host, so a graph would bake the pointer,
            // position and bit it was made with.  For the same reason no L.rows_heads recording is keyed here;
            // L.heads, the per-row path's recordings, is untouched.
            struct Eager {
                bool& r;
                bool was;
                ~Eager() { r = was; }
            } eager{recording_, recording_};
            recording_ = true;
            // One sequence's rows are its token and its guess: gdn() takes one snapshot base for a whole call, so
            // point it at the first row's slot (keep_step() restores it when the guess is wrong).  Rows of several
            // sequences carry their own snap through Row and gdn() writes each of them itself.
            bool one_seq = true;
            for (int i = 1; i < R; ++i)
                if (rseq[(size_t) i] != rseq[0]) one_seq = false;
            snap_at_ = one_seq ? rsnap[0] : nullptr;
            snap_bits_ = snap_at_ ? 1u : 0u;
            layer_head(L, il, R);
            snap_bits_ = 0;
        } else {
            // One row at a time, each with its own sequence bound: the head's attention rows, recurrent state and
            // recorded launch belong to that sequence (heads is parked and taken with it), so a step's rows from
            // different sequences each read and write their own buffers at their own position.
            for (int i = 0; i < R; ++i) {
                use(rseq[(size_t) i]);
                shift_rows(i);
                pos_ = at[(size_t) i];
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
                pos_ = at[(size_t) i];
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
        // The tail group is recorded as a graph; an armed decode profile keeps every capture off this stream so
        // the window's events are legal.  Off, the decision is unchanged.
        const bool replay = opt_.graphs && !qwen4::Profile::get().decode_armed() && n == 1 && want_logits && !opt_.dump;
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
