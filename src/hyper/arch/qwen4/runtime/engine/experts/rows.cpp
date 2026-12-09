// src/hyper/arch/qwen4/runtime/engine/experts/rows.cpp - the routed rows of one layer (moe_rows) of the Qwen4 engine, split out of experts.cpp.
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
// A launch's tiles are as wide as the most rows one of its matrices has, up to the ladder's last threshold, and
// every matrix in it computes whole tiles.  So a prompt batch's cached experts go by how many rows they have
// (moe_rows()): one launch a class, the class list from experts/moe_group.hpp.  The tables below are sized for
// kMaxGroupClasses, the most a runtime ladder may make; the walks use qwen4::group_classes(), the runtime count,
// so an unset HYPER_QWEN4_GROUP_TILE leaves the unused tail of every table untouched.
constexpr int kClasses = qwen4::kMaxGroupClasses;   // the most tile classes a runtime ladder makes

int tile_class(int rows) { return qwen4::group_class(rows); }

// Work on a thread of its own, whose exception wait() throws.  Going out of scope it waits and drops the exception.
class Behind {
public:
    Behind() = default;
    Behind(const Behind&) = delete;
    Behind& operator=(const Behind&) = delete;
    ~Behind() {
        if (th_.joinable()) th_.join();
    }
    void go(std::function<void()> work) {
        th_ = std::thread([this, work = std::move(work)] {
            try {
                work();
            } catch (...) {
                err_ = std::current_exception();
            }
        });
    }
    void wait() {
        if (th_.joinable()) th_.join();
        if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
    }

private:
    std::thread th_;
    std::exception_ptr err_;
};
}  // namespace

// n bytes of the mapped files from src into dst, read through the file cache instead of the mapping, so that the
// pages stay out of this process's working set; false when src is in none of the files or the read fails.  A
// thread keeps a handle to each file.  For the experts the RAM budget leaves out (Options::ram_experts_mib), which
// a prompt batch copies to the card: through the mapping they came back into the working set a fault at a time.
bool Engine::read_file(uint8_t* dst, const uint8_t* src, size_t n) const {
    const FileView* v = nullptr;
    for (const FileView& f : views_)
        if (src >= f.base && src + n <= f.base + f.bytes) v = &f;
    if (!v) return false;
    const uint64_t off = (uint64_t) (src - v->base);
#ifdef _WIN32
    struct Handles {
        std::map<std::string, HANDLE> h;
        ~Handles() {
            for (auto& [path, fh] : h) CloseHandle(fh);
        }
    };
    thread_local Handles mine;
    HANDLE& fh = mine.h[v->path];
    if (!fh) fh = CreateFileA(v->path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return false;
    for (size_t done = 0; done < n;) {
        OVERLAPPED o{};
        o.Offset = (DWORD) (off + done);
        o.OffsetHigh = (DWORD) ((off + done) >> 32);
        DWORD got = 0;
        const DWORD want = (DWORD) std::min<size_t>(n - done, size_t(1) << 30);
        if (!ReadFile(fh, dst + done, want, &got, &o) || got == 0) return false;
        done += got;
    }
#else
    struct Fds {
        std::map<std::string, int> fd;
        ~Fds() {
            for (auto& [path, f] : fd)
                if (f >= 0) ::close(f);
        }
    };
    thread_local Fds mine;
    auto it = mine.fd.find(v->path);
    if (it == mine.fd.end()) it = mine.fd.emplace(v->path, ::open(v->path.c_str(), O_RDONLY | O_CLOEXEC)).first;
    if (it->second < 0) return false;
    for (size_t done = 0; done < n;) {
        const ssize_t got = ::pread(it->second, dst + done, n - done, (off_t) (off + done));
        if (got <= 0) return false;
        done += (size_t) got;
    }
#endif
    return true;
}

ExpertScales Engine::expert_scales(const Layer& L, const int32_t* ids) const {
    ExpertScales s;
    if (L.h_s_gate.empty() && L.h_s_up.empty()) return s;
    s.gate = L.h_s_gate.empty() ? nullptr : fp(L.s_gate);
    s.up = L.h_s_up.empty() ? nullptr : fp(L.s_up);
    s.ids = ids;
    return s;
}

// Counts the routed expert ids of one call into three per-expert counters.
// ids: n*n_used_ expert ids. count_/use_/prompt_use_ views start at the layer's first expert.
// The counts used to be a serial loop on the host behind the router fence (a 17k read runs it 640 times, the
// card idle behind it).  This is the same arithmetic, lifted out so a host test pins it and a later change can
// spread the increments over the workers without changing the answer: one add of 1 per occurrence, same order.
void count_routed_ids(const int32_t* ids, int rr, int n_expert,
                      int32_t* count, int64_t* use, float* prompt_use) {
    (void) n_expert;
    for (int i = 0; i < rr; ++i) {
        ++count[(size_t) ids[(size_t) i]];
        ++use[(size_t) ids[(size_t) i]];
        if (prompt_use != nullptr) prompt_use[(size_t) ids[(size_t) i]] += 1.f;
    }
}

// A MoE layer for a prompt batch: the experts on the GPU, by llama.cpp's MMQ.  A row is a token and one
// of the experts it routes to.  The rows are sorted by expert, the experts of the VRAM cache first; the other
// experts pass through the staging buffer, as many at a time as it holds.  A full batch starts the copy of
// L.ahead before it knows the routing, on a stream of its own, so the upload runs under the layer's attention.
// A call that copies only the experts it routes to leaves a share of them to the CPU, which computes them while
// the others are copied: the share that had the two take about as long (Options::cpu_share).
void Engine::moe_rows(Layer& L, int il, int n) {
    const int rr = n * n_used_;
    const size_t cap = (size_t) rows_ * n_used_;
    const bool ahead = opt_.stage_ahead > 0 && (n >= opt_.stage_ahead || shared_ahead_);
    const bool spare = !ahead && opt_.cpu_share != 0 && !all_cached();   // the CPU may take some (below)
    // The layer's tables.  tok and place: a row's token, and its place among that token's experts.  bounds: each
    // expert's first row.  rel: the same for the experts of a staging round, counted from the round's first row.
    // w: the weight of each place.
    int32_t* tok = h_tab_;
    int32_t* place = tok + cap;
    int32_t* bounds = place + cap;
    int32_t* rel = bounds + n_expert_ + 1;
    float* w = (float*) (rel + 2 * n_expert_ + 2);
    int32_t* cb = (int32_t*) (w + cap);   // per class: the cached experts' first rows, in the order of the slots
    // HYPER_STAGED_TILE_KINDS: per size class and round, the staged experts' first rows (tb), and the same counted
    // from the round's first row (tb + n_tile * tile_row)
    int32_t* tb = cb + kClasses * ((size_t) n_expert_ + 1);
    router_scores(L, n);
    // Routed on the card, a batch hands the host its picks: the host took longer to route a batch of 1,024 tokens
    // than the card took for its experts.
    const bool on_card = route_card(il, n, d_ids_, d_wts_);
    // A prompt read whose router already ran on the card builds its row table there (moe_rows_table()).
    // Then the weights never leave d_wts_ and no row comes back: the host keeps the ids alone, because the
    // partner table learns from every token's picked set and the cache counters count them, and it keeps the
    // plan (which experts are cached and in which order).  A layer the CPU also serves (spare, so n_cpu > 0) or a
    // window's few tokens (n <= 16) keeps the whole host table: the CPU's entries carry a place and a weight only
    // the host loop knows, and moe()/moe_card() already own the small-call routing.
    const bool tab_card = on_card && n > 16 && !spare;
    if (on_card) {
        copy2(d_ids_, h_ids_, rr, nullptr, nullptr, 0, st_);
        if (!tab_card) copy2(d_wts_, w, rr, nullptr, nullptr, 0, st_);
        if (spare) copy2(xn_, h_x_, n * n_embd_, nullptr, nullptr, 0, st_);
    } else if (spare) {
        copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
    } else {
        ck(cudaMemcpyAsync(h_rl_, rl_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "router");
    }
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");

    moe_shared(L, il, n);

    // read() takes a layer's calls one after the other, so the buffer may hold this layer's experts from the
    // call before (staged_).  The ones copied ahead do not depend on the routing and are this call's too.  A
    // later round is this call's only if it routes to the same experts, and waiting to see means nothing is
    // copied ahead meanwhile.  That pays when the card gets to the routing in under half the time the copy
    // ahead takes: most of that copy then holds the card up.
    //
    // A small call on its own copies only the experts it routes to.  With another launch's experts the batched
    // kernels would split its sums another way, so it cannot take what a call before it left.  In a read of
    // several calls it copies ahead as the others do, and the copy is theirs too.
    if (ahead) plan_ahead(L, il);
    const int n_ahead = ahead ? (int) L.ahead.size() : 0;
    // Under a freeze the staging decisions are the measured times', and those are the machine's, not the
    // request's: a frozen answer takes the staging as it finds it, which is what the first token saw.
    // A slice of the staging area a grouped read keeps for this physical layer holds its experts from its earlier
    // application; the single buffer holds them from the call before.  A later round is this call's only if it
    // routes to the same experts, and waiting to see means nothing is copied ahead meanwhile.
    const bool set_ok = read_lookahead_ && stage_set_ >= 0 && stage_set_ < (int) stage_set_il_.size();
    stage_join();   // the layer before's fill is done before its experts are compared or the buffer is reused
    const int held_il = set_ok ? stage_set_il_[(size_t) stage_set_] : staged_il_;
    const std::vector<int32_t>& held = set_ok ? stage_set_ahead_[(size_t) stage_set_] : staged_;
    const bool mine = stage_keeps(ahead, held_il, il, held == L.ahead, freeze_experts_, route_ms_, ahead_ms_);
    if (mine && set_ok) ++stage_kept_;
    const bool early = n_ahead > 0 && !mine;
    if (early) {
        // The fill and the copies go to a thread of their own: this one goes on to the cached experts (most of a
        // prompt's rows) and to the router, and joins before the staged rounds are read, so the card is not idle
        // while ~3 GB is copied out of the mapping.
        stage_ids_.assign(L.ahead.begin(), L.ahead.begin() + n_ahead);
        const int il_now = il;
        const int slot_now = stage_set_;
        stage_th_ = std::thread([this, il_now, slot_now] {
            cudaSetDevice(device_);
            const Layer& L2 = layers_[(size_t) il_now];
            ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
            stage(L2, stage_ids_.data(), (int) stage_ids_.size(), up_);
            ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
            if (slot_now >= 0 && slot_now < (int) ev_slot_.size())
                ck(cudaEventRecord((cudaEvent_t) ev_slot_[(size_t) slot_now], cs(up_)), "expert staging");
        });
    }
    const Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    if (ahead && !early && !freeze_experts_) route_ms_ = ms_since(t0);
    stats_.route_wait_ms += ms_since(t0);

    const size_t cb_row = (size_t) n_expert_ + 1;
    const int32_t* d_tok = tab_;
    const int32_t* d_place = d_tok + cap;
    const int32_t* d_bounds = d_place + cap;
    const int32_t* d_rel = d_bounds + n_expert_ + 1;
    const float* d_w = (const float*) (d_rel + 2 * n_expert_ + 2);
    const int32_t* d_cb = (const int32_t*) (d_w + cap);
    const int32_t* d_tb = d_cb + kClasses * cb_row;

    // A token's routing is a softmax over every expert and a search for the largest few.  On one thread it was
    // 0.9 s of the 2.4 s a 7,709-token prompt took with 40 layers of 256 experts, so the host's threads take a
    // stretch of tokens each.
    const int parts = on_card ? 0 : std::min(workers_->threads(), (n + kStageRows - 1) / kStageRows);
    if (on_card) std::copy(h_ids_, h_ids_ + rr, ids_.begin());
    if (parts > 0) workers_->run(parts, [&](int p) {
        float* tmp = route_tmp_.data() + (size_t) p * 2 * n_expert_;
        const int end = (int) ((int64_t) n * (p + 1) / parts);
        for (int t = (int) ((int64_t) n * p / parts); t < end; ++t)
            route(il, h_rl_ + (size_t) t * n_expert_, tok_ ? tok_[t] : -1, ids_.data() + (size_t) t * n_used_,
                  w + (size_t) t * n_used_, tmp);
    });
    count_.assign((size_t) n_expert_, 0);
    count_routed_ids(ids_.data(), rr, n_expert_, count_.data(),
                     use_.data() + (size_t) il * n_expert_,
                     pool_ ? prompt_use_.data() + (size_t) il * n_expert_ : nullptr);
    // Phase 2: a read's routed experts per layer, added to recent_ once at the read's end (fold_read()), never here.
    if (read_active_ && read_use_.size() >= (size_t) (il + 1) * n_expert_) {
        uint32_t* r = read_use_.data() + (size_t) il * n_expert_;
        for (int e = 0; e < n_expert_; ++e) r[e] += (uint32_t) count_[(size_t) e];
    }
    // The partner memory sees the same routing, one observe per routed token per layer, on this host thread.
    if (!all_cached()) {
        const int hn = std::min(n_used_, ExpertHint::kMaxN);
        for (int t = 0; t < n; ++t) {
            uint16_t he[ExpertHint::kMaxN];
            for (int k = 0; k < hn; ++k) he[k] = (uint16_t) ids_[(size_t) t * n_used_ + (size_t) k];
            hint_.observe(il, he, hn);
        }
    }
    if (pool_ && il == first_moe_layer()) prompt_rows_ += n;
    // The CPU computes some of the routed experts outside VRAM while the others are copied: the ones the fewest
    // tokens chose, whose copy costs as much as any other's and which cost the CPU about as much as their tokens.
    int n_spare = 0, n_cpu = 0;
    const int size = std::clamp((int) std::bit_width((unsigned) n) - 6, 0, 4);   // which of share_
    on_cpu_.assign((size_t) n_expert_, 0);
    if (spare) {
        spare_.clear();
        // under the RAM budget, the ones in kept_ or pool_ only: the card gets the others through the staging buffer
        const uint8_t* kept = kept_.empty() ? nullptr : kept_.data() + (size_t) il * n_expert_;
        for (int e = 0; e < n_expert_; ++e)
            if (count_[(size_t) e] > 0 && !L.slot[(size_t) e] && (!pool_ || kept[e] || pool_has(il, e)))
                spare_.push_back(e);
        std::stable_sort(spare_.begin(), spare_.end(),
                         [&](int32_t a, int32_t b) { return count_[(size_t) a] < count_[(size_t) b]; });
        n_spare = (int) spare_.size();
        const double s = opt_.cpu_share > 0 ? std::min(opt_.cpu_share, 1.f) : share_[size];
        n_cpu = (int) std::lround(s * n_spare);
        for (int j = 0; j < n_cpu; ++j) on_cpu_[(size_t) spare_[(size_t) j]] = 1;
    }
    // The cached experts that have rows, class after class and a class's in the order of the slots (chan_ has
    // every cached expert in that order); the experts already on their way; then the others that have rows.
    chan_.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (L.slot[(size_t) e]) chan_.push_back(e);
    std::sort(chan_.begin(), chan_.end(),
              [&](int32_t a, int32_t b) { return L.slot[(size_t) a] < L.slot[(size_t) b]; });
    const int n_chan = (int) chan_.size();
    sent_.assign((size_t) n_expert_, 0);
    for (int j = 0; j < n_ahead; ++j) sent_[(size_t) L.ahead[(size_t) j]] = 1;
    int n_cached = 0;
    qwen4::build_groups(group_, n_cached, n_expert_, count_.data(), chan_.data(), n_chan, L.ahead.data(), n_ahead,
                        sent_.data(), on_cpu_.data(), L.slot.data());
    const int n_group = (int) group_.size();
    auto rows_of = [&](int g) { return count_[(size_t) group_[(size_t) g]]; };

    const size_t gu2 = L.gu2(), step = L.gu_step;   // a slot's down is gu2 in; staged experts are step apart
    // a round is what the staging buffer holds at a time; round_ has the first group of each, and the end
    const int per_round = (int) (stage_bytes_ / (step + L.d_bytes));
    round_.assign(1, n_cached);
    if (n_ahead > 0) round_.push_back(n_cached + n_ahead);
    while (round_.back() < n_group) round_.push_back(std::min(round_.back() + per_round, n_group));
    const int n_round = (int) round_.size() - 1;
    const int n_tile = (int) staged_tiles_.size() + 1;   // the size classes of a round's experts
    const size_t tile_row = (size_t) 2 * n_expert_ + 2;
    const auto tile_of = [&](int rows) {
        return qwen4::staged_class(staged_tiles_.data(), (int) staged_tiles_.size(), rows);
    };
    int at = qwen4::assign_group_rows(group_.data(), 0, n_cached, count_.data(), bounds, first_.data(), 0);
    bounds[n_cached] = at;
    round_row_.assign((size_t) n_round + 1, 0);
    if (n_tile == 1) {
        at = qwen4::assign_group_rows(group_.data(), n_cached, n_group, count_.data(), bounds, first_.data(), at);
        bounds[n_group] = at;
        for (int r = 0; r <= n_round; ++r) round_row_[(size_t) r] = bounds[round_[(size_t) r]];
    } else {
        // A round's rows lie class after class, and a class has bounds in which the other classes' experts have none
        // (as the cached experts' cb below), so that a launch's tile is as wide as its class's largest expert needs.
        // A row's product does not depend on the tile it is in, so the results are one launch's (within rounding
        // where MMQ uses stream-k).
        for (int r = 0; r < n_round; ++r) {
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            round_row_[(size_t) r] = at;
            for (int k = 0; k < n_tile; ++k) {
                int32_t* ta = tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                int32_t* tr = ta + (size_t) n_tile * tile_row;
                for (int j = 0; j < m; ++j) {
                    ta[j] = at;
                    tr[j] = at - round_row_[(size_t) r];
                    if (tile_of(rows_of(g0 + j)) == k) {
                        first_[(size_t) group_[(size_t) (g0 + j)]] = at;
                        at += rows_of(g0 + j);
                    }
                }
                ta[m] = at;
                tr[m] = at - round_row_[(size_t) r];
            }
        }
        round_row_[(size_t) n_round] = at;
        bounds[n_group] = at;
    }
    const int rg = at;   // the card's rows
    host_.clear();
    const ExpertScales es = expert_scales(L, d_ex_);
    // The card path's rows are already here: expert e's rows start at first_[e] and are its places in increasing
    // order, which moe_rows_table() writes from d_ids_/d_wts_ under experts/qwen4_row_table.hpp's rule.
    // The host loop below is that same rule for the shapes the card cannot serve, and qwen4_row_table_test holds
    // the two to one another.  first_ is not advanced on the card path: the kernel reads it as the expert's start.
    if (tab_card) {
        // first_ is a plain vector, and an async copy from pageable memory stages through the driver and can stop
        // this thread: the pinned copy rides the stream instead.
        std::copy(first_.begin(), first_.end(), h_first_);
        ck(cudaMemcpyAsync(d_first_, h_first_, (size_t) n_expert_ * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
           "expert rows");
        int32_t* const dtok = tab_;
        int32_t* const dplace = dtok + cap;
        float* const dweight = (float*) (dtok + 2 * cap + 3 * (size_t) (n_expert_ + 1));
        moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, d_first_,
                       L.h_s_down.empty() ? nullptr : fp(L.s_down), dtok, dplace, dweight, d_ex_, st_);
    } else {
        for (int i = 0; i < rr; ++i) {
            const size_t e = (size_t) ids_[(size_t) i];
            if (!L.h_s_down.empty()) w[i] *= L.h_s_down[e];   // NVFP4's down scale goes on the weight (ExpertScales)
            if (on_cpu_[e]) {   // by token, as cpu_experts() takes them, and nothing of it in the card's sum
                const float gs = es.gate ? L.h_s_gate[e] : 1.f, us = es.up ? L.h_s_up[e] : 1.f;
                if (const uint8_t* p = pool_has(il, (int) e))
                    host_.push_back({p, p + L.gu_bytes, p + L.gu2(), w[i], i / n_used_, gs, us});
                else
                    host_.push_back({L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes,
                                     w[i], i / n_used_, gs, us});
                w[i] = 0.f;
                continue;
            }
            const int row = first_[e]++;
            // The same rule the card builder calls: only the row's arrival at first_[e] + its rank is the host's.
            const qwen4::RowEntry re = qwen4::row_entry(ids_.data(), w, i, n_used_, 1.f);
            tok[row] = re.tok;
            place[row] = re.place;
            h_ex_[row] = re.e;
        }
    }
    for (int r = 0; n_tile == 1 && r < n_round; ++r)
        for (int g = round_[(size_t) r]; g <= round_[(size_t) r + 1]; ++g)
            rel[g - n_cached + r] = bounds[g] - bounds[round_[(size_t) r]];
    // A class's launch runs over every cached expert of a run of slots, and the others must have no rows in it:
    // cb has, for each class, where an expert's rows start when only that class's experts have any.  The walk is
    // the runtime ladder's classes; cb itself is sized for the maximum, so the classes past it stay as they were.
    for (int c = 0, at = 0; c < qwen4::group_classes(); ++c) {
        int32_t* b = cb + (size_t) c * cb_row;
        for (int j = 0; j < n_chan; ++j) {
            b[j] = at;
            const int rows = count_[(size_t) chan_[(size_t) j]];
            if (rows > 0 && tile_class(rows) == c) at += rows;
        }
        b[n_chan] = at;
    }
    // On the card path only the plan crosses: bounds and rel, then cb and tb.  tok, place, w and the experts were
    // written by the kernel and are not overwritten with a host copy of them.
    if (tab_card) {
        const size_t plan = 2 * (size_t) cap, plan_len = 3 * (size_t) (n_expert_ + 1);
        const size_t tail = plan + plan_len + (size_t) cap;   // past w: cb and tb
        const size_t tail_len = (size_t) kClasses * cb_row + 2 * (size_t) n_tile * tile_row * (n_tile > 1);
        ck(cudaMemcpyAsync(tab_ + plan, h_tab_ + plan, plan_len * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
           "expert rows");
        if (tail_len > 0)
            ck(cudaMemcpyAsync(tab_ + tail, h_tab_ + tail, tail_len * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
               "expert rows");
    } else {
        ck(cudaMemcpyAsync(tab_, h_tab_,
                           (3 * cap + 3 * (size_t) n_expert_ + 3 + kClasses * cb_row + 2 * n_tile * tile_row * (n_tile > 1)) *
                               sizeof(int32_t),
                           cudaMemcpyHostToDevice, cs(st_)),
           "expert rows");
        if ((es.gate || es.up) && rg > 0)
            ck(cudaMemcpyAsync(d_ex_, h_ex_, (size_t) rg * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
               "expert rows");
    }

    const int rc = bounds[n_cached];   // the rows of the cached experts
    stats_.batch_cached += rc;
    stats_.batch_staged += rg - rc;

    const float limit = clamp_exp_[(size_t) il];
    // An NVFP4 expert keeps type 40 here and mmq.cu's LUT tile multiplies it.  The halves path is the measured
    // loser on this rig (453 against 563 tok/s at 2k), so it stays opt-in: HYPER_NVFP4_HALVES=1 for an A/B.
    const int gt = (int) L.gu_type, ut = (int) L.u_type, dt = (int) L.d_type;
    const bool guard = half_sum_guard_ && Mmq::half_sums(dt);   // the down rows keep their sums in halves
    const int64_t ff = n_ff_exp_, ff2 = 2 * ff;
    // A mixed layer multiplies gate and up apart, n_ff rows each, up's into the second half of a row: its rows
    // quantized for up's type too, since quantize() writes them for the matrix type they meet.
    const int64_t gu_rows = L.mixed() ? ff : ff2;
    const auto up_mul = [&](const uint8_t* w, size_t stride, int m, const int32_t* bounds, int64_t most) {
        if (L.mixed())
            mmq_->mul(w + L.gu_bytes, ut, ff, n_embd_, stride, m, mqu_, bounds, iota_, rg, most, gu_ + ff, ff2, st_);
    };
    int holds = -1;   // the round in the buffer when this call is done
    // The card's part.  With the CPU's beside it, the rows of its experts' places are left at nothing.
    const auto card = [&] {
        if (n_cpu > 0) ck(cudaMemsetAsync(dx_, 0, (size_t) rr * n_embd_ * sizeof(float), cs(st_)), "expert rows");
        if (rg > 0) Mmq::quantize(xn_, d_tok, mq_, gt, n_embd_, n_embd_, rg, st_);
        if (rg > 0 && L.mixed()) Mmq::quantize(xn_, d_tok, mqu_, ut, n_embd_, n_embd_, rg, st_);

        // The cached experts whose slots lie one behind the other are the matrices of one launch, as the experts of
        // a staging round are; a launch for each class that has rows among them.  The cache is filled a layer's
        // experts side by side, so that is the whole layer until experts trade slots (follow()).  A launch for each
        // expert was a sixth of a long prompt's time in a model with 256 experts a layer.
        auto slot_of = [&](int j) { return L.slot[(size_t) chan_[(size_t) j]]; };
        runs_.clear();
        for (int j = 0; j < n_chan;) {
            int m = 1, most[kClasses] = {};
            while (j + m < n_chan && slot_of(j + m) == slot_of(j + m - 1) + L.slot_bytes) ++m;
            for (int i = j; i < j + m; ++i) {
                const int rows = count_[(size_t) chan_[(size_t) i]];
                if (rows > 0) {
                    const int c = tile_class(rows);
                    most[c] = std::max(most[c], rows);
                }
            }
            for (int c = 0; c < qwen4::group_classes(); ++c) {
                if (most[c] <= 0) continue;
                runs_.push_back({c, j, m, most[c]});
            }
            j += m;
        }
        for (const Run& r : runs_) {
            mmq_->mul(slot_of(r.j), gt, gu_rows, n_embd_, L.slot_bytes, r.m, mq_, d_cb + (size_t) r.c * cb_row + r.j,
                      iota_, rg, r.most, gu_, ff2, st_);
            up_mul(slot_of(r.j), L.slot_bytes, r.m, d_cb + (size_t) r.c * cb_row + r.j, r.most);
        }
        if (rc > 0) {
            experts_act(gu_, hx_, n_ff_exp_, rc, limit, &es);
            if (guard) guard_half_sums(hx_, ff, n_ff_exp_, rc, hf_, st_);
            Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, rc, st_);
        }
        for (const Run& r : runs_)
            mmq_->mul(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_, d_cb + (size_t) r.c * cb_row + r.j,
                      d_place, rc, r.most, dx_, n_embd_, st_);
        if (guard && rc > 0) scale_rows(dx_, n_embd_, n_embd_, rc, d_place, hf_, false, st_);

        // The round the buffer holds goes first and is not copied.  If it holds none of this call's, the experts
        // that go ahead are copied last, so the next call finds them.  The order does not change a round's launches.
        // A lookahead slice's list is its own (held); the single buffer's is staged_.
        const std::vector<int32_t>& keep_set = set_ok ? held : staged_;
        int kept = -1;
        for (int r = 0; r < n_round && mine && kept < 0; ++r) {
            const auto first = group_.begin() + round_[(size_t) r], last = group_.begin() + round_[(size_t) r + 1];
            if ((size_t) (last - first) == keep_set.size() && std::equal(first, last, keep_set.begin())) kept = r;
        }
        const int from = mine && kept < 0 ? 1 : 0;
        holds = early ? 0 : kept;
        // The set staged ahead was copied on up_, not st_: order it before the launch that reads it.  A lookahead
        // copy is ordered by its slice's own event; the single buffer's by ev_ahead_.  A set the call before left
        // is already ordered, and a completed event costs nothing.
        if (mine && set_ok && stage_set_ >= 0 && stage_set_ < (int) ev_slot_.size())
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_slot_[(size_t) stage_set_], 0), "expert staging");
        else if (mine)
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ahead_, 0), "expert staging");
        // the cached experts above are launched; the staged rounds need this thread's buffer and copies now
        stage_join();
        for (int turn = 0; turn < n_round; ++turn) {
            const int r = kept < 0 ? (turn + from) % n_round : turn == 0 ? kept : turn - (turn <= kept ? 1 : 0);
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            const size_t down_at = pad((size_t) m * step);
            const int r0 = round_row_[(size_t) r], rows = round_row_[(size_t) r + 1] - r0;
            if (r == kept) {
                // the buffer has it
            } else if (r == 0 && early) {
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ahead_, 0), "expert staging");
            } else if (rows > 0) {
                stage(L, group_.data() + g0, m, st_, n_cpu > 0);
                holds = r;
            }
            if (rows == 0) continue;   // nothing routed to the experts that go ahead
            int most = 0;
            for (int g = g0; g < g0 + m; ++g) most = std::max(most, rows_of(g));
            // with size classes, a launch for each class that has rows in the round, as wide a tile as its experts need
            const auto each_class = [&](auto&& launch) {
                if (n_tile == 1) return launch(0, most);
                for (int k = 0; k < n_tile; ++k) {
                    int top = 0;
                    for (int g = g0; g < g0 + m; ++g)
                        if (tile_of(rows_of(g)) == k) top = std::max(top, rows_of(g));
                    if (top > 0) launch(k, top);
                }
            };
            each_class([&](int k, int top) {
                const int32_t* b = n_tile == 1 ? d_bounds + g0 : d_tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                mmq_->mul(stage_base(), gt, gu_rows, n_embd_, step, m, mq_, b, iota_, rg, top, gu_, ff2, st_);
                up_mul(stage_base(), step, m, b, top);
            });
            ExpertScales er = es;
            if (er.ids) er.ids += r0;
            experts_act(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, limit, &er);
            if (guard) guard_half_sums(hx_ + (size_t) r0 * ff, ff, n_ff_exp_, rows, hf_ + r0, st_);
            Mmq::quantize(hx_ + (size_t) r0 * ff, nullptr, mq2_, dt, ff, ff, rows, st_);
            each_class([&](int k, int top) {
                const int32_t* b = (n_tile == 1 ? d_rel + (g0 - n_cached + r)
                                                : d_tb + (size_t) (n_tile + k) * tile_row + (size_t) (g0 - n_cached + r));
                mmq_->mul(stage_base() + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top, dx_, n_embd_,
                          st_);
            });
            if (guard) scale_rows(dx_, n_embd_, n_embd_, rows, d_place + r0, hf_ + r0, false, st_);
        }
        ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
        // the slice's last staged round is read: the read may copy the next layer into it
        if (set_ok && stage_set_ >= 0 && stage_set_ < (int) ev_slot_free_.size())
            ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[(size_t) stage_set_], cs(st_)), "expert staging");
    };
    if (n_cpu == 0) {
        card();
    } else {   // the card's part on a thread of its own, and the CPU's on the workers
        if (!stagers_)   // one thread copied slower than the bus
            stagers_ =
                std::make_unique<Workers>(stage_ab_ ? stage_fill_threads(workers_ ? workers_->threads() : 8) : 4);
        Clock::time_point done;
        Behind behind;
        const Clock::time_point start = Clock::now();
        behind.go([&] {
            cudaSetDevice(device_);   // a thread starts on card 0
            card();
            ck(cudaStreamSynchronize(cs(st_)), "expert staging");
            done = Clock::now();
        });
        cpu_experts(*workers_, host_.data(), (int) host_.size(), n, gt, ut, dt, n_embd_, n_ff_exp_, h_x_, limit, gelu_,
                    h_cpu_, nullptr, nullptr, nullptr, expert_situ_b_, expert_situ_lb_);
        const double cpu = ms_since(start);
        behind.wait();
        const double gpu = std::chrono::duration<double, std::milli>(done - start).count();
        stats_.cpu_ms += cpu;
        stats_.cpu_experts += (int64_t) host_.size();
        // the share that would have had both done at once, if each one's time grows with its share
        if (opt_.cpu_share < 0 && n_cpu < n_spare && !freeze_experts_) {
            const double s = (double) n_cpu / n_spare, c = cpu / s, g = gpu / (1 - s);
            share_[size] = std::clamp(0.5 * share_[size] + 0.5 * g / (c + g), 0.05, 0.95);
        }
    }
    moe_sum(dx_, d_w, fo_, n_embd_, n_used_, n, st_);
    if (n_cpu > 0) moe_add(n);
    if (ahead && holds >= 0) {
        const std::vector<int32_t> keep(group_.begin() + round_[(size_t) holds],
                                        group_.begin() + round_[(size_t) holds + 1]);
        if (set_ok) {
            stage_set_ahead_[(size_t) stage_set_] = keep;
            stage_set_il_[(size_t) stage_set_] = il;
        }
        staged_ = keep;
        staged_il_ = il;
    }
}

}  // namespace hyper
