// src/hyper/arch/qwen4/runtime/engine/load/profile.cpp - the profile and the heat map of the Qwen4 engine, split out of load.cpp.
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

// The profile's hot term is a uint16 scaled by kHotScale; hot above 65535/16 saturates.
constexpr double kHotScale = 16.0;

// A small SHA-256, for the profile's model sample (format 2).  Public-domain style: 64-byte blocks, big-endian words.
struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu,
                     0x5be0cd19u};
    uint8_t buf[64] = {};
    size_t n = 0;            // bytes in buf
    uint64_t total = 0;      // bytes fed
    static uint32_t rol(uint32_t x, int k) { return (x << k) | (x >> (32 - k)); }
    static uint32_t be(const uint8_t* p) {
        return ((uint32_t) p[0] << 24) | ((uint32_t) p[1] << 16) | ((uint32_t) p[2] << 8) | p[3];
    }
    void block(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = be(p + 4 * i);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rol(w[i - 15], 7) ^ rol(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rol(w[i - 2], 17) ^ rol(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rol(e, 6) ^ rol(e, 11) ^ rol(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rol(a, 2) ^ rol(a, 13) ^ rol(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + mj;
            hh = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
    }
    void add(const uint8_t* p, size_t len) {
        total += len;
        while (len > 0) {
            const size_t m = std::min(len, sizeof buf - n);
            std::memcpy(buf + n, p, m);
            n += m, p += m, len -= m;
            if (n == sizeof buf) block(buf), n = 0;
        }
    }
    void add(const char* s) { add((const uint8_t*) s, std::strlen(s)); }
    std::string hex() {
        const uint64_t bits = total * 8;
        const uint8_t one = 0x80, zero = 0;
        add(&one, 1);
        while (n != 56) add(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = (uint8_t) (bits >> (56 - 8 * i));
        add(len, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", (unsigned) h[i]);
        return std::string(out, 64);
    }
};

// The sample in a format 2 header: sha256 of the model's byte count and three 4 MiB windows, the first, the middle
// and the last, read from the mapped files' views (which are the model's bytes, in order).  About 12 MiB read.
std::string model_sample(const std::vector<std::pair<const uint8_t*, size_t>>& views, uint64_t bytes) {
    Sha256 sha;
    sha.add(std::to_string(bytes).c_str());
    constexpr size_t kWin = size_t(4) << 20;
    const auto feed = [&](uint64_t off, size_t len) {
        for (const auto& [base, size] : views) {
            if (!base) continue;
            if (off >= size) {
                off -= size;
                continue;
            }
            const size_t take = (size_t) std::min<uint64_t>(len, size - off);
            sha.add(base + off, take);
            len -= take;
            off = 0;
            if (len == 0) return;
        }
    };
    if (bytes > 0) {
        feed(0, (size_t) std::min<uint64_t>(kWin, bytes));
        if (bytes > 2 * kWin) feed(bytes / 2 - kWin / 2, kWin);
        if (bytes > kWin) feed(bytes - kWin, (size_t) std::min<uint64_t>(kWin, bytes));
    }
    return sha.hex();
}

// The heat map's file is the profile's, with this suffix, in the lab's pack folder beside it (never the repo).  A
// full map is about 650 KiB; a file past this is not one, and the read refuses it rather than grow a string.
constexpr size_t kHeatTextCap = size_t(4) << 20;

// The policy's four resident states, as the heat file's five: a staged resident is a prediction (P), a warm one the
// buffer (B), a hot one working (W), and a cold one is out (0).  Corpus (4) is sustained use across re-ranks and is
// never claimed from one snapshot, so this writer never emits it; a brain that earns it writes it later.
unsigned char heat_tier(hyper::core::Residency r) {
    switch (r) {
        case hyper::core::Residency::cold: return 0;
        case hyper::core::Residency::stage: return 1;
        case hyper::core::Residency::warm: return 2;
        case hyper::core::Residency::hot: return 3;
    }
    return 0;
}
}  // namespace

// The profile, format 2, written once on unload (main.cpp: no timer, no per-request save).  It carries the model's
// identity (bytes, arch, MoE layers, experts a layer, routed a token, a 12 MiB sample hash), the wall-clock save time,
// and one fixed record a (layer, expert): used (the lifetime rating, uint32 saturating) and hot (the task rating,
// uint16 scaled by kHotScale).  An unchanged session writes nothing.  Temp file, flush, one atomic replace.
void Engine::save_profile() const {
    // The heat map first, so a profile write that throws cannot keep the brain's file from being saved.  It has its
    // own path and identity and never throws; a split writes nothing (there is no single-card view).
    write_heat_map();
    if (opt_.profile.empty()) return;
    // every card's engine counts its own layers' experts; the file has all of them together
    const Engine* last = this;
    while (last->next_) last = last->next_.get();
    std::vector<int64_t> all_used = last->prior_;
    std::vector<float> all_hot;
    for (const Engine* e = this; e; e = e->next_.get()) {
        if (all_used.size() < e->use_.size()) all_used.resize(e->use_.size(), 0);
        for (size_t i = 0; i < e->use_.size(); ++i) all_used[i] += e->use_[i];
        if (all_hot.size() < e->recent_.size()) all_hot.resize(e->recent_.size(), 0.f);
        for (size_t i = 0; i < e->recent_.size(); ++i)
            all_hot[i] += e->policy_ ? e->policy_->frequency(i) : e->recent_[i];
    }
    // Nothing changed since the load (the counts are the profile's own): no write.
    uint64_t sum = 1469598103934665603ull;
    const auto mix = [&sum](uint64_t v) { sum ^= v; sum *= 1099511628211ull; };
    for (int64_t v : all_used) mix((uint64_t) std::max<int64_t>(0, v));
    for (float v : all_hot) mix((uint64_t) std::lround(std::max(0.0, (double) v) * kHotScale));
    if (!next_ && sum == profile_hash_) return;
    // a temp file of this process alone: two engines writing one fixed name interleave under "w" and the rename
    // then publishes a garbled file over a good one
#ifdef _WIN32
    const std::string tmp = opt_.profile + "." + std::to_string((unsigned long) GetCurrentProcessId()) + ".tmp";
#else
    const std::string tmp = opt_.profile + "." + std::to_string((unsigned long) getpid()) + ".tmp";
#endif
    FILE* f = hyper::platform::fopen_utf8(tmp.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + tmp);
    const int64_t stamp = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const uint64_t bytes = gg_ ? gg_->bytes() : 0;
    std::fprintf(f, "hyper-expert-profile 2\n");
    std::fprintf(f, "model-bytes %llu\n", (unsigned long long) bytes);
    std::fprintf(f, "model-arch %s\n", family_log_ ? family_log_ : "");
    std::fprintf(f, "model-layer %d\n", n_moe_);
    std::fprintf(f, "model-expert %d\n", n_expert_);
    std::fprintf(f, "model-routed %d\n", n_used_);
    std::fprintf(f, "model-sample %s\n", gg_ ? model_sample(gg_->views(), bytes).c_str() : "");
    std::fprintf(f, "saved %lld\n", (long long) stamp);
    std::fprintf(f, "layer expert used hot\n");
    const size_t n = all_used.size();
    // hot is round(recent * kHotScale) in a uint16.  read_profile2() scales it by 2^(-idle / 0.5 h), which falls
    // below one stored unit at about 8 h; the next save would then write 0 for every expert, although the order
    // itself never changed (both shares are re-normalized at load).  Normalize to the full uint16 so the order
    // survives the round trip.  The load path is unchanged.
    double hot_max = 0.0;
    for (float v : all_hot) hot_max = std::max(hot_max, (double) v);
    const double hot_gain = hot_max > 0.0 ? std::min(65535.0 / (hot_max * kHotScale), 1e9) : 1.0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t u = std::clamp<int64_t>(all_used[i], 0, 0xffffffffll);
        const long hot = std::lround(std::max(0.0, (double) all_hot[i]) * kHotScale * hot_gain);
        std::fprintf(f, "%d %d %llu %ld\n", (int) (i / (size_t) n_expert_), (int) (i % (size_t) n_expert_),
                     (unsigned long long) u, std::min(hot, 65535L));
    }
    std::fflush(f);
    const bool closed = std::fclose(f) == 0;
#ifdef _WIN32
    bool moved = false;
    if (closed) {
        std::wstring wtmp, wfinal;
        if (hyper::platform::widen_utf8(tmp, wtmp) && hyper::platform::widen_utf8(opt_.profile, wfinal)) {
            if (MoveFileExW(wtmp.c_str(), wfinal.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                moved = true;
            } else if (GetLastError() == ERROR_SHARING_VIOLATION) {
                // the lab or a viewer still holds the old profile: keep it rather than fail the unload
                std::fprintf(stderr, "hyper: the expert profile is open elsewhere; kept the previous one (%s)\n",
                             opt_.profile.c_str());
                (void) DeleteFileW(wtmp.c_str());
                return;
            }
        }
    }
#else
    const bool moved = closed && std::rename(tmp.c_str(), opt_.profile.c_str()) == 0;
#endif
    if (!moved) throw std::runtime_error("cannot write " + opt_.profile);
}

// The live cache, for the lab's Heat Map: the profile's own records plus whether the expert is in VRAM right now and
// how long it has been idle, written beside the profile while an answer is being written.  A card of a split writes
// nothing (its layers are not the whole model).  Never throws: the map is a view, never a reason to fail a run.
void Engine::write_live_heat() const {
    if (opt_.profile.empty() || next_ || split_ || recent_.empty()) return;
    const std::string path = opt_.profile + ".live";
    const std::string tmp = path + ".tmp";
    FILE* f = hyper::platform::fopen_utf8(tmp.c_str(), "w");
    if (!f) return;
    const size_t n = recent_.size();
    int cached = 0;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.slot.size() != (size_t) n_expert_) continue;   // a dense layer has no experts
        for (int e = 0; e < n_expert_; ++e)
            if (L.slot[(size_t) e]) ++cached;
    }
    const int64_t stamp = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    std::fprintf(f, "hyper-expert-live 1\n");
    std::fprintf(f, "model-arch %s\n", family_log_ ? family_log_ : "");
    std::fprintf(f, "model-layer %d\n", n_moe_);
    std::fprintf(f, "model-expert %d\n", n_expert_);
    std::fprintf(f, "model-routed %d\n", n_used_);
    std::fprintf(f, "live-cached %d\n", cached);
    std::fprintf(f, "live-total %d\n", n_moe_ * n_expert_);
    std::fprintf(f, "live-hit %d\n", (int) std::lround(std::max(0.f, hit_avg_) * 100.f));
    std::fprintf(f, "live-swaps %llu\n", (unsigned long long) stats_.swapped_experts);
    std::fprintf(f, "live-vram-free %lld\n", (long long) vram_free_mib());
    std::fprintf(f, "live-reserve %d\n", reserve_mib_);
    std::fprintf(f, "saved %lld\n", (long long) stamp);
    std::fprintf(f, "layer expert used hot vram age\n");
    for (size_t i = 0; i < n; ++i) {
        const int il = (int) (i / (size_t) n_expert_), e = (int) (i % (size_t) n_expert_);
        const int64_t used = (prior_.size() > i ? prior_[i] : 0) + (use_.size() > i ? use_[i] : 0);
        const long hot = std::lround(std::max(0.0, policy_ ? (double) policy_->frequency(i) : (double) recent_[i]) *
                                     kHotScale);
        const int vram = layers_[(size_t) il].slot.size() == (size_t) n_expert_ &&
                                 layers_[(size_t) il].slot[(size_t) e] ? 1 : 0;
        const int age = age_.size() > i ? (int) age_[i] : 0;
        std::fprintf(f, "%d %d %lld %ld %d %d\n", il, e, (long long) used, std::min(hot, 65535L), vram, age);
    }
    std::fflush(f);
    const bool closed = std::fclose(f) == 0;
#ifdef _WIN32
    if (closed) {
        std::wstring wtmp, wfinal;
        if (hyper::platform::widen_utf8(tmp, wtmp) && hyper::platform::widen_utf8(path, wfinal))
            (void) MoveFileExW(wtmp.c_str(), wfinal.c_str(), MOVEFILE_REPLACE_EXISTING);   // best effort
    }
#else
    if (closed) std::rename(tmp.c_str(), path.c_str());
#endif
}

// Read the heat map once, at load, into heat_prior_.  The identity is checked before any row is used, exactly as the
// profile does, so a file for another GGUF never seeds the cache.  One line says what happened; a missing file says
// nothing, because the first unload writes it.
void Engine::load_heat_map(const std::string& path, uint64_t bytes, const std::string& arch,
                           const std::string& sample) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return;
    std::string text;
    FILE* f = hyper::platform::fopen_utf8(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "hyper: heat map: unreadable, ignored (%s)\n", path.c_str());
        return;
    }
    char buf[1 << 16];
    size_t got = 0;
    while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) {
        text.append(buf, got);
        if (text.size() > kHeatTextCap) break;
    }
    const bool clean = std::ferror(f) == 0;
    std::fclose(f);
    if (!clean || text.size() > kHeatTextCap) {
        std::fprintf(stderr, "hyper: heat map: unreadable, ignored (%s)\n", path.c_str());
        return;
    }
    hyper::expert_brain::Map m;
    if (!hyper::expert_brain::decode(text, m)) {
        std::fprintf(stderr, "hyper: heat map: not a heat map, ignored (%s)\n", path.c_str());
        return;
    }
    if (!hyper::expert_brain::same_model(m, bytes, arch, sample)) {
        std::fprintf(stderr, "hyper: heat map: another model, ignored (%s)\n", path.c_str());
        return;
    }
    heat_runs_ = m.runs;
    const size_t ne_all = layers_.size() * (size_t) n_expert_;
    if (ne_all == 0) return;
    heat_prior_.assign(ne_all, 0.f);
    size_t kept = 0;
    for (const hyper::expert_brain::Entry& e : m.entries) {
        if (e.layer < 0 || (size_t) e.layer >= layers_.size()) continue;
        if (e.expert < 0 || e.expert >= n_expert_) continue;
        if (!layers_[(size_t) e.layer].moe) continue;   // a dense layer has no routed expert
        if (!(e.heat > 0.f)) continue;
        const size_t i = (size_t) e.layer * (size_t) n_expert_ + (size_t) e.expert;
        heat_prior_[i] = std::max(heat_prior_[i], e.heat);
        ++kept;
    }
    if (kept == 0) {
        heat_prior_.clear();
        std::fprintf(stderr, "hyper: heat map: read, no row for this shape, ignored (%s)\n", path.c_str());
        return;
    }
    std::fprintf(stderr, "hyper: heat map: read %zu rows, %zu seed the cache (%s)\n", m.entries.size(), kept,
                 path.c_str());
}

// Write the heat map, format "hyper-expert-heat", atomically: a temp file of this process alone, then one replace.
// The heat is the policy's own decayed count (the brain's heat is one per routed hit, decayed in place), tier is the
// policy's state mapped by heat_tier(), and the identity is the profile's.  Never throws: two fprintf rows of bad news
// at worst, because a view of the cache is never a reason to fail an unload.
void Engine::write_heat_map() const {
    if (!heat_on_ || heat_path_.empty() || next_ || split_ || !gg_ || recent_.empty()) return;
    if (n_moe_ == 0 || n_expert_ <= 0 || layers_.empty()) return;
    hyper::expert_brain::Map m;
    m.model_bytes = gg_->bytes();
    m.model_arch = family_log_ ? family_log_ : "";
    m.n_layer = n_moe_;
    m.n_expert = n_expert_;
    m.n_routed = n_used_;
    m.model_sample = model_sample_.empty() ? model_sample(gg_->views(), m.model_bytes) : model_sample_;
    m.runs = heat_runs_ + 1;
    m.updated = (unsigned long long) std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::seconds>(
                                                             std::chrono::system_clock::now().time_since_epoch())
                                                             .count());
    const size_t nl = layers_.size();
    std::vector<float> best(nl, 0.f);
    if (policy_)
        for (size_t il = 0; il < nl; ++il)
            if (layers_[il].moe)
                for (int e = 0; e < n_expert_; ++e)
                    best[il] = std::max(best[il], policy_->value(il * (size_t) n_expert_ + (size_t) e));
    const long long clock = policy_ ? policy_->clock() : 0;
    for (size_t il = 0; il < nl; ++il) {
        if (!layers_[il].moe) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = il * (size_t) n_expert_ + (size_t) e;
            // With --expert-policy classic there is no policy and the profile's own hot stands in; the file is then a
            // view of the last task only.  The default run is adaptive and writes the policy's own numbers.
            const float heat = policy_ ? policy_->frequency(i) : (i < recent_.size() ? recent_[i] : 0.f);
            if (!(heat > 0.f)) continue;
            hyper::expert_brain::Entry row;
            row.layer = (int) il;
            row.expert = e;
            row.heat = heat;
            const float ago = policy_ ? policy_->age(i) : -1.f;   // tokens since its last use, -1 when never routed
            row.last_seen = ago >= 0.f && clock > (long long) ago ? (unsigned long long) (clock - (long long) ago) : 0;
            const int64_t life = (i < prior_.size() ? std::max<int64_t>(0, prior_[i]) : 0) +
                                 (i < use_.size() ? std::max<int64_t>(0, use_[i]) : 0);
            row.visits = (unsigned int) std::min<int64_t>(life, 4294967295ll);
            row.tier = policy_ ? heat_tier(policy_->tier(i, best[il])) : 0;
            m.entries.push_back(row);
        }
    }
    // The session's own routed-pick counts fold in here, the file's one writer (HYPER_QWEN4_HEAT_EVICT=1 counts
    // at moe.cpp's classification and rows.cpp's count_ fold).  rows = 0: the rows above are this session's live
    // view, already decayed inside the policy, so the fold adds the raw counts and decays nothing twice; a fold
    // into an older map is what fold_session()'s rows argument is for.  clock is the written-token position, the
    // stamp a folded row earns.  count_visits = false: heat_use_ counts the same routed picks as use_, and each
    // row above already wrote prior_ + use_ as its visits, so adding them here would count one touch twice and
    // the next load's prior_ would inherit the doubling.  Heat is the score, not a counter, and it is the field
    // this fold exists to carry.  With the heat arm off every count is zero, so this adds no row and no byte.
    const std::size_t ne_all = layers_.size() * static_cast<std::size_t>(n_expert_);
    if (ne_all != 0 && heat_use_.size() == ne_all) {
        const unsigned long long stamp = clock > 0 ? static_cast<unsigned long long>(clock) : 0ull;
        hyper::expert_brain::fold_session(m, heat_use_.data(), layers_.size(),
                                          static_cast<std::size_t>(n_expert_), 0, stamp, 1.0,
                                          hyper::expert_brain::Map::kHalfLifeRows, false);
    }
    hyper::expert_brain::trim(m);   // the schema's cap, highest heat kept, then (layer, expert) order
    std::string text;
    if (!hyper::expert_brain::encode(m, text)) {
        std::fprintf(stderr, "hyper: heat map: not written, the map did not encode\n");
        return;
    }
#ifdef _WIN32
    const std::string tmp = heat_path_ + "." + std::to_string((unsigned long) GetCurrentProcessId()) + ".tmp";
#else
    const std::string tmp = heat_path_ + "." + std::to_string((unsigned long) getpid()) + ".tmp";
#endif
    FILE* f = hyper::platform::fopen_utf8(tmp.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "hyper: heat map: cannot write %s\n", tmp.c_str());
        return;
    }
    const bool wrote = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    std::fflush(f);
    const bool closed = std::fclose(f) == 0;
#ifdef _WIN32
    std::wstring wtmp, wfinal;
    const bool wide = hyper::platform::widen_utf8(tmp, wtmp) && hyper::platform::widen_utf8(heat_path_, wfinal);
    const bool moved = wide && wrote && closed &&
                       MoveFileExW(wtmp.c_str(), wfinal.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
    if (!moved && wide) (void) DeleteFileW(wtmp.c_str());
#else
    const bool moved = wrote && closed && std::rename(tmp.c_str(), heat_path_.c_str()) == 0;
    if (!moved) std::remove(tmp.c_str());
#endif
    if (!moved) std::fprintf(stderr, "hyper: heat map: not written (%s)\n", heat_path_.c_str());
}

}  // namespace hyper
