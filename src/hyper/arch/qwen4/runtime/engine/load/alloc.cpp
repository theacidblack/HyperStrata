// src/hyper/arch/qwen4/runtime/engine/load/alloc.cpp - open(), the allocation plan and the RAM budget of the Qwen4 engine, split out of load.cpp.
#include "runtime/engine.hpp"
#include "runtime/draft_sync.hpp"
#include "runtime/env_policy.hpp"
#include "runtime/net_load/report.hpp"
#include "runtime/halves_policy.hpp"
#include "runtime/read_policy.hpp"
#include "runtime/router_ahead.hpp"
#include "runtime/net_load/policy.hpp"
#include "runtime/engine/experts/chunk_auto.hpp"
#include "runtime/engine/experts/prefill_chunk.hpp"
#include "runtime/engine/experts/device_hits.hpp"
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
// (moe_rows()): one launch a class, the class list from experts/moe_group.hpp.  kClasses sizes the tables below
// for the most classes a runtime ladder may make; the walks use qwen4::group_classes(), the runtime count.
constexpr int kClasses = qwen4::kMaxGroupClasses;   // the most tile classes a runtime ladder makes

constexpr int kMaxStagedTiles = 8;   // the most size classes HYPER_STAGED_TILE_KINDS makes of the staged experts

// HYPER_SPLIT_MOE=1: the experts outside VRAM that one decode group stages to VRAM and computes on the card, beside
// the CPU's (moe()).  Bounded by the lane's buffers and by one add_scaled()'s rows.
constexpr int kSplitRows = 8;

// The profile's hot term is a uint16 scaled by kHotScale; hot above 65535/16 saturates.
constexpr double kHotScale = 16.0;

size_t up_to(size_t n, size_t grain) { return (n + grain - 1) / grain * grain; }

// The first layer of each card's share of n_layer layers, for Options::layer_split on `cards` cards; empty: no
// split.  "auto" shares the layers' bytes out by each card's free VRAM, less what every card's engine takes beside
// its layers and, on the last card, the output and the draft block.  Then every card caches about the same share
// of its layers' experts, which is where a byte of VRAM on one is worth as much as on another.
std::vector<int> layer_starts(const std::string& split, const Shards& file, int n_layer, int cards) {
    if (split.empty() || cards < 2) return {};
    std::vector<int> starts{0};
    if (split != "auto") {
        for (size_t at = 0; at < split.size();) {
            const size_t comma = std::min(split.find(',', at), split.size());
            const std::string s = split.substr(at, comma - at);
            char* end = nullptr;
            const long v = std::strtol(s.c_str(), &end, 10);
            // the last card keeps two layers at least: a draft model reads the last two layers' caches
            if (s.empty() || *end || v <= starts.back() || v > n_layer - 2)
                throw std::runtime_error("--layer-split " + split + ": the first layer of each later card, rising, "
                                         "between 1 and " + std::to_string(n_layer - 2) + " (\"auto\" shares them "
                                         "out by each card's free VRAM)");
            starts.push_back((int) v);
            at = comma + 1;
        }
        if ((int) starts.size() > cards)
            throw std::runtime_error("--layer-split " + split + " is for " + std::to_string(starts.size()) +
                                     " cards; this process sees " + std::to_string(cards));
        return starts;
    }
    if (n_layer < 2 * cards) throw std::runtime_error("the model has too few layers to split them on " + std::to_string(cards) + " cards");
    std::vector<double> before((size_t) n_layer + 1, 0.0);   // the bytes of the layers before each one
    double head = 0;
    file.each([&](const TensorInfo& t) {
        int il = -1;
        if (std::sscanf(t.name.c_str(), "blk.%d.", &il) == 1 && il >= 0 && il < n_layer)
            before[(size_t) il + 1] += (double) file.payload(t);
        else if (il >= n_layer || t.name == "output.weight")   // the draft block, the output
            head += (double) file.payload(t);
    });
    if (!file.find("output.weight") && file.find("token_embd.weight"))   // the output is the token table
        head += (double) file.payload(*file.find("token_embd.weight"));
    for (int il = 0; il < n_layer; ++il) before[(size_t) il + 1] += before[(size_t) il];
    constexpr double kBeside = 1.5 * double(1ull << 30);   // scratch, the staging buffer and the reserve, about
    std::vector<double> room((size_t) cards);
    double all_room = 0;
    for (int d = 0; d < cards; ++d) {
        size_t free_b = 0, total_b = 0;
        ck(cudaSetDevice(d), "cudaSetDevice");
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        room[(size_t) d] = std::max((double) free_b - kBeside - (d == cards - 1 ? head : 0.0), double(1ull << 28));
        all_room += room[(size_t) d];
    }
    double share = 0;
    for (int d = 1; d < cards; ++d) {
        share += room[(size_t) d - 1] / all_room;
        int il = starts.back() + 1;   // card d starts where the layers before it pass the cards before it's share
        while (il < n_layer - 2 * (cards - d) && before[(size_t) il] < share * before[(size_t) n_layer]) ++il;
        starts.push_back(il);
    }
    return starts;
}

// The single registration point for a model family.  One row says which arch strings a family's files declare,
// one descriptor says what that family's caches and router allow.  Engine::open() and Engine::load() read them:
// a family is added here and nowhere else.
enum class Family { kQwen4 };

struct FamilyDesc {
    const char* arch;     ///< the canonical arch name: what the checks and logs call the family
    const char* display;  ///< the name --help prints for the family
    bool kv_q4_0;         ///< the K and V caches can be q4_0, the default
    bool kv_q8_0;         ///< ... can be q8_0 (--kv, opt-in)
    bool kv_fp16;         ///< ... can be fp16 (--kv, opt-in)
    bool cache_bias;      ///< --cache-bias applies: moe() weighs the picks as a softmax of their scores, which is how
                          ///< this family's router does
    int reserve_mib;      ///< the least VRAM kept free beside the expert cache: what this family's read and this
                          ///< card need for the launches, the pool and the MIG work space.  A smaller
                          ///< --vram-reserve-mib is raised to it.  0: the default alone decides.
    int swap_prefill_mib; ///< --phase-swap's P when the caller names none: free VRAM the expert cache gives up for a
                          ///< prompt read of 2048 tokens or more.  0: no swap.
    int swap_decode_mib;  ///< --phase-swap's D when the caller names none: free VRAM left when the cache fills back
                          ///< for the answer.  0: the cache is not filled back.
    bool moe_pipeline;    ///< moe() posts the layer's CPU experts and moe_add() joins them, instead of moe() blocking on
                          ///< them (the deferred path, Qwen4 only)
};

constexpr FamilyDesc kFamilies[] = {
    // Qwen4 swaps for a long prompt: if the card is short of room the expert cache gives back its least used
    // experts so the read's staging buffer and prompt rows fit, and end_read() fills the cache again for the answer.
    // P and D are a floor, not a target: nothing is given up when the card already has P MiB free.  PENDING: the
    // exact P and D are unmeasured; 1024/512 is the 8 GB card's working point from 2026-11-28.
    // Qwen4-35B-A3B: q4_0 is the default KV, q8_0 and fp16 are opt-in (owner order 2026-11-26).  No cache bias
    // until its router is measured.  The swap is on (owner order 2026-12-04): a 16k read must not page its own
    // rows while the PLE table streams from disk.  moe_pipeline: its decode routes misses to the CPU, and the
    // join is deferred from moe() to moe_add() (see moe_add());
    /* kQwen4    */ {"qwen4exp", "Qwen4", true, true, true, false, 0, 1024, 512, true},
};

struct ArchName {
    const char* arch;
    Family family;
    const char* display;  ///< the name --help prints for this arch
};

// The arch strings the GGUF files declare.  Qwen4-35B-A3B declares "qwen4exp".
constexpr ArchName kArchNames[] = {
    {"qwen4exp", Family::kQwen4, "Qwen4"},
};

constexpr const FamilyDesc& family_desc(Family f) { return kFamilies[(int) f]; }

// The one control arm for the deferred CPU experts (moe_pipeline_): HYPER_MOE_PIPELINE=0 runs the blocking path, so a
// same-binary A/B can credit or refuse the change.  Read once at open(); no cost on the hot path.
inline bool moe_pipeline_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_MOE_PIPELINE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

// The family a general.architecture names, or nullptr when this engine does not run it.
const ArchName* find_arch(const std::string& name) {
    for (const ArchName& a : kArchNames)
        if (name == a.arch) return &a;
    return nullptr;
}

// "a, b and c": the canonical names of the families that allow `field`, in table order.
std::string family_list(bool FamilyDesc::*field) {
    std::string out;
    int n = 0;
    for (const FamilyDesc& f : kFamilies) {
        if (!(f.*field)) continue;
        out += n == 0 ? "" : n == 1 ? " and " : ", ";
        out += f.arch;
        ++n;
    }
    return out;
}
}  // namespace

// A container whose memory is not much more than the model's files.  The file cache cannot hold them beside
// the engine, so an answer reads experts from the disk: on a pod with 80 GiB and two RTX 3080s, a recorded model's
// 79 GB file wrote at 6 tokens/s where 20.  And the pod ended the engine with SIGKILL in half of its long reads,
// within 2% of the limit, with no OOM kill counted by the kernel.  Said once at load; the remedy is RAM.
void Engine::mind_memory() {
#ifdef __linux__
    if (split_ && lo_ > 0) return;   // the first card's engine says it for all of them
    static const char* const files[] = {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"};
    unsigned long long limit = 0;
    for (const char* path : files) {
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        if (std::fscanf(f, "%llu", &limit) != 1) limit = 0;   // "max" when there is none
        std::fclose(f);
        break;
    }
    if (limit == 0 || limit >= (1ULL << 50)) return;   // none, or one beyond any machine's RAM
    const uint64_t file = gg_->bytes() + (dg_ ? dg_->bytes() : 0);
    if (file + (8ULL << 30) <= limit) return;   // the engine and the rest of the container take a few GiB
    std::fprintf(stderr, "hyper: the model's files are %.1f GiB and the container has %.1f GiB: the file "
                         "cache cannot hold them beside the engine, so answers will read experts from the disk, "
                         "and the container may end the engine\n",
                 (double) file / (1 << 30), (double) limit / (1 << 30));
#endif
}

// The engine for a model file: its general.architecture says which.
std::unique_ptr<Engine> Engine::open(const Options& o) {
    const Shards file(o.model);
    const MetaValue* arch = file.get("general.architecture");
    const std::string name = arch ? arch->s : std::string();
    const ArchName* runner = find_arch(name);
    // The picture path is per arch (vision_registry.hpp).  An arch without one refuses --mmproj here, before
    // any projector is allocated, so its text path is exactly what it was.
    if (const std::string why = mmproj_refusal(name, o.mmproj); !why.empty())
        throw std::runtime_error(why);
    // An arch the engine does not run has no capabilities, so the checks below still answer its --kv choice first,
    // as they did before the table; the factory's own message is kept for when they pass.
    constexpr FamilyDesc kNoFamily{"", "", false, false, false, false, 0, 0, 0};
    const FamilyDesc& family = runner ? family_desc(runner->family) : kNoFamily;
    if (o.kv_format == KvFmt::kQ8_0 && !family.kv_q8_0)
        throw std::runtime_error("--kv q8_0 is supported for " + family_list(&FamilyDesc::kv_q8_0) +
                                 " models; this is a '" + name + "' model");
    // q4_0 is every family's: the same Q4_0 blocks, the same readers.  A window layer's ring is a run of rows.
    if (o.kv_format == KvFmt::kQ4_0 && !family.kv_q4_0)
        throw std::runtime_error("--kv q4_0 is supported for " + family_list(&FamilyDesc::kv_q4_0) + " models; this "
                                 "is a '" + name + "' model");
    // fp16 is the opt-in format of every family: each one's readers take all three.
    if (runner && o.kv_format == KvFmt::kFp16 && !family.kv_fp16)
        throw std::runtime_error("--kv fp16 is supported for " + family_list(&FamilyDesc::kv_fp16) +
                                 " models; this is a '" + name + "' model");
    if (o.kv_format == KvFmt::kInt8 || o.kv_format == KvFmt::kInt8K)
        throw std::runtime_error("--kv int8 and --kv int8k are not supported by this engine; use q4_0 or q8_0");
    if (o.cache_bias > 0.f && !family.cache_bias)
        throw std::runtime_error("--cache-bias is supported for " + family_list(&FamilyDesc::cache_bias) +
                                 " models; this is a '" + name + "' model");
    const auto make = [&]() -> std::unique_ptr<Engine> {
        if (runner)
            switch (runner->family) {
                case Family::kQwen4: return std::make_unique<Qwen4>();
            }
        throw std::runtime_error(o.model + " is a '" + name + "' model, which this engine does not run");
    };
    int cards = 1, devices = 1;
    // A family whose unit runs on one card is refused before any chain is built: "auto" means "place it
    // automatically", which here is one card, and an explicit split names a boundary the unit cannot place
    // (a unit that loops a core applies it over its slots, so a split lands inside it and the second card would run
    // layers with no cache).  The rule is one table, runtime/family_split.hpp.
    std::string split = o.layer_split;
    if (!hyper::core::resolve_family_split(family.arch, split))
        throw std::runtime_error(std::string(family.display) +
                                 " runs on one card; --layer-split is not supported for it");
    if (!split.empty()) ck(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    cards = devices;
    // HYPER_CARD_KINDS=N: a split's N parts on the devices there are, in turn, so that a split is tried on one card
    if (const char* v = std::getenv("HYPER_CARD_KINDS"); v && !split.empty()) cards = std::max(1, std::atoi(v));
    std::vector<int> starts;
    if (cards > 1) {
        const MetaValue* blocks = file.get(name + ".block_count");
        const MetaValue* nextn = file.get(name + ".nextn_predict_layers");
        if (!blocks) throw std::runtime_error("the GGUF has no " + name + ".block_count");
        int was = 0;
        ck(cudaGetDevice(&was), "cudaGetDevice");
        starts = layer_starts(split, file, (int) blocks->u - (nextn ? (int) nextn->u : 0), cards);
        ck(cudaSetDevice(was), "cudaSetDevice");
    }
    if (starts.empty()) {
        std::unique_ptr<Engine> engine = make();
        engine->family_log_ = family.arch;
        engine->arch_log_ = runner->arch;
        engine->family_reserve_mib_ = family.reserve_mib;
        engine->family_swap_prefill_mib_ = family.swap_prefill_mib;
        engine->family_swap_decode_mib_ = family.swap_decode_mib;
        engine->moe_pipeline_ = family.moe_pipeline && moe_pipeline_enabled();
        engine->load(o);
        return engine;
    }

    // a card after another, each with the next run of layers; the last one has the output and the draft block
    std::unique_ptr<Engine> first;
    Engine* prev = nullptr;
    for (size_t k = 0; k < starts.size(); ++k) {
        std::unique_ptr<Engine> e = make();
        e->family_log_ = family.arch;
        e->arch_log_ = runner->arch;
        e->family_reserve_mib_ = family.reserve_mib;
        e->family_swap_prefill_mib_ = family.swap_prefill_mib;
        e->family_swap_decode_mib_ = family.swap_decode_mib;
        e->moe_pipeline_ = family.moe_pipeline && moe_pipeline_enabled();
        const bool last = k + 1 == starts.size();
        Options so = o;
        if (!last) {
            so.draft = false;
            so.draft_model.clear();
            so.dflash2_model.clear();
        }
        if (first) {
            so.window = first->opt_.window;   // every card's windows are the first one's
            e->workers_ = first->workers_;
        }
        e->lo_ = starts[k];
        e->end_ = last ? -1 : starts[k + 1];
        e->split_ = true;
        ck(cudaSetDevice((int) k % devices), "cudaSetDevice");
        try {
            e->load(so);
        } catch (const std::runtime_error& err) {
            throw std::runtime_error("card " + std::to_string(k) + ": " + err.what());
        }
        Engine* at = e.get();
        if (prev) prev->next_ = std::move(e);
        else first = std::move(e);
        prev = at;
    }
    ck(cudaSetDevice(0), "cudaSetDevice");
    int k = 0;
    for (const Engine* e = first.get(); e; e = e->next_.get(), ++k)
        std::fprintf(stderr, "hyper: layers %d to %d on card %d: %d of %d routed experts in VRAM (%.1f GiB)\n",
                     e->lo_, e->hi_ - 1, k, e->cached_, e->n_moe_ * e->n_expert_, double(e->exp_at_) / double(1ull << 30));
    return first;
}

// --expert-policy adaptive: build the policy's table once, from the profile's hot counts and the terms
// refresh_scores()/refresh_partners() just computed.  It keeps its own clock and per-expert decay; recent_ stays as
// it is for the profile file and the heat map, so a run with the fixed margin is bit-for-bit what it was.
void Engine::init_policy() {
    if (opt_.expert_policy == 0 || policy_) return;
    const size_t ne_all = layers_.size() * (size_t) n_expert_;
    if (ne_all == 0) return;
    policy_ = std::make_unique<hyper::core::ExpertPolicy>();
    policy_->resize(ne_all, (size_t) n_expert_);
    policy_->set_half_life((float) swap_half_);
    policy_->set_stage_budget((float) opt_.expert_stage_mib * 1024.f * 1024.f);
    // The geometry knobs.  Each is inert at 0, so a run that sets none passes exactly the constants the policy
    // shipped with.  One line names whatever was moved, so a measured run says how its cache was tuned.
    if (opt_.expert_half_min > 0.f || opt_.expert_half_max > 0.f) {
        const float lo = opt_.expert_half_min > 0.f ? opt_.expert_half_min : 0.f;
        const float hi = opt_.expert_half_max > 0.f ? opt_.expert_half_max : 0.f;
        policy_->set_half_bounds(lo, hi);
    }
    if (opt_.expert_half_step > 0.f) policy_->set_half_step(opt_.expert_half_step);
    if (opt_.expert_adapt_every > 0) policy_->set_adapt_every(opt_.expert_adapt_every);
    if (opt_.expert_admit_margin > 0.f) policy_->set_admit_margin(opt_.expert_admit_margin);
    if (opt_.expert_margin > 0.f) policy_->set_margin(opt_.expert_margin);
    if (opt_.expert_stage_min_share > 0) policy_->set_stage_min_share((float) opt_.expert_stage_min_share / 100.f);
    hit_target_ = opt_.expert_hit_target > 0.f ? std::clamp(opt_.expert_hit_target / 100.f, 0.01f, 0.99f) : 0.f;
    if (opt_.expert_half_min > 0.f || opt_.expert_half_max > 0.f || opt_.expert_half_step > 0.f ||
        opt_.expert_adapt_every > 0 || opt_.expert_admit_margin > 0.f || opt_.expert_margin > 0.f ||
        opt_.expert_stage_min_share > 0 || hit_target_ > 0.f) {
        std::fprintf(stderr,
                     "hyper: expert cache tuning: half %.0f..%.0f, step %.2f, adapt every %lld tokens, "
                     "admit margin %s, evict margin %.2f, stage floor %.0f%%, hit target %s\n",
                     (double) policy_->half_min(), (double) policy_->half_max(), (double) policy_->half_step(),
                     (long long) policy_->adapt_every(),
                     policy_->admit_margin_setting() > 0.f ? "fixed" : "from the hit rate",
                     (double) policy_->margin_setting(), (double) (policy_->stage_min_share() * 100.f),
                     hit_target_ > 0.f ? "set" : "off");
    }
    // HYPER_EXPERT_CACHE=v2: the statistical predictors, each switchable for a same-binary A/B.  Every one of them
    // leaves the model alone and adds no forward pass; they fill the policy's one prediction channel.
    if (cache_gen_ >= 2) {
        const auto on = [](const char* name) {
            const char* v = std::getenv(name);
            return !(v && v[0] == '0');
        };
        pred_layer_ = on("HYPER_EXPERT_CACHE_LAYER");
        pred_context_ = on("HYPER_EXPERT_CACHE_CONTEXT");
        pred_partner_ = on("HYPER_EXPERT_CACHE_PARTNER");
        // observe() records the order stream only when the partner predictor reads it: off, that is one ring
        // write per routed token per layer for nothing, on every token of a decode.
        hint_.set_next(pred_partner_);
        policy_->enable_predictors(pred_layer_, pred_context_, pred_partner_);
        std::fprintf(stderr, "hyper: expert predictors: layer %s, context %s, partner %s\n",
                     pred_layer_ ? "on" : "off", pred_context_ ? "on" : "off", pred_partner_ ? "on" : "off");
    }
    // --expert-admit: the launcher's per-arch default, so the best-tested rule ships without the owner editing a
    // config.  The expected-value rule is capacity-independent: it reads the engine's own measured copy and serve
    // costs and the expert's own rhythm, so the same flag is right on 6 GB, on this 8 GB card and on a 24 GB card
    // where every expert stays resident and no swap is ever asked for.  HYPER_EXPERT_ADMIT is the A/B behind it.
    const bool admit_v2 = opt_.expert_admit != 0;
    policy_->set_admission(admit_v2);
    if (admit_v2)
        std::fprintf(stderr, "hyper: expert admission: v2 (expected value, a copy is paid back by its measured "
                             "uses)\n");
    std::fprintf(stderr, "hyper: expert admission: %s\n",
                 admit_v2 ? "v2 (expected value, a copy is paid back by its measured uses)"
                          : "v1 (one CPU miss against one copy)");
    // The load prior: the profile's hot as read, and, when the heat map was read, its decayed heat.  The profile's hot
    // is a uint16 scaled by kHotScale and the heat is a raw decayed count, so the heat is divided by that same scale
    // before the two are compared; the larger wins, expert by expert.  With the heat map off, heat_prior_ is empty and
    // this is exactly the loop it replaced - the control arm is bit-identical.
    for (size_t i = 0; i < ne_all; ++i) {
        float hot = i < recent_.size() ? recent_[i] : 0.f;
        if (i < heat_prior_.size()) hot = std::max(hot, heat_prior_[i] / (float) kHotScale);
        if (hot > 0.f) policy_->seed(i, hot);
    }
    policy_->refresh();
    for (size_t il = 0; il < layers_.size(); ++il) {
        if (!layers_[il].moe) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = il * (size_t) n_expert_ + (size_t) e;
            policy_->set_lifetime(i, (float) used_share((int) il, i));
            if (i < partner_.size()) policy_->set_prediction(i, (float) partner_[i]);
        }
    }
    // One host-to-device copy of one expert, timed once: the policy's copy term.  The source is the follower's own
    // pinned buffer when it is up and large enough, on the follower's stream, so the sample is the copy the follower
    // actually makes and not a pageable one; a zeroed host buffer and stream 0 stand in while the pin is not there.
    // Any step that fails leaves the term at 0, the neutral default.
    size_t bytes = 0;
    for (const Layer& L : layers_) {
        if (!L.moe) continue;
        const size_t b = L.gu2() + L.d_bytes;   // what the follower copies (follow_loop())
        bytes = b ? b : L.slot_bytes;
        break;
    }
    if (bytes == 0) return;
    const bool pinned = swap_pin_[0] != nullptr && slot_max_ >= bytes;
    cudaStream_t stream = pinned ? cs(swap_st_) : nullptr;
    void* scratch = nullptr;
    std::vector<uint8_t> host;
    const void* src = nullptr;
    cudaEvent_t a = nullptr, b = nullptr;
    try {
        ck(cudaMalloc(&scratch, bytes), "policy copy sample");
        ck(cudaEventCreate(&a), "policy copy sample");
        ck(cudaEventCreate(&b), "policy copy sample");
        if (pinned) {
            src = swap_pin_[0];
            ck(cudaEventSynchronize((cudaEvent_t) swap_pin_ev_[0]), "policy copy sample");   // its last upload has left it
        } else {
            host.assign(bytes, 0);
            src = host.data();
            ck(cudaDeviceSynchronize(), "policy copy sample");
        }
        ck(cudaEventRecord(a, stream), "policy copy sample");
        ck(cudaMemcpyAsync(scratch, src, bytes, cudaMemcpyHostToDevice, stream), "policy copy sample");
        ck(cudaEventRecord(b, stream), "policy copy sample");
        ck(cudaEventSynchronize(b), "policy copy sample");
        ck(cudaStreamSynchronize(stream), "policy copy sample");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, a, b), "policy copy sample");
        if (ms > 0.f) copy_ms_per_byte_ = (double) ms / (double) bytes;
    } catch (const std::exception&) {
        copy_ms_per_byte_ = 0.0;
    }
    if (a) cudaEventDestroy(a);
    if (b) cudaEventDestroy(b);
    if (scratch) cudaFree(scratch);
    // The admission's copy term is the copy the follower actually makes, in ms a byte.  Set it whenever it was
    // measured: v2 admission is ready only with a copy rate, a CPU serve cost and a sample, and Qwen4 runs the v1
    // cache counters, so gating this on the v2 counters would leave v2 admission permanently unprepared.
    if (copy_ms_per_byte_ > 0.0) policy_->set_copy_rate((float) copy_ms_per_byte_);
}

// Per-token buffers hold rows_ tokens, row after row.
void Engine::shared_scratch() {
    const size_t n = (size_t) rows_, e = n * n_embd_;
    const size_t ff = n * std::max({n_ff_, n_ff_shexp_, 2 * n_ff_exp_});
    // the draft block works in it too (draft_input()); read() keeps two calls' rows in it; a family that carries
    // rows between layer runs gets its carry_rows() rows after each call's token rows
    const size_t per_row = (size_t) std::max(streams(), draft_ ? 3 : 1) * n_embd_ +
                           (size_t) carry_rows() * n_embd_;
    r_ = fbuf((size_t) (read_rows_ > rows_ ? 2 : 1) * rows_ * per_row);
    cur_ = fbuf(e);
    xn_ = fbuf(e);
    ao_ = fbuf(e);
    fo_ = fbuf(e);
    // Grouped decode (2026-12-10): g_/h_ hold one slots GROUP of entries, not one entry a token row.
    // moe.cpp launches up to kSlots cached experts together (gate_up.y = g_ + j*2*ff per entry j); at rows_=1
    // the old rows_-sized buffers capped the group at 1, so the slots kernel (m>1) never fired at decode and
    // every expert took the lonely per-entry launch behind the 87 GB/s wall. Entries a layer = rows_ x n_used_.
    const size_t ent_ff = ff / n;  // widest gate/up width in floats, one entry's worth
    const size_t ent = n * (size_t) (n_used_ > 0 ? n_used_ : 1);
    g_ = fbuf(ent * ent_ff);   // a routed expert's gate and up rows come out of one launch, back to back
    u_ = fbuf(ff);
    h_ = fbuf(ent * ent_ff);
    d_ = fbuf((size_t) card_rows() * n_embd_);   // the routed experts of a few tokens, until they are added up
    rl_ = fbuf(n * n_expert_);
    logits_ = fbuf((size_t) n_vocab_);
    if (rows_ >= kStageRows && bf16_max_ > 0) wf_ = fbuf(bf16_max_);   // a BF16 matrix as floats, for lin()
    // HYPER_QWEN4_SPLITK: a persistent buffer for the split-K partials, never a per-call cudaMalloc (a decode launch
    // can run inside a recorded graph, where an allocation is illegal).  8 partials a row for up to three tokens
    // covers the head at one column (n_vocab rows) and every dense matrix at three, whose widest is 12288 rows.
    if (kernels::native_mmvq_splitk() > 1) {
        splitk_floats_ = (size_t) 8 * (size_t) std::max<size_t>((size_t) n_vocab_, 3 * 32768);
        splitk_ = fbuf(splitk_floats_);
    }
    if (mmq_) {
        const size_t rr = n * n_used_;
        gu_ = fbuf(rr * 2 * n_ff_exp_);
        hx_ = fbuf(rr * n_ff_exp_);
        dx_ = fbuf(rr * n_embd_);
        hf_ = fbuf(rr);
    }
}

// The sequence's state, the caches and every buffer, once the weights are known.
void Engine::alloc() {
    // HYPER_QWEN4_PREFILL_CHUNK (engine/experts/prefill_chunk.hpp): read once here, before chunk-auto
    // and before any buffer is sized from rows_.  A value outside 1024..4096 is refused by name, never
    // clamped or ignored; unset, "0" and 1024 keep today's chunk.  The widen itself is applied below,
    // after chunk-auto, at the one call-size site rows_ is set from.
    const prefill_chunk::Decision chunk_arm = prefill_chunk::decision();
    if (chunk_arm.refusal) throw std::runtime_error(chunk_arm.refusal);
    // HYPER_QWEN4_CHUNK_AUTO=1: the prompt chunk is the largest candidate {256, 512, 1024, 2048} whose buffers
    // and stream ring fit the free VRAM above a hard reserve plus the expert-cache slots the prompt may lend.
    // Off, opt_.prompt_batch is exactly what the parser set and rows_ is today's.  The decision is taken once,
    // here, before the scratch is sized from rows_; the line is printed once, at the start, in a fixed form.
    if (!opt_.dump && qwen4::chunk_auto_on()) {
        qwen4::ChunkAutoInput in;
        size_t free_b = 0, total_b = 0;
        const cudaError_t probe = cudaMemGetInfo(&free_b, &total_b);
        in.free_bytes = probe == cudaSuccess ? free_b : 0;
        in.total_bytes = probe == cudaSuccess ? total_b : 0;
        // The stream ring a read grows to, sized exactly as alloc_caches() sizes stage_wide_ below: the widened
        // buffer exists only where VMM lending runs (vmm_ && !split_) and read_mib > 0 there, capped at one
        // layer of experts. Charging the flat 2048 MiB default here forced the 256 floor on every 8 GB load
        // (the phantom charge of the 2026-12-10 audit); the mirror makes the budget what the read will spend.
        {
            size_t one_expert = 0;
            for (const Layer& L : layers_)
                if (L.moe) one_expert = std::max(one_expert, L.gu_step + L.d_bytes);
            const bool widens = vmm_ && !split_;
            const bool lend = widens;
            const int read_mib = opt_.stage_read_mib >= 0 ? opt_.stage_read_mib : opt_.stage_mib > 0 || !lend ? 0 : 2048;
            if (widens && read_mib > 0 && one_expert > 0)
                in.ring_bytes = std::min((size_t) read_mib << 20, (size_t) n_expert_ * one_expert);
        }
        const size_t per_token = ((size_t) streams() + 4) * (size_t) n_embd_ +
                                 3 * std::max({(size_t) n_ff_, (size_t) n_ff_shexp_,
                                               size_t(2) * (size_t) n_ff_exp_});
        in.row_bytes = per_token * sizeof(float);
        for (const Layer& L : layers_)
            if (L.moe) in.slot_bytes = std::max(in.slot_bytes, L.gu2() + L.d_bytes);
        in.cached_slots = cached_;   // 0 at first alloc (the cache is sized after alloc()); the lend therefore
                                     // stays 0 by construction until a resize re-runs this, and the ring charge
                                     // above is the real budget term, not a phantom 2048 MiB
        in.needed_slots = 0;
        const qwen4::ChunkAutoDecision d = qwen4::choose_prompt_chunk(in);
        if (!d.fallback) {
            opt_.prompt_batch = d.chunk;
            opt_.window = std::min(opt_.window, opt_.prompt_batch);
        }
        if (d.fallback)
            std::fprintf(stderr,
                         "hyper: qwen4 chunk auto: fallback, chunk %d (%s), budget %zu MiB, lent %d slots, "
                         "reserve %zu MiB\n",
                         d.chunk, d.reason, d.budget_bytes >> 20, d.lend_slots, d.reserve_bytes >> 20);
        else
            std::fprintf(stderr,
                         "hyper: qwen4 chunk auto: chunk %d, budget %zu MiB, lent %d slots, reserve %zu MiB\n",
                         d.chunk, d.budget_bytes >> 20, d.lend_slots, d.reserve_bytes >> 20);
    }
    // HYPER_QWEN4_PREFILL_CHUNK (prefill_chunk.hpp): an explicit value over today's 1024 replaces the
    // chunk chunk-auto or --prompt-batch left, before rows_ is set from it below - the one call-size
    // site (read() cuts calls of rows_ tokens, engine/prompt.cpp).  Unset, "0" and 1024 widen nothing,
    // so that load is today's byte for byte.  Every rows_-sized buffer is allocated after this line
    // from the widened rows_, inside the 4096 bound load.cpp already enforces for --prompt-batch.
    if (!opt_.dump && prefill_chunk::widens(chunk_arm.rows)) {
        opt_.prompt_batch = chunk_arm.rows;
        opt_.window = std::min(opt_.window, opt_.prompt_batch);
        std::fprintf(stderr, "hyper: qwen4 prefill chunk: HYPER_QWEN4_PREFILL_CHUNK=%d prompt chunk %d "
                             "(today's default %d)\n",
                     chunk_arm.rows, chunk_arm.rows, prefill_chunk::kDefault);
    }
    // --dump-layers prints one token's stages
    rows_ = opt_.dump ? 1 : std::min(opt_.prompt_batch, opt_.max_context);
    const size_t most = std::min<size_t>(kReadBytes / ((size_t) streams() * n_embd_ * sizeof(float)), opt_.max_context);
    read_rows_ = rows_ < kStageRows ? rows_ : std::max(rows_, (int) most / rows_ * rows_);
    rec_n_ = recurrent_floats();
    state_n_ = rec_n_ + (draft_ ? (size_t) n_embd_ : 0);
    const size_t state_floats = state_n_ + (draft_ ? (size_t) rows_ * n_embd_ : 0);
    state_ = (float*) dmalloc(state_floats * sizeof(float), "the recurrent state");
    if (draft_) {
        hn_ = state_ + rec_n_;
        h_guess_ = (Likeliest*) hmalloc(sizeof(Likeliest), "pinned memory");   // likeliest() writes it
    }
    if (block_guess_) h_block_ = (Likeliest*) hmalloc((size_t) opt_.window * sizeof(Likeliest), "pinned memory");
    // window(): the state after tokens of it, for keep(), and every token's logits.  Sized for the widest window,
    // not for --window: the scratch is allocated before the expert cache is sized, and a smaller --window must not
    // leave the card more experts (that changes the GPU/CPU split, and with it the answer).  The snapshot places
    // are capped at kSnapPlaces for every model, so the default window's footprint is what it was before the
    // widest-window sizing and a longer window no longer takes four extra records out of the expert cache.
    snap_places_ = hyper::core::window_snap_places(opt_.window, snaps_spread(), kSnapPlaces);
    if (snap_places_ > 0)
        snap_ = (float*) dmalloc(size_t(snap_places_) * rec_n_ * sizeof(float), "the recurrent state");
    // step() with guesses: every sequence's state after its first row
    if (opt_.batch_mtp && opt_.batch > 0 && rec_n_ > 0)
        step_snap_ = (float*) dmalloc(size_t(opt_.batch + 1) * rec_n_ * sizeof(float), "the recurrent state");
    if (opt_.batch_mtp && opt_.batch > 0 && draft_) {
        // keep_step() gathers up to two rows a sequence (its token and the kept guess), not one
        step_h_ = (float*) dmalloc(hyper::core::step_rows_capacity(opt_.batch + 1) * n_embd_ * sizeof(float),
                                   "scratch");
        h_guesses_ = (Likeliest*) hmalloc(size_t(opt_.batch + 1) * sizeof(Likeliest), "pinned memory");
    }
    // window()'s, step()'s (two rows a sequence with guesses); the window part is the widest, as the snapshots are
    const size_t logit_rows = hyper::core::window_logit_rows(opt_.window, opt_.batch, opt_.batch_mtp);
    wlogits_ = (float*) dmalloc(logit_rows * n_vocab_ * sizeof(float), "scratch");
    h_wlogits_ = (float*) hmalloc(logit_rows * n_vocab_ * sizeof(float), "pinned memory");
    // The fused pick's lane (2026-12-10): ids, maxima and uniforms a row — sized like the logits rows,
    // taken with them, so the card's expert split cannot move with the arm.
    h_picks_ = (int32_t*) hmalloc(logit_rows * sizeof(int32_t), "pinned memory");
    h_pick_max_ = (float*) hmalloc(logit_rows * sizeof(float), "pinned memory");
    h_uniforms_ = (float*) hmalloc(logit_rows * sizeof(float), "pinned memory");
    d_picks_ = (int32_t*) dmalloc(logit_rows * sizeof(int32_t), "scratch");
    d_pick_max_ = (float*) dmalloc(logit_rows * sizeof(float), "scratch");
    alloc_caches();
    cover(1);   // a short conversation's rows, before the expert cache is sized
    // --batch: the other sequences, each with a state and caches of its own (bind())
    seqs_.resize((size_t) opt_.batch + 1);
    for (int s = 1; s <= opt_.batch; ++s) {
        park_bound();
        bound_ = s;
        pos_ = kv_rows_ = kv_reach_ = 0;
        ahead_pos_ = -1;
        state_ = (float*) dmalloc(state_floats * sizeof(float), "the recurrent state");
        ck(cudaMemset(state_, 0, state_n_ * sizeof(float)), "the recurrent state");
        if (draft_) hn_ = state_ + rec_n_;
        alloc_caches();
        cover(1);
    }
    if (bound_ != 0) {
        park_bound();
        take_bound(0);
    }

    // A prompt batch runs a layer's routed experts through MMQ when the card has a tile for each of their types
    // (batched()).  The model's layers: the draft block's experts never run a batch at a time.
    const size_t n = (size_t) rows_;
    bool tiles = false, mixed_tiles = false;
    size_t one_expert = 0;
    for (int il = 0; il < n_layer_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        // a mixed layer multiplies gate and up apart (moe_rows()), each a matrix of n_ff rows
        // admits(), not fits(): the chosen tile must also have a case in this binary, or mul_mat_q_case() aborts
        // on a card the build was not made for (kernels/mmq_tile.hpp).  False takes the native expert path below.
        const bool gu_fits = L.mixed() ? Mmq::admits((int) L.gu_type, n_ff_exp_, n_embd_) &&
                                             Mmq::admits((int) L.u_type, n_ff_exp_, n_embd_)
                                       : Mmq::admits((int) L.gu_type, 2 * n_ff_exp_, n_embd_);
        L.mmq = opt_.gpu_experts && rows_ >= kStageRows && gu_fits && Mmq::admits((int) L.d_type, n_embd_, n_ff_exp_);
        tiles = tiles || L.mmq;
        mixed_tiles = mixed_tiles || (L.mmq && L.mixed());
        one_expert = std::max(one_expert, L.gu_step + L.d_bytes);
    }
    // The staged experts default to the cached experts' size classes where a split by group is bit-identical
    // (experts/moe_group.hpp's staged_tiles_default()).  On a stream-k card the extra launches reorder a row's
    // partial sums, so the default stays one class and HYPER_STAGED_TILE_KINDS is the arm.  This is read after the
    // env parse so an explicit arm always wins.
    if (tiles && staged_tiles_.empty()) {
        bool exact = true;
        for (int il = 0; il < n_layer_ && exact; ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe || !L.mmq) continue;
            const int64_t gu_rows = L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_;
            exact = Mmq::split_exact((int) L.gu_type, gu_rows) && Mmq::split_exact((int) L.d_type, n_embd_);
            if (L.mixed()) exact = exact && Mmq::split_exact((int) L.u_type, n_ff_exp_);
        }
        staged_tiles_ = qwen4::staged_tiles_default(exact);
    }
    if (tiles) mmq_ = std::make_unique<Mmq>();

    shared_scratch();   // the first pass only counts
    assign_scratch();
    scratch_ = (float*) dmalloc(scratch_at_ * sizeof(float), "scratch");
    scratch_at_ = 0;
    shared_scratch();
    assign_scratch();

    const int q_max = std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, widest(), streams() * n_embd_, 256});
    xq_ = dmalloc(n * kernels::native_q8_1_bytes(n_embd_), "scratch");
    // q8_ holds one quantized activation row per GROUPED entry (moe.cpp down.x = q8_ + j*q8_row), so it is
    // sized by entries (rows_ x n_used_), matching g_/h_ above; xq_ stays per token row (c.row indexes it).
    q8_ = dmalloc(n * (size_t) (n_used_ > 0 ? n_used_ : 1) * kernels::native_q8_1_bytes((q_max + 255) / 256 * 256), "scratch");

    // HYPER_QWEN4_VERIFY_DEVICE_HITS=1 (off by default; runtime/engine/experts/device_hits.hpp): the device tables
    // a resident hit plan is written into, allocated once and zeroed once.  The skip word is the 64 bytes
    // upstream allocates (verify.cpp:1587); its slot offset table already exists here as d_slots_ (below, copied at
    // moe.cpp:1621 and :1705), so it is not allocated a second time.  C-2a adds the mapped plan ring beside it.
    // The plan is still not taken (the grouped-slot launches read the host's Cached array), so nothing else is
    // spent: with the arm off - the compiled default - this block does not run and the load is today's, byte for
    // byte.
    if (qwen4::device_hits::armed()) {
        d_skip_ = (uint32_t*) dmalloc(qwen4::device_hits::kSkipWordBytes, "scratch");
        ck(cudaMemset(d_skip_, 0, qwen4::device_hits::kSkipWordBytes), "device hits skip word");
        // C-2a: the mapped plan ring one layer's resident_plan() writes, plus the error word at its end, in ONE
        // pinned mapped region (upstream verify.cpp:1292's buffer, which the host reads back through the mapping):
        // kPlanGroups x plan_words(128) int32 = 16 x 1,159 x 4 = 74,176 B (ent appended, T2-1), and 4 B more for the word that sends a
        // refused plan back to the host.  Mapped, not plain device memory, because the parity check is a host
        // read; the region goes into host_allocs_, so an unarmed load allocates neither it nor the skip word.
        const size_t ring_ints = (size_t) qwen4::device_hits::kPlanRingInts;
        const size_t ring_bytes = (ring_ints + 1) * sizeof(int32_t);
        ck(cudaHostAlloc((void**) &h_plan_ring_, ring_bytes, cudaHostAllocMapped), "device hits plan ring");
        host_allocs_.push_back(h_plan_ring_);
        ck(cudaHostGetDevicePointer((void**) &d_plan_ring_, h_plan_ring_, 0), "device hits plan ring");
        ck(cudaMemset(d_plan_ring_, 0, ring_bytes), "device hits plan ring");
        h_plan_err_ = (uint32_t*) (h_plan_ring_ + ring_ints);
        d_plan_err_ = (uint32_t*) (d_plan_ring_ + ring_ints);
        *h_plan_err_ = 0;
        // C-2a: the residency word resident_plan() indexes, one int32 an expert (-1 a miss), rewritten for the
        // layer in flight by the producer.  Armed-only, like the ring it feeds.
        d_res_idx_ = (int32_t*) dmalloc((size_t) n_expert_ * sizeof(int32_t), "scratch");
        ck(cudaMemset(d_res_idx_, 0, (size_t) n_expert_ * sizeof(int32_t)), "device hits residency");
    }

    h_r_ = (float*) hmalloc(n * streams() * n_embd_ * sizeof(float), "pinned memory");
    h_r2_ = (float*) hmalloc(n * streams() * n_embd_ * sizeof(float), "pinned memory");  // the grouped read alternates it with h_r_
    const size_t at_rows = (size_t) std::max(opt_.window, opt_.batch + 1);   // window()'s tokens, step()'s
    at_ = (long long*) dmalloc(at_rows * 2 * sizeof(long long), "scratch");
    h_at_ = (long long*) hmalloc(at_rows * 2 * sizeof(long long), "pinned memory");
    h_rl_ = (float*) hmalloc(n * n_expert_ * sizeof(float), "pinned memory");
    h_x_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory");
    h_cpu_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory");
    d_cpu_ = (float*) dmalloc(n * n_embd_ * sizeof(float), "scratch");
    h_logits_ = (float*) hmalloc((size_t) n_vocab_ * sizeof(float), "pinned memory");

    if (mmq_) {
        const size_t rr = n * n_used_,
                     tab = (3 * rr + 3 * (size_t) n_expert_ + 3 + kClasses * ((size_t) n_expert_ + 1) +
                            2 * kMaxStagedTiles * (2 * (size_t) n_expert_ + 2)) * sizeof(int32_t);
        mq_ = dmalloc(Mmq::q8_bytes((int64_t) rr, n_embd_), "scratch");
        mq2_ = dmalloc(Mmq::q8_bytes((int64_t) rr, n_ff_exp_), "scratch");
        // HYPER_QWEN4_MOE_FUSED: the pair's own Q8_1 image, a row an entry (36 bytes a 32-value block, not MMQ's 34)
        mf_hq_ = dmalloc((size_t) rr * kernels::native_q8_1_bytes(n_ff_exp_), "scratch");
        if (mixed_tiles) mqu_ = dmalloc(Mmq::q8_bytes((int64_t) rr, n_embd_), "scratch");
        mqx_ = dmalloc(Mmq::q8_bytes(rows_, q_max), "scratch");
        d_ids_ = (int32_t*) dmalloc(rr * sizeof(int32_t), "scratch");
        d_wts_ = (float*) dmalloc(rr * sizeof(float), "scratch");
        h_ids_ = (int32_t*) hmalloc(rr * sizeof(int32_t), "pinned memory");
        // HYPER_CARD_ROUTING: every layer's routed experts, one copy back per card-routed call.  n_layer_ is every
        // MoE layer card_moe()/moe_card() ever reports (il < hi_ <= n_layer_); the draft block's layer is never one.
        h_card_ids_ = (int32_t*) hmalloc((size_t) n_layer_ * kStageRows * n_used_ * sizeof(int32_t), "pinned memory");
        d_slots_ = (void**) dmalloc((size_t) (n_layer_ + 1) * n_expert_ * sizeof(void*), "scratch");  // +1: block 40 indexes il == n_layer_
        tab_ = (int32_t*) dmalloc(tab, "scratch");
        h_tab_ = (int32_t*) hmalloc(tab, "pinned memory");
        iota_ = (int32_t*) dmalloc(rr * sizeof(int32_t), "scratch");
        d_ex_ = (int32_t*) dmalloc(rr * sizeof(int32_t), "scratch");
        h_ex_ = (int32_t*) hmalloc(rr * sizeof(int32_t), "pinned memory");
        // The card's row table (moe_rows_table()) needs each expert's first row, which the host's plan fixes.
        d_first_ = (int32_t*) dmalloc((size_t) n_expert_ * sizeof(int32_t), "scratch");
        h_first_ = (int32_t*) hmalloc((size_t) n_expert_ * sizeof(int32_t), "pinned memory");
        std::vector<int32_t> ramp(rr);
        std::iota(ramp.begin(), ramp.end(), 0);
        ck(cudaMemcpy(iota_, ramp.data(), rr * sizeof(int32_t), cudaMemcpyHostToDevice), "scratch");

        // One layer's experts pass through it at a time, so it never holds more than a layer has.  A model of
        // small experts has a few hundred MiB a layer, and the rest of the default would be VRAM that the
        // expert cache of a small card does without.
        //
        // By default, where a read can widen it (VMM, one card), it is 128 MiB and a read of several batches
        // widens it to a layer: it is the expert cache's VRAM while an answer is written.  On the laptop one run
        // cached 1,166 experts in place of 1,013 and another 2,712 in place of 2,444; prompts of 3,000 to 6,000
        // tokens read up to 2% slower.  A batch alone (up to --prompt-batch tokens) reads with the narrow one: 300
        // and 1,000 tokens no slower.  Without the widening, 128 MiB read 6,000 tokens 20% slower.  ROCm keeps the old
        // default: it gives back VRAM only with its addresses (vmm_unmap()), and a read's widening is untested there.
        const bool widens = vmm_ && !split_;
        // No build defines the ROCm VMM release switch (this tree is CUDA only), so that arm is removed
        // rather than left behind a dead switch; the CUDA path keeps the widening it was written for.
        const bool lend = widens;
        const int stage_mib = opt_.stage_mib > 0 ? opt_.stage_mib : lend ? 128 : 2048;
        const int read_mib = opt_.stage_read_mib >= 0 ? opt_.stage_read_mib : opt_.stage_mib > 0 || !lend ? 0 : 2048;
        stage_bytes_ = std::max(std::min((size_t) stage_mib << 20, (size_t) n_expert_ * one_expert), one_expert);
        chunk_bytes_ = std::max(kChunkBytes, one_expert);
        // With stage_read_mib the buffer's addresses are reserved for the larger size, and a read maps the rest.
        stage_narrow_ = stage_wide_ = stage_bytes_;
        if (widens && read_mib > 0)
            stage_wide_ = std::max(stage_bytes_, std::min((size_t) read_mib << 20, (size_t) n_expert_ * one_expert));
        ensure_stage();
        for (void** e : {&ev_stage_[0], &ev_stage_[1], &ev_ahead_, &ev_free_}) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        cudaStream_t up = nullptr;
        ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
        up_ = up;
        ids_.resize(rr);
        first_.resize((size_t) n_expert_);

        for (void** e : {&ev_in_[0], &ev_in_[1], &ev_out_[0], &ev_out_[1]}) {   // read()
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        cudaStream_t rs = nullptr;
        ck(cudaStreamCreateWithFlags(&rs, cudaStreamNonBlocking), "cudaStreamCreate");
        rs_ = rs;
    }
    // HYPER_SPLIT_MOE: the lane's buffers, after the staging buffer and only when the lane is on.  They take their
    // VRAM from the free reserve, before fill_expert_cache() sizes the cache.  Not a copy of the model: a few
    // megabytes against the multicard split's cache.
    if (split_moe_) {
        size_t step = 0, down = 0;
        for (const Layer& L : layers_)
            if (L.moe) {
                step = std::max(step, L.gu_step);
                down = std::max(down, L.d_bytes);
            }
        if (step == 0 || down == 0 || n_ff_exp_ <= 0) {
            split_moe_ = false;
        } else {
            split_bytes_ = up_to(pad((size_t) kSplitRows * step) + (size_t) kSplitRows * down,
                                 grain_ ? grain_ : size_t(256));
            split_stage_ = (uint8_t*) dmalloc(split_bytes_, "the split experts' staging buffer");
            h_split_ = (uint8_t*) hmalloc(split_bytes_, "pinned memory");
            g_split_ = (float*) dmalloc((size_t) kSplitRows * 3 * (size_t) n_ff_exp_ * sizeof(float), "scratch");
            d_split_ = (float*) dmalloc((size_t) kSplitRows * (size_t) n_embd_ * sizeof(float), "scratch");
            q8_split_ = dmalloc((size_t) kSplitRows * kernels::native_q8_1_bytes(n_ff_exp_), "scratch");
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            ev_split_ = ev;
        }
    }
    use_.assign(layers_.size() * n_expert_, 0);
    heat_use_.assign(layers_.size() * n_expert_, 0);  // HYPER_QWEN4_HEAT_EVICT: session heat, zero at load
    last_fire_.assign(layers_.size() * n_expert_, 0); // its stamp: one per (layer, expert), zero at load
    // What save_profile() would write now: an unchanged session (load and quit) writes nothing.
    profile_hash_ = profile_sum();
}

}  // namespace hyper
