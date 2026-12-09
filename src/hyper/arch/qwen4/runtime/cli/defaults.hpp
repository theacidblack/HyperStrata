// src/hyper/arch/qwen4/runtime/cli/defaults.hpp - the launcher defaults this binary was built to run with.
//
// Up to three built engines are kept and the user may roll back. An old engine launched by a newer lab must
// still start, so the engine carries its own defaults and the lab reads them from the binary instead of
// trusting its own tables. --defaults prints them: one row a key, the value, and one line saying what it sets.
//
// A lab newer than the binary must be able to ask which flags and values this build expects, so each row
// reads a default-constructed Args - the same struct the command line writes - and the print cannot drift
// from the parser. A value computed at load (a thread count, a slab) prints its compiled default and says so.
#pragma once

#include <cstdio>
#include <string>

#include "runtime/cli/cli.hpp"
#include "cache/kv_host/append_ring.hpp"
#include "attention/qwen4_qsa.hpp"
#include "drafter/guesses.hpp"
#include "drafter/qwen4_mtp.hpp"
#include "experts/cpu_experts.hpp"
#include "ple/qwen4_ple.hpp"
#include "runtime/doorbell.hpp"
#include "runtime/engine/experts/cpu_post.hpp"
#include "runtime/engine/experts/vram_hysteresis.hpp"
#include "runtime/engine/keepwarm.hpp"

#ifndef HYPER_VERSION
#define HYPER_VERSION "dev"
#endif
#ifndef HYPER_LANE
#define HYPER_LANE "dev"
#endif

namespace hyper::cli {

// One row --defaults prints: the key a launcher reads, a reader for the value this build uses with no
// flags, and a one-line meaning. The reader takes Args so it reads the parser's own default field.
struct DefaultRow {
    const char* name;
    std::string (*value)(const Args&);
    const char* meaning;
};

inline std::string default_version(const Args&) { return std::string(HYPER_VERSION); }
inline std::string default_lane(const Args&) { return std::string(HYPER_LANE); }
inline std::string default_max_context(const Args& a) { return std::to_string(a.o.max_context); }
inline std::string default_threads(const Args& a) { return std::to_string(a.o.threads); }
inline std::string default_batch(const Args& a) { return std::to_string(a.o.batch); }
inline std::string default_concurrency(const Args& a) { return std::to_string(a.o.batch + 1); }
inline std::string default_kv_slab_mib(const Args& a) { return std::to_string(a.o.kv_slab_mib); }
inline std::string default_kv_host_mib(const Args& a) { return std::to_string(a.o.kv_host_mib); }
inline std::string default_window(const Args& a) { return std::to_string(a.o.window); }
inline std::string default_draft(const Args& a) { return a.o.draft ? "on" : "off"; }

// The Qwen4 knobs are the unit's own defaults, not argv fields: read the same constants the loader seeds.
inline std::string default_ple_cache_mb(const Args&) {
    return std::to_string(qwen4::kPleDefaultCacheBytes >> 20);
}
inline std::string default_qsa_top(const Args&) { return std::to_string(qwen4::kQsaTopBlocks); }
inline std::string default_idx_kv(const Args&) {
    switch (qwen4::kQsaCacheDefault) {
        case qwen4::QsaCacheFmt::kQ8_0: return "q8_0";
        case qwen4::QsaCacheFmt::kF16: return "f16";
        case qwen4::QsaCacheFmt::kQ4_0: return "q4_0";
    }
    return "q4_0";
}

// The boolean arms and numbers whose default is decided inside the file that reads them.  Naming each one here, beside
// the row that prints it, keeps --defaults and the test reading one value instead of a copy; the comment names the
// file and rule the constant stands for.  None of these is read from the environment: --defaults prints what this
// build does with the variable unset, never what one shell set.
inline constexpr bool kEnvSelAsyncDefault = true;      // model/attend.cpp: on unless HYPER_QWEN4_SEL_ASYNC=0/off/no
inline constexpr bool kEnvCacheDecayDefault = true;    // experts/brain/conductor.cpp: on unless CACHE_DECAY=0/off/no
inline constexpr bool kEnvPleSplitDefault = true;      // ple/reader/qwen4_ple_reader.cpp: on unless PLE_SPLIT=0/off/no
inline constexpr bool kEnvPleLatencyDefault = true;    // ple/reader/qwen4_ple_reader.cpp: on unless PLE_LATENCY=0/off/no
inline constexpr bool kEnvCacheFloorDefault = true;    // experts/cache_size.cpp: only HYPER_QWEN4_CACHE_FLOOR=0 turns it off
inline constexpr bool kEnvAdaptWindowDefault = true;   // engine/decode.cpp: only 0/off/no turns the gear off
inline constexpr bool kEnvPhaseWarmDefault = true;     // engine/prompt.cpp: only HYPER_QWEN4_PHASE_WARM=0 restores the swap
inline constexpr bool kEnvPrefillRoomDefault = true;   // experts/vram_hysteresis.hpp: only HYPER_QWEN4_PREFILL_ROOM=0 caps the read at the floor
inline constexpr bool kEnvRingGuardDefault = true;     // model/attend_store.cpp: only HYPER_QWEN4_RING_GUARD=0 appends an unkept row
inline constexpr bool kEnvPrefillStageDefault = true;  // engine/stage.cpp: only HYPER_QWEN4_PREFILL_STAGE=0 asks layer by layer
inline constexpr int kEnvDraftMaxDefault = 3;          // engine/decode.cpp: unset, empty or not 1..3 keeps 3
inline constexpr bool kEnvPleMmapDefault = qwen4::kPleMmapDefault;  // ple/qwen4_ple.hpp: mapping is the default
inline constexpr bool kEnvPleDefault = true;           // model/loader.cpp: only HYPER_QWEN4_PLE=0 disables it
inline constexpr int kEnvQsaModeDefault = 1;           // model/loader.cpp: unset is mode 1, sparse above 2048

// A boolean arm prints "on" or "off".  The two number forms keep --defaults a stable, parseable text: a float as its
// shortest decimal and the gear period at one place.
inline std::string default_on_off(bool on) { return on ? "on" : "off"; }
inline std::string default_shortest(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}
inline std::string default_one_place(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f", v);
    return b;
}

// The environment arms.  Where the file that reads the arm has a parse helper, the reader calls it with a null value
// so the printed default is that helper's own answer, not a second copy of the rule; where the rule is inline in a
// .cpp, the named constant above is the one place it lives for this table and the test.
inline std::string default_doorbell(const Args&) {
    return default_on_off(hyper::doorbell::parse_armed(nullptr));
}
inline std::string default_sel_async(const Args&) { return default_on_off(kEnvSelAsyncDefault); }
inline std::string default_cpu_post(const Args&) {
    return default_on_off(hyper::cpu_post::parse_armed(nullptr));
}
inline std::string default_cpu_pipe(const Args&) {
    return default_on_off(hyper::cpu_pipe::parse_armed(nullptr));
}
inline std::string default_cache_decay(const Args&) { return default_on_off(kEnvCacheDecayDefault); }
inline std::string default_head_subset(const Args&) {
    return default_on_off(hyper::qwen4::head_subset_on(nullptr));
}
inline std::string default_ple_split(const Args&) { return default_on_off(kEnvPleSplitDefault); }
inline std::string default_ple_latency(const Args&) { return default_on_off(kEnvPleLatencyDefault); }
inline std::string default_keepwarm(const Args&) {
    return default_on_off(hyper::keepwarm::flag_from_env(nullptr) == hyper::keepwarm::Flag::kOn);
}
inline std::string default_cache_floor(const Args&) { return default_on_off(kEnvCacheFloorDefault); }
inline std::string default_adapt_window(const Args&) { return default_on_off(kEnvAdaptWindowDefault); }
inline std::string default_phase_warm(const Args&) { return default_on_off(kEnvPhaseWarmDefault); }
inline std::string default_prefill_room(const Args&) { return default_on_off(kEnvPrefillRoomDefault); }
inline std::string default_ring_guard(const Args&) { return default_on_off(kEnvRingGuardDefault); }
inline std::string default_kv_async(const Args&) { return default_on_off(kv_host::AppendRing::parse_armed(nullptr)); }
inline std::string default_prefill_stage(const Args&) { return default_on_off(kEnvPrefillStageDefault); }

// The value settings an arm changes.  Each reads the same field or constant the engine runs with, so a changed
// default moves the printed row with it.
inline std::string default_draft_max(const Args&) { return std::to_string(kEnvDraftMaxDefault); }
inline std::string default_mtp_min_p(const Args& a) { return default_shortest((double) a.o.mtp_min_p); }
inline std::string default_mtp_top_p(const Args& a) { return default_shortest((double) a.o.mtp_top_p); }
inline std::string default_mtp_temperature(const Args& a) { return default_shortest((double) a.o.mtp_temperature); }
inline std::string default_mtp_max_depth(const Args& a) { return std::to_string(a.o.mtp_max_depth); }
inline std::string default_cache_floor_slots(const Args&) {
    return std::to_string(qwen4::kExpertCacheFloorSlots);
}
inline std::string default_gear_period_s(const Args&) { return default_one_place(spec::kGearPeriodS); }

// The one table, in the order --defaults prints it.  It is the only place these rows live: a new default
// is added here once and the lab reads it from the binary rather than from a copy of its own.
inline const DefaultRow* launcher_defaults(int& count) {
    static const DefaultRow kRows[] = {
        {"version", default_version, "the engine version this binary was built from"},
        {"lane", default_lane, "the CUDA lane this binary was built for"},
        {"max-context", default_max_context, "tokens the attention caches hold"},
        {"threads", default_threads, "CPU threads for experts outside VRAM (0: one a physical core, computed)"},
        {"batch", default_batch, "extra sequences written beside the first (0: one at a time)"},
        {"concurrency", default_concurrency, "answers served at once, batch + 1"},
        {"kv-slab-mib", default_kv_slab_mib, "VRAM KV slab a runner gets with the host tier on (0: built-in 256, computed)"},
        {"kv-host-mib", default_kv_host_mib, "host KV tier, q4_0 KV in RAM with a hot VRAM slab (0: off)"},
        {"window", default_window, "tokens through the model in one pass with guesses (0: 8, computed)"},
        {"draft", default_draft, "the file's block or a draft head guesses ahead"},
        {"ple-cache-mb", default_ple_cache_mb, "Qwen4: PLE row cache budget in MiB"},
        {"qsa-top", default_qsa_top, "Qwen4: QSA mask top complete blocks"},
        {"idx-kv", default_idx_kv, "Qwen4: QSA indexer cache storage"},
        // The new speed settings, read from the field or constant the engine runs with.
        {"draft-max", default_draft_max, "Qwen4: widest adaptive draft gear, the HYPER_QWEN4_DRAFT_MAX default"},
        {"mtp-min-p", default_mtp_min_p, "Qwen4: draft min-p floor, a guess under it is dropped"},
        {"mtp-top-p", default_mtp_top_p, "Qwen4: nucleus the draft's confidence is taken over"},
        {"mtp-temperature", default_mtp_temperature, "Qwen4: draft logits' temperature, under 1 sharpens"},
        {"mtp-max-depth", default_mtp_max_depth, "Qwen4: adaptive draft gear ceiling, 1 to 3"},
        {"cache-floor-slots", default_cache_floor_slots, "Qwen4: expert cache slots a shrink may not go below"},
        {"gear-period-s", default_gear_period_s, "Qwen4: seconds between two adaptive draft gear changes"},
        // The environment arms last, each printing its compiled default with the variable unset.
        {"doorbell", default_doorbell, "environment arm: HYPER_QWEN4_DOORBELL=0 keeps the copy2 + ev_ path (default on)"},
        {"sel-async", default_sel_async, "environment arm: HYPER_QWEN4_SEL_ASYNC=0 blocks on the QSA selection (default on)"},
        {"cpu-post", default_cpu_post, "environment arm: HYPER_QWEN4_CPU_POST=0 posts CPU experts late (default on)"},
        {"cpu-pipe", default_cpu_pipe, "environment arm: HYPER_QWEN4_CPU_PIPE=0 keeps one host sum buffer (default on)"},
        {"cache-decay", default_cache_decay, "environment arm: HYPER_QWEN4_CACHE_DECAY=0 leaves the use score flat (default on)"},
        {"head-subset", default_head_subset, "environment arm: HYPER_QWEN4_HEAD_SUBSET=0 scores the full head (default on)"},
        {"ple-split", default_ple_split, "environment arm: HYPER_QWEN4_PLE_SPLIT=0 gathers in one call (default on)"},
        {"ple-latency", default_ple_latency, "environment arm: HYPER_QWEN4_PLE_LATENCY=0 skips the row warm (default on)"},
        {"keepwarm", default_keepwarm, "environment arm: HYPER_QWEN4_KEEPWARM=0 stops the idle VRAM touch (default on)"},
        {"cache-floor", default_cache_floor, "environment arm: HYPER_QWEN4_CACHE_FLOOR=0 drops the cache floor (default on)"},
        {"adapt-window", default_adapt_window, "environment arm: HYPER_QWEN4_ADAPT_WINDOW=0 fixes the draft window (default on)"},
        {"phase-warm", default_phase_warm, "environment arm: HYPER_QWEN4_PHASE_WARM=0 swaps the cache out for every read (default on)"},
        {"prefill-room", default_prefill_room, "environment arm: HYPER_QWEN4_PREFILL_ROOM=0 caps a phase swap and the read's lend at the floor (default on)"},
        {"ring-guard", default_ring_guard, "environment arm: HYPER_QWEN4_RING_GUARD=0 appends a pending KV row without the kept-position and generation test (default on)"},
        {"kv-async", default_kv_async, "environment arm: HYPER_QWEN4_KV_ASYNC=0 blocks on the host KV append (default on)"},
        {"prefill-stage", default_prefill_stage, "environment arm: HYPER_QWEN4_PREFILL_STAGE=0 plans each layer's experts as it runs (default on)"},
    };
    count = (int) (sizeof(kRows) / sizeof(kRows[0]));
    return kRows;
}

// --defaults: one row a line as name=value plus its meaning, then the caller exits 0.  The values come from
// one Args built with no argv, so they are exactly what a run with no flags uses.
inline void print_defaults() {
    int count = 0;
    const DefaultRow* rows = launcher_defaults(count);
    const Args no_flags{};
    for (int i = 0; i < count; ++i) {
        const std::string token = std::string(rows[i].name) + "=" + rows[i].value(no_flags);
        std::printf("%-26s # %s\n", token.c_str(), rows[i].meaning);
    }
}

}  // namespace hyper::cli
