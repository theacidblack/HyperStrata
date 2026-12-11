// src/hyper/arch/inkling2/runtime/defaults.hpp - the launcher defaults this binary was built to run with.
//
// Up to three built engines are kept and the user may roll back. An old engine launched by a newer lab must
// still start, so the engine carries its own defaults and the lab reads them from the binary instead of
// trusting its own tables. --defaults prints them: one row a key, the value, and one line saying what it sets.
//
// Each row reads a default-constructed Options - the same struct the command line writes - so the print cannot
// drift from the parser. A value the parser keeps in main()'s locals or load() computes from a sentinel prints
// that effective value; the comment names the file and rule it mirrors.
#pragma once

#include <cstdio>
#include <string>

#include "engine.hpp"
#include "core/device.hpp"

#ifndef HYPER_VERSION
#define HYPER_VERSION "dev"
#endif

namespace hyper::cli {

// One row --defaults prints: the key a launcher reads, a reader for the value this build uses with no
// flags, and a one-line meaning. The reader takes Options so it reads the parser's own default field.
struct DefaultRow {
    const char* name;
    std::string (*value)(const Options&);
    const char* meaning;
};

inline std::string default_version(const Options&) { return std::string(HYPER_VERSION); }
inline std::string default_cuda_arch(const Options&) { return hyper::core::compiled_gpu_archs(); }
inline std::string default_max_context(const Options& o) { return std::to_string(o.max_context); }
// threads 0 is a sentinel: load() turns it into default_threads() (runtime/engine.cpp:187-191, used at
// engine.cpp:4198), 70% of the usable CPUs, or all of them under a container quota. Print the sentinel the
// parser holds; the meaning carries the computed rule.
inline std::string default_threads(const Options& o) { return std::to_string(o.threads); }
// --cpu-threads (the preset's pin) has no Options field: main() holds it in a local (runtime/main.cpp:2202),
// empty by default, and apply_cpu_affinity() leaves the process mask untouched while it is empty.
inline std::string default_cpu_threads(const Options&) { return "off"; }
inline std::string default_prompt_batch(const Options& o) { return std::to_string(o.prompt_batch); }
inline std::string default_batch(const Options& o) { return std::to_string(o.batch); }
inline std::string default_kv(const Options& o) {
    switch (o.kv_format) {
        case KvFmt::kFp16: return "fp16";
        case KvFmt::kQ8_0: return "q8_0";
        case KvFmt::kInt8: return "int8";
        case KvFmt::kInt8K: return "int8k";
        case KvFmt::kQ4_0: return "q4_0";
        case KvFmt::kAuto: return "auto";
    }
    return "q4_0";
}
// kv_grow is the inverse of --kv-whole: true (the default) grows the caches, so kv-whole prints off.
inline std::string default_kv_whole(const Options& o) { return o.kv_grow ? "off" : "on"; }
inline std::string default_kv_rotate(const Options& o) { return o.kv_rotate ? "on" : "off"; }
// An unset window is resolved by the loader (model/inkling2.cpp load_geometry): 1, or the DSpark block
// size when a drafter file is loaded - never the shared frame's 4. The row prints the effective value.
inline std::string default_window(const Options& o) { return std::to_string(o.window == 0 ? 1 : o.window); }
inline std::string default_tail_skip(const Options& o) { return std::to_string(o.tail_skip); }
inline std::string default_expert_swaps(const Options& o) { return std::to_string(o.expert_swaps); }
// The env arms, read with their engines' exact spellings (exact `1` arms; 0/unset is the control).
inline std::string default_env_exact1(const char* name) {
    const char* v = std::getenv(name);
    return (v && v[0] == '1' && v[1] == '\0') ? "on" : "off";
}
inline std::string default_router_cache(const Options&) { return default_env_exact1("HYPER_INKLING2_ROUTER_CACHE"); }
inline std::string default_heat_evict(const Options&) { return default_env_exact1("HYPER_INKLING2_HEAT_EVICT"); }
inline std::string default_kv_tier(const Options&) { return default_env_exact1("HYPER_INKLING2_KV_TIER"); }
inline std::string default_lanes(const Options&) {
    const char* v = std::getenv("HYPER_INKLING2_ROUTER_CACHE_LANES");
    return v && *v ? v : "0";
}
inline std::string default_cpu_share_cap(const Options&) {
    return std::to_string(cpu_share::cap());
}
inline std::string default_cpu_prewarm(const Options&) { return default_env_exact1("HYPER_INKLING2_CPU_PREWARM"); }
// ram_experts_mib -2 is the adaptive hold, a sentinel load() rates against the free RAM (runtime/engine.hpp:132);
// the preset spells it with the flag absent. Print the sentinel the parser holds.
inline std::string default_ram_experts_mib(const Options& o) { return std::to_string(o.ram_experts_mib); }
// vram_reserve_mib below 0 is computed at load from the card: default_reserve_mib() (runtime/engine.cpp:1010-1013,
// a sixty-fourth of the card clamped to 128..768 MiB, a thirty-second to 1024 when RAM is tight), applied at
// engine.cpp:2618-2619. It depends on the card this build runs on, so the row prints the -1 sentinel.
inline std::string default_vram_reserve_mib(const Options& o) { return std::to_string(o.vram_reserve_mib); }
// phase_* below 0 takes the family's swap from kFamilies (runtime/engine.cpp:2020: Inkling 2 prefill 1024,
// decode 512), applied in load() at engine.cpp:3894-3895. Print the effective family values, not the -1 sentinel.
inline std::string default_phase_prefill(const Options& o) { return std::to_string(o.phase_prefill_mib < 0 ? 1024 : o.phase_prefill_mib); }
inline std::string default_phase_decode(const Options& o) { return std::to_string(o.phase_decode_mib < 0 ? 512 : o.phase_decode_mib); }
// expert_stage_mib (runtime/engine.hpp:109): the adaptive stage budget, 0 = never.
inline std::string default_expert_stage_mib(const Options& o) { return std::to_string(o.expert_stage_mib); }

// The speculative settings live in main()'s locals, not in Options (runtime/main.cpp:2200-2201): the block
// guesses (mtp_on) and the suffix lookup (ngram_on) start on, a separate draft head (draft_head_on) starts off
// because it needs a --draft-model file, and the depths are mtp_guesses 3, ngram_guesses 7, ngram_match 3.
// main.cpp:602 also floors the repeat's match at 3 (repeats(std::max(s.ngram_match, 3), ...)), so 3 is the
// effective shortest repeat even where a caller asks for less.
inline std::string default_draft(const Options&) { return "off"; }
inline std::string default_mtp(const Options&) { return "on"; }
inline std::string default_mtp_guesses(const Options&) { return "3"; }
inline std::string default_ngram(const Options&) { return "on"; }
inline std::string default_ngram_guesses(const Options&) { return "7"; }
inline std::string default_ngram_match(const Options&) { return "3"; }

// The one table, in the order --defaults prints it. It is the only place these rows live: a new default is
// added here once and the lab reads it from the binary rather than from a copy of its own.
inline const DefaultRow* launcher_defaults(int& count) {
    static const DefaultRow kRows[] = {
        {"version", default_version, "the engine version this binary was built from"},
        {"cuda-arch", default_cuda_arch, "the CUDA architectures this binary was built for"},
        {"max-context", default_max_context, "tokens the attention caches hold"},
        {"threads", default_threads, "CPU threads for experts outside VRAM (0: 70% of the usable CPUs, computed in load)"},
        {"cpu-threads", default_cpu_threads, "logical processors the process is pinned to (off: the process mask is left untouched)"},
        {"prompt-batch", default_prompt_batch, "prompt tokens read at a time"},
        {"batch", default_batch, "extra sequences written beside the first (0: one at a time)"},
        {"kv", default_kv, "the K and V attention caches' storage format"},
        {"kv-whole", default_kv_whole, "attention caches given VRAM for the whole context at load (off: grown as the conversation grows)"},
        {"kv-rotate", default_kv_rotate, "KV heads held in the orthonormal Hadamard basis before storage (HYPER_KV_ROTATE=1 also turns it on)"},
        {"window", default_window, "tokens through the model in one pass with guesses (unset: 1, or the DSpark block size when a drafter is loaded - the loader's override in model/inkling2.cpp)"},
        {"draft", default_draft, "a separate draft head from --draft-model guesses ahead (off: no head file is named)"},
        {"mtp", default_mtp, "the model's own draft block guesses ahead (on where the file has one)"},
        {"mtp-guesses", default_mtp_guesses, "most tokens the block may guess in a round"},
        {"ngram", default_ngram, "the suffix lookup guesses from repeats in the conversation"},
        {"ngram-guesses", default_ngram_guesses, "most tokens the suffix lookup may fill"},
        {"ngram-match", default_ngram_match, "the shortest repeat worth proposing from (0: never)"},
        {"tail-skip", default_tail_skip, "routed picks ranked this far down or later are dropped from a call (0 = exact, none dropped)"},
        {"expert-swaps", default_expert_swaps, "experts on their way into the cache while an answer is written (-1: every resident slot may be in flight; 0: the cache stays as loaded)"},
        {"router-cache", default_router_cache, "HYPER_INKLING2_ROUTER_CACHE=1: a routed pick asks for its copy at pick time (exact 1 only; unset is today's late ask)"},
        {"router-cache-lanes", default_lanes, "HYPER_INKLING2_ROUTER_CACHE_LANES 1..8: netloader lanes copying in parallel (0/unset: the classic single follower; outside 0..8 refused by name)"},
        {"heat-evict", default_heat_evict, "HYPER_INKLING2_HEAT_EVICT=1: session-heat coldest-first victims (exact 1 only; unset keeps the classic rating)"},
        {"kv-tier", default_kv_tier, "HYPER_INKLING2_KV_TIER=1: full-slot KV in a host arena + VRAM slab (exact 1 only; unset keeps the resident cache)"},
        {"cpu-share-cap", default_cpu_share_cap, "HYPER_INKLING2_CPU_SHARE_CAP: hard ceiling on the prompt path's CPU share pick (0.10 while the router cache is armed, 0.95 today's split while it is not)"},
        {"cpu-prewarm", default_cpu_prewarm, "HYPER_INKLING2_CPU_PREWARM=1: mapped-NVMe router asks fault their pages in ahead of the copy (exact 1 only; unset is today's demand fault)"},
        {"ram-experts-mib", default_ram_experts_mib, "RAM held for experts outside VRAM (-2: the adaptive hold, sized from the free RAM in load)"},
        {"vram-reserve-mib", default_vram_reserve_mib, "VRAM left free beside the expert cache (-1: computed in load from the card, a sixty-fourth clamped to 128..768 MiB)"},
        {"phase-prefill-mib", default_phase_prefill, "MiB the expert cache gives up for a prompt read of 2048 tokens or more (the family swap when no --phase-swap is given)"},
        {"phase-decode-mib", default_phase_decode, "MiB left free when the expert cache fills back for the answer (the family swap when no --phase-swap is given)"},
        {"expert-stage-mib", default_expert_stage_mib, "VRAM an adaptive policy may spend on predicted experts in MiB (0: never)"},
    };
    count = (int) (sizeof(kRows) / sizeof(kRows[0]));
    return kRows;
}

// --defaults: one row a line as name=value plus its meaning, then the caller exits 0. The values come from
// one Options built with no argv, so they are exactly what a run with no flags uses.
inline void print_defaults() {
    int count = 0;
    const DefaultRow* rows = launcher_defaults(count);
    const Options no_flags{};
    for (int i = 0; i < count; ++i) {
        const std::string token = std::string(rows[i].name) + "=" + rows[i].value(no_flags);
        std::printf("%-26s # %s\n", token.c_str(), rows[i].meaning);
    }
}

}  // namespace hyper::cli
