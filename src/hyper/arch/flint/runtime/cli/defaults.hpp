// src/hyper/arch/flint/runtime/cli/defaults.hpp - the launcher defaults this binary was built to run with.
//
// Same pattern as Qwen4 (runtime/cli/defaults.hpp): up to three built engines are kept and the user may
// roll back, so an old engine launched by a newer lab must still start. The binary carries its own
// defaults and --defaults prints them, one row a preset field: the key, the value this build uses with
// no flags, and one line saying what it sets. Every value is read from a default-constructed Options or
// Sampling - the same structs the command line writes - so the print cannot drift from the parser. A
// value computed at load (window, threads) mirrors the load rule and the comment names file:line.
//
// Included by runtime/main.cpp after Sampling is defined there (main.cpp:159), before main().
#pragma once

#include <cstdio>
#include <string>

#ifndef HYPER_VERSION
#define HYPER_VERSION "dev"
#endif
#ifndef HYPER_LANE
#define HYPER_LANE "dev"
#endif

struct FlintDefaultRow {
    const char* name;
    std::string (*value)();
    const char* meaning;
};

inline std::string flint_default_version() { return std::string(HYPER_VERSION); }
inline std::string flint_default_lane() { return std::string(HYPER_LANE); }
// runtime/engine.hpp:71: Options::max_context defaults to 8192. The shipped run passes 131072 from the
// lab (dev/src/hyper/arch/flint/AGENTS.md section 9); the preset ctx stays 131072, this row prints the
// parser's own default so binary and lab can never silently disagree about where the value comes from.
inline std::string flint_default_max_context() { const hyper::Options o; return std::to_string(o.max_context); }
// runtime/engine.hpp:72: threads 0 is a sentinel computed at load (one thread a usable core); print it raw.
inline std::string flint_default_threads() { const hyper::Options o; return std::to_string(o.threads); }
// runtime/engine.hpp:167: batch is extra sequences beside the first; 0 = one sequence. The lab preset
// field "batch" (1024) is the prompt batch below, not this one.
inline std::string flint_default_batch() { const hyper::Options o; return std::to_string(o.batch); }
// runtime/engine.hpp:87: prompt_batch 1024 is the preset field batch.
inline std::string flint_default_prompt_batch() { const hyper::Options o; return std::to_string(o.prompt_batch); }
// runtime/engine.cpp:4085 computes an unset window: recurrent_floats() == 0 || snaps_spread() ? 8 : 4.
// Flint returns 0 from recurrent_floats() (flint.hpp:24), so the effective value is 8, never the raw 0
// sentinel. Mirrors the Qwen4 window fix.
inline std::string flint_default_window() { const hyper::Options o; return std::to_string(o.window == 0 ? 8 : o.window); }
// runtime/main.cpp:2198: mtp_on and the draft head default on in the parser, and runtime/engine.hpp:148
// Options::draft starts true; but a Flint file has no nextn block, so draft_ stays false at load
// (runtime/engine.cpp:1873, gated on block_ and no nextn.embed_tokens) and Flint trait 13 (no drafter).
// The effective value this engine runs with is off.
inline std::string flint_default_draft() { return std::string("off"); }
inline std::string flint_default_mtp() { return std::string("off"); }
// runtime/main.cpp:2197: the parser locals' compiled defaults.
inline std::string flint_default_mtp_guesses() { return std::string("3"); }
// runtime/main.cpp:2198: ngram_on defaults true.
inline std::string flint_default_ngram() { return std::string("on"); }
inline std::string flint_default_ngram_guesses() { return std::string("7"); }
inline std::string flint_default_ngram_match() { return std::string("3"); }
// runtime/engine.hpp:141 (KvFmt::kQ4_0, engine.hpp:60) is the default KV storage.
inline std::string flint_default_kv() {
    const hyper::Options o;
    switch (o.kv_format) {
        case hyper::KvFmt::kFp16: return "fp16";
        case hyper::KvFmt::kQ8_0: return "q8_0";
        case hyper::KvFmt::kInt8: return "int8";
        case hyper::KvFmt::kInt8K: return "int8k";
        case hyper::KvFmt::kQ4_0:
        case hyper::KvFmt::kAuto: return "q4_0";
    }
    return "q4_0";
}
// runtime/engine.hpp:138-139: kv_grow starts true; --kv-whole (main.cpp:2265) turns it off. Preset
// kv_whole false is this default.
inline std::string flint_default_kv_whole() { const hyper::Options o; return o.kv_grow ? "off" : "on"; }
// runtime/engine.hpp:142-145: kv_rotate starts false ("Off by default"); --kv-rotate (main.cpp:2266) arms it.
inline std::string flint_default_kv_rotate() { const hyper::Options o; return o.kv_rotate ? "on" : "off"; }
inline std::string flint_default_shortest(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}
// runtime/main.cpp:160-162: Sampling defaults (temperature 0 = most likely token, top_p 1, top_k 20).
inline std::string flint_default_temperature() { const Sampling s; return flint_default_shortest(s.temperature); }
inline std::string flint_default_top_p() { const Sampling s; return flint_default_shortest(s.top_p); }
inline std::string flint_default_top_k() { const Sampling s; return std::to_string(s.top_k); }
inline std::string flint_default_min_p() { const Sampling s; return flint_default_shortest(s.min_p); }
// runtime/engine.hpp:153: tail_skip 0 = none dropped.
inline std::string flint_default_tail_skip() { const hyper::Options o; return std::to_string(o.tail_skip); }
// runtime/engine.hpp:104: expert_swaps 64.
inline std::string flint_default_expert_swaps() { const hyper::Options o; return std::to_string(o.expert_swaps); }
// runtime/engine.hpp:127: ram_experts_mib -2 is the adaptive-hold sentinel (rated experts only, hottest
// first); the preset field ram_experts "" is this unset state.
inline std::string flint_default_ram_experts() { const hyper::Options o; return std::to_string(o.ram_experts_mib); }
// runtime/engine.hpp:73: vram_reserve_mib -1 = sized by the card; preset vram_reserve "" is unset.
inline std::string flint_default_vram_reserve() { const hyper::Options o; return std::to_string(o.vram_reserve_mib); }
// runtime/engine.hpp:74-78: phase reserves -1 = the cache is left as it is; preset phase_* "" is unset.
inline std::string flint_default_phase_prefill() { const hyper::Options o; return std::to_string(o.phase_prefill_mib); }
inline std::string flint_default_phase_decode() { const hyper::Options o; return std::to_string(o.phase_decode_mib); }
// runtime/main.cpp:2199: pinned starts empty; unset, the binary picks the pinned cores itself (the pin
// path at the end of main.cpp, cpu_pin_list.hpp). Preset pin "auto" is this unset state.
inline std::string flint_default_pin() { return std::string("auto"); }

// The one table, in the order --defaults prints it: one row a Flint preset field (or the flag that sets
// it), the effective value with no flags, and what it sets.
inline void print_defaults() {
    static const FlintDefaultRow kRows[] = {
        {"version", flint_default_version, "the engine version this binary was built from"},
        {"lane", flint_default_lane, "the CUDA lane this binary was built for"},
        {"max-context", flint_default_max_context, "preset ctx: tokens the attention caches hold (parser default 8192; the lab passes the shipped 131072)"},
        {"threads", flint_default_threads, "preset threads: CPU threads for experts outside VRAM (0: one a usable core, computed; preset auto)"},
        {"batch", flint_default_batch, "extra sequences beside the first (0: one at a time); not the preset batch field"},
        {"prompt-batch", flint_default_prompt_batch, "preset batch: prompt tokens one eval takes"},
        {"window", flint_default_window, "preset window: tokens through the model in one pass with guesses (unset: 8, computed in engine.cpp:4085 for Flint)"},
        {"kv", flint_default_kv, "preset kv: the K and V caches' storage format"},
        {"kv-whole", flint_default_kv_whole, "preset kv_whole: --kv-whole preallocates the whole context at load (off: KV grows)"},
        {"kv-rotate", flint_default_kv_rotate, "preset kv_rotate: --kv-rotate spreads KV outlier channels with the Hadamard pass (off by default)"},
        {"temperature", flint_default_temperature, "preset temp: sampling temperature (0: the most likely token)"},
        {"top-p", flint_default_top_p, "preset top_p: nucleus sampling"},
        {"top-k", flint_default_top_k, "preset top_k: vocabulary kept for sampling (0: no limit)"},
        {"min-p", flint_default_min_p, "preset min_p: sampling floor as a share of the top token"},
        {"draft", flint_default_draft, "preset draft: a block guesses ahead (off: a Flint file has no nextn block)"},
        {"mtp", flint_default_mtp, "preset mtp: the model's own MTP block guesses (off: no nextn block in a Flint file)"},
        {"mtp-guesses", flint_default_mtp_guesses, "preset mtp_guesses: guesses the MTP block may make, 0 to 7"},
        {"ngram", flint_default_ngram, "preset ngram: the suffix lookup guesses ahead"},
        {"ngram-guesses", flint_default_ngram_guesses, "preset ngram_guesses: lookup guesses a pass may take, 0 to 7"},
        {"ngram-match", flint_default_ngram_match, "preset ngram_match: tokens the lookup must match before it guesses"},
        {"tail-skip", flint_default_tail_skip, "preset tail_skip: routed picks dropped from the tail per token (0: none)"},
        {"expert-swaps", flint_default_expert_swaps, "preset swaps: expert swaps in flight while an answer is written"},
        {"ram-experts-mib", flint_default_ram_experts, "preset ram_experts: RAM held for experts outside VRAM (-2: the adaptive hold, unset)"},
        {"vram-reserve-mib", flint_default_vram_reserve, "preset vram_reserve: VRAM left free after the expert cache fills (-1: by the card, unset)"},
        {"phase-prefill-mib", flint_default_phase_prefill, "preset phase_prefill: --phase-swap prompt-read reserve (-1: cache untouched, unset)"},
        {"phase-decode-mib", flint_default_phase_decode, "preset phase_decode: --phase-swap answer reserve (-1: nothing filled back, unset)"},
        {"pin", flint_default_pin, "preset pin: --pinned-session unset, the binary picks the pinned cores itself (auto)"},
    };
    const int count = (int) (sizeof(kRows) / sizeof(kRows[0]));
    for (int i = 0; i < count; ++i) {
        const std::string token = std::string(kRows[i].name) + "=" + kRows[i].value();
        std::printf("%-26s # %s\n", token.c_str(), kRows[i].meaning);
    }
}
