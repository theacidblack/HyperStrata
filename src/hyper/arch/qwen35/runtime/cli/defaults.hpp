// src/hyper/arch/qwen35/runtime/cli/defaults.hpp - the launcher defaults this binary was built to run with.
//
// Mirrors arch/qwen4/runtime/cli/defaults.hpp: --defaults prints one row a key, the value this build
// uses with no flags, and one line saying what it sets, so a newer lab can ask an older binary for its
// own defaults instead of trusting its own tables.  Each row reads a default-constructed Args - the same
// fields the command line writes - so the print cannot drift from the parser.  A value computed at load
// from an unset sentinel prints its EFFECTIVE value, with the file:line that computes it.
//
// This engine has no runtime/cli/cli.hpp: main.cpp keeps Sampling and CacheFlags as file-local structs
// and the parse locals beside them, so this header is included in main.cpp right after those structs
// (Sampling at main.cpp:157, CacheFlags at main.cpp:488) and Args below mirrors the locals main()
// declares (main.cpp:2156-2162).  Keep the two initializer lists in step.
#pragma once

#include <cstdio>
#include <string>

#include "cache/conversations.hpp"  // CacheOptions, the conversation cache's CLI defaults
#include "engine.hpp"               // Options, KvFmt

#ifndef HYPER_VERSION
#define HYPER_VERSION "dev"
#endif
#ifndef HYPER_LANE
#define HYPER_LANE "dev"
#endif

namespace hyper::cli {

// Everything --defaults reads: the parser's own structs plus the parse locals' initializers.
struct Args {
    Options o;
    CacheFlags cache;    // main.cpp-local type (included after its definition, see header note)
    Sampling sampling;   // main.cpp-local type
    long long max_new = 32;
    int top_probs = 0, ngram_match = 2, mtp_guesses = 3, ngram_guesses = 7, image_pad = -1;
    bool mtp_on = true, draft_head_on = false, ngram_on = true;
};

// One row --defaults prints: the key a launcher reads, a reader for the value this build uses with no
// flags, and a one-line meaning.  The reader takes Args so it reads the parser's own default field.
struct DefaultRow {
    const char* name;
    std::string (*value)(const Args&);
    const char* meaning;
};

inline std::string default_version(const Args&) { return std::string(HYPER_VERSION); }
inline std::string default_lane(const Args&) { return std::string(HYPER_LANE); }
inline std::string on_off(bool on) { return on ? "on" : "off"; }
inline std::string shortest(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}

inline std::string default_max_context(const Args& a) { return std::to_string(a.o.max_context); }
// threads stays the raw 0 sentinel: the count is computed at load (runtime/engine.cpp:170
// default_threads(), used at runtime/engine_load.cpp:722), so 0 is this build's no-flag answer.
inline std::string default_threads(const Args& a) { return std::to_string(a.o.threads); }
inline std::string default_prompt_batch(const Args& a) { return std::to_string(a.o.prompt_batch); }
inline std::string default_batch(const Args& a) { return std::to_string(a.o.batch); }
inline std::string default_concurrency(const Args& a) { return std::to_string(a.o.batch + 1); }
inline std::string default_kv(const Args& a) {
    switch (a.o.kv_format) {
        case KvFmt::kFp16: return "fp16";
        case KvFmt::kQ8_0: return "q8_0";
        case KvFmt::kQ4_0: return "q4_0";
        case KvFmt::kAuto: return "auto";
    }
    return "q4_0";
}
inline std::string default_kv_whole(const Args& a) { return on_off(!a.o.kv_grow); }
inline std::string default_kv_rotate(const Args& a) { return on_off(a.o.kv_rotate); }
// engine_load.cpp:593 computes an unset window as 8; --defaults prints the effective value, never the
// raw 0 sentinel.
inline std::string default_window(const Args& a) { return std::to_string(a.o.window == 0 ? 8 : a.o.window); }
inline std::string default_tail_skip(const Args& a) { return std::to_string(a.o.tail_skip); }
inline std::string default_skip_weight(const Args& a) { return shortest(a.o.skip_weight); }
inline std::string default_cache_bias(const Args& a) { return shortest(a.o.cache_bias); }
// expert_swaps -1 is the derived default (runtime/engine.cpp:2309: every resident slot may be in
// flight); the table grows uncapped past any floor, so the sentinel is this build's no-flag answer.
inline std::string default_expert_swaps(const Args& a) { return std::to_string(a.o.expert_swaps); }
inline std::string default_draft(const Args& a) { return on_off(a.draft_head_on); }
inline std::string default_mtp(const Args& a) { return on_off(a.mtp_on); }
inline std::string default_mtp_guesses(const Args& a) { return std::to_string(a.mtp_guesses); }
inline std::string default_ngram(const Args& a) { return on_off(a.ngram_on); }
inline std::string default_ngram_guesses(const Args& a) { return std::to_string(a.ngram_guesses); }
inline std::string default_ngram_match(const Args& a) { return std::to_string(a.ngram_match); }
inline std::string default_temperature(const Args& a) { return shortest(a.sampling.temperature); }
inline std::string default_top_p(const Args& a) { return shortest(a.sampling.top_p); }
inline std::string default_top_k(const Args& a) { return std::to_string(a.sampling.top_k); }
inline std::string default_min_p(const Args& a) { return shortest(a.sampling.min_p); }
inline std::string default_presence(const Args& a) { return shortest(a.sampling.penalty_present); }
// ram_experts_mib -2 is the unset sentinel: the adaptive hold (runtime/engine.hpp:130-136), sized from
// free RAM at load, so -2 is this build's no-flag answer.
inline std::string default_ram_experts(const Args& a) { return std::to_string(a.o.ram_experts_mib); }
// vram_reserve_mib -1 is computed from the card's size at load (runtime/engine.cpp:2001), so the
// sentinel is this build's no-flag answer.
inline std::string default_vram_reserve(const Args& a) { return std::to_string(a.o.vram_reserve_mib); }
// engine_load.cpp:410-411 replaces an unset (< 0) phase with kPhaseSwapPrefillMib/kPhaseSwapDecodeMib
// (engine_load.cpp:263-264: 1024/512); --defaults prints those effective values, never the -1 sentinel.
inline std::string default_phase_prefill(const Args& a) {
    return std::to_string(a.o.phase_prefill_mib < 0 ? 1024 : a.o.phase_prefill_mib);
}
inline std::string default_phase_decode(const Args& a) {
    return std::to_string(a.o.phase_decode_mib < 0 ? 512 : a.o.phase_decode_mib);
}
// engine.cpp:2658 computes an unset stage_mib as 128 where a read can widen it (2048 on the other paths).
inline std::string default_stage_mib(const Args& a) { return std::to_string(a.o.stage_mib == 0 ? 128 : a.o.stage_mib); }
// engine.cpp:2659 computes an unset stage_read_mib as 2048 with the 128 MiB stage default, else never.
inline std::string default_stage_read(const Args& a) {
    return std::to_string(a.o.stage_read_mib < 0 ? 2048 : a.o.stage_read_mib);
}
inline std::string default_stage_ahead(const Args& a) { return std::to_string(a.o.stage_ahead); }
// cpu_share -1 is the timed split (runtime/engine.hpp:101-103), computed while answering.
inline std::string default_cpu_share(const Args& a) { return shortest(a.o.cpu_share); }
inline std::string default_expert_policy(const Args& a) { return a.o.expert_policy ? "adaptive" : "classic"; }
inline std::string default_expert_admit(const Args& a) { return a.o.expert_admit ? "v2" : "v1"; }
inline std::string default_expert_stage_mib(const Args& a) { return std::to_string(a.o.expert_stage_mib); }
// The adaptive cache's zero fields keep the policy's own defaults (core/expert_policy.hpp:128-136,112,
// :159; applied at runtime/engine.cpp:2191-2201): print the effective values, never the 0 sentinels.
inline std::string default_expert_half_min(const Args& a) { return shortest(a.o.expert_half_min == 0.f ? 128.f : a.o.expert_half_min); }
inline std::string default_expert_half_max(const Args& a) { return shortest(a.o.expert_half_max == 0.f ? 4096.f : a.o.expert_half_max); }
inline std::string default_expert_half_step(const Args& a) { return shortest(a.o.expert_half_step == 0.f ? 0.25f : a.o.expert_half_step); }
inline std::string default_expert_adapt_every(const Args& a) {
    return std::to_string(a.o.expert_adapt_every == 0 ? 256 : a.o.expert_adapt_every);
}
inline std::string default_expert_admit_margin(const Args& a) { return shortest(a.o.expert_admit_margin); }
inline std::string default_expert_margin(const Args& a) { return shortest(a.o.expert_margin == 0.f ? 1.25f : a.o.expert_margin); }
inline std::string default_expert_hit_target(const Args& a) { return shortest(a.o.expert_hit_target); }
inline std::string default_expert_stage_min_share(const Args& a) {
    return std::to_string(a.o.expert_stage_min_share == 0 ? 25 : a.o.expert_stage_min_share);
}
inline std::string default_prompt_cache(const Args& a) { return std::to_string(a.cache.o.checkpoints); }
inline std::string default_prompt_cache_every(const Args& a) { return std::to_string(a.cache.o.every); }
inline std::string default_conversation_cache_mib(const Args& a) { return std::to_string(a.cache.o.park_mib); }
inline std::string default_conversation_cache_slots(const Args& a) { return std::to_string(a.cache.o.park_slots); }
inline std::string default_conversation_cache_min(const Args& a) { return std::to_string(a.cache.o.park_min); }
inline std::string default_conversation_cache_min_free(const Args& a) { return std::to_string(a.cache.min_free_mib); }
// draft_vocab -1 lets the architecture size the guess vocabulary (guess_vocab(), 131072 here).
inline std::string default_draft_vocab(const Args& a) { return std::to_string(a.o.draft_vocab); }
inline std::string default_graphs(const Args& a) { return on_off(a.o.graphs); }
inline std::string default_gpu_experts(const Args& a) { return on_off(a.o.gpu_experts); }

// The one table, in the order --defaults prints it.
inline const DefaultRow* launcher_defaults(int& count) {
    static const DefaultRow kRows[] = {
        {"version", default_version, "the engine version this binary was built from"},
        {"lane", default_lane, "the CUDA lane this binary was built for"},
        {"max-context", default_max_context, "tokens the attention caches hold (default 8192; the shipped lab preset lays 131072 over it)"},
        {"threads", default_threads, "CPU threads for experts outside VRAM (0: computed at load, 70% of the usable logical processors)"},
        {"prompt-batch", default_prompt_batch, "prompt tokens read at a time (the lab preset's batch field)"},
        {"batch", default_batch, "extra sequences written beside the first (0: one at a time)"},
        {"concurrency", default_concurrency, "answers served at once, batch + 1"},
        {"kv", default_kv, "the K and V attention caches' format"},
        {"kv-whole", default_kv_whole, "attention caches get VRAM for the whole context at load (off: they grow with the sequence)"},
        {"kv-rotate", default_kv_rotate, "KV heads stored under the orthonormal Hadamard transform"},
        {"window", default_window, "tokens through the model in one pass with guesses (unset: 8, computed in engine_load.cpp:593)"},
        {"tail-skip", default_tail_skip, "routed picks dropped from the tail per token (experts outside VRAM)"},
        {"skip-weight", default_skip_weight, "in place of tail-skip: drop an outside expert under this router-weight share (0: tail-skip decides)"},
        {"cache-bias", default_cache_bias, "added to a VRAM expert's router score before it picks (0: the router's own picks)"},
        {"expert-swaps", default_expert_swaps, "swap-table preallocation floor only (-1: derived, every resident slot; the table grows uncapped)"},
        {"draft", default_draft, "a separate draft head from --draft-model guesses ahead (the model's own block is mtp, below)"},
        {"mtp", default_mtp, "the model's own draft block guesses ahead, where the file has one"},
        {"mtp-guesses", default_mtp_guesses, "most tokens the block may guess in a round"},
        {"ngram", default_ngram, "the suffix lookup proposes repeats"},
        {"ngram-guesses", default_ngram_guesses, "most tokens the suffix lookup may fill"},
        {"ngram-match", default_ngram_match, "the shortest repeat worth proposing from (0: never)"},
        {"temperature", default_temperature, "sampling temperature for --tokens (0: greedy)"},
        {"top-p", default_top_p, "nucleus the sampler draws over, for --tokens"},
        {"top-k", default_top_k, "candidates the sampler keeps, for --tokens (0: no limit)"},
        {"min-p", default_min_p, "the sampler's probability floor share, for --tokens"},
        {"presence-penalty", default_presence, "penalty on tokens already in the answer window, for --tokens"},
        {"ram-experts-mib", default_ram_experts, "RAM held for experts outside VRAM (-2: the adaptive hold, sized from free RAM at load; -1: every outside expert)"},
        {"vram-reserve-mib", default_vram_reserve, "VRAM left free beside the expert cache (-1: computed from the card's size at load)"},
        {"phase-prefill-mib", default_phase_prefill, "MiB free the expert cache gives up for a prompt read of 2048+ tokens (unset: 1024, engine_load.cpp:263,410)"},
        {"phase-decode-mib", default_phase_decode, "MiB left free when the cache fills back for an answer (unset: 512, engine_load.cpp:264,411)"},
        {"stage-mib", default_stage_mib, "VRAM the experts outside the cache pass through in a prompt batch (0: 128 where a read can widen it, else 2048)"},
        {"stage-read-mib", default_stage_read, "a multi-batch read grows the staging buffer to this (unset: 2048 with the stage default; 0: never)"},
        {"stage-ahead", default_stage_ahead, "from this many tokens a batch copies routed experts before routing (0: never)"},
        {"cpu-share", default_cpu_share, "share of uncached experts the CPU computes during a staged-out batch (-1: as the times say; 0: none)"},
        {"expert-policy", default_expert_policy, "expert cache admission: classic fixed margin, or adaptive following the session's rhythm"},
        {"expert-admit", default_expert_admit, "expert admission rule: v1 one miss against one copy, or v2 expected value"},
        {"expert-stage-mib", default_expert_stage_mib, "VRAM an adaptive policy may spend on predicted experts (0: no staging)"},
        {"expert-half-min", default_expert_half_min, "adaptive cache's shortest half-life in written tokens (0: the policy's 128)"},
        {"expert-half-max", default_expert_half_max, "adaptive cache's longest half-life in written tokens (0: the policy's 4096)"},
        {"expert-half-step", default_expert_half_step, "most one adaptation step may move the half-life, a share (0: the policy's 0.25)"},
        {"expert-adapt-every", default_expert_adapt_every, "written tokens between two inner adaptation steps (0: the policy's 256)"},
        {"expert-admit-margin", default_expert_admit_margin, "a fixed v2 admission margin (0: set by the hit rate)"},
        {"expert-margin", default_expert_margin, "the v1 eviction margin (0: the policy's 1.25)"},
        {"expert-hit-target", default_expert_hit_target, "cache hit rate percent the cache steers toward (0: off)"},
        {"expert-stage-min-share", default_expert_stage_min_share, "percent of the stage budget always usable (0: the policy's 25)"},
        {"prompt-cache", default_prompt_cache, "checkpoints kept of a conversation"},
        {"prompt-cache-every", default_prompt_cache_every, "a checkpoint every N prompt tokens, besides the prompt's end (0: none)"},
        {"conversation-cache-mib", default_conversation_cache_mib, "RAM for parked conversations (0: off)"},
        {"conversation-cache-slots", default_conversation_cache_slots, "parked conversations at most"},
        {"conversation-cache-min-tokens", default_conversation_cache_min, "a conversation shorter than this is not parked"},
        {"conversation-cache-min-free-mib", default_conversation_cache_min_free, "physical RAM parking leaves free"},
        {"draft-vocab", default_draft_vocab, "guesses come from the vocabulary's first N tokens (-1: the architecture's guess_vocab(), 131072 here; 0: all of it)"},
        {"graphs", default_graphs, "a token's fixed launches are recorded once as a CUDA graph a layer"},
        {"gpu-experts", default_gpu_experts, "routed experts may live in VRAM (off: every routed expert on the CPU)"},
    };
    count = (int) (sizeof(kRows) / sizeof(kRows[0]));
    return kRows;
}

// --defaults: one row a line as name=value plus its meaning, then the caller exits 0.  The values come
// from one Args built with no argv, so they are exactly what a run with no flags uses.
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
