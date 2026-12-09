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
#include "attention/qwen4_qsa.hpp"
#include "ple/qwen4_ple.hpp"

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
