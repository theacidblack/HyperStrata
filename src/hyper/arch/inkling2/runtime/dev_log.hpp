// src/hyper/arch/inkling2/runtime/dev_log.hpp - the developer metrics line: one line a request and one a run, every
// counter the engine already holds, so a single run answers "where did the time go".
//
// Off by default.  STRATA_DEV_LOG=1 (or on/true, any case) turns it on; 0, false, an empty value
// or no value at all leave it off.  Nothing here touches CUDA or reads a model: the caller fills
// the struct from counters it already has, and the formatters only print.
#pragma once

#include <string>
#include <vector>

namespace strata::poly {

/// One finished request, as main.cpp saw it.  Every number comes from a counter that already
/// existed at that point; this struct adds no clock of its own.
struct DevRequest {
    // The request and where it left the sequence.
    long long request = 0;
    long long position = 0;
    int context_max = 0;
    // The prompt and the answer, as the "strata serve:" line counts them.
    long long asked = 0;
    long long reused = 0;
    long long read = 0;
    double prompt_ms = 0.0;
    double pp = 0.0;
    long long gen = 0;
    double dec_ms = 0.0;
    double tg = 0.0;
    std::string finish;
    // The drafters.
    long long drafts_ok = 0;
    long long drafts_n = 0;
    long long ngram_ok = 0;
    long long ngram_n = 0;
    long long ngram_steps = 0;
    // The routed experts, this request's share of Stats.
    long long gpu = 0;
    long long cpu = 0;
    long long total = 0;
    long long swaps = 0;
    long long tail = 0;
    long long cache_experts = 0;
    double cache_gib = 0.0;
    double cpu_ms = 0.0;
    double route_ms = 0.0;
    // The PLE table, from the same Stats counters ple_request_line divides.
    long long ple_pages = 0;
    double ple_mib = 0.0;
    double ple_ms = 0.0;
    double ple_hit = 0.0;
    // The prompt batch's experts, from Stats too.
    long long batch_cached = 0;
    long long batch_staged = 0;

    // Config echo: the same for every request.
    std::string arch;
    std::string kv_fmt;
    int kv_rot = 0;
    std::string idx_fmt;
    int mtp_depth = 0;
    int window = 0;
    int batch = 0;
    int tail_skip = 0;

    // Timing: ttft_ms is one clock read before generate and one in the first-token callback;
    // answer_ms is the same start clock at the end; draft_ms is two reads around a round's
    // drafter call, never per guess.
    double ttft_ms = 0.0;
    double answer_ms = 0.0;
    double draft_ms = 0.0;

    // Speculation: accept[k] counts verified steps that accepted exactly k extra tokens;
    // verify_rows sums the rows of each verify pass (1 + guesses).
    long long accept[9] = {};
    long long verify_rows = 0;

    // KV rows stored this request, and rows reused from the prefix.
    long long kv_rows = 0;
    long long kv_reused = 0;

    // Memory at the end of the request.
    long long free_vram_mib = 0;
    long long ram_hold_mib = 0;
};

/// The run's totals: each request's numbers summed, the largest position kept, and the
/// per-request TTFTs kept so the formatter can report their median.
struct DevRun {
    long long requests = 0;
    long long asked = 0;
    long long reused = 0;
    long long read = 0;
    double read_ms = 0.0;
    long long gen = 0;
    double dec_ms = 0.0;
    long long drafts_ok = 0;
    long long drafts_n = 0;
    long long ngram_ok = 0;
    long long ngram_n = 0;
    long long gpu = 0;
    long long cpu = 0;
    long long ple_pages = 0;
    double ple_mib = 0.0;
    double ple_ms = 0.0;
    long long max_pos = 0;

    // Config echo, copied from the last request.
    std::string arch;
    std::string kv_fmt;
    int kv_rot = 0;
    std::string idx_fmt;
    int mtp_depth = 0;
    int window = 0;
    int batch = 0;
    int tail_skip = 0;

    double answer_ms = 0.0;
    double draft_ms = 0.0;
    std::vector<double> ttft_ms;   ///< per-request TTFTs; the formatter reports the median
    long long accept[9] = {};
    long long verify_rows = 0;
    long long kv_rows = 0;
    long long kv_reused = 0;
    long long free_vram_mib = 0;
    long long ram_hold_mib = 0;
};

/// True only for STRATA_DEV_LOG=1, =on or =true (any case).  Unset, empty, 0, false: off.
bool dev_log_enabled();

/// The short KV format name the dev line prints: q4_0, q8_0, f16, int8, int8k, auto.
const char* dev_kv_format_name(int kv_format);

/// "DEV req=... pos=..." one line, key=value, single spaces, ASCII, stable order.  finish has
/// every character outside printable ASCII replaced with '_', so a value never adds a space.
std::string dev_request_line(const DevRequest& r);

/// "DEV run requests=..." the same shape for the run's totals, with TTFT's median.
std::string dev_run_line(const DevRun& r);

}  // namespace strata::poly
