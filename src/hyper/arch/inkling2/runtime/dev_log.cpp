// src/hyper/arch/inkling2/runtime/dev_log.cpp - the formatting half of the developer metrics line.  No clocks, no
// counter reads, no CUDA: main.cpp fills DevRequest and DevRun, these print them.
#include "dev_log.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::poly {
namespace {

void add(std::string& s, const char* key, const char* fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    s += ' ';
    s += key;
    s += '=';
    s += buf;
}

/// A value that can carry a space would break the one-line key=value contract, so anything
/// outside printable ASCII becomes '_'.  Empty is named, never left as an empty value.
std::string clean(const std::string& v) {
    if (v.empty()) return "none";
    std::string out = v;
    for (char& c : out) {
        const unsigned char u = (unsigned char) c;
        if (u < 0x21 || u > 0x7e) c = '_';
    }
    return out;
}

}  // namespace

bool dev_log_enabled() {
    const char* v = std::getenv("STRATA_DEV_LOG");
    if (v == nullptr) return false;
    char low[8];
    size_t n = 0;
    for (; v[n] != '\0' && n + 1 < sizeof low; ++n) {
        const char c = v[n];
        low[n] = (c >= 'A' && c <= 'Z') ? (char) (c - 'A' + 'a') : c;
    }
    low[n] = '\0';
    return std::strcmp(low, "1") == 0 || std::strcmp(low, "on") == 0 || std::strcmp(low, "true") == 0;
}

const char* dev_kv_format_name(int kv_format) {
    switch (kv_format) {
        case 0: return "f16";
        case 1: return "q8_0";
        case 2: return "int8";
        case 3: return "int8k";
        case 4: return "q4_0";
        default: return "auto";
    }
}

std::string dev_request_line(const DevRequest& r) {
    std::string s = "DEV";
    add(s, "req", "%lld", r.request);
    add(s, "pos", "%lld", r.position);
    add(s, "ctx", "%d", r.context_max);
    add(s, "asked", "%lld", r.asked);
    add(s, "reused", "%lld", r.reused);
    add(s, "read", "%lld", r.read);
    add(s, "prompt_ms", "%.1f", r.prompt_ms);
    add(s, "pp", "%.1f", r.pp);
    add(s, "gen", "%lld", r.gen);
    add(s, "dec_ms", "%.1f", r.dec_ms);
    add(s, "tg", "%.1f", r.tg);
    add(s, "finish", "%s", clean(r.finish).c_str());
    add(s, "drafts_ok", "%lld", r.drafts_ok);
    add(s, "drafts_n", "%lld", r.drafts_n);
    add(s, "ngram_ok", "%lld", r.ngram_ok);
    add(s, "ngram_n", "%lld", r.ngram_n);
    add(s, "ngram_steps", "%lld", r.ngram_steps);
    add(s, "gpu", "%lld", r.gpu);
    add(s, "cpu", "%lld", r.cpu);
    add(s, "total", "%lld", r.total);
    add(s, "swaps", "%lld", r.swaps);
    add(s, "tail", "%lld", r.tail);
    add(s, "cache_experts", "%lld", r.cache_experts);
    add(s, "cache_gib", "%.2f", r.cache_gib);
    add(s, "cpu_ms", "%.1f", r.cpu_ms);
    add(s, "route_ms", "%.1f", r.route_ms);
    add(s, "ple_pages", "%lld", r.ple_pages);
    add(s, "ple_mib", "%.2f", r.ple_mib);
    add(s, "ple_ms", "%.1f", r.ple_ms);
    add(s, "ple_hit", "%.0f", r.ple_hit);
    add(s, "batch_cached", "%lld", r.batch_cached);
    add(s, "batch_staged", "%lld", r.batch_staged);
    add(s, "arch", "%s", clean(r.arch).c_str());
    add(s, "kv_fmt", "%s", clean(r.kv_fmt).c_str());
    add(s, "kv_rot", "%d", r.kv_rot);
    add(s, "idx_fmt", "%s", clean(r.idx_fmt).c_str());
    add(s, "mtp_depth", "%d", r.mtp_depth);
    add(s, "window", "%d", r.window);
    add(s, "batch", "%d", r.batch);
    add(s, "tail_skip", "%d", r.tail_skip);
    add(s, "ttft_ms", "%.1f", r.ttft_ms);
    add(s, "answer_ms", "%.1f", r.answer_ms);
    add(s, "draft_ms", "%.1f", r.draft_ms);
    for (int k = 0; k <= 8; ++k) {
        char key[16];
        std::snprintf(key, sizeof key, "accept%d", k);
        add(s, key, "%lld", r.accept[k]);
    }
    add(s, "verify_rows", "%lld", r.verify_rows);
    add(s, "kv_rows", "%lld", r.kv_rows);
    add(s, "kv_reused", "%lld", r.kv_reused);
    add(s, "free_vram_mib", "%lld", r.free_vram_mib);
    add(s, "ram_hold_mib", "%lld", r.ram_hold_mib);
    return s;
}

std::string dev_run_line(const DevRun& r) {
    std::string s = "DEV run";
    add(s, "requests", "%lld", r.requests);
    add(s, "asked", "%lld", r.asked);
    add(s, "reused", "%lld", r.reused);
    add(s, "read", "%lld", r.read);
    add(s, "read_ms", "%.1f", r.read_ms);
    add(s, "gen", "%lld", r.gen);
    add(s, "dec_ms", "%.1f", r.dec_ms);
    const double weighted_tg = r.dec_ms > 0.0 ? 1000.0 * (double) r.gen / r.dec_ms : 0.0;
    add(s, "token_weighted_tg", "%.1f", weighted_tg);
    add(s, "drafts_ok", "%lld", r.drafts_ok);
    add(s, "drafts_n", "%lld", r.drafts_n);
    add(s, "ngram_ok", "%lld", r.ngram_ok);
    add(s, "ngram_n", "%lld", r.ngram_n);
    add(s, "gpu", "%lld", r.gpu);
    add(s, "cpu", "%lld", r.cpu);
    add(s, "ple_pages", "%lld", r.ple_pages);
    add(s, "ple_mib", "%.2f", r.ple_mib);
    add(s, "ple_ms", "%.1f", r.ple_ms);
    add(s, "max_pos", "%lld", r.max_pos);
    add(s, "arch", "%s", clean(r.arch).c_str());
    add(s, "kv_fmt", "%s", clean(r.kv_fmt).c_str());
    add(s, "kv_rot", "%d", r.kv_rot);
    add(s, "idx_fmt", "%s", clean(r.idx_fmt).c_str());
    add(s, "mtp_depth", "%d", r.mtp_depth);
    add(s, "window", "%d", r.window);
    add(s, "batch", "%d", r.batch);
    add(s, "tail_skip", "%d", r.tail_skip);
    add(s, "answer_ms", "%.1f", r.answer_ms);
    add(s, "draft_ms", "%.1f", r.draft_ms);
    double med = 0.0;
    if (!r.ttft_ms.empty()) {
        std::vector<double> v = r.ttft_ms;
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        med = n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    }
    add(s, "ttft_med", "%.1f", med);
    long long hist = 0;
    for (int k = 0; k <= 8; ++k) {
        char key[16];
        std::snprintf(key, sizeof key, "accept%d", k);
        add(s, key, "%lld", r.accept[k]);
        hist += r.accept[k];
    }
    add(s, "accept_hist_total", "%lld", hist);
    add(s, "verify_rows", "%lld", r.verify_rows);
    add(s, "kv_rows", "%lld", r.kv_rows);
    add(s, "kv_reused", "%lld", r.kv_reused);
    add(s, "free_vram_mib", "%lld", r.free_vram_mib);
    add(s, "ram_hold_mib", "%lld", r.ram_hold_mib);
    return s;
}

}  // namespace strata::poly
