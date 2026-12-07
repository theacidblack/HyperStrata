// tests/core/dev_log_test.cpp - the developer metrics line (STRATA_DEV_LOG).
//
// The line is the only place a run's counters are read at once, so its shape is a promise:
// a stable key order, one space between pairs, ASCII, and no value that can carry a space.
// The switch itself is a promise too: presence is not enough, so =0 and =false must stay off.
// A revert to getenv() != nullptr, or to an unsanitised finish, fails here.
#include "runtime/dev_log.hpp"

#include "../lib/check.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

using strata::test::check;
using strata::test::check_text;
using strata::test::report;

void set_var(const char* key, const char* value) {
#if defined(_WIN32)
    _putenv_s(key, value);
#else
    setenv(key, value, 1);
#endif
}

void clear_var(const char* key) {
#if defined(_WIN32)
    _putenv_s(key, "");   // an empty value removes the variable on Windows
#else
    unsetenv(key);
#endif
}

strata::poly::DevRequest sample() {
    strata::poly::DevRequest r;
    r.request = 3;
    r.position = 1234;
    r.context_max = 131072;
    r.asked = 700;
    r.reused = 200;
    r.read = 500;
    r.prompt_ms = 123.4;
    r.pp = 2000.0;
    r.gen = 64;
    r.dec_ms = 640.0;
    r.tg = 100.0;
    r.finish = "stop";
    r.drafts_ok = 12;
    r.drafts_n = 20;
    r.ngram_ok = 7;
    r.ngram_n = 9;
    r.ngram_steps = 4;
    r.gpu = 1000;
    r.cpu = 200;
    r.total = 1200;
    r.swaps = 5;
    r.tail = 3;
    r.cache_experts = 48;
    r.cache_gib = 3.5;
    r.cpu_ms = 12.34;    // rounds to 12.3
    r.route_ms = 5.5;
    r.ple_pages = 8;
    r.ple_mib = 12.5;
    r.ple_ms = 100.0;
    r.ple_hit = 80.0;
    r.batch_cached = 40;
    r.batch_staged = 60;
    r.arch = "qwen4exp";
    r.kv_fmt = "q4_0";
    r.kv_rot = 1;
    r.idx_fmt = "q8_0";
    r.mtp_depth = 3;
    r.window = 8;
    r.batch = 1024;
    r.tail_skip = 2;
    r.ttft_ms = 45.6;
    r.answer_ms = 800.0;
    r.draft_ms = 30.0;
    for (int k = 0; k <= 8; ++k) r.accept[k] = k + 1;
    r.verify_rows = 40;
    r.kv_rows = 563;
    r.kv_reused = 200;
    r.free_vram_mib = 512;
    r.ram_hold_mib = 2048;
    return r;
}

void test_switch() {
    const char* key = "STRATA_DEV_LOG";
    const char* before = std::getenv(key);
    const std::string saved = before == nullptr ? std::string() : std::string(before);

    clear_var(key);
    check(!strata::poly::dev_log_enabled(), "unset is off");
    set_var(key, "");
    check(!strata::poly::dev_log_enabled(), "empty is off");
    set_var(key, "0");
    check(!strata::poly::dev_log_enabled(), "0 is off");
    set_var(key, "false");
    check(!strata::poly::dev_log_enabled(), "false is off");
    set_var(key, "yes");
    check(!strata::poly::dev_log_enabled(), "an unknown value is off");
    set_var(key, "1");
    check(strata::poly::dev_log_enabled(), "1 is on");
    set_var(key, "on");
    check(strata::poly::dev_log_enabled(), "on is on");
    set_var(key, "ON");
    check(strata::poly::dev_log_enabled(), "ON is on (any case)");
    set_var(key, "true");
    check(strata::poly::dev_log_enabled(), "true is on");
    set_var(key, "TRUE");
    check(strata::poly::dev_log_enabled(), "TRUE is on (any case)");

    if (before == nullptr) clear_var(key);
    else set_var(key, saved.c_str());
}

}  // namespace

int main() {
    const std::string want =
        "DEV req=3 pos=1234 ctx=131072 asked=700 reused=200 read=500 prompt_ms=123.4 pp=2000.0 "
        "gen=64 dec_ms=640.0 tg=100.0 finish=stop drafts_ok=12 drafts_n=20 ngram_ok=7 ngram_n=9 "
        "ngram_steps=4 gpu=1000 cpu=200 total=1200 swaps=5 tail=3 cache_experts=48 cache_gib=3.50 "
        "cpu_ms=12.3 route_ms=5.5 ple_pages=8 ple_mib=12.50 ple_ms=100.0 ple_hit=80 "
        "batch_cached=40 batch_staged=60 arch=qwen4exp kv_fmt=q4_0 kv_rot=1 idx_fmt=q8_0 "
        "mtp_depth=3 window=8 batch=1024 tail_skip=2 ttft_ms=45.6 answer_ms=800.0 draft_ms=30.0 "
        "accept0=1 accept1=2 accept2=3 accept3=4 accept4=5 accept5=6 accept6=7 accept7=8 accept8=9 "
        "verify_rows=40 kv_rows=563 kv_reused=200 free_vram_mib=512 ram_hold_mib=2048";
    const strata::poly::DevRequest r = sample();
    check_text(strata::poly::dev_request_line(r), want, "the request line is the exact key order and values");

    // Rounding is fixed, not left to the host's default.
    strata::poly::DevRequest up = r;
    up.prompt_ms = 12.36;
    strata::poly::DevRequest down = r;
    down.prompt_ms = 12.34;
    check(strata::poly::dev_request_line(up).find("prompt_ms=12.4") != std::string::npos,
          "a millisecond rounds up at 12.36");
    check(strata::poly::dev_request_line(down).find("prompt_ms=12.3") != std::string::npos,
          "a millisecond rounds down at 12.34");

    // A value that can carry a space is folded, so the line stays one pair per token.
    strata::poly::DevRequest spaced = r;
    spaced.finish = "end of turn";
    const std::string folded = strata::poly::dev_request_line(spaced);
    check(folded.find("finish=end_of_turn") != std::string::npos, "a finish with spaces is folded to '_'");
    check(folded.find("end of turn") == std::string::npos, "no value with a space reaches the line");
    check(folded.find("  ") == std::string::npos, "one space between pairs, never two");

    strata::poly::DevRun run;
    run.requests = 2;
    run.asked = 1400;
    run.reused = 200;
    run.read = 1200;
    run.read_ms = 246.8;
    run.gen = 128;
    run.dec_ms = 1280.0;
    run.drafts_ok = 24;
    run.drafts_n = 40;
    run.ngram_ok = 14;
    run.ngram_n = 18;
    run.gpu = 2000;
    run.cpu = 400;
    run.ple_pages = 16;
    run.ple_mib = 25.0;
    run.ple_ms = 2000.0;
    run.max_pos = 1300;
    run.arch = "qwen4exp";
    run.kv_fmt = "q4_0";
    run.kv_rot = 1;
    run.idx_fmt = "q8_0";
    run.mtp_depth = 3;
    run.window = 8;
    run.batch = 1024;
    run.tail_skip = 2;
    run.answer_ms = 1600.0;
    run.draft_ms = 60.0;
    run.ttft_ms = {40.0, 50.0};
    for (int k = 0; k <= 8; ++k) run.accept[k] = 2 * (k + 1);
    run.verify_rows = 80;
    run.kv_rows = 1126;
    run.kv_reused = 400;
    run.free_vram_mib = 500;
    run.ram_hold_mib = 2048;
    const std::string want_run =
        "DEV run requests=2 asked=1400 reused=200 read=1200 read_ms=246.8 gen=128 dec_ms=1280.0 "
        "token_weighted_tg=100.0 drafts_ok=24 drafts_n=40 ngram_ok=14 ngram_n=18 gpu=2000 cpu=400 "
        "ple_pages=16 ple_mib=25.00 ple_ms=2000.0 max_pos=1300 arch=qwen4exp kv_fmt=q4_0 kv_rot=1 "
        "idx_fmt=q8_0 mtp_depth=3 window=8 batch=1024 tail_skip=2 answer_ms=1600.0 draft_ms=60.0 "
        "ttft_med=45.0 accept0=2 accept1=4 accept2=6 accept3=8 accept4=10 accept5=12 accept6=14 "
        "accept7=16 accept8=18 accept_hist_total=90 verify_rows=80 kv_rows=1126 kv_reused=400 "
        "free_vram_mib=500 ram_hold_mib=2048";
    check_text(strata::poly::dev_run_line(run), want_run, "the run line sums, medians TTFT and weights t/s");
    check(strata::poly::dev_run_line(run).find("token_weighted_tg=100.0") != std::string::npos,
          "the run's t/s is sum(gen) / sum(dec_ms)");

    test_switch();
    return report("dev_log");
}
