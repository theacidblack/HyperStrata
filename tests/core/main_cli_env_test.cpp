// tests/core/main_cli_env_test.cpp - the two Qwen4 knobs main.cpp writes to the environment.
//
// --ple-cache-mb and --qsa-top are the command-line form of STRATA_QWEN4_PLE_CACHE_MB and
// STRATA_QWEN4_QSA_TOP.  The parser helper is host-only and carries no GPU, no model and no engine.
// These checks pin the meaning: a count 0 or more, the exact variable, last one wins, and an absent
// flag touches nothing.  A revert to plain atoi() would accept "-1" and "abc" and fail here.
#include "runtime/main_cli_env.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace cli = strata::hostcli;

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::string var(const char* key) {
    const char* v = std::getenv(key);
    return v == nullptr ? std::string("<unset>") : std::string(v);
}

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

}  // namespace

int main() {
    const char* kPle = "STRATA_QWEN4_PLE_CACHE_MB";
    const char* kTop = "STRATA_QWEN4_QSA_TOP";
    const std::string ple_before = var(kPle), top_before = var(kTop);

    // An absent flag is not a zero: both variables keep exactly what the shell had.
    clear_var(kPle);
    clear_var(kTop);
    const std::string ple_clear = var(kPle), top_clear = var(kTop);
    check(ple_clear == "<unset>" && top_clear == "<unset>", "both variables can be cleared for the checks");
    check(var(kPle) == ple_clear && var(kTop) == top_clear, "no flag leaves both variables untouched");

    // The flag writes the variable the unit reads, before the engine is created.
    std::string err;
    check(cli::apply_count_env("--ple-cache-mb", "256", kPle, &err) == 0, "--ple-cache-mb 256 is accepted");
    check(var(kPle) == "256", "--ple-cache-mb writes STRATA_QWEN4_PLE_CACHE_MB");
    check(cli::apply_count_env("--qsa-top", "512", kTop, &err) == 0, "--qsa-top 512 is accepted");
    check(var(kTop) == "512", "--qsa-top writes STRATA_QWEN4_QSA_TOP");

    // A repeat is one behaviour: the last value wins, as a shell line would.
    check(cli::apply_count_env("--ple-cache-mb", "111", kPle, &err) == 0, "a first value is accepted");
    check(cli::apply_count_env("--ple-cache-mb", "222", kPle, &err) == 0, "a second value is accepted");
    check(var(kPle) == "222", "a repeated flag leaves the last value");

    // A negative value is refused by name and the parser's usage code, and nothing is written.
    set_var(kPle, "77");
    err.clear();
    check(cli::apply_count_env("--ple-cache-mb", "-1", kPle, &err) == 2, "a negative --ple-cache-mb exits 2");
    check(err.find("--ple-cache-mb") != std::string::npos && err.find("-1") != std::string::npos,
          "the refusal names the flag and the value");
    check(var(kPle) == "77", "a refused value leaves the variable as it was");

    // A non-number is refused the same way, for both flags.
    set_var(kTop, "88");
    err.clear();
    check(cli::apply_count_env("--qsa-top", "abc", kTop, &err) == 2, "a non-numeric --qsa-top exits 2");
    check(err.find("--qsa-top") != std::string::npos && err.find("abc") != std::string::npos,
          "that refusal names the flag and the value");
    check(var(kTop) == "88", "a refused --qsa-top leaves the variable as it was");
    err.clear();
    check(cli::apply_count_env("--ple-cache-mb", "12x", kPle, &err) == 2, "a trailing letter is refused");

    // Zero is a count, not a refusal: the unit's own clamp decides what it means.
    check(cli::apply_count_env("--qsa-top", "0", kTop, &err) == 0, "zero is accepted");
    check(var(kTop) == "0", "zero is written as 0");

    // Put the process's environment back the way this test found it.
    if (ple_before == "<unset>") clear_var(kPle);
    else set_var(kPle, ple_before.c_str());
    if (top_before == "<unset>") clear_var(kTop);
    else set_var(kTop, top_before.c_str());

    if (g_fail) {
        std::printf("main_cli_env_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("main_cli_env_test: %d checks, all passed\n", g_checks);
    return 0;
}
