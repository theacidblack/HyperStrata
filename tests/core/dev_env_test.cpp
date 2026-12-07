// tests/core/dev_env_test.cpp - the startup storybook (HYPER_DEV_LOG's DEV_ENV header).
//
// A user sends this file and two questions follow: which machine, which model, which arms.  So the
// shape is a promise: one key=value line per fact in a fixed order, no value that can carry a
// space, and "unknown" rather than a blank or a garbage number when a read failed.  The gate is
// the developer log's own switch, so an unset or =0 variable produces nothing.
#include "runtime/dev_env.hpp"

#include "../lib/check.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_text;
using hyper::test::report;

void set_var(const char* key, const char* value) {
#if defined(_WIN32)
    _putenv_s(key, value);
#else
    setenv(key, value, 1);
#endif
}

void clear_var(const char* key) {
#if defined(_WIN32)
    _putenv_s(key, "");
#else
    unsetenv(key);
#endif
}

std::string key_of(const std::string& line) {
    const std::string pre = "DEV_ENV ";
    if (line.compare(0, pre.size(), pre) != 0) return std::string();
    const size_t eq = line.find('=', pre.size());
    return eq == std::string::npos ? std::string() : line.substr(pre.size(), eq - pre.size());
}

hyper::DevEnv fixture() {
    hyper::DevEnv e;
    e.os = "TestOS";
    e.os_version = "1.2.3";
    e.os_build = "456";
    e.arch = "x86_64";
    e.cpu = "A Test CPU 3000";
    e.cores = 8;
    e.threads = 16;
    e.ram_total_mib = 32768;
    e.ram_avail_mib = 20000;
    e.pagefile_mib = 40000;
    e.gpu = "A Test GPU";
    e.gpu_count = 1;
    e.cc = "8.6";
    e.vram_total_mib = 8192;
    e.vram_free_mib = 4096;
    e.driver = "12.4";
    e.cuda_runtime = "12.8";
    e.cublas = "120804";
    e.build_date = "Dec_6_2026";
    e.build_time = "10:11:12";
    e.compiler = "msvc_1938";
    e.sm = "86";
    e.model_file = "C:\\models\\a b.gguf";
    e.model_bytes = 123456789;
    e.model_arch = "qwen4exp";
    e.model_quant = "Q4_K_M";
    e.n_layer = 40;
    e.n_expert = 256;
    e.n_ctx_train = 1048576;
    e.shards = 3;
    e.ctx = 131072;
    e.kv = "q4_0";
    e.kv_rot = 1;
    e.idx_kv = "q8_0";
    e.mtp_depth = 3;
    e.window = 8;
    e.batch = 1024;
    e.tail_skip = 2;
    e.engine_threads = 12;
    e.expert_policy = "adaptive";
    e.expert_stage_mib = 512;
    e.expert_adapt_every = 64;
    e.expert_hit_target = 72.5;
    e.expert_swaps = 32;
    e.conversation_cache_mib = 2560;
    e.vram_reserve_mib = 384;
    e.expert_cache_experts = 480;
    e.expert_cache_gib = 3.25;
    e.env = {{"HYPER_EXPERT_CACHE", "2"}, {"HYPER_QWEN4_IDX_KV", "q8_0"}};
    e.notes = {"a note with spaces"};
    return e;
}

const char* const kKeys[] = {
    "os", "os_version", "os_build", "arch",
    "cpu", "cores", "threads", "ram_total_mib", "ram_avail_mib", "pagefile_mib",
    "gpu", "gpu_count", "cc", "vram_total_mib", "vram_free_mib", "driver", "cuda_runtime", "cublas",
    "build_date", "build_time", "compiler", "sm",
    "model_file", "model_bytes", "model_arch", "model_quant", "n_layer", "n_expert", "n_ctx_train", "shards",
    "ctx", "kv", "kv_rot", "idx_kv", "mtp_depth", "window", "batch", "tail_skip", "engine_threads",
    "expert_policy", "expert_stage_mib", "expert_adapt_every", "expert_hit_target", "expert_swaps",
    "conversation_cache_mib", "vram_reserve_mib",
};

void test_shape() {
    const hyper::DevEnv e = fixture();
    const std::vector<std::string> lines = hyper::dev_env_lines(e);

    // The fixed key order, before the environment and the notes.
    size_t i = 0;
    for (; i < sizeof kKeys / sizeof kKeys[0]; ++i) {
        if (i >= lines.size()) {
            check(false, "the header is shorter than its key list");
            break;
        }
        check_text(key_of(lines[i]), kKeys[i], "a fact keeps its place in the key order");
    }
    if (i == sizeof kKeys / sizeof kKeys[0] && i + 4 <= lines.size()) {
        check_text(key_of(lines[i]), "env_HYPER_EXPERT_CACHE", "the first environment line follows the config");
        check_text(key_of(lines[i + 1]), "env_HYPER_QWEN4_IDX_KV", "the second environment line follows");
        check_text(key_of(lines[i + 2]), "expert_cache_experts", "the cache count follows the environment");
        check_text(key_of(lines[i + 3]), "expert_cache_gib", "the cache size is last");
    }

    // Values, including a path with spaces folded and a fixed rounding.
    const std::string text = hyper::dev_env_header(e);
    check_has(text, "DEV_ENV os=TestOS", "the OS value is kept");
    check_has(text, "DEV_ENV cpu=A_Test_CPU_3000", "a brand with spaces is folded");
    check_has(text, "DEV_ENV model_file=C:\\models\\a_b.gguf", "a path with a space is folded");
    check_has(text, "DEV_ENV ctx=131072", "the context is a number");
    check_has(text, "DEV_ENV kv=q4_0", "the KV format is a name");
    check_has(text, "DEV_ENV expert_hit_target=72.5", "a hit target keeps one decimal");
    check_has(text, "DEV_ENV expert_cache_gib=3.25", "the cache keeps two decimals");
    check_has(text, "DEV_ENV env_HYPER_EXPERT_CACHE=2", "an environment value is printed");

    // One pair a token: no empty key, no double space, printable ASCII, one DEV_NOTE at the end.
    for (const std::string& line : lines) {
        check(!line.empty(), "no empty line");
        check(line.find("  ") == std::string::npos, "no double space");
        if (line.compare(0, 8, "DEV_ENV ") == 0) {
            const std::string key = key_of(line);
            check(!key.empty(), "no empty key");
            check(line.find("= ") == std::string::npos && line.find(" =") == std::string::npos,
                  "no space around a value");
        } else {
            check(line.compare(0, 9, "DEV_NOTE ") == 0, "a non-fact line is a DEV_NOTE");
        }
        for (char c : line) check((unsigned char) c >= 0x20 && (unsigned char) c <= 0x7e, "the header is printable ASCII");
    }
    check_has(lines.back(), "DEV_NOTE a_note_with_spaces", "a note is folded and printed last");
}

void test_unknown() {
    // A machine with no card: the gather's CUDA half is not compiled into this test target, so the
    // same "unknown" shape a failed call gives is what we see.
    hyper::DevEnvInputs in;
    in.model_file = "m.gguf";
    in.model_arch = "qwen4exp";
    in.kv = "q4_0";
    in.expert_policy = "classic";
    const std::string text = hyper::dev_env_header(hyper::dev_env_gather(in));
    check_has(text, "DEV_ENV gpu=unknown", "a missing card prints unknown, not garbage");
    check_has(text, "DEV_ENV cc=unknown", "a missing capability prints unknown");
    check_has(text, "DEV_ENV driver=unknown", "a failed driver call prints unknown");
    check_has(text, "DEV_ENV cuda_runtime=unknown", "a failed runtime call prints unknown");
    check_has(text, "DEV_ENV cublas=unknown", "a failed cuBLAS call prints unknown");
    check_has(text, "DEV_ENV model_quant=unknown", "a file without a quant prints unknown");
    check_has(text, "DEV_NOTE no_CUDA_device_was_enumerated", "the missing card is named");

    hyper::DevEnv empty;
    const std::string blank = hyper::dev_env_header(empty);
    check_has(blank, "DEV_ENV os=unknown", "an unread OS prints unknown");
    check_has(blank, "DEV_ENV cores=unknown", "an unread core count prints unknown");
}

// The collected set is a faithful view of the process environment: HYPER_* only, sorted by
// name, every value equal to what getenv() reports.  On Windows the collector reads the process
// block, which a test cannot change after start (GetEnvironmentStrings ignores _putenv_s and
// SetEnvironmentVariable alike here), so the set is exercised where the block is mutable.  The
// skip prints its reason.
void test_env_sorted() {
#if defined(_WIN32)
    std::printf("  skip  the Windows process block cannot be changed after start; this check runs on Linux\n");
#else
    set_var("HYPER_DEV_ENV_TEST_B", "two");
    set_var("HYPER_DEV_ENV_TEST_A", "one");
    const std::vector<std::pair<std::string, std::string>> vars = hyper::dev_env_hyper_vars();
    std::string last;
    int seen = 0;
    for (const auto& [name, value] : vars) {
        check(name.compare(0, 7, "HYPER_") == 0, "only HYPER_* variables are collected");
        check(last.empty() || last < name, "the variables are sorted by name");
        last = name;
        const char* live = std::getenv(name.c_str());
        check(live != nullptr && value == live, "a collected value equals the process value");
        ++seen;
    }
    check(seen >= 2, "both variables that were set are collected");
    clear_var("HYPER_DEV_ENV_TEST_A");
    clear_var("HYPER_DEV_ENV_TEST_B");
#endif
    // The formatter prints them in the order it was given, with a space folded.
    hyper::DevEnv e;
    e.env = {{"HYPER_DEV_ENV_TEST_A", "has a space"}};
    check_has(hyper::dev_env_header(e), "DEV_ENV env_HYPER_DEV_ENV_TEST_A=has_a_space",
              "a collected value with a space is folded");

    clear_var("HYPER_DEV_ENV_TEST_A");
    clear_var("HYPER_DEV_ENV_TEST_B");
}

void test_gate() {
    const char* key = "HYPER_DEV_LOG";
    const char* before = std::getenv(key);
    const std::string saved = before == nullptr ? std::string() : std::string(before);

    clear_var(key);
    check(!hyper::dev_env_enabled(), "unset is off");
    set_var(key, "0");
    check(!hyper::dev_env_enabled(), "0 is off");
    set_var(key, "false");
    check(!hyper::dev_env_enabled(), "false is off");
    set_var(key, "1");
    check(hyper::dev_env_enabled(), "1 is on");
    set_var(key, "on");
    check(hyper::dev_env_enabled(), "on is on");
    set_var(key, "TRUE");
    check(hyper::dev_env_enabled(), "TRUE is on");

    if (before == nullptr) clear_var(key);
    else set_var(key, saved.c_str());
}

}  // namespace

int main() {
    test_shape();
    test_unknown();
    test_env_sorted();
    test_gate();
    return report("dev_env");
}
