// tests/engines/qwen4/host/launcher_defaults_test.cpp - the launcher's view of this build.
//
// The lab reads every flag, value and preset from the binary, so --defaults (runtime/cli/defaults.hpp) must carry one
// row for every new Qwen4 speed arm and setting, at the value the code actually runs with, and --help (usage() in
// runtime/cli/main.cpp) must name every environment arm the engine reads.  This test fails when a row is dropped, when
// a row's value stops matching the constant the engine uses, or when usage() loses an arm's name.
//
// Host only: the table is read through launcher_defaults() with a default-constructed Args, and main.cpp is read as
// source.  No card, no model, no subprocess, no environment.
#include "runtime/cli/defaults.hpp"

#include "drafter/guesses.hpp"
#include "drafter/qwen4_mtp.hpp"
#include "runtime/doorbell.hpp"
#include "runtime/engine/experts/cpu_post.hpp"
#include "runtime/engine/experts/vram_hysteresis.hpp"
#include "runtime/engine/keepwarm.hpp"
#include "experts/router_fused.hpp"

#include "../../../lib/check.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>

namespace {

using hyper::cli::Args;
using hyper::cli::launcher_defaults;
using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_text;

std::string shortest(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}

std::string one_place(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f", v);
    return b;
}

std::string on_off(bool on) { return on ? "on" : "off"; }

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    // One Args with no argv: exactly what a run with no flags uses.
    const Args no_flags{};
    int count = 0;
    const hyper::cli::DefaultRow* rows = launcher_defaults(count);

    std::map<std::string, std::string> table;
    for (int i = 0; i < count; ++i) table[rows[i].name] = rows[i].value(no_flags);
    check(count >= 30, "the table carries every row it used to plus the new ones");
    check_eq((long long) table.size(), (long long) count, "every row name is unique");

    const auto value = [&](const char* key) -> std::string {
        const auto it = table.find(key);
        if (it == table.end()) {
            std::fprintf(stderr, "FAIL: --defaults has no row named %s\n", key);
            return {};
        }
        return it->second;
    };

    // The value settings, each against the field or constant the engine runs with.  A literal is checked beside it so
    // the row is pinned to the documented default as well as to the code.
    check_text(value("draft-max"), std::to_string(hyper::cli::kEnvDraftMaxDefault), "draft-max is the arm's default");
    check_text(value("draft-max"), "3", "draft-max is 3");
    check_text(value("mtp-min-p"), shortest((double) no_flags.o.mtp_min_p), "mtp-min-p is Options::mtp_min_p");
    check_text(value("mtp-min-p"), shortest((double) hyper::qwen4::kMtpDraftMinP), "mtp-min-p is the drafter constant");
    check_text(value("mtp-min-p"), "0.05", "mtp-min-p is 0.05");
    check_text(value("mtp-top-p"), shortest((double) no_flags.o.mtp_top_p), "mtp-top-p is Options::mtp_top_p");
    check_text(value("mtp-top-p"), shortest((double) hyper::qwen4::kMtpDraftTopP), "mtp-top-p is the drafter constant");
    check_text(value("mtp-top-p"), "0.95", "mtp-top-p is 0.95");
    check_text(value("mtp-temperature"), shortest((double) no_flags.o.mtp_temperature),
               "mtp-temperature is Options::mtp_temperature");
    check_text(value("mtp-temperature"), shortest((double) hyper::qwen4::kMtpDraftTemp),
               "mtp-temperature is the drafter constant");
    check_text(value("mtp-temperature"), "0.7", "mtp-temperature is 0.7");
    check_text(value("mtp-max-depth"), std::to_string(no_flags.o.mtp_max_depth), "mtp-max-depth is Options::mtp_max_depth");
    check_text(value("mtp-max-depth"), std::to_string(hyper::qwen4::kMtpDraftMaxDepth),
               "mtp-max-depth is the drafter constant");
    check_text(value("mtp-max-depth"), "3", "mtp-max-depth is 3");
    check_text(value("cache-floor-slots"), std::to_string(hyper::qwen4::kExpertCacheFloorSlots),
               "cache-floor-slots is kExpertCacheFloorSlots");
    check_text(value("cache-floor-slots"), "1536", "cache-floor-slots is 1536");
    check_text(value("gear-period-s"), one_place(hyper::spec::kGearPeriodS), "gear-period-s is spec::kGearPeriodS");
    check_text(value("gear-period-s"), "2.0", "gear-period-s is 2.0");

    // The environment arms, against the parse helper that owns the rule where there is one, and against the compiled
    // default where the rule is inline in a .cpp.  Each row's meaning says it is an environment arm.
    check_text(value("doorbell"), on_off(hyper::doorbell::parse_armed(nullptr)), "doorbell is parse_armed's default");
    check_text(value("doorbell"), "on", "doorbell is on by default");
    check_text(value("sel-async"), on_off(hyper::cli::kEnvSelAsyncDefault), "sel-async is its compiled default");
    check_text(value("sel-async"), "on", "sel-async is on by default");
    check_text(value("cpu-post"), on_off(hyper::cpu_post::parse_armed(nullptr)), "cpu-post is parse_armed's default");
    check_text(value("cpu-post"), "on", "cpu-post is on by default");
    check_text(value("cache-decay"), on_off(hyper::cli::kEnvCacheDecayDefault), "cache-decay is its compiled default");
    check_text(value("cache-decay"), "on", "cache-decay is on by default");
    check_text(value("head-subset"), on_off(hyper::qwen4::head_subset_on(nullptr)), "head-subset is head_subset_on's default");
    check_text(value("head-subset"), "on", "head-subset is on by default");
    check_text(value("ple-split"), on_off(hyper::cli::kEnvPleSplitDefault), "ple-split is its compiled default");
    check_text(value("ple-split"), "on", "ple-split is on by default");
    check_text(value("ple-latency"), on_off(hyper::cli::kEnvPleLatencyDefault), "ple-latency is its compiled default");
    check_text(value("ple-latency"), "on", "ple-latency is on by default");
    check_text(value("keepwarm"), on_off(hyper::keepwarm::flag_from_env(nullptr) == hyper::keepwarm::Flag::kOn),
               "keepwarm is flag_from_env's default");
    check_text(value("keepwarm"), "on", "keepwarm is on by default");
    check_text(value("cache-floor"), on_off(hyper::cli::kEnvCacheFloorDefault), "cache-floor is its compiled default");
    check_text(value("cache-floor"), "on", "cache-floor is on by default");
    check_text(value("adapt-window"), on_off(hyper::cli::kEnvAdaptWindowDefault), "adapt-window is its compiled default");
    check_text(value("adapt-window"), "on", "adapt-window is on by default");
    check_text(value("phase-warm"), on_off(hyper::cli::kEnvPhaseWarmDefault), "phase-warm is its compiled default");
    check_text(value("phase-warm"), "on", "phase-warm is on by default");
    check_text(value("kv-async"), on_off(hyper::kv_host::AppendRing::parse_armed(nullptr)), "kv-async is its parse default");
    check_text(value("kv-async"), "on", "kv-async is on by default");
    check_text(value("prefill-stage"), on_off(hyper::cli::kEnvPrefillStageDefault), "prefill-stage is its compiled default");
    check_text(value("prefill-stage"), "on", "prefill-stage is on by default");
    check_text(value("router-fused"), on_off(hyper::router_fused::parse_armed(nullptr)),
               "router-fused is parse_armed's default");
    check_text(value("router-fused"), "off", "router-fused is off by default");
    check_text(value("hc-two-launch"), on_off(hyper::cli::kEnvHcTwoLaunchDefault), "hc-two-launch is its compiled default");
    check_text(value("hc-two-launch"), "on", "hc-two-launch is on by default (env_on, 2026-12-10 speed pass)");
    check_text(value("hc-rpw1"), on_off(hyper::cli::kEnvHcRpw1Default), "hc-rpw1 is its compiled default");
    check_text(value("hc-rpw1"), "on", "hc-rpw1 is on by default (env_on, 2026-12-10 speed pass)");
    check_text(value("multi-block-argmax"), on_off(hyper::cli::kEnvMultiBlockArgmaxDefault),
               "multi-block-argmax is its compiled default");
    check_text(value("multi-block-argmax"), "on", "multi-block-argmax is on by default");
    check_text(value("autotune-experts"), on_off(hyper::cli::kEnvAutotuneExpertsDefault),
               "autotune-experts is its compiled default");
    check_text(value("autotune-experts"), "on", "autotune-experts is on by default (load.cpp: only HYPER_AUTOTUNE_EXPERTS=0 disarms)");
    check_text(value("schedule"), on_off(hyper::cli::kEnvScheduleDefault), "schedule is its compiled default");
    check_text(value("schedule"), "off", "schedule is off by default (load.cpp: only HYPER_SCHEDULE=1 arms)");

    for (int i = 0; i < count; ++i) {
        if (std::string(rows[i].name) == "doorbell" || std::string(rows[i].name) == "adapt-window")
            check(std::string(rows[i].meaning).find("environment arm") != std::string::npos,
                  "an arm row's meaning says it is an environment arm");
    }

    // usage() must name every environment arm: a source check, because the words live in main.cpp and a revert is
    // exactly a lost line there.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    const std::string main_src = read_source(dev / "src" / "hyper" / "arch" / "qwen4" / "runtime" / "cli" / "main.cpp");
    check(!main_src.empty(), "usage source: runtime/cli/main.cpp is readable");
    for (const char* arm : {
             "HYPER_QWEN4_DOORBELL", "HYPER_QWEN4_SEL_ASYNC", "HYPER_QWEN4_CPU_POST", "HYPER_QWEN4_CACHE_DECAY",
             "HYPER_QWEN4_HEAD_SUBSET", "HYPER_QWEN4_PLE_SPLIT", "HYPER_QWEN4_PLE_LATENCY", "HYPER_QWEN4_KEEPWARM",
             "HYPER_QWEN4_CACHE_FLOOR", "HYPER_QWEN4_ADAPT_WINDOW", "HYPER_QWEN4_DRAFT_MAX", "HYPER_PLE_MMAP",
             "HYPER_QWEN4_QSA", "HYPER_QWEN4_PLE", "HYPER_QWEN4_PHASE_WARM", "HYPER_QWEN4_KV_ASYNC",
             "HYPER_QWEN4_PREFILL_STAGE", "HYPER_QWEN4_ROUTER_FUSED", "HYPER_QWEN4_HC_TWO_LAUNCH",
             "HYPER_QWEN4_HC_RPW1", "HYPER_MULTI_BLOCK_ARGMAX", "HYPER_AUTOTUNE_EXPERTS", "HYPER_SCHEDULE",
         })
        check_has(main_src, arm, "usage() names an environment arm the engine reads");

    // The four documented draft flags must still carry their compiled defaults in the help text.
    check_has(main_src, "--mtp-min-p", "usage() documents --mtp-min-p");
    check_has(main_src, "--mtp-top-p", "usage() documents --mtp-top-p");
    check_has(main_src, "--mtp-temperature", "usage() documents --mtp-temperature");
    check_has(main_src, "--mtp-max-depth", "usage() documents --mtp-max-depth");

    // The concurrency cap is 8 answers, which is --batch 0..7 extra sequences.  --concurrency N becomes
    // batch N-1, so the refusal must reject batch 8 (a ninth answer) or --concurrency 9 slips through and
    // the KV slab silently clamps to 8 while the run holds 9 sequences.
    check_has(main_src, "o.batch > 7", "the --batch/--concurrency refusal caps a run at 8 answers (batch 0..7)");
    check(main_src.find("o.batch > 8") == std::string::npos,
          "the refusal no longer admits a ninth answer (the old batch > 8 off-by-one)");
    check_has(main_src, "0 to 7 extra sequences", "the refusal's words name the 0..7 batch range");

    return hyper::test::report("launcher_defaults_test");
}
