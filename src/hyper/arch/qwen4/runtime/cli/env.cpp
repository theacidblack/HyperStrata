// src/hyper/arch/qwen4/runtime/cli/env.cpp - the environment twins of the command-line flags.
//
// Each block below is one of main()'s environment reads, moved whole and in the order main() ran
// them: the same variables, the same values, the same repeats.  They run after argv, because a
// flag writes the field an environment variable would and a later write wins.
#include "runtime/cli/cli.hpp"

#include <cstdlib>
#include <string>

namespace hyper::cli {

namespace {

// The run's arms: the block under --batch, the KV head's rotation, and the host KV tier.
void env_engine_arms(Args& a) {
    Options& o = a.o;
    if (const char* v = std::getenv("HYPER_BATCH_MTP"); v && std::string(v) == "1") o.batch_mtp = true;
    // The KV head's Hadamard rotation, also as a flag: =1 turns it on, =0 leaves it off.
    if (const char* v = std::getenv("HYPER_KV_ROTATE"); v && std::string(v) == "1") o.kv_rotate = true;
    // The host KV tier, also as a flag: the tier is off by default (remediation 2026-12-10); HYPER_KV_HOST
    // set to any word but 0/off/no turns it on, HYPER_KV_HOST_MIB > 0 sizes it.
    if (const char* v = std::getenv("HYPER_KV_HOST")) {
        const std::string s = v;
        o.kv_host_mib = (s == "0" || s == "off" || s == "no") ? 0 : 1;
    }
    if (const char* v = std::getenv("HYPER_KV_HOST_MIB")) {
        const int n = std::atoi(v);
        if (n > 0) o.kv_host_mib = n;
    }
    // The host tier serves every KV format the engine runs (q4_0, q8_0, f16): each sizes its own planes.
}

// HYPER_ROUTE_TAIL_SKIP, read over --tail-skip as Hyper's engine reads it.
void env_tail_skip(Args& a) {
    Options& o = a.o;
    // over --tail-skip, as Hyper's engine reads it: =0 turns a model's default off
    if (const char* v = std::getenv("HYPER_ROUTE_TAIL_SKIP")) {
        const std::string s = v;
        if (s == "auto") {
            o.tail_skip_auto = true;
            o.tail_skip = 0;
        } else {
            o.tail_skip_auto = false;
            o.tail_skip = std::atoi(v);
        }
    }
}

// HYPER_CACHE_AFTER_ANSWER=0 is the control arm of the checkpoint at an answer's end.
void env_cache(Args& a) {
    CacheFlags& cache = a.cache;
    // On by default: a checkpoint at an answer's end lets the next turn resume from the answer it just received
    // instead of reading it again, which is 0.6 s for 500 tokens and 2.4 s for 2,000.  It costs one more state in
    // the ring, and after_answer() keeps the ring's count and the host's min-free rule.  HYPER_CACHE_AFTER_ANSWER=0
    // is the control arm.
    cache.after_answer = hyper::cache_after_answer_enabled(std::getenv("HYPER_CACHE_AFTER_ANSWER"));
}

// The expert cache's own knobs, each the env twin of its --expert-* flag.
void env_experts(Args& a) {
    Options& o = a.o;
    // HYPER_EXPERT_POLICY=adaptive: the same switch as --expert-policy, for the lab and for a run config.
    if (const char* v = std::getenv("HYPER_EXPERT_POLICY")) {
        const std::string s = v;
        if (s == "adaptive" || s == "1") o.expert_policy = 1;
        else if (s == "classic" || s == "0") o.expert_policy = 0;
    }
    // HYPER_EXPERT_STAGE_MIB: the staging budget, the same number as --expert-stage-mib, for the lab.
    if (const char* v = std::getenv("HYPER_EXPERT_STAGE_MIB")) o.expert_stage_mib = std::atoi(v);
    // HYPER_EXPERT_ADMIT=v2: the same choice as --expert-admit, for a run config or a same-binary A/B.
    if (const char* v = std::getenv("HYPER_EXPERT_ADMIT")) {
        const std::string s = v;
        if (s == "v2" || s == "2" || s == "adaptive") o.expert_admit = 1;
        else if (s == "v1" || s == "1" || s == "classic") o.expert_admit = 0;
    }
    // The adaptive cache's geometry, each the env twin of its --expert-* flag, so a run config can carry it
    // without a new argv token.  A value of 0 is "leave the policy's default", never a real setting.
    if (const char* v = std::getenv("HYPER_EXPERT_HALF_MIN")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_half_min = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_HALF_MAX")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_half_max = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_HALF_STEP")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_half_step = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_ADAPT_EVERY")) {
        const long long n = std::atoll(v);
        if (n > 0) o.expert_adapt_every = n;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_ADMIT_MARGIN")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_admit_margin = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_MARGIN")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_margin = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_HIT_TARGET")) {
        const float f = (float) std::atof(v);
        if (f > 0.f) o.expert_hit_target = f;
    }
    if (const char* v = std::getenv("HYPER_EXPERT_STAGE_MIN_SHARE")) {
        const int n = std::atoi(v);
        if (n > 0) o.expert_stage_min_share = n;
    }
    // HYPER_EXPERT_CACHE=v2: the second-generation cache counters and code paths.  Unset, or any value but
    // v2 / 2, keeps today's v1.  v2 changes no residency decision in this build.
    if (const char* v = std::getenv("HYPER_EXPERT_CACHE")) {
        const std::string gen = v;
        o.expert_cache = (gen == "v2" || gen == "2") ? 2 : 1;
    }
}

}  // namespace

void apply_env(Args& a) {
    env_engine_arms(a);
    env_tail_skip(a);
    env_cache(a);
    env_experts(a);
}

}  // namespace hyper::cli
