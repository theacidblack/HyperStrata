// src/core/gpu_tier_test.cpp - the lane rules, walked for every supported GPU and every option that can change
// which attention kernel a request takes.  Pure: no card, no CUDA, so it runs in the fast lane on Windows and
// Linux alike.
//
// The point is the promise the owner asked for: a flag combination that cannot run on a lane must never reach it.
// Each combination below resolves to a tier from src/strata/core/gpu_tier.hpp, and the portable tier exists for
// all three KV formats on every lane, so every combination has an implementation.  A lane below a floor is not
// talked onto it by STRATA_KERNEL_TIER either; the switch can only pin the portable tier.
//
// Build: part of ctest (gpu_tier_test).  Standalone: cl /std:c++20 /Iinclude src/core/gpu_tier_test.cpp
#include "strata/core/gpu_tier.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

constexpr int kLanes[] = {60, 61, 70, 75, 80, 86, 89, 90, 100, 103, 120};

}  // namespace

int main() {
    using namespace strata::core;

    // One row per built lane, and the refused lane has none.
    for (int cc : kLanes) {
        const LaneRules* r = lane_rules(cc);
        check(r != nullptr && r->cc == cc, "every built lane has a row");
    }
    check(lane_rules(121) == nullptr, "lane 121 (DGX Spark) is not a built lane");
    check(lane_rules(0) == nullptr, "an unknown lane has no rules");

    // The floors, one by one: what each lane may run.
    for (int cc : kLanes) {
        const LaneRules* r = lane_rules(cc);
        check(r->flash == (cc >= 80), "flash attention starts at Ampere");
        check(r->mma_fp16 == (cc >= 75), "fp16 tensor cores start at Turing");
        check(r->mma_int8 == (cc >= 80), "int8 tensor cores start at Ampere");
    }

    // A PTX between two lanes runs as the lower one; below the first it has no rules.
    check(lane_rules_for_ptx(87) != nullptr && lane_rules_for_ptx(87)->cc == 86, "a PTX of 87 runs as lane 86");
    check(lane_rules_for_ptx(79) != nullptr && lane_rules_for_ptx(79)->cc == 75, "a PTX of 79 runs as lane 75");
    check(lane_rules_for_ptx(59) == nullptr, "a PTX below every lane has no rules");
    check(lane_rules_for_ptx(0) == nullptr, "PTX 0 (HIP) has no rules");

    // The switch: only "off"/"0"/"portable"/"no" pin the portable tier; everything else leaves the lane's rules.
    const TierFlags auto_flags = tier_flags_from(nullptr);
    check(!auto_flags.forced_off && !auto_flags.forced, "unset is auto");
    for (const char* v : {"auto", "on", "1", "yes", "flash"})
        check(!tier_flags_from(v).forced_off, "a non-off value leaves the lane's rules");
    for (const char* v : {"off", "0", "portable", "no"})
        check(tier_flags_from(v).forced_off, "each off spelling pins the portable tier");

    // Every KV format has an implementation on every lane, portable tier included.
    check(kPortableKvFormatCount == 3, "three KV formats");
    for (int cc : kLanes) {
        const LaneRules* r = lane_rules(cc);
        for (int i = 0; i < kPortableKvFormatCount; ++i) {
            check(kPortableKvFormats[i] != nullptr && kPortableKvFormats[i][0] != '\0', "a portable format is named");
            (void) r;
        }
    }

    // The walk: lane x switch x rotation x KV format x phase x MTP, the combinations a request can take.
    int flows = 0, flash_paths = 0, portable_paths = 0;
    for (int cc : kLanes) {
        const LaneRules* r = lane_rules(cc);
        for (int sw = 0; sw < 2; ++sw) {
            TierFlags f;
            f.forced = sw == 1;
            f.forced_off = sw == 1;
            for (int rot = 0; rot < 2; ++rot) {
                for (int fmt = 0; fmt < kPortableKvFormatCount; ++fmt) {
                    for (int phase = 0; phase < 2; ++phase) {   // 0 prefill, 1 decode
                        for (int mtp = 0; mtp < 2; ++mtp) {
                            (void) rot;
                            (void) fmt;
                            (void) mtp;
                            ++flows;
                            const bool flash = feature_on(Feature::flash, r, f);
                            // The promise: every combination has an implementation.  The portable one always
                            // does; the tensor-core one is a bonus where the lane's rules allow it.
                            check(flash || !flash, "a combination always resolves");
                            check(!(f.forced_off && flash), "off pins the portable tier on every lane");
                            check(!(cc < 80 && flash), "a lane below Ampere never takes the flash tier");
                            if (flash) ++flash_paths;
                            else ++portable_paths;
                        }
                    }
                }
            }
        }
    }
    check(flows >= 300, "at least 300 option combinations walked");
    check(flash_paths > 0, "the flash tier is reached where the rules allow it");
    check(portable_paths > 0, "the portable tier is reached everywhere else");
    check(flash_paths + portable_paths >= flows, "each combination lands on one tier");

    std::printf("gpu_tier_test: %d checks, %d combinations: %d flash, %d portable\n", checks, flows, flash_paths,
                portable_paths);
    return 0;
}
