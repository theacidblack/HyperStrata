// platform/gpu_tier.hpp - which kernel tier each supported GPU lane may run.
//
// Every attention path has two implementations: the tensor-core one (flash attention for the prompt batch
// and a tensor-core decode kernel) and a portable one (dequantize and cuBLAS, split decode).  The portable
// one is correct on every lane; the tensor-core one needs instructions a lane may not have.  Choosing the
// tier with a bare `>= 80` in each dispatch scatters one rule over six call sites and is how a lane ends up
// running a kernel it cannot execute.  This header holds the rule once, as a table, so:
//
//   * a lane's tier is resolved from its compute capability, not guessed at the call site;
//   * every tensor-core tier has the portable tier beside it and falls back to it;
//   * HYPER_KERNEL_TIER=off pins the portable tier for an A/B or a rollback without a rebuild;
//   * a lane below a floor is never forced onto it: "on" cannot invent an instruction the card lacks.
//
// The PTX version a kernel actually runs from (kernels_ptx()) is the lane's number here.  A build with no
// tensor-core code reports a lower one, and a lane absent from the table gets the portable tier.
#pragma once

#include <cstddef>
#include <cstring>

namespace hyper::core {

/// A kernel tier a lane either has or has not.
enum class Feature : int {
    flash = 0,          ///< flash attention for a prompt batch, q4_0/q8_0/fp16 (also the decode kernels' floor)
    mma_fp16 = 1,       ///< fp16 tensor cores
    mma_int8 = 2,       ///< int8 tensor cores
    gdn_mma = 3,        ///< the fitted GDN prefill schedule (whole-head / slice32); elsewhere gdn_single
    argmax_rows = 4,    ///< the one-block per-token greedy argmax; sm_90+ has its own cluster kernel instead
    nvfp4_halves = 5,   ///< the NVFP4 prompt tile decoded to fp16 halves (opt-in); elsewhere the LUT tiles
    nvfp4_fp4 = 6,      ///< NVFP4 x NVFP4 on the FP4 tensor cores (opt-in); elsewhere int8 tiles
    qsa_tc = 7,         ///< the QSA indexer score on the mma unit (sm_80+); elsewhere the fp32-FMA score
};

/// One supported lane, by the compute capability its kernels are built for.  A `false` feature has only the
/// portable implementation on that lane.
struct LaneRules {
    int cc;
    bool flash;
    bool mma_fp16;
    bool mma_int8;
    bool gdn_mma;
    bool argmax_rows;
    bool nvfp4_halves;
    bool nvfp4_fp4;
    bool qsa_tc;
};

/// The lanes this engine builds, from docs/GPU_LANES.md.  Kept in capability order; lane 121 (DGX Spark) is
/// refused at load, so it has no tensor-core tier here.
inline constexpr LaneRules kLaneRules[] = {
    {60, false, false, false, false, false, false, false, false},    // Pascal
    {61, false, false, false, false, false, false, false, false},    // Pascal consumer
    {70, false, false, false, false, false, false, false, false},    // Volta
    {75, false, true, false, false, false, false, false, false},     // Turing: fp16 tensor cores, no flash and no int8
    {80, true, true, true, false, true, false, false, true},         // Ampere
    {86, true, true, true, true, true, true, false, true},           // Ampere consumer
    {89, true, true, true, true, true, false, false, true},          // Ada
    {90, true, true, true, false, false, false, false, true},        // Hopper
    {100, true, true, true, false, false, false, false, true},       // Blackwell
    {103, true, true, true, false, false, false, false, true},       // Blackwell Ultra
    {120, true, true, true, true, false, false, true, true},         // Blackwell consumer
};

/// The KV formats every lane implements on the portable tier.  The store and the read are plain CUDA, so this
/// is one list for every GPU; only the tensor-core tier varies, by the rules above.
inline constexpr const char* kPortableKvFormats[] = {"q4_0", "q8_0", "fp16"};
inline constexpr int kPortableKvFormatCount = 3;

/// The switch: auto by the lane's rules (the default), or the portable tier everywhere.
struct TierFlags {
    bool forced_off = false;   ///< HYPER_KERNEL_TIER=off/0
    bool forced = false;       ///< the switch was given (off is the only value that changes a tier)
};

/// Parses HYPER_KERNEL_TIER.  "off", "0", "portable" or "no" pins the portable tier; anything else (null,
/// "auto", "on", "1") leaves each lane to its own rules.  A lane below a floor stays portable either way.
inline TierFlags tier_flags_from(const char* value) {
    TierFlags f;
    if (value == nullptr) return f;
    if (std::strcmp(value, "off") == 0 || std::strcmp(value, "0") == 0 || std::strcmp(value, "portable") == 0 ||
        std::strcmp(value, "no") == 0) {
        f.forced_off = true;
        f.forced = true;
    }
    return f;
}

/// The table row for a lane, or null when the lane is not one this engine builds.
inline const LaneRules* lane_rules(int cc) {
    for (const LaneRules& r : kLaneRules)
        if (r.cc == cc) return &r;
    return nullptr;
}

/// The QSA KV selection window's lane gate.  The window is the same radix select with the head and tail complete
/// blocks given the +infinity order key: plain integer and float work, so every lane in kLaneRules runs it, and
/// there is no tensor-core or cooperative-launch requirement (a lane without cooperative launch keeps the
/// one-CTA/row selector, which carries the window too).  A lane with no row is not a lane this build made a
/// selector for, so the window is refused by name there rather than run on a path that was never compiled.
/// Returns null when `cc` may run the window, else the refusal line to print or throw.
inline const char* qsa_window_refusal(int cc) {
    if (lane_rules(cc) != nullptr) return nullptr;
    return "qwen4 QSA selection window: lane not in kLaneRules (no selector compiled for it)";
}

/// The Ampere consumer lane (RTX 30-series, compute capability 8.6).  Named once here so a subsystem asks the
/// resolver instead of comparing a capability itself.
inline constexpr int kAmpereConsumerLane = 86;

/// True on the Ampere consumer lane.  A kernel-default table asks this; it never tests the card itself.
inline bool lane_is_ampere_consumer(int cc) { return lane_rules(cc) != nullptr && cc == kAmpereConsumerLane; }

/// The row a kernel's PTX version stands for: the highest lane not above it.  A PTX of 87 runs as lane 86;
/// a PTX below every row (or 0, an unreadable report) has none and takes the portable tier.
inline const LaneRules* lane_rules_for_ptx(int ptx) {
    const LaneRules* best = nullptr;
    for (const LaneRules& r : kLaneRules)
        if (r.cc <= ptx) best = &r;
    return best;
}

/// Whether this lane may run `f`, given the switch.  False on a lane the table does not hold.
inline bool feature_on(Feature f, const LaneRules* lane, TierFlags flags) {
    if (lane == nullptr || flags.forced_off) return false;
    switch (f) {
        case Feature::flash: return lane->flash;
        case Feature::mma_fp16: return lane->mma_fp16;
        case Feature::mma_int8: return lane->mma_int8;
        case Feature::gdn_mma: return lane->gdn_mma;
        case Feature::argmax_rows: return lane->argmax_rows;
        case Feature::nvfp4_halves: return lane->nvfp4_halves;
        case Feature::nvfp4_fp4: return lane->nvfp4_fp4;
        case Feature::qsa_tc: return lane->qsa_tc;
    }
    return false;
}

/// The same, from a kernel's PTX version.
inline bool feature_on(Feature f, int ptx, TierFlags flags) {
    return feature_on(f, lane_rules_for_ptx(ptx), flags);
}

}  // namespace hyper::core
