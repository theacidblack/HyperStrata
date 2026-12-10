// src/hyper/arch/qwen4/runtime/engine/graph_split.hpp - where a pass's capture would be cut in two.
//
// Why this exists.  Strata runs TWO graphs per layer, split at the router
// (RAW/ref/strata-src/engine/src/core/session.cpp:333-336): `pre` ends with the doorbell rung, the host
// runs its CPU expert pool on the ids the router published, and `post` combines the experts with this
// layer's weights.  Capturing them together is impossible on that engine because moe_combine needs the
// pool's answer and the pool needs the router: the host work between them cannot live inside a capture.
// This engine captures the whole window pass as ONE graph (runtime/engine/graphs.cpp, the `whole` path)
// and therefore only when every routed expert is resident.  A mixed layer's host seam used to cost the pass
// its capture; HYPER_QWEN4_GRAPH_SPLIT is the cut that gives that capture back, around the seam.
//
// What this file is.  The arm reader and the boundary decision, kept CUDA-free and header-only so a host
// test can read it and the token path pays one cached bool.  HYPER_QWEN4_GRAPH_SPLIT=1 asks for the cut.
// The cut is taken for the mixed lane: plan() returns kTwo for an eager multi-row pass with a mixed layer
// and no option the lane refuses.  moe.cpp's moe_card() is the four-part body the cut names
// (moe_card_plan -> pre -> seam -> post); an all-resident layer, a host-routed layer, a one-row call and
// every refused option keep the single launch, and the arm off keeps it byte for byte.
//
// Next step, in the order the remaining gate demands it.  The line numbers are where the code sat on
// 2026-12-10; the names in backticks are what to search for when a neighbouring change moves them.
//   1. moe.cpp: done.  moe_card_plan() is the class gate and slot row; moe_card_pre() is route_card(), the
//      mixed D2H copy, the `landed` event, gate/up, act, q8_1, down and moe_sum(); moe_card_seam() is the
//      host poll, prefetch, miss compaction and cpu_experts(); moe_card_post() is moe_add().
//      moe_card_eager() is today's body, unchanged, and every refusal calls it.
//   2. graphs.cpp: capture kTwo's two bodies per layer in the mixed lane's card_moe slot, launch pre,
//      run the seam, launch post when it found a miss.  The graph counts learn the new vectors.
//   3. The build gate (section 5 of RAW/ref/qwen4-upstream-2026-12-10/graph-split-c1-design.md) still
//      decides whether the arm defaults on: identity, the capture-legality probe, then the A/B.
#pragma once

#include <cstdlib>
#include <cstring>

namespace hyper::qwen4::graph_split {

// Compiled default: off.  The single capture stays the default until the split has a same-binary A/B.
inline constexpr bool kGraphSplitDefault = false;

// Unset returns the compiled default; 0, off and no disarm; any other word arms it.
inline bool parse_armed(const char* value) {
    if (value == nullptr) return kGraphSplitDefault;
    return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0);
}

// Read once: the first call parses, every later call reads the cached bool.
inline bool armed() {
    static const bool on = parse_armed(std::getenv("HYPER_QWEN4_GRAPH_SPLIT"));
    return on;
}

// What a pass's layers look like at the capture decision, filled by the loop that already asks whether
// each layer can be recorded (graphs.cpp, the `whole` gate).  Stack only: the token path allocates nothing.
struct PassFacts {
    int rows = 0;          // the call's tokens
    int moe_layers = 0;    // MoE layers the pass runs
    int mixed_layers = 0;  // of those, layers on the mixed lane (L.card == 2): part of their experts are the CPU's
    int host_layers = 0;   // of those, layers routed and computed wholly on the host
    // The reasons mixed_options_ok() refuses a recording: a block pass, a split expert lane, and the options the
    // mixed lane would not reproduce.  Asked here so a plan can name the first one instead of claiming a cut the
    // lane would refuse anyway.
    bool block = false;
    bool split = false;
    bool split_stage = false;
    bool dump = false;
    bool cache_bias = false;
};

// Where the capture boundary stands.  kTwo is the real two-graph cut: a pre graph ending at moe_sum(), the host
// seam, and a post graph starting at moe_add().  It is taken only for the mixed lane, only on an eager multi-row
// call, and only when the mixed lane itself would accept a recording.
enum class Cut { kSingle, kTwo };

// The boundary itself, named even when it is not cut, so the code and its test speak of the same place.
struct Plan {
    Cut cut = Cut::kSingle;
    const char* pre_end = "";      // the last enqueue a pre graph captures
    const char* post_start = "";   // the first enqueue a post graph captures
    const char* blocker = "";      // why the cut is not taken, file:line
};

// The decision.  kSingle keeps today's path; kTwo is implemented in moe.cpp's moe_card() through
// moe_card_plan()/pre()/seam()/post(), and graphs.cpp captures the two bodies when this returns kTwo.
inline Plan plan(const PassFacts& f) {
    Plan p;
    p.pre_end = "moe_sum() (moe.cpp): every card launch the mixed lane needs is enqueued before the host reads";
    p.post_start = "moe_add() (moe.cpp): the CPU sum's H2D copy and add";
    if (!armed()) return p;   // the arm off is today's paths exactly, and says nothing
    if (f.rows < 2) {
        // One row is not a window: run() already replays it per layer, and the seam would hide nothing
        // a single-row call does not already overlap.
        p.blocker = "a 1-row call has no seam to hide (graphs.cpp, run()'s window replay gate)";
        return p;
    }
    if (f.host_layers > 0) {
        // The fully host-routed layer is one host body: the router fence (moe.cpp:589-645), the row loop
        // that routes (moe.cpp:765, :799), the CPU experts (:1862) and the sum (:1550) are interleaved,
        // and mixed_options_ok() refuses a recording outright (moe.cpp:374).
        p.blocker = "a host-routed layer is one host body: fence moe.cpp:589-645, row loop moe.cpp:765, "
                    "cpu_experts moe.cpp:1862, and moe.cpp:374 refuses a recording";
        return p;
    }
    if (f.block || f.split || f.split_stage || f.dump || f.cache_bias) {
        // The mixed lane refuses these itself (mixed_options_ok(), moe.cpp): a block of guesses, a split lane
        // that moves host experts to the card, a score dump, a cache bias.  A capture cannot hold host work, so
        // the pass keeps the eager card lane.
        p.blocker = "the mixed lane refuses a recording for this pass (moe.cpp mixed_options_ok(): block, "
                    "split, split_stage, dump or cache_bias)";
        return p;
    }
    if (f.moe_layers == 0) {
        p.blocker = "no MoE layer in the pass: there is no router to cut at";
        return p;
    }
    if (f.mixed_layers == 0) {
        // Every routed expert resident: the pass has no CPU work between the router and the combine, so a
        // second graph would add a launch and hide nothing.  This is the shape run()'s whole-pass gate
        // captures today, and it is the one shape a split cannot help.
        p.blocker = "every routed expert is resident (graphs.cpp, the whole-pass residency gate): no host "
                    "seam, so a second graph would only add a launch";
        return p;
    }
    // The shape this rig runs: at least one layer on the mixed lane, an eager call of two or more rows, and no
    // option the lane refuses.  One pre graph, the seam, one post graph.
    p.cut = Cut::kTwo;
    return p;
}

}  // namespace hyper::qwen4::graph_split
