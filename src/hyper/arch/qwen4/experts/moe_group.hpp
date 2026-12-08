// src/hyper/arch/qwen4/experts/moe_group.hpp - the prompt MoE group and tile-class rule.
//
// WHY THIS FILE EXISTS.  A prompt call applies each routed expert once over all its rows, and the
// rows of several experts go to one MMQ launch a group.  A launch's tile is as wide as the widest
// expert in the group, and every expert in the launch computes whole tiles, so a group whose widest
// expert is far above its median pads every narrower expert's rows up to the tile.  That padding is
// a launch-shape cost, not a model cost, so the rules that decide a group and a tile class live
// here, out of runtime/engine.cpp, where a host test can hold them: no expert in two groups, every
// expert's rows are its count, and a class never holds an expert wider than its threshold.
//
// The functions are pure: they read counts and lists and write only the plan.
#pragma once

#include <cstdint>
#include <vector>

namespace hyper {
namespace qwen4 {

// The tile-width classes a prompt call's experts go by.  The last class is "wider than the last
// threshold".  An MMQ tile steps by 8, so a class narrower than 8 only adds launches; the first
// threshold is 32, the same for the cached experts and for the staged experts the default arms.
constexpr int kGroupTile[] = {32, 128};
constexpr int kGroupClasses = (int) (sizeof(kGroupTile) / sizeof(kGroupTile[0])) + 1;

// The class a row count falls in: 0 up to the first threshold, then each next, and the last class
// for everything wider.
inline int group_class(int rows) {
    int c = 0;
    while (c < kGroupClasses - 1 && rows > kGroupTile[c]) ++c;
    return c;
}

// A staged round's class from its own ascending thresholds (HYPER_STAGED_TILE_KINDS).  No threshold
// is one class.  `n` is the number of thresholds; the result is in [0, n].
inline int staged_class(const int* thresholds, int n, int rows) {
    int t = 0;
    while (t < n && rows > thresholds[t]) ++t;
    return t;
}

// The staged experts' thresholds by default: the cached path's classes where a split by group is
// bit-identical, one class (the arm's off state) where the card's MMQ is stream-k.  `split_exact`
// is Mmq::split_exact() over the layer's types: true only when llama.cpp sums a row's partial
// products in one order however the launch splits the rows.  On a stream-k card the split reorders
// a row's sums, so the default stays one class and HYPER_STAGED_TILE_KINDS is the measured opt-in.
// The bound: a class's launch is as wide as its widest expert (at most its threshold), so a class
// of the default set pads an expert by at most 31, 127, or its own width in the last class, against
// the whole round's widest without them.
inline std::vector<int> staged_tiles_default(bool split_exact) {
    if (!split_exact) return {};
    return std::vector<int>(kGroupTile, kGroupTile + kGroupClasses - 1);
}

// One chunk's group list.  Cached experts that have rows come first, class after class and, in a
// class, in the order of their slots (chan); then the experts copied ahead (ahead); then the rest
// that have rows and are neither ahead nor on the CPU.  `slot[e]` is the expert's cache slot or
// null; `sent[e]` marks the ahead set; `on_cpu[e]` marks the CPU's share.  `n_cached` is set to the
// cached experts' count, the first `n_cached` groups.  An expert with rows appears exactly once: in
// its class if cached, else in ahead, else in the tail, so no expert's rows are split by a group.
inline void build_groups(std::vector<int32_t>& group, int& n_cached, int n_expert, const int* count,
                         const int32_t* chan, int n_chan, const int32_t* ahead, int n_ahead,
                         const uint8_t* sent, const uint8_t* on_cpu, uint8_t* const* slot) {
    group.clear();
    for (int c = 0; c < kGroupClasses; ++c)
        for (int j = 0; j < n_chan; ++j) {
            const int e = chan[j];
            if (count[e] > 0 && group_class(count[e]) == c) group.push_back(e);
        }
    n_cached = (int) group.size();
    // The ahead set is a card set too: an expert the CPU serves cannot be in it, or its rows would be
    // applied on the card and on the host for the same call.
    for (int j = 0; j < n_ahead; ++j)
        if (!on_cpu[ahead[j]]) group.push_back(ahead[j]);
    for (int e = 0; e < n_expert; ++e)
        if (count[e] > 0 && slot[e] == nullptr && !sent[e] && !on_cpu[e]) group.push_back(e);
}

// The rows of groups [from, to) laid out back to back from `at`: each group's first row is where
// the last one ended, so an expert's rows are its count and no row is counted twice.  `first[e]`
// and `bounds[g]` receive the plan; the returned value is the row after the last group.  The caller
// writes bounds[to] and any round table it needs.
inline int assign_group_rows(const int32_t* group, int from, int to, const int* count, int32_t* bounds,
                             int32_t* first, int at) {
    for (int g = from; g < to; ++g) {
        bounds[g] = at;
        first[group[g]] = at;
        at += count[group[g]];
    }
    return at;
}

}  // namespace qwen4
}  // namespace hyper
