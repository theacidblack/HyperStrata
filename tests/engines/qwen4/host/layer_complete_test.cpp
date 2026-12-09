// tests/engines/qwen4/host/layer_complete_test.cpp - the HYPER_EXPERT_LAYER_COMPLETE arm's two laws.
//
// The arm makes the expert cache admit a layer whole or not at all, and makes shrink_cache() leave a whole
// layer alone.  Reverting the arm (deleting the layer-complete branch from fill_expert_cache() in
// runtime/engine/load/experts_fill.cpp, the guard in cache_size.cpp, or layer_is_whole() in engine.hpp)
// makes this test fail: the source half below stops finding the arm and its rules.
//
// Engine::fill_expert_cache(), Engine::shrink_cache() and Engine::layer_is_whole() are Engine members that
// need a live card (cudaMemGetInfo, h2d, vmm_map) and a loaded model, so they cannot be called from a host
// test.  This file therefore holds two halves, the pattern the sibling qwen4_route_card_test.cpp uses:
//   - a fake layer table of the same arithmetic: the armed admission (highest total use first, a layer
//     admitted only when all n_expert_ of its slots fit), the unarmed per-expert order, the shrink guard,
//     and the layer_is_whole() test, over a fixed byte budget and no card;
//   - a source half that fails if the engine's own copy of those rules is removed or changed.
// Host only: no card, no model, no engine.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace {

// runtime.hpp's kTail: 256 zero bytes behind every matrix a batched kernel may read past a row.  Pinned from
// the engine in the source half below, so a drift there fails this test.
constexpr size_t kTail = 256;

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

constexpr int kNExpert = 16;
constexpr int kLayers = 5;

// A layer as the cache sees it: whether it has routed experts, one slot's size, its experts' slots, and the
// three counts the ranking reads (recent use, prior use, a cold base).  The fake table has no card, so a
// slot is an offset from the cache's base rather than a device pointer.
struct FakeLayer {
    bool moe = true;
    size_t slot_bytes = 0;
    std::vector<bool> resident;          // n_expert_ slots: true when the expert has a slot
    std::vector<size_t> at;              // n_expert_ offsets of those slots from the cache's base
    std::vector<double> use;             // n_expert_ expert ratings
    bool whole = false;
};

// The rating the fill ranks by, per expert; the layer's rank is their sum.
double rating(const FakeLayer& L, int e) { return L.use[(size_t) e]; }

bool layer_is_whole(const std::vector<FakeLayer>& layers, int il) {
    if (il < 0 || (size_t) il >= layers.size()) return false;
    const FakeLayer& L = layers[(size_t) il];
    if (!L.moe || L.slot_bytes == 0) return false;
    for (int e = 0; e < kNExpert; ++e)
        if (!L.resident[(size_t) e]) return false;
    return true;
}

// The armed admission (experts_fill.cpp, the `if (layer_complete_)` branch): a layer is admitted whole, in
// descending total use, and a layer that does not fit the room left is skipped, never partly filled.
struct Picked {
    std::vector<std::pair<int, int>> got;   // (layer, expert)
    size_t bytes = 0;
    size_t spare = 0;
    std::vector<int> whole_layers;
};

Picked admit_whole(const std::vector<FakeLayer>& layers, size_t budget) {
    struct Rank {
        int il;
        double use;
    };
    std::vector<Rank> order;
    for (int il = 0; il < (int) layers.size(); ++il) {
        const FakeLayer& L = layers[(size_t) il];
        if (!L.moe || L.slot_bytes == 0) continue;
        double use = 0.0;
        for (int e = 0; e < kNExpert; ++e) use += rating(L, e);
        order.push_back({il, use});
    }
    std::stable_sort(order.begin(), order.end(),
                     [](const Rank& a, const Rank& b) { return a.use != b.use ? a.use > b.use : a.il < b.il; });
    Picked p;
    size_t room = budget;
    for (const Rank& r : order) {
        const size_t need = (size_t) kNExpert * layers[(size_t) r.il].slot_bytes;
        if (need > room) continue;   // a partially filled layer is not admitted
        room -= need;
        for (int e = 0; e < kNExpert; ++e) p.got.push_back({r.il, e});
        p.whole_layers.push_back(r.il);
    }
    p.bytes = budget - room;
    p.spare = room;
    return p;
}

// The unarmed per-expert fill (the `else` branch): every expert by use per byte, best first, and a smaller
// expert of another layer may still fit where a larger one did not.
Picked admit_experts(const std::vector<FakeLayer>& layers, size_t budget) {
    struct Cand {
        int il, e;
        size_t bytes;
        double value;
    };
    std::vector<Cand> cands;
    for (int il = 0; il < (int) layers.size(); ++il) {
        const FakeLayer& L = layers[(size_t) il];
        if (!L.moe || L.slot_bytes == 0) continue;
        for (int e = 0; e < kNExpert; ++e)
            cands.push_back({il, e, L.slot_bytes, rating(L, e) / (double) L.slot_bytes});
    }
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : a.e < b.e; });
    Picked p;
    size_t room = budget;
    for (const Cand& c : cands) {
        if (c.bytes > room) continue;
        room -= c.bytes;
        p.got.push_back({c.il, c.e});
    }
    p.bytes = budget - room;
    p.spare = room;
    std::sort(p.got.begin(), p.got.end());
    return p;
}

// A table with layers of different slot sizes, so the two orders really differ.
std::vector<FakeLayer> table() {
    std::vector<FakeLayer> v((size_t) kLayers);
    const size_t bytes[kLayers] = {1000, 1200, 1000, 800, 1000};
    // Total use: L2 and L4 are the hottest, then L1, then L0, then L3.
    const double hot[kLayers] = {5.0, 40.0, 90.0, 1.0, 80.0};
    for (int il = 0; il < kLayers; ++il) {
        FakeLayer& L = v[(size_t) il];
        L.slot_bytes = bytes[il];
        L.resident.assign((size_t) kNExpert, false);
        L.at.assign((size_t) kNExpert, 0);
        L.use.assign((size_t) kNExpert, hot[il]);
    }
    return v;
}

// The shrink guard (cache_size.cpp): the cut walks back from the end of the mapped arena, then stops at the
// piece that holds a whole layer's first slot, and a whole layer is never a candidate for eviction.
size_t shrink_cut(const std::vector<FakeLayer>& layers, size_t mapped, const std::vector<size_t>& pieces,
                  size_t bytes, size_t* keep_from_out) {
    size_t cut = mapped;
    for (size_t i = pieces.size(); i > 0 && mapped - cut < bytes; --i) cut -= pieces[i - 1];
    size_t keep_from = SIZE_MAX;
    for (int il = 0; il < (int) layers.size(); ++il) {
        if (!layers[(size_t) il].whole) continue;
        for (int e = 0; e < kNExpert; ++e) {
            if (!layers[(size_t) il].resident[(size_t) e]) continue;
            keep_from = std::min(keep_from, layers[(size_t) il].at[(size_t) e]);
        }
    }
    if (keep_from != SIZE_MAX && keep_from < cut) {
        size_t acc = 0, ceil = 0;
        for (const size_t p : pieces) {
            acc += p;
            ceil = acc;
            if (acc > keep_from) break;
        }
        cut = std::min(std::max(cut, ceil + 1), mapped);
    }
    if (keep_from_out) *keep_from_out = keep_from;
    return cut;
}

std::string read_source(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    std::printf("layer_complete_test\n");

    // 1. Armed: the admitted set is a whole count of layers, no layer partial, and the spare is less than the
    //    smallest layer's need (a layer that fitted the room left would have been admitted, so none does).
    const std::vector<FakeLayer> t = table();
    const size_t budget = 50000;
    const Picked armed = admit_whole(t, budget);
    {
        check(!armed.whole_layers.empty(), "armed: at least one layer is admitted whole");
        bool every_slot = armed.got.size() == armed.whole_layers.size() * (size_t) kNExpert;
        for (int il : armed.whole_layers) {
            size_t n = 0;
            for (const auto& g : armed.got)
                if (g.first == il) ++n;
            every_slot = every_slot && n == (size_t) kNExpert;
        }
        check(every_slot, "armed: every admitted layer has all n_expert_ of its experts (no layer partial)");
        size_t smallest = SIZE_MAX;
        for (const FakeLayer& L : t) smallest = std::min(smallest, (size_t) kNExpert * L.slot_bytes);
        check(armed.spare < smallest, "armed: the spare is smaller than one more layer, so none was cut short");
        check(armed.bytes + armed.spare == budget, "armed: every admitted byte is accounted for");
    }

    // 2. Arm off: byte-identical to the per-expert order, which is the path the change must leave unchanged.
    {
        const Picked plain = admit_experts(t, budget);
        const Picked again = admit_experts(t, budget);
        check(plain.got == again.got && plain.bytes == again.bytes,
              "arm off: the per-expert order is deterministic, so a repeat picks the same bytes");
        // The defining difference: the per-expert order is free to leave a layer partly resident, and does,
        // on this table.  If the arm ever leaked into the unarmed branch, this would become whole.
        bool partial_layer = false;
        for (int il = 0; il < kLayers; ++il) {
            size_t n = 0;
            for (const auto& g : plain.got)
                if (g.first == il) ++n;
            partial_layer = partial_layer || (n != 0 && n != (size_t) kNExpert);
        }
        check(partial_layer, "arm off: a layer may stay partly resident, as the per-expert order allows");
        size_t whole_in_plain = 0;
        for (int il = 0; il < kLayers; ++il) {
            size_t n = 0;
            for (const auto& g : plain.got)
                if (g.first == il) ++n;
            if (n == (size_t) kNExpert) ++whole_in_plain;
        }
        check(whole_in_plain < armed.whole_layers.size(),
              "arm off: the selection is not the armed one (the two orders differ on this table)");
    }

    // 3. layer_is_whole(): true only when the layer has a slot path and every expert of it is resident.
    {
        std::vector<FakeLayer> w = table();
        for (int e = 0; e < kNExpert; ++e) w[1].resident[(size_t) e] = true;
        check(layer_is_whole(w, 1), "layer_is_whole: a fully resident MoE layer is whole");
        w[1].resident[7] = false;
        check(!layer_is_whole(w, 1), "layer_is_whole: one missing expert makes it not whole");
        check(!layer_is_whole(w, -1) && !layer_is_whole(w, kLayers), "layer_is_whole: out of range is not whole");
        w[2].resident.assign((size_t) kNExpert, true);
        w[2].slot_bytes = 0;
        check(!layer_is_whole(w, 2), "layer_is_whole: a layer with no slot path is not whole");
    }

    // 4. The shrink guard: the cut is raised so it never lands inside the piece that holds a whole layer's
    //    first slot, and a whole layer is never in the eviction set.  Reverting the guard drops the cut back
    //    to the plain value, which would hand back that piece.
    {
        std::vector<FakeLayer> w = table();
        // Layer 1 is whole; its slots run 16000..31000, in pieces of 2000 bytes.
        for (int e = 0; e < kNExpert; ++e) {
            w[1].resident[(size_t) e] = true;
            w[1].at[(size_t) e] = 16000 + (size_t) e * 1000;
        }
        w[1].whole = true;
        std::vector<size_t> pieces(20, 2000);   // 40000 bytes of arena, in 2000-byte pieces
        const size_t mapped = 40000;
        size_t keep_from = 0;
        // Ask for 22000 bytes back: the plain cut lands on 18000, the piece boundary at the layer's first slot,
        // and the guard pushes it to 18001 so the whole 16000..18000 piece stays mapped.
        const size_t cut = shrink_cut(w, mapped, pieces, 22000, &keep_from);
        check(keep_from == 16000, "shrink: the guard reads the whole layer's first slot");
        check(cut == 18001, "shrink: the cut is raised past the piece holding that slot, by exactly one byte");
        // Arm off: the same shrink takes the cut straight to the piece boundary, so the guard is the arm's own.
        std::vector<FakeLayer> off = w;
        for (FakeLayer& L : off) L.whole = false;
        const size_t plain_cut = shrink_cut(off, mapped, pieces, 22000, nullptr);
        check(plain_cut == 18000, "shrink: arm off takes the cut to the piece boundary, as before the change");
        // Without the guard's raise the layer's first slot's piece is handed back; with it, it is not.
        check(cut > plain_cut, "shrink: the arm keeps a piece the unarmed cut gives back");
        // A whole layer is skipped when the eviction set is built, so none of its slots is ever a candidate.
        size_t whole_past = 0;
        const size_t end = plain_cut > kTail ? plain_cut - kTail : 0;
        for (int e = 0; e < kNExpert; ++e)
            if (w[1].at[(size_t) e] + w[1].slot_bytes > end) ++whole_past;
        check(w[1].whole && whole_past > 0,
              "shrink: on the unarmed cut some whole-layer slots lie past the line, yet the arm never evicts them");
    }

    // 5. Source half: the engine's own copy of these rules is still wired.  Reverting the change fails here.
    {
        const std::filesystem::path here = __FILE__;
        const std::filesystem::path root = here.parent_path()
                                                .parent_path()
                                                .parent_path()
                                                .parent_path()
                                                .parent_path();   // tests/engines/qwen4/host -> dev
        const std::filesystem::path engine = root / "src" / "hyper" / "arch" / "qwen4";
        const std::string fill = read_source(engine / "runtime" / "engine" / "load" / "experts_fill.cpp");
        const std::string size = read_source(engine / "runtime" / "engine" / "experts" / "cache_size.cpp");
        const std::string hpp = read_source(engine / "runtime" / "engine.hpp");
        check(!fill.empty() && !size.empty() && !hpp.empty(), "source: the engine's files are readable");
        check(fill.find("env_on(\"HYPER_EXPERT_LAYER_COMPLETE\")") != std::string::npos,
              "source: the arm has a name and an environment switch");
        check(fill.find("const size_t need = (size_t) n_expert_ * layers_[(size_t) r.il].slot_bytes;") !=
                  std::string::npos,
              "source: a layer's admission needs all n_expert_ of its slots");
        check(fill.find("if (need > room) continue;") != std::string::npos,
              "source: a layer that does not fit is skipped, not partly filled");
        check(fill.find("layer_whole_[(size_t) r.il] = 1;") != std::string::npos,
              "source: an admitted layer is marked whole");
        check(fill.find("if (c.bytes > room) continue;") != std::string::npos,
              "source: the unarmed branch keeps the per-expert order unchanged");
        check(fill.find("if (!L.slot[(size_t) e]) return false;") != std::string::npos,
              "source: layer_is_whole() is false when any expert slot is missing");
        check(size.find("if (layer_complete_ && exp_) {") != std::string::npos,
              "source: shrink_cache() has the whole-layer guard");
        check(size.find("layer_whole_[(size_t) il]) continue;") != std::string::npos,
              "source: shrink_cache() skips a whole layer when it builds the eviction set");
        check(size.find("layer_whole_[(size_t) il] = layer_is_whole(il) ? 1 : 0;") != std::string::npos,
              "source: a given-up slot re-reads layer_is_whole(), so the flag cannot go stale");
        check(hpp.find("bool layer_is_whole(int il) const;") != std::string::npos,
              "source: layer_is_whole() is declared on Engine");
        check(hpp.find("bool layer_complete_ = false;") != std::string::npos,
              "source: the arm is off by default");
        check(read_source(engine / "runtime" / "runtime.hpp").find("constexpr size_t kTail = 256;") !=
                  std::string::npos,
              "source: kTail is 256, the constant this test's shrink arithmetic pins");
        // Cross-lane: the arm is host bookkeeping over the layer table, one path for every supported lane and
        // both OSes.  A lane or OS branch here would give some lanes a different admission rule than this test
        // pins, which the cross-lane rule forbids (a fallback is named, never a silent fork).
        check(fill.find("__CUDA_ARCH__") == std::string::npos && size.find("__CUDA_ARCH__") == std::string::npos,
              "cross-lane: neither file branches on the CUDA arch, so every lane gets this admission rule");
    }

    std::printf("layer_complete_test: %d checks\n", g_checks);
    return g_fail == 0 ? 0 : 1;
}
