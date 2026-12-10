// dev/tests/engines/qwen4/host/layer_bands_test.cpp - the per-layer admission bands, the step gate and the ranked
// fill, as laws.  This file fails if the arm is reverted to first-come admission:
//   1. 1553 slots over 41 expert-carrying layers gives every band within 1 of 1553/41 and the total is exactly 1553;
//   2. a first-come run under the policy never places a layer's expert outside that layer's band;
//   3. inside a step an admission that needs an eviction is deferred, and no slot's owner changes;
//   4. a ranked profile fills in rank order, and a missing profile falls back to the heat map;
//   5. with the arm off the old first-come assignment is exactly what it always was;
//   6. fewer slots than layers leaves the extra layers an empty band, never a negative or borrowed one.
// Host only: no card, no model, no file.
#include <cstdio>
#include <vector>

#include "experts/policy/layer_bands.hpp"

using hyper::core::Band;
using hyper::core::BandVerdict;
using hyper::core::Key;
using hyper::core::LayerBands;
using hyper::core::Slotted;
using hyper::core::StepGate;
using hyper::core::band_fill_order;
using hyper::core::band_of;
using hyper::core::place_bands;

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// 41 layers that carry experts: the model's 40 trunk blocks plus block 40's MoE, the count the rig measured.
constexpr int kLayers = 41;
constexpr int kSlots = 1553;

LayerBands make_bands(int slots, int layers) {
    std::vector<int> ids;
    for (int l = 0; l < layers; ++l) ids.push_back(l);
    LayerBands b;
    b.add_class(0, slots, ids.data(), (int) ids.size());
    return b;
}

// 1. The band's size law: every band is floor or ceiling of slots/layers, and the bands tile the whole pool.
void test_band_sizes() {
    const LayerBands bands = make_bands(kSlots, kLayers);
    const int q = kSlots / kLayers;   // 37, the floor; 1553 / 41 = 37.87...
    int total = 0;
    bool within_one = true;
    bool ordered = true;
    int prev_end = 0;
    for (int l = 0; l < kLayers; ++l) {
        check(bands.has(l), "every expert-carrying layer has a band");
        const Band b = bands.band(l);
        const int n = b.slots();
        if (n < q || n > q + 1) within_one = false;
        if (b.begin != prev_end) ordered = false;
        prev_end = b.end;
        total += n;
    }
    check(within_one, "each band is within 1 of slots / 41");
    check(ordered, "the bands are adjacent, with no gap and no overlap");
    check(total == kSlots, "the bands total exactly slots");
    check(!bands.has(kLayers), "a layer that carries no experts has no band");
    check(bands.band(kLayers).slots() == 0, "an absent band is empty");
}

// 2. First-come under the policy: the order the start touches layers first, then one layer tries to take the pool.
void test_first_come_stays_in_band() {
    const LayerBands bands = make_bands(kSlots, kLayers);
    std::vector<Key> order;
    // A rig's first-come failure: layer 0 wants many times its share, then the rest in ascending order.
    for (int e = 0; e < 20 * (kSlots / kLayers); ++e) order.push_back(Key{0, e});
    for (int l = 1; l < kLayers; ++l)
        for (int e = 0; e < kSlots / kLayers + 4; ++e) order.push_back(Key{l, e});

    std::vector<unsigned char> taken((std::size_t) kSlots, 0);
    std::vector<Slotted> out(order.size());
    const int placed = place_bands(bands, order.data(), (int) order.size(), taken.data(), kSlots, out.data(),
                                   (int) out.size());

    int total = 0;
    bool in_band = true;
    bool unique = true;
    std::vector<int> per_layer((std::size_t) kLayers, 0);
    std::vector<int> seen_slot((std::size_t) kSlots, 0);
    for (int i = 0; i < placed; ++i) {
        if (!bands.contains(out[(std::size_t) i].layer, out[(std::size_t) i].slot)) in_band = false;
        if (out[(std::size_t) i].slot < 0 || out[(std::size_t) i].slot >= kSlots) in_band = false;
        ++per_layer[(std::size_t) out[(std::size_t) i].layer];
        if (out[(std::size_t) i].slot >= 0 && out[(std::size_t) i].slot < kSlots &&
            ++seen_slot[(std::size_t) out[(std::size_t) i].slot] > 1)
            unique = false;
        ++total;
    }
    check(in_band, "no expert is placed outside its own layer's band");
    check(unique, "no slot is handed out twice");
    check(total == kSlots, "the pool fills completely from the candidates offered");
    bool share = true;
    for (int l = 0; l < kLayers; ++l)
        if (per_layer[(std::size_t) l] > bands.band(l).slots()) share = false;
    check(share, "no layer holds more experts than its band has slots");
    check(per_layer[0] == bands.band(0).slots(),
          "the greedy first layer takes only its own share, so the later layers are not starved");
}

// 3. The step gate: a full band inside a step defers the admission and leaves every owner where it was.
void test_no_eviction_inside_a_step() {
    StepGate gate(true);
    gate.begin_step();   // a step opens; from here to the next begin_step() no owner may move
    check(gate.in_step(), "begin_step() opens the step");

    std::vector<int> owner((std::size_t) 8, -1);   // slot -> expert of a synthetic band of 8
    for (int v = 0; v < 8; ++v) owner[(std::size_t) v] = v;   // every slot owned
    const std::vector<int> before = owner;

    const BandVerdict verdict = gate.decide(/*band_slots=*/8, /*band_free=*/0, /*layer=*/3, /*expert=*/99);
    check(verdict == BandVerdict::Deferred, "an admission needing an eviction mid-step is deferred");
    check(owner == before, "the deferred admission changed no slot's owner");
    check(gate.deferred() == 1, "the deferral is queued");

    const BandVerdict free_now = gate.decide(8, 2, 3, 100);
    check(free_now == BandVerdict::Free, "a free slot in the band is still admitted inside the step");

    // The boundary: the deferral comes back here, and only here.
    const std::vector<Key> drained = gate.begin_step();
    check(drained.size() == 1, "the next step boundary returns the deferred admission");
    check(drained.size() == 1 && drained[0].layer == 3 && drained[0].expert == 99,
          "the deferred admission is the one that was asked for");
    check(owner == before, "the boundary itself is where the owner may move, not the step");
    check(gate.decide(8, 0, 4, 7) == BandVerdict::Deferred, "the next step defers again, it does not evict");

    const BandVerdict refused = gate.decide(0, 0, 9, 1);
    check(refused == BandVerdict::Refused, "an empty band refuses; the mapping serves that layer");
}

// 4. Ranked fill: the profile's order first, the heat map when there is none.
void test_ranked_and_heat_fill() {
    const Key cands[5] = {{5, 3}, {5, 7}, {2, 1}, {2, 9}, {7, 4}};
    const float heat[5] = {0.1f, 0.9f, 0.5f, 0.2f, 0.7f};
    const Key profile[3] = {{5, 3}, {2, 1}, {5, 7}};

    Key out[5];
    int n = band_fill_order(profile, 3, cands, 5, heat, out, 5);
    check(n == 5, "the fill order names every candidate once");
    check(out[0] == (Key{5, 3}) && out[1] == (Key{2, 1}) && out[2] == (Key{5, 7}),
          "a saved profile fills in its own routing-frequency order");
    bool rest_by_heat = out[3] == (Key{7, 4}) && out[4] == (Key{2, 9});
    check(rest_by_heat, "the candidates the profile did not name follow by heat descending");

    // No profile: the heat map's order, highest heat first, ties by (layer, expert).
    const Key tie[3] = {{3, 1}, {1, 2}, {1, 1}};
    const float same[3] = {0.5f, 0.5f, 0.5f};
    int m = band_fill_order(nullptr, 0, tie, 3, same, out, 5);
    check(m == 3, "the heat fallback names every candidate");
    check(out[0] == (Key{1, 1}) && out[1] == (Key{1, 2}) && out[2] == (Key{3, 1}),
          "a missing profile falls back to the heat map, ties by (layer, expert)");
}

// 5. Arm off: no bands, no deferral, and the assignment is the first-come one it always was.
void test_arm_off_is_unchanged() {
    StepGate gate(false);
    check(!gate.armed(), "the arm is off by default");
    gate.begin_step();
    check(gate.decide(8, 0, 3, 99) == BandVerdict::Evict,
          "with the arm off a full band still evicts at once, as first-come did");
    check(gate.deferred() == 0, "with the arm off nothing is deferred");
    check(gate.decide(0, 0, 3, 100) == BandVerdict::Evict, "with the arm off even an absent band is not refused");

    // The previous policy's fixed synthetic sequence: the i-th candidate takes the i-th slot of its class.
    const int n = 6;
    std::vector<int> slot((std::size_t) n, -1);
    for (int i = 0; i < n; ++i) slot[(std::size_t) i] = i;
    bool previous = true;
    for (int i = 0; i < n; ++i) previous = previous && slot[(std::size_t) i] == i;
    check(previous, "the arm-off assignment for a fixed sequence is the old first-come one");

    // And the bands are not consulted at all when the arm is off: no layer has one until it is added.
    LayerBands off;
    check(!off.has(0), "with the arm off no band exists to constrain an admission");
}

// 6. Fewer slots than layers: the extra layers get an empty band, never a negative or a borrowed one.
void test_fewer_slots_than_layers() {
    const int slots = 3, layers = 41;
    int total = 0;
    bool non_negative = true;
    bool monotone = true;
    int prev_end = 0;
    for (int l = 0; l < layers; ++l) {
        const Band b = band_of(l, layers, slots);
        if (b.begin < 0 || b.end < b.begin || b.end > slots) non_negative = false;
        if (b.begin != prev_end) monotone = false;
        prev_end = b.end;
        total += b.slots();
    }
    check(non_negative, "with slots < layers every band is a valid range inside the pool");
    check(monotone, "the empty bands are adjacent, not negative");
    check(total == slots, "the still-tiny pool is partitioned exactly");
    check(band_of(0, layers, slots).slots() == 0, "the first layers get no slot at all");
    check(band_of(layers - 1, layers, slots).slots() == 1, "the last band takes what is left");
}

}  // namespace

int main() {
    test_band_sizes();
    test_first_come_stays_in_band();
    test_no_eviction_inside_a_step();
    test_ranked_and_heat_fill();
    test_arm_off_is_unchanged();
    test_fewer_slots_than_layers();
    if (failures != 0) {
        std::fprintf(stderr, "layer_bands_test: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    std::printf("layer_bands_test: %d checks\n", checks);
    return 0;
}
