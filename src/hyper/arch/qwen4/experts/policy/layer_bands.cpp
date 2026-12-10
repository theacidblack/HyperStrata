// src/hyper/arch/qwen4/experts/policy/layer_bands.cpp - the per-layer band arithmetic, the step gate and the
// ranked fill.  Pure host code: no card, no model, no file, no allocation after a call's own vectors.
#include "experts/policy/layer_bands.hpp"

#include <algorithm>
#include <cstdlib>
#include <unordered_set>

namespace hyper::core {

namespace {

// (layer, expert) packed for the fill's membership set: both are non-negative ints.
unsigned long long pack(const Key& k) {
    return (static_cast<unsigned long long>(static_cast<unsigned int>(k.layer)) << 32) |
           static_cast<unsigned int>(k.expert);
}

}  // namespace

Band band_of(int rank, int n_layers, int slots) {
    Band b;
    if (n_layers <= 0 || slots <= 0) return b;
    if (rank < 0) rank = 0;
    if (rank >= n_layers) {
        b.begin = b.end = slots;
        return b;
    }
    // The quotient slots / n_layers is kept as a fraction until the multiply, so the remainder is distributed and
    // the last band ends exactly at `slots`: every band is floor or ceil of the quotient, none is short.
    b.begin = (int) ((long long) rank * (long long) slots / (long long) n_layers);
    b.end = rank + 1 < n_layers
                ? (int) ((long long) (rank + 1) * (long long) slots / (long long) n_layers)
                : slots;
    return b;
}

void LayerBands::add_class(int first, int slots, const int* layers, int n) {
    if (!layers || n <= 0 || slots < 0) return;
    if (first < 0) first = 0;
    int widest = -1;
    for (int i = 0; i < n; ++i)
        if (layers[i] > widest) widest = layers[i];
    if (widest < 0) return;
    if ((int) band_.size() <= widest) {
        band_.resize((std::size_t) widest + 1);
        have_.resize((std::size_t) widest + 1, 0);
    }
    for (int rank = 0; rank < n; ++rank) {
        const int layer = layers[rank];
        if (layer < 0) continue;
        const Band b = band_of(rank, n, slots);
        band_[(std::size_t) layer].begin = first + b.begin;
        band_[(std::size_t) layer].end = first + b.end;
        if (!have_[(std::size_t) layer]) ++n_layers_;
        have_[(std::size_t) layer] = 1;
    }
}

bool LayerBands::has(int layer) const {
    return layer >= 0 && layer < (int) have_.size() && have_[(std::size_t) layer] != 0;
}

Band LayerBands::band(int layer) const {
    if (!has(layer)) return Band{};
    return band_[(std::size_t) layer];
}

bool LayerBands::contains(int layer, int slot) const {
    if (!has(layer)) return false;
    const Band b = band_[(std::size_t) layer];
    return slot >= b.begin && slot < b.end;
}

std::vector<Key> StepGate::begin_step() {
    // THE DEFERRAL POINT.  The step that ran is over here; every admission it pushed back is handed out once, to
    // be executed at this boundary with eviction allowed, before the new step's routing starts.  A slot's owner
    // can therefore change only here and never between two begin_step() calls.
    std::vector<Key> out;
    out.swap(deferred_);
    queued_.clear();
    dropped_ = 0;
    in_step_ = true;
    return out;
}

BandVerdict StepGate::decide(int band_slots, int band_free, int layer, int expert) {
    if (!armed_) return BandVerdict::Evict;   // arm off: the first-come policy, unchanged
    if (band_free > 0) return BandVerdict::Free;
    if (band_slots <= 0) return BandVerdict::Refused;   // an empty band never admits; the mapping serves it
    if (!in_step_) return BandVerdict::Evict;            // at a step boundary an eviction inside the band is legal
    defer(layer, expert);
    return BandVerdict::Deferred;
}

void StepGate::defer(int layer, int expert) {
    if (!armed_) return;
    const unsigned long long k = pack(Key{layer, expert});
    if (!queued_.insert(k).second) return;   // already queued for the boundary
    if ((int) deferred_.size() >= kMaxDeferred) {
        queued_.erase(k);
        ++dropped_;
        return;
    }
    deferred_.push_back(Key{layer, expert});
}

void StepGate::reset() {
    deferred_.clear();
    queued_.clear();
    dropped_ = 0;
    in_step_ = false;
}

int band_fill_order(const Key* profile, int n_profile, const Key* cands, int n_cands, const float* heat, Key* out,
                    int out_cap) {
    if (!cands || n_cands <= 0 || !out || out_cap <= 0) return 0;
    std::unordered_set<unsigned long long> present;
    present.reserve((std::size_t) n_cands * 2 + 8);
    for (int i = 0; i < n_cands; ++i) present.insert(pack(cands[i]));

    int written = 0;
    std::unordered_set<unsigned long long> used;
    // The saved profile's order first.  Its keys are the routing-frequency order the writer produced, so the
    // cache's first slots take the experts the model routed most, layer by layer inside each band.
    if (profile && n_profile > 0) {
        for (int i = 0; i < n_profile && written < out_cap; ++i) {
            const Key& k = profile[i];
            const unsigned long long p = pack(k);
            if (present.find(p) == present.end() || used.find(p) != used.end()) continue;
            used.insert(p);
            out[written++] = k;
        }
    }

    // Without a profile this is the heat map's order: the same sort the old fill used, deterministic on ties.
    std::vector<Key> rest;
    rest.reserve((std::size_t) n_cands);
    for (int i = 0; i < n_cands; ++i)
        if (used.find(pack(cands[i])) == used.end()) rest.push_back(cands[i]);
    if (heat) {
        std::vector<int> at(rest.size());
        for (std::size_t i = 0; i < at.size(); ++i) at[i] = (int) i;
        std::stable_sort(at.begin(), at.end(), [&](int a, int b) {
            const float ha = heat[a], hb = heat[b];
            if (ha != hb) return ha > hb;
            if (rest[(std::size_t) a].layer != rest[(std::size_t) b].layer)
                return rest[(std::size_t) a].layer < rest[(std::size_t) b].layer;
            return rest[(std::size_t) a].expert < rest[(std::size_t) b].expert;
        });
        std::vector<Key> sorted;
        sorted.reserve(rest.size());
        for (int i : at) sorted.push_back(rest[(std::size_t) i]);
        rest.swap(sorted);
    }
    for (const Key& k : rest) {
        if (written >= out_cap) break;
        out[written++] = k;
    }
    return written;
}

int place_bands(const LayerBands& bands, const Key* order, int n, unsigned char* taken, int n_slots, Slotted* out,
                int out_cap) {
    if (!order || !taken || !out || n <= 0 || n_slots <= 0 || out_cap <= 0) return 0;
    int written = 0;
    for (int i = 0; i < n && written < out_cap; ++i) {
        const Key& k = order[i];
        if (!bands.has(k.layer)) continue;   // a layer without a band takes nothing
        const Band b = bands.band(k.layer);
        const int lo = std::max(0, b.begin);
        const int hi = std::min(n_slots, b.end);
        for (int v = lo; v < hi; ++v) {
            if (taken[v]) continue;
            taken[v] = 1;
            Slotted& s = out[written++];
            s.layer = k.layer;
            s.expert = k.expert;
            s.slot = v;
            break;   // a full band skips this candidate; the next candidate is tried in its own band
        }
    }
    return written;
}

bool layer_bands_armed() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_LAYER_BANDS");
        if (v == nullptr) return kLayerBandsDefault;
        return v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

}  // namespace hyper::core
