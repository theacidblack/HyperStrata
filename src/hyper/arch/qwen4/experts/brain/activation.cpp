// src/hyper/arch/qwen4/experts/brain/activation.cpp - the arithmetic behind activation.hpp.
//
// Every function here is a pure transform of its inputs: the same signatures in the same order give the same
// slots and the same outcome pointers on every run.  There is no clock, no random source and no file access;
// the only allocation is the vector a Matrix or an IterationMatrix sizes in its constructor.  match() and
// is_loop() read that storage and allocate nothing.
#include "activation.hpp"

#include <cmath>

namespace hyper::expert_brain {

float Signature::dot(const Signature& other) const {
    float sum = 0.f;
    for (int i = 0; i < kDims; ++i) sum += v[i] * other.v[i];
    return sum;
}

float Signature::norm() const {
    const float d = dot(*this);
    return d > 0.f ? std::sqrt(d) : 0.f;
}

bool Signature::normalize() {
    const float n = norm();
    if (!(n > 0.f)) return false;
    const float inv = 1.f / n;
    for (int i = 0; i < kDims; ++i) v[i] *= inv;
    return true;
}

float Signature::cosine(const Signature& other) const {
    const float a = norm();
    const float b = other.norm();
    if (!(a > 0.f) || !(b > 0.f)) return 0.f;
    return dot(other) / (a * b);
}

Signature build_signature(const RoutedHit* hits, int n_hits) {
    Signature sig;
    if (hits == nullptr || n_hits <= 0) return sig;  // zero vector, matches nothing

    float sum[Signature::kDims] = {};
    int count[Signature::kDims] = {};
    int rank[Signature::kLayerGroups] = {};

    for (int h = 0; h < n_hits; ++h) {
        int layer = hits[h].layer;
        int expert = hits[h].expert;
        if (layer < 0) layer = 0;
        if (layer >= Signature::kLayerBlocks) layer = Signature::kLayerBlocks - 1;
        if (expert < 0) expert = 0;
        if (expert >= Signature::kExpertsPerLayer) expert = Signature::kExpertsPerLayer - 1;

        const int group = layer * Signature::kLayerGroups / Signature::kLayerBlocks;
        const int bucket = expert * Signature::kGroupDims / Signature::kExpertsPerLayer;
        const int dim = group * Signature::kGroupDims + bucket;

        // Decay by rank within the group: the top hit keeps its weight, each later one kRankDecay less.
        float decay = 1.f;
        for (int r = 0; r < rank[group]; ++r) decay *= Signature::kRankDecay;
        ++rank[group];

        sum[dim] += hits[h].weight * decay;
        ++count[dim];
    }

    for (int i = 0; i < Signature::kDims; ++i) {
        if (count[i] > 0) sig.v[i] = sum[i] / (float) count[i];  // mean of the cell's hits
    }
    sig.normalize();
    return sig;
}

Matrix::Matrix(int capacity) : capacity_(capacity > 0 ? capacity : kDefaultCapacity) {
    slots_.reserve((std::size_t) capacity_);
}

void Matrix::add(const Signature& sig, const Outcome& outcome) {
    if (slots_.empty()) {
        Slot s;
        s.sig = sig;
        s.outcome = outcome;
        s.stamp = next_stamp_++;
        slots_.push_back(s);
        return;
    }

    int best = 0;
    float best_cos = slots_[0].sig.cosine(sig);
    for (int i = 1; i < (int) slots_.size(); ++i) {
        const float c = slots_[(std::size_t) i].sig.cosine(sig);
        if (c > best_cos) {
            best_cos = c;
            best = i;
        }
    }

    if (best_cos >= kReplaceCosine) {
        Slot& s = slots_[(std::size_t) best];
        s.sig = sig;
        s.outcome = outcome;
        s.stamp = next_stamp_++;
        return;
    }

    if ((int) slots_.size() < capacity_) {
        Slot s;
        s.sig = sig;
        s.outcome = outcome;
        s.stamp = next_stamp_++;
        slots_.push_back(s);
        return;
    }

    // Full: evict the least useful slot.  Lower hit rate is worse; at equal hit rate a lower decode rate is
    // worse; at equal outcomes the older stamp goes first.  The new signature takes the freed slot.
    int victim = 0;
    for (int i = 1; i < (int) slots_.size(); ++i) {
        const Slot& a = slots_[(std::size_t) i];
        const Slot& b = slots_[(std::size_t) victim];
        bool worse = false;
        if (a.outcome.hit_rate != b.outcome.hit_rate) {
            worse = a.outcome.hit_rate < b.outcome.hit_rate;
        } else if (a.outcome.decode_tps != b.outcome.decode_tps) {
            worse = a.outcome.decode_tps < b.outcome.decode_tps;
        } else {
            worse = a.stamp < b.stamp;
        }
        if (worse) victim = i;
    }
    Slot& s = slots_[(std::size_t) victim];
    s.sig = sig;
    s.outcome = outcome;
    s.stamp = next_stamp_++;
}

const Outcome* Matrix::match(const Signature& sig) const {
    if (slots_.empty()) return nullptr;
    int best = 0;
    float best_cos = slots_[0].sig.cosine(sig);
    for (int i = 1; i < (int) slots_.size(); ++i) {
        const float c = slots_[(std::size_t) i].sig.cosine(sig);
        if (c > best_cos) {
            best_cos = c;
            best = i;
        }
    }
    if (best_cos < kMatchCosine) return nullptr;
    return &slots_[(std::size_t) best].outcome;
}

void Matrix::clear() {
    slots_.clear();
    next_stamp_ = 0;
}

IterationMatrix::IterationMatrix(int window) : window_(window > 0 ? window : kDefaultWindow) {
    sigs_.reserve((std::size_t) window_ + 1);
}

void IterationMatrix::push(const Signature& sig) {
    sigs_.push_back(sig);
    while ((int) sigs_.size() > window_ + 1) sigs_.erase(sigs_.begin());
}

float IterationMatrix::repeat_score() const {
    if (sigs_.size() < 2) return 0.f;
    const Signature& current = sigs_.back();
    int compared = (int) sigs_.size() - 1;
    if (compared > window_) compared = window_;
    float best = 0.f;
    for (int back = 1; back <= compared; ++back) {
        const float c = current.cosine(sigs_[(std::size_t) ((int) sigs_.size() - 1 - back)]);
        if (c > best) best = c;
    }
    return best;
}

bool IterationMatrix::is_loop() const {
    return repeat_score() >= kLoopCosine;
}

void IterationMatrix::clear() {
    sigs_.clear();
}

RequestMatrix::RequestMatrix(int capacity) : matrix_(capacity) {}

void RequestMatrix::remember(const Signature& sig, const Outcome& outcome) {
    matrix_.add(sig, outcome);
}

const Outcome* RequestMatrix::expect(const Signature& sig) const {
    return matrix_.match(sig);
}

}  // namespace hyper::expert_brain
