// src/hyper/arch/qwen4/experts/brain/activation.hpp - the activation matrices the brain uses to recognise
// "this request looks like that one".
//
// A request leaves a fingerprint in the routers: which experts of which layer groups it routed, and how hard.
// A Signature is that fingerprint reduced to a fixed 64-float vector, unit length so a cosine is a plain dot
// product. Four layers of matching sit on it, each with one job:
//
//   Matrix          across requests: the N request signatures with the outcome each measured, so a near match
//                   names what a similar request cost.
//   IterationMatrix within one request: the last M signatures, so a repeating pattern (a loop) is detectable.
//   RequestMatrix   the across-request matrix with the brain's own verbs (remember / expect).
//   build_signature the one function that turns routed experts into a Signature.
//
// The matrices are pure arithmetic: no random, no clock, no CUDA, no model, no file I/O. Determinism is the
// contract - the same stream of add/remember/push calls gives the same slots, field for field, on every run.
// match() and is_loop() never allocate; their storage is fixed when the object is built.
//
// A signature is built from routed experts like this: each hit lands in a (layer group, expert bucket) cell;
// the hit's weight decays by its rank within the group (top-1 first); a cell holds the mean of its hits; the
// whole vector is then normalised to unit length. Cell counts and the decay are named constants below, so a
// change to the fingerprint is one edit and never a magic number in the arithmetic.
#ifndef HYPER_QWEN4_EXPERTS_BRAIN_ACTIVATION_HPP
#define HYPER_QWEN4_EXPERTS_BRAIN_ACTIVATION_HPP

#include <cstddef>
#include <vector>

namespace hyper::expert_brain {

/// The request fingerprint.  Fixed 64 floats; the layer-group and expert-bucket layout is in build_signature.
/// Every operation is pure arithmetic on the array, so a copy is a plain memcpy and a comparison is exact.
struct Signature {
    static constexpr int kDims = 64;                   // floats in one signature
    static constexpr int kLayerGroups = 16;            // layer groups the 41 blocks fold into
    static constexpr int kGroupDims = kDims / kLayerGroups;  // expert buckets in a group (4)
    static constexpr int kLayerBlocks = 41;            // 40 trunk blocks + the MTP block
    static constexpr int kExpertsPerLayer = 256;       // routed experts a layer
    static constexpr float kRankDecay = 0.85f;         // weight multiplier per rank within a group

    float v[kDims] = {};

    /// Sum of the pairwise products.  Zero when either side is the zero vector.
    float dot(const Signature& other) const;
    /// Euclidean length.
    float norm() const;
    /// Scale to unit length in place.  False (and untouched) when the vector is all zero.
    bool normalize();
    /// Cosine similarity.  1 for identical unit vectors, 0 for orthogonal, 0 when either side is zero.
    float cosine(const Signature& other) const;
};

/// One routed expert as the caller saw it.  `weight` is the router weight in the model's own units; the rank
/// decay is applied here, so the caller does not pre-decay.
struct RoutedHit {
    int layer = 0;
    int expert = 0;
    float weight = 0.f;
};

/// Reduce routed hits to a unit-length Signature.  A hit whose layer or expert is outside the model's range is
/// clamped, not dropped, so a bad id never silently vanishes.  An empty or all-zero input yields the zero
/// vector (normalize() leaves it alone), which matches nothing.
Signature build_signature(const RoutedHit* hits, int n_hits);

/// What a request measured.  Carried with a stored signature so a match can pre-size the next request.
struct Outcome {
    float hit_rate = 0.f;    // expert-cache hit rate at the time, 0..1
    float decode_tps = 0.f;  // decode tokens a second; 0 = unknown
    int depth = 0;           // preload depth that request ran at, 1..4; 0 = unknown (the brain's seed)
};

/// A bounded set of request signatures, each with its measured outcome.  add() collides a new signature onto
/// its nearest stored one when the cosine is above kReplaceCosine; otherwise it inserts, evicting the least
/// useful slot when full.  match() returns the nearest outcome or null; it never allocates.
class Matrix {
public:
    static constexpr int kDefaultCapacity = 32;
    static constexpr float kReplaceCosine = 0.97f;  // add() replaces a slot at or above this
    static constexpr float kMatchCosine = 0.97f;    // match() returns null below this

    explicit Matrix(int capacity = kDefaultCapacity);

    /// Store `sig` with `outcome`, or refresh the nearest slot when it is close enough (>= kReplaceCosine).
    /// When full and not close to anything, the least useful slot is evicted first (lowest hit rate, then
    /// lowest decode rate, then oldest stamp) and the new one takes its place.
    void add(const Signature& sig, const Outcome& outcome);

    /// The outcome of the nearest stored signature, or null when the best cosine is below kMatchCosine.
    /// The pointer is borrowed: it stays valid until the next add() or clear().
    const Outcome* match(const Signature& sig) const;

    int size() const { return (int) slots_.size(); }
    int capacity() const { return capacity_; }
    void clear();

private:
    struct Slot {
        Signature sig;
        Outcome outcome;
        unsigned long long stamp = 0;  // insertion order, the age tie-break
    };

    int capacity_;
    unsigned long long next_stamp_ = 0;
    std::vector<Slot> slots_;
};

/// The last M signatures of one request, so a repeated signature (a loop) is visible.  The window holds the
/// current signature plus up to M previous ones; repeat_score() compares the newest against those before it.
class IterationMatrix {
public:
    static constexpr int kDefaultWindow = 8;       // previous signatures compared against the current
    static constexpr float kLoopCosine = 0.995f;   // is_loop() fires at or above this

    explicit IterationMatrix(int window = kDefaultWindow);

    /// Record the current signature and drop the oldest once the window is full.
    void push(const Signature& sig);

    /// Max cosine of the newest stored signature against the previous up to M.  Zero with fewer than two.
    float repeat_score() const;

    /// True when repeat_score() is at or above kLoopCosine: the request is repeating itself.
    bool is_loop() const;

    int size() const { return (int) sigs_.size(); }
    void clear();

private:
    int window_;
    std::vector<Signature> sigs_;  // oldest first, newest last; at most window_ + 1
};

/// The across-request matrix, named for the brain.  remember() stores a request's signature and outcome;
/// expect() returns the outcome of the closest stored request, or null when nothing is close enough.
class RequestMatrix {
public:
    explicit RequestMatrix(int capacity = Matrix::kDefaultCapacity);

    void remember(const Signature& sig, const Outcome& outcome);
    const Outcome* expect(const Signature& sig) const;

    int size() const { return matrix_.size(); }
    int capacity() const { return matrix_.capacity(); }
    void clear() { matrix_.clear(); }

private:
    Matrix matrix_;
};

}  // namespace hyper::expert_brain

#endif  // HYPER_QWEN4_EXPERTS_BRAIN_ACTIVATION_HPP
