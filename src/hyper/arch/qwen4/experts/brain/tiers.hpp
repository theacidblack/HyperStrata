// src/hyper/arch/qwen4/experts/brain/tiers.hpp - the expert C/W/B/P residency state machine, as pure logic.
//
// The expert brain answers one question for every routed expert: which sub-tier does it deserve right now, and
// should it be brought up a level or dropped one?  It is a state machine over the routing stream and nothing
// else - no CUDA, no Engine, no model, no I/O, no allocation after the constructor - so a replay test can feed
// the same observe/predict stream twice and pin every decision bit for bit.
//
// The four sub-tiers inside one physical tier (VRAM holds the top three, host the rest):
//
//   P predicted   a guess, on probation, no evidence yet
//   B buffer      one confirmed use; the entry pool
//   W working     recurring use inside the window
//   C corpus      sustained hot use; the compute corpus
//
// scoring and decay are the numbers core/expert_policy.hpp already uses (score = heat * visits(l)^visit_exp,
// heat decayed by exp2(-rows/H) per call, H adapted in [half_min, half_max] from observed reuse), so the brain
// speaks the same units as the rest of the cache policy.  Weights carries them; a caller that wants the policy
// defaults passes nothing.
//
// Determinism: no wall clock, no address order, no unordered container, no rand().  The only carrier of chance
// is the UCB exploration arm, and its seed is advanced by one fixed LCG step inside adapt(), so the same stream
// and the same seed produce the same Decision array.  Ties are broken by (layer, expert) ascending.
#ifndef HYPER_QWEN4_EXPERTS_BRAIN_TIERS_HPP
#define HYPER_QWEN4_EXPERTS_BRAIN_TIERS_HPP

#include <cstddef>
#include <vector>

namespace hyper::expert_brain {

/// The four living sub-tiers plus the out-of-cache state.
enum class Sub : unsigned char { Out = 0, Predict = 1, Buffer = 2, Working = 3, Corpus = 4 };

/// The brain's own policy numbers.  Every default is the one core/expert_policy.hpp already uses, so a caller
/// that sets nothing runs exactly the policy the rest of the cache speaks.
struct Weights {
    float half_min = 128.f;      // kPolicyHalfMin
    float half_max = 4096.f;     // kPolicyHalfMax
    float visit_exp = -0.75f;    // visits(layer)^visit_exp
    float c_hi = 0.66f;          // W -> C sustained threshold (kPolicyHotAt)
    float c_lo = 0.20f;          // below this, demote / evict (kPolicyWarmAt)
    float margin = 1.25f;        // kPolicyMargin
    float stage_grace = 0.70f;   // kPolicyStageGrace
    float explore_share = 0.05f; // UCB share of preloads
    float ucb_c = 1.0f;          // UCB constant under the sqrt
    int probation = 256;         // written tokens a P prediction gets before its set is replaced
    int adapt_every = 256;       // tokens between adaptation passes
};

/// One expert's verdict for one adaptation pass.
struct Decision {
    int layer = 0;
    int expert = 0;
    Sub tier = Sub::Out;
    float score = 0.f;
    bool load = false;    // intend to bring into the next tier up
    bool evict = false;   // intend to drop one level
    bool explore = false; // chosen by the UCB arm, not by raw score
};

/// The expert brain's state.  Sized once at construction; every table is one std::vector so nothing allocates
/// on the hot path.
class Brain {
public:
    Brain(int n_layer, int n_expert, Weights w = {});

    /// One call's full observation: advance(rows) then observe_layer(layer, ids, n, rows).  Identical to the
    /// pre-split behaviour, kept for callers that observe once per token.  A per-layer caller must use the two
    /// halves instead, so the clock and the decay run once a token rather than once a layer.
    void observe(int layer, const int* ids, int n, int rows);

    /// The cheap half: this layer's routed experts for this observation.  Records hits, visits, last_hit and
    /// heat, and advances the reuse-gap EWMA.  It does NOT advance the clock, decay heat, move the half-life or
    /// adapt, so calling it once per routed layer (40 a token) costs O(routed) a call, not O(seen) a call.
    /// `rows` is the token count this layer carried, used only for the layer's routed-token count.
    void observe_layer(int layer, const int* ids, int n, int rows);

    /// The expensive half: advance the written-token clock by `rows`, decay every tracked expert's heat once
    /// by that many rows, and move the half-life once toward the gaps the cheap half recorded since the last
    /// advance.  Call it once per token (or per call that is a token), never once per layer.
    void advance(int rows);

    /// Set a prediction set for a layer: experts to try next, moved to Predict.  A new set replaces the old one
    /// as a whole only when the old one has had its probation with no hits; until then the call is ignored.
    void predict(int layer, const int* ids, int n);

    /// One adaptation pass: scoring, promotions, demotions, eviction intent and exploration.  Writes at most
    /// `out_cap` decisions into `out` and returns how many.  No allocation.
    ///
    /// This call is immediate by contract: it always runs the pass.  The cadence belongs to the caller - the
    /// Conductor owns it, and honours Weights::adapt_every (tokens between passes) in its per-layer mode - so a
    /// caller that wants a token cadence gates this call, it does not rely on adapt() to gate itself.  That
    /// keeps the existing replay/tests exact, where one adapt() per observation is the pinned behaviour.
    int adapt(Decision* out, int out_cap);

    Sub tier_of(int layer, int expert) const;
    float score_of(int layer, int expert) const;
    long long clock() const { return clock_; }
    const char* name() const { return "brain"; }

    /// The policy numbers this brain was built with (read-only).  The Conductor reads adapt_every from here.
    const Weights& weights() const { return w_; }

    /// The UCB arm's tie-break seed.  Same stream + same seed => same decisions, bit for bit.  The seed is
    /// advanced by a fixed LCG inside adapt().
    void set_seed(unsigned long long seed) { seed_ = seed; }

private:
    struct Slot {
        float heat = 0.f;
        long long last_hit = -1;
        long long predict_at = -1;
        int visits = 0;
        Sub tier = Sub::Out;
        unsigned char hit_since_pass = 0;
        unsigned char buffer_hits = 0;
        unsigned char above_hi = 0;
        unsigned char seen = 0;
        unsigned char dirty = 0;
    };

    int index_of(int layer, int expert) const;
    float score_slot(const Slot& s, int layer) const;

    int n_layer_ = 0;
    int n_expert_ = 0;
    Weights w_{};

    std::vector<Slot> slot_;                 // n_layer * n_expert, indexed layer * n_expert + expert
    std::vector<int> seen_;                  // expert slots first observed, in observe order
    std::vector<long long> layer_visits_;    // routed tokens through each layer
    std::vector<int> pred_n_;                // members per layer's live prediction set
    std::vector<long long> pred_at_;         // start clock per layer's prediction set
    std::vector<unsigned char> pred_live_;   // whether a layer's prediction set is still on probation
    std::vector<int> pred_members_;          // n_layer * n_expert flat storage for every set
    std::vector<int> scratch_;               // n_layer * n_expert, the exploration sort buffer

    long long clock_ = 0;
    long long total_visits_ = 0;
    float half_ = 256.f;
    float ewma_gap_ = -1.f;
    bool gap_dirty_ = false;   // a reuse gap was recorded since the last advance(), so half_ owes a move
    unsigned long long seed_ = 0x9E3779B97F4A7C15ull;
};

}  // namespace hyper::expert_brain

#endif  // HYPER_QWEN4_EXPERTS_BRAIN_TIERS_HPP
