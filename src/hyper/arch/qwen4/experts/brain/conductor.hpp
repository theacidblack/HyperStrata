// src/hyper/arch/qwen4/experts/brain/conductor.hpp - the one decision point that makes the expert brain drive
// the net-load system.
//
// The brain (tiers.hpp) knows which tier every routed expert deserves.  The preload planner (preload.hpp) knows
// which experts of the next few layers are worth having resident.  This file owns no policy of its own: it calls
// the two, in the right order, at one point per routed layer, and hands back the actions the engine will run.
// Net-load (runtime/net_load) is where those actions are placed on the copy lane; the conductor only fixes the
// order and the currency (predicted value per byte).
//
// The output order is fixed: every preload by descending value (a nearer layer wins at equal value because the
// planner already discounted it), then every evict by ascending value.  An expert never appears as both a
// preload and an evict in one tick; when the two disagree, the preload wins (the brain's tier only moves in
// adapt(), so its residency state, not its eviction intent, is the newer fact at that point).
//
// Cadence: step() is called once per routed layer.  The brain's work is split in two, and this file decides how
// often each half runs.  Every step records that layer's hits (cheap, O(routed)); the clock, the heat decay and
// the adaptation pass run once per token group (set_layer_cadence), so a 40-layer caller pays one decay and one
// pass a token instead of 40.  By default a group is one step, which is exactly the pre-split behaviour.
//
// Determinism: same Tick stream and same seed => the same Action array, field for field.  No wall clock, no
// address order, no allocation outside the constructor.
#ifndef HYPER_QWEN4_EXPERTS_BRAIN_CONDUCTOR_HPP
#define HYPER_QWEN4_EXPERTS_BRAIN_CONDUCTOR_HPP

#include <vector>

#include "preload.hpp"
#include "tiers.hpp"

namespace hyper::expert_brain {

/// One action the engine will run, in the order it should run.
enum class ActKind : unsigned char { Preload = 0, Evict = 1 };

/// One act.  `value` is predicted value per byte, the currency both planners already speak, so the net-load
/// scheduler can compare a preload against an evict without a second unit conversion.
struct Action {
    ActKind kind = ActKind::Preload;
    int layer = 0;
    int expert = 0;
    float value = 0.f;          // predicted value per byte (the currency)
    int distance = 1;           // layers ahead (Preload only)
    bool guessed = false;       // a UCB/exploration pick, droppable
};

/// What the caller observed at this decision point.  Every field is supplied; the conductor measures nothing.
struct Tick {
    // what the caller observed this decision point
    int layer = 0;              // the layer that just routed
    int rows = 0;               // tokens in this call
    const int* ids = nullptr;   // rows * per_row routed ids, this layer
    int per_row = 8;
    // the next layers' predicted routing (from the router lookahead), up to 4 views
    const LayerView* views = nullptr;
    int n_views = 0;
    // which experts are resident now (per layers looked at), 1 = in VRAM
    const unsigned char* resident = nullptr;  // indexed layer*n_expert+expert
    // the hardware plan's numbers, for the depth and the budget
    double copy_ms = 0.146;     // one expert's H2D time (the measured estimate)
    double layer_ms = 0.250;    // one layer's compute time
    int n_expert = 256;
    int n_layer = 41;           // 40 trunk + block 40
};

/// The conductor.  It owns the tier machine and four preallocated buffers, and nothing else.
class Conductor {
public:
    Conductor(int n_layer, int n_expert);
    Conductor(int n_layer, int n_expert, const Weights& w);

    /// Run one decision point.  Fills `out` with at most cap actions, returns how many.
    /// The order is: every Preload by descending value (closer layers first at equal value),
    /// then every Evict by ascending value.  Never both an action on one expert: a preload
    /// and an evict of the same (layer,expert) in one tick is a defect (the preload wins).
    int step(const Tick& t, Action* out, int cap);

    /// The cadence the caller steps at.  In the default form one step is one token, so every step advances the
    /// clock, decays heat and runs one adapt() pass - exactly the pre-split behaviour.
    ///
    /// A per-layer caller (the engine steps once per routed layer, 40 a token) calls
    /// set_layer_cadence(layers_per_token) instead: the clock and the decay then run once per group of that many
    /// observations, the other observations only record hits, and adapt() runs at most once per group.
    /// `adapt_every_tokens` gates the pass further; 0 means "use Weights::adapt_every" (the recorded policy:
    /// 256 tokens between passes), and 1 means one pass per token.  A non-positive layers_per_token is read
    /// as 1.  Whatever the cadence, the same tick stream and seed give the same Action array field for field.
    void set_layer_cadence(int layers_per_token, int adapt_every_tokens = 0);

    Brain& brain();                       // the tier machine (for tests and stats)
    int last_depth() const;               // the depth this tick used
    int last_preloads() const;
    int last_evicts() const;
    void set_seed(unsigned long long seed);

private:
    void init_buffers(int n_layer, int n_expert);

    Brain brain_;
    std::vector<Action> scratch_;         // the output order, built in place
    std::vector<Action> evicts_;          // the brain's evict intents, sorted ascending
    std::vector<Pick> picks_;             // the planner's output array
    std::vector<Decision> decs_;          // the brain's decision array
    int max_actions_ = 0;                 // the largest tick this conductor can emit
    int depth_ = 1, n_pre_ = 0, n_evi_ = 0;
    int layers_per_token_ = 1;            // observations in one token group (1 = one step is one token)
    int obs_in_group_ = 0;                // observations recorded in the group being filled
    int adapt_every_tokens_ = 1;          // tokens between adapt() passes (1 = one pass a token)
    long long tokens_since_pass_ = 0;     // written tokens since the last pass
};

}  // namespace hyper::expert_brain

#endif  // HYPER_QWEN4_EXPERTS_BRAIN_CONDUCTOR_HPP
