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

#include <cstdlib>
#include <cstring>
#include <vector>

#include "activation.hpp"
#include "brain_stats.hpp"
#include "preload.hpp"
#include "tiers.hpp"

namespace hyper::expert_brain {

/// HYPER_QWEN4_BRAIN_EVICT_ROOM's rule: only 1/on/yes arms it, so unset, empty, 0, off and no all keep today's
/// room arithmetic.  The rule sits here, not in the .cpp, for the same reason the stats arm's does: the decision
/// point adds no environment read, and the header is the one place a launcher row can ask.
inline bool parse_evict_room_armed(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "yes") == 0;
}

/// Read once per process, the same idiom as the other arms: a run cannot change it between two layers.
inline bool evict_room_on() {
    static const bool on = parse_evict_room_armed(std::getenv("HYPER_QWEN4_BRAIN_EVICT_ROOM"));
    return on;
}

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
    int live_depth() const;               // the live tracker's depth this layer (1..4)
    int last_preloads() const;
    int last_evicts() const;

    /// How many preloads are worth issuing this layer: the copy service the lead time and the reader
    /// threads offer (one preload is 0.25 ms), capped by the predicted probability mass.  Pure arithmetic.
    int budget() const;
    /// The tier machine's adaptive half-life: the one half-life every subordinate system reads.
    float half_life() const { return brain_.half_life(); }

    /// Reader threads the copy lane runs; scales the budget.  A non-positive value is read as 1.
    /// load.cpp sets it at construction only under HYPER_QWEN4_BRAIN_READERS=1, from pool_threads_.size();
    /// unset leaves reader_threads_ at 1, so budget() is unchanged.
    void set_reader_threads(int threads);

    void set_seed(unsigned long long seed);

    /// HYPER_QWEN4_CACHE_DECAY: the conductor reads the flag once in its constructor and calls this.  On, the
    /// brain keeps a 32-token decayed usage score and every `cadence` written tokens the conductor re-ranks one
    /// near layer, emitting a Preload for its hottest absent expert and an Evict for its coldest resident of the
    /// same layer, but only when the gain clears kDecayMargin and the resident is not in the upcoming read set.
    /// A test calls it directly so it never depends on the process environment.
    void set_cache_decay(bool on, int cadence_tokens = 32);
    bool cache_decay_on() const { return decay_on_; }

    // The activation matrices (HYPER_QWEN4_ACTIVATION, on by default, read once in the constructor).  This is the
    // one place in the brain that sees every routed layer of every request, so the request fingerprint is built
    // here: one Signature and one push a pass, nothing a token, nothing allocated after construction.  Off, every
    // one of these is a bool test and no buffer is filled, no line is printed.
    bool activation() const { return act_on_; }
    const Signature& request_signature() const { return last_sig_; }   // the newest pass's fingerprint
    float loop_risk() const { return loop_risk_; }                     // newest repeat score, 0 with the arm off
    bool loop_cut() const { return loop_cut_; }                        // the request repeats: one guess is enough
    /// The request ended: remember its fingerprint and what it ran at, then reset the per-request state.  `hit_rate`
    /// is 0 when unknown; `depth` is the preload depth the request settled on (0 = unknown).
    ///
    /// It is also HYPER_QWEN4_BRAIN_STATS's one print site: with the arm set the request's counters (`stats_`,
    /// filled in step() only while `stats_on_`) become one line here, then reset.  Before the activation early
    /// return, so a run with HYPER_QWEN4_ACTIVATION=0 still prints them.  Off, this is one bool.
    void activation_request_end(float hit_rate, int depth);

    /// The net-load executor's outcome for the tick just run: `granted` moves applied, `refused` moves the
    /// copy path said no to.  brain_netload() calls this with its ExecResult.  Only HYPER_QWEN4_BRAIN_STATS
    /// writes the counters (one bool test otherwise), so the arm off leaves the line and the run unchanged.
    void note_netload(int granted, int refused);

private:
    void init_buffers(int n_layer, int n_expert);
    void stats_print();
    void update_live_depth(double layer_ms);
    void activation_observe(const Tick& t, int rows, int per_row);
    void activation_pass_end();
    // One decay re-rank over the current layer and each view layer.  Returns how many actions it wrote; never
    // removes an action already in `existing`, so the single-expert rule holds across both blocks.
    int decay_round(const Tick& t, Action* out, int cap, const Action* existing, int n_existing) const;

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
    int live_depth_ = 1;                 // the live tracker's depth, bounded by the lead time
    bool live_depth_init_ = false;       // first layer sets the depth to its lead bound
    double live_lead_ms_ = 0.25;         // per-layer time; the tick's layer_ms when it exposes one
    int reader_threads_ = 1;             // copy-lane reader threads (budget scale)
    // HYPER_QWEN4_BRAIN_EVICT_ROOM: on, the evict block is reserved room inside the tick's own cap; off (the
    // default) the planner is asked for the whole cap, exactly as today.  Read once, in the constructor.
    bool evict_room_on_ = false;
    // HYPER_QWEN4_CACHE_DECAY's cadence.  On unless =0; the constructor reads the flag once.
    bool decay_on_ = false;
    int decay_cadence_ = 32;
    long long decay_tokens_ = 0;
    // HYPER_QWEN4_BRAIN_STATS: the request's own counters and the arm, both read once (the constructor).  Off,
    // no site writes `stats_`; on, the fills are the O(routed) scan in step() and the counts beside it.
    // brain_stats.hpp carries what the line answers now that note_netload() feeds the executor's outcome.
    RequestStats stats_;
    bool stats_on_ = false;
    // Activation matrices.  hits_ is sized for one pass (n_layer * 16 rows * 8 routed), so the per-pass build
    // never grows it; the matrices reserve their own storage in their constructors.
    bool act_on_ = false;                // HYPER_QWEN4_ACTIVATION, read once
    std::vector<RoutedHit> hits_;        // this pass's routed hits, oldest layer first
    int n_hits_ = 0;
    int pass_of_request_ = 0;            // passes completed in the request being served
    int seed_depth_ = 0;                 // the depth a similar request needed, applied to the next pass
    bool seed_pending_ = false;
    bool loop_cut_ = false;              // set the pass a loop is detected, cleared at the request end
    float loop_risk_ = 0.f;
    Signature last_sig_{};
    IterationMatrix iters_;              // this request's signatures
    RequestMatrix reqs_;                 // every finished request, with its outcome
};

}  // namespace hyper::expert_brain

#endif  // HYPER_QWEN4_EXPERTS_BRAIN_CONDUCTOR_HPP
