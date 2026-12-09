// src/hyper/arch/qwen4/experts/brain/conductor.cpp - one decision point: observe, plan, adapt, order.
//
// The conductor is glue.  It owns no weights and no constants: the depth comes from preload_depth() and the
// tick's own timing, the tiers and eviction intent come from Brain, and the preload order and values come from
// plan_preloads().  Its only laws are the order of the output (preloads first, by descending value, then evicts
// by ascending value) and the single-expert rule (a key is never both kinds in one tick).
//
// It also owns the one cadence the brain cannot own: how many layer observations make a token.  Every step
// records its layer's hits; the clock, the heat decay and the adaptation pass run once per token group, so a
// caller that steps once per routed layer pays one decay and one pass a token, not forty.  One step is one token
// by default, which keeps the one-call form bit for bit as it was.
//
// Every buffer is sized in the constructor to the largest tick the brain can name: n_layer * n_expert distinct
// (layer, expert) keys, which bounds both the planner's picks and the brain's decisions.  Nothing allocates on
// the hot path.
#include "conductor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hyper::expert_brain {
namespace {

// Whether the expert is already in a slot, bounds-checked against the tick's own geometry.
bool is_resident(const Tick& t, int layer, int expert) {
    if (!t.resident) return false;
    if (layer < 0 || layer >= t.n_layer) return false;
    if (expert < 0 || expert >= t.n_expert) return false;
    const std::size_t idx = (std::size_t) layer * (std::size_t) t.n_expert + (std::size_t) expert;
    return t.resident[idx] != 0;
}

// Ascending value, then (layer, expert) ascending: a deterministic total order for the evict block.
bool evict_outranks(const Action& a, const Action& b) {
    if (a.value != b.value) return a.value < b.value;
    if (a.layer != b.layer) return a.layer < b.layer;
    return a.expert < b.expert;
}

bool same_key(const Action& a, const Action& b) {
    return a.layer == b.layer && a.expert == b.expert;
}

// HYPER_QWEN4_CACHE_DECAY: one half-life is the re-rank cadence.  At 32 tokens a swap sees a full window of
// evidence (32 tokens x 8 routed experts = 256 hits a layer) yet a newly hot expert is placed within a second
// of an answer; a shorter cadence would pay a copy for less evidence, a longer one leaves it cold for seconds.
// A pending copy costs one expert's bytes; kDecayMargin makes the swap only when the hotter expert's decayed
// score beats the resident's by the same 25 percent the ordinary rating uses.
constexpr int kDecayCadence = 32;
constexpr float kDecayMargin = 1.25f;

// The experts the near layers are committed to read in this tick: the current layer's routed ids and every
// view's candidate list.  A decay swap never names one of these as its victim.
bool in_read_set(const Tick& t, int layer, int expert) {
    if (t.layer == layer && t.ids) {
        const int n = t.rows * t.per_row;
        for (int i = 0; i < n; ++i)
            if (t.ids[i] == expert) return true;
    }
    if (!t.views) return false;
    for (int v = 0; v < t.n_views; ++v) {
        const LayerView& vw = t.views[v];
        if (vw.layer != layer || !vw.cand) continue;
        const int n = vw.rows * vw.per_row;
        for (int i = 0; i < n; ++i)
            if (vw.cand[i] == expert) return true;
    }
    return false;
}

}  // namespace

Conductor::Conductor(int n_layer, int n_expert) : Conductor(n_layer, n_expert, Weights{}) {}

Conductor::Conductor(int n_layer, int n_expert, const Weights& w) : brain_(n_layer, n_expert, w) {
    init_buffers(n_layer, n_expert);
    // HYPER_QWEN4_ACTIVATION=0 is the control arm: nothing is built, nothing is printed, and every activation
    // branch below is one bool test.  Unset or empty is on, the default.
    const char* v = std::getenv("HYPER_QWEN4_ACTIVATION");
    act_on_ = !(v && *v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0));
    // The decayed use score is the default: read once, here, so a run's arm cannot change between tokens.  An
    // explicit HYPER_QWEN4_CACHE_DECAY=0 (or off/no) is the control arm and leaves the decay score at zero, the
    // conductor's output exactly as it was before this arm existed.
    const char* d = std::getenv("HYPER_QWEN4_CACHE_DECAY");
    const bool decay_on = !(d && *d && (std::strcmp(d, "0") == 0 || std::strcmp(d, "off") == 0 || std::strcmp(d, "no") == 0));
    if (decay_on) set_cache_decay(true, kDecayCadence);
}

void Conductor::set_cache_decay(bool on, int cadence_tokens) {
    decay_on_ = on;
    decay_cadence_ = cadence_tokens > 0 ? cadence_tokens : kDecayCadence;
    decay_tokens_ = 0;
    brain_.set_decay(on);
}

void Conductor::init_buffers(int n_layer, int n_expert) {
    const int nl = n_layer > 0 ? n_layer : 0;
    const int ne = n_expert > 0 ? n_expert : 0;
    max_actions_ = nl * ne;
    const std::size_t n = (std::size_t) max_actions_;
    scratch_.assign(n, Action{});
    evicts_.assign(n, Action{});
    picks_.assign(n, Pick{});
    decs_.assign(n, Decision{});
    // One pass at the engine's widest call: every layer, 16 rows, kMaxUsed 8 routed ids a row.  Sized here so the
    // per-pass build_signature() writes into storage that already exists.
    hits_.assign((std::size_t) (nl > 0 ? nl : 1) * 16u * 8u, RoutedHit{});
}

void Conductor::set_layer_cadence(int layers_per_token, int adapt_every_tokens) {
    layers_per_token_ = layers_per_token > 0 ? layers_per_token : 1;
    obs_in_group_ = 0;
    if (adapt_every_tokens > 0) {
        adapt_every_tokens_ = adapt_every_tokens;
    } else {
        // 0 means "the policy's own cadence": Weights::adapt_every is the recorded 256 tokens between passes.
        const int w = brain_.weights().adapt_every;
        adapt_every_tokens_ = w > 0 ? w : 1;
    }
    tokens_since_pass_ = 0;
}

int Conductor::step(const Tick& t, Action* out, int cap) {
    // 1. This call's routing.  Only the first observation of a token group advances the clock and decays heat,
    //    so a per-layer caller pays one decay a token, not one a layer.  Every observation records its hits.
    const int rows = t.rows > 0 ? t.rows : 0;
    const int per_row = t.per_row > 0 ? t.per_row : 0;
    const bool group_start = obs_in_group_ == 0;
    if (group_start) {
        brain_.advance(rows);
        tokens_since_pass_ += (long long) rows;
        if (decay_on_) decay_tokens_ += (long long) rows;
    }
    const bool decay_due = decay_on_ && decay_tokens_ >= (long long) decay_cadence_;
    if (decay_due) decay_tokens_ = 0;
    brain_.observe_layer(t.layer, t.ids, rows * per_row, rows);
    // The cheap per-step correction: O(routed) EWMA on this layer's routed experts plus the precision
    // window, then at most one depth decision.  It never sweeps the seen set and never allocates.
    brain_.correct_layer(t.layer, t.ids, rows * per_row, t.resident);
    update_live_depth(t.layer_ms);
    if (act_on_) activation_observe(t, rows, per_row);
    if (++obs_in_group_ >= layers_per_token_) obs_in_group_ = 0;
    const bool group_done = obs_in_group_ == 0;

    // 2. Depth from the hardware plan, clamped to the views the caller actually gave us.  A request whose
    //    fingerprint matches one the brain already measured starts at the depth that request needed, clamped to
    //    the measured limit the planner itself honours (1..4).
    const int n_views = t.n_views > 0 ? t.n_views : 0;
    int depth = preload_depth(t.copy_ms, t.layer_ms);
    if (act_on_) {
        // The pass that just ended was the request's first: its fingerprint now names the depth to start at.
        if (group_done) activation_pass_end();
        if (seed_pending_) {
            seed_pending_ = false;
            if (seed_depth_ > 0) depth = seed_depth_;
        }
    }
    if (n_views > 0 && depth > n_views) depth = n_views;
    if (n_views <= 0) depth = 0;
    depth_ = depth;

    n_pre_ = 0;
    n_evi_ = 0;
    int room = cap;
    if (room > max_actions_) room = max_actions_;
    // No room to report anything: the output is empty, but the decision point still advances the tier machine
    // through one adapt() pass so its cadence never depends on the caller's ceiling.
    if (!out || room <= 0) room = 0;

    // 3. Preloads.  plan_preloads already returns value-descending, nearer-first-at-equal-value, so scratch_
    //    keeps that order untouched.  A resident expert is skipped again here because the tick's resident map
    //    is the engine's own truth and may be newer than a view's.
    if (depth > 0 && t.views) {
        const int n_pick = plan_preloads(t.views, depth, room, picks_.data());
        for (int i = 0; i < n_pick && n_pre_ < room; ++i) {
            const Pick& p = picks_[(std::size_t) i];
            if (is_resident(t, p.layer, p.expert)) continue;
            Action& a = scratch_[(std::size_t) n_pre_];
            a.kind = ActKind::Preload;
            a.layer = p.layer;
            a.expert = p.expert;
            a.value = p.value;
            a.distance = p.distance > 0 ? p.distance : 1;
            a.guessed = false;
            ++n_pre_;
        }
    }

    // 4. Evicts: the brain's intent, gathered then sorted ascending by score.  The pass runs once a token group
    //    that the pass cadence allows, not on every layer of the group, and it runs even when the preloads
    //    already fill the cap, so the tier machine keeps its cadence regardless of the caller's room.
    int n_dec = 0;
    if (group_done && (adapt_every_tokens_ <= 1 || tokens_since_pass_ >= (long long) adapt_every_tokens_)) {
        n_dec = brain_.adapt(decs_.data(), room);
        tokens_since_pass_ = 0;
    }
    int n_evi_buf = 0;
    for (int i = 0; i < n_dec; ++i) {
        const Decision& d = decs_[(std::size_t) i];
        if (!d.evict) continue;
        Action& a = evicts_[(std::size_t) n_evi_buf];
        a.kind = ActKind::Evict;
        a.layer = d.layer;
        a.expert = d.expert;
        a.value = d.score;
        a.distance = 1;
        a.guessed = d.explore;
        ++n_evi_buf;
    }
    std::sort(evicts_.begin(), evicts_.begin() + n_evi_buf, evict_outranks);

    // 5. Append the evicts the room allows, dropping any key a preload already claimed this tick.
    for (int i = 0; i < n_evi_buf && n_pre_ + n_evi_ < room; ++i) {
        const Action& e = evicts_[(std::size_t) i];
        bool conflict = false;
        for (int k = 0; k < n_pre_; ++k) {
            if (same_key(scratch_[(std::size_t) k], e)) {
                conflict = true;
                break;
            }
        }
        if (conflict) continue;
        scratch_[(std::size_t) (n_pre_ + n_evi_)] = e;
        ++n_evi_;
    }

    const int total = n_pre_ + n_evi_;
    for (int i = 0; i < total; ++i) out[i] = scratch_[(std::size_t) i];
    // HYPER_QWEN4_CACHE_DECAY: at the cadence, one re-rank of the near layers on the decayed usage score, after
    // the normal block and never on a key it already named.  Off, this is one bool test and the same output.
    if (decay_due && out && room > total)
        return total + decay_round(t, out + total, room - total, out, total);
    return total;
}

int Conductor::decay_round(const Tick& t, Action* out, int cap, const Action* existing, int n_existing) const {
    if (!decay_on_ || !t.resident || !out || cap <= 0 || t.n_layer <= 0 || t.n_expert <= 0) return 0;
    // The layers this tick can speak about: the one just routed and every lookahead view.  Bounded, so the
    // score scan is O(near layers * experts) once a cadence, never per token.
    int layers[6];
    int n_layers = 0;
    const auto add_layer = [&](int l) {
        if (l < 0 || l >= t.n_layer) return;
        for (int i = 0; i < n_layers; ++i)
            if (layers[i] == l) return;
        if (n_layers < 6) layers[n_layers++] = l;
    };
    add_layer(t.layer);
    for (int v = 0; v < t.n_views && v < 5; ++v) add_layer(t.views[v].layer);

    int n = 0;
    for (int li = 0; li < n_layers && n + 2 <= cap; ++li) {
        const int layer = layers[li];
        const std::size_t base = (std::size_t) layer * (std::size_t) t.n_expert;
        int hot = -1, cold = -1;
        float hs = 0.f, cs = 0.f;
        for (int e = 0; e < t.n_expert; ++e) {
            // Guard: an expert the near layers are committed to read is neither a victim nor a reason to move.
            if (in_read_set(t, layer, e)) continue;
            const bool resident = t.resident[base + (std::size_t) e] != 0;
            const float s = brain_.decay_use(layer, e);
            if (!resident) {
                if (s > hs) {
                    hs = s;
                    hot = e;
                }
            } else if (cold < 0 || s < cs) {
                cs = s;
                cold = e;
            }
        }
        if (hot < 0 || cold < 0 || hot == cold) continue;
        // The saving must beat the copy: the hotter expert's decayed score over the colder resident's by the
        // same margin the rating path uses, so a swap is only made when it pays for the bytes it moves.
        if (!(hs > cs * kDecayMargin)) continue;
        Action a;
        a.kind = ActKind::Preload;
        a.layer = layer;
        a.expert = hot;
        a.value = hs;
        a.distance = 1;
        a.guessed = false;
        Action b;
        b.kind = ActKind::Evict;
        b.layer = layer;
        b.expert = cold;
        b.value = cs;
        b.distance = 1;
        b.guessed = false;
        bool dup = false;
        for (int i = 0; i < n_existing && !dup; ++i) dup = same_key(existing[i], a) || same_key(existing[i], b);
        for (int i = 0; i < n && !dup; ++i) dup = same_key(out[i], a) || same_key(out[i], b);
        if (dup) continue;
        out[n++] = a;   // the preload first, the evict it funds last: one swap a layer a cadence
        out[n++] = b;
    }
    return n;
}

Brain& Conductor::brain() { return brain_; }

int Conductor::last_depth() const { return depth_; }

int Conductor::live_depth() const { return live_depth_; }

// The depth controller: the lead time sets the bound (how many 0.25 ms layers fit), the rolling precision
// moves the live depth inside it with hysteresis.  At most one move a layer.
void Conductor::update_live_depth(double layer_ms) {
    if (layer_ms > 0.0) live_lead_ms_ = layer_ms;
    const double lead = live_lead_ms_ > 0.0 ? live_lead_ms_ : 0.25;
    int bound = (int) std::floor(lead / 0.25);
    if (bound < 1) bound = 1;
    if (bound > 4) bound = 4;
    if (!live_depth_init_) {
        live_depth_ = bound;
        live_depth_init_ = true;
        return;
    }
    // The lead bound is a ceiling, not a target: a shorter lead trims the depth in one step.
    if (live_depth_ > bound) {
        live_depth_ = bound;
        return;
    }
    const float prec = brain_.precision();
    if (prec < 0.5f) {
        if (live_depth_ > 1) --live_depth_;
    } else if (prec > 0.8f && live_depth_ < bound) {
        ++live_depth_;
    }
}

// One preload is 0.25 ms of copy; lead_ms * threads is the copy service this layer can spend; the
// predicted mass says how many preloads are actually worth it.  Pure arithmetic, no I/O.
int Conductor::budget() const {
    const double lead = live_lead_ms_ > 0.0 ? live_lead_ms_ : 0.25;
    const int threads = reader_threads_ > 0 ? reader_threads_ : 1;
    const double slots = (lead * (double) threads) / 0.25;
    int b = slots > 0.0 ? (int) std::floor(slots) : 0;
    const float mass = brain_.predicted_sum();
    const int want = mass > 0.f ? (int) std::ceil(mass) : 0;
    if (b > want) b = want;
    return b < 0 ? 0 : b;
}

void Conductor::set_reader_threads(int threads) { reader_threads_ = threads > 0 ? threads : 1; }

int Conductor::last_preloads() const { return n_pre_; }

int Conductor::last_evicts() const { return n_evi_; }

void Conductor::set_seed(unsigned long long seed) { brain_.set_seed(seed); }

// This layer's routed hits into the pass buffer.  One write a hit; the fingerprint itself is built once, when the
// pass ends.  The weight is the router weight the caller could not supply (Tick carries ids only), so every hit
// enters at 1 and the rank decay inside build_signature() supplies the ordering.
void Conductor::activation_observe(const Tick& t, int rows, int per_row) {
    if (!t.ids || rows <= 0 || per_row <= 0) return;
    const std::size_t cap = hits_.size();
    const int n = rows * per_row;
    for (int i = 0; i < n && (std::size_t) n_hits_ < cap; ++i) {
        RoutedHit& h = hits_[(std::size_t) n_hits_++];
        h.layer = t.layer;
        h.expert = t.ids[i];
        h.weight = 1.f;
    }
}

// Once a pass: build the request's fingerprint from the routed experts of every layer it saw, push it into the
// iteration matrix, and report a repeat on the engine's own request line.  The matrices cannot change an answer:
// the only thing a detection moves is the draft window (Engine::propose_window), never a logit.
void Conductor::activation_pass_end() {
    last_sig_ = build_signature(hits_.data(), n_hits_);
    n_hits_ = 0;
    iters_.push(last_sig_);
    ++pass_of_request_;
    loop_risk_ = iters_.repeat_score();
    if (!loop_cut_ && iters_.is_loop()) {
        loop_cut_ = true;   // one guess a pass for the rest of this request, never a different answer
        std::fprintf(stderr, "hyper: qwen4 loop risk %.2f\n", loop_risk_);
    }
    // The request's first pass names what a similar request cost: start the next pass at that depth.  Nothing is
    // remembered until the request ends, so the matrix only ever holds finished requests.
    if (pass_of_request_ == 1) {
        const Outcome* o = reqs_.expect(last_sig_);
        if (o && o->depth > 0) {
            seed_depth_ = o->depth < 1 ? 1 : (o->depth > 4 ? 4 : o->depth);
            seed_pending_ = true;
        }
    }
}

void Conductor::activation_request_end(float hit_rate, int depth) {
    if (!act_on_) return;
    if (last_sig_.norm() > 0.f) {
        Outcome o;
        o.hit_rate = hit_rate > 0.f ? hit_rate : 0.f;
        o.decode_tps = 0.f;   // the conductor is not given the clock; a zero is "unknown", not a measurement
        o.depth = depth < 0 ? 0 : (depth > 4 ? 4 : depth);
        reqs_.remember(last_sig_, o);
    }
    iters_.clear();
    n_hits_ = 0;
    pass_of_request_ = 0;
    seed_depth_ = 0;
    seed_pending_ = false;
    loop_cut_ = false;
    loop_risk_ = 0.f;
    last_sig_ = Signature{};
}

}  // namespace hyper::expert_brain
