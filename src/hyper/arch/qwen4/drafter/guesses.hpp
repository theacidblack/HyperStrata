// src/hyper/arch/qwen4/drafter/guesses.hpp - a round's guesses from the draft block: whether it is asked, and how many join the window.
//
// A round feeds the token the model wrote and, when they pay, guesses at what follows it (Engine::window).  The
// block guesses, each guess from the one before.  A guess joins the window while the window is then expected to
// write more tokens a millisecond.  The chance that the guesses up to it are all right is the product of the
// block's own, and what a token more costs is what the rounds so far have measured: what a round takes, by the
// tokens of its window, and what asking the block takes.
//
// A length the rule gives up is not run, and a block that is not asked takes no time, so a time that once stopped
// the guesses was never measured again: one slow stretch ended the guessing for the rest of an answer.  The
// stretch can be a busy machine, or the first answer after a start, when the model's pages still come from the
// disk.  So a time older than kFresh rounds is not believed.  Until its length is run again a token more counts
// as the policy counts one it has not seen, and asking as free, and the time measured then stands as it is.  A
// round among fresh ones counts for twice the time before it at most, so one stall moves a time by a tenth.
//
// Nothing here knows the model or the engine.
#pragma once

#include "spec/draft_policy.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace hyper {

// Whether asking the block pays at all.  A guess costs a run of the block before it is known to be worth a
// window, and a window costs more the less its layers' matrices like several tokens at once, so with some
// models, or with most experts on the CPU, an answer is written faster without the block.  The tokens a
// millisecond of the rounds that asked it and of the rounds that did not are compared, and the side that is
// behind still gets a round now and then, so that it stays measured; its few rounds each count for more, so
// that both sides remember about as long a stretch of the answer.  How often depends on what the round
// costs.  The block behind is asked every 8th round: that costs little, and a stretch of text it guesses
// badly ends.  A round without the block costs the most where the block is far ahead: every 96th when it is
// more than a tenth ahead, else every 24th.  The block's first rounds are not counted: its windows are short
// until the policy has seen some.
struct Gate {
    double tokens[2] = {}, ms[2] = {};   // [asked]: sums that forget
    int seen[2] = {};
    long long rounds = 0;
    bool pays = true;
    // HYPER_SPEC_FIXED=1: the block is asked whenever it may be.  No rate comparison and no round sampled
    // to keep the side behind measured: the decision is the same whatever the measured times were.
    const bool fixed = std::getenv("HYPER_SPEC_FIXED") != nullptr;

    bool ask() {
        ++rounds;
        if (fixed) return true;
        if (seen[1] < 16) return true;
        if (seen[0] < 4) return false;
        const double with = tokens[1] * ms[0], without = tokens[0] * ms[1];   // the two rates, over one divisor
        pays = with >= without;
        return rounds % (!pays ? 8 : with > 1.1 * without ? 96 : 24) == 0 ? !pays : pays;
    }
    void saw(bool asked, int n, double round_ms) {
        if (++seen[asked] <= 8 && asked) return;
        const double keep = asked == pays ? 0.97 : 0.7;
        tokens[asked] = tokens[asked] * keep + n;
        ms[asked] = ms[asked] * keep + round_ms;
    }
};

// The MTP draft depth is a gearbox on a clock, not a per-pass rule (owner decision 2026-12-09, extended
// 2026-12-10): the base is 1, then 2, and every gear above 2 is an upside gear tried only while acceptance is
// high and the answer is not getting slower.  The ceiling is the verify window itself (DraftPolicy::kMaxT = 8
// rows, window_budget.hpp kWindowMax): the gear climbs one step a 2-second period, so depth 8 is reached only
// after sustained high acceptance at a rate that did not fall, and steps back down the moment either fails.
// It never jumps: one gear a period in either direction, so a burst cannot walk the depth between tokens.
// The clock is 2 seconds of generation: judging every pass makes the gear chase the last guess, judging every
// turn hides a workload that changed inside an answer.
namespace spec {

inline constexpr double kGearPeriodS = 2.0;      ///< the decision clock: at most one gear change a period
inline constexpr double kGearRise = 0.75;        ///< 1 -> 2: the kept share of the rows proposed that says it pays
inline constexpr double kGearHigh = 0.85;        ///< 2 and up -> one more: the high share an upside gear must earn
inline constexpr double kGearDrop = 0.55;        ///< under this kept share a gear goes down one step
inline constexpr double kGearRateSlack = 0.98;   ///< "did not fall": within 2 percent of the window before it
inline constexpr int kGearCeil = 8;              ///< the verify window's row cap (DraftPolicy::kMaxT)

/// One tick of the gearbox, pure so a host test drives it with a history and no engine.  `kept_share` is the last
/// window's accepted rows over its proposed rows; `rate` is that window's own decode rate (kept tokens a second)
/// and `prev_rate` the window before it (0: none yet, so no fall can be read).  A low kept share always steps down
/// one gear.  The climb from 1 needs the rise share; every climb above 2 (2 -> 3, 3 -> 4, ..., 7 -> 8) needs both
/// the high share and a rate that did not fall, because a row that writes slower than the gear below it has already
/// lost whatever it guessed right.  A rate fall blocks the climb out of 2 (it holds at the proven gear) and steps
/// an upside gear (>= 3) down one the moment it is seen.
inline int draft_gear_tick(int depth, int ceiling, double kept_share, double rate, double prev_rate) {
    const int ceil = std::clamp(ceiling, 1, kGearCeil);
    depth = std::clamp(depth, 1, ceil);
    const bool fell = prev_rate > 0.0 && rate < kGearRateSlack * prev_rate;
    int next;
    if (depth > 1 && kept_share < kGearDrop) next = depth - 1;              // acceptance stopped paying
    else if (depth == 1) next = kept_share >= kGearRise ? 2 : 1;            // the rise out of the base gear
    else if (depth == 2) next = (!fell && kept_share >= kGearHigh) ? 3 : 2; // climb blocked by a fall: hold at 2
    else if (fell) next = depth - 1;                                        // upside gear: down the moment the rate falls
    else next = kept_share >= kGearHigh ? depth + 1 : depth;                // climb one, earn the next next period
    return std::clamp(next, 1, ceil);   // the request's own ceiling binds every gear, including the rise out of 1
}

}  // namespace spec

class Guesses {
public:
    static constexpr int kFresh = 32;             ///< the rounds for which a time is believed
    /// A token more, of a token alone, where it is not measured: the step of the policy's shape (draft_policy.cpp).
    static constexpr double kUnmeasured = 0.35;

    Gate gate;

    /// A round begins.  `blocks`: the block may be asked in it.  `depth`: the window's tokens while
    /// HYPER_SPEC_FIXED is set; every guess the window allows is then taken, so the decisions and the row counts
    /// are the same whatever the measured times were.  Returns whether it is asked at all.
    bool begin(bool blocks, const spec::DraftPolicy& policy, int depth = spec::DraftPolicy::kMaxT) {
        ++round_;
        blocks_ = blocks;
        asked_ = 0;
        np_ = 0;
        sure_ = tokens_ = 1.0;
        fixed_depth_ = std::max(1, depth);
        one_ = at_[1] ? ms_[1] : policy.cost_ms(1);   // a token alone is the measure, old or not
        return blocks && gate.ask();
    }

    /// Whether the block is asked for a guess more, the window having n of them.
    bool wants(int n) {
        const int to = n + 2;   // the window's tokens with this guess
        more_ = knows(to) ? std::clamp((ms_[to] - round_ms(to - 1)) / one_, 0.2, 0.8) : kUnmeasured;
        if (fixed_) return to <= fixed_depth_;   // room in the window, no cost comparison
        // asking takes time too: not when a guess the block were sure of would not pay for it
        const double ask = measured_ && fresh(asked_at_) ? ask_ms_ : 0.0;
        return sure_ * round_ms(to - 1) > tokens_ * (more_ * one_ + ask);
    }

    /// The block's guess after n others, right with probability p; asking took `ms`.  Returns whether it joins
    /// the window.
    bool takes(int n, double p, double ms) {
        ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ms, 2.0 * ask_ms_) - ask_ms_) : ms;
        asked_at_ = round_;
        ++asked_;
        if (np_ < spec::DraftPolicy::kMaxT) p_[np_++] = p;
        sure_ *= p;
        if (fixed_) {
            if (n + 2 > fixed_depth_) return false;   // still record the measurement above, for the trace
            tokens_ += sure_;
            return true;
        }
        if (sure_ * round_ms(n + 1) <= tokens_ * more_ * one_) return false;
        tokens_ += sure_;
        return true;
    }

    /// The round is over: a window of t tokens wrote `wrote` of them in `ms`.  Returns the time as it counts,
    /// which is the policy's too: none for a round that recorded launches, which took many rounds' time.
    double end(int t, int wrote, double ms, bool recorded) {
        if (recorded) return 0.0;
        t = std::clamp(t, 1, spec::DraftPolicy::kMaxT);
        if (knows(t)) ms = std::min(ms, 2.0 * ms_[t]);
        ms_[t] = knows(t) ? ms_[t] + 0.1 * (ms - ms_[t]) : ms;
        at_[t] = round_;
        measured_ = true;
        if (blocks_) gate.saw(asked_ > 0, wrote, ms);
        if (trace_) {
            std::fprintf(stderr, "spectrace round %lld t %d wrote %d asked %d ms %.2f one %.2f more %.2f ask %.2f "
                                 "sure %.3f tokens %.3f p", round_, t, wrote, asked_, ms, one_, more_, ask_ms_, sure_,
                         tokens_);
            for (int i = 0; i < np_; ++i) std::fprintf(stderr, " %.3f", p_[i]);
            std::fprintf(stderr, "\n");
        }
        return ms;
    }

    /// This round's guesses' probabilities, for the cost-aware window (N4, spec/cost_window.hpp): the
    /// probability of the guess that was asked at place i, and how many were asked.
    const float* probs() const { return p_; }
    int prob_n() const { return np_; }

private:
    bool fresh(long long at) const { return at && round_ - at <= kFresh; }
    bool knows(int t) const { return fresh(at_[t]); }
    // what a round with a window of t tokens takes: as measured, or a token more than the next shorter one
    double round_ms(int t) const { return t <= 1 ? one_ : knows(t) ? ms_[t] : round_ms(t - 1) + kUnmeasured * one_; }

    // HYPER_SPEC_FIXED=1: every guess the window allows is taken, so a round's decisions do not depend on the
    // measured times.  Off by default: the cost rules above stand as they were.
    const bool fixed_ = std::getenv("HYPER_SPEC_FIXED") != nullptr;
    int fixed_depth_ = spec::DraftPolicy::kMaxT;     // the window's tokens this round (begin())
    long long round_ = 0;                            // the first is 1
    double ms_[spec::DraftPolicy::kMaxT + 1] = {};   // a round's time by its window's tokens
    long long at_[spec::DraftPolicy::kMaxT + 1] = {};   // the round that time is of; 0: none yet
    double ask_ms_ = 0.0;                            // what one guess of the block takes
    long long asked_at_ = 0;
    bool measured_ = false;                          // some round's time is known: asking can be weighed against it
    // HYPER_SPEC_TRACE=1: one line a round with what the gate weighed.  Off by default; a probe, not a clock.
    const bool trace_ = std::getenv("HYPER_SPEC_TRACE") != nullptr;
    float p_[spec::DraftPolicy::kMaxT] = {};         // this round's per-guess confidence, for that line (float: probs() hands it to the cost window, which takes const float*)
    int np_ = 0;
    // of the round
    bool blocks_ = false;
    int asked_ = 0;
    double one_ = 1.0, more_ = kUnmeasured, sure_ = 1.0, tokens_ = 1.0;
};

}  // namespace hyper
