// src/hyper/arch/qwen4/runtime/cli/session.hpp - the session's shared declarations.
//
// Session, the sampler and the lookup gate are reached by three units after the split: the serve
// loop (serve.cpp), the one-prompt run and main() (main.cpp), and this unit (session.cpp).  Their
// definitions live here, one copy, so all three see the same shape.  A member that is not a
// template is defined once, in session.cpp; generate() is a template and is defined here.
#pragma once

#include "runtime/cli/cli.hpp"
#include "cache/cache_policy.hpp"
#include "cache/conversations.hpp"
#include "runtime/engine.hpp"
#include "runtime/dev_env.hpp"
#include "runtime/dev_steps.hpp"
#include "runtime/subsystem_log.hpp"
#include "drafter/guesses.hpp"
#include "drafter/qwen4_mtp.hpp"
#include "spec/draft_policy.hpp"
#include "spec/cost_window.hpp"
#include "spec/suffix_drafter.hpp"
#include "runtime/logit_guard.hpp"
#include "vision/vision.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef HYPER_VERSION
#define HYPER_VERSION "dev"
#endif

using hyper::CacheOptions;
using hyper::Conversations;
using hyper::Engine;
using hyper::Guesses;
using hyper::VisionEncoder;
using hyper::cli::CacheFlags;
using hyper::cli::Sampling;

using Clock = std::chrono::steady_clock;

// A stop request from the OS: Ctrl+C (or a console close) on Windows, SIGINT/SIGTERM elsewhere.  The handler only
// sets this flag; the serve loop checks it between requests and leaves by the QUIT path, so save_profile() still
// runs.  Nothing here touches the protocol.  One flag for main.cpp's handler and serve.cpp's stdin thread.
inline std::atomic<bool> g_stop_requested{false};

inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// The most tokens of a window whose guesses are the block's: the token the model has and three guesses, each
// from the one before.  A repeat of the conversation may fill a longer window (Options::window), and so may a
// model whose guesses come together (Engine::guesses_at_once()).
constexpr int kBlockWindow = 4;

// A window longer than that is for a copy: a repeat of the conversation whose match is this many tokens or more.// A repeat of a few tokens is in any text, and what followed it there is seldom what follows here for long.
constexpr int kCopyMatch = 8;

// DMTP (TODO.md R3, slice 1): Poly's --dmtp / Basalt's --drafter dmtp, a separate-file block
// drafter that proposes T2..T7 behind the MTP's T1 in one 8-row block forward, from taps of
// several target layers (RAW/ref/qwen4-upstream-2026-12-10/dmtp-vs-ours.md).  The arm is the
// exact word "1" and off; this engine holds none of the pieces yet, so the word only arms the
// seam in generate() and today's block-40 chain drafts either way.  The rule is the same one
// drafter/qwen4_mtp.hpp's dflash2_armed() keeps, and it lives here because the session seam is
// the arm's first landing.
inline bool dmtp_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
inline bool dmtp_enabled() {
    static const bool on = dmtp_armed(std::getenv("HYPER_QWEN4_DMTP"));
    return on;
}

// Head-subset prob gate (TODO.md R8; RAW/ref/qwen4-upstream-2026-12-10/head-subset-prob-design.md
// option (c)): a subset draft's reported prob is normalised inside <=33 rows, so it is inflated
// against the full head.  HYPER_QWEN4_SUBSET_PROB_GATE=1 (exact word "1" only, off by default)
// stops that prob reaching session pricing while the subset is on (head_subset_enabled(), the
// one cached reader in drafter/qwen4_mtp.hpp): the cost chain and spec-cost prob learning are
// skipped and takes() gets a neutral 1.0 for p > 0.  Unset, or the subset off, keeps today's
// calls byte for byte.  The prob never reaches a sampler either way, so no token can change.
inline bool subset_prob_gate_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
inline bool subset_prob_gate_enabled() {
    static const bool on = subset_prob_gate_armed(std::getenv("HYPER_QWEN4_SUBSET_PROB_GATE"));
    return on;
}
inline bool subset_prob_gated() {
    return subset_prob_gate_enabled() && hyper::qwen4::head_subset_enabled();
}

// With batch slots a prompt is read in pieces: between two, a BYIELD can stop the read and the slots write for half
// the time the piece took.  A piece is a call (max_rows()) while slots write, so that they are not held up long,
// and this many calls while none does, as Hyper's engine reads its chunks.
constexpr int kPiece = 8;

// A request's pictures: hyper-vision's records (tools/vision/hyper_vision.cpp), one after the other in the
// order of the prompt.
struct Pictures {
    std::vector<float> rows;
    std::vector<hyper::Image> at;
};

// llama.cpp's sampler chain in its default order: penalties, top-k, top-p, min-p, temperature, then the draw.
class Sampler {
public:
    int pick(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
             std::mt19937_64& rng);

    /// The last pick saw a NaN or an infinity in the logits it would draw from.
    bool nonfinite() const;

    /// Whether pick() would penalize from history: the fused device pick (engine.window_fused) cannot
    /// see history, so a penalizing request keeps the host sampler.
    static bool penalizes_for(const Sampling& s) { return penalizes(s); }

private:
    struct Cand {
        float logit;
        int id;
    };

    static bool penalizes(const Sampling& s);

    // on pen_, the logits' copy
    void penalize(const Sampling& s, const std::vector<int32_t>& history);

    void softmax();

    // The k best of a row, in one traversal, filling cand_ in the order the tail reads (logit down, id
    // up).  frontier_scan is the one-pass default; frontier_heap is the heap it replaced, kept behind
    // HYPER_QWEN4_HOST_PATH=0 as the control.  Both return true for a row of poison (a NaN or a +inf).
    static bool by_logit(const Cand& a, const Cand& b);
    bool frontier_scan(const float* logits, int n_vocab, std::size_t k);
    bool frontier_heap(const float* logits, int n_vocab, std::size_t k);

    std::vector<Cand> cand_;
    std::vector<float> pen_;
    std::vector<float> sel_logits_;   // cand_'s logits in order, for the non-finite check
    bool nonfinite_ = false;   // the last pick saw a NaN or an infinity in the logits it would draw from
    std::vector<double> p_;
    std::unordered_map<int32_t, int> seen_;
};

// Whether the repeat lookup still pays, over the rounds of one request (Session::generate()).  A lookup round is
// priced against a token alone: every accepted guess is one model pass the answer did not need, and the round's
// measured time over that one pass is what the wider window and the proposal cost.  Over the last kWindow lookup
// rounds (the rounds that verified repeat guesses) the passes saved must cover that extra time; when they do not,
// or when the whole window takes no guess at all, the repeat is not asked again and the round evaluates one token,
// as a round with no guesses does.  kCooldown rounds later one proposal is let through, and every request starts
// fresh, so a workload that changes turns the guesses back on.  The state lives in this process only.
struct LookupGate {
    static constexpr int kWindow = 32;     // lookup rounds the verdict is taken over
    static constexpr int kAtLeast = 8;     // of them before the guesses can be turned off
    static constexpr int kTimed = 4;       // of them timed before the times can turn them off
    static constexpr int kCooldown = 64;   // decode rounds with no proposal before one is tried again

    bool on = true;                        // the repeat may be asked this round
    bool announced = false;                // this run has said which way it is
    int off_for = 0;                       // decode rounds since the guesses were turned off
    // HYPER_SPEC_FIXED=1: the repeat is never turned off on measured time; the ring is still filled.
    const bool fixed = std::getenv("HYPER_SPEC_FIXED") != nullptr;
    int head = 0, used = 0;                // the ring's next slot, and the slots in it
    int offered = 0, accepted = 0;         // the window's guesses, and the accepted ones
    int timed = 0;                         // its rounds whose time was counted
    double saved = 0.0, spent = 0.0;       // ms of passes saved, and ms the rounds took over one pass
    int off_ring_[kWindow] = {}, acc_ring_[kWindow] = {};
    bool timed_ring_[kWindow] = {};
    double save_ring_[kWindow] = {}, spend_ring_[kWindow] = {};

    // A request begins: its rounds judge the guesses afresh.
    void begin_request();

    // A decode round is about to guess: whether the repeat is asked for its continuation.
    bool wants();

    // A round that verified `n_offered` repeat guesses, `n_accepted` of them taken, in `round_ms`; `one_ms` is a
    // token-alone round's measured time.  `timed_round` is false for a round that recorded launches, whose clock
    // is many rounds'.
    void saw(int n_offered, int n_accepted, double one_ms, double round_ms, bool timed_round);

private:
    void clear();
};

// The drafters' own settings.  They are separate systems: DRAFT is a separate draft head (a file), MTP is the
// model's own block, NGRAM is the suffix lookup.  A model runs one block at most, so DRAFT and MTP never both
// apply; NGRAM is independent of both.
struct SpecOpts {
    bool block = true;      // the block that guesses ahead (the model's MTP, or the draft head)
    bool ngram = true;      // the suffix lookup
    int mtp_guesses = 3;    // most tokens the block may guess in a round
    int ngram_guesses = 7;  // most tokens the suffix lookup may fill
    int ngram_match = 3;    // shortest repeat worth proposing from
};

struct Session {
    Engine& engine;
    std::vector<int32_t> eos;
    CacheFlags flags;
    Conversations<Engine> kept;   // the conversation in the engine, and the parked ones
    Sampler sampler;
    std::mt19937_64 rng{std::random_device{}()};
    const std::vector<int32_t>* follow = nullptr;   // --follow: the answer's tokens, taken in place of the picks
    const float* picked_from = nullptr;             // the logits of the last token picked
    long long asked = 0, reused = 0;   // prompt tokens of every request, and those of them not read again
    // Guesses at the tokens to come, checked a window at a time (Engine::window).  They come from the block some
    // files carry for it (Engine::draft), and from the conversation: when the last tokens repeat an earlier stretch
    // of it, what followed there is the guess.  The policy learns from the windows so far, their hits and their
    // time, which of the two pays (drafter/draft_policy.cpp, drafter/suffix_drafter.cpp).
    int most;                             // the tokens of a window at most; 1: no guesses
    bool look;                            // guess from repeats
    int mtp_guesses;                      // the block's own depth
    int ngram_guesses;                    // the repeat's own depth
    hyper::spec::SuffixDrafter repeats;
    hyper::spec::DraftPolicy policy;
    LookupGate gate;                      // whether the repeat is asked at all: its guesses must pay (LookupGate)
    Guesses guesses;                      // whether the block is asked in a round, and for how many (guesses.hpp)
    int piece_calls = kPiece;             // generate()'s pieces when it is given `between`
    std::string pinned;                   // --pinned-session: the file serve() pins before its first request
    bool block_on;                        // the block may be asked this request
    // HYPER_DEV_LOG=1: the developer line's two clock reads a round (drafter) and one an
    // accepted step (its histogram) run; nothing else in generate() changes.
    bool dev_log = false;
    // HYPER_SPEC_FIXED=1: the window's width and drafter are fixed by the proposal, never by measured time.
    const bool spec_fixed = std::getenv("HYPER_SPEC_FIXED") != nullptr;

    Session(Engine& e, std::vector<int32_t> eos_ids, const CacheFlags& f, const SpecOpts& s);

    static CacheOptions with_floor(const CacheFlags& f);

    bool is_eos(int32_t t) const;

    struct Result {
        int64_t produced = 0, resume = 0, read = 0;
        int64_t gave_way = -1;   // where `between` stopped the read
        int64_t guessed = 0, guessed_right = 0;
        int64_t look_offered = 0, look_accepted = 0, look_steps = 0;   // the repeat lookup's own work
        double prompt_ms = 0, decode_ms = 0;
        const char* finish = "length";
        // The developer line's own counters, filled only when dev_log is on.
        double draft_ms = 0;                       // time in the drafter, two reads a round
        int64_t accept[9] = {};                    // verified steps that accepted k extra tokens
        int64_t verify_rows = 0;                   // rows of every verify pass, summed
        hyper::DevSteps steps;              // one duration per decode step, for the histogram
    };

    // Reads the prompt and generates.  on_token gets every token, the end-of-sequence one included.  The rows of
    // the prompt's pictures have ids below zero (take_pictures()); `pad` is the token they stand in for.
    // `between`, when given, reads the prompt in pieces of piece_calls calls and is asked after each but the last
    // one, with where the read is: false stops it there, as a cancel does, and the conversation holds what was read.
    template<class OnToken, class OnProgress>
    Result generate(const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, int64_t turn_at,
                    int64_t max_new, const Sampling& s, const std::atomic<bool>& stop, OnToken on_token,
                    OnProgress on_progress, const std::function<bool(int64_t)>* between = nullptr);
};

template<class OnToken, class OnProgress>
Session::Result Session::generate(const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, int64_t turn_at,
                    int64_t max_new, const Sampling& s, const std::atomic<bool>& stop, OnToken on_token,
                    OnProgress on_progress, const std::function<bool(int64_t)>* between) {
    Result r;
    const int64_t n = (int64_t) ids.size();
    Clock::time_point t0 = Clock::now(), shown = t0;   // bringing a parked conversation back is prompt time
    // HYPER_READ_TIMING=1: one line with the prompt's phases, so a fixed cost is seen rather than guessed at.
    // Off by default and no clock is read when it is unset.
    const bool rt = std::getenv("HYPER_READ_TIMING") != nullptr;
    double t_setup = 0, t_before = 0, t_read = 0, t_last = 0;
    engine.images(pictures.at.data(), (int) pictures.at.size());
    r.resume = kept.resume(ids);
    if (const size_t freed = engine.trim_kv(n)) {
        const int had = engine.cached_experts();
        engine.mind_vram();
        std::fprintf(stderr, "hyper: the attention caches gave back %.2f GiB that this request and the one "
                             "before do not reach; the expert cache %d -> %d experts\n",
                     double(freed) / double(1ull << 30), had, engine.cached_experts());
    }
    kept.turn_at(turn_at);
    asked += n;
    reused += r.resume;
    on_progress(r.resume, n, 0.0, true);
    // One stream per pass: a continuation pass (the thinking budget wrapped, or a recovery)
    // must not replay the previous pass's draws, which would redraw the loop it is escaping.
    if (s.seed != 0) rng.seed(s.seed + (unsigned long long) asked);
    if (rt) t_setup = ms_since(t0);   // resume, trim_kv, mind_vram, images: the part no token count explains

    // The last token goes in alone, for the logits that come with it.  The tokens before it go in as many at
    // a time as the engine takes.  A stretch of prompt without pictures goes in several calls' worth at once,
    // which the engine reads faster than the calls (read()), and the checkpoints due inside are the engine's
    // to write.  A stretch with a picture goes through read() too, for a family that says it reads picture
    // rows (reads_picture_rows()): those rows are a normal run in positions, KV rows and routing.  A family
    // that does not read them keeps a picture in eval() calls, one picture a call, up to the checkpoint.
    const bool pictures_any = !pictures.at.empty();
    std::vector<std::pair<int64_t, uint8_t*>> due;
    std::vector<Engine::Mark> marks;
    for (int64_t i = r.resume; i < n;) {
        if (stop.load()) {
            r.finish = "cancel";
            break;
        }
        const bool last = i == n - 1;
        const int64_t most = between ? (int64_t) piece_calls * engine.max_rows() : INT64_MAX;
        // How far the text from i runs: to the next picture's first row, or to the last token, which goes in
        // alone.  A stretch with a picture's row can go through read() only where the family reads them.
        int64_t picture_at = n;
        bool in_picture = false;
        for (const auto& im : pictures.at) {
            if (i >= im.at && i < im.at + im.n) in_picture = true;
            else if (im.at > i && im.at < picture_at) picture_at = im.at;
        }
        const int64_t text_run = in_picture ? 0 : std::min<int64_t>(picture_at, n - 1) - i;
        const bool text = !pictures_any || text_run >= engine.max_rows();
        // A text stretch keeps its runs exactly as before; a picture stretch reaches over the pictures only
        // for a family that reads them, and is one call of at most max_rows() otherwise.
        const bool read_stretch = !last && (text || engine.takes_picture_rows());
        const int64_t room = std::min<int64_t>({text ? text_run : n - 1 - i,
                                                read_stretch ? (int64_t) engine.max_read()
                                                             : (int64_t) engine.max_rows(),
                                                most});
        const int64_t m = last ? 1
                        : read_stretch ? room
                                       : engine.whole(i, kept.until_checkpoint(i, room));
        Clock::time_point tp = rt ? Clock::now() : Clock::time_point{};
        kept.before(i, last);
        if (rt) t_before += ms_since(tp);
        Clock::time_point tp2 = rt ? Clock::now() : Clock::time_point{};
        if (read_stretch) {
            kept.inside(i, m, due);
            marks.clear();
            for (const auto& d : due) marks.push_back({(int) d.first, d.second});
            // A long prompt is one read.  Between its layers the read says how far it is, and a request that
            // was stopped gives it up there: the conversation is then at its last checkpoint.
            const std::function<bool(int, int)> turn = [&](int done, int of) {
                if (stop.load()) return false;
                if (ms_since(shown) >= 500.0) {
                    on_progress(i + m * done / of, n, ms_since(t0), false);
                    shown = Clock::now();
                }
                return true;
            };
            if (!engine.read(ids.data() + i, (int) m, marks.data(), (int) marks.size(), &turn)) {
                kept.rewind();
                r.finish = "cancel";
                break;
            }
        } else {
            if (last) engine.end_read();   // the last token, as the answer's, with the whole expert cache
            engine.eval(ids.data() + i, (int) m, last);
        }
        if (rt) { if (last) t_last += ms_since(tp2); else t_read += ms_since(tp2); }
        kept.read(ids.data() + i, m);
        i += m;
        r.read += m;
        if (ms_since(shown) >= 500.0 || last) {
            on_progress(i, n, ms_since(t0), false);
            shown = Clock::now();
        }
        if (between && i < n - 1 && !(*between)(i)) {
            r.gave_way = i;
            r.finish = "cancel";
            break;
        }
    }
    engine.end_read();
    kept.prompt_was(n);
    r.prompt_ms = ms_since(t0);
    if (rt)
        std::fprintf(stderr,
                     "hyper: prompt phases: setup %.0f ms, before %.0f ms, read %.0f ms, last %.0f ms, "
                     "rest %.0f ms, total %.0f ms, %lld fresh\n",
                     t_setup, t_before, t_read, t_last, r.prompt_ms - t_setup - t_before - t_read - t_last,
                     r.prompt_ms, (long long) r.read);
    if (std::strcmp(r.finish, "cancel") == 0) return r;

    t0 = Clock::now();
    std::vector<int32_t> history = kept.seq();
    std::replace_if(history.begin(), history.end(), [](int32_t t) { return t < 0; }, pad);
    if (look) {
        repeats.reset();
        repeats.append(history.data(), history.size());
        gate.begin_request();
    }
    // A non-finite row is not a distribution taken from: end the answer, and drop the state it came from.
    // The row is already in pinned host memory when this runs: eval(), window() and draft() drain the copy
    // on their own stream, so pick() adds no card wait to the step; its cost is the host scan alone (about
    // 0.4 ms for 248,320 logits, one compare each in the one-pass sampler).
    const auto pick = [&](const float* logits) -> int32_t {
        picked_from = logits;
        if (follow && r.produced < (int64_t) follow->size()) return (*follow)[(size_t) r.produced];
        const int32_t id = (int32_t) sampler.pick(logits, engine.n_vocab(), s, history, rng);
        if (sampler.nonfinite()) r.finish = "nonfinite";
        return id;
    };
    const auto forgot_bad = [&] {
        kept.drop_all();   // every parked copy too: a retry must not resume from the state that failed
        try { engine.reset(); } catch (...) {}
    };
    // HYPER_SESSION_ROBUST (2026-12-10): guard against context-full crashes and non-finite recovery.
    // The context check is here in the main generate loop to prevent crashes at max_context boundary.
    const auto context_guard = [&] {
        if (engine.pos() >= engine.max_context()) {
            r.finish = "context-full";
            return false;
        }
        return true;
    };
    // Shows a token.  False when the answer ends with it.  The sink is called on this thread and before
    // anything else of the step: in the serve loop it is not a writer only, it binds the batch slots and
    // takes their step (and throws when one fails), so it must stay ordered with the engine's own calls.
    // Its bytes are one line and one flush; the detokenize and the socket write are the server's, outside
    // this binary.  A handoff to a worker would put an engine call and a throw on another thread for a
    // fraction of this file's host cost, so the sink stays here.
    const auto show = [&](int32_t t) {
        on_token(t);
        ++r.produced;
        history.push_back(t);
        if (look) repeats.append(t);
        if (is_eos(t)) r.finish = "stop";
        else if (stop.load()) r.finish = "cancel";
        else return r.produced < max_new;
        return false;
    };
    if (max_new > 0) {
        int32_t w[hyper::spec::DraftPolicy::kMaxT], d[hyper::spec::DraftPolicy::kMaxT];
        // MTP's depth is its own: the block may guess this many tokens, never more than the window.  The fixed
        // rule is the floor; with HYPER_QWEN4_ADAPT_WINDOW on (the default) the engine moves it by the rate its
        // passes have kept their guesses at (Engine::propose_window), and =0 hands back exactly the fixed rule.
        const int fixed_window =
            mtp_guesses < 0
                ? std::min(most, 4)   // auto: the gearbox seeds at 4 and moves 1..most from the measured rate
                : (engine.guesses_at_once() ? most : std::min(most, std::max(1, mtp_guesses + 1)));
        // The lookup's depth: 1..7 is an explicit choice, 0 is off, and -1 (--ngram-guesses auto, what a launcher
        // shows) sizes itself from the same measured accept rate the block uses, between one and the window.
        const int ngram_guesses_live = ngram_guesses < 0
                                           ? std::min(most, std::max(1, engine.propose_window(std::min(most, 4))))
                                           : ngram_guesses;
        const int ngram_window = ngram_guesses_live > 0 ? std::min(most, std::max(1, ngram_guesses_live + 1)) : 0;
        int32_t t = pick(engine.logits());   // picked, and not shown yet
        if (std::strcmp(r.finish, "nonfinite") == 0) forgot_bad();
        while (std::strcmp(r.finish, "nonfinite") != 0 && show(t) && context_guard()) {
            // This pass's proposal depth: the fixed rule, moved by the rate the passes so far have kept their
            // guesses at (one decision a pass, never a token; the arm off hands back the fixed number).
            const int block_window = std::min(most, engine.propose_window(fixed_window));
            // HYPER_DEV_LOG=1: this step's duration, recorded on every exit (continue, break or the end).
            // Off by default; two clock reads a step, never a token.
            struct StepClock {
                const bool on;
                const Clock::time_point t0;
                hyper::DevSteps* out;
                explicit StepClock(hyper::DevSteps* o) : on(o != nullptr), t0(on ? Clock::now() : Clock::time_point{}), out(o) {}
                ~StepClock() { if (on) out->add(ms_since(t0)); }
            } step_clock(dev_log ? &r.steps : nullptr);
            // t goes into the model now, and with it guesses at what follows when there are any that pay
            const Clock::time_point round = Clock::now();
            // t is chosen: a unit that reads the token's table row from storage starts that read here, so the
            // guess below covers it.  Advisory; the read still happens at the layer if a unit ignores it.
            engine.prefetch_token(t);
            const bool room = engine.pos() + most <= engine.max_context();
            const bool propose = look && room && gate.wants();
            // The suffix lookup proposes up to its own depth, never the block's.
            const int offered = propose ? repeats.propose(ngram_window - 1, w + 1) : 0;
            const int match = repeats.last_match();
            // A repeat of a few tokens is in any text; its continuation is only trusted inside the short cap.
            const int widest = std::min(most, match >= kCopyMatch ? ngram_window
                                                                 : std::min(ngram_window, kBlockWindow));
            const int k = std::min(offered, widest - 1);
            // A repeat that fills the window, from a match of a length that has been right nine times in ten,
            // is taken as it is: the block would mostly say the same, and asking it takes time.  Otherwise the
            // block guesses, each guess from the one before, while a guess more pays (Guesses).
            // HYPER_SPEC_FIXED: neither the confident-repeat rule nor the policy's learned choice weighs in;
            // the block's window is the one the file allows, so a round's rows do not depend on measured time.
            const bool blocks =
                block_on && room && (spec_fixed || !(k == widest - 1 && policy.lookup_rate(match) >= 0.9));
            const bool ask = guesses.begin(blocks, policy, block_window);
            // N4 (HYPER_QWEN4_SPEC_COST, on by default; only 0/off/no disarm it): the cost-aware chain.  Each
            // draft is priced the moment its probability is known, and the chain runs on only while one or two
            // more drafts could still beat the best width seen.  Off, `chain` is never touched and the round is
            // the acceptance-only gear's.
            hyper::spec::ChainState chain;
            // (c) gated: arm && subset on (subset_prob_gated()); a subset prob prices nothing.
            const bool gated_subset = subset_prob_gated();
            const bool cost_chain = engine.spec_cost() && ask && !spec_fixed && !gated_subset;
            // the round's time, as the policy counts it: a window of `in` tokens wrote n of them
            const auto count = [&](int in, int n) {
                return guesses.end(in, n, ms_since(round), engine.took_record());
            };
            hyper::spec::DraftPolicy::Pick use;
            int n_d = 0;   // the guess slots the block actually wrote this round
            if (spec_fixed) {
                // the widest proposal the repeat made, else the block's full window: no time comparison
                use.lookup = k > 0;
                use.t = use.lookup ? 1 + k : (ask ? block_window : 1);
            } else {
                use = policy.choose(1, k, match);
            }
            const Clock::time_point draft_t0 = dev_log ? Clock::now() : Clock::time_point{};
            // DFlash2 seam (HYPER_QWEN4_DFLASH2=1, off by default; TODO.md R2 slice 1): asked here,
            // where this round always takes today's block-40 MTP draft, and falls through to it
            // unchanged until the missing pieces land: (1) a separate-file loader for the 81-tensor
            // pack (today only the in-file blk.40 nextn tensors are read, model/loader.cpp:391);
            // (2) the block-input tap capture - post-HC-mix xn_ at model/block.cpp:469, before the
            // branch at model/block.cpp:478 - in place of today's mtp_h_ copy (model/block.cpp:561);
            // (3) a parallel DFlash2 forward producing guesses+probs in one call (today's only
            // forward is block 40's, model/mtp.cpp:100, reached per guess from
            // runtime/engine/decode.cpp:1174); (4) its --draft-conf 0.35 product gate, whose unit
            // is not --mtp-min-p (drafter/qwen4_mtp.hpp:120-131), feeding guesses.takes()
            // (drafter/guesses.hpp:136); (5) the sm_75+ lane gate through platform/gpu_lane.hpp.
            // The batch path (runtime/engine/decode.cpp:719 draft_many) is a later slice.
            const bool dflash2_ask = hyper::qwen4::dflash2_enabled();
            if (dflash2_ask) {
                // No producer exists yet: armed or not, the loop below is the draft.
            }
            // DMTP seam (HYPER_QWEN4_DMTP=1, off by default; TODO.md R3 slice 1): asked at the same
            // draft-choice site as DFlash2, and falls through to today's block-40 chain until the
            // census's missing pieces land (RAW/ref/qwen4-upstream-2026-12-10/dmtp-vs-ours.md):
            // (1) no separate-file drafter loader - model/loader.cpp:391 reads only the in-file
            // blk.40 nextn tensors; (2) no multi-layer tap capture - today's one tap is mtp_h_ at
            // model/block.cpp:561; (3) no 8-row bidirectional block forward - model/mtp.cpp:100
            // drafts one row a guess, reached from the draft call below; (4) no T1
            // conditioner, no selector walk, no mask ids; (5) no exact Leviathan acceptance --
            // today's rule is token equality further down; (6) no tap-fed drafter rings.
            const bool dmtp_ask = dmtp_enabled();
            if (dmtp_ask) {
                // No producer exists yet: armed or not, the loop below is the draft.
            }
            if (ask) {
                for (int32_t from = t; n_d < block_window - 1; from = d[n_d++]) {
                    // The drafter's own gate stops the chain until the cost rule takes it over (N4, below); its
                    // measurement is kept fresh either way, so the trace and its own estimator still read it.
                    const bool want = guesses.wants(n_d);
                    if (!cost_chain && !want) break;
                    float p = 0.f;
                    const Clock::time_point asked_at = Clock::now();
                    d[n_d] = engine.draft(from, n_d, &p);
                    // The guess's own PLE row, hashed with the guesses before it: the pool starts that read
                    // while the later guesses run, instead of at layer 1 of the verify window.
                    engine.prefetch_guess(d[n_d], n_d == 0 ? t : d[n_d - 1], n_d <= 1 ? t : d[n_d - 2]);
                    // (c) gated: only the confidence product is neutralised - ask_ms_ recording
                    // inside takes() is preserved; a min-p 0 passes through and ends the chain.
                    const bool taken = guesses.takes(n_d, (gated_subset && p > 0.f) ? 1.0f : p, ms_since(asked_at));
                    if (cost_chain) {
                        // N4: the cost rule decides the chain, not the drafter's own confidence alone.  A no says
                        // this draft closes it; the draft was written and is priced, and the width clamp below
                        // drops it from the window when the best width seen ended before it.
                        if (!engine.keep_draft(chain, n_d, p, block_window)) {
                            ++n_d;
                            break;
                        }
                    } else if (!taken) {
                        break;
                    }
                }
                if (!spec_fixed) use = policy.choose(1 + n_d, k, match);
                // N4: the cost-aware chain's own width, never wider than what it wrote or the gear proposed.
                if (cost_chain && !use.lookup)
                    use.t = std::clamp(chain.best_rows, 1, std::min(block_window, n_d + 1));
            }
            // The verify window is only what this round actually wrote: the block's guesses (n_d) or
            // the lookup's (k), and never wider than the gear that proposed them.  A slot past the
            // guesses is uninitialised stack, and a window wider than the gear gets no row from the
            // block; clamping here keeps both out of the KV store instead of verifying them.
            const int wrote = use.lookup ? k : n_d;
            const int gear = use.lookup ? ngram_window : block_window;
            const int cap = std::min(gear, wrote + 1);
            if (use.t > cap) use.t = cap;
            if (use.t < 1) use.t = 1;
            if (dev_log) r.draft_ms += ms_since(draft_t0);
            // A one-row round takes the window path too: keep() is the only feed into the gear
            // clock (note_pass_rows) and the MTP seam settle, so an eval-only branch starves
            // both and pins the gear at 1 forever after one bad pass.
            w[0] = t;
            if (!use.lookup) std::copy(d, d + use.t - 1, w + 1);
            // Every row of the window is hashed at layer 1, each with the window's own predecessors.  The
            // sampled token's row was queued at the sample, but a lookup window never calls draft() and no
            // window's rows past the guesses were queued: queue the rest now, before the pass, so layer 1
            // does not fault them serially.  Advisory, and the same arm as prefetch_token().
            engine.prefetch_window(w, use.t);
            // The fused lane (2026-12-10): when the sampler would take its plain path — no penalties
            // (history), no follow script — the card picks the window's rows itself (top-k included)
            // and only ids cross the bus.  HYPER_QWEN4_FUSED_PICK=0 is the host control arm; a split
            // card (next_) or an unallocated lane keeps it too.  The nonfinite arm is the row maximum:
            // the kernel reports a NaN/+inf row exactly as the host sampler's poison check does.
            static const bool fused_arm = [] {
                const char* v = std::getenv("HYPER_QWEN4_FUSED_PICK");
                return !(v != nullptr && v[0] == '0');
            }();
            const bool fused_pick = fused_arm && !follow && engine.fused_pick_ok() && !Sampler::penalizes_for(s);
            float uniforms[8];   // audit 2026-12-10: a window is at most kWindowMax rows; no heap round-trip a round
            if (fused_pick) {
                std::uniform_real_distribution<float> draw(0.f, 1.f);
                for (int i = 0; i < use.t; ++i) uniforms[i] = draw(rng);
                engine.window_fused(w, use.t, s.temperature, s.top_p, s.min_p, s.top_k, uniforms);
            } else {
                engine.window(w, use.t);
            }
            const auto pick_row = [&](int i) -> int32_t {
                if (fused_pick) {
                    if (!std::isfinite(engine.fused_pick_max(i))) r.finish = "nonfinite";
                    return engine.fused_pick(i);
                }
                return pick(engine.logits_of(i));
            };
            if (dev_log) r.verify_rows += use.t;
            // logits_of(i) is what follows w[i].  A guess that is what was picked has been through the model
            // already; the token an answer ends with is shown and never fed, as without guesses.
            int right = 0;
            bool more = true;
            t = pick_row(0);
            bool nf = std::strcmp(r.finish, "nonfinite") == 0;
            while (!nf && right < use.t - 1 && t == w[right + 1] && (more = show(t))) {
                t = pick_row(++right);
                nf = std::strcmp(r.finish, "nonfinite") == 0;
            }
            engine.keep(right + 1);   // settle the window before the state is dropped
            kept.read(w, right + 1);
            if (nf) { forgot_bad(); break; }
            if (dev_log) {
                const int accepted = right + (more ? 0 : 1);   // a guess that ends the answer is still right
                if (accepted <= 8) ++r.accept[accepted];
            }
            r.guessed += use.t - 1;
            r.guessed_right += right + (more ? 0 : 1);
            const double round_ms = count(use.t, right + 1);
            // N4: the round's own clock and the drafts' probabilities are the cost rule's evidence (off: one bool).
            // (c) gated: spec_cost_round stays (prob-free timing); spec_cost_probs is skipped.
            if (engine.spec_cost()) {
                engine.spec_cost_round(use.t, round_ms, engine.pos());
                if (!use.lookup && !gated_subset) engine.spec_cost_probs(guesses.probs(), guesses.prob_n(), right);
            }
            const double one_ms = policy.cost_ms(1);   // a token alone, as the policy has measured it
            policy.observe(use.lookup, use.t, right, match, round_ms);
            // a lookup window's passes saved against the round's time over one pass, for LookupGate
            if (use.lookup) {
                gate.saw(offered, right, one_ms, round_ms, round_ms > 0.0);
                r.look_offered += offered;
                r.look_accepted += right;
                ++r.look_steps;
            }
            if (!more) break;
        }
    }
    engine.adapt_request_end();   // one line a request: the rows the passes proposed and kept, and the window
    r.decode_ms = ms_since(t0);
    // A checkpoint at the end of the answer, in the same ring the prompt's checkpoints use: a next turn whose
    // prompt keeps the answer whole goes on from here in place of reading the answer again.  The answer's last
    // token is shown and never fed (show(), above), so this is the furthest place the engine holds; that token
    // is the one the next turn reads before its own.  Not after a cancel: what the engine has then is not the
    // answer the client saw.  after_answer() keeps the ring's count and the host's min-free rule.
    if (flags.after_answer && r.produced > 0 && std::strcmp(r.finish, "cancel") != 0 &&
        engine.pos() == (int64_t) kept.seq().size())
        kept.after_answer();
    return r;
}

// The serve loop (serve.cpp): the line protocol, the batch slots and the session files.
int serve(Session& ss, VisionEncoder* vision, const hyper::DevEnvInputs& env_in);

// A session file's conversation, pinned before the first request (session.cpp): --pinned-session and PIN.
std::string pin_session(Session& ss, const std::string& name, bool& io);

// SAVE and RESTORE between requests (session.cpp): the file's bytes, its hash and its refusals.
bool session_file(Session& ss, bool save, const std::string& name, bool batch);
