// src/hyper/arch/qwen4/experts/brain/expert_predictor.hpp - the tiny expert predictor, "MTP but for experts".
//
// The owner's design (2026-12-09): the tier manager must know the next layer's experts before the router asks,
// so the working set is already in VRAM.  It must be a transition model, not a neural net: expert choice is
// strongly correlated between adjacent layers and consecutive tokens, the router already scores all 256 experts
// a layer, and a count table costs microseconds while a forward pass costs a millisecond.
//
// For every layer pair (L, L+1) the predictor keeps a 256x256 table of how often an expert chosen at L was
// followed by an expert chosen at L+1.  It learns from the router's own picks (observe) and answers the next
// layer's most likely experts (predict).  No CUDA, no Engine, no model, no file I/O, and no allocation per call:
// the tables are sized once in the constructor, and every hot-path buffer is a member or the caller's array.
//
// Sizing: n_layer tables of 256x256 unsigned bytes, plus one 32-bit decay stamp a row.  For Qwen4's 40 trunk
// layers that is 40 * 65536 = 2,621,440 bytes of counts and 40 * 256 * 4 = 40,960 bytes of stamps (about
// 2.5 MiB).  One byte a cell is enough because a periodic halving keeps a cell near the current session and
// a saturated cell is only a capped belief, not a wrong answer.
//
// Decay: a row is halved lazily, when it is next touched after kPredictDecayEvery observations.  Halving the
// whole table would be a millisecond spike; halving only the rows a layer touches is at most 8 * 256 shifts.
//
// HYPER_QWEN4_EXPERT_PREDICT=0 disables it.  The compiled default lives in kEnvExpertPredictDefault alone so
// the parser, --defaults and this module can never disagree; unset or empty is the default.
#ifndef HYPER_QWEN4_EXPERTS_BRAIN_EXPERT_PREDICTOR_HPP
#define HYPER_QWEN4_EXPERTS_BRAIN_EXPERT_PREDICTOR_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace hyper::expert_brain {

/// Experts a layer routes among.  Qwen4's MoE is 256 experts, 8 routed a token; the table is square at that size.
inline constexpr int kPredictExperts = 256;

/// The default layer count the caller's table is sized for: Qwen4's 40 trunk blocks.  A caller may pass its own.
inline constexpr int kPredictDefaultLayers = 40;

/// Picks a single observe/predict call may feed.  Qwen4 routes at most 8 a token and a call is one token group;
/// the cap bounds the pairing work (8 * 8 increments) and is never a correctness limit for this model.
inline constexpr int kPredictMaxPicks = 16;

/// Predicted experts a single call may return.  The owner's band is 80-90 percent of a layer's 8 picks, so a
/// caller normally asks for 8 to 16; the cap keeps the insertion sort bounded at 64 * 256 comparisons.
inline constexpr int kPredictMaxOut = 64;

/// Predictions kept in the accuracy window.  The window moves: an old hit is subtracted when its slot is reused,
/// so accuracy() reports the recent session, not the whole run.
inline constexpr int kPredictWindow = 256;

/// Observations between two decay generations.  The engine observes once a MoE layer, about 40 a token, so 2048
/// observations is a half-life near 51 tokens: a session's own scale, where a stable layer keeps its evidence and
/// a transition the request no longer makes still fades.  A shorter period forgets a stable layer, a longer one
/// lets an old transition outrank a fresh one.
inline constexpr int kPredictDecayEvery = 2048;

/// The compiled default, in one place: the predictor is on.
inline constexpr bool kEnvExpertPredictDefault = true;

/// Read the arm once per process.  HYPER_QWEN4_EXPERT_PREDICT=0 (or off/no) is the control: the predictor
/// observes and predicts nothing.  Unset or empty keeps kEnvExpertPredictDefault.
inline bool expert_predict_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_EXPERT_PREDICT");
        if (v == nullptr || v[0] == '\0') return kEnvExpertPredictDefault;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
    }();
    return on;
}

/// One predicted expert and its score in [0, 1].  The score is the estimated share of the next layer's routing
/// mass the expert carries, so a caller may preload every entry above a threshold instead of a fixed count.
struct PredictedExpert {
    int expert = -1;
    float score = 0.f;
};

/// The online transition predictor.  One instance per engine; not thread-safe, because the router's picks for a
/// layer arrive on one thread in the engine's own layer loop.
class ExpertPredictor {
public:
    /// Size the tables once.  `on` defaults to the environment arm so a caller that does not care gets the
    /// process default; a test may pass true to be independent of the host's environment.
    explicit ExpertPredictor(int n_layer = kPredictDefaultLayers, bool on = expert_predict_on());

    /// Record this layer's routed experts.  The transition (L-1 -> L) is learned only when this call follows the
    /// immediately previous observe with layer == prev + 1: a non-adjacent call is a different layer pair and
    /// teaching it would invent a correlation the model does not have.  An empty pick list is a no-op.
    /// `weights` may be null; a non-positive weight drops that pick, so a zeroed router entry is not a choice.
    void observe(int layer, const int* picks, const float* weights, int n);

    /// The next layer's most likely experts, given this layer's picks, highest score first, at most out_cap.
    /// Returns the number written (0..out_cap).  A cold table, a layer with no history, an empty pick list, or
    /// the arm being off returns 0 and writes nothing: an empty set, never a guessed one.  Scores are 0..1.
    int predict(int layer, const int* picks, int n, PredictedExpert* out, int out_cap);

    /// The same prediction, weighting each source pick by its router weight.
    int predict(int layer, const int* picks, const float* weights, int n, PredictedExpert* out, int out_cap);

    /// Measured hit rate of the last kPredictWindow predictions, as hits / predicted experts.  A predicted expert
    /// is a hit when the next layer actually routed it.  Zero until a prediction has been checked: a cold
    /// predictor reports no evidence rather than a perfect score.
    float accuracy() const;

    bool enabled() const { return on_; }

    /// Forget every transition and every accuracy slot.  The caller's choice, never implicit.
    void reset();

private:
    void touch_row(int pair, int prev);
    void evaluate_pending(const int* picks, int n);
    void push_acc(int hits, int total);
    void clear_pending();

    int n_pair_ = 0;
    bool on_ = false;
    std::vector<unsigned char> cell_;   ///< n_pair_ * 256 * 256 transition counts
    std::vector<unsigned int> stamp_;   ///< n_pair_ * 256 rows: the generation its counts were last halved at
    unsigned long long obs_ = 0;        ///< observations seen, for the decay cadence
    unsigned int gen_ = 0;              ///< decay generation

    int prev_layer_ = -1;               ///< the layer of the last observe, or -1
    int prev_picks_[kPredictMaxPicks] = {};
    int prev_n_ = 0;

    float score_[kPredictExperts] = {}; ///< the per-call score accumulator, one entry an expert

    int pend_ids_[kPredictMaxOut] = {}; ///< the last prediction, waiting for its layer's actual routing
    int pend_n_ = 0;
    int pend_target_ = -1;

    struct AccSlot {
        std::uint16_t hits = 0;         ///< predicted experts that the next layer chose
        std::uint16_t total = 0;        ///< predicted experts in that prediction
    };
    AccSlot ring_[kPredictWindow] = {};
    int ring_at_ = 0;
    unsigned long long acc_hits_ = 0;
    unsigned long long acc_total_ = 0;
};

}  // namespace hyper::expert_brain

#endif  // HYPER_QWEN4_EXPERTS_BRAIN_EXPERT_PREDICTOR_HPP
