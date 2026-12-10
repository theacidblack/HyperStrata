// spec/cost_window.hpp - the cost-aware MTP verify window (TODO.md Next-wave N4 / Strata STRATA_SPEC_COST).
//
// Strata prices a verify window by the time its round really took and by the acceptance of the drafts it
// verifies, instead of by the drafts' own confidence alone (RAW/ref/strata-src, engine/include/strata/spec/
// draft_policy.hpp:328-345 and window_rule.hpp:73-77, the context buckets at :191, the robust outlier at
// :241-243).  The chain is drafted one step at a time; after draft j (probability p_j)
//
//   E_j = 1 + q_0 + .. + q_j,   q_i = prod_{k <= i} a(p_k),   a() = the acceptance measured for drafts that
//   came with that probability
//
// is the expected committed tokens of a window of j + 2 rows, worth E_j / cost(j + 2) tokens per ms, cost()
// being that window size's measured round time (draft included).  The chain goes on only while one or two
// more drafts could still beat the best width seen: the cost is NOT convex (a window of three can cost about
// a window of two when the experts stream), so a narrower window is never assumed cheaper.
//
// This is the minimal faithful subset the TODO row asks for, and no more:
//   (a) a per-width round-cost EMA, one table each for three context lengths (< 6144, < 24576, >= 24576
//       tokens), fed by the engine's existing round clocks; a round far above its width's known cost (the
//       first use of a width captures its graph; a stalled round) counts a tenth of a sample (robust mode);
//   (b) the acceptance-by-probability estimator a(p), one bucket a range of the buckets
//       [0,.25,.5,.7,.85,.93,1];
//   (c) ChainState and keep_draft(), which choose the rows to verify.
//
// NOT ported, deliberately, because the task asked for a minimal subset: Strata's cost-file persistence, its
// calibration of a fixed table, its learning stretches and forced rounds, its probes for an unmeasured size,
// and the lookup chain.  Nothing here touches a logit or a sample: it only chooses which rows are verified,
// so the output is unchanged by construction, and only while HYPER_QWEN4_SPEC_COST arms it.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace hyper::spec {

inline constexpr int kCostMaxRows = 8;            ///< a verify window is at most DraftPolicy::kMaxT rows
inline constexpr int kCostCtx = 3;                ///< context buckets: < 6144 tokens, < 24576, longer
inline constexpr double kCostAlpha = 0.1;         ///< EMA weight of one round time
inline constexpr double kCostRobustFactor = 3.0;  ///< a round this far above its width's cost ...
inline constexpr double kCostRobustWeight = 0.1;  ///< ... counts this much of a sample
inline constexpr double kCostPriorN = 4.0;        ///< observations a probability bucket's prior is worth
inline constexpr double kCostProbDecay = 0.97;    ///< older drafts' outcomes fade
inline constexpr double kCostMargin = 0.03;       ///< the win a wider window needs before it is preferred

/// HYPER_QWEN4_SPEC_COST: ON by default (2026-12-10 speed pass); only 0/off/no disarm it, keeping the
/// acceptance-only gear byte for byte. The rule chooses which rows are verified and nothing else, so the
/// answer is unchanged. The rule lives here alone, so the engine and --defaults read one copy.
inline bool spec_cost_armed(const char* v) {
    if (v == nullptr || v[0] == '\0') return true;
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
}
inline bool spec_cost_arm() { return spec_cost_armed(std::getenv("HYPER_QWEN4_SPEC_COST")); }

/// The chain's state, as Strata's ChainState (draft_policy.hpp:334-339).
struct ChainState {
    double q = 1.0;       ///< product of the kept drafts' measured acceptances
    double e = 1.0;       ///< expected committed tokens of the window so far
    double best_v = 0.0;  ///< the best tokens a ms seen, over the widths the chain reached
    int best_rows = 1;    ///< the window to verify: 1 + the drafts kept
    int kept = 0;         ///< best_rows - 1
};

class CostWindow {
public:
    /// The context bucket a round at `pos` runs in (Strata draft_policy.cpp:543).
    static int ctx_bucket(long long pos) { return pos < 6144 ? 0 : pos < 24576 ? 1 : 2; }

    /// The bucket of the round about to run.  A bucket with nothing measured yet starts from the nearest one
    /// that has data, worth one sample, so a run that began short still prices a long window sensibly
    /// (Strata draft_policy.cpp:541-561).
    void set_context(long long pos) {
        const int nb = ctx_bucket(pos);
        if (nb == bk_) return;
        bool has = false;
        for (int r = 1; r <= kCostMaxRows; ++r) has = has || n_[(size_t) nb][(size_t) r] > 0.0;
        if (!has) {
            for (int d = 1; d < kCostCtx && !has; ++d) {
                for (const int src : {nb - d, nb + d}) {
                    if (src < 0 || src >= kCostCtx || has) continue;
                    for (int r = 1; r <= kCostMaxRows; ++r)
                        if (n_[(size_t) src][(size_t) r] > 0.0) {
                            cost_[(size_t) nb][(size_t) r] = cost_[(size_t) src][(size_t) r];
                            n_[(size_t) nb][(size_t) r] = 1.0;
                            has = true;
                        }
                }
            }
        }
        bk_ = nb;
    }
    int bucket() const { return bk_; }

    /// The measured round time of a window of `rows` tokens, or one scaled from the widths measured, each
    /// weighted by how often it was seen (Strata draft_policy.cpp:506-518).
    double cost_ms(int rows) const {
        rows = std::clamp(rows, 1, kCostMaxRows);
        if (n_[(size_t) bk_][(size_t) rows] > 0.0) return cost_[(size_t) bk_][(size_t) rows];
        double num = 0.0, den = 0.0;
        for (int u = 1; u <= kCostMaxRows; ++u)
            if (n_[(size_t) bk_][(size_t) u] > 0.0) {
                const double w = std::min(n_[(size_t) bk_][(size_t) u], 20.0);
                num += w * cost_[(size_t) bk_][(size_t) u] * kShape[rows] / kShape[u];
                den += w;
            }
        return den > 0.0 ? num / den : kShape[rows];
    }

    /// One round: a window of `rows` tokens took `round_ms` (draft + verify + commit).  A round far above its
    /// width's known cost counts 0.1 of a sample, so one graph capture or one stall cannot price a width out
    /// of use (robust mode, Strata draft_policy.hpp:241-243).  A non-positive or absurd time is no evidence.
    void observe(int rows, double round_ms) {
        rows = std::clamp(rows, 1, kCostMaxRows);
        if (!(round_ms > 0.0) || !(round_ms < 1e5)) return;
        const size_t r = (size_t) rows;
        const bool known = n_[(size_t) bk_][r] > 0.0;
        const double w = known && round_ms > kCostRobustFactor * cost_[(size_t) bk_][r] ? kCostRobustWeight : 1.0;
        const double a = kCostAlpha * w;
        double& c = cost_[(size_t) bk_][r];
        c = known ? (1.0 - a) * c + a * round_ms : round_ms;
        n_[(size_t) bk_][r] += w;
    }

    /// How many round times a width has, in the current bucket (a robust outlier adds 0.1).
    double samples(int rows) const { return n_[(size_t) bk_][(size_t) std::clamp(rows, 1, kCostMaxRows)]; }

    /// The measured acceptance of a draft that came with probability p, by the bucket p falls in; a bucket with
    /// no data answers the draft's own probability, worth kCostPriorN observations (Strata draft_policy.cpp:971).
    double draft_rate(double p) const {
        const int b = prob_bucket(p);
        const double centre = std::clamp(p, 0.0, 1.0);
        return (ok_[(size_t) b] + kCostPriorN * centre) / (nprob_[(size_t) b] + kCostPriorN);
    }

    /// After a round of the block's window: draft j was reached when the drafts before it held, and held when
    /// j < accepted (Strata draft_policy.cpp:977-984).
    void observe_probs(const float* p, int n, int accepted) {
        if (p == nullptr) return;
        for (int j = 0; j < n && j <= accepted; ++j) {
            const int b = prob_bucket((double) p[j]);
            ok_[(size_t) b] = kCostProbDecay * ok_[(size_t) b] + (j < accepted ? 1.0 : 0.0);
            nprob_[(size_t) b] = kCostProbDecay * nprob_[(size_t) b] + 1.0;
        }
    }

    /// Draft `idx` (0-based) was just computed with probability p: update `st` and say whether to draft idx + 1.
    /// The window kept is st.best_rows (1 + the drafts kept); only the rows it names are verified, so the
    /// model's output is unchanged (Strata draft_policy.cpp:986-1011).
    bool keep_draft(ChainState& st, int idx, float p, int cap) const {
        cap = std::clamp(cap, 1, kCostMaxRows);
        if (idx == 0) {
            st = ChainState{};
            st.best_v = 1.0 / cost_ms(1);
        }
        const double a = draft_rate((double) p);
        st.q *= a;
        st.e += st.q;
        const int rows = idx + 2;
        if (rows <= cap) {
            const double v = st.e / cost_ms(rows);
            if (v > st.best_v * (1.0 + kCostMargin / 3.0)) {
                st.best_v = v;
                st.best_rows = rows;
            }
        }
        st.kept = st.best_rows - 1;
        if (rows + 1 > cap) return false;   // no row left for another draft
        // one or two more drafts, each as likely to hold as this one did, could they beat the best width so far?
        const double v1 = (st.e + st.q * a) / cost_ms(rows + 1);
        const double v2 = rows + 2 <= cap ? (st.e + st.q * a + st.q * a * a) / cost_ms(rows + 2) : 0.0;
        return std::max(v1, v2) > st.best_v * (1.0 + kCostMargin / 3.0);
    }

private:
    /// The shape of a round's cost by window size, relative to one token, used only for a width not measured
    /// yet (a measured round time replaces it); the same curve as this engine's own draft policy.
    static constexpr double kShape[kCostMaxRows + 1] = {0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6};
    /// The buckets a draft's probability falls in: [0,.25) [.25,.5) [.5,.7) [.7,.85) [.85,.93) [.93,1].
    static constexpr int kProbBuckets = 6;
    static constexpr double kProbEdge[kProbBuckets + 1] = {0.0, 0.25, 0.5, 0.7, 0.85, 0.93, 1.0};
    static int prob_bucket(double p) {
        for (int b = kProbBuckets - 1; b > 0; --b)
            if (p >= kProbEdge[b]) return b;
        return 0;
    }
    std::array<std::array<double, kCostMaxRows + 1>, kCostCtx> cost_{}, n_{};
    std::array<double, kProbBuckets> ok_{}, nprob_{};
    int bk_ = 0;   ///< the context bucket of the round under way (set_context)
};

}  // namespace hyper::spec
