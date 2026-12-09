// runtime/net_load/fit.cpp - the four-state judgement on a placement, in plain arithmetic.
#include "runtime/net_load/fit.hpp"

#include <cstdio>

namespace hyper::net_load {
namespace {

// The fit's reading of a need, since the solver carries no preferred tier.  A class whose floor is
// its whole total must be resident whole, and the fast tier for that is VRAM.  A class whose total
// runs past its floor is streamed by design, so RAM is its fast home.  A placement below that tier
// is the demotion the report calls degraded.
Tier preferred_tier(const ClassNeed& c) {
    return c.min_bytes >= c.total_bytes ? Tier::Vram : Tier::Ram;
}

bool below(Tier placed, Tier preferred) {
    return static_cast<int>(placed) > static_cast<int>(preferred);
}

// The solver's Placement has no find(): scan its places for the class a need names.
const Place* find_place(const Placement& p, ClassId id) {
    for (int i = 0; i < p.n; ++i) {
        if (p.places[i].id == id) return &p.places[i];
    }
    return nullptr;
}

unsigned long long to_mib(std::uint64_t bytes) {
    return (bytes + (1ull << 20) - 1) >> 20;
}

}  // namespace

const char* fit_name(Fit f) {
    switch (f) {
        case Fit::Roomy: return "roomy";
        case Fit::Tight: return "tight";
        case Fit::Degraded: return "degraded";
        case Fit::Refused: return "refused";
    }
    return "unknown";
}

int recommended_guess_depth(Fit fit, int configured) {
    if (configured < 0) configured = 0;
    switch (fit) {
        case Fit::Roomy: return configured;
        case Fit::Tight: return 3;
        case Fit::Degraded: return 2;
        case Fit::Refused: return 0;
    }
    return 0;
}

int recommended_prefetch_depth(Fit fit, int configured) {
    if (configured < 0) configured = 0;
    switch (fit) {
        case Fit::Roomy: return configured;
        case Fit::Tight: return 2;
        case Fit::Degraded: return 1;
        case Fit::Refused: return 0;
    }
    return 0;
}

FitReport assess(const Measured& m, const Placement& p, const ClassNeed* needs, int n) {
    FitReport r;

    (void)m;  // the solver already turned traffic into copy_ms_per_step; no lane maths here.

    double copies_ms = 0.0;
    std::uint64_t shortfall = 0;

    bool has_worst = false;
    ClassId worst = ClassId::Dense;
    std::uint64_t worst_bytes = 0;
    bool demoted = false;
    bool unplaced_floor = false;
    bool unplaced_soft = false;
    bool copy_worst_set = false;
    ClassId copy_worst = ClassId::Dense;
    double copy_worst_ms = 0.0;
    std::uint64_t largest_need = 0;
    ClassId largest_need_id = ClassId::Dense;

    if (needs != nullptr && n > 0) {
        for (int i = 0; i < n; ++i) {
            const ClassNeed& need = needs[i];
            if (need.total_bytes > largest_need) {
                largest_need = need.total_bytes;
                largest_need_id = need.id;
            }

            const Place* row = find_place(p, need.id);
            if (row == nullptr) {
                // A class the placement never mentions.  Its floor (min_bytes > 0) is a refusal;
                // a class with no floor is only a slowdown.
                shortfall += need.total_bytes;
                if (need.min_bytes > 0) {
                    unplaced_floor = true;
                } else {
                    unplaced_soft = true;
                }
                if (!has_worst || need.total_bytes > worst_bytes) {
                    has_worst = true;
                    worst = need.id;
                    worst_bytes = need.total_bytes;
                }
                continue;
            }
            if (!row->fits) {
                // The solver kept a floor it could not place; that is a refusal, not a slowdown.
                shortfall += need.min_bytes > 0 ? need.min_bytes : need.total_bytes;
                unplaced_floor = true;
                if (!has_worst || need.total_bytes > worst_bytes) {
                    has_worst = true;
                    worst = need.id;
                    worst_bytes = need.total_bytes;
                }
                continue;
            }

            copies_ms += row->copy_ms_per_step;
            if (row->copy_ms_per_step > copy_worst_ms) {
                copy_worst_set = true;
                copy_worst = need.id;
                copy_worst_ms = row->copy_ms_per_step;
            }

            if (below(row->tier, preferred_tier(need))) {
                demoted = true;
                shortfall += need.total_bytes;
                if (!has_worst || need.total_bytes > worst_bytes) {
                    has_worst = true;
                    worst = need.id;
                    worst_bytes = need.total_bytes;
                }
            }
        }
    }

    if (!has_worst) {
        worst = copy_worst_set ? copy_worst : largest_need_id;
    }

    // The step is the placement's own: a live run's measured step wins, else the
    // derived compute read the solver stored on it (or, for a hand-built
    // Placement, the model's read set).  copies_ms is the running sum of the
    // fitting rows above.  No caller constant is read.
    const double derived_compute =
        p.compute_ms > 0.0 ? p.compute_ms : resident_step_ms(p.machine, p.work);
    const bool measured = p.machine.measured_step_ms > 0.0;
    const double step = measured ? p.machine.measured_step_ms
                                 : (derived_compute > 0.0 ? derived_compute : 0.0);
    // Report the compute portion so compute + copies = step: under a measured
    // step that is the measured value minus the copies, never below zero.
    const double compute = measured ? (step > copies_ms ? step - copies_ms : 0.0)
                                    : derived_compute;
    // A measured step already includes whatever copies it saw, so its ceiling is
    // 1000 / step; a derived step's ceiling adds the placement's own copies.
    const double total = measured ? step : step + copies_ms;
    const double ratio = step > 0.0 ? copies_ms / step : (copies_ms > 0.0 ? 1.0e9 : 0.0);

    bool refused_by_copies = false;
    if (needs == nullptr || n <= 0) {
        r.fit = Fit::Refused;
    } else if (unplaced_floor) {
        r.fit = Fit::Refused;
    } else if (ratio > kRefuseCopiesFraction) {
        r.fit = Fit::Refused;
        refused_by_copies = true;
    } else if (demoted || unplaced_soft || ratio >= kTightCopiesFraction) {
        r.fit = Fit::Degraded;
    } else if (ratio >= kRoomyCopiesFraction) {
        r.fit = Fit::Tight;
    } else {
        r.fit = Fit::Roomy;
    }

    r.copies_per_step_ms = copies_ms;
    r.compute_per_step_ms = compute;
    r.shortfall_bytes = shortfall;
    r.worst = worst;
    r.decode_ceiling_tps = total > 0.0 ? 1000.0 / total : 0.0;

    // One sentence a user can act on, built from the measured numbers only.
    static thread_local std::string text;
    char buf[256];
    const int percent = ratio >= 9.99 ? 999 : static_cast<int>(ratio * 100.0 + 0.5);
    switch (r.fit) {
        case Fit::Roomy:
            std::snprintf(buf, sizeof buf,
                          "every class is in its preferred tier; run at the full context");
            break;
        case Fit::Tight:
            std::snprintf(buf, sizeof buf,
                          "copies are %d%% of a step; lower --max-context to 32768 to buy "
                          "headroom",
                          percent);
            break;
        case Fit::Degraded:
            if (shortfall > 0) {
                std::snprintf(buf, sizeof buf,
                              "a card with %llu MiB more VRAM would keep %s in its preferred "
                              "tier",
                              to_mib(shortfall), class_name(worst));
            } else {
                std::snprintf(buf, sizeof buf,
                              "copies are %d%% of a step; the engine accepts fewer draft tokens "
                              "and prefetches one step shallower",
                              percent);
            }
            break;
        case Fit::Refused:
        default:
            if (refused_by_copies) {
                std::snprintf(buf, sizeof buf,
                              "copies are %d%% of a step; lower --max-context to 32768 or use a "
                              "smaller quant",
                              percent);
            } else if (unplaced_floor) {
                std::snprintf(buf, sizeof buf,
                              "the %s floor needs %llu MiB more than this card has; this file "
                              "needs a smaller quant",
                              class_name(worst), to_mib(shortfall));
            } else {
                std::snprintf(buf, sizeof buf,
                              "no memory plan was produced; this file needs a smaller quant on "
                              "this card");
            }
            break;
    }
    text.assign(buf);
    r.advice = text.c_str();
    return r;
}

std::string FitReport::line() const {
    char buf[420];
    const double total =
        decode_ceiling_tps > 0.0 ? 1000.0 / decode_ceiling_tps : copies_per_step_ms;
    const double percent = total > 0.0 ? 100.0 * copies_per_step_ms / total : 0.0;
    std::snprintf(buf, sizeof buf,
                  "hyper: net-load fit: predicted decode %.1f t/s (compute %.2f ms + copies "
                  "%.2f ms, %.0f%% copies), shortfall %llu MiB, worst %s, advice: %s, fit=%s",
                  decode_ceiling_tps, compute_per_step_ms, copies_per_step_ms, percent,
                  to_mib(shortfall_bytes), class_name(worst),
                  advice != nullptr ? advice : "", fit_name(fit));
    return std::string(buf);
}

}  // namespace hyper::net_load
