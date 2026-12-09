// runtime/net_load/solver.cpp - see solver.hpp.
//
// One sort, one floor pass, one growth pass, then one report a class.  Every
// subtraction is guarded so a reading smaller than expected degrades to zero
// instead of wrapping, and every division checks its lane first.  The only
// allocation is the ladder_summary() string.
//
// The step is derived, never passed in.  The placement pass needs a window to test
// a class's traffic against, so it bootstraps from the resident compute time (or a
// live run's measured step when one was supplied); the final step charged to the
// placement is that compute time plus the copies the placement itself asks for.
#include "runtime/net_load/solver.hpp"

#include <cstdio>

namespace hyper::net_load {
namespace {

// A negative or NaN rate reads as nothing rather than reordering the plan.
double clean(double v) { return (v == v && v > 0.0) ? v : 0.0; }

// The tier's floor for this class, never more than the class itself.
unsigned long long floor_of(const ClassNeed& c) {
    return c.total_bytes < c.min_bytes ? c.total_bytes : c.min_bytes;
}

// Bytes one step asks of the class, ignoring the per-read unit size.
double traffic_bytes(const ClassNeed& c) {
    return c.bytes_per_read * c.reads_per_step;
}

// The active bytes a token reads, rebuilt from the parts so a stale total cannot
// decide a step.  A caller that supplied only the stated total (parts all zero)
// falls back to it, so a plan built from a single number still works.
double active_bytes(const ModelWork& w) {
    const double parts =
        w.dense_bytes + w.expert_bytes_per_layer * static_cast<double>(w.moe_layers) +
        w.ple_bytes_per_token;
    if (parts > 0.0) return parts;
    return w.active_bytes_per_token > 0.0 ? w.active_bytes_per_token : 0.0;
}

// The window a class's copy must fit in.  A live run's measured step wins; else the
// resident compute time is the window.  A class may shorten it with its deadline.
// A non-positive base reads as no window.
double window_ms(const Machine& m, const ModelWork& w, const ClassNeed& c) {
    double base = clean(m.measured_step_ms);
    if (!(base > 0.0)) base = resident_step_ms(m, w);
    if (!(base > 0.0)) base = 0.0;
    if (c.deadline_ms > 0.0 && c.deadline_ms < base) base = c.deadline_ms;
    return base;
}

// True when the tier can move the class's per-step traffic with the safety
// factor spare.  Zero traffic fits any tier, including one that was not measured.
// A resident class in VRAM is never copy-gated: reading it IS the compute step,
// so the traffic test asks only whether a *streamed* tier can carry the class
// across its lane inside the compute window.  Gating VRAM on the window would
// ask a card to copy into the tier it already holds, which is the error this
// whole derived step exists to avoid.
bool rate_fits(const Machine& m, const ModelWork& w, const ClassNeed& c, Tier t) {
    if (t == Tier::Vram) return true;
    const double need = traffic_bytes(c) * kSolverSafety;
    if (!(need > 0.0)) return true;
    const double rate = tier_rate_bps(m, t);
    if (!(rate > 0.0)) return false;
    return need <= window_ms(m, w, c) / 1000.0 * rate;
}

// Hot first: higher priority, then more reads a step, then lower ClassId.  A
// strict total order, so two runs never disagree on a tie.
bool ranks_before(const ClassNeed& a, const ClassNeed& b) {
    if (a.priority != b.priority) return a.priority > b.priority;
    if (a.reads_per_step != b.reads_per_step) return a.reads_per_step > b.reads_per_step;
    return static_cast<unsigned int>(a.id) < static_cast<unsigned int>(b.id);
}

bool legal_for_step(const ClassNeed& c, Tier t) {
    // A class read every step cannot hide a disk read; only the final fallback
    // may park it on NVMe, and that fallback marks it unfit.
    return !(t == Tier::Nvme && c.reads_per_step >= 1.0);
}

// Fill a Placement's derived step: compute = the resident read at vram_bps,
// copies = the sum of the places' own copy_ms_per_step, step = compute + copies.
// A live run's measured step (machine.measured_step_ms) wins over the model and
// sets step_measured.  A zero bandwidth, or a copy lane a streaming class needs
// but the machine never measured, is named in step_refusal rather than read as
// free or yield infinity.  Declared here so solve() can call it from either arm.
void finalize_step(Placement& p) {
    p.step_refusal = "";
    p.step_measured = false;
    p.compute_ms = 0.0;
    p.copies_ms = 0.0;
    p.step_ms = 0.0;

    double copies = 0.0;
    for (int i = 0; i < p.n; ++i) copies += p.places[i].copy_ms_per_step;
    p.copies_ms = copies;

    // A live run's step always wins over the model; say so and stop there.
    if (clean(p.machine.measured_step_ms) > 0.0) {
        p.step_measured = true;
        p.compute_ms = resident_step_ms(p.machine, p.work);
        p.step_ms = p.machine.measured_step_ms;
        return;
    }

    const double compute = resident_step_ms(p.machine, p.work);
    p.compute_ms = compute;
    if (clean(p.machine.vram_bps) <= 0.0) {
        // A zero bandwidth is refused by name rather than producing infinity.
        p.step_refusal = "vram_bps";
        return;
    }
    // A class that keeps bytes outside VRAM needs its copy lane; if the lane was
    // not measured, the copy is unknown and named rather than read as free.
    for (int i = 0; i < p.n; ++i) {
        const Place& pl = p.places[i];
        if (pl.ram_bytes > 0 && tier_serving_bps(p.machine, Tier::Ram) <= 0.0) {
            p.step_refusal = "pcie_bps";
            return;
        }
        const unsigned long long on_host = pl.vram_bytes + pl.ram_bytes;
        if (pl.bytes > on_host && pl.bytes > 0 &&
            tier_serving_bps(p.machine, Tier::Nvme) <= 0.0) {
            p.step_refusal = "nvme_bps";
            return;
        }
    }
    p.step_ms = compute + copies;
}

}  // namespace

double tier_rate_bps(const Machine& m, Tier t) {
    switch (t) {
        case Tier::Vram: return clean(m.vram_bps);
        case Tier::Ram: return clean(m.ram_bps);
        case Tier::Nvme: return clean(m.nvme_bps);
    }
    return 0.0;
}

double tier_serving_bps(const Machine& m, Tier t) {
    if (t == Tier::Vram) return 0.0;
    const double pcie = clean(m.pcie_bps);
    if (t == Tier::Ram) return pcie > 0.0 ? pcie : clean(m.ram_bps);
    // A disk read still crosses PCIe, so the slower of the two bounds it.
    const double disk = clean(m.nvme_bps);
    if (pcie > 0.0 && (disk <= 0.0 || pcie < disk)) return pcie;
    return disk;
}

double resident_step_ms(const Machine& m, const ModelWork& w) {
    const double bps = clean(m.vram_bps);
    if (!(bps > 0.0)) return 0.0;
    const double bytes = active_bytes(w);
    if (!(bytes > 0.0)) return 0.0;
    return bytes / bps * 1000.0;
}

double streamed_step_ms(const Machine& m, const ModelWork& w, const Placement& p,
                        const char** why) {
    if (why != nullptr) *why = "";
    const double compute = resident_step_ms(m, w);
    if (!(compute > 0.0)) {
        if (clean(m.vram_bps) <= 0.0 && why != nullptr) *why = "vram_bps";
        return 0.0;
    }
    double copies = 0.0;
    for (int i = 0; i < p.n; ++i) copies += p.places[i].copy_ms_per_step;
    return compute + copies;
}

Placement::Placement(const Placement& other) { *this = other; }

Placement& Placement::operator=(const Placement& other) {
    if (this == &other) return *this;
    n = other.n;
    complete = other.complete;
    machine = other.machine;
    work = other.work;
    for (int i = 0; i < kMax; ++i) {
        places[i] = other.places[i];
        for (int j = 0; j < kWhy; ++j) text[i][j] = other.text[i][j];
    }
    compute_ms = other.compute_ms;
    copies_ms = other.copies_ms;
    step_ms = other.step_ms;
    step_measured = other.step_measured;
    step_refusal = other.step_refusal;
    relink();
    return *this;
}

void Placement::relink() {
    for (int i = 0; i < n; ++i) places[i].why = text[i];
}

Placement solve(const Machine& m, const ModelWork& w, const ClassNeed* needs, int n,
                Tier* out_tiers) {
    const ModelWork& mw = w;   // the read set; w is also a local width below, so keep the struct under its own name
    Placement p;
    p.machine = m;
    p.work = w;

    if (needs == nullptr || n <= 0) {
        p.n = 0;
        p.complete = true;
        finalize_step(p);
        return p;
    }
    if (n > Placement::kMax) n = Placement::kMax;
    p.n = n;

    unsigned long long cap[3] = {m.vram_bytes, m.ram_bytes, m.nvme_bytes};
    unsigned long long seg[Placement::kMax][3] = {};
    bool floor_ok[Placement::kMax] = {};
    unsigned long long shortfall[Placement::kMax] = {};
    int order[Placement::kMax] = {};

    for (int i = 0; i < n; ++i) order[i] = i;
    // Selection sort with a strict comparison keeps the result independent of
    // the input order beyond what ranks_before itself decides.
    for (int i = 0; i < n; ++i) {
        int best = i;
        for (int j = i + 1; j < n; ++j) {
            if (ranks_before(needs[order[j]], needs[order[best]])) best = j;
        }
        if (best != i) {
            const int swap = order[i];
            order[i] = order[best];
            order[best] = swap;
        }
    }

    // Floor pass: the floor lands whole in the best tier that can hold it and
    // move its bytes inside the step.
    for (int k = 0; k < n; ++k) {
        const int i = order[k];
        const ClassNeed& c = needs[i];
        const unsigned long long floor = floor_of(c);
        if (floor == 0) {
            floor_ok[i] = true;
            continue;
        }
        for (int t = 0; t < 3; ++t) {
            const Tier tier = static_cast<Tier>(t);
            if (!legal_for_step(c, tier)) continue;
            if (!rate_fits(m, mw, c, tier)) continue;
            if (cap[t] < floor) continue;
            seg[i][t] += floor;
            cap[t] -= floor;
            floor_ok[i] = true;
            break;
        }
        if (!floor_ok[i]) {
            // The best legal tier could not cover it; record how far short.
            unsigned long long best_cap = 0;
            for (int t = 0; t < 3; ++t) {
                if (!legal_for_step(c, static_cast<Tier>(t))) continue;
                if (cap[t] > best_cap) best_cap = cap[t];
            }
            shortfall[i] = floor > best_cap ? floor - best_cap : 0;
        }
    }

    // Growth pass: spend what is left on the classes in the same order, the
    // floor's tier first, then down the tiers.
    for (int k = 0; k < n; ++k) {
        const int i = order[k];
        const ClassNeed& c = needs[i];
        unsigned long long placed = seg[i][0] + seg[i][1] + seg[i][2];
        if (placed >= c.total_bytes) continue;

        int first = -1;
        for (int t = 0; t < 3; ++t) {
            if (seg[i][t] > 0) {
                first = t;
                break;
            }
        }
        int walk[4] = {first, 0, 1, 2};
        for (int w = 0; w < 4 && placed < c.total_bytes; ++w) {
            const int t = walk[w];
            if (t < 0) continue;
            bool dup = false;
            for (int q = 0; q < w; ++q) {
                if (walk[q] == t) dup = true;
            }
            if (dup) continue;
            const Tier tier = static_cast<Tier>(t);
            if (!legal_for_step(c, tier)) continue;
            if (!rate_fits(m, mw, c, tier)) continue;
            unsigned long long take = c.total_bytes - placed;
            if (take > cap[t]) take = cap[t];
            if (take == 0) continue;
            seg[i][t] += take;
            cap[t] -= take;
            placed += take;
        }
    }

    // Fallback: a class whose floor fits nowhere keeps the floor in the slowest
    // tier and is named unfit.  This is the only path that parks a per-step
    // class on NVMe.
    for (int i = 0; i < n; ++i) {
        if (floor_ok[i]) continue;
        const unsigned long long floor = floor_of(needs[i]);
        seg[i][2] += floor;
        if (cap[2] >= floor) {
            cap[2] -= floor;
        } else {
            cap[2] = 0;
        }
    }

    for (int i = 0; i < n; ++i) {
        const ClassNeed& c = needs[i];
        Place& pl = p.places[i];
        pl.id = c.id;
        pl.vram_bytes = seg[i][0];
        pl.ram_bytes = seg[i][1];
        pl.bytes = seg[i][0] + seg[i][1] + seg[i][2];
        pl.fits = floor_ok[i];

        // Primary tier: the one holding the most of the class; ties go faster.
        Tier primary = Tier::Vram;
        unsigned long long best = seg[i][0];
        if (seg[i][1] > best) {
            best = seg[i][1];
            primary = Tier::Ram;
        }
        if (seg[i][2] > best) {
            best = seg[i][2];
            primary = Tier::Nvme;
        }
        pl.tier = primary;

        // Per-step copy: the non-VRAM share of the class's traffic on its lane.
        const double traffic = traffic_bytes(c);
        double copy = 0.0;
        if (pl.bytes > 0 && traffic > 0.0) {
            const double total = static_cast<double>(pl.bytes);
            if (seg[i][1] > 0) {
                const double bps = tier_serving_bps(m, Tier::Ram);
                if (bps > 0.0) copy += traffic * (static_cast<double>(seg[i][1]) / total) / bps * 1000.0;
            }
            if (seg[i][2] > 0) {
                const double bps = tier_serving_bps(m, Tier::Nvme);
                if (bps > 0.0) copy += traffic * (static_cast<double>(seg[i][2]) / total) / bps * 1000.0;
            }
        }
        pl.copy_ms_per_step = copy;

        if (floor_ok[i]) {
            if (pl.bytes >= c.total_bytes) {
                std::snprintf(p.text[i], Placement::kWhy, "fits %s", tier_name(primary));
            } else {
                std::snprintf(p.text[i], Placement::kWhy, "partial %s", tier_name(primary));
            }
        } else if (shortfall[i] > 0) {
            std::snprintf(p.text[i], Placement::kWhy, "nvme short by %llu B", shortfall[i]);
        } else {
            std::snprintf(p.text[i], Placement::kWhy, "nvme rate short");
        }
        pl.why = p.text[i];

        if (out_tiers != nullptr) out_tiers[i] = primary;
        if (!floor_ok[i]) p.complete = false;
    }

    finalize_step(p);
    return p;
}

bool viable(const Placement& p) {
    if (!p.complete) return false;
    double copies = 0.0;
    for (int i = 0; i < p.n; ++i) {
        const Place& pl = p.places[i];
        if (!pl.fits) return false;
        if (pl.ram_bytes > 0) copies += pl.copy_ms_per_step;
    }
    // The budget is the compute step, not compute + copies: the question is
    // whether the copies swamp the work the card does.  A live run's measured
    // step stands in for the compute read; else the derived compute read does.
    const double budget = p.machine.measured_step_ms > 0.0 ? p.machine.measured_step_ms
                                                           : p.compute_ms;
    const double step = budget > 0.0 ? budget : 0.0;
    if (!(copies > 0.0)) return true;  // no copy to swamp the step
    return copies < step * 0.8;
}

std::string ladder_summary(const Placement& p) {
    std::string out = "PREDICTED ";
    for (int i = 0; i < p.n; ++i) {
        if (i > 0) out += ' ';
        out += class_name(p.places[i].id);
        out += '=';
        out += tier_name(p.places[i].tier);
    }

    char tail[192];
    if (p.step_refusal != nullptr && p.step_refusal[0] != '\0') {
        std::snprintf(tail, sizeof(tail),
                      " | compute refused: %s is unmeasured, no predicted rate PREDICTED",
                      p.step_refusal);
        out += tail;
        return out;
    }
    if (p.step_measured) {
        std::snprintf(tail, sizeof(tail),
                      " | measured %.2f ms (compute %.2f ms + copies %.2f ms derived), "
                      "predicted %.1f t/s PREDICTED",
                      p.step_ms, p.compute_ms, p.copies_ms,
                      p.step_ms > 0.0 ? 1000.0 / p.step_ms : 0.0);
        out += tail;
        return out;
    }
    const double ceiling = p.step_ms > 0.0 ? 1000.0 / p.step_ms : 0.0;
    std::snprintf(tail, sizeof(tail),
                  " | compute %.2f ms + copies %.2f ms = %.2f ms, predicted %.1f t/s PREDICTED",
                  p.compute_ms, p.copies_ms, p.step_ms, ceiling);
    out += tail;
    return out;
}

}  // namespace hyper::net_load
