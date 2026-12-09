// tests/core/fit_test.cpp - the four-state fit report: roomy, tight, degraded, refused.
//
// The report is the sentence a user reads before the run, so its laws are a promise: each state is
// reachable from measured numbers, the line names the state, a refusal names the class and the
// shortfall, the advice is actionable and differs per state, the predicted ceiling is finite, and
// the same input gives the same report twice.  No card and no model: the lanes are synthetic.
//
// The step is the placement's own: compute from the model's read set at vram_bps plus the copies
// the placement asks for, or a live run's measured step when the Machine carries one.  There is no
// caller step constant; a hand-built Placement here sets machine.vram_bps and work so the derived
// compute is the 20 ms the rest of the arithmetic expects.
#include "runtime/net_load/fit.hpp"

#include "../lib/check.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_near;
using hyper::net_load::assess;
using hyper::net_load::ClassId;
using hyper::net_load::ClassNeed;
using hyper::net_load::Fit;
using hyper::net_load::FitReport;
using hyper::net_load::fit_name;
using hyper::net_load::kRefuseCopiesFraction;
using hyper::net_load::kRoomyCopiesFraction;
using hyper::net_load::kTightCopiesFraction;
using hyper::net_load::Measured;
using hyper::net_load::ModelWork;
using hyper::net_load::Place;
using hyper::net_load::Placement;
using hyper::net_load::recommended_guess_depth;
using hyper::net_load::recommended_prefetch_depth;
using hyper::net_load::Tier;

constexpr std::uint64_t kMib = 1ull << 20;
constexpr std::uint64_t kGib = 1ull << 30;

// The card bandwidth a placement is judged at, and the read set that makes one
// compute step 20 ms: 20 ms * 256 GB/s = 5.12 GB resident.
constexpr double kVramBps = 256.0e9;

ModelWork twenty_ms_work() {
    ModelWork w;
    w.dense_bytes = 20.0e-3 * kVramBps;
    w.active_bytes_per_token = w.dense_bytes;
    return w;
}

// An 8 GiB/s card lane, a 20 GiB/s host lane and a 3 GiB/s disk.  These are synthetic rates, not a
// measured machine.
Measured rig(std::uint64_t vram_bytes) {
    Measured m;
    m.pcie_h2d_bps = 8.0 * static_cast<double>(kGib);
    m.pcie_d2h_bps = 7.0 * static_cast<double>(kGib);
    m.ram_bps = 20.0 * static_cast<double>(kGib);
    m.nvme_read_bps = 3.0 * static_cast<double>(kGib);
    m.vram_bytes = vram_bytes;
    m.ram_bytes = 32ull * kGib;
    m.nvme_free_bytes = 2048ull * kGib;
    m.cores = 16;
    m.complete = true;
    return m;
}

// Dense 4 GiB in VRAM, KV 6 GiB in VRAM, the expert pool 10 GiB in RAM.  The expert pool is the
// only class that copies every step, so the copies share is set by its per-step copy time.  The
// expert floor is below its total, so the fit reads it as streamed and RAM as its fast tier.
void three_needs(ClassNeed* needs, int& n) {
    needs[0] = ClassNeed{ClassId::Dense, 4 * kGib, 4 * kGib, 1.0, 4.0 * kGib, 0.0, 100};
    needs[1] = ClassNeed{ClassId::KvMain, 6 * kGib, 6 * kGib, 1.0, 6.5e6, 0.0, 90};
    needs[2] = ClassNeed{ClassId::RoutedExpert, 10 * kGib, 2 * kGib, 8.0, 2.0e6, 0.0, 10};
    n = 3;
}

// The 8 GiB/s lane the synthetic rig measures: a copy of this many MiB costs this many ms.
double lane_ms(std::uint64_t copy_bytes) {
    return static_cast<double>(copy_bytes) / (8.0 * static_cast<double>(kGib)) * 1000.0;
}

// Give the placement the machine and read set that derive a 20 ms compute step, so the fit
// arithmetic in these tests matches the old constant without passing one in.
void seed_step(Placement& p) {
    p.machine.vram_bps = kVramBps;
    p.work = twenty_ms_work();
}

// Append one solver Place to a placement.  The solver's Placement has no add(); the test builds it
// the same way solve() does, by writing the places array and advancing n.
void add_place(Placement& p, ClassId id, Tier tier, std::uint64_t bytes, double copy_ms) {
    Place& row = p.places[p.n++];
    row.id = id;
    row.tier = tier;
    row.bytes = bytes;
    row.copy_ms_per_step = copy_ms;
    row.fits = true;
}

void three_rows(Placement& p, std::uint64_t expert_copied_bytes) {
    seed_step(p);
    add_place(p, ClassId::Dense, Tier::Vram, 4 * kGib, 0.0);
    add_place(p, ClassId::KvMain, Tier::Vram, 6 * kGib, 0.0);
    add_place(p, ClassId::RoutedExpert, Tier::Ram, 10 * kGib, lane_ms(expert_copied_bytes));
}

FitReport roomy() {
    ClassNeed needs[3];
    int n = 0;
    three_needs(needs, n);
    Placement p;
    three_rows(p, 8 * kMib);
    return assess(rig(24 * kGib), p, needs, n);
}

FitReport tight() {
    ClassNeed needs[3];
    int n = 0;
    three_needs(needs, n);
    Placement p;
    three_rows(p, 60 * kMib);
    return assess(rig(12 * kGib), p, needs, n);
}

FitReport degraded() {
    ClassNeed needs[3];
    int n = 0;
    three_needs(needs, n);
    Placement p;
    seed_step(p);
    add_place(p, ClassId::Dense, Tier::Vram, 4 * kGib, 0.0);
    add_place(p, ClassId::KvMain, Tier::Ram, 6 * kGib, lane_ms(8 * kMib));  // KV a tier down
    add_place(p, ClassId::RoutedExpert, Tier::Ram, 10 * kGib, 0.0);
    return assess(rig(8 * kGib), p, needs, n);
}

FitReport refused_floor() {
    ClassNeed needs[3];
    int n = 0;
    three_needs(needs, n);
    Placement p;
    seed_step(p);
    add_place(p, ClassId::Dense, Tier::Vram, 4 * kGib, 0.0);
    add_place(p, ClassId::RoutedExpert, Tier::Ram, 10 * kGib, 0.0);  // no KV row at all
    return assess(rig(4 * kGib), p, needs, n);
}

FitReport refused_copies() {
    ClassNeed needs[3];
    int n = 0;
    three_needs(needs, n);
    Placement p;
    three_rows(p, 145 * kMib);
    return assess(rig(24 * kGib), p, needs, n);
}

// True when every flag-like token in the advice is one the engine really has.
bool advice_flags_exist(const std::string& advice) {
    std::size_t at = advice.find("--");
    while (at != std::string::npos) {
        const std::string token = advice.substr(at, 14);
        if (token.rfind("--max-context", 0) != 0) return false;
        at = advice.find("--", at + 2);
    }
    return true;
}

void test_four_states() {
    check(roomy().fit == Fit::Roomy, "fit: a 24 GiB card with light copies is roomy");
    check(tight().fit == Fit::Tight, "fit: a 12 GiB card at 37 percent copies is tight");
    check(degraded().fit == Fit::Degraded, "fit: a demoted KV on an 8 GiB card is degraded");
    check(refused_floor().fit == Fit::Refused, "fit: a KV floor with no room is refused");
    check(refused_copies().fit == Fit::Refused, "fit: copies above 80 percent are refused");

    check(kRoomyCopiesFraction == 0.25, "fit: roomy copies fraction is pinned");
    check(kTightCopiesFraction == 0.60, "fit: tight copies fraction is pinned");
    check(kRefuseCopiesFraction == 0.80, "fit: refusal copies fraction is pinned");
}

void test_line_names_state() {
    check_has(roomy().line(), "fit=roomy", "line: roomy state is named last");
    check_has(tight().line(), "fit=tight", "line: tight state is named last");
    check_has(degraded().line(), "fit=degraded", "line: degraded state is named last");
    check_has(refused_floor().line(), "fit=refused", "line: refused state is named last");
    check_has(roomy().line(), "compute ", "line: roomy names its compute read");

    // The name is the last field, so a grep for "fit=" is unambiguous.
    const std::string line = roomy().line();
    check(line.size() > 9 && line.compare(line.size() - 9, 9, "fit=roomy") == 0,
          "line: the fit name is the final field");
}

void test_refusal_names_class_and_shortfall() {
    const FitReport r = refused_floor();
    const std::string line = r.line();
    check_eq(static_cast<long long>(r.worst), static_cast<long long>(ClassId::KvMain),
             "refusal: the worst class is the KV");    check_eq(static_cast<long long>(r.shortfall_bytes), static_cast<long long>(6 * kGib),
             "refusal: the shortfall is the unplaced KV bytes");
    check_has(line, "shortfall 6144 MiB", "refusal: the line carries the shortfall");
    check_has(line, "kv_main", "refusal: the line names the class");
    check_has(std::string(r.advice), "smaller quant", "refusal: the advice names the remedy");
}

void test_ceiling_is_finite() {
    const FitReport reports[5] = {roomy(), tight(), degraded(), refused_floor(), refused_copies()};
    for (const FitReport& r : reports) {
        check(std::isfinite(r.decode_ceiling_tps), "ceiling: every state predicts a finite rate");
        check(r.decode_ceiling_tps >= 0.0, "ceiling: the rate is never negative");
        check(std::isfinite(r.copies_per_step_ms), "ceiling: the copy cost is finite");
        check(std::isfinite(r.compute_per_step_ms), "ceiling: the compute cost is finite");
    }
    // 20 ms derived compute + about 0.98 ms copies gives a ceiling just under 50 t/s.
    check_near(roomy().decode_ceiling_tps, 47.7, 1.0, "ceiling: the roomy rate follows the step");
    check_near(roomy().compute_per_step_ms, 20.0, 1e-6, "ceiling: the compute read is 20 ms");
}

void test_advice_differs_per_state() {
    const std::string advices[4] = {
        std::string(roomy().advice),
        std::string(tight().advice),
        std::string(degraded().advice),
        std::string(refused_floor().advice),
    };
    for (int i = 0; i < 4; ++i) {
        check(!advices[i].empty(), "advice: every state carries a sentence");
        check(advice_flags_exist(advices[i]), "advice: every flag named by the advice exists");
        for (int j = i + 1; j < 4; ++j) {
            check(advices[i] != advices[j], "advice: two states do not share a sentence");
        }
    }
    check_has(advices[1], "--max-context", "advice: tight names the context flag");
    check_has(advices[2], "MiB more VRAM", "advice: degraded names the VRAM it would need");
}

void test_recommended_depths() {
    check_eq(recommended_guess_depth(Fit::Roomy, 4), 4, "depth: roomy keeps the guess depth");
    check_eq(recommended_prefetch_depth(Fit::Roomy, 3), 3, "depth: roomy keeps the prefetch");
    check_eq(recommended_guess_depth(Fit::Tight, 4), 3, "depth: tight guesses three deep");
    check_eq(recommended_prefetch_depth(Fit::Tight, 3), 2, "depth: tight prefetches two deep");
    check_eq(recommended_guess_depth(Fit::Degraded, 4), 2, "depth: degraded guesses two deep");
    check_eq(recommended_prefetch_depth(Fit::Degraded, 3), 1,
             "depth: degraded prefetches one deep");
    check_eq(recommended_guess_depth(Fit::Refused, 4), 0, "depth: refused guesses nothing");
    check_eq(recommended_prefetch_depth(Fit::Refused, 3), 0, "depth: refused prefetches nothing");
    check_eq(recommended_guess_depth(Fit::Roomy, -1), 0, "depth: a negative config reads as zero");
}

void test_measured_override_wins() {
    // A hand-built placement that carries a live run's measured step.  The fit must
    // read that whole step, not derive one, so the ceiling follows the measured
    // number (a measured value always wins over the model).
    ClassNeed needs[3];
    int n = 0;
    three_needs(needs, n);
    Placement p;
    three_rows(p, 8 * kMib);
    p.machine.measured_step_ms = 4.0;  // a fast measured step
    const FitReport r = assess(rig(24 * kGib), p, needs, n);
    check_near(r.decode_ceiling_tps, 250.0, 0.01,
               "measured: the ceiling follows the measured step, not the model");
}

void test_determinism() {
    ClassNeed needs[3];
    int n = 0;
    three_needs(needs, n);
    const Measured m = rig(12 * kGib);
    Placement p;
    three_rows(p, 60 * kMib);
    const FitReport first = assess(m, p, needs, n);
    const FitReport second = assess(m, p, needs, n);
    check_eq(static_cast<long long>(first.fit), static_cast<long long>(second.fit),
             "determinism: the state repeats");
    check_near(first.decode_ceiling_tps, second.decode_ceiling_tps, 0.0,
               "determinism: the ceiling repeats");
    check_near(first.copies_per_step_ms, second.copies_per_step_ms, 0.0,
               "determinism: the copy cost repeats");
    check_eq(static_cast<long long>(first.shortfall_bytes),
             static_cast<long long>(second.shortfall_bytes), "determinism: the shortfall repeats");
    check_eq(static_cast<long long>(first.worst), static_cast<long long>(second.worst),
             "determinism: the worst class repeats");
    check(std::strcmp(first.advice, second.advice) == 0, "determinism: the advice repeats");
    check(first.line() == second.line(), "determinism: the whole line repeats");
}

}  // namespace

int main() {
    test_four_states();
    test_line_names_state();
    test_refusal_names_class_and_shortfall();
    test_ceiling_is_finite();
    test_advice_differs_per_state();
    test_recommended_depths();
    test_measured_override_wins();
    test_determinism();
    return hyper::test::report("fit_test");
}
