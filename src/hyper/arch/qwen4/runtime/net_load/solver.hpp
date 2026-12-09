// runtime/net_load/solver.hpp - one placement per machine, from measured numbers.
//
// The policy, the balancer and the arbiter each answer a smaller question.  This
// file answers the whole one: given a machine (its three capacities and the four
// measured rates), a list of memory classes and what each class costs to read a
// step, where does every class live, and how much copy time does that cost a step.
//
// It is a plan, not a measurement.  Every number in a Placement is arithmetic on
// the Machine, the ModelWork and the ClassNeed the caller passed; nothing here
// reads a clock, a card or a file.  The step is derived, never a caller constant:
// the compute side is the model's per-token read at the card's own bandwidth, and
// the copies are the placement's own.  The predicted decode ceiling in
// ladder_summary() is marked PREDICTED for that reason and is never a speed claim.
//
// The rules, in order:
//   1. every class with a floor gets that floor in the best tier that can hold it
//      and can move its bytes inside the step (a per-step read is never parked on
//      NVMe unless no other tier can hold the floor);
//   2. classes are served hottest first (higher priority, then more reads a step),
//      so the bytes read every token get the fastest tier;
//   3. the remaining capacity grows classes toward their total, in the same order,
//      staying in the floor's tier first and falling back down the tiers;
//   4. a class whose floor fits nowhere keeps the floor in the slowest tier and is
//      marked fits=false, with why naming the tier and the shortfall in bytes.
//
// Units: capacities in bytes, rates in bytes a second, times in milliseconds.
// A zero capacity or rate is "not available", never free, in line with the rest
// of this folder.  No allocation after construction except the report string in
// ladder_summary().
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_SOLVER_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_SOLVER_HPP_

#include <string>

#include "runtime/net_load/classes.hpp"

namespace hyper::net_load {

/// The machine as the caller measured it.  The three bytes fields are the usable
/// capacity of each tier (after the reserve and any OS holdback), not the sticker
/// size of the part.  A rate of zero means the lane was not measured.
///
/// There is no step input here.  A step is a derived quantity: what the model
/// reads from resident VRAM at vram_bps, plus what the placement copies over
/// PCIe.  A caller constant was the bug this field replaces; 20 ms was the 8 GB
/// reference rig's streamed step, and using it for every card made a 24 GB card
/// that streams nothing look as slow as the rig.  measured_step_ms is the one
/// exception: a real run may hand back its own clock, and a measured value always
/// wins over the model.
struct Machine {
    unsigned long long vram_bytes = 0;   // usable VRAM, bytes
    unsigned long long ram_bytes = 0;    // usable host RAM, bytes
    unsigned long long nvme_bytes = 0;   // usable disk, bytes
    double vram_bps = 0.0;               // device bandwidth
    double pcie_bps = 0.0;               // host <-> device copy lane
    double ram_bps = 0.0;                // host memory bandwidth
    double nvme_bps = 0.0;               // disk read bandwidth
    double measured_step_ms = 0.0;       // a real measured step; 0 = derive it
    int cores = 0;                       // host cores that can help a copy
};

/// What one token reads from the model, and the run's own sizing hints.
///
/// The read set is the compute side of a step: the dense weights and the shared
/// expert every token touches, the eight routed experts a layer times the MoE layer
/// count, and the PLE rows a token needs.  active_bytes_per_token is the caller's
/// stated total for a report; the arithmetic rebuilds it from the parts so a stale
/// total cannot decide a step.  The PLE table itself is streamed and never
/// resident; its per-token rows are counted here because the kernel reads those
/// rows every token.
///
/// The remaining fields are the run's own knowledge, none of them a step time:
/// device_bps is the card's own bandwidth when the caller measured it (0 lets the
/// caller fall back to the copy lane); expert_bytes is every routed expert, which
/// tells the prefetch arm whether anything lives outside VRAM; measured_step_ms is
/// a real decode step from a live run and always wins over the derived model (it is
/// carried on Machine, the single owner of the step, and copied there by the
/// caller); and the configured_* fields are the engine's defaults, which the fit
/// may lower.
///
/// This struct has one owner, this header, because the solver is the lowest of the
/// three files: fit.hpp and autotune.hpp both include solver.hpp.  It is not
/// redefined anywhere; a second copy would not compile in this namespace.
struct ModelWork {
    double dense_bytes = 0.0;               // trunk + head + shared expert, resident
    double expert_bytes_per_layer = 0.0;    // 8 routed experts x expert size
    int moe_layers = 0;                     // MoE layers a token routes through
    double ple_bytes_per_token = 0.0;       // the PLE rows one token reads
    double active_bytes_per_token = 0.0;    // caller's stated total, for reporting
    double device_bps = 0.0;                // the card's own bandwidth, 0 = unmeasured
    unsigned long long expert_bytes = 0;    // every routed expert, bytes
    int configured_prefetch = 4;            // engine defaults the fit may lower
    int configured_draft = 4;
    int prompt_batch = 1024;
    int decode_batch = 128;
};

/// One class of memory as the solver needs it.  total_bytes is what the class
/// would hold if it had everything; min_bytes is the floor below which the model
/// does not run.  reads_per_step and bytes_per_read describe the traffic one
/// decode step asks of it: how many reads, and how many bytes each read touches.
/// deadline_ms (0 = the step) bounds the copy; priority breaks ties, higher wins.
struct ClassNeed {
    ClassId id = ClassId::Dense;
    unsigned long long total_bytes = 0;
    unsigned long long min_bytes = 0;
    double reads_per_step = 0.0;
    double bytes_per_read = 0.0;
    double deadline_ms = 0.0;
    int priority = 1;
};

/// Where one class landed.  bytes is the whole class placed across the tiers;
/// tier is the tier holding the most of it (ties go to the faster tier);
/// vram_bytes and ram_bytes are the split, so nvme_bytes is bytes minus the two.
/// copy_ms_per_step is the time the non-VRAM part spends on its lane each step.
/// fits is true when the floor landed in a usable tier; false when the class was
/// kept in the slowest tier because nothing else could hold its floor, and then
/// why names the tier and the shortfall.
struct Place {
    ClassId id = ClassId::Dense;
    Tier tier = Tier::Ram;
    unsigned long long bytes = 0;
    double copy_ms_per_step = 0.0;
    bool fits = false;
    const char* why = "";
    unsigned long long vram_bytes = 0;
    unsigned long long ram_bytes = 0;
};

/// The solver's answer: one Place a class, the Machine it was solved for, and the
/// text the why pointers refer to.  complete is false when any class missed its
/// floor.  The copy constructor relinks the why pointers, so a Placement may be
/// copied or returned by value safely.
///
/// The step is carried here as three numbers, never as a caller input:
/// compute_ms is what the resident read costs at vram_bps, copies_ms is the sum
/// of the places' copy_ms_per_step, and step_ms is compute + copies, or the
/// Machine's measured_step_ms when a real run supplied one.  step_measured says
/// which.  step_refusal names the zero field that stopped the derivation ("" when
/// a step was derived), so a zero lane is refused by name and never infinity.
struct Placement {
    static constexpr int kMax = Table::kMax;
    static constexpr int kWhy = 96;

    int n = 0;
    bool complete = true;
    Machine machine{};
    ModelWork work{};
    Place places[kMax]{};
    char text[kMax][kWhy]{};
    double compute_ms = 0.0;
    double copies_ms = 0.0;
    double step_ms = 0.0;
    bool step_measured = false;
    const char* step_refusal = "";

    Placement() = default;
    Placement(const Placement& other);
    Placement& operator=(const Placement& other);

    /// Point every Place.why at this object's own text slot.
    void relink();
};

/// The safety factor on the traffic test: a class must move its bytes inside the
/// step with a quarter of the budget still spare.  1.25.
constexpr double kSolverSafety = 1.25;

/// The rate a tier is tested against, bytes a second: VRAM's own bandwidth, host
/// RAM's, or the disk's.  Zero for a value outside the enum or an unmeasured lane.
double tier_rate_bps(const Machine& m, Tier t);

/// The lane a non-VRAM class rides to reach the card, bytes a second: PCIe for a
/// class in RAM or on disk, and 0 for VRAM (a resident class copies nothing a
/// step).  Never zero when another lane can stand in, so a copy is never infinite.
double tier_serving_bps(const Machine& m, Tier t);

/// The compute side of one step, milliseconds: the active bytes a token reads at
/// the card's own bandwidth.  This is the resident read of the whole active set
/// (dense, the eight experts a layer over every MoE layer, and the PLE rows a
/// token needs), so it is the cost when everything stays in VRAM.  A streamed
/// placement adds its PCIe copies on top with streamed_step_ms().  Returns 0 when
/// vram_bps was not measured; solve() names that field in step_refusal.
double resident_step_ms(const Machine& m, const ModelWork& w);

/// The step the placement actually pays, milliseconds: resident_step_ms() plus the
/// sum of the placement's own copy_ms_per_step.  Charging the full resident read
/// and then the copies is deliberately conservative: a byte that crosses PCIe is
/// counted on both lanes, so the prediction cannot flatter a streaming card.
/// Returns 0 when either the compute read or any copy lane it needs is unmeasured;
/// *why then names the zero field ("" when the step is derived).
double streamed_step_ms(const Machine& m, const ModelWork& w, const Placement& p,
                        const char** why);

/// Solve the whole machine.  needs holds n rows; n is clamped to [0, kMax]; work
/// is the model's per-token read set.  When out_tiers is not null it receives one
/// Tier a class, in the caller's class order, so the caller can index by its own
/// ClassNeed array.  Deterministic: the same Machine, work and needs give the same
/// Placement on every run.  The step is derived here (see resident_step_ms and
/// streamed_step_ms) and stored on the Placement; a Machine::measured_step_ms
/// overrides it and step_measured says so.
Placement solve(const Machine& m, const ModelWork& w, const ClassNeed* needs, int n,
                Tier* out_tiers);

/// True when every class with a floor landed, and the PCIe copy time summed over
/// the classes that keep bytes in RAM is below 80 percent of the step.  A step
/// that is mostly copies is not a viable placement even when everything fits.
bool viable(const Placement& p);

/// One line: the tier each class landed in, then
/// "compute <x> ms + copies <y> ms = <z> ms, predicted <n> t/s", marked PREDICTED.
/// compute and copies are the Placement's own derived numbers.  This is arithmetic
/// on the plan, not a measured speed.
std::string ladder_summary(const Placement& p);

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_SOLVER_HPP_
