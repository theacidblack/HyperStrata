// runtime/net_load/fit.hpp - the answer a user gets before the run: it fits, it almost fits,
// it does not fit well, or it does not fit at all.
//
// The solver decides where each class of memory goes.  This file judges that placement against
// the machine the probe measured and says, in four named states and one sentence, what the user
// will get.  It is pure arithmetic: no CUDA, no Engine, no model, no allocation beyond the report
// string and the advice text.  Nothing here is a measurement; decode_ceiling_tps is a PREDICTION
// from the placement's own compute read and copy costs.
//
// solver.hpp owns ClassNeed, Place and Placement.  This header includes it and judges the placement
// it produces; it declares no shape of its own, so one translation unit may include both headers
// without a redefinition.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_FIT_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_FIT_HPP_

#include <cstdint>
#include <string>

#include "runtime/net_load/classes.hpp"
#include "runtime/net_load/probe.hpp"
#include "runtime/net_load/solver.hpp"

namespace hyper::net_load {

/// The four answers, best first.
enum class Fit : unsigned char { Roomy, Tight, Degraded, Refused };

/// "roomy" | "tight" | "degraded" | "refused"; "unknown" off the end.
const char* fit_name(Fit f);

/// The copies fraction of one step at which each state begins.
constexpr double kRoomyCopiesFraction = 0.25;
constexpr double kTightCopiesFraction = 0.60;
constexpr double kRefuseCopiesFraction = 0.80;

/// Guess and prefetch depths the fit recommends on top of the configured values.  Roomy keeps the
/// configured depths; Tight drops to 3/2, Degraded to 2/1, Refused to 0/0.
int recommended_guess_depth(Fit fit, int configured);
int recommended_prefetch_depth(Fit fit, int configured);

/// One line a load: the predicted ceiling, the copies share, the shortfall, the worst class, the
/// advice and, last, the fit name.  Ends with "fit=<name>" so a log can be grepped by state.
struct FitReport {
    Fit fit = Fit::Refused;
    double compute_per_step_ms = 0.0;  // the resident read, from the placement's model
    double decode_ceiling_tps = 0.0;   // 1000 / (compute_ms + copies_per_step_ms), PREDICTED
    double copies_per_step_ms = 0.0;
    std::uint64_t shortfall_bytes = 0;
    ClassId worst = ClassId::Dense;
    const char* advice = "";
    std::string line() const;
};

/// Judge a placement.  needs is the solver's own need list.  The step is the placement's own:
/// compute_ms from the model's read set at vram_bps plus the placement's copy_ms_per_step, or the
/// Machine's measured_step_ms when a live run supplied one (a measured step always wins).  There is
/// no caller step constant; the fit reads the placement it was handed.  The report is deterministic
/// for one input.  advice points at storage owned by this module and valid until the next assess();
/// read or copy it before calling again.
FitReport assess(const Measured& m, const Placement& p, const ClassNeed* needs, int n);

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_FIT_HPP_
