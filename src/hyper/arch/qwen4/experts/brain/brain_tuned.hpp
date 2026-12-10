// src/hyper/arch/qwen4/experts/brain/brain_tuned.hpp - the one tuned set for the expert brain and the
// net-load scheduler, behind HYPER_QWEN4_BRAIN_TUNED.
//
// The arm is read once, here, and its compiled default is OFF: unset, empty, "0", "off", "no" and
// "false" all return today's constants field for field, so off restores the pre-tuning behaviour
// byte for byte. Any other word turns the tuned set on. Every tuned value lives in this one struct;
// a call site reads one field and never re-tests the arm, so there is no scatter of ifs to drift.
//
// The evidence for each field is the log table in TUNING.md beside this file. Unmeasured stays
// PENDING: no field here claims a speed, and a same-binary A/B is still owed before any of it
// becomes a default.
#ifndef HYPER_QWEN4_EXPERTS_BRAIN_BRAIN_TUNED_HPP
#define HYPER_QWEN4_EXPERTS_BRAIN_BRAIN_TUNED_HPP

#include <cstdlib>
#include <cstring>

namespace hyper::expert_brain {

/// The tuned set. Every default is the constant in force today, so BrainTunedValues{} is the off arm:
///   adapt_every                256   Weights::adapt_every (tiers.hpp)
///   prec_hi                    0.8f  Conductor live-depth rise threshold (conductor.cpp)
///   schedule_safety_fraction   0.10  Scheduler::safety_fraction_ (runtime/net_load/schedule.hpp)
struct BrainTunedValues {
    int adapt_every = 256;
    float prec_hi = 0.8f;
    double schedule_safety_fraction = 0.10;
};

/// The pure arm switch, split out so a host test can pin both arms without touching the process
/// environment twice. Unset or empty, or a 0/off/no/false word, is off: the compiled default.
inline bool brain_tuned_on_for(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0 ||
        std::strcmp(v, "false") == 0)
        return false;
    return true;
}

/// HYPER_QWEN4_BRAIN_TUNED, read once per process. Compiled default OFF.
inline bool brain_tuned_on() {
    static const bool on = brain_tuned_on_for(std::getenv("HYPER_QWEN4_BRAIN_TUNED"));
    return on;
}

/// The values for one arm state: off returns every field at its old literal, on returns the tuned
/// literals TUNING.md names. Pure, so both arms are pinnable in one test process.
inline BrainTunedValues brain_tuned_values_for(bool on) {
    BrainTunedValues v;
    if (on) {
        v.adapt_every = 64;
        v.prec_hi = 0.7f;
        v.schedule_safety_fraction = 0.05;
    }
    return v;
}

/// The live tuned set: the off values unless HYPER_QWEN4_BRAIN_TUNED was set at the first read.
inline const BrainTunedValues& brain_tuned() {
    static const BrainTunedValues v = brain_tuned_values_for(brain_tuned_on());
    return v;
}

}  // namespace hyper::expert_brain

#endif  // HYPER_QWEN4_EXPERTS_BRAIN_BRAIN_TUNED_HPP
