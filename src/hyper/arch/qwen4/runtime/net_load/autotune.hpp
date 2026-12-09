// runtime/net_load/autotune.hpp - the engine sizes itself, once, from the machine.
//
// The probe measures the lanes, the solver places every class of memory, the fit
// judges that placement.  This file binds the three into one answer the run can
// use directly: every field resolved, no sentinel left for the caller to read.
//
// A Tuning is the whole setup of a run: the RAM expert pool, the prefetch depth,
// whether the KV lives on the host and how much of it, whether the indexer has a
// tier and how much RAM and disk it takes, the drafter depth, both batch sizes and
// the fit state.  The caller applies it and refuses by name when fit is Refused;
// there is no -1 to mean "you decide", because nothing here is left undecided.
//
// An operator value always wins.  TuningLimits carries only the fields that were
// set by hand (a value of -1 means "derive this one"); the autotuner applies the
// hand values last, over the derived ones.  A refused plan is never patched: the
// caller must refuse rather than guess.
//
// The result is cached so a second start skips the probe.  The cache is versioned
// and keyed by the device, its VRAM, the driver and the model hash; a version or
// key mismatch is ignored with one line, never applied.  No environment variable,
// no global, no clock: the same inputs give the same Tuning on every run.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_AUTOTUNE_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_AUTOTUNE_HPP_

#include <cstdint>
#include <string>

#include "runtime/net_load/fit.hpp"
#include "runtime/net_load/probe.hpp"
#include "runtime/net_load/solver.hpp"

namespace hyper::net_load {

/// Bumped when the meaning of a cached field changes.  A cache written under
/// another version is ignored; the probe runs again and the fresh Tuning is saved.
constexpr int kAutotuneCacheVersion = 1;

/// What the model asks of one step, independent of where it is placed, is
/// ModelWork in solver.hpp - the solver owns it because it is the lowest header.
/// fit.hpp and this file both include solver.hpp, so there is exactly one
/// definition.  Its per-token read set drives the derived step; its device_bps is
/// the card's own bandwidth (0 falls back to the copy lane); its measured_step_ms
/// is a live run's step and wins over the model.

/// Everything a run needs, every value resolved.  A refused plan carries the
/// refusal in fit and zero everywhere else, so the caller refuses instead of
/// reading a half-filled setup.
struct Tuning {
    std::uint64_t ram_experts_mib = 0;
    int prefetch_depth = 0;
    bool kv_host = false;
    int kv_host_mib = 0;
    bool idx_tier = false;
    int idx_tier_ram_mib = 0;
    int idx_tier_nvme_mib = 0;
    int draft_depth = 0;
    int prompt_batch = 0;
    int decode_batch = 0;
    Fit fit = Fit::Refused;
};

/// The operator's hand values.  -1 is "not set"; 0 is a real value for every field
/// except kv_host and idx_tier, which read as off, and their dependent sizes then
/// default to zero unless named here too.
struct TuningLimits {
    int ram_experts_mib = -1;
    int prefetch_depth = -1;
    int kv_host = -1;
    int kv_host_mib = -1;
    int idx_tier = -1;
    int idx_tier_ram_mib = -1;
    int idx_tier_nvme_mib = -1;
    int draft_depth = -1;
    int prompt_batch = -1;
    int decode_batch = -1;
};

/// The identity a cache is valid for.  A device rename, a VRAM change, a new driver
/// or a different model file invalidates it; a cache for another identity is never
/// applied.
struct CacheKey {
    std::string device;
    std::uint64_t vram_mib = 0;
    std::string driver;
    std::uint64_t model_hash = 0;
};

/// Solve the placement, judge the fit, and derive every field from it.  needs holds
/// n rows in the caller's class order.  Deterministic for the same inputs.
Tuning autotune(const Measured& m, const ModelWork& work, const ClassNeed* needs, int n,
                const TuningLimits& limits);

/// Read a cache.  True only when the file is present, its version matches and its
/// key equals this machine, in which case out is replaced whole.  A missing file is
/// silent (false, no note); a version or key mismatch sets out untouched, writes
/// one line to stderr, and fills *note with that same line when note is not null.
bool load_cache(const std::string& path, const CacheKey& key, Tuning& out,
                std::string* note = nullptr);

/// Write a cache.  False when the path cannot be written; the caller then runs with
/// the fresh Tuning and does not fail the run.
bool save_cache(const std::string& path, const CacheKey& key, const Tuning& t);

/// Three to six ASCII lines, one per decision, each naming the number it came from.
/// Lines are separated by '\n' with no trailing newline.  Greppable by "auto: ".
std::string explain(const Tuning& t, const FitReport& fit);

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_AUTOTUNE_HPP_
