// runtime/net_load/probe.hpp - the startup hardware probe.
//
// The engine sizes itself from the machine it is running on, not from the rig it
// was tuned on.  This header is that measurement as data: four lane rates, the
// memory the host reported and the core count, all measured once at startup and
// kept by the caller in a ProbeCache.  Nothing here is read from an environment
// variable and nothing is a global.
//
// The two PCIe lanes need a card, so the caller passes the timed copy in as a
// function.  The host lanes (RAM, NVMe) are measured here with host code only, so
// a test links and runs this file without a card.  A measurement that fails is
// left at 0 and named in Measured::missing; complete goes false.  A zero is never
// a guessed default.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_PROBE_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_PROBE_HPP_

#include <cstdint>
#include <functional>
#include <string>

namespace hyper::net_load {

// One timed copy of bytes.  Returns true and fills seconds on success; returns
// false (or a non-positive seconds) when the copy failed.  The caller owns the
// CUDA call behind it; this header never includes CUDA.
using TimedCopy = std::function<bool(std::uint64_t bytes, double& seconds)>;

// What the caller already knows before the probe runs.  The PCIe lambdas are the
// card side; the rest are values the engine queried.  nvme_temp_path is a real
// file path the probe may write and delete; an empty path leaves the NVMe lane
// unmeasured.
struct ProbeInputs {
    TimedCopy pcie_h2d;
    TimedCopy pcie_d2h;
    std::uint64_t vram_total_bytes = 0;
    std::uint64_t vram_free_bytes = 0;
    std::uint64_t ram_total_bytes = 0;
    std::string nvme_temp_path;
    int cores = 0;
};

// The measured machine.  Each lane is bytes/second; 0 means it was not measured.
struct Measured {
    double pcie_h2d_bps = 0.0;
    double pcie_d2h_bps = 0.0;
    double ram_bps = 0.0;
    double nvme_read_bps = 0.0;
    std::uint64_t vram_bytes = 0;
    std::uint64_t ram_bytes = 0;
    std::uint64_t nvme_free_bytes = 0;
    double disk_ms_per_mib = 0.0;
    int cores = 0;
    bool complete = true;
    const char* missing = "";  // the first lane that failed, or "" when complete
};

// The caller keeps one of these for the life of the engine.  It is small, has no
// pointer to anything the probe owns, and is copied nowhere.
struct ProbeCache {
    bool valid = false;
    Measured measured{};
};

// The sizes, chosen so a copy is long enough to beat launch and file overhead
// and short enough to finish at startup.
constexpr std::uint64_t kPcieProbeBytes = 64ull << 20;  // 64 MiB
constexpr std::uint64_t kRamProbeBytes = 256ull << 20;  // 256 MiB
constexpr std::uint64_t kNvmeProbeBytes = 32ull << 20;  // 32 MiB

// Measure every lane.  Each lane runs twice and keeps the best; a lane that fails
// both runs is 0 and marks the record incomplete with its field name.  The RAM
// and NVMe lanes use host code only; a failed allocation or file marks them too.
Measured measure(const ProbeInputs& in);

// Measure once and cache in the caller's struct.  The second call returns the
// first result and runs nothing.
const Measured& cached_measure(ProbeCache& cache, const ProbeInputs& in);

// The step time the solver should plan with: base_ms plus the time to move one
// MiB over the slowest measured lane.  A zero (unmeasured) lane adds nothing, so
// a missing lane never makes the prediction infinite; with no lane at all the
// answer is base_ms.
double effective_step_ms(const Measured& m, double base_ms);

// One line for the startup log:
//   hyper: net-load probe: pcie <X> GB/s up, <Y> GB/s down, ram <Z> GB/s,
//   nvme <W> GB/s, cores <C>
// An incomplete record prints only the missing field name and no numbers.
std::string report_line(const Measured& m);

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_PROBE_HPP_
