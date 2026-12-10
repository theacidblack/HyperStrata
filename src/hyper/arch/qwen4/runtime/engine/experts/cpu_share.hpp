// src/hyper/arch/qwen4/runtime/engine/experts/cpu_share.hpp - the CPU's share of one call's non-resident
// routed experts (moe_rows()), kept as a pure rule so a host test pins it.
//
// A small call copies only the experts it routes to, leaves the others outside VRAM to the CPU, and computes
// the two sides beside each other.  The CPU takes the experts the fewest tokens chose (a copy costs the same
// for any expert, while the CPU's cost grows with its tokens), a number of them set by a share that is one
// bucket a call size: under 64 tokens, then 64, 128, 256 and 512+.  In auto mode the share is tuned once a
// call toward the split that would have had both sides finish together, under a linear-time assumption.
//
// n_cpu = lround(share * n_spare); the update is clamp(0.5*share + 0.5*g/(c+g), 0.05, 0.95), with
// s = n_cpu/n_spare, c = cpu_ms/s and g = gpu_ms/(1-s).  A bucket whose call measured neither side keeps its
// share: nothing is guessed from walls that do not exist.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>

namespace hyper {
namespace cpu_share {

// One share a call size: under 64 tokens, then 64, 128, 256 and 512+ (bit_width(n) - 6, clamped).
inline constexpr int kBuckets = 5;

// The bucket a call of `n` tokens reads its share from.  n <= 0 reads bucket 0.
inline int bucket_of(int n) noexcept {
    const unsigned u = n > 0 ? (unsigned) n : 0u;
    return std::clamp((int) std::bit_width(u) - 6, 0, kBuckets - 1);
}

// The number of the call's non-resident experts the CPU takes: lround(share * n_spare), kept in [0, n_spare].
// A share outside [0, 1] is clamped first, so a fixed operator share can never take more than there is.
inline int partition(double share, int n_spare) noexcept {
    if (n_spare <= 0) return 0;
    const double s = std::clamp(share, 0.0, 1.0);
    const int n = (int) std::lround(s * (double) n_spare);
    return std::clamp(n, 0, n_spare);
}

// One auto-mode update of a bucket's share.  `cpu_ms` is the host side's wall and `gpu_ms` the card's for the
// same call, `n_cpu`/`n_spare` the split it ran.  Returns `share` unchanged when the split leaves nothing to
// trade (n_cpu == 0 or n_cpu == n_spare) or when either wall is missing: a bucket with no walls keeps its
// share rather than guessing one.
inline double update(double share, int n_cpu, int n_spare, double cpu_ms, double gpu_ms) noexcept {
    if (n_spare <= 0 || n_cpu <= 0 || n_cpu >= n_spare) return share;
    if (!(cpu_ms > 0.0) || !(gpu_ms > 0.0)) return share;
    const double s = (double) n_cpu / (double) n_spare;
    if (s <= 0.0 || s >= 1.0) return share;
    const double c = cpu_ms / s, g = gpu_ms / (1.0 - s);
    if (!(c > 0.0) || !(g > 0.0) || !(c + g > 0.0)) return share;
    return std::clamp(0.5 * share + 0.5 * g / (c + g), 0.05, 0.95);
}

}  // namespace cpu_share
}  // namespace hyper
