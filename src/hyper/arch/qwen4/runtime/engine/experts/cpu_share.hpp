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
//
// HYPER_QWEN4_CPU_SHARE_CAP (owner order 2026-12-11: the CPU share is LOCKED SMALL) is a hard ceiling on
// that picked share, adaptive and --cpu-share alike: no share above cap() ever reaches partition(), on
// either the fixed or the auto path, because clamp_share() is applied where moe_rows() picks s and the
// update's own ceiling is min(0.95, cap).  Unset or refused (junk, a negative, above 1, NaN/Inf) the cap
// is 0.10 while the router cache is armed (its arm read here in moe.cpp's own mirrored shape, so the two
// readers cannot disagree) and 0.95 - today's ceiling, byte for byte - while it is not.  An explicit value
// in [0, 1] is the cap as written; 0.95 restores today's split exactly, 0 sends every spare expert to the
// card.  Picks above the cap are not dropped: moe_rows() leaves them off on_cpu_ and they take the staged
// GPU groups, exactly as a share below 1 has always left its residual there.  This is not that arm's
// namesake HYPER_QWEN4_PREFILL_CPU_SHARE (a worker-pool thread ceiling) nor the width above.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace hyper {
namespace cpu_share {

// One share a call size: under 64 tokens, then 64, 128, 256 and 512+ (bit_width(n) - 6, clamped).
inline constexpr int kBuckets = 5;

// The bucket a call of `n` tokens reads its share from.  n <= 0 reads bucket 0.
inline int bucket_of(int n) noexcept {
    const unsigned u = n > 0 ? (unsigned) n : 0u;
    return std::clamp((int) std::bit_width(u) - 6, 0, kBuckets - 1);
}

// The router-cache arm in moe.cpp's own mirrored shape (router_cache_arm() there): unset or empty arms
// it, any case of 0/off/no/false disarms it, every other word arms it.  Copied, not shared, so this file
// keeps its own reader and the two cannot drift apart without a test naming both.
inline bool router_cache_armed() noexcept {
    const char* v = std::getenv("HYPER_QWEN4_ROUTER_CACHE");
    if (v == nullptr || v[0] == '\0') return true;
    char low[8];
    std::size_t n = 0;
    for (; v[n] != '\0' && n + 1 < sizeof low; ++n) {
        const char c = v[n];
        low[n] = (c >= 'A' && c <= 'Z') ? (char) (c - 'A' + 'a') : c;
    }
    low[n] = '\0';
    return !(std::strcmp(low, "0") == 0 || std::strcmp(low, "off") == 0 ||
             std::strcmp(low, "no") == 0 || std::strcmp(low, "false") == 0);
}

/// The variable the ceiling reads; --defaults and --help name the one name (owed rows, see the report).
inline constexpr const char* kEnvCap = "HYPER_QWEN4_CPU_SHARE_CAP";

/// The ceiling while the router cache is armed: the CPU keeps an ultra-small residue and the flood of
/// router-copied experts computes on the card.
inline constexpr double kCapRouterOn = 0.10;

/// The ceiling while it is not: today's update ceiling, so arm-off is today's split byte for byte.
inline constexpr double kCapRouterOff = 0.95;

inline double default_cap(bool router_on) noexcept { return router_on ? kCapRouterOn : kCapRouterOff; }

// The arm's own value: unset or empty keeps the router-dependent default, a finite float in [0, 1] is
// the cap as written, and anything else - junk, a negative, above 1, NaN or Inf - is refused by name
// and reads as that same default.  "0" is a real cap (no CPU share at all), never the control arm.
inline double parse_cap(const char* value, bool router_on) noexcept {
    const double dflt = default_cap(router_on);
    if (value == nullptr || value[0] == '\0') return dflt;
    char* end = nullptr;
    const double v = std::strtod(value, &end);
    if (end == value || !(v >= 0.0) || v > 1.0 || !std::isfinite(v)) return dflt;
    if (*end != '\0' && *end != '\n') return dflt;
    return v == 0.0 ? 0.0 : v;
}

// A cap a caller computed itself, sanitized the same way: NaN or a negative reads as today's ceiling
// (the refusal default), anything above 1 as 1.  parse_cap() already guarantees [0, 1] for the env arm.
inline double cap_clamped(double cap) noexcept {
    if (!(cap >= 0.0)) return kCapRouterOff;
    return std::min(cap, 1.0);
}

/// This process's ceiling, read once.  A call reads one double, never the environment.
inline double cap() noexcept {
    static const double c = parse_cap(std::getenv(kEnvCap), router_cache_armed());
    return c;
}

// The picked share under a ceiling: the owner lock applies to the fixed --cpu-share share exactly as to
// the adaptive buckets (an explicit cap env is how the operator widens it, 0.95 being today's split).
// A share that is not positive - junk included - takes nothing.
inline double clamp_share(double share, double ceiling) noexcept {
    if (!(share > 0.0)) return 0.0;
    return std::min(share, cap_clamped(ceiling));
}

inline double clamp_share(double share) noexcept { return clamp_share(share, cap()); }

// The number of the call's non-resident experts the CPU takes under a ceiling: lround(share * n_spare),
// kept in [0, n_spare].  The share is clamped to the ceiling first, so neither a fixed operator share nor
// a tuned bucket above the cap can take more than the ceiling allows; the residual stays for the card.
inline int partition(double share, int n_spare, double ceiling) noexcept {
    if (n_spare <= 0) return 0;
    const double s = clamp_share(share, ceiling);
    const int n = (int) std::lround(s * (double) n_spare);
    return std::clamp(n, 0, n_spare);
}

// The uncapped partition: a share outside [0, 1] is clamped to [0, 1] first, so this stays today's rule
// for a caller that already clamped its share (moe_rows() clamps once, then partitions every branch).
inline int partition(double share, int n_spare) noexcept { return partition(share, n_spare, 1.0); }

// One auto-mode update of a bucket's share under a ceiling.  `cpu_ms` is the host side's wall and `gpu_ms`
// the card's for the same call, `n_cpu`/`n_spare` the split it ran.  Returns `share` unchanged when the
// split leaves nothing to trade (n_cpu == 0 or n_cpu == n_spare) or when either wall is missing: a bucket
// with no walls keeps its share rather than guessing one (the read-side clamp_share() is what then holds
// such a bucket under the ceiling).  The measured move lands in [lo, min(0.95, cap)]: the 0.05 floor
// stands while the ceiling is above it and drops to 0 under a tighter one, so a cap of 0 stores 0 and no
// clamp ever asks for lo > hi.
inline double update(double share, int n_cpu, int n_spare, double cpu_ms, double gpu_ms, double ceiling) noexcept {
    if (n_spare <= 0 || n_cpu <= 0 || n_cpu >= n_spare) return share;
    if (!(cpu_ms > 0.0) || !(gpu_ms > 0.0)) return share;
    const double s = (double) n_cpu / (double) n_spare;
    if (s <= 0.0 || s >= 1.0) return share;
    const double c = cpu_ms / s, g = gpu_ms / (1.0 - s);
    if (!(c > 0.0) || !(g > 0.0) || !(c + g > 0.0)) return share;
    const double hi = std::min(0.95, cap_clamped(ceiling));
    const double lo = hi < 0.05 ? 0.0 : 0.05;
    return std::clamp(0.5 * share + 0.5 * g / (c + g), lo, hi);
}

// Today's update, byte for byte: the ceiling is the 0.95 the clamp always carried.
inline double update(double share, int n_cpu, int n_spare, double cpu_ms, double gpu_ms) noexcept {
    return update(share, n_cpu, n_spare, cpu_ms, gpu_ms, 0.95);
}

}  // namespace cpu_share
}  // namespace hyper
