"""tests/core/qwen4_brain_half_life_test.py - the expert brain's half-life answers to the set's rhythm, not to the
hit rate.

The defect (adaptive audit 2026-12-10 #2, `residency.md`).  The brain's half-life target was four times a
*hit-weighted mean* reuse gap.  Every routed expert is a hit whether it is resident or not, so that mean is
degenerate: for a stream that routes `top_k` experts a token out of `E`, each expert has return period `g_i`
and `sum_i 1/g_i = top_k`, so the hit-weighted mean is `E / sum_i 1/g_i = E / top_k` - 256 / 8 = 32 written
tokens at this model - in *every* workload, warm or cold.  The target was therefore 4 * 32 = 128, the
`half_min` floor, for the life of a run.  The measured harm beside the five-default b25 bundle: hit 83-87%
-> 53-56%, decode 38.8 -> 26.2 t/s, at a steady 85% hit rate that the next request simply repeated.

The fix pinned here:
  - the gap is kept per expert (`Slot::gap`), and the target is four times the *median* of those gaps, the
    same law `core/expert_policy.hpp`'s `target_half_life()` already speaks;
  - one clamped step (`kHalfStepShare` of the current value) per `kHalfAdaptEvery` written tokens, never per
    token, and only once `kHalfMinSamples` gaps exist;
  - a warm cache (precision >= `kHalfWarmHit`) never targets below its current half-life, so steady hits can
    hold or lengthen the memory but never walk it down;
  - the brain stays the sole half-life writer while armed and the only reader is residency's pool; the
    hit-target nudge stays deleted; brain default-on and `HYPER_BRAIN=0` are untouched; `decay_round` is
    untouched.

The arithmetic below mirrors `half_life_step()` and `median_gap()` in
`src/hyper/arch/qwen4/experts/brain/tiers.hpp` exactly: the same constants, the same clamp order, the same
upper-median index.  No card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
BRAIN = SRC / "experts/brain"

# --- the mirror ----------------------------------------------------------------------------------------
# Every constant is the C++ value; a drift in tiers.hpp is caught by the source pins below, not by luck.
K_HALF_GAP_PER_HALF = 4.0      # kHalfGapPerHalf
K_HALF_STEP_SHARE = 0.25       # kHalfStepShare
K_HALF_ADAPT_EVERY = 256       # kHalfAdaptEvery
K_HALF_MIN_SAMPLES = 8         # kHalfMinSamples
K_HALF_WARM_HIT = 0.75         # kHalfWarmHit
HALF_MIN = 128.0               # Weights::half_min / kPolicyHalfMin
HALF_MAX = 4096.0              # Weights::half_max / kPolicyHalfMax
TOP_K = 8                      # Qwen4: 8 routed experts a token a layer
EXPERTS = 256                  # Qwen4: 256 experts a layer


def median_gap(values: list[float]) -> float:
    """Mirror of median_gap(): the (n / 2)th smallest value, 0 for no sample."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def half_life_step(half: float, target: float, lo: float, hi: float, warm: bool) -> float:
    """Mirror of half_life_step(): clamp the target, hold a warm cache, clamp the step, clamp the result."""
    l = lo if lo <= hi else hi
    h = hi if lo <= hi else lo
    t = min(max(target, l), h)
    if warm and t < half:
        t = half
    most = half * K_HALF_STEP_SHARE
    step = min(max(t - half, -most), most)
    return min(max(half + step, l), h)


def drive_per_pass(gaps: list[float], hit: float, half: float = 256.0, passes: int = 40) -> list[float]:
    """One half-life pass a cadence over a fixed-rhythm gap sample; returns the trace including `half`."""
    trace = [half]
    target = K_HALF_GAP_PER_HALF * median_gap(gaps) if len(gaps) >= K_HALF_MIN_SAMPLES else None
    warm = hit >= K_HALF_WARM_HIT
    for _ in range(passes):
        if target is not None:
            half = half_life_step(half, target, HALF_MIN, HALF_MAX, warm)
        trace.append(half)
    return trace


def old_law_target(gaps: list[float], hits: list[float]) -> float:
    """The deleted law: four times the hit-weighted mean gap, clamped to the range."""
    total_hits = sum(hits)
    mean = sum(g * n for g, n in zip(gaps, hits)) / total_hits
    return min(max(K_HALF_GAP_PER_HALF * mean, HALF_MIN), HALF_MAX)


def rhythm_gaps() -> list[float]:
    """256 experts with a skewed return period: 40 hot, then a long tail, scaled so the stream routes
    exactly TOP_K experts a token (`sum_i 1/g_i = TOP_K`).  This is a workload shape, not a measurement."""
    raw = [40.0 + 4.0 * i for i in range(40)]                      # 40 hot experts: 40 .. 196 tokens
    raw += [240.0 * (i ** 1.15) for i in range(1, EXPERTS - 39)]    # a long tail up to several thousand
    rate = sum(1.0 / g for g in raw)
    scale = rate / float(TOP_K)
    return [g * scale for g in raw]


def main() -> int:
    s = Suite("qwen4_brain_half_life")

    tiers_hpp = (BRAIN / "tiers.hpp").read_text(encoding="utf-8")
    tiers_cpp = (BRAIN / "tiers.cpp").read_text(encoding="utf-8")
    conn = (BRAIN / "conductor.cpp").read_text(encoding="utf-8")
    resid = (SRC / "runtime/engine/experts/residency.cpp").read_text(encoding="utf-8")
    load_cpp = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")

    # --- 1. The mean is gone, the per-expert gap and the median are in.  A revert to the hit-weighted EWMA
    #        fails the first two checks.
    s.lacks(tiers_hpp, "ewma_gap_", "the degenerate global mean gap is gone from the header")
    s.lacks(tiers_cpp, "ewma_gap_", "the degenerate global mean gap is gone from the state machine")
    s.has(tiers_hpp, "float gap = 0.f;", "the reuse gap is kept per expert")
    s.has(tiers_cpp,
          "s.gap = s.gap > 0.f ? s.gap * (1.f - kGapAlpha) + fd * kGapAlpha : fd;",
          "observe_layer fades each expert's own gap")
    s.has(tiers_cpp, "const float g = slot_[(std::size_t) idx].gap;",
          "the pass reads the per-expert gaps, not a global scalar")
    s.has(tiers_cpp, "const float target = kHalfGapPerHalf * median_gap(gap_scratch_.data(), n);",
          "the target is four times the MEDIAN gap")

    # --- 2. The law's constants and both pure functions live in the header, so this file mirrors code.
    s.has(tiers_hpp, "inline constexpr float kHalfGapPerHalf = 4.f;", "four gaps is the target")
    s.has(tiers_hpp, "inline constexpr float kHalfStepShare = 0.25f;", "one pass moves at most a quarter")
    s.has(tiers_hpp, "inline constexpr long long kHalfAdaptEvery = 256;", "the pass cadence is 256 tokens")
    s.has(tiers_hpp, "inline constexpr int kHalfMinSamples = 8;", "eight gaps before a pass may move it")
    s.has(tiers_hpp, "inline constexpr float kHalfWarmHit = 0.75f;", "75% hits is the warm edge")
    s.has(tiers_hpp, "inline float half_life_step(float half, float target, float lo, float hi, bool warm) {",
          "the step is one pure function")
    s.has(tiers_hpp, "inline float median_gap(float* v, int n) {", "the median is one pure function")
    s.has(tiers_hpp, "if (warm && t < half) t = half;", "a warm cache never targets below its half-life")
    s.has(tiers_hpp, "std::nth_element(v, v + mid, v + n);", "the median is sort-free and allocation-free")
    s.has(tiers_cpp, "gap_scratch_.reserve(n);", "the median buffer is reserved once in the constructor")

    # --- 3. The cadence, and the warm read, are in the one place that can move the half-life.
    s.has(tiers_cpp, "if (gap_dirty_ && half_adapt_at_ >= kHalfAdaptEvery) {",
          "the pass is gated by the written-token cadence, not run per token")
    s.has(tiers_cpp, "half_adapt_at_ = 0;\n        move_half_life();",
          "the cadence calls the one pass")
    s.has(tiers_cpp, "const bool warm = precision() >= kHalfWarmHit;",
          "the warm edge reads the measured precision, the engine's own hit rate")
    s.has(tiers_cpp, "if (n < kHalfMinSamples) return;",
          "too few gaps leaves the half-life where it is")
    s.has(tiers_cpp, "half_ = half_life_step(half_, target, lo, hi, warm);",
          "the move goes through the pinned pure function")
    s.has(tiers_hpp, "void move_half_life();", "one private pass owns the arithmetic")
    s.has(tiers_cpp, "void Brain::move_half_life() {", "and it is defined in the state machine")

    # --- 4. One writer, one reader; the lobotomy's record stays true.
    s.has(resid, "if (!brain_on_) policy_->adapt_half_life();",
          "the policy moves the half-life only while the brain is off")
    s.has(resid, "conductor_->half_life()", "residency reads the brain's half-life when it is armed")
    s.lacks(resid, "nudge_half_life", "the hit-target nudge writer stays deleted")
    s.has(load_cpp, "const bool arm = !(v != nullptr && v[0] == '0' && v[1] == '\\0');",
          "brain stays default-on and only the exact word 0 disarms it")
    s.has(conn, "int Conductor::decay_round(const Tick& t, Action* out, int cap, const Action* existing, "
                "int n_existing) const {",
          "decay_round's signature is untouched")
    s.has(conn, "constexpr int kDecayCadence = 32;", "and its cadence is untouched")

    # --- 5. Arithmetic: the deleted law floors at 128 for the very workload the new law grows.
    gaps = rhythm_gaps()
    hits = [1.0 / g for g in gaps]                       # hits a token per expert (renewal: n_i / T = 1 / g_i)
    s.check(abs(sum(hits) - TOP_K) < 1e-9,
            "the sample routes exactly top_k experts a token")
    weighted_mean = sum(g * n for g, n in zip(gaps, hits)) / sum(hits)
    s.check(abs(weighted_mean - EXPERTS / TOP_K) < 1e-6,
            f"the hit-weighted mean gap is E/top_k = 32 in any workload (got {weighted_mean:.6f})")
    s.check(old_law_target(gaps, hits) == HALF_MIN,
            "the deleted law's target is the 128 floor for this workload")
    new_target = min(max(K_HALF_GAP_PER_HALF * median_gap(gaps), HALF_MIN), HALF_MAX)
    s.check(new_target > old_law_target(gaps, hits),
            f"the median law's target is above the floor (got {new_target:.1f})")
    s.check(median_gap(gaps) > weighted_mean,
            "the median gap is above the degenerate mean")

    # --- 6. Steady 85% hits do not pin the half-life at the floor: it climbs, monotonically, from 256.
    trace = drive_per_pass(gaps, hit=0.85)
    s.check(all(b >= a for a, b in zip(trace, trace[1:])), "an 85% hit rate never shortens the half-life")
    s.check(trace[-1] > trace[0], "and it does grow the memory")
    s.check(min(trace) >= 256.0, "it never passes below where it started")
    s.check(HALF_MIN not in trace, "the 128 floor is never reached at 85% hits")

    # --- 6b. The recorded failure exactly: 85% hits with a rhythm that says "short" must hold, not floor.
    short_gaps = [10.0] * EXPERTS
    held = drive_per_pass(short_gaps, hit=0.85, half=1024.0)
    s.check(held == [1024.0] * len(held), "a warm cache with a short-rhythm target holds its half-life")
    s.check(held[-1] != HALF_MIN, "and does not walk to 128 as the old controller did")

    # --- 7. Two-directional, clamped, and bounded: a cold cache follows the rhythm down in steps.
    trace_down = drive_per_pass([100.0] * EXPERTS, hit=0.40, half=1024.0, passes=8)
    s.check(all(b <= a for a, b in zip(trace_down, trace_down[1:])), "a cold cache shortens the half-life")
    s.check(abs(trace_down[1] - 768.0) < 1e-9, "one pass moves at most a quarter of the value (1024 -> 768)")
    s.check(abs(trace_down[-1] - 400.0) < 1e-9, "and it stops at the rhythm's target (4 * 100)")

    # --- 8. The range holds at both ends, and the step never jumps the target.
    up = half_life_step(256.0, 100000.0, HALF_MIN, HALF_MAX, False)
    s.check(abs(up - 320.0) < 1e-9, "an above-range target still moves one quarter (256 -> 320)")
    s.check(half_life_step(4000.0, 100000.0, HALF_MIN, HALF_MAX, False) == HALF_MAX,
            "growth clamps at half_max")
    s.check(half_life_step(160.0, 1.0, HALF_MIN, HALF_MAX, False) == HALF_MIN,
            "shrink clamps at half_min")
    s.check(half_life_step(1000.0, 1200.0, HALF_MIN, HALF_MAX, True) == 1200.0,
            "a target inside the step lands exactly on it")

    # --- 9. No sample, no move; and the same input twice is the same answer.
    s.check(drive_per_pass([50.0] * (K_HALF_MIN_SAMPLES - 1), hit=0.1) == [256.0] * 41,
            "fewer than eight measured gaps leaves the half-life unchanged")
    s.check(drive_per_pass(gaps, 0.85) == drive_per_pass(gaps, 0.85), "the pass is deterministic")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
