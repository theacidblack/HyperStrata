"""tests/core/qwen4_cpu_share_cap_test.py - HYPER_QWEN4_CPU_SHARE_CAP locks the CPU share small.

Owner order 2026-12-11: router cache is default ON and the CPU share must shrink hard - real measured
runs showed 13-22% of expert touches computed on the CPU; the rest belong on the GPU (the router flood
lands copies, the card computes).  This lands a hard ceiling on the adaptive split in moe_rows()
(runtime/engine/experts/cpu_share.hpp + rows.cpp, the one place the picked share is read):

- the adaptive update's ceiling is min(0.95, cap), and the picked share itself is clamped where
  moe_rows() reads it - fixed --cpu-share exactly as the adaptive bucket - so no share above cap()
  ever reaches partition(), bucket init (0.25) included;
- unset or refused (junk, negative, above 1, NaN/Inf) the cap is 0.10 while the router cache is
  armed (read in moe.cpp's own mirrored shape) and 0.95 - today's split byte for byte - while it is
  not; an explicit float in [0, 1] is the cap as written (0.95 = arm-off identity, 0 = no CPU share);
- picks above the cap do NOT vanish: they stay off on_cpu_ and take the staged GPU groups
  (build_groups carries every non-on_cpu spare), exactly as a share below 1 has always left its
  residual there.  No divide-by-zero or starvation: lround(0.10 * n_spare) is 0 for n_spare < 5 and
  the card simply takes all of them (partition's host test pins this).

Behaviour decision (named): an explicit --cpu-share F is clamped by the cap too - the owner intent is
a lock, and the cap env is the one widening knob (HYPER_QWEN4_CPU_SHARE_CAP=0.95 restores the flag).

Not touched, by order: the HYPER_QWEN4_CPU_QUOTA budget arm in moe.cpp (separate mechanism; default
OFF since the same-binary bisect showed quota + tail-skip 2 rotting output within 200 tokens - the
comment at kCpuCompShare is that record).  The cap here never drops an expert: moe_rows()'s residual
is computed on the card, where the quota's drops were tail-skipped.  No new counters: the existing
gpu/cpu expert counters are the read-out; share_ has no print site today.

Fails on revert: dropping the env, the parse refusals, the router-mirrored default, the read-side
clamp or the capped update fails checks below.  Source-shape only: no card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
CPU_SHARE = SRC / "runtime/engine/experts/cpu_share.hpp"
ROWS = SRC / "runtime/engine/experts/rows.cpp"
MOE = SRC / "runtime/engine/experts/moe.cpp"
WIDTH = SRC / "runtime/engine/experts/prefill_share_width.hpp"
GROUP = SRC / "experts/moe_group.hpp"
ARCH = DEV / "src/hyper/arch"


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_cpu_share_cap")
    share = CPU_SHARE.read_text(encoding="utf-8")
    rows = ROWS.read_text(encoding="utf-8")
    moe = MOE.read_text(encoding="utf-8")
    width = WIDTH.read_text(encoding="utf-8")
    group = GROUP.read_text(encoding="utf-8")

    # --- the arm: one env name, read once, refused words to the router-dependent default.
    s.has(share, 'inline constexpr const char* kEnvCap = "HYPER_QWEN4_CPU_SHARE_CAP";',
          "the ceiling env is named once")
    s.has(share, "inline constexpr double kCapRouterOn = 0.10;",
          "the router-armed default cap is 0.10 (CPU = ultra-small residue)")
    s.has(share, "inline constexpr double kCapRouterOff = 0.95;",
          "the router-off default cap is 0.95, today's ceiling")
    s.has(share, "static const double c = parse_cap(std::getenv(kEnvCap), router_cache_armed())",
          "the cap is read once per process, never per call")
    parse = between(share, "inline double parse_cap(const char* value, bool router_on) noexcept {", "\n}\n")
    s.check(bool(parse), "parse_cap is found")
    s.has(parse, "if (value == nullptr || value[0] == '\\0') return dflt;",
          "unset/empty keeps the router-dependent default")
    s.has(parse, "const double v = std::strtod(value, &end);", "the value parses as a float")
    s.has(parse, "if (end == value || !(v >= 0.0) || v > 1.0 || !std::isfinite(v)) return dflt;",
          "junk, a negative, above 1 and NaN/Inf are refused by name to the default")
    s.has(parse, "if (*end != '\\0' && *end != '\\n') return dflt;",
          "a trailing junk suffix refuses the whole value")
    s.check("return 0;" not in parse, "'0' is a real cap of 0, not a control arm to the default")

    # --- the router mirror: same words, same default-on shape as moe.cpp's router_cache_arm().
    mine = between(share, "inline bool router_cache_armed() noexcept {", "\n}\n")
    theirs = between(moe, "bool router_cache_arm() {", "\n}\n")
    s.check(bool(mine) and bool(theirs), "both router-arm readers are found")
    for frag in ('std::getenv("HYPER_QWEN4_ROUTER_CACHE")',
                 "if (v == nullptr || v[0] == '\\0') return true;",
                 'std::strcmp(low, "off") == 0',
                 'std::strcmp(low, "no") == 0',
                 'std::strcmp(low, "false") == 0'):
        s.has(mine, frag, f"cpu_share.hpp mirrors moe.cpp's router reader: {frag}")
    s.has(theirs, "return v != nullptr && v[0] == '1' && v[1] == '\\0';",
          "moe.cpp keeps its router reader: exact 1 only, default off")

    # --- the lock: clamp_share on the picked share, capped partition and capped update.
    s.has(share, "inline double clamp_share(double share, double ceiling) noexcept {",
          "clamp_share(share, ceiling) is the one lock")
    s.has(share, "inline double clamp_share(double share) noexcept { return clamp_share(share, cap()); }",
          "the env clamp reads the process cap")
    s.has(share, "const double s = clamp_share(share, ceiling);",
          "partition() clamps before the round, under any ceiling")
    upd = between(share, "inline double update(double share, int n_cpu, int n_spare, double cpu_ms, double gpu_ms, double ceiling) noexcept {",
                  "\n}\n")
    s.has(upd, "const double hi = std::min(0.95, cap_clamped(ceiling));",
          "the adaptive update's ceiling is min(0.95, cap)")
    s.has(upd, "const double lo = hi < 0.05 ? 0.0 : 0.05;",
          "the 0.05 floor drops under a tighter cap, so lo never exceeds hi")
    s.has(share, "return update(share, n_cpu, n_spare, cpu_ms, gpu_ms, 0.95);",
          "the uncapped update stays today's rule byte for byte (cap 0.95 identity)")

    # --- the split sites in moe_rows(): one clamped read feeds both branches; the tune is capped.
    s.has(rows, "const double s = cpu_share::clamp_share(opt_.cpu_share > 0 ? std::min(opt_.cpu_share, 1.f) : share_[size]);",
          "the picked share - fixed --cpu-share and adaptive bucket alike - is clamped where moe_rows() reads it")
    s.eq(rows.count("cpu_share::clamp_share(opt_.cpu_share"), 1,
         "the lock is applied in exactly one read")
    s.has(rows, "n_cpu = cpu_share::partition(s, n_spare);",
          "the clamped share is what the plain branch partitions")
    s.has(rows, "n_cpu = prefill_share_width::take(s, n_spare, (int) spare_.size());",
          "the width branch partitions the same clamped share")
    s.has(width, "return std::min(admitted, cpu_share::partition(share, streamed));",
          "the width take can only narrow the clamped share, never widen past it")
    s.has(rows, "share_[size] = cpu_share::update(share_[size], n_cpu, n_spare, cpu, gpu, cpu_share::cap());",
          "the auto-mode tune stores under the same ceiling the read applies")

    # --- picks above the cap take the GPU path: nothing is dropped, no counter moves.
    s.has(rows, "for (int j = 0; j < n_cpu; ++j) on_cpu_[(size_t) spare_[(size_t) j]] = 1;",
          "only the capped count is marked on_cpu; the residual stays card-side")
    s.has(group, "if (count[e] > 0 && slot[e] == nullptr && !sent[e] && !on_cpu[e]) group.push_back(e);",
          "build_groups carries every non-on_cpu spare into the card's groups, cap or no cap")
    s.lacks(rows, "tail_experts", "the cap is not a tail drop: no expert leaves the layer uncomputed")
    s.lacks(share, "HYPER_QWEN4_CPU_QUOTA", "the quota arm is not this mechanism and is not named here")

    # --- the quota arm is untouched: still default-off, still the tail-ride it always was.
    s.has(moe, "constexpr double kCpuCompShare = 0.05;", "the quota constant is unchanged")
    s.has(moe, 'std::getenv("HYPER_QWEN4_CPU_QUOTA")', "the quota env is unchanged")
    s.has(moe, "if (!cpu_comp_on()) return 1 << 28;",
          "the quota stays default-off (the corruption record at kCpuCompShare stands)")
    s.has(moe, "DISABLED BY DEFAULT since 2026-12-11 (owner rig A/B)",
          "the quota corruption history in the comment is untouched")
    s.eq(moe.count("cpu_share::"), 0,
         "moe.cpp reads no cpu_share: decode's host set is the quota/tail-skip mechanism, not this cap")

    # --- no other engine learned the cap.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("HYPER_QWEN4_CPU_SHARE_CAP" not in text and "kCapRouterOn" not in text,
                f"{unit} keeps its own CPU share")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
