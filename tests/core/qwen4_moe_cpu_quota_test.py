"""tests/core/qwen4_moe_cpu_quota_test.py - the CPU is the compensation lane, capped at ~5% of a token's touches.

Owner order 2026-12-11: three lanes must run at once - the GPU on resident experts, PCIe/NVMe delivering the
touched experts into VRAM, and the CPU computing the small residue that is not yet resident.  The CPU lane must
never become the token's critical path, so its share is a bound, not whatever residency leaves: at most
kCpuCompShare of a token's routed expert touches.  A decode token has 40 layers x 8 picks = 320 touches, so about
16 land on the host; the rest of the misses are escalated copy-first and, when no copy arrives this call, left to
the existing weight-ranked tail-skip rule.

moe() is one layer a call, so the quota is a credit that drips in per layer and carries its sub-one fraction to
the next layer.  A whole assignment is spent on one CPU miss; the entry kept is the router's highest weighted, so
what is dropped is the lowest - exactly the order tail_skip runs.  Dropped misses are not lost to the model: their
copy was already asked at the miss site (promo_e), so the next touch is a GPU hit.

This test pins the policy and its arithmetic shape.  Source-shape only: no card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
MOE = SRC / "runtime/engine/experts/moe.cpp"
ARCH = DEV / "src/hyper/arch"


def main() -> int:
    s = Suite("qwen4_moe_cpu_quota")
    moe = MOE.read_text(encoding="utf-8")

    # --- the policy constant: 5% of a token's routed expert touches. OFF by default since
    # 2026-12-11 (owner rig A/B: quota + tail-skip 2 rotted output; tail-skip 0 coherent).
    # Opt-in only via HYPER_QWEN4_CPU_QUOTA=1.
    s.has(moe, "constexpr double kCpuCompShare = 0.05;",
          "the CPU compensation share is one named constant at 5%")
    s.has(moe, 'std::getenv("HYPER_QWEN4_CPU_QUOTA")', "the quota arm is HYPER_QWEN4_CPU_QUOTA")
    s.has(moe, "if (!cpu_comp_on()) return 1 << 28;",
          "quota off by default: the budget is unbounded and the caps keep every miss")

    # --- the credit: one routed touch is rows * n_used, the fraction carries, a forward resets it.
    s.has(moe, "kCpuCompShare * (double) n * (double) n_used",
          "the credit is 5% of this call's routed touches (rows x picks)")
    s.has(moe, "if (g_cpu_comp.last_il < 0 || il == 0 || il < g_cpu_comp.last_il) g_cpu_comp.frac = 0.0;",
          "a new forward (first layer, or il going back to 0) restarts the fractional credit")
    s.has(moe, "(int) credit", "the quota is the whole part of the credit, floored")
    s.has(moe, "g_cpu_comp.frac = credit - (double) whole;",
          "only the sub-one fraction rides to the next layer, so a late layer cannot bank a burst")

    # --- the bound: the split lane moves its experts to the card first; host[] is then the CPU set.
    s.has(moe, "const int allowed = std::min(n_host, quota);",
          "the CPU set is capped at the call's quota")
    s.has(moe, "host[i].weight > host[best].weight",
          "the kept entries are the router's highest weighted")
    s.has(moe, "stats_.tail_experts += n_host - kept;",
          "a quota drop lands on the same named counter tail_skip uses")
    s.has(moe, "quota -= allowed;", "the quota is spent once per assignment")
    s.has(moe, "if (!block_pass_ && n_host > 0 && tail_drops) {",
          "the bound is a real compute path, not a speculative block pass")
    s.has(moe, "const bool tail_drops = opt_.tail_skip > 0 || opt_.tail_skip_auto || opt_.skip_weight > 0.f;",
          "an exact run (--tail-skip 0) stands the quota down, keeping the documented no-drop contract")

    # --- it runs after the split lane and tail_skip, so neither is double-counted, and before the stats.
    split = moe.find("int n_split = 0;")
    quota = moe.find("cpu_comp_cap(host, n_host, cpu_quota)")
    stats = moe.find("stats_.gpu_experts += n_cached + n_split;")
    tail = moe.find("opt_.tail_skip > 0 || opt_.tail_skip_auto")
    s.check(split >= 0 and quota > split,
            "the quota is applied after the split lane's experts left host[]")
    s.check(tail >= 0 and quota > tail,
            "the quota is applied after tail_skip's own weight-ranked pass")
    s.check(stats > quota,
            "the quota lands before stats_.cpu_experts, so the reported CPU count is the capped one")

    # --- the default path is the mixed card lane, so the quota covers it too, on both its seam and eager halves.
    s.eq(moe.count("int cpu_quota = cpu_comp_budget(il, n, n_used_);"), 3,
         "the quota accrues on the host path and on both mixed card lanes")
    s.eq(moe.count("cpu_comp_cap_miss(miss, n_miss, cpu_quota)"), 2,
         "both mixed card lanes cap their miss list, not just moe()")
    s.has(moe, "miss[i].w > miss[best].w", "the mixed lane keeps the highest weighted misses on the host")

    # --- overflow is copy-first: every miss is asked for at its own miss site, independent of the quota.
    s.eq(moe.count("promo_e[n_promo++]"), 1,
         "one miss-site copy ask, so a quota-dropped expert still has its copy queued")
    push = moe.find("promo_e[n_promo++]")
    s.check(push >= 0 and push < quota,
            "the copy ask is recorded before the quota decides, never gated by it")
    s.has(moe, "if (n_promo > 0) {", "the miss-site asks still reach the follower")

    # --- no other engine learned the quota.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("kCpuCompShare" not in text and "g_cpu_comp" not in text,
                f"{unit} keeps its own CPU behaviour")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
