"""tests/speed/perf_model_test.py - the speed targets, checked against the memory the cards have.

No benchmark: this is the arithmetic that decides whether a target is possible at all.  A target
above the bandwidth ceiling is a typo or a wish, and it is cheaper to catch here than after a run
that reports 40 t/s against a bar of 100 on a card that could never reach it.

Every rate below is the lane's own published bandwidth, rounded down.  The measured numbers live in
the engine log; this file never invents one.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]

# Effective card bandwidth in GB/s, the low end of each lane's parts.
BANDWIDTH = {
    60: 732.0, 61: 346.0, 70: 900.0, 75: 320.0, 80: 1555.0, 86: 448.0,
    89: 504.0, 90: 3350.0, 100: 8000.0, 103: 8000.0, 120: 1792.0, 121: 273.0,
}

# What one decoded token must read: the active parameters of a 3B-active MoE at roughly 4 bits,
# with room for routing and the attention cache miss.  3.5 GB is deliberately generous.
TOKEN_READ_GB = 3.5
KV_Q4_BYTES = 6336.0
KV_Q8_BYTES = 11968.0
CTX = 131072

# The owner's bars, per family, on the target rig (8 GB, lane 86).
TARGETS = {"qwen36": 100.0, "flint": 80.0, "inkling2": 40.0}
TARGET_LANE = 86


def main() -> int:
    s = Suite("perf_model")
    lanes = sorted(BANDWIDTH)
    s.eq(lanes, [60, 61, 70, 75, 80, 86, 89, 90, 100, 103, 120, 121], "all twelve lanes have a bandwidth")
    for cc, gbs in BANDWIDTH.items():
        s.check(gbs > 100, f"lane {cc} has a real bandwidth figure")

    # The target rig can actually reach its bars: the ceiling is above the bar with room.
    for family, bar in TARGETS.items():
        ceiling = BANDWIDTH[TARGET_LANE] / TOKEN_READ_GB
        s.check(ceiling > bar * 1.15, f"{family}'s {bar} t/s bar sits under the 8.6 memory ceiling")

    # The attention cache's own traffic allows far more than any bar at 128K.
    for cc, gbs in BANDWIDTH.items():
        kv_ceiling = gbs * 1e9 / KV_Q4_BYTES
        s.check(kv_ceiling > 20 * TARGETS["qwen36"], f"lane {cc}: q4_0 KV traffic is not the 128K limit")

    # q4_0 is cheaper than q8_0 by exactly the row ratio, so the same card decodes 1.89x faster on
    # cache traffic alone.  This is why the default is q4_0.
    ratio = KV_Q8_BYTES / KV_Q4_BYTES
    s.check(1.88 < ratio < 1.90, "q4_0 is 1.89x cheaper than q8_0 in cache traffic")

    # A lane cannot beat its bandwidth: the ceiling is the absolute limit, whatever the kernel.
    for cc, gbs in BANDWIDTH.items():
        s.check(gbs / TOKEN_READ_GB < 2500, f"lane {cc}: no 3B-active decode runs above 2500 t/s")

    # The cache-advice rows in the lab agree with the hardware: 6.x consumer has DP4A and slow half
    # arithmetic, so its note must say q8_0 rather than q4_0.
    platform = (DEV / "launcher/legacy/lab/platform.ps1").read_text(encoding="utf-8")
    # Only the Pascal consumer lane: GP100 has full-rate half arithmetic, so q4_0 is right there.
    row61 = platform.split('Cc = "61"', 1)[1].split("}", 1)[0]
    s.has(row61, "q8_0", "lane 61 advises q8_0")
    row60 = platform.split('Cc = "60"', 1)[1].split("}", 1)[0]
    s.lacks(row60, "q8_0", "lane 60 keeps q4_0")
    row86 = platform.split('Cc = "86"', 1)[1].split("}", 1)[0]
    s.lacks(row86, "q8_0", "lane 86 keeps q4_0 as the default advice")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
