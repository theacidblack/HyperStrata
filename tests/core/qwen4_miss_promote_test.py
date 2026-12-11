"""tests/core/qwen4_miss_promote_test.py - a first touch is promoted at its own miss.

Owner order: an expert computed on the CPU in this call must have its copy asked in the same
call, whatever its recent_ count, so the next touch is a GPU hit.  moe.cpp used to apply
follow()'s admission floor (`recent_[x] < kSwapMin`, 2) in the miss-site block too; the miss
site has already raised recent_ to 1 for the expert it just computed, so that floor skipped
every first touch and only a second miss was ever asked.

This test pins the four facts of the change:
  1. the floor is gone from the miss-site promo block (a revert restores it and fails here);
  2. the protections that stop damage stay in the block: least-rated victim, protected and
     imminent residents kept, promo_used (experts this call routed) kept, the worth_swap() and
     swap_wins() policy decisions kept, and the n_swap_ slot budget never exceeded;
  3. the floor still guards follow() (decode.cpp:454, 476) and the cache-size pass
     (cache_size.cpp:813) - the change did not reach the decode admission paths;
  4. HYPER_QWEN4_MISS_PROMOTE=0 restores the old behaviour: no promo list, the next eval's
     follow() decides.

Source-shape test, no card, no model, no build.  The scheduler's arithmetic has its own test
(tests/engines/qwen4/host/miss_promote_test.cpp); this one owns the admission law.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
MOE = SRC / "runtime/engine/experts/moe.cpp"
DECODE = SRC / "runtime/engine/decode.cpp"
CACHE_SIZE = SRC / "runtime/engine/experts/cache_size.cpp"
DEFAULTS = SRC / "runtime/cli/defaults.hpp"

# The miss-site consume block, from its opening to the timing epilogue.  Checked as a slice so a
# protection may exist elsewhere in the file without counting for the promo path.
OPEN = "if (n_promo > 0) {"
CLOSE = "\n    if (timed) {"


def promo_block(text: str) -> str:
    start = text.find(OPEN)
    if start < 0:
        return ""
    end = text.find(CLOSE, start)
    return text[start:end] if end > start else ""


def main() -> int:
    s = Suite("qwen4_miss_promote")
    moe = MOE.read_text(encoding="utf-8")
    decode = DECODE.read_text(encoding="utf-8")
    cache_size = CACHE_SIZE.read_text(encoding="utf-8")
    defaults = DEFAULTS.read_text(encoding="utf-8")
    block = promo_block(moe)

    # --- 1. first touch is promoted: the follow() floor is not applied at the miss site.
    s.check(bool(block), "the miss-site promo block is found in moe.cpp")
    s.lacks(block, "if (recent_[x] < kSwapMin) continue;",
            "the miss-site block no longer skips a first touch on the follow() floor")
    s.lacks(block, "if (recent_[x]", "no recent_ threshold gates the miss-site promotion")
    s.check("recent_[x]" in block or "recent_" in moe,
            "recent_ is still a real admission input elsewhere (the miss-site list is only this call's)")
    s.has(block, "Thrash bound", "the block states its worst case honestly")

    # --- 2. the protections against damage are intact, in this block.
    s.has(block, "promo_used[(size_t) o] != 0", "a slot this call routed is never a victim")
    s.has(block, "is_protected", "a protected resident is never a victim")
    s.has(block, "imminent", "a resident due again now is never a victim")
    s.has(block, "r < best", "the victim is the least-rated resident")
    s.has(block, "if (victim < 0) continue;", "no victim, no copy")
    s.has(block, "worth_swap", "worth_swap() still vetoes the copy")
    s.has(block, "swap_wins", "swap_wins() still decides the replacement")
    s.has(block, "Swap* s = swap_acquire_locked();",
            "the copy takes a swap-table entry (growing when none is free), not new VRAM")
    s.lacks(block, "if (s == nullptr) break;", "the ask never stops for entry shortage: acquisition grows the table")
    s.has(block, "n_swap_", "the budget is the engine's n_swap_")
    s.has(block, "Swap::kAsked", "the ask is the follower's own state, kAsked")
    s.has(block, "coming_[x] = 1", "an asked expert is marked in flight once")

    # --- 3. the floor still guards the paths it was written for (out of this change's scope).
    s.has(decode, "r >= kSwapMin", "follow()'s admission still applies the kSwapMin floor")
    s.has(decode, "if (in.recent < kSwapMin) continue;", "follow()'s trade still keeps the floor")
    s.has(cache_size, "if (pi.recent < kSwapMin) continue;",
          "the cache-size pass still keeps the floor")

    # --- 4. the arm: default on, read once, =0 restores the old next-eval ask.
    s.has(defaults, "kEnvMissPromoteDefault = true",
          "HYPER_QWEN4_MISS_PROMOTE is on by default in runtime/cli/defaults.hpp")
    s.has(moe, "cli::kEnvMissPromoteDefault", "moe.cpp takes the shared compiled default")
    s.has(moe, "HYPER_QWEN4_MISS_PROMOTE", "the arm is named in the reader")
    s.has(moe, "v[0] == '0'", "=0 is the control")
    push = moe.find("promo_e[n_promo++]")
    miss_open = moe.rfind("if (miss_promote) {", 0, push) if push >= 0 else -1
    s.check(miss_open >= 0 and push > miss_open and push - miss_open < 400,
            "the promo list is filled only under `if (miss_promote)`: =0 asks nothing here")
    s.check(moe.count("promo_e[n_promo++]") == 1,
            "one miss-site recording point, so =0 cannot leak an ask")
    s.has(moe, "const bool miss_promote = miss_promote_arm()",
          "the block is decided once per call from the arm")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
