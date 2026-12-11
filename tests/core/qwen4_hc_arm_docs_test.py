"""tests/core/qwen4_hc_arm_docs_test.py - a hyper-connection arm's documented default is the one it runs.

The engine's rule (AGENTS.md, help and defaults) is that the header and the code cannot disagree
about a default: a promise in a doc the code does not keep is a defect.  This came apart once.
HYPER_QWEN4_HC_FUSED became the shipped read on 2026-12-10 (the code's own comment: "ON by default
(2026-12-10 speed pass), =0 is the control arm"), while qwen4_hc.hpp still called it "OPT IN ... unset
or 0 keeps the five calls exactly ... until it wins an A/B", and the launch-plan note still said the
plan "flips with the arm when it lands".  It had landed.  A decode read is three launches on the
shipped default, and the plan constant says five.

What this pins, without a card:
  - HYPER_QWEN4_HC_FUSED: the reader is on by default and only the exact word "0" disarms it, and the
    header says the same (ON by default, =0 the control, the five calls behind it);
  - the header no longer offers it as an opt-in, and does not claim the fused read is unshipped;
  - the launch-count note names the shipped read as three launches and states that the pinned
    five-launch plan still over-counts it (the owed flip), so a later edit cannot quietly re-state
    the old arm as the default;
  - HYPER_QWEN4_HC_TWO_LAUNCH and HYPER_QWEN4_HC_RPW1 read through arms::env_on (on by
    default since the 2026-12-10 speed pass, exact word "0" disarms) and the header says the
    same, with the same-binary A/B on this card still owed;
  - the call site takes the fused read under the header's row rule and the arm, in that order, so the
    documented default is the branch the engine actually takes.

Source-shape only: no card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def slice_fn(text: str, start_at: str, end_at: str) -> str:
    """The source between two markers; a missing marker raises rather than pinning nothing."""
    start = text.index(start_at)
    return text[start:text.index(end_at, start)]


def main() -> int:
    s = Suite("qwen4_hc_arm_docs")
    hc_hpp = (SRC / "hyper_connections/qwen4_hc.hpp").read_text(encoding="utf-8")
    hc_cu = (SRC / "hyper_connections/qwen4_hc.cu").read_text(encoding="utf-8")
    block = (SRC / "model/block.cpp").read_text(encoding="utf-8")

    # --- the fused read: one reader, read once, on by default, off only on the exact word "0".
    fused = slice_fn(hc_cu, "bool hc_read_fused_enabled()", "\n}\n")
    s.has(fused, 'std::getenv("HYPER_QWEN4_HC_FUSED")', "the reader reads the arm's name")
    s.has(fused, "static const bool on = [] {", "the arm is read once")
    s.has(fused, "return !(v != nullptr && v[0] == '0' && v[1] == '\\0');",
          "only the exact word 0 disarms it, so unset takes the fused read")

    # --- the header states the same default, and no longer offers the arm as opt-in.
    s.has(hc_hpp, "ON by default (2026-12-10 speed pass): hc_read_fused runs whenever the",
          "the header declares the ON default")
    s.has(hc_hpp, "HYPER_QWEN4_HC_FUSED=0 is the control arm and keeps the five calls exactly",
          "the header names the control arm and what it keeps")
    s.lacks(hc_hpp, "OPT IN:", "the header does not call the shipped read opt-in")
    s.lacks(hc_hpp, "until it wins an A/B", "the header does not claim the fused read is unshipped")

    # --- the launch-count note: the shipped read is three launches, the pinned plan still says five.
    note = slice_fn(hc_hpp, "/// The launches one mix's read issues at `rows`", "constexpr int hc_read_launches(")
    s.has(note, "UNFUSED fast path", "the plan is named for the arm it counts, not for the shipped one")
    s.has(note, "this names the unfused fast path", "and the same sentence one line up says it too, so the note is not one paragraph's opinion")
    s.has(note, "on by default since 2026-12-10 and issues three launches a read",
          "the note names the shipped read's three launches")
    s.has(note, "over-counts it by two", "the note states the plan's over-count, not a silent drift")
    s.has(note, "the flip was owed when the arm became the default and is still owed",
          "the owed plan flip is recorded where the plan lives")
    s.has(hc_hpp, "constexpr int hc_read_launches(int rows) { return rows <= 0 ? 0 : (hc_read_fused_q8(rows) ? 5 : 7); }",
          "the pinned five-launch value itself is unchanged by this note")

    # --- the two arms are on by default through env_on (exact word "0" disarms), in code and in the header.
    for arm, symbol in (("HYPER_QWEN4_HC_TWO_LAUNCH", "hc_two_launch_enabled"),
                        ("HYPER_QWEN4_HC_RPW1", "hc_rpw1_enabled")):
        body = slice_fn(hc_cu, f"bool {symbol}()", "\n}\n")
        s.has(body, f'arms::env_on("{arm}")', f"{symbol} reads through env_on (on unless disarmed with 0)")
    s.eq(hc_hpp.count("ON by default (2026-12-10 speed pass"), 2,
         "both arms say on by default: two-launch (the reference's 5090/V100 split) and RPW1")
    s.eq(hc_hpp.count("OFF by default"), 0, "no arm still claims to be off by default")

    # --- the call site takes the documented default: the row rule first, then the arm.
    mix = slice_fn(block, "void Qwen4::hc_mix(", "void Qwen4::quant_xn(")
    at = mix.index("qwen4::hc_read_fused_q8(n) && qwen4::hc_read_fused_enabled()")
    s.check(at != -1, "the read takes the fused arm under the header's row rule")
    s.has(mix[at:], "qwen4::hc_read_fused(resid, fp(norm), down_inject.p, up.p",
          "and that branch is hc_read_fused's own call")
    s.check(mix.index("qwen4::hc_norm_q8(resid") > at,
            "the five-call path stays behind the fused arm and the channel check")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
