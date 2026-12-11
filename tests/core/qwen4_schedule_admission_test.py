"""tests/core/qwen4_schedule_admission_test.py - the net-load scheduler's drop split and its due-now rule.

The owner's 2026-12-11 schedule line read `issued 7, dropped 94` (other runs 81/941,
0/579, 0/2321): 93% of the copy asks refused, and the printed number could not say
which admission rule refused them.  `experts/brain/TUNING.md` had already guessed
the safety reserve and recorded that guess as unmeasured.

What the source and the existing logs prove, and this slice pins:

  1. `add_checked()` refuses a copy whose modelled completion is past its deadline,
     and the deadline of a copy for the layer being computed is `now`
     (`deadline_of(now, 0) == now`).  Completion is `now + duration`, so every
     demand ask for the current layer (every miss) was refused by construction.
     A window of only such asks prints `issued 0, dropped N` - the shape in the
     logs (`0/579`, `0/2321`).  The cap cannot produce that shape: the nearest ask
     has zero lead by definition, and no cap is below the expert lane's.
  2. So the refusal now applies only while the deadline is still ahead of now
     (`if (t.deadline_ms > now_ms)`); an already-due copy joins the window and is
     counted issued (and, for Mandatory, exposed), which is what really happens.
  3. The one printed drop figure is split four ways - cap, deadline, safety,
     full - in `SchedulerStats`, accumulated as run totals in the `Scheduler`, and
     printed by both schedule lines in `residency.cpp`.  `reset()` clears a
     window and never the run totals; `abort()` restores both.
  4. The cap read layers in the scheduler's own 0.2 ms default while the engine
     built deadlines from its 0.25 ms layer time, so a copy exactly at its cap
     counted 1.25 caps and was refused (a Guess one layer ahead, cap 1; a Warm
     two layers ahead, cap 2).  `set_layer_ms()` now takes the engine's own
     number at the ask seam.
  5. That shared number was still a stale estimate: the kill1 decode profile
     (wall 32.247 ms a call, rows=1, over the 40 trunk blocks one frame spans)
     prices a layer at 0.806 ms, about 3x the 0.25 the deadlines used, so the
     absolute deadline a copy had to beat was a third of its real lead.  The
     default is now that derived estimate (`kEstimatedLayerMs`, named
     ESTIMATE, ungraphed profile so graphed will differ), and when the decode
     profile is armed the ask seam EWMA-feeds its measured frame wall a layer
     into the same number, bounded.  Caps 4/2/1 semantics unchanged.

Defaults are untouched: the safety fraction stays 0.10 off the tuned arm, the
brain stays off, the three caps stay 4/2/1 and the class priority is unchanged.
Source-shape only: no card, no model, no build (no build is possible here, so the
C++ laws in tests/core/net_load_schedule_test.cpp were not re-run either).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
SCHED_HPP = (SRC / "runtime/net_load/schedule.hpp").read_text(encoding="utf-8")
SCHED_CPP = (SRC / "runtime/net_load/schedule.cpp").read_text(encoding="utf-8")
EXPERTS_CPP = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")
RESIDENCY_CPP = (SRC / "runtime/engine/experts/residency.cpp").read_text(encoding="utf-8")
TUNED_HPP = (SRC / "experts/brain/brain_tuned.hpp").read_text(encoding="utf-8")
ENGINE_HPP = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")


def function_body(text: str, signature: str) -> str:
    """The brace-balanced body of the first function whose signature line matches."""
    at = text.find(signature)
    if at < 0:
        return ""
    open_at = text.find("{", at)
    if open_at < 0:
        return ""
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[at : i + 1]
    return ""


def main() -> int:
    s = Suite("qwen4_schedule_admission")

    # --- 1. The split: four counters beside the one total, in the window stats.
    s.has(SCHED_HPP, "int dropped_cap = 0;", "the cap refusal has its own window counter")
    s.has(SCHED_HPP, "int dropped_late = 0;", "the deadline refusal has its own window counter")
    s.has(SCHED_HPP, "int dropped_safety = 0;", "the Guess safety drop has its own window counter")
    s.has(SCHED_HPP, "int dropped_full = 0;", "the capacity refusal has its own window counter")
    s.has(SCHED_HPP, "int issued = 0, dropped = 0, late = 0;", "the one total the log printed is still there")
    s.has(SCHED_HPP, "long long run_dropped_cap() const;", "the run total for cap is readable")
    s.has(SCHED_HPP, "long long run_dropped_late() const;", "the run total for the deadline is readable")
    s.has(SCHED_HPP, "long long run_dropped_safety() const;", "the run total for the safety drop is readable")
    s.has(SCHED_HPP, "long long run_dropped_full() const;", "the run total for capacity is readable")

    # --- 2. Each refusal increments its own cause, exactly once per site.
    s.eq(SCHED_CPP.count("++run_dropped_cap_;"), 1, "the cap rule counts its run total once")
    s.eq(SCHED_CPP.count("++run_dropped_late_;"), 1, "the deadline rule counts its run total once")
    s.eq(SCHED_CPP.count("++run_dropped_safety_;"), 1, "the safety rule counts its run total once")
    s.eq(SCHED_CPP.count("++run_dropped_full_;"), 2, "both capacity refusals count the full total")
    s.eq(SCHED_CPP.count("++stats_.dropped_cap;"), 1, "the cap window counter is written in one place")
    s.eq(SCHED_CPP.count("++stats_.dropped_late;"), 1, "the deadline window counter is written in one place")
    s.eq(SCHED_CPP.count("++stats_.dropped_safety;"), 1, "the safety window counter is written in one place")
    s.has(SCHED_CPP, "++stats_.dropped_safety;", "the Guess branch counts the safety cause")
    s.has(SCHED_CPP, "++dropped_late_window_;", "the back-pressure counter still counts the same deadline refusal")

    # --- 3. The due-now rule: a deadline already behind or at now is not refusable.
    s.has(SCHED_CPP, "if (t.deadline_ms > now_ms) {",
          "the deadline test only applies while there is still time to save")
    late_body = function_body(SCHED_CPP, "AddResult Scheduler::add_checked(const Transfer& t, double now_ms)")
    s.check(late_body != "", "add_checked is still a whole function")
    s.check("const double done = start + predict_ms(t.size, dir_for(t.cls));" in late_body,
            "the completion estimate is still the lane model, unchanged")
    s.check(late_body.find("if (t.deadline_ms > now_ms) {") < late_body.find("const double done"),
            "the deadline guard wraps the completion test, so a due-now copy is never refused")
    s.check("return AddResult::DroppedLate;" in late_body, "the future-deadline refusal still exists")
    s.lacks(late_body, "if (t.deadline_ms >= now_ms)",
            "a deadline exactly at now is not treated as still saveable")

    # --- 4. The run totals survive reset() and are restored by abort().
    reset_body = function_body(SCHED_CPP, "void Scheduler::reset()")
    s.check(reset_body != "", "reset() is still a whole function")
    s.lacks(reset_body, "run_dropped_", "reset() clears a window, never the run totals")
    abort_body = function_body(SCHED_CPP, "void Scheduler::abort()")
    for name in ("run_dropped_cap_", "run_dropped_late_", "run_dropped_safety_", "run_dropped_full_"):
        s.has(abort_body, name + " = saved_" + name + ";", "abort() restores " + name)
        s.has(SCHED_CPP, "saved_" + name + " = " + name + ";", "begin_window snapshots " + name)

    # --- 5. The cap units: one layer time, the same one the deadlines were built from.
    s.has(SCHED_HPP, "void set_layer_ms(double ms);", "a setter exists for the layer time alone")
    s.has(SCHED_CPP, "void Scheduler::set_layer_ms(double ms) {",
          "set_layer_ms leaves the link untouched")
    s.has(SCHED_CPP, "if (ms > 0.0) layer_ms_ = ms;", "a non-positive layer time is ignored, as calibrate() does")
    s.has(EXPERTS_CPP, "sched_.set_layer_ms(sched_layer_ms_);",
          "the ask seam hands the scheduler the same layer time the deadlines use")
    s.eq(EXPERTS_CPP.count("sched_.set_layer_ms("), 1, "there is one writer of the scheduler's layer time")
    s.has(EXPERTS_CPP, "deadline_of(now, s.il - base, sched_layer_ms_)",
          "the swap deadline is still built from the engine's own layer time")

    # --- 6. Both printed schedule lines name the split, in one format family.
    piece = "(cap %lld, late %lld, safety %lld, full %lld)"
    s.eq(RESIDENCY_CPP.count(piece), 2, "the per-request line and the run line both print the split")
    s.eq(RESIDENCY_CPP.count("sched_.run_dropped_cap(),"), 2, "both lines read the scheduler's cap total")
    s.eq(RESIDENCY_CPP.count("sched_.run_dropped_late(),"), 2, "both lines read the scheduler's late total")
    s.eq(RESIDENCY_CPP.count("sched_.run_dropped_safety(),"), 2, "both lines read the scheduler's safety total")
    s.eq(RESIDENCY_CPP.count("sched_.run_dropped_full(),"), 2, "both lines read the scheduler's full total")
    s.has(RESIDENCY_CPP, '"hyper: schedule run: issued %lld, dropped %lld ' + piece + ', "',
          "the run line keeps its old prefix and names the split after it")
    s.has(RESIDENCY_CPP, 'sched_issued_, sched_dropped_, sched_.run_dropped_cap(),',
          "the run line's total is still the engine's own dropped counter")

    # --- 7. Nothing else moved: caps, class order, safety default, the brain arm.
    s.has(SCHED_CPP, "case TransferClass::Mandatory: return 4;", "the expert cap is still 4 layers")
    s.has(SCHED_CPP, "case TransferClass::Warm: return 2;", "the KV cap is still 2 layers")
    s.has(SCHED_CPP, "case TransferClass::Guess: return 1;", "the drafter cap is still 1 layer")
    s.has(SCHED_CPP, "static_cast<int>(ta.cls) < static_cast<int>(tb.cls)",
          "class order (demand before warm before guess) is unchanged")
    s.has(SCHED_HPP, "double safety_fraction_ = hyper::expert_brain::brain_tuned().schedule_safety_fraction;",
          "the safety fraction still comes from the tuned set, not a new default")
    s.has(TUNED_HPP, "double schedule_safety_fraction = 0.10;", "the off arm is still 0.10")
    s.has(TUNED_HPP, "v.schedule_safety_fraction = 0.05;", "the tuned arm is still 0.05")

    # --- 8. The layer-ms value: a derived estimate, one number for deadline and cap.
    # Arithmetic mirrors add_checked: lead_layers = (deadline - now) / layer_ms_.
    s.has(SCHED_CPP, "const double lead_layers = (t.deadline_ms - now_ms) / layer_ms_;",
          "the cap still divides the absolute lead by the one layer time")
    old_ms, new_ms = 0.250, 0.806
    s.check(abs(32.247 / 40 - new_ms) < 0.001,
            "the estimate is the kill1 profile wall (32.247 ms/call) over its 40 trunk blocks")
    lead_old, lead_new = 2.0 / old_ms, 2.0 / new_ms
    s.check(lead_old > 4 >= lead_new,
            "a 2.0 ms lead was 8 layers at the stale 0.25 (over the Mandatory cap 4) and is "
            f"{lead_new:.2f} layers at 0.806 (inside it)")
    s.check(0.5 / old_ms > 1 >= 0.5 / new_ms,
            "a 0.5 ms lead was 2 layers at the stale 0.25 (over the Guess cap 1) and is "
            f"{0.5 / new_ms:.2f} layers at 0.806 (inside it)")
    s.has(SCHED_HPP, "static constexpr double kEstimatedLayerMs = 0.806;",
          "the bounded default is the derived estimate, named as an estimate")
    s.has(SCHED_HPP, "32.247", "the estimate cites the measured wall it derives from")
    s.has(SCHED_HPP, "qwen4-kill1.engine.log", "the estimate cites the log it derives from")
    s.has(SCHED_HPP, "double layer_ms_ = kEstimatedLayerMs;",
          "a standalone Scheduler starts at the estimate, not the old 0.2")
    s.lacks(SCHED_HPP, "double layer_ms_ = 0.2;", "the stale 0.2 scheduler default is gone")
    s.has(ENGINE_HPP, "double sched_layer_ms_ = hyper::net_load::Scheduler::kEstimatedLayerMs;",
          "the engine feed starts at the same estimate the deadlines are built from")
    s.lacks(ENGINE_HPP, "double sched_layer_ms_ = 0.250;", "the stale 0.250 engine estimate is gone")
    s.has(SCHED_HPP, "static constexpr double kLayerMsMin = 0.05;", "a measured sample has a floor")
    s.has(SCHED_HPP, "static constexpr double kLayerMsMax = 5.0;", "a measured sample has a ceiling")

    # --- 9. The measured feed: profile frame at the seam, EMA and clamp in the Scheduler.
    s.has(SCHED_HPP, "double note_layer_sample(double sample_ms);",
          "the Scheduler can take a measured layer time")
    note_body = function_body(SCHED_CPP, "double Scheduler::note_layer_sample(double sample_ms)")
    s.check(note_body != "", "note_layer_sample is a whole function")
    s.has(note_body, "if (!(sample_ms > 0.0) || !std::isfinite(sample_ms)) return layer_ms_;",
          "a non-positive or non-finite sample never moves the layer time")
    s.has(note_body, "if (clamped < kLayerMsMin) clamped = kLayerMsMin;", "the sample is floored before use")
    s.has(note_body, "if (clamped > kLayerMsMax) clamped = kLayerMsMax;", "the sample is capped before use")
    s.has(note_body, "layer_ms_ = retune_alpha_ * clamped + (1.0 - retune_alpha_) * layer_ms_;",
          "the layer time is an EWMA toward the measured sample")
    s.has(EXPERTS_CPP, "hyper::qwen4::Profile::get().frame()",
          "the seam reads the profile's last completed frame")
    s.has(EXPERTS_CPP, "if (fr.wall_ms > 0.0 && fr.rows == 1 && n_layer_ > 0) {",
          "only a completed rows=1 decode frame (wall over the trunk layers) feeds the scheduler")
    s.has(EXPERTS_CPP, "sched_layer_ms_ = sched_.note_layer_sample(fr.wall_ms / (double) n_layer_);",
          "the measured feed writes the one shared layer time back for the deadlines")
    s.eq(EXPERTS_CPP.count("sched_.note_layer_sample("), 1, "there is one measured-feed site, at the ask seam")
    feed_owner = function_body(EXPERTS_CPP, "int Engine::sched_add(")
    s.check(feed_owner.find("sched_.set_layer_ms(sched_layer_ms_);") <
            feed_owner.find("note_layer_sample("),
            "the env/default baseline is set before the measured blend, so an unprofiled run keeps it exact")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
