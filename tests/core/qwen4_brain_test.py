"""tests/core/qwen4_brain_test.py - the expert brain's arm and its measurement (HYPER_BRAIN, HYPER_QWEN4_BRAIN_STATS).

Two facts, one file, because a revert of either is one commit away from the other.

1.  The brain arm is ON by owner order (2026-12-10: a main feature), and it was OFF
    once for a good reason.  HYPER_BRAIN was flipped on blind, in a five-default
    bundle that took decode from 70 to 6 t/s and hit from 83-87% to 53-56%; it was
    restored off and has never had an isolated same-binary A/B.  The record stays,
    and the re-ask is owed (F1 record-truth fix, adaptive-systems-audit).  This
    pins the arm the owner ordered:
      runtime/engine.hpp        `bool brain_on_ = false;` (the member starts false;
                                load() sets it true where the pool and lookahead exist)
      runtime/engine/load.cpp   unset and empty arm it, only the exact word "0" disarms
                                it, and "1" still arms it; the conductor is built only
                                beside a pool and the lookahead buffers
      runtime/engine/experts/pool.cpp  brain_prefetch()/pool_ahead() are the gates
      runtime/engine/experts/moe.cpp   the two call sites
      runtime/cli/defaults.hpp  kEnvBrainDefault = true, plus the --defaults row
      runtime/cli/main.cpp      the --help line
    Note: no kBrainDefault symbol exists in this engine; the arm is the direct
    getenv in load.cpp.  The test pins the code that exists, not a remembered name.

2.  HYPER_QWEN4_BRAIN_STATS is new and off.  It makes the conductor keep one
    request's counts (ticks, routed uses, their VRAM hits, preloads/evicts asked,
    granted/refused from the net-load executor, decay actions, adapt passes) and
    print them once at the request boundary
    (Conductor::activation_request_end, runtime/engine/decode.cpp:193), never per
    token.  It plans nothing: every fill site is one bool test, so the off path is
    today's path statement for statement.  The line prints the budget inputs
    (`budget %d moves`, `readers %d`) because the engine's pool starts eight reader
    threads (runtime/engine/load.cpp:1167) while nothing ever calls
    Conductor::set_reader_threads(), so budget() prices the copy service at one.

The fallback is the point: with the variable unset the conductor's order, values and
return are unchanged, and the engine prints exactly what it printed before.

Source-shape only (no card, no model, no build).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_brain")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    load_cpp = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")
    pool_cpp = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    moe_cpp = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    decode_cpp = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    stats_hpp = (SRC / "experts/brain/brain_stats.hpp").read_text(encoding="utf-8")
    cond_hpp = (SRC / "experts/brain/conductor.hpp").read_text(encoding="utf-8")
    cond_cpp = (SRC / "experts/brain/conductor.cpp").read_text(encoding="utf-8")
    arms_hpp = (SRC / "experts/arms.hpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- 1. The brain arm: on by default, one-shot, and only where its actions can land.
    s.has(engine_hpp, "bool brain_on_ = false;", "the arm's member starts false; load() sets it true")
    s.has(engine_hpp, "std::unique_ptr<hyper::expert_brain::Conductor> conductor_;",
          "the conductor is a null unique_ptr until the arm is set")
    s.has(load_cpp, 'const char* v = std::getenv("HYPER_BRAIN");', "load.cpp is the one reader of the arm")
    s.has(load_cpp, "const bool arm = v != nullptr && v[0] == '1' && v[1] == '\\0';",
          "unset and empty leave it off; only the exact word 1 arms it (2026-12-11 rot A/B)")
    s.has(load_cpp, "38.8 -> 26.2 t/s", "the recorded harm stays in the source comment")
    s.has(load_cpp, "adaptive-systems-audit", "and names the F1 record-truth re-ask in flight")
    s.has(load_cpp, "if (arm && pool_ && prefetch_k_ > 0 && h_ahead_ && ahead_dev_ && n_used_ <= kMaxUsed) {",
          "the conductor is built only beside a pool, the lookahead buffers and a legal k")
    s.has(load_cpp, "conductor_->set_layer_cadence(n_moe_ > 0 ? n_moe_ : 1, brain_every_);",
          "one adapt group a token is still the layer cadence")
    s.has(pool_cpp, "if (!brain_on_ || !conductor_ || !pool_ || block_pass_ || n <= 0 || n > 16) return;",
          "brain_prefetch is inert with the arm off")
    s.has(pool_cpp, "if (brain_on_) return;",
          "the stock top-k still yields to the brain, so one claimant per slot pool")
    s.has(moe_cpp, "if (brain_on_) {\n            brain_prefetch(il, n, part);",
          "the decode site still steps the conductor only under the arm")

    # --- 1b. The comment truth: the arm is on by default, so no site spells it as an opt-in.
    # Reverting a comment to "HYPER_BRAIN=1" makes these fail.
    for name, text in (("moe.cpp", moe_cpp), ("pool.cpp", pool_cpp), ("arms.hpp", arms_hpp)):
        s.lacks(text, "HYPER_BRAIN=1", f"{name}'s comments no longer spell the arm as an opt-in")
    s.has(moe_cpp, "With the brain on (HYPER_BRAIN unset arms it, =0 disarms)",
          "moe's comment says the current truth: on by default, =0 disarms")
    s.has(pool_cpp, "With the brain on (HYPER_BRAIN unset arms it, =0 disarms)",
          "pool's comment says the current truth: on by default, =0 disarms")
    s.has(arms_hpp, "on by default, =0 disarms it",
          "the arms record's removal note says the current truth")
    s.has(decode_cpp, "if (conductor_) conductor_->activation_request_end(hit_avg_ > 0.f ? hit_avg_ : 0.f, "
                       "conductor_->last_depth());",
          "the request boundary the stats line prints from is the engine's existing one")

    # --- 2. The stats arm: HYPER_QWEN4_BRAIN_STATS, off, read once, only 1/on/yes.
    s.has(stats_hpp, 'std::getenv("HYPER_QWEN4_BRAIN_STATS")', "the stats arm is read from HYPER_QWEN4_BRAIN_STATS")
    s.has(stats_hpp, "if (v == nullptr || v[0] == '\\0') return false;", "unset and empty are off")
    s.has(stats_hpp, 'std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "yes") == 0',
          "only 1/on/yes arms it; 0, off, no and any other word keep today's path")
    s.has(stats_hpp, "static const bool on = parse_stats_armed(std::getenv(\"HYPER_QWEN4_BRAIN_STATS\"));",
          "the arm is read once per process")
    s.has(cond_hpp, '#include "brain_stats.hpp"', "the conductor includes the counters")
    s.has(cond_hpp, "RequestStats stats_;", "the conductor owns one request's counters")
    s.has(cond_hpp, "bool stats_on_ = false;", "the arm starts off in the object too")
    s.has(cond_hpp, "void stats_print();", "the one print site is a private member")
    s.has(cond_cpp, "stats_on_ = stats_on();", "the conductor reads the arm once, in its constructor")

    # --- 3. What the counters are, and that they are written only under the arm.
    s.has(stats_hpp, "long long ticks = 0;", "ticks: one a routed layer")
    s.has(stats_hpp, "long long routed = 0;", "routed expert uses")
    s.has(stats_hpp, "long long hits = 0;", "the routed uses that were already in VRAM")
    s.has(stats_hpp, "long long preloads = 0;", "preloads asked")
    s.has(stats_hpp, "long long evicts = 0;", "evicts asked")
    s.has(stats_hpp, "long long decay_acts = 0;", "decay_round's actions")
    s.has(stats_hpp, "void add_routing(int layer, int n_expert, const unsigned char* resident, const int* ids, int n)",
          "the hit scan reads the engine's own resident map")
    s.has(stats_hpp, "if (resident && resident[base + (std::size_t) e]) ++hits;",
          "a hit is the engine's map saying VRAM, never a second truth")
    s.has(cond_cpp, "if (stats_on_) {\n        ++stats_.ticks;",
          "every fill site is one bool test with the arm off")
    s.has(cond_cpp, "stats_.add_routing(t.layer, t.n_expert, t.resident, t.ids, rows * per_row);",
          "the routing counted is the routing the caller runs")
    s.has(cond_cpp, "stats_.preloads += n_pre_;", "preloads asked are counted after the room rule")
    s.has(cond_cpp, "stats_.evicts += n_evi_;", "evicts asked are counted after the room rule")
    s.has(cond_cpp, "stats_.decay_acts += decayed;", "the decay block's actions are counted")
    s.has(cond_cpp, "if (adapt_due) ++stats_.adapt_passes;", "the adapt passes that ran are counted")
    # The executor's outcome: granted/refused, fed from brain_netload()'s ExecResult.
    s.has(stats_hpp, "long long granted = 0;", "granted: ExecResult.completed, what the executor applied")
    s.has(stats_hpp, "long long refused = 0;", "refused: ExecResult.refused, what the copy path said no to")
    s.has(stats_hpp, "void add_netload(long long granted_n, long long refused_n) {",
          "one writer for both outcome counts")
    s.has(cond_hpp, "void note_netload(int granted, int refused);",
          "the conductor takes the executor's outcome at the tick boundary")
    s.has(cond_cpp, "void Conductor::note_netload(int granted, int refused) {",
          "note_netload is defined in the conductor")
    s.has(cond_cpp, "if (!stats_on_) return;", "the outcome counters update only under the existing stats guard")
    s.has(cond_cpp, "stats_.add_netload(granted > 0 ? granted : 0, refused > 0 ? refused : 0);",
          "the executor's counts pass through, clamped at zero")
    s.has(pool_cpp, "const hyper::net_load::ExecResult netload_res =",
          "brain_netload keeps the executor's ExecResult instead of discarding it")
    s.has(pool_cpp, "conductor_->note_netload(netload_res.completed, netload_res.refused);",
          "the grant/refuse site hands completed/refused to the conductor")
    s.has(cond_cpp, "stats_.reset();", "the line resets its counters, so one line is one request")

    # --- 4. Fallback: the conductor's return is today's arithmetic, not a re-shaped one.
    s.has(cond_cpp, "const int total = n_pre_ + n_evi_;", "the preload + evict total is still the output's head")
    s.has(cond_cpp, "int decayed = 0;", "the decay block's count is a local")
    s.has(cond_cpp, "if (decay_due && out && room > total)\n        decayed = decay_round(t, out + total, room - total, out, total);",
          "the decay re-rank still runs on the same condition")
    s.has(cond_cpp, "return total + decayed;", "the returned count is unchanged: the block's work plus the decay")
    s.lacks(cond_cpp, 'std::getenv("HYPER_QWEN4_BRAIN_STATS")',
            "the arm's environment read lives in one header, never in the hot path")
    s.eq(cond_cpp.count("std::getenv("), 2,
         "the conductor still reads exactly its two older arms (ACTIVATION, CACHE_DECAY) and adds none")

    # --- 5. One print site, at the request boundary, before the activation early return.
    end_at = cond_cpp.find("void Conductor::activation_request_end")
    print_at = cond_cpp.find("if (stats_on_) stats_print();")
    guard_at = cond_cpp.find("if (!act_on_) return;")
    observe_at = cond_cpp.find("void Conductor::activation_observe")
    s.check(end_at >= 0, "activation_request_end is the request boundary")
    s.check(print_at > end_at, "the stats line prints from activation_request_end, not from a token path")
    s.check(print_at < guard_at, "the line prints before the activation early return, so ACTIVATION=0 still prints")
    s.check("stats_print()" not in cond_cpp[observe_at:end_at], "and never from the per-pass builder")
    s.has(cond_cpp, "hyper: brain stats: ticks %lld, routed %lld, hit %lld (%.1f%%), preloads asked %lld, ",
          "the line is one stderr line with the counts it promises")
    s.has(cond_cpp, 'evicts asked %lld, granted %lld, refused %lld, decay acts %lld',
          "the line now carries granted and refused beside the asked counts")
    s.has(cond_cpp, "stats_.granted, stats_.refused, stats_.decay_acts, stats_.adapt_passes,",
          "and prints those two counters from the request's own struct")
    s.has(cond_cpp, "budget %d moves, ", "the line prints the copy budget the planner worked with")
    s.has(cond_cpp, "lead %.3f ms, readers %d, ", "and the lead and reader count it priced it at")
    s.has(cond_cpp, "(double) brain_.precision(),",
          "precision and predicted mass close the line")
    s.has(cond_cpp, "(double) brain_.predicted_sum(), (double) brain_.half_life());",
          "and predicted mass closes it beside the half-life")

    # --- 6. Registration: every arm the binary reads is on --help and in --defaults.
    s.has(defaults, "inline constexpr bool kEnvBrainDefault = false;", "the brain's compiled default is printed as off")
    s.has(defaults, 'static_assert(!kEnvBrainDefault, "the brain is off by default since 2026-12-11 (progressive rot A/B)");',
          "the compiled default and the reader's answer cannot drift apart")
    s.has(defaults, "inline constexpr bool kEnvBrainStatsDefault = false;", "the stats arm's compiled default is off")
    s.has(defaults, '{"brain", default_brain, "environment arm: HYPER_BRAIN=1 arms the conductor\'s preload/evict decisions',
          "the brain has a --defaults row that says off by default")
    s.has(defaults, "default off since 2026-12-11", "and names when and why it went off")
    s.has(defaults, '{"brain-stats", default_brain_stats,', "the stats arm has a --defaults row")
    s.has(defaults, "return default_on_off(hyper::expert_brain::parse_stats_armed(nullptr));",
          "the row asks the header's own rule, never a copy")
    s.has(main_cpp, "HYPER_BRAIN                 off: =1 arms the conductor's preload/evict decisions (default off",
          "the --help line names HYPER_BRAIN and says it is off by default")
    s.has(main_cpp, "since 2026-12-11: progressive output rot with it on in an owner-rig", "and names why it went off")
    s.has(main_cpp, "38.8 -> 26.2 t/s", "and still says what turning it on measured")
    s.has(main_cpp, "hit rate 83-87% to 53-56% in a five-default b25 A/B",
          "with the hit-rate record kept as honest history")
    s.has(main_cpp, "adaptive-systems-audit", "and the F1 re-ask named, so the claim is not called settled")
    s.has(main_cpp, "HYPER_QWEN4_BRAIN_STATS",
          "the --help line names the stats arm")
    s.has(main_cpp, "off: =1 prints one line a request",
          "the --help line says what it does and that it is off")
    s.has(main_cpp, "it never plans, so the answer is unchanged",
          "and says the measurement cannot change the answer")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
