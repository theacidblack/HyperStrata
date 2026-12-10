"""tests/core/qwen4_prefill_cpu_share_test.py - the CPU worker ceiling a prompt runs under.

HYPER_QWEN4_PREFILL_CPU_SHARE is a thread count: Workers is built once at load and serves a prompt and an
answer, so the arm is a ceiling on that one pool (runtime/engine/experts/prefill_cpu_share.hpp), never a
second pool.  Unset is 32, "=0" is the control arm (today's auto count), and the count is clamped to the
machine's logical processors and to what the pool would size by itself.

This is NOT the per-expert token width.  That knob is an expert width (at most N tokens of a chunk
routed to one expert, with a chunk limit MAX), and its sm_89 pair 32/6144 measured -26% 3K follow-up TTFT
on an RTX 4090.  The width rule lives in runtime/engine/experts/prefill_share_width.hpp and is pinned by
tests/core/qwen4_prefill_share_width_test.py; the -26% is not a thread claim.

Source-shape test, no card and no model.  It fails when the default, the control arm, the clamp,
the pool wiring or the --defaults/--help registration goes away, and when a second pool appears.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_prefill_cpu_share")
    arm = (SRC / "runtime/engine/experts/prefill_cpu_share.hpp").read_text(encoding="utf-8")
    load = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- the rule: the reference 32, the control arm, and the clamp to the one pool.
    s.has(arm, "inline constexpr int kDefault = 32;", "the ported default is the reference 32")
    s.has(arm, '"HYPER_QWEN4_PREFILL_CPU_SHARE"', "the arm has its name")
    s.has(arm, "if (value == nullptr || value[0] == '\\0') return kDefault;",
          "unset or empty keeps 32, never the auto count")
    s.has(arm, "if (value[0] == '0' && value[1] == '\\0') return 0;",
          "=0 is the control arm (today's auto count)")
    s.has(arm, "if (asked <= 0) return auto_count;", "the control arm returns the pool's own count")
    s.has(arm, "std::min(asked, std::min(hw, auto_count))",
          "the ceiling is clamped to the machine and to the pool's own size")
    s.has(arm, "return std::max(1, std::min(asked,", "a clamp never returns zero workers")

    # --- the wiring: one pool, sized by the clamped count, never a second one.
    s.has(load, '#include "runtime/engine/experts/prefill_cpu_share.hpp"', "load.cpp includes the rule")
    s.has(load, "std::getenv(prefill_cpu_share::kEnv)", "the load reads the arm by its name")
    s.has(load, "prefill_cpu_share::workers(prefill_cpu_share::parse(share_env)",
          "the one pool is sized by the arm's own value")
    s.has(load, "(int) std::thread::hardware_concurrency()", "the arm is clamped to the machine")
    s.has(load, "opt_.threads > 0 ? auto_threads", "an explicit --threads is taken as it is")
    s.has(load, "the CPU pool runs %d workers (auto %d)", "a set arm prints the count it lands on")
    s.has(load, "std::make_shared<Workers>(threads)", "the existing pool is the one the arm sizes")
    s.eq(load.count("make_shared<Workers>"), 1, "the arm starts no second CPU pool")
    s.eq(load.count("prefill_cpu_share::workers("), 1, "the count is applied in the one sizing place")

    # --- the registration: a --defaults row and a --help line, both naming the variable.
    s.has(defaults, '#include "runtime/engine/experts/prefill_cpu_share.hpp"', "defaults.hpp includes the rule")
    s.has(defaults, "hyper::prefill_cpu_share::parse(nullptr)",
          "the printed default is the rule's own answer, not a copy")
    s.has(defaults, '{"prefill-cpu-share", default_prefill_cpu_share,',
          "the arm has a --defaults row")
    s.has(main_cpp, "HYPER_QWEN4_PREFILL_CPU_SHARE", "the arm has a --help line")
    s.has(main_cpp, "=0 keeps the auto", "the help line names the control arm")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
