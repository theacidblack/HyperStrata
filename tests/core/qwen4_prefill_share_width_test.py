"""tests/core/qwen4_prefill_share_width_test.py - Strata's PREFILL_CPU_SHARE_NT expert width, at moe_rows().

Strata's knob is a width, not a thread count (RAW/ref/strata-src/engine/src/prefill/prefill.cpp:740):
"the most tokens of a chunk one expert may route and still be the CPU share's to take".  The sm_89 table
sets NT=32 with the chunk limit MAX=6144 (nv_defaults.cpp:123-124) and that pair measured -26% 3K
follow-up TTFT on an RTX 4090.  The earlier port of the name as a CPU *thread* ceiling
(dev/tests/core/qwen4_prefill_cpu_share_test.py) is a different knob and must not carry that number.

Qwen4's one per-expert CPU-share decision is moe_rows() (runtime/engine/experts/rows.cpp): spare_ holds
the routed experts the card has no slot for, sorted by the chunk's route count, and on_cpu_ marks the
CPU's.  This file pins Strata's width there: an expert at most NT tokens of the chunk routed to may join
the share, a chunk up to MAX is the share's, the share's size still comes from every streamed expert,
and unset or 0 is today's decision.

Source-shape test, no card and no model.  It fails when the arm reader, the width predicate at the call
site, the chunk clamp, the fallback, the header correction or the --defaults/--help rows go away.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def text_at(rel: str) -> str:
    """The source, LF-normalized so one marker is written once whatever the file's ending."""
    return (SRC / rel).read_text(encoding="utf-8").replace("\r\n", "\n")


def main() -> int:
    s = Suite("qwen4_prefill_share_width")
    arm = text_at("runtime/engine/experts/prefill_cpu_share.hpp")
    width = text_at("runtime/engine/experts/prefill_share_width.hpp")
    rows = text_at("runtime/engine/experts/rows.cpp")
    defaults = text_at("runtime/cli/defaults.hpp")
    main_cpp = text_at("runtime/cli/main.cpp")

    # --- the arm: Strata's width, off by default, 32 is the measured one.  Its own name, one reader.
    s.has(width, '"HYPER_QWEN4_PREFILL_CPU_SHARE_NT"', "the width arm has its name")
    s.has(width, "inline constexpr int kDefault = 0;", "unset is 0: today's decision, not an implicit width")
    s.has(width, "inline constexpr int kMaxNt = 256;", "the width is clamped where Strata clamps it")
    s.has(width, "inline constexpr int kChunkMax = 6144;", "the chunk limit is the sm_89 table's 6144")
    s.has(width, "inline constexpr int kStrataNt = 32;", "the measured width is 32")
    s.has(width, "if (value == nullptr || value[0] == '\\0') return kDefault;",
          "unset or empty keeps 0")
    s.has(width, "if (value[0] == '0' && value[1] == '\\0') return 0;",
          "=0 is the control arm, today's decision")
    s.has(width, "if (n <= 0 || n > kMaxNt) return kDefault;",
          "a width outside 1..256 is not a width this engine runs")
    s.has(width, "std::getenv(kEnv)", "the reader reads the arm by its own name")

    # --- the predicate: at most NT of the chunk's tokens routed to an expert, and the chunk's own limit.
    s.has(width, "return width > 0 && chunk > 0 && chunk <= kChunkMax;",
          "a chunk from MAX up is not the share's")
    s.has(width, "if (routed_tokens <= 0) return false;", "an expert no token routed to is no candidate")
    s.has(width, "return width <= 0 || routed_tokens <= width;",
          "the width admits at most NT tokens; a width of 0 admits every routed expert")
    s.has(width, "if (streamed <= 0 || admitted <= 0) return 0;", "the take falls to 0, never below it")
    s.has(width, "return std::min(admitted, cpu_share::partition(share, streamed));",
          "the share's size is still taken from every streamed expert, and the width only cuts it")

    # --- the decision point: moe_rows(), the one place a non-resident expert's side is chosen.
    s.has(rows, '#include "runtime/engine/experts/prefill_share_width.hpp"', "moe_rows() includes the rule")
    s.has(rows, "if (count_[(size_t) e] > 0 && !L.slot[(size_t) e]",
          "the candidates are the card's misses, by the chunk's route count")
    s.has(rows, "const int width = prefill_share_width::nt();", "the width is read once at the decision")
    s.has(rows, "} else if (!prefill_share_width::chunk_in_share(n, width)) {",
          "the chunk limit is asked at the decision")
    s.has(rows, "n_cpu = 0;   // above the share's chunk limit every expert is staged: no CPU share",
          "above MAX no expert goes to the CPU share")
    s.has(rows, "return !prefill_share_width::admits(count_[(size_t) e], width);",
          "the width predicate filters the candidates by the chunk's route count")
    s.has(rows, "prefill_share_width::take(s, n_spare, (int) spare_.size())",
          "the take is sized from every streamed expert and cut to the admitted ones")

    # --- the fallback: unset or 0 is today's line, byte for byte, and nothing else chooses a side.
    s.has(rows, "if (width <= 0) {", "an arm off has its own branch")
    s.has(rows, "n_cpu = cpu_share::partition(s, n_spare);",
          "an arm off keeps today's round(share x n_spare) untouched")
    s.eq(rows.count("cpu_share::partition(s, n_spare)"), 1, "today's share line lives in exactly one place")
    s.eq(rows.count("prefill_share_width::"), 4,
         "the width is read at one decision point only: no second routing path")
    s.check(0 <= rows.find("if (width <= 0)") < rows.find("chunk_in_share(n, width)"),
            "the off arm is answered before the width clamps anything")
    s.check(0 <= rows.find("chunk_in_share(n, width)") < rows.find("admits(count_[(size_t) e], width)"),
            "the chunk limit is asked before the experts are filtered")

    # --- the header correction: no one quotes the width's -26% for the thread arm.
    s.has(arm, "a ceiling on the one CPU worker\n// pool a prompt runs beside the card, NOT Strata's CPU-share width rule.",
          "the header says in its first breath that it is not the width rule")
    s.has(arm, "HYPER_QWEN4_PREFILL_CPU_SHARE is a thread count.",
          "the header says plainly what the arm is")
    s.has(arm, "prefill_share_width.hpp", "the header points at the width rule's own file")
    s.has(arm, "belongs to the width rule", "the -26% is attributed to the width, not to threads")
    s.has(arm, "never a claim about a thread count", "the header refuses the thread reading")
    s.has(arm, "inline constexpr int kDefault = 32;", "the thread arm's run value is unchanged")

    # --- the registration: a --defaults row and a --help line, both naming the NT arm.
    s.has(defaults, '#include "runtime/engine/experts/prefill_share_width.hpp"',
          "defaults.hpp includes the width rule")
    s.has(defaults, "hyper::prefill_share_width::parse(nullptr)",
          "the printed default is the rule's own answer, not a copy")
    s.has(defaults, '{"prefill-share-nt", default_prefill_share_nt,', "the width arm has a --defaults row")
    s.has(main_cpp, "HYPER_QWEN4_PREFILL_CPU_SHARE_NT", "the width arm has a --help line")
    s.has(main_cpp, "=0 or unset keeps today's unbounded share", "the help line names the control arm")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
