"""tests/core/qwen4_dmtp_test.py - the DMTP arm and session seam (TODO.md R3, slice 1).

DMTP is the reference --dmtp / --drafter dmtp: a separate-file block drafter that runs the
MTP for the first token and the drafter's 8-row block behind it (T2..T7), reading taps of
several target layers at post_next_hc_mix, scoring them through the target's head and selector,
and verifying with exact (Leviathan) rejection.  The census is
RAW/ref/qwen4-upstream-2026-12-10/dmtp-vs-ours.md.

Ours drafts today through block 40: mtp_h_ is the trunk's pre-final-mixer residual
(model/block.cpp:561), block 40 runs one row a guess (model/mtp.cpp:100, reached from
Engine::draft), and session.hpp's guess loop prices each guess before the verify window.

Slice 1 is arm + seam only, no behaviour change: HYPER_QWEN4_DMTP (exact "1" only, off by
default) and a dispatch at the same draft-choice site as the DFlash2 seam that falls through to
today's block-40 chain, because no separate-file loader, tap capture, block forward or rejection
sampler exists yet.

Source-shape only (no card, no model).  Fails when the arm reader, the exact-1 rule, the seam,
the blocker text naming the missing pieces, the intact MTP fallback, the --defaults row or the
--help line goes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_dmtp")
    session = (SRC / "runtime/cli/session.hpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- 1. the arm: HYPER_QWEN4_DMTP, exact "1" only, unset is off.
    s.has(session, 'std::getenv("HYPER_QWEN4_DMTP")', "the arm is read from HYPER_QWEN4_DMTP")
    s.has(session, "inline bool dmtp_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\\0'; }",
          "only the exact word 1 arms it; unset, empty and every other word keep block 40")
    s.has(session, "inline bool dmtp_enabled() {", "the one-read arm reader exists")
    s.has(session, "static const bool on = dmtp_armed(std::getenv(\"HYPER_QWEN4_DMTP\"));",
          "the reader caches the word once, so the hot round reads a bool")

    # --- 2. the seam: asked at the draft-choice site, blocker text names the missing pieces.
    s.has(session, "const bool dmtp_ask = dmtp_enabled();", "the seam reads the one arm reader")
    s.has(session, "if (dmtp_ask) {", "the seam is a dispatch on the arm")
    s.has(session, "No producer exists yet: armed or not, the loop below is the draft.",
          "the seam states it produces nothing yet")
    s.has(session, "qwen4-upstream/dmtp-vs-ours.md", "the seam names its census")
    s.has(session, "model/loader.cpp:391", "blocker 1: no separate-file drafter loader")
    s.has(session, "model/block.cpp:561", "blocker 2: today's one tap is mtp_h_")
    s.has(session, "model/mtp.cpp:100", "blocker 3: today's forward drafts one row a guess")
    s.has(session, "8-row bidirectional block forward", "blocker 3: DMTP's block width is named")
    s.has(session, "conditioner, no selector walk, no mask ids", "blocker 4: conditioner/selector absent")
    s.has(session, "no exact Leviathan acceptance", "blocker 5: the acceptance mechanism is named")
    s.has(session, "no tap-fed drafter rings", "blocker 6: the rings are named")

    # --- 3. the fallback is today's block-40 draft path, intact and reached after the seam.
    s.has(session, "const bool ask = guesses.begin(blocks, policy, block_window);",
          "the block is still asked through Guesses::begin")
    s.has(session, "const bool want = guesses.wants(n_d);", "guesses.wants still gates the chain before a guess")
    s.has(session, "d[n_d] = engine.draft(from, n_d, &p);", "each guess still comes from Engine::draft (block 40)")
    s.has(session, "const bool taken = guesses.takes(n_d, (gated_subset && p > 0.f) ? 1.0f : p, ms_since(asked_at));",
          "guesses.takes still prices the guess's probability")
    s.eq(session.count("engine.draft("), 1, "exactly one draft call site: no fake DMTP producer was added")
    s.lacks(session, "dmtp_draft", "no fake drafter entry point exists in the session")
    s.lacks(session, "dmtp_forward", "no fake block forward was added beside the arm reader")
    seam_at = session.index("const bool dmtp_ask = dmtp_enabled();")
    draft_at = session.index("d[n_d] = engine.draft(from, n_d, &p);")
    s.check(seam_at < draft_at, "the seam is asked before today's MTP draft loop, and falls through to it")

    # --- 4. the DFlash2 seam beside it is untouched, so the two arms stay independent.
    s.has(session, "const bool dflash2_ask = hyper::qwen4::dflash2_enabled();",
          "the DFlash2 seam still reads its own arm")
    s.has(session, "if (dflash2_ask) {", "the DFlash2 dispatch survives")

    # --- 5. registration: every arm the binary reads is printed (--defaults row, --help line).
    s.has(defaults, "inline constexpr bool kEnvDmtpDefault = false;", "the compiled default is off")
    s.has(defaults, 'static_assert(!kEnvDmtpDefault, "DMTP is off by default");',
          "the row's default is asserted compiled-off")
    s.has(defaults, '{"dmtp", default_dmtp,', "the --defaults row exists")
    s.has(defaults, "inline std::string default_dmtp(const Args&) {", "the row reader exists")
    s.has(main_cpp, "HYPER_QWEN4_DMTP", "the --help line names the arm")
    s.has(main_cpp, "slice 1 carries the arm only", "the --help line says the arm carries nothing yet")
    s.has(main_cpp, "so block40 still drafts", "the --help line says block 40 still drafts")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
