"""tests/core/qwen4_brain_readers_test.py - the conductor's copy budget is priced at one reader (HYPER_QWEN4_BRAIN_READERS).

The brain audit (TODO.md, 2026-12-10) proved F2: `budget()` prices the copy service at
`reader_threads_`, which starts at 1 (experts/brain/conductor.hpp:155), while the expert pool
starts eight reader threads (runtime/engine/load.cpp:1167) and `set_reader_threads()` had no
caller on the load path.  Every other wording of the same fault is in the conductor's own
comment: a budget eight times smaller than the lane it is buying copies from.

This slice wires the smallest thing that can be measured: one call, behind one new arm.

  runtime/engine/load.cpp   the conductor block reads HYPER_QWEN4_BRAIN_READERS; only the exact
                            word "1" calls set_reader_threads(), and the count it passes is
                            pool_threads_.size() - the vector the loader's own reader loop
                            (the `for (int t = 0; t < 8; ...)` above it) fills.  No second
                            constant, no guessed 8.
  experts/brain/conductor.hpp/.cpp   reader_threads_ still starts at 1, set_reader_threads()
                            still normalises a non-positive value to 1, and budget()'s
                            arithmetic is untouched.
  runtime/cli/defaults.hpp  kEnvBrainReadersDefault = false and the --defaults row.
  runtime/cli/main.cpp      the --help line.

The fallback is the point: with the variable unset, nothing calls set_reader_threads(), the
conductor's reader_threads_ stays 1, and budget() is today's arithmetic byte for byte.  This
arm does not move HYPER_BRAIN (on by owner order, pinned by qwen4_brain_test) and does not touch F1 (evict room, a separate slice).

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
    s = Suite("qwen4_brain_readers")
    load_cpp = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")
    cond_hpp = (SRC / "experts/brain/conductor.hpp").read_text(encoding="utf-8")
    cond_cpp = (SRC / "experts/brain/conductor.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- 1. The arm: one reader, exact word "1", in the conductor block only.
    s.eq(load_cpp.count('std::getenv("HYPER_QWEN4_BRAIN_READERS")'), 1,
         "the new arm is read once, at the conductor's construction site")
    s.has(load_cpp, 'const char* rd = std::getenv("HYPER_QWEN4_BRAIN_READERS");',
          "the arm's variable is named where the conductor is built")
    s.has(load_cpp, "if (rd && rd[0] == '1' && rd[1] == '\\0')",
          "only the exact word 1 arms it; unset, 0, on and every other word keep today's path")

    # --- 2. The one call site, and the count it passes.
    s.eq(load_cpp.count("conductor_->set_reader_threads("), 1,
         "set_reader_threads has exactly one caller, and it is the load site")
    s.has(load_cpp, "conductor_->set_reader_threads((int) pool_threads_.size());",
          "the count is the pool's own reader vector, not a second constant")
    s.has(load_cpp, "for (int t = 0; t < 8; ++t) pool_threads_.emplace_back([this] { pool_loop(); });",
          "the same place the loader starts the pool's readers is still the only count source")
    s.lacks(load_cpp, "set_reader_threads(8)",
            "the reader count is never a guessed literal")

    # The call sits inside the conductor-built block: after the object exists, before the arm flips on.
    make_at = load_cpp.find("conductor_ = std::make_unique<hyper::expert_brain::Conductor>")
    read_at = load_cpp.find('std::getenv("HYPER_QWEN4_BRAIN_READERS")')
    call_at = load_cpp.find("conductor_->set_reader_threads((int) pool_threads_.size());")
    on_at = load_cpp.find("brain_on_ = true;")
    s.check(make_at >= 0, "the conductor is still built with make_unique")
    s.check(read_at > make_at, "the arm is read after the conductor exists, so there is an object to price")
    s.check(call_at > read_at, "the call follows its own arm read")
    s.check(call_at < on_at, "the call lands before brain_on_ flips, inside the construction block")
    s.check(call_at < load_cpp.find("The census, once"), "and never on a later path")

    # --- 3. Fallback: the default reader count is still one, and budget() is unchanged.
    s.has(cond_hpp, "int reader_threads_ = 1;",
          "the conductor's reader count still starts at 1 (budget scale)")
    s.has(cond_hpp, "void set_reader_threads(int threads);", "the setter still exists for the new caller")
    s.has(cond_cpp, "void Conductor::set_reader_threads(int threads) { reader_threads_ = threads > 0 ? threads : 1; }",
          "a non-positive count is still read as 1, as documented")
    s.eq(cond_cpp.count("reader_threads_ = threads > 0 ? threads : 1;"), 1,
         "no second place writes the reader count")
    s.has(cond_cpp, "int Conductor::budget() const {", "budget() is still its own function")
    s.has(cond_cpp, "const int threads = reader_threads_ > 0 ? reader_threads_ : 1;",
          "budget()'s own guard is unchanged")
    s.has(cond_cpp, "const double slots = (lead * (double) threads) / 0.25;",
          "the budget arithmetic is identical; only the input can move under the arm")

    # The fallback lives at the call site, never in the constructor: unset means no call at all.
    s.lacks(cond_cpp, 'getenv("HYPER_QWEN4_BRAIN_READERS")',
            "the conductor never reads the arm; unset is a call that never happens")
    s.has(cond_cpp, 'std::getenv("HYPER_QWEN4_ACTIVATION")', "the conductor's older arms are untouched")
    s.has(cond_cpp, 'std::getenv("HYPER_QWEN4_CACHE_DECAY")', "and so is the decay arm")
    s.has(cond_cpp, 'readers %d, ', "the stats line still prints the reader count, so an A/B can see it")

    # --- 4. HYPER_BRAIN's own default moved with the owner order, never with this slice.
    s.has(load_cpp, 'const char* v = std::getenv("HYPER_BRAIN");', "the brain's own arm reader is unchanged")
    s.has(load_cpp, "const bool arm = v != nullptr && v[0] == '1' && v[1] == '\\0';",
          "HYPER_BRAIN is off unless the exact word 1 arms it (2026-12-11 rot A/B)")
    s.has(load_cpp, "if (arm && pool_ && prefetch_k_ > 0 && h_ahead_ && ahead_dev_ && n_used_ <= kMaxUsed) {",
          "the conductor is still built only beside a pool and the lookahead buffers")
    s.has(defaults, "inline constexpr bool kEnvBrainDefault = false;", "HYPER_BRAIN is off by default (2026-12-11 rot A/B)")

    # --- 5. Registration: the arm is printed by --defaults and --help.
    s.has(defaults, "inline constexpr bool kEnvBrainReadersDefault = false;",
          "the arm's compiled default is printed as off")
    s.has(defaults, "inline std::string default_brain_readers(const Args&) { return default_arm(kEnvBrainReadersDefault); }",
          "the row asks that constant, never a second copy of the rule")
    s.has(defaults, '{"brain-readers", default_brain_readers,',
          "the arm has a --defaults row")
    s.has(defaults, "prices the conductor's copy budget at the pool's own reader count",
          "the row says what the arm changes")
    s.has(main_cpp, "HYPER_QWEN4_BRAIN_READERS", "the --help line names the arm")
    s.has(main_cpp, "off: =1 prices the conductor's copy budget at the pool's own reader",
          "the --help line says it is off and what =1 does")
    s.has(main_cpp, "instead of one; unset keeps the", "and names the one-reader default it replaces")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
