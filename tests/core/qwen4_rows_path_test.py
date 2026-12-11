"""tests/core/qwen4_rows_path_test.py - the expert down instrument, and that it only instruments.

RAW/ref/qwen4-upstream-2026-12-10/fused-down-f2-design.md section 4 says the prefill profile has one bucket
for routing, the shared expert, staging, gate/up and down together, and that HYPER_QWEN4_LIN_PATH covers the
dense projection only, so no arm says which launch took the expert down or how wide its tile was.
HYPER_QWEN4_ROWS_PATH=1 answers it for rows.cpp's two down dispatches and does nothing else.

This test fails when:
  - the arm stops being off by default, or stops being read once (a getenv on a launch path);
  - a print site moves out of the arm branch (off must format nothing);
  - the cap is dropped, so an armed read prints thousands of lines, or nothing names it;
  - a down dispatch is left uncovered: rows.cpp has five mmq_->mul calls - the mixed up, the cached
    gate/up, the cached down, the staged gate/up and the staged down - and exactly the two down ones carry
    a note, each as the statement before its launch;
  - a computation statement is edited, reordered or dropped around the instrument;
  - --help, --defaults or the compiled default lose the arm.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_rows_path")
    rows = (SRC / "runtime/engine/experts/rows.cpp").read_text(encoding="utf-8").replace("\r\n", "\n")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- 1. the arm: one variable, one read, off unless it is the exact word "1".
    s.eq(rows.count('std::getenv("HYPER_QWEN4_ROWS_PATH")'), 1,
         "the variable is read once, in the reader")
    s.has(rows, 'inline bool rows_path_env(const char* v) { return v != nullptr && v[0] == \'1\' && v[1] == \'\\0\'; }',
          "the reader takes the exact word 1, so unset, empty and 0 leave it off")
    s.has(rows, '    static const bool on = rows_path_env(std::getenv("HYPER_QWEN4_ROWS_PATH"));',
          "the value is cached in a static, so no launch path ever calls getenv")
    s.has(rows, "inline bool rows_path_on() {", "the cached reader is one function the note asks")
    s.eq(rows.count("rows_path_on()"), 2, "the cached bool is asked once by the gate: nothing else re-reads it")

    # --- 2. the print sites: two lines in the file, both inside the arm branch, gate first.
    s.eq(rows.count('std::fprintf(stderr, "ROWSPATH'), 2,
         "one dispatch line and one suppress line, and no other print of this arm")
    gate = rows.find("    if (!rows_path_on()) return;   // the arm's branch: nothing below runs and nothing is formatted")
    s.check(gate > 0, "the gate is the arm's own branch and says so")
    s.check(gate < rows.find('std::fprintf(stderr, "ROWSPATH %d/%d'),
            "the dispatch line is printed only after the gate")
    s.check(gate < rows.find('std::fprintf(stderr, "ROWSPATH cap'),
            "the suppress line is printed only after the gate")
    note_at = rows.find("void rows_path_note(const char* site, int m, long long rows, int most) {")
    s.check(note_at > 0, "the one print helper is in this file")
    s.check(rows[note_at:note_at + 400].split("\n")[1].strip() ==
            "if (!rows_path_on()) return;   // the arm's branch: nothing below runs and nothing is formatted",
            "the gate is the note's first statement, so the off arm reads one bool and formats nothing")
    s.check(gate < rows.find("    static int shown = 0;"),
            "the counters live in the branch too, so the off arm touches no state at all")
    s.has(rows, "    static int shown = 0;", "the counter is the branch's own")
    s.has(rows, 'std::fprintf(stderr, "ROWSPATH %d/%d down site=%s m=%d rows=%lld most=%d -> mmq\\n", shown,',
          "the line names the down dispatch, the site, the matrices, the rows, the widest expert and the path")

    # --- 3. the cap: 64, stated in the code, printed once, and named by the registration rows.
    s.has(rows, "constexpr int kRowsPathCap = 64;   // dispatches printed a process, then the suppress line",
          "the cap is one constant, with the reason beside it")
    s.has(rows, "    if (shown >= kRowsPathCap) return;", "past the cap nothing is formatted")
    s.has(rows, "    if (shown == kRowsPathCap)", "the suppress line is printed once, when the cap is reached")
    s.has(rows, '"ROWSPATH cap %d reached: further expert down dispatches are not printed\\n"',
          "the suppress line says what stopped")

    # --- 4. coverage: exactly the two down mmq launches carry a note, each immediately before its launch.
    def at(part: str) -> int:
        return rows.find(part)

    s.eq(rows.count("mmq_->mul("), 5,
         "five projections in rows.cpp: the mixed up, the cached gate/up, the cached down, the staged gate/up "
         "and the staged down")
    s.eq(rows.count('rows_path_note("'), 2,
         "both down dispatches, and only they, are printed")
    s.eq(rows.count("rows_path_note("), 3, "one definition and its two calls, nothing else")
    s.has(rows, 'rows_path_note("cached", r.m, rc, r.most);',
          "the cached down names the class run's matrices, the cached rows and its widest expert")
    s.has(rows, 'rows_path_note("staged", m, rows, top);',
          "the staged down names the round's experts, the round's rows and its class's widest expert")

    down = (
        ('rows_path_note("cached", r.m, rc, r.most);',
         "mmq_->mul(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_, d_cb + (size_t) r.c * cb_row + r.j,",
         "the cached class run's down"),
        ('rows_path_note("staged", m, rows, top);',
         "mmq_->mul(stage_base() + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top, dx_, n_embd_,",
         "the staged round's down"),
    )
    for note, launch, why in down:
        s.eq(rows.count(launch), 1, f"{why} launch is one statement, unchanged")
        n, m = at(note), at(launch)
        s.check(0 <= n < m, f"{why} is named before it launches")
        s.check(";" not in rows[n + len(note):m],
                f"{why}'s note is the statement before its launch, not an earlier one")

    # the three other projections are untouched and print nothing
    for launch, why in (
        ("mmq_->mul(w + L.gu_bytes, ut, ff, n_embd_, stride, m, mqu_, bounds, iota_, rg, most, gu_ + ff, ff2, st_);",
         "the mixed layer's up projection stays unnamed"),
        ("mmq_->mul(slot_of(r.j), gt, gu_rows, n_embd_, L.slot_bytes, r.m, mq_, d_cb + (size_t) r.c * cb_row + r.j,",
         "the cached gate/up projection stays unnamed"),
        ("mmq_->mul(stage_base(), gt, gu_rows, n_embd_, step, m, mq_, b, iota_, rg, top, gu_, ff2, st_);",
         "the staged gate/up projection stays unnamed"),
    ):
        s.eq(rows.count(launch), 1, f"{why}: one statement, unchanged")

    # --- 5. no computation, allocation or launch moved: the note sits beside its own launch, inside the
    #        same guards and the same loop.
    s.eq(rows.count('if (run_fused[ri]) continue;\n            const Run& r = runs_[ri];'), 1,
         "the cached down keeps the fused-run skip, then the run binding")
    s.eq(rows.count('if (!rd_done) {\n                rows_path_note("cached", r.m, rc, r.most);'), 1,
         "and its note rides the !rd_done fallback, before the launch")
    s.eq(rows.count('d_tb + (size_t) (n_tile + k) * tile_row + (size_t) (g0 - n_cached + r));\n'
                    '                rows_path_note("staged", m, rows, top);'), 1,
         "the staged down keeps its class bounds, then the note")
    for statement, why in (
        ("if (unfused_runs > 0 && rc > 0) {", "the cached activation block is unchanged"),
        ("experts_act(gu_, hx_, n_ff_exp_, rc, limit, &es);", "the cached activation stays one call"),
        ("Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, rc, st_);", "the cached Q8_1 image stays one call"),
        ("Mmq::quantize(hx_ + (size_t) r0 * ff, nullptr, mq2_, dt, ff, ff, rows, st_);",
         "the staged Q8_1 image stays one call"),
        ("if (guard && rc > 0) scale_rows(dx_, n_embd_, n_embd_, rc, d_place, hf_, false, st_);",
         "the cached guard's scale is unchanged"),
        ("if (guard) scale_rows(dx_, n_embd_, n_embd_, rows, d_place + r0, hf_ + r0, false, st_);",
         "the staged guard's scale is unchanged"),
    ):
        s.eq(rows.count(statement), 1, f"{why}: exactly one copy")
    s.check(at("void rows_path_note(") < at("void Engine::moe_rows("),
            "the reader is defined before the door that calls it")
    s.eq(rows.count("experts_act("), 2, "the instrument adds no activation launch")

    # --- 6. the arm is registered: compiled default, --defaults row, --help line.
    s.has(defaults, "inline constexpr bool kEnvRowsPathDefault = false;",
          "the compiled default is one constant, off")
    s.has(defaults, "inline std::string default_rows_path(const Args&) {", "the --defaults row has a reader")
    s.has(defaults, 'static_assert(!kEnvRowsPathDefault, "the rows path instrument is off by default");',
          "the row refuses to print a default the arm does not have")
    s.has(defaults, "    return default_on_off(kEnvRowsPathDefault);",
          "the row prints the compiled default, not the shell's variable")
    s.eq(defaults.count('{"rows-path", default_rows_path,'), 1, "the row is in the one table, once")
    s.has(defaults, "for the first 64 dispatches of a process and then a suppress line",
          "the row names the cap and that it suppresses")
    s.has(main_cpp, "off: =1 prints one line an expert down dispatch of a prompt's",
          "--help prints the arm with its compiled default")
    s.has(main_cpp, "HYPER_QWEN4_ROWS_PATH", "--help names the variable")
    s.has(main_cpp, "64 dispatches of a process, then one suppress line", "--help states the cap")
    s.has(main_cpp, "widest expert, and the path taken (mmq today)", "--help says what the line names")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
