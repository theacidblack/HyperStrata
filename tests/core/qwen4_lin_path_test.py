"""tests/core/qwen4_lin_path_test.py - the dense projection instrument, and that it only instruments.

RAW/ref/qwen4-upstream-2026-12-10/w8a8-prefill-vs-ours.md sections 5 and 6 leave one question
open: on this build, does a dense prefill matrix really take the integer tensor-core GEMM (mmq-tc),
the eight-column integer fallback (native_mmvq), or a float product?  a run has never printed it.
HYPER_QWEN4_LIN_PATH=1 answers it and does nothing else.

This test fails when:
  - the arm stops being off by default, or stops being read once (a getenv on a launch path);
  - a print site moves out of the arm branch (off must format nothing);
  - the cap is dropped, so an armed read prints millions of lines, or nothing names it;
  - a door is left uncovered: lin() and lin_raw() are both covered, lin() by delegation, and every
    exit of lin_raw() names its own path;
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
    s = Suite("qwen4_lin_path")
    engine = (SRC / "runtime/engine.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- 1. the arm: one variable, one read, off unless it is the exact word "1".
    s.eq(engine.count('std::getenv("HYPER_QWEN4_LIN_PATH")'), 1,
         "the variable is read once, in the reader")
    s.has(engine, 'inline bool lin_path_env(const char* v) { return v != nullptr && v[0] == \'1\' && v[1] == \'\\0\'; }',
          "the reader takes the exact word 1, so unset, empty and 0 leave it off")
    s.has(engine, '    static const bool on = lin_path_env(std::getenv("HYPER_QWEN4_LIN_PATH"));',
          "the value is cached in a static, so no launch path ever calls getenv")
    s.has(engine, "inline bool lin_path_on() {", "the cached reader is one function the note asks")
    s.eq(engine.count("lin_path_on()"), 2, "the cached bool is asked once by the gate: nothing else re-reads it")

    # --- 2. the print sites: two lines in the file, both inside the arm branch.
    s.eq(engine.count('std::fprintf(stderr, "LINPATH'), 2,
         "one decision line and one suppress line, and no other print of this arm")
    gate = engine.find("    if (!lin_path_on()) return;   // the arm's branch: nothing below runs and nothing is formatted")
    s.check(gate > 0, "the gate is the arm's own branch and says so")
    s.check(gate < engine.find('std::fprintf(stderr, "LINPATH %d/%d'),
            "the decision line is printed only after the gate")
    s.check(gate < engine.find('std::fprintf(stderr, "LINPATH cap'),
            "the suppress line is printed only after the gate")
    s.check(gate < engine.find("static int shown = 0;"),
            "the counters live in the branch too, so the off arm touches no state at all")
    s.has(engine, "void lin_path_note(const Dev& w, int n, const char* path) {",
          "the one print helper takes a weight, the call's tokens and the resolved path")
    s.has(engine, 'std::fprintf(stderr, "LINPATH %d/%d type=%u out=%d in=%d n=%d -> %s\\n", shown, kLinPathCap, w.type, w.n_out,',
          "the line names the weight's type, its shape, the call's tokens and the path")

    # --- 3. the cap: 64, stated in the code, printed once, and named by --help.
    s.has(engine, "constexpr int kLinPathCap = 64;   // decisions printed a process, then the suppress line",
          "the cap is one constant, with the reason beside it")
    s.has(engine, "    if (shown >= kLinPathCap) return;", "past the cap nothing is formatted")
    s.has(engine, "    if (shown == kLinPathCap)", "the suppress line is printed once, when the cap is reached")
    s.has(engine, '"LINPATH cap %d reached: further dense projection decisions are not printed\\n"',
          "the suppress line says what stopped")

    # --- 4. both doors: lin_raw carries every exit, lin only delegates.
    lin_at = engine.find("void Engine::lin(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x) {")
    raw_at = engine.find("void Engine::lin_raw(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x) {")
    s.check(0 < lin_at < raw_at, "both doors are in this file, lin before lin_raw")
    lin_body = engine[lin_at:raw_at]
    s.has(lin_body, "    lin_raw(w, x, y, n, xq, rows_per_x);",
          "lin() is covered by delegation: every call of it reaches lin_raw")
    s.lacks(lin_body, "lin_path_note", "lin() prints nothing of its own, so one decision is printed once")
    raw_body = engine[raw_at:engine.find("void Engine::win_check(", raw_at)]
    s.eq(raw_body.count("lin_path_note("), 6,
         "the six exits of lin_raw name their path: cublas, gemv-f32, gemv-bf16, mmq-tc, native_mmvq and its split-K arm")
    for label in ("cublas", "gemv-f32", "gemv-bf16", "mmq-tc", "native_mmvq-splitk", "native_mmvq"):
        s.has(raw_body, f'lin_path_note(w, n, "{label}");', f"the {label} decision is printed")

    # --- 5. no computation, allocation or launch moved: one copy, and the note sits beside its own.
    def at(part: str) -> int:
        return engine.find(part)
    ordered = (
        ('lin_path_note(w, n, "cublas");', "return gemm_f32(blas_, wf, x, y, w.n_in, w.n_out, per, n);",
         "the float batch product is named before it launches"),
        ('lin_path_note(w, n, "gemv-f32");', "return gemv_f32(fp(w), x, y, w.n_in, w.n_out, per, n, st_);",
         "the F32 row product is named before it launches"),
        ('lin_path_note(w, n, "gemv-bf16");', "return gemv_bf16((const uint16_t*) w.p, x, y, w.n_in, w.n_out, per, n, st_);",
         "the BF16 row product is named before it launches"),
        ('lin_path_note(w, n, "mmq-tc");', "mmq_->mul(w.p, (int) w.type, w.n_out, w.n_in, 0, 1, mqx_, nullptr, nullptr, n, n, y, w.n_out, st_);",
         "the tensor-core product is named before it launches"),
    )
    for note, statement, why in ordered:
        s.check(0 <= at(note) < at(statement), f"{why}")
    s.check(at("kernels::native_mmvq_splitk_run(") < at('lin_path_note(w, n, "native_mmvq-splitk");'),
            "the split-K arm is named where it is taken, not where it is offered")
    s.check(at('lin_path_note(w, n, "native_mmvq-splitk");') < at('lin_path_note(w, n, "native_mmvq");'),
            "the split-K arm is named before the plain fallback, as the code tries them")
    s.check(at('lin_path_note(w, n, "native_mmvq");') < at("kernels::native_mmvq((int) w.type"),
            "the fallback is named before its first column group launches")
    s.check(at('lin_path_note(w, n, "mmq-tc");') < at("Mmq::quantize(x, nullptr, mqx_,")
            < at("mmq_->mul(w.p, (int) w.type,"),
            "the tensor-core decision covers its own quantize and its own product, and neither moved")

    for statement, why in (
        ("    if (mmq_ && n >= kStageRows && Mmq::admits((int) w.type, w.n_out, w.n_in)) {",
         "the dense tensor-core predicate is unchanged: this is the gate the instrument reports"),
        ("        Mmq::quantize(x, nullptr, mqx_, (int) w.type, w.n_in, w.n_in, n, st_);",
         "the activation quantize is unchanged"),
        ("        if (guard) guard_half_sums(xs, w.n_in, w.n_in, n, hf_, st_);", "the half-sum guard is unchanged"),
        ("        if (guard) scale_rows(xs, w.n_in, w.n_in, n, nullptr, hf_, false, st_);",
         "the guard's scale is unchanged"),
        ("        if (guard) scale_rows(y, w.n_out, w.n_out, n, nullptr, hf_, false, st_);",
         "and the product's scale is unchanged"),
        ("    const size_t token = kernels::native_q8_1_bytes(w.n_in);", "the fallback's row stride is unchanged"),
        ("    for (int at = 0; at < n; at += 8)", "the fallback still launches 8 tokens a group"),
        ("        kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);",
         "the fallback's activation quantize is unchanged"),
        ("    if (kernels::native_mmvq_splitk() > 1 && n <= 3 &&", "the split-K offer is unchanged"),
        ("    if (w.scale != 1.0f) axpy(y, w.scale, y, n * w.n_out, false, st_);",
         "lin()'s NVFP4 scale is unchanged"),
    ):
        s.eq(engine.count(statement), 1, f"{why}: exactly one copy")

    # --- 6. the arm is registered: compiled default, --defaults row, --help line.
    s.has(defaults, "inline constexpr bool kEnvLinPathDefault = false;",
          "the compiled default is one constant, off")
    s.has(defaults, "inline std::string default_lin_path(const Args&) {", "the --defaults row has a reader")
    s.has(defaults, 'static_assert(!kEnvLinPathDefault, "the lin path instrument is off by default");',
          "the row refuses to print a default the arm does not have")
    s.has(defaults, "    return default_on_off(kEnvLinPathDefault);",
          "the row prints the compiled default, not the shell's variable")
    s.has(defaults, '{"lin-path", default_lin_path,', "the row is in the one table")
    s.has(defaults, "for the first 64 decisions of a process and then a suppress line",
          "the row names the cap and that it suppresses")
    s.has(main_cpp, '  HYPER_QWEN4_LIN_PATH        off: =1 prints one line a dense projection decision',
          "--help prints the arm with its compiled default")
    s.has(main_cpp, "for the first 64 decisions of a process,", "--help states the cap")
    s.has(main_cpp, "instrument only: no arithmetic, no", "--help says it moves nothing")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
