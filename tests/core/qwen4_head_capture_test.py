"""tests/core/qwen4_head_capture_test.py - window()'s output head behind HYPER_QWEN4_HEAD_CAPTURE.

Audit 2026-12-11 (kill1 profile gap): the output head in window() -- final mixer (output_rows),
vocab GEMV (lin), finish_logits, logits D2H + sync -- sits AFTER the profile span closes, so it is
invisible to the decode profile and paid eagerly even when every layer replays from a graph.  The
vocab GEMV dominates it (~0.32 GB of Q8_0 weights a token); capturing cannot shrink those bytes,
it can only take the launch overhead off the token path.  That removal is an ESTIMATE until the
same-binary A/B; every microsecond counts (owner order), so the arm exists to measure it.

HYPER_QWEN4_HEAD_CAPTURE (exact 1 only, off by default, read once in graphs.cpp) captures the
one-row head with the discipline eval()'s tail_ graph already uses: record() once, one
cudaGraphLaunch on st_ after that.  The split is named in capture_head's comment and pinned here:
CAPTURED output_rows -> lin -> finish_logits, ending at the wlogits_ device buffer; OUTSIDE the
capture, the logits D2H to h_wlogits_ and its stream sync in window(), so the host still reads the
logits exactly as before.  finish_logits is the base class's no-op in this engine (Qwen4 never
overrides it -- pinned), so nothing host-side hides inside the capture; an override that read host
data would stop the capture at wlogits_ instead.

Refusals, each by name with one line a process, all fall back to today's eager head in window():
rows != 1 (the per-token graph takes one row), a capture already recording, graphs off, dump on,
a profile armed for this call (decode window, or wants(rows) in the every-call all/2 modes - an event
inside a capture is illegal), a head buffer (h or r_) moved
since the capture, and a failed capture (which also poisons the lane for the process).

Source-shape test, no card and no model.  It fails when the arm stops being exact-1/off, when the
captured trio is reordered or grows a D2H/sync, when an eager statement in window() changes, when
a refusal loses its name or its once-only line, or when finish_logits gains a Qwen4 override.
Device parity (logits bit-equal arm on/off) and the A/B are owed at the owner build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_head_capture")
    graphs = (SRC / "runtime/engine/graphs.cpp").read_text(encoding="utf-8")
    decode = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    qwen4_hpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")

    # --- the arm: exact 1 only, off by default, read once, beside graph_log_on/graph_prune_on.
    arm_at = graphs.index("bool head_capture_on() {")
    arm = graphs[arm_at:graphs.index("\n}\n", arm_at) + 3]
    s.has(arm, 'std::getenv("HYPER_QWEN4_HEAD_CAPTURE")', "the arm reads its own variable")
    s.has(arm, "static const bool on = [] {", "the arm is parsed once and cached")
    s.has(arm, "return v != nullptr && v[0] == '1' && v[1] == '\\0';",
          "exact 1 only: unset, 0, 11 and every other word keep today's eager head")
    s.eq(graphs.count('std::getenv("HYPER_QWEN4_HEAD_CAPTURE")'), 1, "the arm is read in one place only")
    s.check(graphs.index("bool graph_prune_on() {") < graphs.index("bool head_capture_on() {") <
            graphs.index("bool Engine::capture_head("),
            "the arm reader sits with the graph arms, before the helper it gates")
    s.lacks(arm, "cuda", "the arm decision touches no stream state")

    # --- the state: the helper declared once, its graph owned by graphs_ like every record() exec.
    s.has(engine_hpp, "bool capture_head(float* h, int rows);", "the helper is declared on the engine")
    s.has(engine_hpp, "void* head_ = nullptr;", "the head graph slot exists")
    s.has(engine_hpp, "float* head_h_ = nullptr;", "the baked h row is kept for the moved-buffer refusal")
    s.has(engine_hpp, "float* head_r_ = nullptr;", "the baked r_ is kept for the moved-buffer refusal")
    s.has(engine_hpp, "bool head_poisoned_ = false;", "a failed capture poisons the lane, named in the state")
    s.has(engine_hpp, "bool head_told_ = false;", "the refusal line is once-only state")
    s.eq(graphs.count("bool Engine::capture_head(float* h, int rows) {"), 1,
         "the helper is defined once, in graphs.cpp, where record() lives")
    s.has(graphs, "if (head_) ++tails;", "the graph census counts the head graph as a tail")

    # --- the capture body: mixer, vocab GEMV, finish_logits, ending at wlogits_; nothing host-side.
    body = graphs[graphs.index("bool Engine::capture_head(float* h, int rows) {"):]
    body = body[:body.index("// C-1 capture legality probe")]
    s.has(body, "if (!head_capture_on() || head_poisoned_) return false;",
          "arm off and a poisoned lane return at once: the eager head, byte for byte")
    s.has(body, "head_ = record([&] {", "the head is recorded with the same record() discipline as a layer head/tail")
    s.check(body.index("output_rows(0, 1, h);") < body.index("lin(output_, h, wlogits_, 1);") <
            body.index("finish_logits(wlogits_, 1);") <
            body.index('ck(cudaGraphLaunch((cudaGraphExec_t) head_, cs(st_)), "head graph");'),
            "the captured order is mixer, vocab GEMV, finish_logits, then the one launch")
    s.lacks(body, "h_wlogits_", "the logits D2H staging buffer never appears inside the capture")
    s.lacks(body, "cudaMemcpyAsync", "no copy is captured: the D2H stays outside with window()")
    s.lacks(body, "cudaStreamSynchronize", "no sync is captured: the host wait stays outside with window()")
    s.has(graphs, "OUTSIDE the capture, unchanged: the logits D2H copy",
          "the split is named in the helper's comment: captured to wlogits_, D2H and sync outside")
    s.has(engine_hpp, "virtual void finish_logits(float* logits, int rows) { (void) logits, (void) rows; }",
          "finish_logits is the base class's no-op the capture names")
    s.lacks(qwen4_hpp, "finish_logits", "Qwen4 never overrides finish_logits, so nothing host-side hides in the capture")

    # --- the refusals: each by name, one line a process, every one falls back to the eager head.
    s.has(body, 'if (rows != 1) {', "a multi-row window refuses: the per-token graph takes one row")
    s.has(body, '"hyper: qwen4 head capture refused (rows=%d, the per-token graph takes one row); the "',
          "the rows refusal names its row count")
    s.has(body, 'return refuse("a capture is already recording");', "a nested capture refuses by name")
    s.has(body, 'return refuse("graphs are off");', "graphs off refuses by name")
    s.has(body, 'return refuse("dump is on");', "dump on refuses by name")
    s.has(body, "qwen4::Profile::get().decode_armed() || qwen4::Profile::get().wants(rows)",
          "a profile live for this call refuses: the decode window (decode_armed) or the every-call "
          "all/2 modes (wants(rows)) - an event inside a capture is illegal")
    s.has(body, 'return refuse("a profile is armed for this call");',
          "the profile refusal names the live-for-this-call gate")
    s.has(body, 'return refuse("a head buffer moved since the capture");',
          "a moved h or r_ refuses by name: the graph baked the old pointers")
    s.has(body, '"hyper: qwen4 head capture refused (%s); the eager head runs\\n"',
          "every refusal prints the one named line")
    s.eq(body.count("if (!head_told_) {"), 2, "the generic refusal and the rows refusal each print once a process")
    s.check(body.index("if (rows != 1) {") < body.index("head_ = record([&] {"),
            "the rows refusal precedes any recording")
    s.has(body, "if (head_ != nullptr && (head_h_ != h || head_r_ != r_))",
          "the moved-buffer guard asks both baked pointers before a replay")

    # --- a failed capture: poisoned for the process, the eager head runs this token too.
    catch_at = body.index("catch (const std::exception& e)")
    s.has(body, '"hyper: qwen4 head capture refused (capture failed: %s); the eager head runs\\n"',
          "a capture failure is refused by name with its error")
    s.check(catch_at < body.index("head_poisoned_ = true;") < body.index("return false;", catch_at),
            "the failure poisons the lane, then declines so window() runs the eager head")
    s.check(body.index("head_poisoned_ = true;") < body.index('ck(cudaGraphLaunch((cudaGraphExec_t) head_, cs(st_)), "head graph");'),
            "a poisoned capture never launches")

    # --- the call site: arm off and every refusal run today's three statements, in order, with t rows.
    window = decode[decode.index("void Engine::window(const int32_t* tokens, int t) {"):]
    window = window[:window.index("// How a window of t tokens goes through the layers")]
    s.has(window, "if (!capture_head(h, t)) {", "window() asks the helper before its eager head")
    eager_at = window.index("if (!capture_head(h, t)) {")
    eager = window[eager_at:window.index("if (fused) {", eager_at)]
    s.check(eager.index("output_rows(0, t, h);") < eager.index("lin(output_, h, wlogits_, t);") <
            eager.index("finish_logits(wlogits_, t);"),
            "the fallback is today's head statement for statement, mixer then GEMV then finish")
    s.eq(window.count("lin(output_"), 1, "window() still issues one output product on the eager path")
    s.check(eager_at < window.index("cudaMemcpyAsync(h_wlogits_") <
            window.index('ck(cudaStreamSynchronize(cs(st_)), "window");'),
            "stream order: the captured/replayed head is enqueued before the logits D2H and its sync, which stay outside")
    s.has(window, 'ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) t * n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),',
          "the logits D2H copy is window()'s, outside the capture, exactly as before")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
