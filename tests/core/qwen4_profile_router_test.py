"""tests/core/qwen4_profile_router_test.py - the Qwen4 profile's expert gap starts before the router.

Audit 2026-12-11: in model/block.cpp the FfnHc Dev scope closes, moe_router() launches its gate
GEMV and D2H copies, and only then did head_done record its event.  The router's device time fell
outside every top-level bucket and inflated the untracked idle gap, contradicting the intent in
model/qwen4_profile.hpp: the expert gap is "the routing, the shared expert, the staging and the
routed experts together".

Chosen shape (no new bucket): layer_head records head_done BEFORE moe_router, under the same
prof_here gate as before, so the router lands inside the existing experts (ExpertGap) bucket and
the stated intent is now literally true.  No event is added and none is synchronised: the same
pair is recorded at an earlier point on the same stream, the real launch order is unchanged, and
with HYPER_QWEN4_PROFILE off no call is taken at all.  The same-binary profile-off free proof
(two runs) is still owed; this test pins only the source shape.

Fails when the record moves back after moe_router, when the gate is dropped, when a sync or a
second event appears at the boundary, when the launch sites change text, or when the intent
comment stops saying the gap includes routing.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def seg_of(text: str, start: str, end: str) -> str:
    a = text.index(start)
    return text[a:text.index(end, a)]


def main() -> int:
    s = Suite("qwen4_profile_router")
    trunk = (SRC / "model/block.cpp").read_text(encoding="utf-8")
    header = (SRC / "model/qwen4_profile.hpp").read_text(encoding="utf-8")
    impl = (SRC / "model/qwen4_profile.cpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")

    head_seg = seg_of(trunk, "void Qwen4::layer_head(Layer& L, int il, int n) {", "int Qwen4::head_key")
    tail_seg = seg_of(trunk, "void Qwen4::layer_tail(Layer&, int il, int n) {", "void Qwen4::output_rows")
    head_done_body = seg_of(impl, "void Profile::head_done(void* stream) {", "void Profile::tail_begin")
    tail_begin_body = seg_of(impl, "void Profile::tail_begin(void* stream) {", "void Profile::set_experts")
    norm_header = " ".join(header.replace("//", " ").split())
    norm_trunk = " ".join(trunk.replace("//", " ").split())

    # --- 1. the intent, now true: the gap is routing too, and head_done precedes the router.
    s.has(norm_header, "ExpertGap, head end to tail start: routing, shared expert, staging, routed experts",
          "the enum comment names routing inside the expert gap")
    s.has(norm_header,
          "which is the routing, the shared expert, the staging and the routed experts together.",
          "the head_done comment states the gap's contents")
    s.has(norm_header,
          "layer_head records head_done before moe_router launches, so the router's device time is inside this bucket, not in the idle gap.",
          "the comment pins the record point before the router")
    s.has(norm_trunk,
          "The expert gap starts here, before moe_router launches its gate GEMV and D2H copies",
          "the block boundary carries the same reason beside the record")
    s.has(norm_trunk,
          "event is recorded only under prof_here (off: no call taken); real launches keep their order.",
          "the boundary comment names the gate and the unchanged launch order")

    # --- 2. stream order at the boundary: FfnHc scope, then the record, then moe_router.
    ffn_at = head_seg.index("Stage::FfnHc")
    head_at = head_seg.index("if (prof_here) prof.head_done(st_);")
    router_at = head_seg.index("if (!batched(L, n)) moe_router(L, n);")
    s.check(ffn_at < head_at < router_at,
            "head_done is recorded after the FfnHc scope closes and before moe_router launches, "
            "so the router's launches fall inside the expert gap on the stream")
    s.check(head_seg.index('dbg("ffn_in", il, xn_, n_embd_);') < head_at,
            "the ffn_in tap point still precedes the record, as it preceded the router")
    s.check(head_seg.index("hc_mix(r_, L.ffn_norm, B.hc_ffn_down_inject, B.hc_ffn_up, hc_b_ffn_, xn_, n, xq_,") < head_at,
            "the FFN hc_mix launch still precedes the record: only the event moved, no launch did")
    s.eq(head_seg.count("prof.head_done("), 1, "layer_head records head_done exactly once")
    s.eq(trunk.count("prof.head_done("), 1, "no second head_done hides elsewhere in block.cpp")

    # --- 3. the gate is the existing one, intact: prof_here, open_, wants(n), profile_gate.
    s.has(head_seg, "const bool prof_here = prof.wants(n);", "the boundary reads the one arming bool")
    s.has(head_seg, "if (prof_here) prof.head_done(st_);",
          "head_done is taken only when prof_here holds: off records nothing and costs no call")
    s.has(header, "return value != nullptr && value[0] != '\\0' && !(value[0] == '0' && value[1] == '\\0');",
          "profile_gate still arms only on a set, non-\"0\" value")
    s.has(impl, "on_ = profile_gate(v);", "the implementation arms from the gate alone")
    s.lacks(impl, "on_ = true", "the profile never arms itself")
    s.eq(impl.count("if (!p.wants(n) || !p.in_call()) return;"), 2,
         "both the Dev and Cpu scopes still ask wants(n) before recording")
    s.has(head_done_body, "if (!open_) return;", "head_done itself stays inert outside an open frame")
    s.has(head_done_body, "head_pair_ = take_pair(Stage::ExpertGap);",
          "the record still opens the existing ExpertGap pair: no new bucket, no new pair")

    # --- 4. no new synchronisation and no direct event record at the boundary.
    for banned in ("cudaEventSynchronize", "cudaStreamSynchronize", "cudaEventRecord"):
        s.lacks(head_seg, banned, f"layer_head adds no {banned}: the moved record is the only event")

    # --- 5. launch sites textually unchanged: the boundary line and moe_router's own body.
    s.eq(trunk.count("if (!batched(L, n)) moe_router(L, n);"), 1,
         "the moe_router launch line is byte-identical and stands once at the boundary")
    s.has(trunk, "        hc_mix(r_, L.ffn_norm, B.hc_ffn_down_inject, B.hc_ffn_up, hc_b_ffn_, xn_, n, xq_,\n"
                 "               combined ? hc_xh_ : nullptr);",
          "the FfnHc hc_mix launch is unchanged")
    s.has(moe, "void Engine::moe_router(const Layer& L, int n) {", "moe_router's body is untouched")
    s.has(moe, "    if (!fused_done) router_scores(L, n);", "the router's score launch sequence is unchanged")
    s.has(moe, "    if (!fused_done && !published && !device_routed) copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);",
          "the router's D2H copy line is unchanged")
    s.has(tail_seg, "qwen4::hc_combine(r_, fo_, hc_b_ffn_, shape_.hc, n_embd_, n, st_);",
          "the tail's write-back launch is unchanged")

    # --- 6. the pair still closes at the tail, and the bucket plumbing is the existing shape.
    s.check(tail_seg.index("prof.tail_begin(st_)") < tail_seg.index("Stage::Tail"),
            "tail_begin still closes the gap before the Tail scope opens")
    s.has(tail_begin_body, "2 * head_pair_ + 1", "tail_begin still records the pair's second event")
    s.has(header, 'case Stage::ExpertGap: return "experts";', "the gap still reports as experts")
    top_seg = seg_of(header, "inline bool stage_top_level(Stage s) {", "// The report name of a bucket.")
    s.has(top_seg, "case Stage::ExpertGap:", "ExpertGap is still a top-level bucket in the busy sum")
    s.lacks(header, 'return "router";', "no new top-level router bucket was added: the gap owns routing")
    s.lacks(header + impl + trunk, "Stage::Router", "no Stage::Router exists in the profile plumbing")

    # --- 7. profile-off identity: nothing at the boundary runs unless wants(n) held.
    s.has(head_seg, "if (!prof.in_call()) {", "the frame still opens only inside layer_head at lo_")
    s.lacks(head_done_body, "cudaEventSynchronize", "head_done adds no synchronisation of its own")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
