"""tests/core/qwen4_router_fused_ahead_test.py - HYPER_QWEN4_ROUTER_FUSED_AHEAD=1 keeps the read-ahead
alive under the one-launch router, and stays off (today's path) otherwise.

The doorbell no longer refuses a read-ahead (should_publish ignores prefetch_k since 2026-12-10, so
moe()'s fence waits ev_ before pool_ahead() reads h_ahead_).  But a landed fused launch returned from
moe_router() before the read-ahead tail, so with prefetch_k_ > 0 the next layer's guessed scores were
never written and pool_ahead()/brain_prefetch() read a stale h_ahead_.  Armed (exact 1 only), the fused
launch publishes picks, weights, scores and input through the doorbell exactly as today, the scores
sequence in moe_router() is skipped, and only the read-ahead tail runs - its own lin() on the next
layer's gate plus the async copy on st_, statements unchanged, ordered by ev_ as the unfused path is.
Unset or any other word keeps today's fused return statement for statement.

Numerical pin: this slice changes no kernel and no scores source.  The picks/weights chain it relies on
is the fused kernel's, read against qwen4::route_experts() in model/qwen4_layout.hpp: mx scanned
ascending (s_p[e] > mx), exp of the float difference summed ascending in double, inv = 1/all, the
k largest with the lowest expert id winning a tie, and the renorm by the kept sum under the same
6.103515625e-5 floor in the same order.  The device fallback word (h_fb) still routes a non-finite
probability through host route() over the copied scores.

Source-shape test, no card and no model.  Fails on revert: dropping the arm, the fused_done guards, or
the read-ahead tail, or letting the kernel signature grow, fails its checks below.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
ARCH = DEV / "src/hyper/arch"


def main() -> int:
    s = Suite("qwen4_router_fused_ahead")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    doorbell = (SRC / "runtime/doorbell.hpp").read_text(encoding="utf-8")
    fused_h = (SRC / "experts/router_fused.hpp").read_text(encoding="utf-8")
    fused_cu = (SRC / "experts/router_fused.cu").read_text(encoding="utf-8")
    layout = (SRC / "model/qwen4_layout.hpp").read_text(encoding="utf-8")

    # The arm: exact 1 only, default off, read once.
    s.check("bool router_fused_ahead_on()" in moe, "the ahead arm is one helper in moe.cpp")
    s.check('std::getenv("HYPER_QWEN4_ROUTER_FUSED_AHEAD")' in moe, "the arm is an env arm")
    s.check("v[0] == '1' && v[1] == '\\0'" in moe, "only an explicit 1 arms it")

    # Arm off is today's path: the fused success block returns before any scores statement.
    s.check("if (!router_fused_ahead_on()) return;" in moe, "arm off keeps the fused early return")
    s.check("fused_done = true;" in moe, "armed, a landed launch marks the layer routed")

    # The four scores-sequence sites skip exactly when the fused launch landed.
    s.check("if (!fused_done) router_scores(L, n);" in moe, "no second GEMV for the current layer when fused+ahead")
    s.check("if (!fused_done && doorbell::should_publish(" in moe, "no doorbell publish launch when fused+ahead")
    s.check("if (!fused_done && !published && qwen4::prefill_device_route_on()" in moe,
            "no device-route copy when fused+ahead")
    s.check("if (!fused_done && !published && !device_routed) copy2(" in moe,
            "no scores/input copy2 when fused+ahead")

    # Order inside moe_router: fused launch, arm-off return, guarded scores, then the read-ahead tail.
    launch_at = moe.index("router_fused::launch(L.gate_inp.p")
    ret_at = moe.index("if (!router_fused_ahead_on()) return;")
    scores_at = moe.index("if (!fused_done) router_scores(L, n);")
    copy_at = moe.index("if (!fused_done && !published && !device_routed) copy2(")
    ahead_at = moe.index("lin(layers_[(size_t) j].gate_inp, xn_, d, n, xq_);")
    s.check(launch_at < ret_at < scores_at < copy_at < ahead_at,
            "the tail runs after the fused launch and the skipped scores sequence")

    # The read-ahead tail is today's, verbatim, with its own guard: the next gate keeps lin()'s types.
    s.check("if (prefetch_k_ <= 0 || block_pass_ || n > 16) return;" in moe, "the read-ahead guard is unchanged")
    s.check('cudaMemcpyAsync(h_ahead_ + part * 16 * ne, d, (size_t) n * ne * sizeof(float), '
            'cudaMemcpyDeviceToHost, cs(st_))' in moe, "the read-ahead copy stays on st_ after the lin")

    # Refusals by name stay where they always were: the fused gate itself refuses cache bias, dump,
    # block pass, recording and rows past the doorbell cap; the new arm adds no kernel refusal.
    s.check("router_fused::ready(doorbell_, doorbell_block_, n, n_expert_, n_embd_, n_used_, L.gate_inp.type)" in moe,
            "the fused shape/type gate is unchanged")
    s.check("doorbell::should_publish(doorbell_, doorbell_block_, n, block_pass_, recording_, prefetch_k_)" in moe,
            "the publication gate still names block pass, recording and prefetch")
    s.check("opt_.cache_bias <= 0.f && !opt_.dump" in moe, "cache bias and dump still refuse the fused router")
    s.check("(void) prefetch_k;" in doorbell and "return !block_pass && !recording && engaged(s, b, n);" in doorbell,
            "should_publish still ignores prefetch_k_ (the fence orders h_ahead_)")
    s.check("bool launch(const void* gate, uint32_t type, const float* x, float* scores, doorbell::Block& db, int rows,"
            in fused_h, "the fused kernel signature is unchanged (option 2: no ahead matvec in the kernel)")

    # Ordering at the reader: moe()'s fence waits ev_ while a read-ahead was queued, so pool_ahead()
    # never reads h_ahead_ before its copy lands, fused publication or not.
    s.check("(!served || (prefetch_k_ > 0 && !block_pass_ && n <= 16))" in moe,
            "the fence still waits ev_ before the read-ahead is read")

    # The picks chain this relies on, from source: ascending mx, lowest-index ties, same renorm floor
    # and order in the kernel and in route_experts, and the non-finite fallback to host route().
    s.check("mx = s_p[e] > mx ? s_p[e] : mx" in fused_cu, "kernel mx scanned ascending")
    s.check("mx = logits[e] > mx ? logits[e] : mx" in layout, "route_experts mx scanned ascending")
    s.check("6.103515625e-5f" in fused_cu and "6.103515625e-5f" in layout,
            "the renorm floor is the same literal in kernel and host rule")
    s.check("s_cv[k] /= denom" in fused_cu and "w[k] /= denom" in layout,
            "weights are renormalised by their sum in the same order on both sides")
    s.check("LOWEST expert id winning a tie" in fused_h, "the tie rule is pinned in the kernel header")
    s.check("doorbell_block_.h_fb != nullptr && *doorbell_block_.h_fb == 0" in moe,
            "a non-finite probability still falls back to host route()")

    # No other engine learns the arm.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("ROUTER_FUSED_AHEAD" not in text, f"{unit} keeps its own path")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
