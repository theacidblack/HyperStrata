"""tests/core/qwen4_router_ahead_test.py - HYPER_QWEN4_ROUTER_AHEAD cannot be built, and is refused.

The arm was to score layer L's router on the card during layer L-1, so the fence at the top of L
would find its scores already on the host.  It cannot keep the model: layer_head() builds the
router's input (xn_, the MoE branch input) with hc_mix() from the residual AFTER L's own attention
write-back (hc_combine_norm_q8), and moe_router() runs on that input last.  The top of layer L-1
holds L-1's input, so scoring L there would change every routed id, weight and their order.  The
lookahead is not short of memory (one layer of scores and its input copy is 72 KiB at a window of
8, and ev_row_ already rings the events); it is short of an input.

Source-shape test, no card and no model.  It fails if the arm stops being refused, if the default
path stops taking the in-order fence, if layer_head's order stops proving the dependency, or if a
second scores buffer appears for a lookahead that cannot exist.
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
    s = Suite("qwen4_router_ahead")
    # The split (2026-12-09): the load refusal moved to runtime/engine/load.cpp, the in-order router
    # event to runtime/engine/decode.cpp, moe() to runtime/engine/experts/moe.cpp, and layer_head()
    # to model/block.cpp.  runtime/engine.cpp keeps the include.
    engine_cpp = (SRC / "runtime/engine.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    load_cpp = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")
    decode_cpp = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    moe_cpp = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    qwen4_cpp = (SRC / "model/block.cpp").read_text(encoding="utf-8")
    rule = (SRC / "runtime/router_ahead.hpp").read_text(encoding="utf-8")

    # The host rule: the schedule is empty by construction, because the input does not exist a
    # layer early, and the reason is a string the refusal carries, not a comment nobody reads.
    s.check("struct RouterAheadStep" in rule, "the lookahead schedule is a host rule")
    s.check("return RouterAheadStep{step, -1};" in rule, "no step queues a router ahead")
    s.check("inline const char* router_ahead_refusal()" in rule, "the refusal reason is the rule's")
    s.check("MoE branch input" in rule, "the reason names the input the router actually reads")

    # The engine reads the arm and refuses it at load by name, before it opens the model.
    s.check('#include "router_ahead.hpp"' in engine_cpp, "the engine uses the host rule")
    s.check('std::getenv("HYPER_QWEN4_ROUTER_AHEAD")' in load_cpp, "the arm is an env arm")
    s.check("va[0] == '1' && va[1] == '\\0'" in load_cpp, "only an explicit 1 turns the arm on")
    s.check('"HYPER_QWEN4_ROUTER_AHEAD is refused: "' in load_cpp, "the refusal names the arm")
    s.check("qwen4::router_ahead_refusal()" in load_cpp, "the refusal carries the rule's reason")
    s.check("qwen4::router_ahead_step(0).next < 0" in load_cpp, "the engine checks no step exists")

    # The dependency, in layer_head's own order: attention -> its write-back -> the MoE branch
    # input -> the router.  The router input cannot exist while the layer below runs.
    start = qwen4_cpp.index("void Qwen4::layer_head(")
    body = qwen4_cpp[start : qwen4_cpp.index("int Qwen4::head_key(", start)]
    attn_at = body.index("hc_mix(r_, L.attn_norm")
    combine_at = body.index("hc_combine_norm_q8(r_, ao_")
    ffn_at = body.index("hc_mix(r_, L.ffn_norm")
    router_at = body.index("moe_router(L, n);")
    s.check(0 <= attn_at < combine_at < ffn_at < router_at,
            "the router input is built after the layer's own attention write-back")

    # The default path is the in-order one: ev_ is recorded after layer_head, and moe() waits on
    # it before it routes.  Nothing else records ev_ for a layer's router.
    s.check('cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router"' in decode_cpp,
            "the in-order path still records the router event after the head")
    fence_at = moe_cpp.index("bool Engine::moe(")
    fence = moe_cpp[fence_at : moe_cpp.index("\n}\n", fence_at)]
    s.check("cudaEventQuery((cudaEvent_t) ev_)" in fence, "moe() still polls the in-order fence")
    s.check('cudaEventSynchronize((cudaEvent_t) ev_)' in fence,
            "moe() still has the blocking in-order fence as its control arm")

    # No second scores buffer was invented for an arm that cannot run: the engine keeps one rl_
    # and one h_rl_, and nothing named after the lookahead.
    s.check("router_ahead" not in engine_hpp, "the engine holds no router-ahead buffer")
    s.check("*rl_ = nullptr" in engine_hpp and "*h_rl_ = nullptr" in engine_hpp,
            "one scores buffer and its one host copy remain")

    # No other engine learns the arm: their behaviour is the one they had.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("QWEN4_ROUTER_AHEAD" not in text and "router_ahead" not in text,
                f"{unit} keeps its own path")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
