"""tests/core/qwen4_attn_wiring_test.py - the sparse attention call may not leave attn() early.

`Qwen4::attn` writes the attention branch in three steps: the K/V store and the indexer, the
selected-block attention kernel, then the gate (`mul_sigmoid`) and the output projection
(`lin(B.wo_attn, ...)`).  Every kernel arm chooses only the middle step.  On 2026-12-06 the split
arm returned from the function after its kernel, so the gate and the projection never ran: the text
was garbage above the sparse threshold while every kernel test passed.  This test holds the wiring:
the function has no early exit, and the gate and the projection are there.

Source-shape test, no card and no model.  It fails when the early return is put back.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
# attn() moved to model/attend.cpp when model/qwen4.cpp was split (2026-12-09).
SOURCE = DEV / "src/hyper/arch/qwen4/model/attend.cpp"


def function_body(text: str, signature: str) -> str:
    """The braced body of the first function whose definition starts with `signature`."""
    start = text.index(signature)
    brace = text.index("{", start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1 : i]
    raise ValueError(f"unterminated body for {signature}")


def main() -> int:
    s = Suite("qwen4_attn_wiring")
    body = function_body(SOURCE.read_text(encoding="utf-8"), "void Qwen4::attn(Block& B,")

    # The three arms name one kernel call each; none of them may end the function.
    s.check("attend_flash_q4_split(" in body, "attn() calls the split sparse kernel")
    s.check("attend_flash_q4(" in body, "attn() calls the one-launch sparse kernel")
    s.check("attend_mask_q4(" in body, "attn() calls the mask sparse kernel")
    # Every KV format has both arms: q8_0 and fp16 used to fall back to dense attention above the
    # budget, and the run was refused instead of working (owner, 2026-12-06).
    s.check("attend_mask_q8(" in body and "attend_flash_q8(" in body, "attn() wires the q8_0 sparse arms")
    s.check("attend_mask_f16(" in body and "attend_flash_f16(" in body, "attn() wires the fp16 sparse arms")
    s.check("attend_flash_q8_split(" in body and "attend_flash_f16_split(" in body,
            "attn() wires the q8_0 and fp16 split arms")
    s.check("return;" not in body[body.find("attend_flash_q4_split("):body.find("mul_sigmoid(att_")],
            "attn() has no early return between the kernel and the gate")

    # The gate and the output projection follow the kernel: the branch is not written without them.
    gate = body.find("mul_sigmoid(att_")
    proj = body.find("lin(B.wo_attn,")
    split = body.find("attend_flash_q4_split(")
    s.check(gate >= 0, "attn() applies the attention gate")
    s.check(proj >= 0, "attn() runs the output projection")
    s.check(split >= 0 and gate > split and proj > split, "the gate and the projection follow the kernel")
    # The load-time refusal is gone with the last format-only missing kernel.
    source = SOURCE.read_text(encoding="utf-8")
    s.check("qsa_sparse_kv_problem" not in source, "no KV format is refused for the sparse indexer")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
