"""tests/core/qwen4_kv_rotate_test.py - Qwen4 stores its KV in the Hadamard basis, as its preset says.

`--kv-rotate` turns every head by the orthonormal Hadamard matrix before it is stored, so a head's
outlier channels spread over the dimensions and the q4_0 per-block scale fits the values.  Qwen3.6
and Flint wire it; Qwen4 did not: K and Q left `head_norm_rope()` plain, V was stored plain, and the
attention gate never turned the output back.  The shipped preset said "rotated heads" while the
engine ran plain.

Source-shape test, no card and no model.  It fails when any of the four sites loses the flag.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
KERNELS = DEV / "src/hyper"
ARCH = DEV / "src/hyper/arch"


def main() -> int:
    s = Suite("qwen4_kv_rotate")
    kernels_cu = (KERNELS / "kernels.cu").read_text(encoding="utf-8")
    # model/qwen4.cpp was split (2026-12-09): attn_store() is model/attend_store.cpp, attn() is model/attend.cpp.
    # The split also added a thin attn_store() wrapper, so slice the real 5-argument body.
    attn_store_cpp = (SRC / "model/attend_store.cpp").read_text(encoding="utf-8")
    attn_cpp = (SRC / "model/attend.cpp").read_text(encoding="utf-8")

    # The shared primitives already carry the switch.
    s.check("bool rotate)" in kernels_cu, "head_norm_rope() takes the fused rotate flag")
    s.check("fwht_head_warp_shared(head, dim)" in kernels_cu, "the flag turns the head in the same launch")
    s.check("int rot" in kernels_cu or "int vrot" in kernels_cu or "rot)" in kernels_cu,
            "store_q4() takes the fused V rotation")

    store = attn_store_cpp[attn_store_cpp.index(
        "void Qwen4::attn_store(Block& B, int64_t pos, int n, const int32_t* axes"):]
    store = store[: store.index("\n}\n")]
    s.check(store.count("opt_.kv_rotate") >= 2,
            "attn_store() passes the flag to K's norm and names the V rotation")
    s.check("const int vrot = opt_.kv_rotate ? head_dim_ : 0;" in store,
            "the V store's rotation width follows the flag")
    s.check(store.count("vrot)") >= 3,
            "every store arm (q8_0, q4_0, fp16) rotates V")

    attn = attn_cpp[attn_cpp.index("void Qwen4::attn(Block& B, int64_t pos, int n)"):]
    attn = attn[: attn.index("\n}\n")]
    s.check("opt_.kv_rotate);" in attn,
            "the query is turned in head_norm_rope()")
    s.check("mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_, opt_.kv_rotate);"
            in attn,
            "the gate turns the attention output back, fused")

    # The other two arches keep their own call sites; this change must not touch them.
    for unit in ("qwen35.cpp", "flint.cpp"):
        text = (ARCH / unit.split(".")[0] / "model" / unit).read_text(encoding="utf-8")
        s.check("opt_.kv_rotate" in text, f"{unit} still wires the rotation")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
