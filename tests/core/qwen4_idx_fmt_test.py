"""tests/core/qwen4_idx_fmt_test.py - the QSA indexer cache storage is selectable, q4_0 by default.

The indexer cache was f16: 40 MiB a layer at 131072, 440 MiB across the 11 QSA layers.  The file
declares the format PENDING.  q4_0 packs the same 128-wide key into 72 bytes, 11.25 MiB a layer;
q8_0 is 136 bytes; f16 stays.  The knob belongs to Qwen4 alone, so it is seeded from the unit's own
environment and the launcher offers it only on the Qwen4 row.

Source-shape test, no card and no model.  The layout math and byte totals are pinned by
core/qwen4_qsa_test.cpp; this file pins the wiring and the default.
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
    s = Suite("qwen4_idx_fmt")
    qsa_hpp = (SRC / "attention/qwen4_qsa.hpp").read_text(encoding="utf-8")
    qsa_cpp = (SRC / "attention/qwen4_qsa.cpp").read_text(encoding="utf-8")
    qsa_cu = (SRC / "attention/qwen4_qsa.cu").read_text(encoding="utf-8")
    qwen4_hpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    qwen4_cpp = (SRC / "model/qwen4.cpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/main.cpp").read_text(encoding="utf-8")

    # The format enum, the key widths and the default.
    s.check("enum class QsaCacheFmt : int { kF16 = 0, kQ8_0 = 1, kQ4_0 = 2 };" in qsa_hpp,
            "the indexer cache has three formats")
    s.check("inline constexpr QsaCacheFmt kQsaCacheDefault = QsaCacheFmt::kQ4_0;" in qsa_hpp,
            "q4_0 is the indexer's default")
    s.check("inline int qsa_key_bytes(int dim, QsaCacheFmt fmt)" in qsa_hpp,
            "one function owns a key's packed width")
    s.check("QsaCacheLayout qsa_cache_layout_fmt(" in qsa_hpp and "qsa_cache_layout_fmt(" in qsa_cpp,
            "the format-aware layout exists on both sides")

    # Qwen4 owns the knob and seeds it from its own environment, never a shared Options field.
    s.check("qwen4::QsaCacheFmt idx_fmt = qwen4::kQsaCacheDefault;" in qwen4_hpp,
            "the knob lives in Qwen4Options")
    s.check('HYPER_QWEN4_IDX_KV' in qwen4_cpp, "the unit reads HYPER_QWEN4_IDX_KV")
    s.check(qwen4_cpp.count("qopt_.idx_fmt") >= 5,
            "the layout, the store, the pool, the score and the saved row width all use it")
    for call in ("qsa_store_raw_fmt(", "qsa_pool_fmt(", "qsa_score_fmt("):
        s.check(call in qwen4_cpp, f"Qwen4 calls {call[:-1]}")
    s.check("qsa_cache_layout_fmt(opt_.max_context, ratio, qopt_.idx_fmt)" in qwen4_cpp,
            "the allocation is the selected format")

    # The flag is translated to the unit's variable and nothing else.
    s.check('a == "--idx-kv"' in main_cpp and '"HYPER_QWEN4_IDX_KV"' in main_cpp,
            "main.cpp maps --idx-kv to the Qwen4 variable")
    for unit in ("qwen35.cpp", "flint.cpp", "inkling2.cpp"):
        text = (ARCH / unit.split(".")[0] / "model" / unit).read_text(encoding="utf-8")
        s.check("IDX_KV" not in text and "idx_fmt" not in text,
                f"{unit} does not know the indexer format")

    # The packed pool's range is the last block, not the count.  With the count, every launch after
    # the first chunk returned at once, so q4_0 and q8_0 pooled nothing and the model degraded
    # (owner, 2026-12-06).  A recorded launch also needs a grid for the replay, not the capture.
    s.check(": first_block + n_blocks;" in qsa_cu,
            "the packed pool is bounded by the last block, not the count")
    s.check("if (!at && n_blocks <= 0) return;" in qsa_cu,
            "a recorded packed pool still launches when the capture completes no block")
    s.check("const int grid = at ? (rows > 0 ? rows : 1) : n_blocks;" in qsa_cu,
            "a recorded packed pool's grid covers the replay's blocks")

    # One stride for the score rows and the selector that reads them.  The score kernel writes row g at
    # g*score_stride (qwen4_qsa.cu); idx_run used to pass the call's own block count as the stride while
    # the selector kept the room() stride, so in a multi-row prompt every row but the first selected from
    # the wrong scores - in the middle of a prompt, only in some position bands (owner loop report,
    # 2026-12-06).  Both arguments are blocks_room now, and the narrower stride is gone.
    s.check("scored_blocks" not in qwen4_cpp, "idx_run has no second, narrower score stride")
    s.check("(int) blocks_room, gm, pos + r, (int) blocks_room, scale" in qwen4_cpp,
            "the score rows and the selector share the blocks_room stride")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
