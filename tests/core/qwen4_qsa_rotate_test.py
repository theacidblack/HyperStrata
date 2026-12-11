"""tests/core/qwen4_qsa_rotate_test.py - the QSA indexer's Hadamard rotation is wired in one basis.

At q4_0 a 128-wide indexer key's outliers dominate the 4-bit round, so the top-512 block selection
drifts from the f16 oracle.  The fix is the same orthonormal Hadamard the KV cache's --kv-rotate
uses: raw key -> rotate -> quantize, pooled key -> rotate -> quantize, and the query rotated once
before the block loop, so every dot is in the same basis and the score is unchanged in exact
arithmetic.  HYPER_QWEN4_IDX_ROTATE=0 is the control and must run no transform at all.

This is a source-shape test: it reads the three .cu files and the header and pins the order, the
shared transform and the arm.  The end-to-end numbers (top-512 overlap on and off) live in the
hardware test qwen4_qsa_packed_test, which needs a card; this file needs neither a card nor a model.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
QSA = SRC / "attention/qsa"


def region(text: str, name: str) -> str:
    """The text of one function, from its name to its closing brace at column 0."""
    at = text.find(name)
    if at < 0:
        return ""
    end = text.find("\n}\n", at)
    return text[at:] if end < 0 else text[at:end]


def main() -> int:
    s = Suite("qwen4_qsa_rotate")
    hpp = (SRC / "attention/qwen4_qsa.hpp").read_text(encoding="utf-8")
    cache = (QSA / "cache.cu").read_text(encoding="utf-8")
    pool = (QSA / "pool.cu").read_text(encoding="utf-8")
    score = (QSA / "score.cu").read_text(encoding="utf-8")

    # -- the arm: one env read, control 0, default on for q4_0 only.
    s.check("inline bool idx_rotate(QsaCacheFmt fmt)" in hpp, "one function owns the rotation arm")
    s.check("HYPER_QWEN4_IDX_ROTATE" in hpp, "the arm is read from its own variable")
    s.check("if (arm == 0) return false;" in hpp, "0 is the control: no rotation anywhere")
    s.check("return fmt == QsaCacheFmt::kQ4_0;" in hpp,
            "the default is on for q4_0 and off for q8_0 and f16")
    s.check("static const int arm" in hpp, "the environment is read once")

    # -- the order, written once in the header.
    s.check("raw key store" in hpp and "-> rotate -> quantize" in hpp, "the raw order is stated")
    s.check("pooled key" in hpp and "RMSNorm -> RoPE -> rotate -> quantize" in hpp,
            "the pooled order is stated")
    s.check("query" in hpp and "RMSNorm -> RoPE   -> rotate" in hpp, "the query order is stated")
    s.check("mean and an orthonormal transform commute" in hpp,
            "the header states why pooling is before the pooled rotation")

    # -- every path uses the one shared transform, never a second one.
    for name, text in (("cache.cu", cache), ("pool.cu", pool), ("score.cu", score)):
        s.check('#include "kernels/misc/fwht.hpp"' in text, f"{name} uses the engine's one Hadamard")
        s.check("hyper::fwht_head_" in text, f"{name} calls the shared Hadamard, not a copy")

    # -- cache.cu: the raw key is rotated before its f16 / q4_0 / q8_0 pack, in shared memory.
    f16_store = region(cache, "__global__ void qsa_store_raw_kernel(")
    s.check("if (Rot)" in f16_store, "the f16 raw store has the rotation arm")
    s.check(f16_store.find("fwht_head_shared") < f16_store.find("= f2h(sh[d])"),
            "the f16 raw key is rotated before it is packed")
    packed_store = region(cache, "__global__ void qsa_store_raw_packed_kernel(")
    s.check("if (Rot)" in packed_store, "the packed raw store has the rotation arm")
    pack_at = min(x for x in (packed_store.find("reinterpret_cast<int8_t*>(key)"),
                              packed_store.find("key[b * 16 + lane]")) if x >= 0)
    s.check(packed_store.find("fwht_head_shared") < pack_at,
            "the packed raw key is rotated before the q4_0/q8_0 quantiser sees it")
    s.check("idx_rotate(fmt)" in cache and "idx_rotate(QsaCacheFmt::kF16)" in cache,
            "cache.cu derives the arm from the cache format")

    # The query kernel must not rotate: the score kernel does it once per row, so a second rotation here
    # would put the query in the wrong basis.
    query_kernel = region(cache, "__global__ void qsa_query_kernel(")
    s.check("fwht" not in query_kernel, "qsa_query_f16 does not rotate the query (the score kernel does)")

    # -- pool.cu: un-rotate the mean before the norm (the raw rows are stored rotated), then rotate the
    #    finished pooled key after the RoPE and before the pack.
    pool_f16 = region(pool, "__global__ void qsa_pool_f16_kernel(")
    s.check(pool_f16.count("fwht_head_shared") == 2, "the f16 pool un-rotates the mean and rotates the key")
    s.check(pool_f16.find("fwht_head_shared") < pool_f16.find("qsa_rms_inv(sh[0]"),
            "the f16 pool un-rotates the mean before the RMSNorm")
    s.check(pool_f16.find("qsa_rope_partial") < pool_f16.rfind("fwht_head_shared") <
            pool_f16.find("= f2h(sh[d])"),
            "the f16 pool rotates the pooled key after the RoPE and before the pack")
    pool_packed = region(pool, "__global__ void qsa_pool_packed_kernel(")
    s.check(pool_packed.count("fwht_head_shared") == 2, "the packed pool un-rotates the mean and rotates the key")
    s.check(pool_packed.find("qsa_rope_partial") < pool_packed.rfind("fwht_head_shared") <
            pool_packed.find("reinterpret_cast<int8_t*>(key)"),
            "the packed pool rotates the pooled key after the RoPE and before the quantiser")

    # -- score.cu: the query is rotated once, before the block loop, in every arm.
    score_arms = {
        "qsa_score_f16_kernel": "for (int b = blk_lo;",
        "qsa_score_f16_warp_kernel": "for (int b = blk_lo;",
        "qsa_score_f16_window_kernel": "for (int b = wlo;",
        "qsa_score_f16_keystat_kernel": "for (int b = blk_lo;",
        "qsa_score_packed_window_kernel": "for (int b = wlo;",
        "qsa_score_packed_warp_kernel": "for (int b = blk_lo;",
    }
    for fn, loop in score_arms.items():
        body = region(score, f"__global__ void {fn}(")
        s.check(body != "", f"{fn} is present")
        s.check("if (rot)" in body, f"{fn} has the rotation arm")
        s.check(body.find("hyper::fwht_head_") < body.find(loop),
                f"{fn} rotates the query before its block loop")
        s.check(body.count("fwht_head_warp<4>") <= 1 and body.count("fwht_head_shared") <= 1,
                f"{fn} rotates the query once")
    s.check("idx_rotate(fmt)" in score and "idx_rotate(QsaCacheFmt::kF16)" in score,
            "score.cu derives the arm from the cache format")

    # -- the saved cache carries the basis its run was in, and a resume compares it before reading anything.
    conv = (SRC / "cache/conversations.hpp").read_text(encoding="utf-8")
    q4hpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    s.check("uint64_t idx_basis;" in conv, "the session header carries the indexer cache's basis")
    s.check("qsa_idx_basis(qopt_.idx_fmt)" in q4hpp,
            "the basis a run writes is its rotation arm's decision for its indexer format")
    s.check("head.idx_basis = 0;" in conv, "a session file without the field is the pre-rotation basis 0")
    at = conv.find("Restored read_start(")
    basis_at = conv.find("if ((uint64_t) e_.indexer_basis() != head.idx_basis)", at)
    read_at = conv.find("get(in.seq.data()", at)
    s.check(0 <= at < basis_at < read_at,
            "the basis is compared before a token, a state or a row is read")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
