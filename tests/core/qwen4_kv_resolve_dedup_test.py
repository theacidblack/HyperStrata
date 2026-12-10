"""tests/core/qwen4_kv_resolve_dedup_test.py - the host KV tier's selection pass is O(1) a block.

Why this file exists.  With the KV on the host, every attention row runs one KvTier::resolve()
a layer, and resolve() walked the QSA selection (513 blocks) twice while deduplicating it: once in
PageTable::begin_call and once in its own claim loop, each by comparing every id against all
earlier ids.  That is 2 x 513 x 512 / 2 = 262,656 comparisons a row a layer, about 2.9 million a
row at this model's 11 QSA layers, and tens of billions over a 12k prefill - all on the attention
path, which is the measured host-KV prefill cost (load.cpp:854: 396 t/s host against 835 t/s VRAM).

The fix: PageTable keeps a per-(seq, block) stamp (seen_) plus a pass counter (tick_).  new_pass()
begins a pass and first_seen() answers "not yet in this pass" in O(1).  Both call sites use it, so
the arithmetic is unchanged - the same distinct blocks are scored, in the same order, with the same
hits/misses/claims - and only the duplicate test changes from a scan to a stamp.

What this file protects:

- the O(1) pass exists (new_pass / first_seen, seen_ / tick_) and is used by BOTH call sites;
- no per-id scan of earlier ids is left on the normal path;
- the two refused shapes (a sequence outside the table, an id outside the table) keep their exact
  counting rule, since those are the shapes where a stamp cannot answer;
- the async-ahead restructure is still NOT claimed: the in-call prefetch TODO and the per-call
  pin lifetime stay, so this file cannot pass by pretending the gather was made asynchronous.

Source-shape test: no card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_kv_resolve_dedup")
    pt_hpp = (SRC / "cache/kv_host/page_table.hpp").read_text(encoding="utf-8")
    pt_cpp = (SRC / "cache/kv_host/page_table.cpp").read_text(encoding="utf-8")
    tier = (SRC / "cache/kv_host/kv_tier.cpp").read_text(encoding="utf-8")
    attend = (SRC / "model/attend.cpp").read_text(encoding="utf-8")

    # --- the pass exists and is declared where the selection walk lives.
    s.has(pt_hpp, "void new_pass();", "the pass starter is declared")
    s.has(pt_hpp, "bool first_seen(int block, int seq = 0);", "the O(1) duplicate rule is declared")
    s.has(pt_hpp, "std::vector<unsigned int> seen_;", "a per-(seq, block) stamp backs it")
    s.has(pt_hpp, "unsigned int tick_ = 0;", "a pass counter distinguishes the passes")
    s.has(pt_cpp, "void PageTable::new_pass() {", "the pass starter is defined")
    s.has(pt_cpp, "bool PageTable::first_seen(int block, int seq) {",
          "the O(1) duplicate rule is defined")
    s.has(pt_cpp, "if (mark == tick_) return false;", "a matching stamp is the duplicate")
    s.has(pt_cpp, "mark = tick_;", "a first sight stamps the pass")
    s.has(pt_cpp, "std::fill(seen_.begin(), seen_.end(), 0u);",
          "reset() clears the stamps (tick wrap does too)")
    s.has(pt_cpp, "tick_ = 0;", "reset() restarts the pass counter")

    # --- begin_call's hot path stamps; the quadratic pass is gone from it.
    begin_at = pt_cpp.index("int PageTable::begin_call(")
    begin = pt_cpp[begin_at:pt_cpp.index("int PageTable::claim(", begin_at)]
    s.has(begin, "if (!first_seen(block, seq)) continue;",
          "begin_call scores each distinct in-range block once, in O(1)")
    s.has(begin, "new_pass();", "begin_call begins its own pass")

    # --- resolve()'s claim walk takes its own pass and stamps too (begin_call's pass is spent).
    res_at = tier.index("int KvTier::resolve(")
    resolve = tier[res_at:tier.index("Stats KvTier::stats()", res_at)]
    s.has(resolve, "if (sel && n_sel > 0) pt.new_pass();",
          "resolve starts its own pass after begin_call's")
    s.has(resolve, "if (!pt.first_seen(b, 0)) continue;",
          "the claim walk's duplicate rule is the same O(1) stamp")
    s.lacks(resolve, "for (int j = 0; j < k; ++j)",
            "resolve no longer compares each id against all earlier ids")

    # --- the two refused shapes keep their exact counting, because a stamp cannot answer them.
    s.has(pt_cpp, "const bool seq_ok = seq >= 0 && seq < seqs_;",
          "a sequence outside the table is still recognised")
    s.has(pt_cpp, "if (!seq_ok) {", "the refused sequence keeps the plain duplicate rule")
    s.check(pt_cpp.count("for (int j = 0; j < k; ++j)") == 2,
            "the only remaining earlier-id scans are the two refused-shape fallbacks")
    s.has(begin, "An id outside the table is not stamped",
          "the out-of-range rule is named, not silently dropped")
    s.has(begin, "++misses_;", "an out-of-range id is still one miss, once")

    # --- the arithmetic contract of begin_call is unchanged: same buckets, same sum.
    s.has(begin, "if (st.res == Res::Vram && st.slot >= 0) {", "a VRAM hit is still tested the same way")
    s.has(begin, "} else if (st.res == Res::Ram) {", "a host hit is still counted the same way")
    s.has(begin, "return hits_;", "begin_call still returns the hit count")

    # --- no async claim: the in-call gather TODO and the per-call pin lifetime stay, which is why
    #     async-ahead is still open work rather than something this file may imply is done.
    s.has(attend, "TODO(prefetch-gather): K1 above replaces the copy, not its place in the call",
          "the remaining async-ahead work is still named in the call site")
    s.has(pt_cpp, "void PageTable::end_call() {",
          "the pin lifetime is still per call (async-ahead needs it widened)")
    s.has((SRC / "cache/kv_host/kv_tier.hpp").read_text(encoding="utf-8"),
          "THIS CALL IS HOST CODE AND CANNOT BE CAPTURED IN A CUDA GRAPH",
          "resolve() is still host-only")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
