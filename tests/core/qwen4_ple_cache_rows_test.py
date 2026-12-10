"""tests/core/qwen4_ple_cache_rows_test.py - the PLE row-cache rows arm: HYPER_QWEN4_PLE_CACHE_ROWS.

The upstream engine adds its own row-count env (no number stated there).  Our faithful
equivalent is the row-count form of the one real bound: the 8-way row cache's byte budget, whose single
allocation site is `Impl::cache_init(cache_bytes)` in the reader, called once from `open_impl` with the
passed budget (608 MiB default `kPleDefaultCacheBytes`, or --ple-cache-mb / HYPER_QWEN4_PLE_CACHE_MB).

Unset, zero or negative is today's budget byte-for-byte.  N > 0 wins over the passed budget, converted
at the loaded table's stride and clamped to `kPleDefaultCacheBytes` - today's default allocation - so
the arm can shrink the cache and grow it only up to the allocation the default already makes.  It
allocates nothing itself and touches neither fixed-size bound: the positioned-read I/O slab stays
`kPlePagesInFlight` slots and the block chunk stays `kPleChunkRows`.  The table is never resident.

Source-shape only: no card, no model, no build.  Fails when the arm, its clamp, its bound site, its
fallback or either registration row (--defaults, --help) is lost.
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
    s = Suite("qwen4_ple_cache_rows")
    ple_hpp = (SRC / "ple/qwen4_ple.hpp").read_text(encoding="utf-8")
    reader = (SRC / "ple/reader/qwen4_ple_reader.cpp").read_text(encoding="utf-8")
    loader = (SRC / "model/loader.cpp").read_text(encoding="utf-8")
    header = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- census: the three bounds the arm sits beside are unchanged.
    s.has(ple_hpp, "inline constexpr int kPleChunkRows = 512;",
          "the block chunk bound is the one the reader already had")
    s.has(ple_hpp, "inline constexpr int kPlePagesInFlight = 16384;",
          "the in-flight page bound is the one the reader already had")
    s.has(ple_hpp, "inline constexpr size_t kPleDefaultCacheBytes = size_t(608) << 20;",
          "the default row-cache budget is unchanged")
    s.has(ple_hpp, "static constexpr int queue_depth() { return kPlePagesInFlight; }",
          "queue_depth still reports the fixed in-flight bound")

    # --- provenance and the rows arithmetic at the FACTS stride.
    s.has(ple_hpp, "HYPER_QWEN4_PLE_CACHE_ROWS: the row-count form", "the upstream arm is named beside ours")
    s.has(ple_hpp, "#625 cb9df96", "the upstream merge is named beside ours")
    s.has(ple_hpp, "inline constexpr size_t kPleCacheEntryBytesFacts = 4 + (size_t) kPleRowBytes;",
          "one cache entry is the 4-byte key plus one raw row, as Impl::entry_bytes")
    s.has(ple_hpp,
          "inline constexpr size_t kPleDefaultCacheRows = kPleDefaultCacheBytes / kPleCacheEntryBytesFacts;",
          "the default rows constant is derived from the default budget, not a second literal")
    s.eq((608 << 20) // 76, 8388608, "at the FACTS stride the default budget buys 8388608 rows")
    s.eq(8388608 * 76, 608 << 20, "the default rows cost exactly the default budget at the FACTS stride")

    # --- the clamp helper: off returns 0, on is clamped to today's default allocation before multiplying.
    s.has(ple_hpp, "inline size_t ple_cache_bytes_for_rows(int64_t rows, int64_t stride) {",
          "the clamp helper exists beside the budgets it clamps between")
    s.has(ple_hpp, "    if (rows <= 0 || stride <= 0) return 0;",
          "off (rows <= 0) or an invalid stride returns 0: the caller keeps its passed budget")
    s.has(ple_hpp, "    const size_t max_rows = kPleDefaultCacheBytes / entry;",
          "the hard maximum is today's default budget at this stride")
    s.has(ple_hpp, "    return (want < max_rows ? want : max_rows) * entry;",
          "the result is clamped before the multiply, so it can never exceed the default budget")
    hstart = ple_hpp.index("inline size_t ple_cache_bytes_for_rows(")
    helper = ple_hpp[hstart:ple_hpp.index("\n}\n", hstart)]
    s.lacks(helper, "kPlePagesInFlight", "the clamp helper does not touch the in-flight page bound")
    s.lacks(helper, "alloc", "the clamp helper allocates nothing")

    # --- the one real bound site: open_impl applies the arm once, before cache_init, and nowhere else.
    s.eq(reader.count('std::getenv("HYPER_QWEN4_PLE_CACHE_ROWS")'), 1,
         "the arm is read once, at open")
    s.has(reader, "const long long rows_req = rows_env != nullptr ? std::atoll(rows_env) : 0;",
          "unset reads as 0, the off value")
    s.has(reader, "        if (rows_req > 0) {", "only a positive request arms the conversion")
    s.has(reader, "ple_cache_bytes_for_rows((int64_t) rows_req, row_bytes)",
          "the conversion uses this table's own stride")
    s.has(reader, "                cache_bytes = rows_bytes;",
          "the arm replaces the passed budget only inside the positive branch")
    s.eq(reader.count("im.cache_init(cache_bytes);"), 1,
         "there is exactly one row-cache allocation site")
    arm = reader[reader.index('std::getenv("HYPER_QWEN4_PLE_CACHE_ROWS")'):
                 reader.index("im.cache_init(cache_bytes);")]
    s.check(arm.index("cache_bytes = rows_bytes;") < len(arm),
            "the arm is applied on the way to cache_init, not after it")
    s.lacks(arm, "kPlePagesInFlight", "the arm does not move the in-flight page bound")
    s.lacks(arm, "alloc_page_aligned", "the arm does not touch the I/O slab allocation")

    # --- fallback identical: the passed budget path is untouched when the arm is off.
    s.has(loader, "if (v > 0) qopt_.ple_cache_bytes = (size_t) v << 20;",
          "HYPER_QWEN4_PLE_CACHE_MB still seeds the passed budget")
    s.has(header, "size_t ple_cache_bytes = qwen4::kPleDefaultCacheBytes;",
          "the unset default is still the 608 MiB budget")
    s.has(reader, "void PleTable::Impl::cache_init(size_t budget_bytes) {",
          "cache_init keeps its one budget parameter")
    s.has(reader, "    keys.assign(slots_n, kEmptyKey);",
          "cache_init allocation site: keys sized by the budget")
    s.has(reader, "    raw.assign(slots_n * (size_t) stride(), 0);",
          "cache_init allocation site: raw rows sized by the budget")

    # --- the fixed scratch the arm must not grow: pinned allocations stay as they were.
    s.has(reader, "im.buf_mem = alloc_page_aligned((size_t) kPlePagesInFlight * kSlotBytes);",
          "the I/O slab is still kPlePagesInFlight slots")
    s.has(reader, "im.slots.resize((size_t) kPlePagesInFlight);",
          "the completion slots are still kPlePagesInFlight")
    s.has(reader, "im.req_off.resize((size_t) kPlePagesInFlight);",
          "the request arrays are still kPlePagesInFlight")

    # --- registration: --defaults row (value 0 = off) and --help line, same change.
    s.has(defaults, "inline constexpr long long kEnvPleCacheRowsDefault = 0;",
          "the printed default is off")
    s.has(defaults, "inline std::string default_ple_cache_rows(const Args&)",
          "the --defaults reader exists")
    s.has(defaults, '{"ple-cache-rows", default_ple_cache_rows,',
          "the arm has a --defaults row")
    s.check(defaults.count("HYPER_QWEN4_PLE_CACHE_ROWS") >= 2,
            "the --defaults row names the arm it prints")
    s.has(main_cpp, "HYPER_QWEN4_PLE_CACHE_ROWS", "the arm has a --help line")
    s.has(main_cpp, "clamped to the 608 MiB default budget",
          "the --help line states the clamp")

    # --- no other unit learned the name.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("PLE_CACHE_ROWS" not in text, f"{unit} keeps its own cache bounds")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
