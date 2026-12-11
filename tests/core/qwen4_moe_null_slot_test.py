"""A phase-swap eviction nulls expert slots; no grouped expert launch may see a null.

Fails on revert:
- without the compaction in moe.cpp, a null slot is skipped mid-group while m still counts it,
  leaving null w/x/y pointers for native_mmvq_slots (0xC0000005, 2026-12-10);
- without the prompt guard in rows.cpp, a null slot that reaches a cached class run is handed
  to mmq_->mul, the same 0xC0000005 on the first long prompt read (2026-12-11);
- without the slot-table drop in shrink_cache(), the card's d_slots_ row keeps pointers the cut
  moved or unmapped, and a captured graph reads it with no per-element comparison.

Also pins the slot-row tables sized for block 40 (il == n_layer_).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]


def main() -> int:
    s = Suite("qwen4_moe_null_slot")
    moe = (DEV / "src/hyper/arch/qwen4/runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    rows = (DEV / "src/hyper/arch/qwen4/runtime/engine/experts/rows.cpp").read_text(encoding="utf-8")
    shrink = (DEV / "src/hyper/arch/qwen4/runtime/engine/experts/cache_size.cpp").read_text(encoding="utf-8")
    alloc = (DEV / "src/hyper/arch/qwen4/runtime/engine/load/alloc.cpp").read_text(encoding="utf-8")

    # decode grouped path (ab614854d, 2026-12-10)
    s.has(moe, "dropped %d evicted cached experts", "moe compacts evicted slots before the group loop")
    s.check(moe.index("dropped %d evicted cached experts") < moe.index("for (int i0 = 0; i0 < n_cached;"),
            "compaction runs before the group loop")

    # prompt grouped path (2026-12-11): a null slot is refused by name, never launched
    s.has(rows, "if (slot_of(j) == nullptr)", "moe_rows validates every cached run's slot before launch")
    s.has(rows, "has no slot during the prompt run", "moe_rows names the layer and expert it refuses")
    s.check(rows.index("if (slot_of(j) == nullptr)") < rows.index("mmq_->mul(slot_of(r.j)"),
            "the prompt slot guard runs before the first cached class launch")

    # the card slot table is a cache of pointers: a shrink invalidates it
    s.has(shrink, "if (!h_slots_.empty()) h_slots_.clear();", "shrink_cache drops the card slot-table mirror")
    s.check(shrink.index("h_slots_.clear()") > shrink.index("vmm_unmap(arena_, cut);"),
            "the mirror is dropped after the cut, when the slots have moved")

    # slot-row tables sized for block 40
    s.has(moe, "(n_layer_ + 1) * n_expert_", "host slot-row table includes block 40")
    s.has(alloc, "(n_layer_ + 1) * n_expert_", "device slot-row table includes block 40")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
