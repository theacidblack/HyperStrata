"""A phase-swap eviction nulls expert slots; no grouped expert launch may see a null.

Fails on revert:
- without the compaction in moe.cpp, a null slot is skipped mid-group while m still counts it,
  leaving null w/x/y pointers for native_mmvq_slots (0xC0000005, 2026-12-10);
- without the prompt guard in rows.cpp, a slot that reaches a cached class run is handed to
  mmq_->mul, the same 0xC0000005 on the first long prompt read (2026-12-11).  The guard tests
  the slot's whole extent against the mapped arena, because the run list already dropped the
  null entries: the surviving fault is a NON-NULL slot in VRAM a cut unmapped;
- without the post-cut extent sweep in shrink_cache(), a layer the cut scan skips keeps such a
  slot and it faults inside a kernel with no name attached.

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

    # prompt grouped path (2026-12-11): a slot a run would hand to MMQ is tested by its extent, not by nullness,
    # because chan_ already dropped the nulls and the surviving fault is a NON-NULL slot in unmapped VRAM
    s.has(rows, "const uintptr_t slot_hi = slot_lo + arena_.mapped;",
          "moe_rows bounds every cached run's slot by the mapped arena")
    s.has(rows, "has no mapped slot during the prompt run", "moe_rows names the layer and expert it refuses")
    s.check(rows.index("has no mapped slot during the prompt run") < rows.index("mmq_->mul(slot_of(r.j)"),
            "the prompt slot guard runs before the first cached class launch")

    # the card slot table is a cache of pointers: a shrink invalidates it
    s.has(shrink, "if (!h_slots_.empty()) h_slots_.clear();", "shrink_cache drops the card slot-table mirror")
    s.check(shrink.index("h_slots_.clear()") > shrink.index("vmm_unmap(arena_, cut);"),
            "the mirror is dropped after the cut, when the slots have moved")

    # ...and the cut itself may not leave a slot pointing into VRAM it unmapped
    s.has(shrink, "lie past the cut, dropped", "shrink_cache drops and names slots left past the cut")
    s.has(shrink, "L.slot_bytes > (size_t) (slot_hi - at)", "the post-cut sweep tests a slot's whole extent")
    s.check(shrink.index("lie past the cut, dropped") > shrink.index("vmm_unmap(arena_, cut);"),
            "the post-cut sweep runs after vmm_unmap, so arena_.mapped is the surviving size")
    s.has(shrink, "HYPER_QWEN4_SLOT_TRACE", "shrink_cache names the slots it drops behind an arm")

    # slot-row tables sized for block 40
    s.has(moe, "(n_layer_ + 1) * n_expert_", "host slot-row table includes block 40")
    s.has(alloc, "(n_layer_ + 1) * n_expert_", "device slot-row table includes block 40")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
