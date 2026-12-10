"""A phase-swap eviction nulls expert slots; the grouped slots launch must never see a null.

Fails on revert: without the compaction in moe.cpp, a null slot is skipped mid-group while m
still counts it, leaving null w/x/y pointers for native_mmvq_slots (0xC0000005, 2026-12-10).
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
    alloc = (DEV / "src/hyper/arch/qwen4/runtime/engine/load/alloc.cpp").read_text(encoding="utf-8")

    s.has(moe, "dropped %d evicted cached experts", "moe compacts evicted slots before the group loop")
    s.check(moe.index("dropped %d evicted cached experts") < moe.index("for (int i0 = 0; i0 < n_cached;"),
            "compaction runs before the group loop")
    s.has(moe, "(n_layer_ + 1) * n_expert_", "host slot-row table includes block 40")
    s.has(alloc, "(n_layer_ + 1) * n_expert_", "device slot-row table includes block 40")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
