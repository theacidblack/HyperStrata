"""tests/core/qwen4_gemv_group_test.py - decode expert grouping and the Strata persistent lane.

Two 2026-12-10 ships, source-shape only (no card, no model):

1. Grouped decode slots launch. moe.cpp clamped the entry group to rows_ (1 at decode), so
   native_mmvq_slots (m>1) never fired and each of a token's 8 cached experts took its own
   gate/up + act + quantize + down launches - the 87 GB/s wall. The group buffers g_/h_/q8_
   are now sized by ENTRIES (rows_ x n_used_) in alloc.cpp, and per_eff is the unclamped
   group size; HYPER_QWEN4_GEMV_GROUP=1 stays the per-entry control.

2. The Strata persistent MoE layer (k_fused, ported in kernels/moe/moe_persistent.cu) wired
   into the same cached-expert route behind HYPER_QWEN4_MOE_PERSISTENT: one launch for the
   whole group, refusals keep the sequence below byte for byte.

Plus the batch-slot token emit in serve.cpp (emit_bt_line: one fd write, no printf per token).

Fails when the rows_ clamp returns, when the entry-sized buffers shrink back, when the
persistent branch or its scratch goes, or when the BT printf comes back.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_gemv_group")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    alloc = (SRC / "runtime/engine/load/alloc.cpp").read_text(encoding="utf-8")
    serve = (SRC / "runtime/cli/serve.cpp").read_text(encoding="utf-8")
    pers_hpp = (SRC / "kernels/moe/moe_persistent.hpp").read_text(encoding="utf-8")

    # --- 1. the group is sized by entries, and nothing clamps it to rows_ any more.
    s.has(alloc, "const size_t ent = n * (size_t) (n_used_ > 0 ? n_used_ : 1);",
          "g_/h_ are sized by entries (rows_ x n_used_)")
    s.has(alloc, "g_ = fbuf(ent * ent_ff);", "gate/up rows hold a whole group")
    s.has(alloc, "h_ = fbuf(ent * ent_ff);", "activated rows hold a whole group")
    s.has(alloc, "q8_ = dmalloc(n * (size_t) (n_used_ > 0 ? n_used_ : 1) * kernels::native_q8_1_bytes",
          "the Q8_1 image holds a row an entry")
    s.lacks(moe, "const int per_eff = per > rows_ ? rows_ : per;",
            "the rows_ clamp that starved the slots launch at decode is gone")
    s.has(moe, "const int per_eff_real = per < 1 ? 1 : per;",
          "the group size is the arm's, bounded only by the cached list")
    s.has(moe, 'kernels::native_mmvq_slots((int) L.gu_type, gate_up, m, n_embd_, gu_rows, st_)',
          "the slots launch takes the group")

    # --- 2. the persistent lane: arm, scratch, table reuse, sum source.
    s.has(moe, '#include "kernels/moe/moe_persistent.hpp"', "the persistent header is included")
    s.has(moe, "qwen4::moe_persistent_on()", "the arm gates the branch")
    s.has(moe, "qwen4::moe_persistent_supported(n_embd_, n_ff_exp_, (uint32_t) L.gu_type, (uint32_t) L.d_type)",
          "only the IQ4_XS/Q5_K shape is taken; everything else keeps today's sequence")
    s.has(moe, "if (qwen4::moe_persistent_launch(pa, st_)) {", "one persistent launch a group")
    s.has(moe, "pa.ent_slot = d->ent_slot;", "entries reuse the fused pair's group table")
    s.has(moe, "pa.ctr = ps.ctr;", "the device work queue rides the persistent scratch")
    s.has(moe, "sum.x[k] = pers_out != nullptr ? pers_out + (size_t) j * e_row : down.y[j];",
          "the reduction reads the persistent down rows when the lane ran")
    s.has(moe, "cudaDevAttrMultiProcessorCount", "the grid is sized by the card's SM count")
    s.has(pers_hpp, "inline bool moe_persistent_on()", "the arm reader exists (on by default)")
    s.has(pers_hpp, "kMoePersistentCtasPerSm = 4", "the grid multiplier is Strata q4_moe.cu's measured default")
    mmvq = (SRC / "kernels/native/native_mmvq.cu").read_text(encoding="utf-8")
    s.has(mmvq, "__launch_bounds__(WARPS * WARP, (ROWS <= 2 ? 2 : 1))\n__global__ void native_mmvq_slots_warp_kernel",
          "the warp slots kernel carries an occupancy floor like the block kernel")

    # --- 2b. experts policy: the Strata ADAPT_FETCH refusal gate (HYPER_QWEN4_EXPERT_FETCH).
    evict = (SRC / "experts/policy/evict.cpp").read_text(encoding="utf-8")
    admit = (SRC / "experts/policy/admit.cpp").read_text(encoding="utf-8")
    value_cpp = (SRC / "experts/policy/value.cpp").read_text(encoding="utf-8")
    s.has(value_cpp, 'std::getenv("HYPER_QWEN4_EXPERT_FETCH")', "the fetch arm is read")
    s.has(evict, "if (!fetch_armed() && serve_on_cpu(in) && !staged(out)) return false;",
          "v1 swap_wins refuses a CPU-cheap expert only while fetch is off")
    s.has(admit, "if (!fetch_armed() && serve_on_cpu(in) && !staged(out)) return false;",
          "first_touch_wins carries the same fetch gate")
    s.lacks(evict, "if (serve_on_cpu(in) && !staged(out)) return false;",
            "no ungated refusal remains in evict.cpp")

    # --- 3. the slot emit: fd write, no printf a token.
    s.has(serve, "inline void emit_bt_line(size_t slot, int32_t id)", "emit_bt_line exists")
    s.has(serve, "emit_bt_line(which[i], id);", "slot tokens go through the fd-write emit")
    s.lacks(serve, 'std::printf("BT %zu %d\\n"', "no printf per slot token")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
