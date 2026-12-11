"""tests/core/qwen4_kv_tier_fit_test.py - the load-time KV tier decision.

The engine chooses where a run's KV lives from measured hardware and the run's
(context, sequences), never from a constant for this rig:

  * every sequence's whole-context KV fits beside the dense floor and the VRAM
    reserve -> VRAM resident (today's path);
  * it does not fit in VRAM but fits the measured RAM budget -> the host (RAM)
    tier is armed in the same load;
  * it fits neither -> the existing pinned-host refusal names the shortfall.

Sequences is Options::batch + 1 (--concurrency/--parallel N, --batch N-1); the
owner cap is 8.  An explicit HYPER_KV_HOST / HYPER_KV_HOST_MIB wins both ways,
before autotune.  NVMe is a session park/resume and is not a live tier here.

The KV bytes are the host tier's own per-token figure (K and V only, no indexer)
times context times sequences.  At the reference q4_0 shape that is 6336 bytes a
token: 11 attention layers x 2 x 16 q4_0 blocks x 18 bytes.  All of the numbers
below are arithmetic from those source constants, not a measurement.

Fails when the trade forgets sequences, reads a rig constant, lets env lose to
autotune, drops the named refusal, or when a hard context/sequence cap below 8
appears.  Source-shape and arithmetic only: no card, model, build or run.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def read(rel: str) -> str:
    return (SRC / rel).read_text(encoding="utf-8")


def main() -> int:
    s = Suite("qwen4_kv_tier_fit")
    load = read("runtime/engine/load.cpp")
    layout = read("model/qwen4_layout.hpp")
    meta = read("model/qwen4_meta.hpp")
    unit = read("model/qwen4.cpp")
    main_cpp = read("runtime/cli/main.cpp")
    slab = read("cache/kv_host/kv_slab.hpp")
    attend = read("model/attend.cpp")

    # The decision block, from its comment to the block that follows it.
    start = load.index("// The KV-to-host trade, decided here")
    trade = load[start:load.index("// A guess needs the recurrent layers' state", start)]

    # --- the bytes: the host tier's per-token figure, every sequence, context.
    s.has(trade, "kv_bytes = (unsigned long long) kv_host_bytes_per_token(kv_shape, opt_.kv_format) *",
          "the KV figure is the host tier's own per-token bytes, not the indexer-inclusive one")
    s.has(trade, "(unsigned long long) opt_.max_context * (unsigned long long) seqs;",
          "the KV figure scales with context and sequencing")
    s.has(trade, "int seqs = opt_.batch + 1;", "sequences is the config's concurrency, batch + 1")
    s.has(trade, "if (seqs > 8) seqs = 8;", "the fit clamps to the owner concurrency cap of 8")
    s.lacks(trade, "opt_.batch == 0",
            "the trade is no longer switched off for a multi-sequence run")

    # --- hardware-derived, never this rig.
    s.has(trade, "ck(cudaMemGetInfo(&free_b, &total_b), \"cudaMemGetInfo\");",
          "VRAM total and free come from the measured card")
    s.has(trade, "hw.ram_total = hyper::platform::total_physical_memory();",
          "RAM total comes from the measured machine")
    for rig in ("8GB", "8 GB", "32GB", "32 GB", "8589934592", "34359738368"):
        s.lacks(trade, rig, "the decision names no literal for this rig")

    # --- the tier choice: plan.kv_host > 0 lands the whole run's KV in pinned RAM.
    s.has(trade, "const net_load::Plan plan = net_load::plan_memory(hw, needs);",
          "the decision reuses the live sizing policy")
    s.has(trade, "if (plan.kv_host > 0 ||", "the fit policy's host answer is the trigger")
    s.has(trade, "opt_.kv_host_mib = 1;", "a host decision arms the same field HYPER_KV_HOST arms")

    # --- explicit env wins, before autotune.
    s.has(trade, "const bool hand_kv = opt_.kv_host_mib > 0 || std::getenv(\"HYPER_KV_HOST\") != nullptr ||",
          "an explicit host-KV value is recognised before the trade")
    s.has(trade, "std::getenv(\"HYPER_KV_HOST_MIB\") != nullptr;", "the MiB form is recognised too")
    s.has(trade, "if (!arm_off && !hand_kv &&", "an explicit value or the disarm skips autotune")
    s.check(trade.index("const bool hand_kv") < trade.index("if (!arm_off && !hand_kv"),
            "the hand value is read before the trade decides")

    # --- the RAM budget and its named refusal are the existing ones.
    gstart = load.index("// The host KV tier pins every sequence's whole context at load")
    guard = load[gstart:load.index("    alloc();", gstart)]
    s.has(guard, "const size_t per_token = kv_host_bytes_per_token(kv_shape, opt_.kv_format);",
          "the RAM guard sizes the same per-token bytes")
    s.has(guard, "const unsigned long long wanted = (unsigned long long) per_token *",
          "the RAM guard's wanted bytes are per-token x context x sequences")
    s.has(guard, "const size_t free_ram = avail > margin ? avail - margin : 0;",
          "the RAM budget is measured free memory less the existing margin")
    s.has(guard, "if (wanted > (unsigned long long) free_ram)",
          "beyond the RAM budget the run is refused")
    s.has(guard, "\"the host KV tier: \"", "the refusal names the host KV tier")
    s.has(guard, "\" bytes of RAM are free after a 2048 MiB margin; the largest context that fits at \"",
          "the refusal names the measured shortfall and the fit context")

    # --- the source arithmetic behind 6336 bytes a token (q4_0, reference shape).
    s.has(layout, 'expect("attention.head_count_kv", v, 2)', "2 attention KV heads")
    s.has(layout, 'expect("attention.key_length", v, 256)', "head width 256")
    s.has(layout, "///< 11 full-attention blocks, block 40 among them", "11 attention layers")
    s.has(layout, "return values > 0 ? (uint64_t) ((values + 31) / 32) * 18 : 0;",
          "q4_0 is 32 values in 18 bytes")
    n_kv, head_dim, n_attn, block_values, block_bytes = 2, 256, 11, 32, 18
    per_layer = 2 * (n_kv * head_dim // block_values) * block_bytes
    per_token = per_layer * n_attn
    s.eq(per_token, 6336, "the reference q4_0 KV is 6336 bytes a token (K and V, 11 layers)")

    # The fit table: bytes = 6336 x context x sequences.  Pinned in MiB.
    table = [
        (1, 131072, 792), (2, 131072, 1584), (3, 131072, 2376),
        (4, 131072, 3168), (8, 131072, 6336),
        (1, 262144, 1584), (3, 262144, 4752), (8, 262144, 12672),
        (1, 1048576, 6336), (2, 1048576, 12672), (8, 1048576, 50688),
    ]
    for seqs, ctx, mib in table:
        got = per_token * ctx * seqs
        s.eq(got, mib * 1048576, f"{seqs} x {ctx} is {mib} MiB of KV")

    # --- the sequence cap chain agrees at 8 everywhere on this path.
    s.has(main_cpp, "o.batch < 0 || o.batch > 7", "the CLI refuses batch above 7 (8 answers)")
    s.has(unit, "if (opt_.batch + 1 > 8)", "the host tier refuses more than 8 sequences by name")
    s.has(slab, "inline constexpr int kSlabSequenceCap = 8;", "the slab admits at most 8 sequences")
    s.has(unit, "std::min(kv_host::kSlabSequenceCap, std::max(1, opt_.batch + 1))",
          "the slab sizing clamps the same 8")

    # --- 1M is the file's declared context, not a hard cap below it.
    s.has(layout, "inline constexpr int kQwen4MaxContext = 1 << 24;", "the sanity ceiling is 16M, above 1M")
    s.has(layout, "s.context_length = (int) v;", "the file's declared context is read")
    s.has(meta, "if (declared <= 0 || requested <= declared) return \"\";",
          "a run is refused only for asking above the file's declared context")
    s.lacks(layout, "max_context = 131072", "no compiled run context of 131072")

    # --- the dead prefetch call is gone; placed blocks still land.
    s.lacks(attend, "pf->prefetch(", "the discarded prefetch forecast is removed")
    s.has(attend, "pf->land(resolved[(size_t) c].block);",
          "each placed block still lands in the scheduler")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
