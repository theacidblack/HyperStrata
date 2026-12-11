"""tests/core/qwen4_brain_fill_after_plan_test.py - the brain never moves a slot the call already planned.

The bug (owner rig, 2026-12-11, binary HEAD db6cd385b lineage): with `HYPER_BRAIN=1` one engine process
rots its answers across requests - request 1 coherent, request 2 numeric salad, request 3 letter soup -
while `HYPER_BRAIN=0` gives three coherent requests.  The cause is not the prediction: it is WHERE the
brain's two mutators touch the slot table.

The mixed lane is the lane this rig runs (1450 of 10496 routed experts resident).  One layer of it is:

  1. `moe_card_plan()`      host: reads `layers_[].slot`, uploads the card's slot row and `d_scale`
                            (1.0 a resident, 0.0 a miss), uploads the miss weights' scale.
  2. `moe_card_pre()`       card: routes, copies ids/weights to the host, zeroes every MISS's weight
                            through `d_scale`, launches gate/up/down, records `g_mixed.landed`.
  3. `moe_card_seam()`      host: polls `landed`, calls `brain_prefetch(il, ...)`, then derives the CPU's
                            miss list with `mixed_pick_misses(..., L.slot.data(), ...)`.

`brain_prefetch()` used to mutate THIS layer's slot table in step 3, after step 1 and step 2 had fixed the
plan: `claim_swap()` set `layers_[il].slot[e]` for an arrived copy, and `ask_vram()` cleared a victim's.
Either way the host's miss list was then computed from a slot table the card never saw:

  - a claim  -> the card zeroed that pick as a miss AND the host skipped it as resident: the expert
                contributes to neither side, so the layer's sum silently loses one of its 8 picks;
  - a detach -> the card computed the pick AND the host ran it again, while the follower's copy
                overwrote that slot under launches the seam does not wait for.

One wrong token poisons the KV and the indexer for the rest of the request, and the prompt cache carries
it into the next one - which is why the rot grows request by request and only with the brain on.

The fix is the brain's own rule, applied to slots: a fill may only take a slot in a layer this call has
not planned yet.  `ask_vram()` refuses `il <= cur_il` (the tick's own layer or any layer behind it) and
falls back to the host-pool claim, which cannot move a card plan; `brain_prefetch()`'s early claim skips
`s.il <= il` and lets `follow()` claim the arrived copy at the next eval boundary, where no launch is
queued to read that slot.  The prediction still lands - one token later - and no plan's slot table moves
under it.

Source-shape only: no card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def _body(text: str, signature: str, end: str) -> str:
    """The text between a definition's signature and the next `end` marker."""
    start = text.find(signature)
    if start < 0:
        return ""
    stop = text.find(end, start + len(signature))
    return text[start:] if stop < 0 else text[start:stop]


def main() -> int:
    s = Suite("qwen4_brain_fill_after_plan")
    pool_cpp = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    moe_cpp = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    graphs_cpp = (SRC / "runtime/engine/graphs.cpp").read_text(encoding="utf-8")

    seam = _body(moe_cpp, "int Engine::moe_card_seam(", "int Engine::moe_card_post(")
    s.check(len(seam) > 0, "the mixed lane's host seam is the site under test")

    # --- 1. The ordering that makes a slot mutation unsafe, pinned as the fact (not the hope).
    poll = seam.find("cudaEventQuery(g_mixed.landed)")
    tick = seam.find("brain_prefetch(il, n, part);")
    misses = seam.find("mixed_pick_misses(g_mixed.h_ids, g_mixed.h_w, L.slot.data(), rr, n_used_, miss, rr);")
    s.check(poll >= 0, "the seam polls the plan's landed event (the card's launch is already queued)")
    s.check(tick > poll, "the brain tick runs AFTER the card's plan and launch")
    s.check(misses > tick, "and the host's miss list is derived from L.slot AFTER the tick: one table, one plan")
    s.has(moe_cpp, "expert_weights(d_wts_, g_mixed.d_scale, d_ids_, rr, st_);",
          "the card zeroes a miss's weight from the plan's own d_scale, not from live residency")
    # The pre half is one graph, launched before the seam; the seam then runs between the two graphs.
    s.has(graphs_cpp, "const int n_miss = moe_card_seam(L, il, m);",
          "the graph split runs the same seam between the captured pre and post graphs")
    s.has(graphs_cpp, "const CardCut pc = moe_card_plan(L, il, R);",
          "the step window plans a mixed layer before its pre launch")
    s.check(graphs_cpp.find("const CardCut pc = moe_card_plan(L, il, R);")
            < graphs_cpp.find("const int n_miss = moe_card_seam(L, il, R);"),
            "and the plan comes before the seam in that lane too")

    # --- 2. The claim: only a layer this call has not planned yet, and never the tick's own.
    s.has(pool_cpp, "if (s.il <= il || s.at.load() != Swap::kSent) continue;",
          "the tick claims an arrived copy only for a layer ahead of it")
    s.lacks(pool_cpp, "if (s.at.load() != Swap::kSent || s.il != il) continue;",
            "the old claim of the tick's own layer is gone (it set a slot after the plan)")
    guard = pool_cpp.find("if (s.il <= il || s.at.load() != Swap::kSent) continue;")
    claimed = pool_cpp.find("claim_swap(s);", guard if guard >= 0 else 0)
    s.check(guard >= 0 and claimed > guard, "the guard stands in front of the claim, in the same loop")
    s.check(pool_cpp.find("const cudaError_t arrived = cudaEventQuery(s.done);", guard) > guard,
            "an arrived copy is still proven by an event query, never a wait")
    experts_cpp = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")
    s.has(experts_cpp, "if (s.at.load() != Swap::kSent) return;",
          "claim_swap still refuses anything that is not a completed copy")

    # --- 3. The fill: refuse the tick's layer and every layer behind it; keep the demand ask untouched.
    ask = _body(pool_cpp, "bool ask_vram(int il, int ex, const uint8_t* used, unsigned long long* bytes) {",
                "bool apply(const hyper::net_load::Move& m,")
    s.check(len(ask) > 0, "ask_vram is the one brain fill site")
    s.has(ask, "if (il <= cur_il) return false;",
          "a card fill is refused for the layer on the stack and every layer behind it")
    refuse = ask.find("if (il <= cur_il) return false;")
    victim_scan = ask.find("int victim = -1;")
    detach = ask.find("uint8_t*& given = g.layers_[(size_t) il].slot[(size_t) victim];")
    s.check(0 <= refuse < victim_scan,
            "the refusal comes before any victim is chosen, so no scan can hand over a planned slot")
    s.check(victim_scan < detach, "the victim's slot still changes hands only after the guard")
    s.has(ask, "if (g.coming_[x] != 0 || g.in_flight_swap(il, ex) != nullptr) return true;",
          "an expert already on its way is still answered, not asked for twice")
    s.lacks(ask, "kBrainSwapReserve", "no demand entry reservation remains: entries grow on demand")
    s.has(ask, "Swap* s = g.swap_acquire_locked();", "the brain entry is acquired grow-on-demand")
    # The tick records which layer it is, so the guard reads the planner's own fact and no second one.
    s.has(pool_cpp, "port.cur_il = il;", "the port is told the tick's layer")
    s.eq(pool_cpp.count("port.cur_il = il;"), 1, "one install site for the tick's layer")

    # --- 4. The fallback stays the host pool claim: a refused card fill still lands somewhere useful.
    apply_body = _body(pool_cpp, "bool apply(const hyper::net_load::Move& m,", "};\n\n// With the brain on")
    s.has(apply_body, "if (card && ask_vram(m.layer, m.expert, used, bytes)) {",
          "a Vram move still asks the card first")
    s.has(apply_body, "const Engine::Claim c = e->pool_claim(m.layer, (std::size_t) m.expert);",
          "and a refusal still falls back to the host-pool claim (Ram), never a hole")
    s.has(apply_body, "if (c == Engine::Claim::NoSlot) return false;",
          "a host claim with no slot still stops the walk instead of copying nothing")
    # The demand miss-promote path is not touched: it plans its swap after every row of its own call.
    s.has(moe_cpp, "const int e = promo_e[q];",
          "the demand miss-promote still asks for its own call's layer, after its rows are launched")

    # --- 5. Round 2 (2026-12-11): "ahead" is not "unplanned".  The pass gate, and its one pure rule.
    gate = (SRC / "runtime/engine/experts/brain_slot_gate.hpp").read_text(encoding="utf-8")
    s.has(gate, "inline constexpr bool brain_slot_mutation_allowed(int tick_layer) { return tick_layer < 0; }",
          "one pure rule: a slot may change hands only at the eval boundary (no plan open)")
    s.has(gate, "brain_slot_refusal_reason", "the gate names its refusal for the probe line")
    # The fact the gate rests on, re-read from the code that would make it false:
    s.has(moe_cpp, "bool same = !h_slots_.empty();",
          "card_moe() uploads/keeps the whole slot table before the pass (moe.cpp:1818)")
    s.has(moe_cpp, "if (h_slots_.empty()) h_slots_.assign((size_t) (n_layer_ + 1) * n_expert_, nullptr);",
          "and so does the per-layer mixed plan (moe.cpp:1862/2297)")
    # The fill: the pass gate stands BEFORE round 1's `il <= cur_il`, so no layer of an open pass is mutable.
    s.has(pool_cpp, "if (!hyper::qwen4::brain_slot_mutation_allowed(cur_il)) {",
          "ask_vram() is gated by the pass, not only by the tick's own layer")
    pass_gate = ask.find("if (!hyper::qwen4::brain_slot_mutation_allowed(cur_il)) {")
    s.check(0 <= pass_gate < ask.find("if (il <= cur_il) return false;"),
            "the pass gate comes before round 1's guard, never in its place")
    s.has(pool_cpp, "brain_slot_probe(il);", "a refused fill prints its named probe line")
    s.has(pool_cpp, "brain: slot fill refused L%d", "the probe line names the layer and the reason")
    # The claim: the tick no longer takes a mid-pass arrival for ANY layer, the tick's own or one ahead.
    s.has(pool_cpp, "if (!hyper::qwen4::brain_slot_mutation_allowed(il)) break;",
          "the mid-pass claim loop is stopped by the same rule")
    claim_gate = pool_cpp.find("if (!hyper::qwen4::brain_slot_mutation_allowed(il)) break;")
    s.check(pool_cpp.find("if (s.il <= il || s.at.load() != Swap::kSent) continue;") < claim_gate
            < pool_cpp.find("const cudaError_t arrived = cudaEventQuery(s.done);", claim_gate),
            "round 1's skip is kept and the gate stands in front of the event query and the claim")
    # The eviction: a slot this pass still holds is not the brain's to free.
    evict = _body(pool_cpp, "void Engine::brain_evict(int layer, int expert) {", "// Layer j's likeliest prefetch_k_")
    s.has(evict, "if (pool_prot_[(size_t) v]) return;",
          "brain_evict leaves a pool slot this call or the next holds to pool_victim()'s pressure rule")
    s.lacks(evict, "pool_prot_[(size_t) v] = 0;", "it no longer clears that mark and frees the slot at once")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
