"""tests/core/qwen4_brain_pool_gate_test.py - round 3: a brain tick mid-pass changes no slot, RAM or VRAM.

Round 2 closed the VRAM slot: `ask_vram()` and the tick's arrival claim are gated by
`brain_slot_mutation_allowed()` (tick_layer < 0 only, the eval boundary), and `brain_evict()` respects
`pool_prot_`.  But a refused `ask_vram()` falls back, inside `BrainCopyPort::apply()`, to the host pool:
`pool_claim()` reassigns a RAM pool slot and queues an overwrite of its bytes, and an Evict move calls
`brain_evict()`, which frees a RAM pool slot and drops its pages.  Both ran at every tick, mid-pass,
for the tick's own layer (decay intents), the view layer (planner preloads) and any layer an adapt
intent named.  Their safety rested on join timing and on `pool_victim()`'s trial rule - which clears a
protected slot's ref, then its prot mark under pressure, then returns it inside one three-wrap search -
and `brain_evict()` never checked `pool_tick_` at all, so a slot claimed this pass (tick = pool_now_ + 4,
prot untouched) could be freed once its read completed.  That is the same mutation class round 2 proved
for VRAM, one tier down: a slot changing hands while a pass that may read it is open.

The round-3 guard: `brain_netload()` does not list any move while a pass is open
(`brain_slot_mutation_allowed(il)` is false for every real tick), so `apply()`'s RAM fallbacks are
unreachable mid-pass and stay the boundary path they were.  The tick still predicts, observes and
counts; `follow()` at the eval boundary still promotes by its own ratings.  When the brain is off,
`brain_netload()` is never reached, so the cost is one bool in a function that does not run.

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
    s = Suite("qwen4_brain_pool_gate")
    pool_cpp = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")

    netload = _body(pool_cpp, "void Engine::brain_netload(", "// The engine's residency as the brain reads it")
    s.check(len(netload) > 0, "brain_netload is the one listing site for brain moves")

    # --- 1. The listing gate: no move is listed while a pass is open.
    s.has(netload, "brain_slot_mutation_allowed(il)",
          "the move listing is gated by the pass rule, on the tick's own layer")
    guard = netload.find("brain_slot_mutation_allowed(il)")
    listed = netload.find("netload_moves_.push_back(m);")
    s.check(0 <= guard < listed,
            "the gate stands before any move is listed, so apply() cannot be reached mid-pass")
    s.check(guard < netload.find("netload_exec_.execute("),
            "and before the executor runs: an empty listing still drains the executor's stale queue")
    s.has(netload, "brain_pool_probe(il);", "a refused listing prints its named probe line once a process")
    s.has(pool_cpp, "brain: pool claim/evict refused L%d",
          "the probe line names the RAM pool refusal and the layer, never a silent no-op")
    s.has(pool_cpp, "brain_slot_refusal_reason()",
          "the probe reuses the gate's own refusal reason, one wording for every brain refusal")

    # --- 2. The boundary fallbacks stay: at tick_layer < 0 the port's RAM path is today's path.
    apply_body = _body(pool_cpp, "bool apply(const hyper::net_load::Move& m,", "};\n\n// With the brain on")
    s.has(apply_body, "const Engine::Claim c = e->pool_claim(m.layer, (std::size_t) m.expert);",
          "apply()'s host-pool fallback is kept for the boundary, gated only by reachability")
    s.has(apply_body, "e->brain_evict(m.layer, m.expert);",
          "and so is its evict branch; the gate is at the listing, not in the port's copy path")

    # --- 3. Round 2's VRAM protections are untouched by the round-3 gate.
    ask = _body(pool_cpp, "bool ask_vram(int il, int ex, const uint8_t* used, unsigned long long* bytes) {",
                "bool apply(const hyper::net_load::Move& m,")
    s.has(ask, "if (!hyper::qwen4::brain_slot_mutation_allowed(cur_il)) {",
          "ask_vram() keeps the pass gate in front of round 1's layer guard")
    s.has(pool_cpp, "if (!hyper::qwen4::brain_slot_mutation_allowed(il)) break;",
          "the tick's arrival claim keeps its pass gate")
    evict = _body(pool_cpp, "void Engine::brain_evict(int layer, int expert) {", "// Layer j's likeliest prefetch_k_")
    s.has(evict, "if (pool_prot_[(size_t) v]) return;",
          "brain_evict() keeps round 2's prot respect for any boundary caller")
    s.eq(pool_cpp.count("brain_slot_mutation_allowed("), 3,
         "three gate sites, one rule: the fill, the claim and the listing; a fourth would be a second law")

    # --- 4. The arm stays opt-in: exact HYPER_BRAIN=1, built only where its actions could land.
    load_cpp = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")
    arm = load_cpp.find('const char* v = std::getenv("HYPER_BRAIN");')
    s.check(arm >= 0, "load reads HYPER_BRAIN once, at the brain arm")
    s.has(load_cpp[arm:arm + 400], "v[0] == '1' && v[1] == '\\0'",
          "only the exact word 1 arms the conductor; unset and every other word stay off")
    s.eq(load_cpp.count("brain_on_ = true;"), 1, "brain_on_ is set in exactly one place, inside that arm")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
