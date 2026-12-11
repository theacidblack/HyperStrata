"""The card lane's miss list must take moe()'s wait path, not page-fault the mapping.

The 2026-12-11 miss-overlap audit proved a defect on the mixed card lane
(moe_card_seam / moe_card_eager, the decode default with HYPER_QWEN4_MIXED_ROUTE):
a miss whose bytes were ALREADY being read ahead into the RAM pool was computed by
faulting the file mapping on a CPU worker thread, because the miss loop asked
pool_has() (ready only) and fell back to the mapping for a slot still in flight.
moe() instead marks every such expert late[] and gives cpu_experts() a wait() that
polls the pool reader, so the bytes arrive through the RAM read already paid for.

Fails on revert:
- without late[]/any_late in a miss build, the CPU set is the old pool_has() else
  mapping list, and an in-flight pool read is abandoned for a mapping page fault;
- without the wait() lambda, a late expert has no bounded poll on pool_state_;
- without the CPU call receiving `any_late ? late : nullptr` and `&wait`, the marks
  never reach cpu_experts() and the read is not joined;
- a pool_take() in the card lane would claim new slots (new reads at the last
  moment) instead of joining the reads already in flight.

Also keeps the join map: the landed poll precedes the miss list, the miss list
precedes the synchronous cpu_experts() call, and eager still joins through moe_add().
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_moe_card_wait")
    moe = (DEV / "src/hyper/arch/qwen4/runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")

    moe_body = between(moe, "bool Engine::moe(Layer& L, int il, int n, const std::function<void()>* first) {",
                       "// The CPU's experts of n tokens into the routed experts' sum")
    seam = between(moe, "int Engine::moe_card_seam(", "// The captured post half:")
    eager = between(moe, "bool Engine::moe_card_eager(", "}  // namespace hyper")
    s.check(bool(moe_body), "moe() body found")
    s.check(bool(seam), "moe_card_seam() body found")
    s.check(bool(eager), "moe_card_eager() body found")

    # --- the law moe() already keeps: late marks + a bounded poll that helps the readers.
    s.check("pool_slot_of(il, host[i].gate)" in moe_body,
            "moe() marks a host entry late from its pool slot")
    s.check("pool_state_[v].load(std::memory_order_acquire)) != 0" in moe_body,
            "moe()'s wait polls the slot's state")
    s.check("st == 2 && pool_state_[v].compare_exchange_strong(st, 3)" in moe_body,
            "moe()'s wait retries a failed read once, then copies the mapping")
    s.check("if (!pool_help()) std::this_thread::yield();" in moe_body,
            "moe()'s wait is bounded by the reader pool's own help/yield")

    for name, body in (("moe_card_seam", seam), ("moe_card_eager", eager)):
        # the pool slot is consulted before any mapping fallback
        s.has(body, "uint8_t late[kMaxUsed] = {};", f"{name}: builds a late[] set")
        s.has(body, "bool any_late = false;", f"{name}: tracks whether a read is in flight")
        s.has(body, "if (pool_) {", f"{name}: only a live pool can have a read in flight")
        s.has(body, "pool_of_[(size_t) il * n_expert_ + (size_t) e]",
              f"{name}: reads the expert's pool slot")
        s.has(body, "if (pool_state_[(size_t) s].load(std::memory_order_acquire) != 0) {",
              f"{name}: an in-flight slot is the wait set's")
        s.check(body.find("if (pool_state_[(size_t) s].load(std::memory_order_acquire) != 0)") <
                body.find("late[n_host] = 1;") <
                body.find("host[n_host++] = {L.exp_gate"),
                f"{name}: a late mark sits before the mapping fallback")
        s.has(body, "late[n_host] = 1;", f"{name}: marks the in-flight expert late")
        s.has(body, "any_late = true;", f"{name}: remembers that the wait set is non-empty")
        # only an expert with no read in flight falls to the mapping
        s.check("if (p != nullptr)" in body and
                body.find("if (p != nullptr)") < body.find("L.exp_gate + (size_t) e * L.gu_stride"),
                f"{name}: the mapping is the no-slot fallback, not the in-flight one")
        # the same bounded wait moe() uses
        s.has(body, "wait = std::function<void(const uint8_t*)>([&, il](const uint8_t* gate) {",
              f"{name}: builds moe()'s wait lambda")
        s.has(body, "while ((st = pool_state_[v].load(std::memory_order_acquire)) != 0) {",
              f"{name}: the wait polls the slot's state")
        s.has(body, "st == 2 && pool_state_[v].compare_exchange_strong(st, 3)",
              f"{name}: a failed read is retried once")
        s.has(body, "pool_read(L, r);", f"{name}: the retry reads through the pool path")
        s.has(body, "if (!pool_help()) std::this_thread::yield();",
              f"{name}: the wait is bounded exactly as moe()'s")
        s.check(body.find("if (any_late) {") < body.find("wait = std::function<void(const uint8_t*)>"),
                f"{name}: the wait exists only when a read is in flight")
        # the marks reach the synchronous CPU expert call
        s.has(body, "any_late ? &wait : nullptr", f"{name}: cpu_experts receives the wait")
        s.check(body.find("any_late ? late : nullptr") < body.find("any_late ? &wait : nullptr"),
                f"{name}: cpu_experts receives late[] and wait together")
        s.lacks(body, "pool_has(il", f"{name}: no ready-only pool_has on the miss list")
        s.lacks(body, "pool_take(", f"{name}: the card lane joins reads, it does not claim new ones")

    # --- the join map is unchanged: landed -> misses -> cpu_experts -> (eager) moe_add.
    s.check(seam.find("cudaEventQuery(g_mixed.landed)") < seam.find("mixed_pick_misses(") <
            seam.find("cpu_experts("),
            "moe_card_seam: the landed copy, then the miss list, then the CPU call")
    s.check(eager.find("cudaEventQuery(g_mixed.landed)") < eager.find("mixed_pick_misses(") <
            eager.find("cpu_experts(") < eager.find("moe_add(n);"),
            "moe_card_eager: the landed copy, the miss list, the CPU call, then moe_add()")
    s.lacks(seam, "cudaStreamSynchronize(", "moe_card_seam: still no stream drain")
    s.lacks(eager, "cudaStreamSynchronize(", "moe_card_eager: still no stream drain")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
