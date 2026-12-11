"""tests/core/qwen4_swap_table_test.py - the swap table is uncapped bookkeeping, grown on demand.

Owner law (2026-12-11): "The 64 in-flight cap is an artificial throttle... the bound must never
refuse an ask while a slot and a lane could take it."  The swap table's depth was a fixed human
number at four sites: Options defaulted expert_swaps=64, start_swaps() allocated exactly that
many entries, load() clamped the flag to 0..64, and every ask site scanned for a kFree entry and
refused (or broke its loop) when none was left - so 160 copies a token against 64 entries sent
asks to the CPU serve.  The table is now grow-on-demand bookkeeping:

- Entries are individual heap objects in a vector (pointer-stable under growth), appended by
  swap_acquire_locked() when no kFree entry exists.  Acquisition CASes kFree -> kReserved; the
  caller fills the fields and publishes kAsked; claim_swap() returns the entry to the free list
  (kFree).  Acquisition cannot fail for count reasons and never returns nullptr for one.
- Every ask site (moe() miss-promote, pool.cpp router/brain asks, decode.cpp follow() refills,
  chosen pairs and window-ahead asks, cache_size.cpp prompt re-rank) takes its entry from
  acquisition.  Asks refuse only for physical reasons at their own sites: no victim slot, a
  margin, recording, the router split.  The brain/ahead entry reserves are gone with the depth:
  a prediction taking an entry can no longer deny a demand ask one.
- --expert-swaps is a preallocation floor only: -1/unset preallocates the derived kSwapPins
  entries, 0 preallocates the seed entry (it no longer freezes the cache), N preallocates N.
  The table grows past every floor; load() refuses only a value below -1.

follow()'s pair lists stay sized by the free-entry count (minimum one) as that call's work
pacing: taking a pair acquires (growing when full), so a chosen pair never refuses for depth;
pairs not taken wait on their margins and the next token.  The prompt re-rank budget
(kPromptSwapMax and the low-residency damper) is likewise pacing, unchanged.

Fails on revert: restoring the 64 default/clamp/allocation, any scan-and-refuse ask site, the
brain/ahead reserves, or a follower-side acquisition fails checks below.  Source-shape only.
Build, the preset's --expert-swaps removal (orchestrator), and the same-binary A/B are PENDING.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
RT = SRC / "runtime"


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def read(rel: str) -> str:
    return (RT / rel).read_text(encoding="utf-8")


def main() -> int:
    s = Suite("qwen4_swap_table")
    engine_hpp = read("engine.hpp")
    experts = read("engine/experts.cpp")
    decode = read("engine/decode.cpp")
    cache = read("engine/experts/cache_size.cpp")
    moe = read("engine/experts/moe.cpp")
    pool = read("engine/experts/pool.cpp")
    engine_cpp = read("engine.cpp")
    load = read("engine/load.cpp")
    cli_main = read("cli/main.cpp")

    # --- 1. storage: heap entries, never an array sized by a flag or a literal.
    s.lacks(engine_hpp, "int expert_swaps = 64;", "no literal 64 sizes the swap table any more")
    s.has(engine_hpp, "int expert_swaps = -1;", "the flag default is the derived-floor sentinel")
    s.has(engine_hpp, "grows on demand past this floor",
          "the flag is documented as a floor the table grows past")
    s.has(engine_hpp, "std::vector<std::unique_ptr<Swap>> swap_;",
          "entries are individual heap objects: pointers survive growth")
    s.lacks(engine_hpp, "std::unique_ptr<Swap[]> swap_;", "no fixed-size array allocation remains")
    s.has(engine_hpp, "std::atomic<int> n_swap_ = 0;", "the entry count publishes growth to unlocked scans")
    s.has(engine_hpp, "Swap* swap_acquire_locked();", "locked acquisition is declared")
    s.has(engine_hpp, "Swap* swap_acquire();", "lock-taking acquisition is declared")

    # --- 2. the load clamp: only an unusable floor is refused, by name.
    s.lacks(load, "0 to 64 experts can be on their way", "the 0..64 depth clamp is gone")
    s.has(load, "if (opt_.expert_swaps < -1)", "only a floor below the sentinel is refused")
    s.has(load, "the swap table itself is uncapped and grows on demand past any floor",
          "the refusal states the uncapped law")

    # --- 3. acquisition: CAS a free entry or append one; claim returns it to the free list.
    acq = between(experts, "void Engine::swap_grow_to_locked(int n) {", "void Engine::start_swaps() {")
    s.check(bool(acq), "the acquisition core is found above start_swaps")
    s.has(acq, "s->at.compare_exchange_strong(want, Swap::kReserved",
          "a free entry is CAS-reserved: two askers can never take the same entry")
    s.has(acq, "swap_grow_to_locked((int) swap_.size() + 1);",
          "no free entry appends a new one instead of refusing")
    s.has(acq, "swap_.push_back(std::move(np));", "growth appends a heap entry (stable pointer)")
    s.lacks(acq, "return nullptr;", "acquisition has no count refusal to return")
    claim = between(experts, "void Engine::claim_swap(Swap& s) {", "Engine::Swap* Engine::in_flight_swap")
    s.has(claim, "s.at.store(Swap::kFree);", "claim returns the entry to the free list")
    s.eq(sum(t.count("enum { kFree, kAsked, kSent, kReserved };")
           for t in (engine_cpp, decode, experts, cache, moe, pool)), 6,
         "every repeated Swap definition carries kReserved, identically")

    # --- 4. ask sites: acquisition replaces every scan-and-refuse.
    promo = between(moe, "if (n_promo > 0) {", "void Engine::moe_add(int n) {")
    s.has(promo, "Swap* s = swap_acquire_locked();", "miss-promote acquires its entry")
    s.lacks(promo, "if (s == nullptr) break;", "miss-promote never stops for entry shortage")
    s.lacks(pool, "kBrainSwapReserve", "the brain entry reserve is gone (entries grow)")
    s.eq(pool.count("swap_acquire_locked();"), 2, "brain and router asks both acquire, locked")
    s.lacks(pool, "++router_refused_busy_;", "no busy/full refusal remains in the router ask")
    s.lacks(decode, "kAheadSwapReserve", "the window-ahead entry reserve is gone")
    s.eq(decode.count("swap_acquire();"), 2, "follow() refill and chosen-pair asks acquire (grow)")
    s.eq(decode.count("swap_acquire_locked();"), 1, "the window-ahead ask acquires under its lock")
    s.has(cache, "Swap* s = swap_acquire();", "the prompt re-rank acquires its entries")
    s.lacks(cache, "if (!s) break;", "the re-rank never breaks for entry shortage")

    # --- 5. follow(): refills always asked; no early return on a full table.
    fol = between(decode, "void Engine::follow(int written) {", "void Engine::keep_step(const int* kept) {")
    s.check(bool(fol), "follow() is found")
    s.has(fol, "while (!refill_.empty()) {", "every refill slot is asked for, growing if needed")
    s.lacks(fol, "if (n_free == 0) {", "a full table no longer returns follow() early")
    s.has(fol, "const size_t most = (size_t) std::max(n_free, 1);",
          "pair-list sizing keeps a one-pair floor as pacing, stated in the code")

    # --- 6. start_swaps: floor preallocation, reserve, and the second-load path.
    s.lacks(experts, "make_unique<Swap[]>", "start_swaps allocates no sized array")
    s.has(experts, "opt_.expert_swaps < 0 ? kSwapPins : opt_.expert_swaps",
          "the default floor is derived (kSwapPins), the flag otherwise")
    s.has(experts, "if (cached_ == 0) return;", "only an empty cache skips the follower now (0 is a floor)")
    s.lacks(experts, "opt_.expert_swaps == 0) return;", "a 0 floor no longer disables the follower")
    head = between(experts, "void Engine::start_swaps() {", "cudaStream_t up = nullptr;")
    s.has(head, "layers_.size() * (size_t) n_expert_",
          "capacity is reserved for one entry per expert (storage stability, not a bound)")
    s.has(head, "swap_grow_to_locked(floor_n);",
          "the second-load path preallocates the new floor (entries append only)")
    s.has(head, "swap_.reserve(std::max(swap_.capacity(), layers_.size() * (size_t) n_expert_));",
          "the pin-realloc second-load path reserves for the new geometry beside the pins")

    # --- 7. flag surface: help and the load print say floor, in the engine's own words.
    s.has(cli_main, "minimum swap-table entries preallocated at load", "help states the floor meaning")
    s.has(cli_main, "grows on demand past N, so no ask ever waits for an entry",
          "help states no ask waits for an entry")

    # --- 8. arm-off identity: acquisition is ask-side only; the follower is untouched.
    fol_loop = between(experts, "void Engine::follow_loop() {", "void Engine::follow_loop_lanes() {")
    s.check(bool(fol_loop), "follow_loop is found")
    s.lacks(fol_loop, "swap_acquire", "the follower never acquires entries")
    s.has(fol_loop, "s->at.store(Swap::kSent);", "arm-off kSent publish unchanged")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
