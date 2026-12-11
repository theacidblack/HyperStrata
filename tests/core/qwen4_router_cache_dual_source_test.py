"""tests/core/qwen4_router_cache_dual_source_test.py - HYPER_QWEN4_ROUTER_CACHE copies draw from both lanes.

Owner amendment (2026-12-11, TODO.md ROUTER CACHE dual-source flood): every router-cache copy picks its
source by residency at ask time, in share, never a fixed ratio - a ready RAM pool slot rides the RAM lane
(the follower's memcpy from the pool slot), a cold expert rides the NVMe lane (the mapping, or read_file()
from the files).  The share must be measurable, not asserted: router_ram_copies_/router_nvme_copies_ count
the granted asks by lane.

Concurrency shape pinned here (the lock/buffer question): the follower (experts.cpp follow_loop) holds
swap_m_ only to pick a swap and to publish kSent - it unlocks before the source read and the H2D enqueue,
and the two rotating pinned buffers (kSwapPins) let the next copy's host read overlap the last copy's
upload.  No lock is held between a source read and its VRAM write, and no Swap field carries the lane: the
existing `from` (>= 0: RAM pool slot) / `mapped` fields are the whole choice, the lease arrays
(router_mark_/router_until_) are the precedent for any extra state, and the counters live in engine.hpp.

This test pins: the ask-side source choice and its readiness signal (pool_state_ == 0), the lane counters
(granted asks only, after every refusal), the follower's unlock scope + rotating buffers + per-lane source
branches, arm-off identity (counters live only inside router_cache_ask, which only the exact-1 arm calls),
and the unchanged split/TTL/floor refusals.  Source-shape only: no card, no model, no build.  Fails on
revert: dropping a counter, the readiness test, the unlock scope or a buffer rotation fails checks below.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
ARCH = DEV / "src/hyper/arch"


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_router_cache_dual_source")
    pool = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    experts_cpp = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")

    ask = between(pool, "bool Engine::router_cache_ask(int il, int e, const uint8_t* used) {",
                  "// With the brain on (HYPER_BRAIN unset arms it")
    s.check(bool(ask), "router_cache_ask is found in pool.cpp")

    # --- 1. source choice at the ask: residency decides, no fixed ratio, no new Swap field.
    s.has(ask, "s->from = -1;", "the NVMe lane is the default: from stays -1 unless a pool slot is ready")
    s.has(ask, "pool_state_[(size_t) v].load(std::memory_order_acquire) == 0",
          "readiness is pool_state_ 0 (1 = being read, 2 = failed)",
          )
    s.has(ask, "s->from = v;", "a ready pool slot sets the RAM lane (the follower copies from it)")
    s.has(ask, "++pool_pin_[(size_t) v];", "the pool slot is pinned until the copy arrives")
    s.has(ask, "s->mapped = !pool_ || (x < kept_.size() && kept_[x] != 0);",
          "the mapped flag is unchanged: kept_ pages stay warm in the mapping, the rest read through files")
    s.check("cudaMalloc" not in ask, "no VRAM is allocated: the victim's slot is reused")
    swap = between(experts_cpp, "struct Engine::Swap {", "\n};")
    s.has(swap, "int32_t from = -1;", "the Swap struct still carries the lane in its existing fields")
    s.check("ram_copies" not in swap and "nvme_copies" not in swap,
            "no lane field was added to Swap (the ODR struct is untouched)")

    # --- 2. lane counters: granted asks only, after the choice, after every refusal; bytes beside copies.
    s.has(ask, "if (s->from >= 0) {\n        ++router_ram_copies_;",
          "each granted ask counts exactly one lane, by the from it just set")
    s.has(ask, "router_ram_bytes_ += (int64_t) L.slot_bytes;", "the RAM lane counts the bytes it copies")
    s.has(ask, "router_nvme_bytes_ += (int64_t) L.slot_bytes;", "the NVMe lane counts the bytes it copies")
    s.eq(pool.count("++router_ram_copies_;"), 1, "the RAM-lane counter has one count site (the router ask)")
    s.eq(pool.count("++router_nvme_copies_;"), 1, "the NVMe-lane counter has one count site (the router ask)")
    from_at = ask.find("s->from = v;")
    count_at = ask.find("++router_ram_copies_;")
    busy_at = ask.rfind("++router_refused_floor_;")
    s.check(0 <= busy_at < count_at, "the lane counters sit after the last refusal (granted asks only; no busy/entry refusal remains)")
    s.check(0 <= from_at < count_at, "the lane is counted from the choice just made, never predicted")
    s.has(engine_hpp, "int64_t router_ram_copies_ = 0, router_nvme_copies_ = 0;",
          "the lane counters are engine state beside router_asks_/router_hits_")

    # --- 3. the follower: no lock across a source read, rotating buffers overlap read with upload.
    fol = between(experts_cpp, "void Engine::follow_loop() {",
                  "// R04: one arrived expert takes its slot")
    s.check(bool(fol), "follow_loop is found in experts.cpp")
    unlock_at = fol.find("lk.unlock();")
    ram_at = fol.find("std::memcpy(h, pool_at((size_t) from), gu2 + L.d_bytes);")
    nvme_at = fol.find("get(h, L.exp_gate + e * L.gu_stride, gu);")
    s.check(0 <= unlock_at < ram_at, "swap_m_ is released before the RAM-lane source read")
    s.check(0 <= unlock_at < nvme_at, "swap_m_ is released before the NVMe-lane source read")
    relock_at = fol.find("lk.lock();", unlock_at)
    sent_at = fol.find("s->at.store(Swap::kSent);")
    s.check(0 <= relock_at < sent_at, "the lock is retaken only to publish the sent copy")
    s.has(fol, "if (mapped || !read_file(dst, src, n)) std::memcpy(dst, src, n);",
          "the NVMe lane reads the mapping when warm, else read_file() from the files")
    s.has(fol, "(b + 1) % kSwapPins", "the pinned buffers rotate: one copy reads while the other uploads")
    s.has(fol, "wait_event_polite(left)", "a reused buffer waits only its own last upload")
    s.has(engine_hpp, "kSwapPins = kFollowerLanes * hyper::core::kPrefetchMaxEntries", "the follower's pinned buffers are derived: lanes x prefetch pool depth (owner law: no fixed counts)")
    s.has(fol, "if (prefetch_on_ && s->ahead) {",
          "the per-entry prefetch pool stays an ahead-only accelerator, untouched by this arm")
    s.has(ask, "s->ahead = false;", "a router pick is demand (Mandatory), so it never takes a prefetch entry")

    # --- 4. refusals unchanged; arm-off identity.
    s.has(ask, "if (router_live_ >= kRouterCacheSplit) {", "the split bound still refuses by name")
    s.has(ask, "++router_refused_split_;", "split refusals still count")
    s.has(ask, "++router_refused_floor_;", "floor refusals still count")
    s.has(ask, "router_until_[x] = answer_written_ + router_cache_ttl_tokens();",
          "the TTL lease is still set at the ask")
    arm = between(moe, "bool router_cache_arm() {", "\n}\n")
    s.has(arm, "v != nullptr && v[0] == '1' && v[1] == '\\0'", "the arm is exact-1, default OFF (reverted 2026-12-11)")
    s.has(moe, "if (router_cache) {", "arm off: the pre-pass (and every lane counter) never runs")
    s.check("router_ram_copies_" not in moe and "router_nvme_copies_" not in moe,
            "moe.cpp never counts a lane: arm-off moe() is statement for statement today's")

    # --- 5. no other engine learns the arm.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("ROUTER_CACHE" not in text, f"{unit} keeps its own path")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
