"""tests/core/qwen4_router_cache_test.py - HYPER_QWEN4_ROUTER_CACHE=1 leases a slot at pick time.

Owner tech (2026-12-11): when the router picks an expert that is not resident, its copy fires IMMEDIATELY
(demand copy from the RAM pool / NVMe mapping to a GPU slot) instead of waiting until the miss-promote ask at
the end of moe(); compute on the GPU overlaps the in-flight copy.  The expert cache keeps its hot set; the
rest of the swap economy is the router cache - leased at the ask, held for a short TTL in written tokens,
then the first victim any later ask takes.

Legality pinned here: no earlier site can read the picks.  In moe_router() the fused kernel writes them to
the doorbell block on st_ and the unfused scores copy async (copy2); the host's first legal read is moe()
after the router fence ("route() reads h_rl_ from here on" - the fence consumes the doorbell publication or
waits ev_).  The pre-pass therefore sits in moe() after that fence, before any launch or point-of-use wait,
reads the picks from the same three sources the classification loop reads (fused words, device-route picks,
route() with cache bias), and covers the WHOLE call so the victim scan can exclude every routed slot in any
chunk.  Decode-sized calls only (n <= 16); recording/freeze/speculative/read-active refused by name.

This test pins: the arm is exact-1 and off by default (off = today's path statement for statement, promo ask
included); the ask-at-pick site order against the fence and the classification wait; the lease mechanism
(pool.cpp router_cache_ask: split bound, TTL expiry, floor admission, coming_/in-flight guards, no new VRAM);
expired-lease-first victims at the router ask, the brain's ask_vram and the promo scan; and the guards this
cut must not move (brain_slot_gate count, overlap-miss pending record, promo_used).

Source-shape only: no card, no model, no build.  Fails on revert: dropping the arm, the pre-pass, a lease
mark, the TTL/split/floor refusals or an expired-first scan fails checks below.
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
    s = Suite("qwen4_router_cache")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    pool = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    experts_cpp = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")

    moe_body = between(moe, "bool Engine::moe(Layer& L, int il, int n, const std::function<void()>* first) {",
                       "// The CPU's experts of n tokens into the routed experts' sum")
    s.check(bool(moe_body), "moe() body found")

    # --- 1. the arm: exact `1` only, default off (reverted 2026-12-11); arm-off is today's path.
    arm = between(moe, "bool router_cache_arm() {", "\n}\n")
    s.check(bool(arm), "the router_cache_arm reader is found")
    s.has(arm, 'std::getenv("HYPER_QWEN4_ROUTER_CACHE")', "the arm env is named")
    s.has(arm, "v != nullptr && v[0] == '1' && v[1] == '\\0'",
          "exact `1` only, default OFF (reverted 2026-12-11 salad bisect)")
    s.has(moe_body, "const bool router_cache = router_cache_arm() && miss_promote && !recording_ && n >= 1 && n <= 16 &&",
          "the pre-pass gate: arm, miss-promote gates, recording refused, decode-sized calls only")
    s.has(moe_body, "if (router_cache) {", "arm off: the pre-pass block never runs")
    s.has(moe_body, "wait_and_claim(*ps);",
          "every in-flight copy (router asks included) is waited and claimed inline - the host-serve exemption is gone (2026-12-11 fix)")
    s.lacks(moe_body, "router_pending",
            "the router_pending host-serve exemption stays deleted")
    s.has(experts_cpp, "ev_swap_guard_", "slot-overwrite guard event exists (follower orders H2D after st_ work)")
    s.has(experts_cpp, "cudaStreamWaitEvent(cp, (cudaEvent_t) ev_swap_guard_, 0)", "copy stream waits the guard before overwriting a slot")
    promo = between(moe_body, "if (n_promo > 0) {", "\n    if (timed) {")
    s.check(bool(promo), "the miss-promote block is found")
    s.has(promo, "promo_used[(size_t) o] != 0", "a slot this call routed is still never a promo victim")
    s.has(promo, "s->at.store(Swap::kAsked);", "the promo ask still hands the slot over after the launches")

    # --- 2. legality + order: fence first, ask at pick, before the classification wait and any launch.
    fence_at = moe_body.find("// route() reads h_rl_ from here on")
    ask_at = moe_body.find("router_cache_ask(il, router_cand[q], router_used.data())")
    cls_at = moe_body.find("if (prefetch_on_ && !block_pass_ && !recording_ && !L.slot[e]) {")
    launch_at = moe_body.find("const std::function<void()> launch = [&]")
    s.check(0 <= fence_at < ask_at, "the ask sits after the router fence (the first legal pick read)")
    s.check(ask_at < cls_at, "the ask fires before the point-of-use classification/wait")
    s.check(ask_at < launch_at, "the ask fires before this call's hits launch")
    s.has(moe_body, "route(il, opt_.cache_bias > 0.f ? biased(L, scores) : scores, tok_ ? tok_[t] : -1, ids, rw,",
          "the pre-pass routes unfused scores by the classification loop's own rule (bias included)")
    s.has(moe_body, "ids[k] = doorbell_block_.h_idx[pk + (size_t) k];",
          "fused picks are read where classification reads them (doorbell words, fenced)")
    s.has(moe_body, "ids[k] = g_dev_route.h_ids[pk + (size_t) k];",
          "device-route picks are read where classification reads them")
    s.has(moe_body, "if (L.slot[(size_t) e] == nullptr && n_router_cand < 16 * kMaxUsed)",
          "candidates are the distinct non-resident picks of the whole call, bounded")
    s.has(moe_body, "if (router_asked_any) sched_plan_swaps();",
          "HYPER_SCHEDULE windows the new asks through the existing planner entry")
    pend = between(moe_body, "if (overlap_miss && n_pend_picks < kCpuRows * kMaxUsed) {",
                   "if (const uint8_t* s = L.slot[e]) {")
    s.has(pend, "pend_picks[n_pend_picks++] = {we, at + t, (int) e};",
          "MOE_OVERLAP_MISS's pending record still takes an in-flight pick (router copies included)")
    s.lacks(pend, "router_mark_[rx] != 0", "no router-copy skip is keyed on the lease mark (deleted 2026-12-11)")

    # --- 3. the lease mechanism in pool.cpp: split, TTL, floor, guards, no second allocator.
    ask = between(pool, "bool Engine::router_cache_ask(int il, int e, const uint8_t* used) {",
                  "// With the brain on (HYPER_BRAIN unset arms it")
    s.check(bool(ask), "router_cache_ask is found in pool.cpp")
    s.has(pool, "constexpr int kRouterCacheSplit = 256;", "the split is a named constant (PENDING sim controller)")
    s.has(pool, "constexpr int64_t kRouterCacheTtlDefault = 64;", "the TTL default is a named constant")
    s.has(pool, 'std::getenv("HYPER_QWEN4_ROUTER_CACHE_TTL_TOKENS")', "the TTL is arm-tunable by env, read once")
    s.has(ask, "if (router_live_ >= kRouterCacheSplit) {", "the split bound refuses by name")
    s.has(ask, "++router_refused_split_;", "a split refusal is counted for the controller")
    s.has(ask, "router_until_[x] = answer_written_ + router_cache_ttl_tokens();",
          "the lease expires TTL written tokens after the ask")
    s.has(ask, "router_until_[xo] <= answer_written_", "an expired lease is the first victim scanned")
    s.has(ask, "if (policy_ && !policy_->worth_swap(x)) {", "the demand admission gate is the promo ask's own")
    s.has(ask, "policy_->swap_wins(x, b, xo, b,", "a non-lease victim still needs swap_wins (the expert-cache floor)")
    s.has(ask, "++router_refused_floor_;", "floor refusals are counted, never silent")
    s.has(ask, "policy_->is_protected(xo) || policy_->imminent(xo)", "protected/imminent residents are never victims")
    s.has(ask, "used[(size_t) o] != 0", "a slot this call routed is never a router victim")
    s.has(ask, "coming_[x] != 0 || in_flight_swap(il, e) != nullptr", "already-on-its-way is refused, never doubled")
    s.has(ask, "Swap* s = swap_acquire_locked();", "entry acquisition grows the table: no free entry never refuses")
    s.lacks(ask, "if (s == nullptr) {", "no refusal-on-full path remains in the router ask")
    s.check("cudaMalloc" not in ask, "no VRAM is allocated: the victim's slot is reused (free-VRAM bound)")
    s.has(ask, "uint8_t*& given = L.slot[(size_t) victim];", "the handover is the demand ask's own (no second allocator)")
    s.has(ask, "s->ahead = false;", "a routed pick is demand (Mandatory), not a prediction")
    s.has(ask, "swap_cv_.notify_one();", "the follower is woken under swap_m_, as ask_vram does")
    s.has(ask, "router_mark_[x] = 1;", "the asking expert is leased at the ask")

    # --- 4. expired leases first at the other two in-scope ask sites; brain gate untouched.
    brain_ask = between(pool, "bool ask_vram(int il, int ex, const uint8_t* used, unsigned long long* bytes) {",
                        "bool apply(const hyper::net_load::Move& m,")
    s.has(brain_ask, "victim_exp", "ask_vram prefers an expired router lease")
    s.has(promo, "victim_exp", "the promo scan prefers an expired router lease")
    s.eq(pool.count("brain_slot_mutation_allowed("), 3,
         "three brain gate sites, one rule: the router ask adds no fourth (demand path, not brain)")

    # --- 5. state: members sized at load beside coming_, counters named for the controller.
    s.has(engine_hpp, "std::vector<uint8_t> router_mark_;", "the lease marks are engine state, like coming_")
    s.has(engine_hpp, "std::vector<int64_t> router_until_;", "the lease expiries are engine state")
    s.has(engine_hpp, "int64_t router_live_ = 0;", "the live-lease counter is named")
    s.has(engine_hpp, "router_asks_ = 0, router_hits_ = 0;", "ask/hit counter hooks are named")
    s.has(engine_hpp, "router_refused_split_ = 0, router_refused_floor_ = 0, router_refused_busy_ = 0;",
          "the three refusal counters are named")
    s.has(experts_cpp, "router_mark_.assign(ne_all, 0);", "marks are sized at load beside coming_ (no ask-time resize)")
    s.has(moe_body, "++router_hits_;", "a resident hit on a leased slot feeds the controller's hook")

    # --- 6. no other engine learns the arm.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("ROUTER_CACHE" not in text, f"{unit} keeps its own path")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
