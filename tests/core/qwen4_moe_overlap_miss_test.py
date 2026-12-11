"""tests/core/qwen4_moe_overlap_miss_test.py - the in-flight claim waits behind the launches.

Owner doctrine (2026-12-11): preload what the router picks, keep hot experts resident, and
OVERLAP compute during misses - never wait idle.

Before this cut, moe()'s classification loop waited on each in-flight copy inline
(wait_and_claim at the expert's point of use, moe.cpp).  A copy still queued in the follower
(kAsked) made the host spin there, and even a sent copy's claim ran there - all of it BEFORE
this chunk's resident hits were launched on st_ and before the CPU misses were dispatched, so
the card ran only the shared expert the caller had already queued.

HYPER_QWEN4_MOE_OVERLAP_MISS=1 (exact 1, off by default) records such a pick as pending
instead: the resident hits launch on st_, the CPU misses are posted, and only then is the
copy waited on and claimed and its group launched.  This test pins:

  1. the arm is exact-1 and off by default, so arm-off keeps today's inline wait;
  2. the deferral's eligibility gates (pipe path only; freeze, speculative hold and recording
     refused by name - every refusal keeps the inline wait);
  3. the launch-before-wait order at the dispatch site (hits, CPU post, claim, pending group),
     including the n_host == 0 branch and the early post standing down for a pending chunk;
  4. stream order at the claim: wait_and_claim enqueues the copy's done event on st_ before
     the pending launches are enqueued (experts.cpp), the slot is read only after the claim,
     and a claim that installs no slot is refused by name, never dropped in silence;
  5. the guards the cut must not move: the split and cpu-pipe reuse polls, the deferred router
     fence, and the miss-promote block that runs after every launch of the call.

Fails on revert: restoring the inline-only wait, dropping a gate, moving the claim ahead of
the hit launch or the CPU post, or dropping the named refusal each fail their checks below.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
MOE = SRC / "runtime/engine/experts/moe.cpp"
EXPERTS = SRC / "runtime/engine/experts.cpp"


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_moe_overlap_miss")
    moe = MOE.read_text(encoding="utf-8")
    experts = EXPERTS.read_text(encoding="utf-8")

    moe_body = between(moe, "bool Engine::moe(Layer& L, int il, int n, const std::function<void()>* first) {",
                       "// The CPU's experts of n tokens into the routed experts' sum")
    s.check(bool(moe_body), "moe() body found")

    # --- 1. the arm: exact `1` only, off by default; arm-off is today's inline wait.
    arm = between(moe, "bool moe_overlap_miss_arm() {", "\n}\n", )
    s.check(bool(arm), "the moe_overlap_miss_arm reader is found")
    s.has(arm, 'std::getenv("HYPER_QWEN4_MOE_OVERLAP_MISS")', "the arm env is named")
    s.has(arm, "v != nullptr && v[0] == '1' && v[1] == '\\0'",
          "only the exact word 1 arms it (unset/any other word is off)")
    cls = between(moe_body, "if (prefetch_on_ && !block_pass_ && !recording_ && !L.slot[e]) {",
                  "if (const uint8_t* s = L.slot[e]) {")
    s.check(bool(cls), "the in-flight classification block is found")
    s.has(cls, "if (overlap_miss && n_pend_picks < kCpuRows * kMaxUsed) {",
          "the pending record is taken only under the arm")
    s.has(cls, "pend_picks[n_pend_picks++] = {we, at + t, (int) e};",
          "a pending pick keeps the weight and row it would carry into cached[]")
    s.has(cls, "pend_claims[n_pend_claims++] = {ps, (int) e};",
          "one claim is recorded per distinct in-flight expert")
    s.check(cls.find("pend_picks[n_pend_picks++]") < cls.find("wait_and_claim(*ps);"),
            "the pending record precedes (and replaces) the inline wait when armed")
    s.has(cls, "wait_and_claim(*ps);",
          "arm off (and every refused path) keeps today's inline wait statement")

    # --- 2. eligibility: only where the ordering can be proven.
    s.has(moe_body,
          "const bool overlap_miss = moe_overlap_miss_arm() && pipe && prefetch_on_ && !freeze_experts_ &&\n"
          "                                  !spec_hold_ && !recording_;",
          "deferral requires the arm, the pipe path and prefetch, and refuses freeze/spec/recording")

    # --- 3. launch-before-wait at the dispatch sites.
    s.has(moe_body, "if (early_post && n_host > 0 && !overlap_pending) do_post(prepare(), Clock::now());",
          "the early CPU post stands down for a pending chunk so it can go out after the hit launch")
    zero = between(moe_body, "if (n_host == 0) {", "continue;\n        }\n        any_host = true;")
    s.check(bool(zero), "the n_host == 0 branch is found")
    s.check(zero.find("launch_some(cached, n_cached, true);") < zero.find("claim_pending();") <
            zero.find("launch_some(pcached, n_pcached, false);"),
            "no-host chunk: hits launch, then the claim, then the pending group")
    disp = between(moe_body, "        if (overlap_pending) {\n            if (n_cached > 0) launch_some(cached, n_cached, true);",
                   "} else if (!early_post) {")
    s.check(bool(disp), "the pending dispatch block is found")
    s.check(disp.find("launch_some(cached, n_cached, true);") < disp.find("do_post(wait, t0);") <
            disp.find("claim_pending();") < disp.find("launch_some(pcached, n_pcached, false);"),
            "dispatch order: resident hits on st_, CPU post, in-flight claim, pending group")
    s.has(moe_body, "if (!overlap_pending && pipe && n_cached > 0) launch();",
          "the ordinary pipe launch is stood down only for a pending chunk")
    s.has(moe_body, "const std::function<void()> launch = [&] { launch_some(cached, n_cached, true); };",
          "the one-list launch the blocking path hands to a worker is the ranged launch over cached[]")
    s.has(moe_body, "stats_.gpu_experts += n_cached + n_split;",
          "the ordinary GPU count statement is unchanged")
    s.has(moe_body, "if (overlap_miss) stats_.gpu_experts += n_pend_picks;",
          "pending picks are counted as GPU experts only when the arm deferred them")

    # --- 4. stream order at the claim, and the named refusal.
    wait_claim = between(experts, "void Engine::wait_and_claim(Swap& s) {", "\n}\n")
    s.check(bool(wait_claim), "wait_and_claim is found in experts.cpp")
    s.has(wait_claim, "ck(cudaStreamWaitEvent(cs(st_), s.done, 0), \"expert prefetch\");",
          "the claim enqueues the copy's done event on st_ (stream order before later launches)")
    s.has(wait_claim, "claim_swap(s);", "the claim still installs the slot through claim_swap")
    claim = between(moe_body, "const auto claim_pending = [&]() {", "\n        };")
    s.check(bool(claim), "claim_pending is found")
    s.check(claim.find("wait_and_claim(*pend_claims[q].s);") <
            claim.find("pcached[n_pcached++] = {L.slot[(size_t) pend_picks[q].e]"),
            "pending slots are read only after their copy was waited on and claimed")
    s.has(claim, "throw std::runtime_error(",
          "a claim that installs no slot throws instead of dropping the pick")
    s.has(claim, "claimed expert has no slot", "the refusal names the overlap-miss claim")

    # --- 5. the guards this cut must not move.
    s.has(moe, "copied == cudaErrorNotReady; ++spins",
          "the cpu-pipe slot reuse guard still polls before its slot is written")
    s.has(moe, "split_ready == cudaErrorNotReady; ++spins",
          "the split lane's staging reuse guard still polls before h_split_ is written")
    s.has(moe_body, "// route() reads h_rl_ from here on",
          "the router fence still sits at its last legal point, ahead of the route read")
    promo = between(moe_body, "if (n_promo > 0) {", "\n    if (timed) {")
    s.check(bool(promo), "the miss-promote block is found")
    s.has(promo, "promo_used[(size_t) o] != 0", "a slot this call routed is still never a promo victim")
    s.has(promo, "s->at.store(Swap::kAsked);", "the promo ask still hands the slot over after the launches")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
