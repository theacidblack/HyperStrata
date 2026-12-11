"""HYPER_QWEN4_DOORBELL_BOUND: the router doorbell host poll's cut-only numeric bound (doorbell.hpp + moe.cpp fence).

Measured shape (2026-12-11 A/B, HYPER_MOE_TIME=1, HYPER_QWEN4_ROUTER_CACHE=1): bell_fences 73, bell_ready 41,
bell_bound 32 (44%), bell_giveup 0, bell_max_poll 65536.  An exhausted fence today spins the full kSpinBound
and then takes the event fallback anyway, so the spin past the last possible useful poll is pure wait.  A
provably-safe useful-work item inside the spin does not exist at this site: moe()'s fence is already deferred
to its last legal points (router_join: the read-ahead read and the route read), and inside the poll nothing
may read h_rl_/h_ahead_ before the publication is consumed or ev_ is waited.  So the cut is the bound itself,
reaching the existing single ev_ fallback earlier - no second spin loop is added.

The arm, exact-shape like HYPER_QWEN4_PREFILL_CHUNK / HYPER_QWEN4_MMQ_ROWS:

- doorbell::kSpinBound stays 65536 (1u << 16) and spin_bound() defaults to it: unset or empty keeps today's
  poll bound, statement for statement (same ready-first reads, give-up word every 16th, cpu_relax, closing
  read, classification, fallback synchronise and copies, consumed raise).
- An explicit value is exact digits 0..65536 only (0 keeps the closing read, then the fallback).  Junk, a
  sign, trailing text, and a value above 65536 are refused by name and the decision carries kSpinBound: this
  arm only cuts today's bound, never raises it, and a refused value is never silently clamped to a neighbour.
- The fence reads the bound once (spin_bound() caches the parse) at its one engaged site, before its one poll
  loop.  On exhaustion or a missed closing read it lands in the same fallback as before, in the same order.
  ev_ is created at load (ev_row_[0]) before any moe_router() can publish, and the fallback's
  ck(cudaEventSynchronize(ev_), "router") names the refusal if that event is ever unavailable.
- Untouched: the device publish bound and kernels (doorbell.cu), the give-up word logic and its every-16th
  early exit, publish/consume semantics (h_sense raised once, after either arm), and cpu_rows::kSpinBound.

Fails on revert: restoring the literal kSpinBound loop, dropping the parse/refusals, making unset differ from
kSpinBound, or adding any sync or second spin loop in the fence each fail their checks below.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def text_at(rel: str) -> str:
    """The source, LF-normalized so one marker is written once whatever the file's ending."""
    return (SRC / rel).read_text(encoding="utf-8").replace("\r\n", "\n")


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_doorbell_bound")
    doorbell = text_at("runtime/doorbell.hpp")
    doorbell_cu = text_at("runtime/doorbell.cu")
    moe = text_at("runtime/engine/experts/moe.cpp")
    load = text_at("runtime/engine/load.cpp")

    arm = between(doorbell, "inline constexpr const char* kEnvSpinBound", "// The device's bound, deliberately smaller.")
    fence = between(moe, "const auto fence = [&]() {", "// block_pass_ is the one caller")
    s.check(bool(arm), "the bound arm is found in doorbell.hpp")
    s.check(bool(fence), "the fence lambda is found")

    # --- the default constant is unchanged, in both namespaces it already stood in; the device bound too.
    s.eq(doorbell.count("constexpr unsigned kSpinBound = 1u << 16;"), 2,
         "kSpinBound is still 65536 in the router and cpu_rows namespaces")
    s.has(doorbell, "constexpr unsigned kDeviceSpinBound = 1u << 10;",
          "the router device publish bound is unchanged")
    s.has(arm, "unsigned bound = kSpinBound;", "the decision's default is kSpinBound itself, not a copy")
    s.has(arm, "if (value == nullptr || value[0] == '\\0') return {};",
          "unset or empty keeps kSpinBound, no refusal")

    # --- the arm: exact digits 0..65536, junk and above refused by name carrying the default (never clamped).
    s.has(arm, 'inline constexpr const char* kEnvSpinBound = "HYPER_QWEN4_DOORBELL_BOUND";', "the arm has its name")
    s.has(arm, "if (*p < '0' || *p > '9')", "only exact digits are a poll count")
    s.has(arm, 'return {kSpinBound, "HYPER_QWEN4_DOORBELL_BOUND is refused: an exact poll count 0..65536 "',
          "junk is refused by name and the decision carries kSpinBound")
    s.has(arm, "(unset keeps 65536)", "the junk refusal names the control value")
    s.has(arm, "if (n > kSpinBound)", "a number past the bound stops accumulating, never overflows")
    s.has(arm, "if (over || n > kSpinBound)", "the over-bound check stands before the range is accepted")
    s.has(arm, 'return {kSpinBound, "HYPER_QWEN4_DOORBELL_BOUND is refused: above 65536 polls; this arm only cuts "',
          "above 65536 is refused by name and carries kSpinBound (cut-only, never clamped up or accepted)")
    s.has(arm, "today's bound, never raises it", "the above refusal names the cut-only law")
    s.has(arm, "return {n, nullptr};", "a value in 0..65536 is the bound (0 keeps the closing read, then falls back)")

    # --- read once: spin_bound() caches the parse and names a refusal once, keeping the default.
    s.has(arm, "static const unsigned bound = [] {", "the bound is parsed once per process")
    s.has(arm, "parse_spin_bound(std::getenv(kEnvSpinBound))", "the cached parse reads the one env name")
    s.has(arm, "if (d.refusal != nullptr)", "a refused value is answered, not ignored")
    s.has(arm, '"hyper: qwen4 doorbell: %s; keeping %u polls\\n"', "the refusal is printed by name, keeping the default")
    s.has(arm, "return d.bound;", "the cached decision's bound is the one the fence runs")
    s.has(arm, "return bound;", "spin_bound() returns the cached bound")

    # --- the fence: one cached bound at the one engaged site, feeding its one poll loop.
    s.has(fence, "const unsigned spin_bound = doorbell::spin_bound();", "the fence takes the cached bound once")
    s.eq(moe.count("doorbell::spin_bound()"), 1, "the arm is read at exactly one site in moe.cpp")
    s.lacks(fence, "i < doorbell::kSpinBound", "the fence no longer hard-codes the literal bound")
    s.has(fence, "for (unsigned i = 0; i < spin_bound; ++i) {", "the poll loop runs the arm's bound")
    s.eq(fence.count("for (unsigned i = 0; i < spin_bound; ++i) {"), 1, "there is exactly one doorbell poll loop")
    s.check(fence.find("if (doorbell::engaged(doorbell_, doorbell_block_, n)) {") <
            fence.find("polled = true;") <
            fence.find("const unsigned spin_bound = doorbell::spin_bound();") <
            fence.find("for (unsigned i = 0; i < spin_bound; ++i) {"),
            "the bound is taken only on the engaged arm, before its loop")

    # --- arm-off identity, verbatim: ready first, give-up word every 16th, relax, closing read, fallback, raise.
    s.has(fence, "if (*doorbell_block_.h_ready == want) {", "ready is still read first each round")
    s.has(fence, "if ((i & 15u) == 15u && *doorbell_block_.h_giveup != 0) break;",
          "the give-up word's early exit is untouched")
    s.has(fence, "hyper::platform::cpu_relax();", "the poll still relaxes between reads")
    s.has(fence, "if (!got) got = *doorbell_block_.h_ready == want;",
          "the closing read beyond the bound is unchanged (the bound=0 arm's one read)")
    s.check(fence.find("for (unsigned i = 0; i < spin_bound; ++i) {") <
            fence.find("if (*doorbell_block_.h_ready == want)") <
            fence.find("if ((i & 15u) == 15u && *doorbell_block_.h_giveup != 0) break;") <
            fence.find("if (!got) got = *doorbell_block_.h_ready == want;"),
            "loop body order is ready, giveup, then the closing read (arm-off verbatim)")

    # --- fallback site order: classification, then the single ev_ wait, then its copies, then the raise.
    s.has(fence, 'ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");',
          "the fallback still synchronises ev_ by name before copying")
    s.has(fence, "ev_done = true;", "the fallback still marks ev_ done for the skip below")
    s.has(fence, "ck(cudaMemcpy(h_rl_, rl_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost), \"router\");",
          "the fallback still copies the scores from the device buffer")
    s.has(fence, "ck(cudaMemcpy(h_x_, xn_, (size_t) n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost), \"router\");",
          "the fallback still copies the experts' input from the device buffer")
    s.has(fence, "*doorbell_block_.h_giveup = 0;", "the give-up word is still cleared after either arm")
    s.has(fence, "*doorbell_block_.h_sense = want;", "the consumed word is still raised after either arm")
    s.check(fence.find("++doorbell_.giveups;") <
            fence.find('ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");') <
            fence.find("ev_done = true;") <
            fence.find("ck(cudaMemcpy(h_rl_, rl_") <
            fence.find("*doorbell_block_.h_sense = want;"),
            "bound exhausted or missed closing read lands in the one ev_ fallback, earlier, in the same order")
    s.check(fence.find("ck(cudaMemcpy(h_x_, xn_") <
            fence.find("*doorbell_block_.h_giveup = 0;") <
            fence.find("*doorbell_block_.h_sense = want;"),
            "copies, give-up clear and consumed raise keep their order")
    s.eq(fence.count("*doorbell_block_.h_sense = want;"), 1,
         "publish/consume semantics untouched: the consumed word is raised exactly once")

    # --- no second spin loop, no new sync on either arm; the event the fallback waits on exists before any publish.
    s.eq(fence.count("cudaEventSynchronize("), 2,
         "the fence still synchronises ev_ exactly twice (fallback and the router_spin=0 arm): no new wait added")
    s.eq(fence.count("cudaStreamSynchronize("), 0, "the fence adds no stream drain")
    s.has(load, "ev_ = ev_row_[0];",
          "ev_ is created at load before any moe_router() can publish (the fallback's event is never absent there)")
    s.check(fence.find('ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");') <
            fence.find("ev_done = true;"),
            "an unavailable event fails by name at the fallback's ck, before ev_done is marked")

    # --- untouched owners: the device publish path never sees the arm; the ring's bound is not this arm.
    s.lacks(doorbell_cu, "DOORBELL_BOUND", "doorbell.cu (the publish kernels) is untouched by the host bound arm")
    s.lacks(doorbell_cu, "spin_bound", "the device side keeps kDeviceSpinBound, not the host override")
    s.lacks(arm, "cpu_rows", "the arm is the router host poll's only; the cpu_rows ring bound stays its own")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
