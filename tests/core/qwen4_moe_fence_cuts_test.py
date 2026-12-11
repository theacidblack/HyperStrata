"""The decode expert path's fence cuts in moe.cpp, each ordering-identical by construction.

Landed 2026-12-11 (the kill1 route_wait audit: 2307 ms over 268 router fences):

1. Doorbell give-up early exit.  The fence poll loop now also reads the device give-up word (every 16th
   iteration): publish_kernel writes giveup=1 and returns without writing ready (doorbell.cu), so a giveup
   observed means this step will never publish, and the rest of kSpinBound is spin spent proving nothing.
   The exit takes the same event fallback (ev_ synchronise, then the two plain copies) as a bound miss did;
   ready is still read first every iteration and the closing read matches wait_ready()'s.
2. No second ev_ poll after the fallback.  The fallback already synchronised ev_, and nothing re-records
   ev_ between that synchronise and the poll after it (the re-record is the next layer's, in decode.cpp),
   so the poll block is skipped when ev_done.  The read-ahead case still polls: a ready word does not
   order the lookahead copy on h_ahead_, ev_ does.
3. The two reuse guards poll their event instead of blocking on it (the cpu-pipe slot copy and the split
   lane's staging copy), as the router fence and the landed waits already poll theirs.  Same event, same
   completion waited for, same host write after it; a landed copy answers the first query at once.
4. The split lane's cudaStreamWaitEvent on its own stream is gone: the copies and every launch below are
   on cs(st_) (the identity cast), so stream order already runs them after the copies.  The recorded event
   stays: the next group's host-side reuse guard queries it.

Untouched, on purpose: the fence's placement (the cpu_join_map law's last legal points), the landed polls
in the card lane, and every wait that protects a different stream's work.

Fails on revert: restoring wait_ready() at the fence, dropping the ev_done skip, restoring either
blocking synchronise, or restoring the split lane's same-stream wait each fail their checks below.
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
    s = Suite("qwen4_moe_fence_cuts")
    moe = (DEV / "src/hyper/arch/qwen4/runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")

    fence = between(moe, "const auto fence = [&]() {", "// block_pass_ is the one caller")
    moe_body = between(moe, "bool Engine::moe(Layer& L, int il, int n, const std::function<void()>* first) {",
                       "// The CPU's experts of n tokens into the routed experts' sum")
    s.check(bool(fence), "the fence lambda is found")
    s.check(bool(moe_body), "moe() body found")

    # --- 1. the give-up word ends the bounded poll early; the fallback is unchanged.
    s.has(fence, "for (unsigned i = 0; i < spin_bound; ++i) {",
          "the poll keeps the doorbell spin bound (kSpinBound when HYPER_QWEN4_DOORBELL_BOUND is unset)")
    s.has(fence, "if ((i & 15u) == 15u && *doorbell_block_.h_giveup != 0) break;",
          "a device give-up breaks the poll")
    s.check(fence.find("if (*doorbell_block_.h_ready == want)") <
            fence.find("if ((i & 15u) == 15u && *doorbell_block_.h_giveup != 0) break;"),
            "ready is read before giveup each round (the published case costs one read)")
    s.check(fence.find("if ((i & 15u) == 15u && *doorbell_block_.h_giveup != 0) break;") <
            fence.find("++doorbell_.giveups;"),
            "the give-up exit lands in the same fallback, earlier")
    s.has(fence, "if (!got) got = *doorbell_block_.h_ready == want;",
          "the closing read matches wait_ready()'s")
    s.lacks(fence, "doorbell::wait_ready(doorbell_block_.h_ready",
            "the plain wait_ready() call is replaced by the giveup-aware poll")
    s.has(fence, 'ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");',
          "the fallback still synchronises ev_ before copying (st_ is non-blocking)")
    s.has(fence, "ck(cudaMemcpy(h_rl_, rl_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost), \"router\");",
          "the fallback still copies the scores from the device buffer")
    s.has(fence, "ck(cudaMemcpy(h_x_, xn_, (size_t) n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost), \"router\");",
          "the fallback still copies the experts' input from the device buffer")
    s.has(fence, "*doorbell_block_.h_sense = want;",
          "the consumed word is still raised after either arm")

    # --- 2. no second ev_ poll once the fallback synchronised it; the read-ahead poll stays.
    s.has(fence, "bool ev_done = false;", "the fence tracks the fallback's ev_ synchronise")
    s.check(fence.find('ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");') <
            fence.find("ev_done = true;"),
            "ev_done is set by the synchronise that already ordered ev_")
    s.has(fence, "if (!ev_done && (!served || (prefetch_k_ > 0 && !block_pass_ && n <= 16))) {",
          "the ev_ poll is skipped only when the fallback already waited on it")
    s.has(fence, "cudaEventQuery((cudaEvent_t) ev_) == cudaErrorNotReady",
          "the read-ahead case still polls ev_ (ready does not order h_ahead_)")

    # --- the fence's placement is the cpu_join_map law's: top (block pass / arm off), read-ahead, route.
    s.check(moe_body.find("if (!router_join || block_pass_) fence();") >= 0,
            "the early fence (control arm / block pass) is kept")
    s.check(moe_body.find("if (!router_join || block_pass_) fence();") <
            moe_body.find("fence();\n        size_t part = 0;"),
            "the read-ahead fence is the next fence taken")
    s.check(moe_body.find("fence();\n        size_t part = 0;") <
            moe_body.find("pool_ahead(j, n, part, prefetch_k_);"),
            "the read-ahead fence still precedes the h_ahead_ read")
    s.check(moe_body.find("// route() reads h_rl_ from here on") <
            moe_body.find("fence();\n    // HYPER_QWEN4_VERIFY_DEVICE_HITS"),
            "the deferred fence sits at the route read, the last legal point")

    # --- 3. the reuse guards poll their events; the slot write still follows the wait.
    s.lacks(moe, "cudaEventSynchronize((cudaEvent_t) g_pipe_sums.ev[slot])",
            "the cpu-pipe slot guard polls instead of blocking")
    s.has(moe, "copied == cudaErrorNotReady; ++spins", "the cpu-pipe guard is a query poll")
    s.has(moe, 'ck(copied, "cpu experts sum");', "a real query error still surfaces at the cpu-pipe guard")
    s.check(moe.find("copied == cudaErrorNotReady; ++spins") < moe.find("g_pipe_sums.slot = slot;"),
            "the pipe slot is taken only after its last copy's event completed")
    s.lacks(moe, "cudaEventSynchronize((cudaEvent_t) ev_split_)",
            "the split lane's reuse guard polls instead of blocking")
    s.has(moe, "split_ready == cudaErrorNotReady; ++spins", "the split reuse guard is a query poll")
    s.has(moe, 'ck(split_ready, "split experts");', "a real query error still surfaces at the split guard")
    s.check(moe.find("split_ready == cudaErrorNotReady; ++spins") <
            moe.find("get(h_split_ + (size_t) j * step, x.gate, L.gu_bytes);"),
            "h_split_ is written only after the previous group's copies completed")

    # --- 4. no same-stream wait on ev_split_; the record stays for the next group's guard.
    s.lacks(moe, "cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_split_, 0)",
            "the split lane does not wait on its own stream's event")
    s.has(moe, 'ck(cudaEventRecord((cudaEvent_t) ev_split_, cs(st_)), "split experts");',
          "the split copies' event is still recorded for the next group")
    s.check(moe.find('ck(cudaEventRecord((cudaEvent_t) ev_split_, cs(st_)), "split experts");') <
            moe.find("gate_up.w[j] = split_stage_ + (size_t) j * step;"),
            "the record precedes the launches stream order already covers")

    # --- nothing else moved: one stream drain in the file (the device-hits fallback), landed polls kept.
    s.eq(moe.count("cudaStreamSynchronize("), 1,
         "the only stream drain left is device_hits_produce()'s fallback")
    s.eq(moe.count("cudaEventQuery(g_mixed.landed)"), 2,
         "both card lanes still poll the landed copy exactly once each")
    s.eq(moe.count("cudaEventSynchronize((cudaEvent_t) ev_)"), 2,
         "ev_ is still synchronised by the fallback and the router_spin=0 arm")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
