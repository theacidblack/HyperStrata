"""The doorbell poll's outcome book on the HYPER_MOE_TIME line (moe.cpp fence, residency.cpp print).

The doorbell fence audit (78d9fcdbd) left a discriminator unresolved: route_wait/fence near 8.6 ms matches
exhausting the 65536-poll kSpinBound (about 130 ns a poll), but nobody knew whether bound exhaustion happens
once a request or per layer, because State::giveups lumps a bound miss and a device give-up into one count.
Blind-tuning kSpinBound without that number is banned, so this shapes the instrument only:

- five plain counters (bell_fences, bell_ready, bell_bound, bell_giveup, bell_max_poll) beside the overlap
  book in moe.cpp, incremented at sites the fence already takes, every one behind moe()'s cached `timed`
  bool (HYPER_MOE_TIME, read once at start-up).  Off costs the one predictable branch a poll iteration -
  an instrument is not free, and two same-binary runs still owe the proof (qwen4 AGENTS.md section 4);
  on, the cost is one integer add a fence plus the max compare, no atomics, no new syncs.
- bell_bound is a poll that ran, fell back, and left the give-up word clear (the host cleared it when the
  block was rung, so clear means the device never gave up: the loop exhausted the bound, closing read
  missed too).  bell_giveup is the cut-1 early exit: the word set in the fallback arm.  A closing-read save
  counts bell_ready with polls == kSpinBound, so bell_max_poll at the bound beside bell_ready > 0 names
  that case and not a fallback.
- The per-request print lives in residency.cpp (adapt_half's moe-time line; moe.cpp has no per-request
  print hook), so the counters are defined with external linkage in moe.cpp and declared extern there,
  exactly as g_overlap_hit/miss already cross.  doorbell.hpp needs no seam: the give-up word is already
  read in moe.cpp's poll (every 16th iteration), and no poll bound, fallback arm or ordering moves.

Fails on revert: dropping any counter definition, gate, classification site, the max update, an extern, a
reset or a print field fails its checks; making a counter atomic or adding a sync in the fence fails too.
Answers unchanged by construction: the poll loop's bound, ready/give-up reads and closing read, the event
fallback's synchronise and copies, and the consumed raise are pinned verbatim below.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]

COUNTERS = ("g_bell_fences", "g_bell_ready", "g_bell_bound", "g_bell_giveup", "g_bell_max_poll")


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_moe_bell_counters")
    moe = (DEV / "src/hyper/arch/qwen4/runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    residency = (DEV / "src/hyper/arch/qwen4/runtime/engine/experts/residency.cpp").read_text(encoding="utf-8")

    fence = between(moe, "const auto fence = [&]() {", "// block_pass_ is the one caller")
    moe_time_block = between(residency, "if (moe_time_line) {", "// The layers that waited longest")
    s.check(bool(fence), "the fence lambda is found")
    s.check(bool(moe_time_block), "the moe-time print block is found")

    # --- the counters: plain integers beside the overlap book, external linkage for the residency print.
    s.has(moe, "std::atomic<long long> g_overlap_wait_us{0};", "the overlap book is still there")
    for name in COUNTERS:
        s.has(moe, f"long long {name} = 0;", f"{name} is a plain long long in moe.cpp")
        s.lacks(moe, f"std::atomic<long long> {name}", f"{name} is not atomic")
        s.lacks(moe, f"{name}.fetch_add", f"{name} is never fetch_add-ed")
        s.lacks(moe, f"{name}.exchange", f"{name} is never exchanged")
        s.has(residency, f"extern long long {name};", f"residency.cpp declares {name} extern")
    s.check(moe.find("std::atomic<long long> g_overlap_wait_us{0};") <
            moe.find("long long g_bell_fences = 0;") <
            moe.find("bool Engine::moe(Layer& L, int il, int n,"),
            "the bell book sits beside the overlap book, before moe()")

    # --- the arm gate: moe()'s cached timed bool, read once from HYPER_MOE_TIME at start-up.
    s.has(moe, "const bool timed = moe_time_on();", "moe() caches the moe-time gate once")
    s.has(moe, 'return v != nullptr && v[0] == \'1\';', "the gate is HYPER_MOE_TIME=1, read once")
    s.has(residency, "static const bool moe_time_line = moe_time_on();",
          "the print keeps its own cached HYPER_MOE_TIME bool")

    # --- the counter sites, in fence order: poll count, fences+max, ready, then the fallback split.
    s.has(fence, "bool polled = false;", "the fence tracks whether the bounded poll ran")
    s.has(fence, "unsigned polls = 0;", "the fence keeps a local poll count")
    s.has(fence, "polled = true;", "engaged sets polled inside the block")
    s.check(fence.find("if (doorbell::engaged(doorbell_, doorbell_block_, n)) {") <
            fence.find("polled = true;"),
            "polled is set only on the engaged arm")
    s.has(fence, "if (timed) polls = i + 1;", "the poll count is kept only under timed")
    s.check(fence.find("if (timed) polls = i + 1;") <
            fence.find("if (*doorbell_block_.h_ready == want)"),
            "polls is captured before the ready read, so a ready break counts its own iteration")
    s.has(fence, "if (timed && polled) {", "fences and max are taken only under timed, only for a poll")
    s.has(fence, "++g_bell_fences;", "bell_fences counts each fence that ran the poll")
    s.has(fence, "if ((long long) polls > g_bell_max_poll) g_bell_max_poll = (long long) polls;",
          "bell_max_poll keeps the largest poll count")
    s.check(fence.find("if (!got) got = *doorbell_block_.h_ready == want;") <
            fence.find("++g_bell_fences;"),
            "the closing read lands before the fence is counted (a closing save poll == the bound)")
    s.has(fence, "if (timed) ++g_bell_ready;", "bell_ready is incremented under timed")
    s.check(fence.find("if (got && *doorbell_block_.h_giveup == 0) {") <
            fence.find("if (timed) ++g_bell_ready;") <
            fence.find("std::memcpy(h_rl_, doorbell_block_.h_rl,"),
            "bell_ready sits in the mapped-block arm, before its copies")
    s.has(fence, "++doorbell_.giveups;", "the lumped giveups counter is untouched")
    s.has(fence, "if (*doorbell_block_.h_giveup != 0)\n                        ++g_bell_giveup;",
          "a set give-up word in the fallback arm is bell_giveup (the cut-1 early exit)")
    s.has(fence, "else if (polled)\n                        ++g_bell_bound;",
          "a polled fallback with the word clear is bell_bound (the bound was exhausted)")
    s.check(fence.find("++doorbell_.giveups;") <
            fence.find("++g_bell_giveup;") <
            fence.find("++g_bell_bound;") <
            fence.find('ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");'),
            "the split is classified in the fallback arm, before its synchronise")

    # --- answers unchanged: bound, reads, closing read, fallback and consumed raise verbatim, no new sync.
    s.has(fence, "for (unsigned i = 0; i < spin_bound; ++i) {",
          "the poll bound is doorbell::spin_bound() (kSpinBound when HYPER_QWEN4_DOORBELL_BOUND is unset)")
    s.has(fence, "if (*doorbell_block_.h_ready == want) {", "ready is still read first each round")
    s.has(fence, "if ((i & 15u) == 15u && *doorbell_block_.h_giveup != 0) break;",
          "the give-up word is still read every 16th iteration")
    s.has(fence, "if (!got) got = *doorbell_block_.h_ready == want;",
          "the closing read beyond the bound is unchanged")
    s.has(fence, 'ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");',
          "the fallback still synchronises ev_ before copying")
    s.has(fence, "ck(cudaMemcpy(h_rl_, rl_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost), \"router\");",
          "the fallback still copies the scores from the device buffer")
    s.has(fence, "ck(cudaMemcpy(h_x_, xn_, (size_t) n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost), \"router\");",
          "the fallback still copies the experts' input from the device buffer")
    s.has(fence, "*doorbell_block_.h_sense = want;",
          "the consumed word is still raised after either arm")
    s.eq(fence.count("cudaStreamSynchronize("), 0, "the fence adds no stream drain")
    s.eq(fence.count("cudaEventSynchronize("), 2,
         "the fence still synchronises ev_ exactly twice (fallback and the router_spin=0 arm)")

    # --- the per-request print: fields appended to the existing line, counters reset as they are read.
    for var in ("bell_fences", "bell_ready", "bell_bound", "bell_giveup", "bell_max_poll"):
        s.has(moe_time_block, f"const long long {var} = g_{var};",
              f"the print reads g_{var} into {var}")
        s.has(moe_time_block, f"g_{var} = 0;", f"the print resets g_{var} for the next request")
    s.has(residency,
          '"bell_fences %lld, bell_ready %lld, bell_bound %lld, bell_giveup %lld, bell_max_poll %lld\\n"',
          "the decode moe line carries the five bell fields")
    s.has(residency, "oh, om, oms, bell_fences, bell_ready, bell_bound, bell_giveup, bell_max_poll);",
          "the bell fields are the line's last arguments")
    s.has(residency, '"route_wait %.0f ms, %lld router fences, %lld card-routed layers, gpu_experts %lld, "',
          "the existing fields keep their order ahead of the bell trail")
    # Every increment in the fence is behind timed: no bare bell counter takes outside a timed gate.
    for name in COUNTERS:
        for needle in (f"++{name}",):
            for hit in [i for i in range(len(fence)) if fence.startswith(needle, i)]:
                window = fence[max(0, hit - 200):hit]
                s.check("timed" in window, f"{needle} at fence offset {hit} sits under a timed gate")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
