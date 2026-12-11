"""tests/core/qwen4_cpu_prewarm_test.py - HYPER_QWEN4_CPU_PREWARM=1 faults an expert's mapped pages
on a dedicated thread while the follower copies that expert (owner idea 2026-12-11: CPU + PCIe + NVMe
overlap; kill the miss latency, do not add CPU compute).

At router_cache_ask (pool.cpp) a granted mapped-NVMe ask (`from < 0 && mapped`) enqueues the expert
BEFORE its kAsked store and wakeup, so the touch races the copy start.  A dedicated thread (experts.cpp
cpu_prewarm_loop) volatile-reads one byte a page over the expert's gate/up/down spans (expert_bytes),
read-only: it writes no slot, no pinned buffer and no pool state, so it cannot race the follower copy,
which reads that same const mapping into its pinned buffer.  The follower and its lanes are unchanged:
the NVMe lane's `mapped || !read_file(...)` memcpy degenerates to a warm read when the touches landed
first.  RAM copies (from >= 0, bytes already in a pool slot) and unmapped copies (read_file streams,
pages deliberately out of the working set) enqueue nothing.  The miss-promote ask in moe.cpp enqueues
nothing - router only, by name.

Arm: exact `1`, default OFF (off = today byte for byte: no thread, no queue, no state).  Threads:
HYPER_QWEN4_CPU_PREWARM_THREADS default 1, junk/trailing/<=0 keep 1, clamp 4 then a hw/4 spare floor 1.
Queue: kCpuPrewarmQueueCap refuse-new (oldest ask kept, needed soonest), dedup by coming_/in-flight at
the ask plus prewarm_state_ while queued or running.  Dedicated threads on their own queue, never the
compute/staging pools, so a touch cannot starve CPU expert compute.

Source-shape only: no card, no model, no build.  Fails on revert: dropping the arm, the enqueue order,
a dedup/bound refusal, the read-only touch, the thread start or the destructor join fails checks below.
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
    s = Suite("qwen4_cpu_prewarm")
    experts = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")
    pool = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    engine_cpp = (SRC / "runtime/engine.cpp").read_text(encoding="utf-8")
    agents = (SRC / "AGENTS.md").read_text(encoding="utf-8")
    catalogue = (DEV / "tests/README.md").read_text(encoding="utf-8")

    # --- 1. the arm: exact `1` only, default off (reverted 2026-12-11); thread parse refusals named.
    arm = between(experts, "bool cpu_prewarm_armed() {", "\n}\n")
    s.check(bool(arm), "cpu_prewarm_armed is found")
    s.has(arm, 'std::getenv("HYPER_QWEN4_CPU_PREWARM")', "the arm env is named")
    s.has(arm, "return v && v[0] == '1' && v[1] == '\\0';",
          "exact `1` only: unset, empty and every other word keep today (default OFF)")

    start = between(experts, "prewarm_on_ = cpu_prewarm_armed();",
                    "if (lanes_on_) {   // the lanes first")
    s.check(bool(start), "the prewarm start in start_swaps is found")
    s.has(start, "if (prewarm_on_) {", "threads and state exist only under the arm")
    s.has(start, "int want = 1;", "thread count defaults to 1 when the env is unset")
    s.has(start, 'std::getenv("HYPER_QWEN4_CPU_PREWARM_THREADS")', "the thread env is named")
    s.has(start, "const long parsed = std::strtol(v, &end, 10);", "the thread word is parsed once")
    s.has(start, "if (end != v && *end == '\\0' && parsed > 0) want = (int) parsed;",
          "junk, trailing junk and <= 0 keep the default 1 (the named parse refusal)")
    s.has(start, "want = std::clamp(want, 1, kCpuPrewarmMaxThreads);",
          "a larger word clamps to kCpuPrewarmMaxThreads")
    s.has(start, "const int spare = hw ? std::max(1, (int) hw / 4) : 1;",
          "the spare is a quarter of the hardware threads, at least 1")
    s.has(start, "prewarm_threads_ = std::min(want, spare);",
          "oversubscription beyond the threads-auto spare is refused by the min")
    s.has(start, "prewarm_state_.assign(ne_all, 0);", "dedup state is sized at pool init beside coming_")
    s.has(start, "prewarm_thr_.emplace_back([this] { cpu_prewarm_loop(); });",
          "dedicated touch thread(s) start with the follower pool")
    s.has(engine_hpp, "static constexpr int kCpuPrewarmQueueCap = 64;", "the queue cap is a named constant")
    s.has(engine_hpp, "static constexpr int kCpuPrewarmMaxThreads = 4;", "the thread ceiling is a named constant")

    # --- 2. engine state: own threads, mutex, cv, queue, dedup marks and counters (no shared pool).
    for member in ("bool prewarm_on_ = false;", "int prewarm_threads_ = 0;",
                   "std::vector<std::thread> prewarm_thr_;", "std::mutex prewarm_m_;",
                   "std::condition_variable prewarm_cv_;", "std::deque<int64_t> prewarm_q_;",
                   "std::vector<uint8_t> prewarm_state_;", "bool prewarm_quit_ = false;",
                   "int64_t prewarm_enqueued_ = 0, prewarm_done_ = 0;",
                   "int64_t prewarm_refused_full_ = 0, prewarm_dedup_skipped_ = 0;"):
        s.has(engine_hpp, member, f"engine state names the prewarm member {member.split()[0]}")
    s.has(engine_hpp, "void cpu_prewarm_loop();", "the loop is declared beside the lane loops")
    s.has(engine_hpp, "void cpu_prewarm_enqueue(int il, int e);", "the enqueue is declared beside it")

    # --- 3. ask site (pool.cpp): mapped-NVMe gate, coming_ first, enqueue before kAsked and wakeup.
    ask = between(pool, "bool Engine::router_cache_ask(int il, int e, const uint8_t* used) {",
                  "// With the brain on (HYPER_BRAIN unset arms it")
    s.check(bool(ask), "router_cache_ask is found in pool.cpp")
    s.has(ask, "coming_[x] != 0 || in_flight_swap(il, e) != nullptr",
          "an already-on-its-way expert is refused before any enqueue (existing dedup state)")
    s.has(ask, "if (s->from < 0 && s->mapped) cpu_prewarm_enqueue(il, e);",
          "only a mapped NVMe copy enqueues: RAM reads a pool slot, unmapped streams via read_file")
    s.has(ask, "router only by name", "the miss-promote site is named as out of this slice")
    coming_at = ask.find("coming_[x] = 1;")
    enq_at = ask.find("cpu_prewarm_enqueue(il, e);")
    asked_at = ask.find("s->at.store(Swap::kAsked);")
    notify_at = ask.find("swap_cv_.notify_one();")
    s.check(0 <= coming_at < enq_at, "coming_ is claimed before the touch is queued")
    s.check(0 <= enq_at < asked_at,
            "the enqueue precedes the kAsked store: the touch races the copy start, not its wakeup")
    s.check(0 <= asked_at < notify_at, "the copy wakeup still follows the kAsked store, as today")
    s.eq(pool.count("cpu_prewarm_enqueue(il, e);"), 1, "one enqueue site in pool.cpp: the router ask")
    s.lacks(moe, "cpu_prewarm", "miss-promote (moe.cpp) enqueues nothing in this slice")

    # --- 4. enqueue: arm-off identity, dedup, bounded queue refuse-new, never blocks.
    enq = between(experts, "void Engine::cpu_prewarm_enqueue(int il, int e) {",
                  "// HYPER_QWEN4_CPU_PREWARM=1: fault one queued expert")
    s.check(bool(enq), "cpu_prewarm_enqueue is found in experts.cpp")
    s.has(enq, "if (!prewarm_on_ ||", "arm off: the enqueue is a no-op (today byte for byte)")
    s.has(enq, "if (prewarm_state_[x] != 0) {", "a queued or running touch is never queued twice")
    s.has(enq, "++prewarm_dedup_skipped_;", "a dedup refusal is counted, never silent")
    s.has(enq, "if (prewarm_q_.size() >= (size_t) kCpuPrewarmQueueCap) {",
          "a full queue refuses by the named bound")
    s.has(enq, "++prewarm_refused_full_;", "a full-queue refusal is counted (refuse-new, oldest kept)")
    s.has(enq, "prewarm_state_[x] = 1;", "the dedup mark is set at queueing, beside coming_")
    s.has(enq, "prewarm_q_.push_back((int64_t) x);", "the job queues its (layer, expert) flat id")
    s.has(enq, "++prewarm_enqueued_;", "a granted enqueue is counted")
    s.has(enq, "prewarm_cv_.notify_one();", "the touch thread is woken without blocking the asker")
    s.check(enq.find("prewarm_state_[x] != 0") < enq.find("kCpuPrewarmQueueCap") <
            enq.find("prewarm_q_.push_back"),
            "refusals precede the push: dedup, then bound, then queue")

    # --- 5. the loop: read-only touches over gate/up/down, lock released across the faults.
    spans = between(experts, "template <class F> void expert_bytes(const Layer& L, int e0, int e1, F&& f) {",
                    "// HYPER_QWEN4_CPU_PREWARM=1 exact only")
    for ptr in ("L.exp_gate + (size_t) e0 * L.gu_stride", "L.exp_up + (size_t) e0 * L.u_stride",
                "L.exp_down + (size_t) e0 * L.d_bytes"):
        s.has(spans, ptr, "prewarm touches the follower's own gate/up/down spans (expert_bytes)")
    touch = between(experts, "void cpu_prewarm_touch_span(const uint8_t* p, size_t n) {",
                    "}  // namespace")
    s.has(touch, "volatile uint8_t seen = 0;", "the touch is a volatile read (the PLE touch_page idiom)")
    s.has(touch, "seen = (uint8_t) (seen + p[at]);", "one byte a page faults the page onto this thread")
    s.has(touch, "seen = (uint8_t) (seen + p[n - 1]);", "the span's last page is faulted too")

    loop = between(experts, "void Engine::cpu_prewarm_loop() {",
                   "// HYPER_QWEN4_ROUTER_CACHE=1: the follower as dispatcher")
    s.check(bool(loop), "cpu_prewarm_loop is found in experts.cpp")
    s.has(loop, "prewarm_cv_.wait(lk, [&] { return prewarm_quit_ || !prewarm_q_.empty(); });",
          "the loop waits on its own queue or the stop")
    s.has(loop, "expert_bytes(L, e, e + 1, [](const uint8_t* p, size_t n) { cpu_prewarm_touch_span(p, n); });",
          "one expert's three spans are faulted read-only")
    pop_at = loop.find("prewarm_q_.pop_front();")
    touch_at = loop.find("expert_bytes(L, e, e + 1,")
    clear_at = loop.find("prewarm_state_[(size_t) x] = 0;")
    s.check(0 <= pop_at < touch_at, "the job is popped under prewarm_m_ before any fault")
    s.check(0 <= touch_at < clear_at,
            "the mark clears only after the touches: prewarm_m_ is not held across the faults")
    s.has(loop, "++prewarm_done_;", "a finished touch is counted")
    s.has(experts, "only READS the", "the ordering-safety comment states the read-only law")
    s.has(experts, "cannot race the follower copy", "the safety comment names why no slot race exists")
    for gone in ("s->slot", "pool_at(", "read_file(", "cudaMemcpy", "pool_queue",
                 "pool_jobs_", "pool_pages_", "workers_", "stagers_", "prewarm_q_.push_back"):
        s.lacks(loop, gone, f"the loop writes no slot/buffer and serves no compute queue ({gone})")

    # --- 6. follower unchanged: lanes and the single follower learn no prewarm.
    fol = between(experts, "void Engine::follow_loop() {",
                  "// HYPER_QWEN4_ROUTER_CACHE=1: one host-read lane")
    s.lacks(fol, "cpu_prewarm", "arm-off follow_loop is today's single thread, untouched")
    lane = between(experts, "void Engine::lane_loop(int lane) {",
                   "// HYPER_QWEN4_CPU_PREWARM=1: queue one expert's page touch")
    s.lacks(lane, "cpu_prewarm", "the NVMe lane learns no prewarm: its copy path is unchanged")
    s.has(lane, "if (mapped || !read_file(dst, src, n)) std::memcpy(dst, src, n);",
          "a warm mapped copy still degenerates to memcpy on this branch, exactly as today")

    # --- 7. teardown: the destructor stops and joins the touch threads before freeing below.
    s.has(engine_cpp, "prewarm_quit_ = true;", "the destructor flags the prewarm stop under prewarm_m_")
    s.has(engine_cpp, "prewarm_cv_.notify_all();", "the destructor wakes the touch threads to stop")
    s.has(engine_cpp, "for (std::thread& t : prewarm_thr_) t.join();",
          "every prewarm thread is joined, never detached")
    s.check(engine_cpp.find("for (std::thread& t : prewarm_thr_) t.join();") <
            engine_cpp.find("follower_.join();"),
            "prewarm threads join before the follower stop that frees the pool beneath them")
    s.check(engine_cpp.find("prewarm_thr_) t.join()") <
            engine_cpp.find("for (void* p : host_allocs_) cudaFreeHost(p);"),
            "no touch thread outlives the layers' mappings it faults")

    # --- 8. docs and catalogue carry the arm; no other engine learns it.
    s.has(agents, "HYPER_QWEN4_CPU_PREWARM", "the qwen4 rule sheet names the arm")
    s.has(agents, "is exact `1` only and OFF by default (rides the router-cache verdict, reverted 2026-12-11):", "the rule sheet states the default-off law")
    s.has(catalogue, "core/qwen4_cpu_prewarm_test.py", "the test catalogue carries this file")
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.lacks(text, "CPU_PREWARM", f"{unit} keeps its own path")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
