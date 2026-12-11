"""A read's lookahead copy thread may never dereference a filler pool nobody made.

Fails on revert:
- without the pool creation in stage_read_start(), the read's first lookahead copy thread calls
  stage(..., alone=true), whose round fill is `(alone ? *stagers_ : *workers_).run(...)`, with stagers_
  still null: the only two creators are prefetch_moe_layer() (which returns early while read_lookahead_
  is set) and moe_rows()' host-share copy (reached inside layer 0, after this copy is joined).  The
  thread walks through a null Workers and the process dies with 0xC0000005 - no line of its own, so the
  reader's last printed boundary is the group's `embed`, one step short of `layer-enter`
  (2026-12-11, round 4: the 5,629-row preset read, killed before its first layer);
- without the fallback at the dereference itself, any other path that stages with alone=true and no
  pool takes the same null with it;
- without the stage-next line, the reader's log cannot say whether the crash was the join or the queue.

The three facts are checked as source shape: no header is built, no card is touched.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]

STAGE = DEV / "src/hyper/arch/qwen4/runtime/engine/stage.cpp"
PROMPT = DEV / "src/hyper/arch/qwen4/runtime/engine/prompt.cpp"
POOL = DEV / "src/hyper/arch/qwen4/runtime/engine/experts/pool.cpp"


def main() -> int:
    s = Suite("qwen4_stage_fill_pool")
    stage = STAGE.read_text(encoding="utf-8")
    prompt = PROMPT.read_text(encoding="utf-8")
    pool = POOL.read_text(encoding="utf-8")

    start = stage.index("void Engine::stage_read_start(")
    start_end = stage.index("void Engine::stage_read_next(")
    body_start = stage[start:start_end]

    # 1. the pool is made on the read's own thread, before the first copy thread can exist
    s.has(body_start, "if (!stagers_)", "stage_read_start makes the filler pool when it is missing")
    s.has(body_start, "stagers_ = std::make_unique<Workers>", "stage_read_start creates it with the same shape")
    s.check(body_start.index("if (!stagers_)") < body_start.index("stage_read_queue(il, stage_layer(il), n)"),
            "the pool exists before the first lookahead copy is queued")

    # 2. the dereference itself has a byte-for-byte fallback, and it is the only unchecked one gone
    s.has(stage, "if (alone && !stagers_) {", "stage() tests for a missing pool when it fills alone")
    s.has(stage, "for (int i = 0; i < (int) c; ++i) copy(i);",
          "a missing pool fills the round on the calling thread, one expert a task")
    s.check(stage.index("if (alone && !stagers_) {") < stage.index("(alone ? *stagers_ : *workers_).run"),
            "the fallback runs before the ternary that would walk the null pool")
    s.eq(stage.count("(alone ? *stagers_ : *workers_).run"), 1,
         "the alone ternary is written once, inside the guarded else")

    # 3. the two creators that existed are still the ones the reasoning names, and neither can run first
    s.has(pool, "if (read_lookahead_) return;", "prefetch_moe_layer stands aside for the whole lookahead read")
    s.check(pool.index("if (read_lookahead_) return;") < pool.index("stagers_ = std::make_unique<Workers>"),
            "the early return sits before that creator")
    s.check(stage.index("read_stage_th_ = std::thread") < stage.index("void Engine::stage_read_start("),
            "the copy thread is spawned in stage_read_queue, after stage_read_start made the pool")

    # 4. the probe line inside stage_read_next names the join and the queue
    next_body = stage[start_end:stage.index("void Engine::stage_events_make(")]
    s.has(next_body, 'stage_read_trace("stage-next"', "stage_read_next prints the stage-next line")
    s.check(next_body.index("stage_read_join()") < next_body.index('stage_read_trace("stage-next"'),
            "the line is printed after the join it reports")
    s.check(next_body.index("stage_read_queue(next_il, slot, n)") < next_body.index('stage_read_trace("stage-next"'),
            "the line reports the queue it just asked for")
    s.has(stage, '"hyper: qwen4 read trace: %s il=%d next=%d slot=%d slices=%d pool=%d joined=%d queued=%d\\n"',
          "the line carries the layers, the slice, the pool and both outcomes")
    s.has(stage, "v != nullptr && v[0] == '1' && v[1] == '\\0'",
          "the stage probe arms only on the exact value 1")
    s.eq(stage.count("stage_read_trace_on()"), 2, "only the printer reads the arm (definition + guard)")

    # 5. the read's own probe is unchanged: one arm, one printer, the same boundaries
    s.eq(prompt.count("read_trace_on()"), 2, "the read's probe still has one arm and one printer")
    s.has(prompt, 'read_trace("layer-enter"', "the read still names the first layer it enters")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
