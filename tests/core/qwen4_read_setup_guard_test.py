"""A prompt read's staging slice table may never form a pointer past its own list.

Fails on revert:
- without the slice guard in stage_read_queue(), a slot that names an event but has no slice reaches
  stage_slot_base(slot), which returned stage_more_[slot - 1] unchecked: a raw pointer past the end of
  the read's slice list, handed to stage() and copied into from another thread (the 2026-12-11 read
  crash leaves its last line at the third shrink and dies before the first layer, with no line naming
  the step);
- without the bound in stage_slot_base(), the copy thread reads the vector's end even when the queue
  guard is bypassed;
- without `key <= slices` at the two read() sites, the layer's stage_set_ may name a slice the list
  does not hold, and stage_at_ = stage_more_[stage_set_ - 1] reads past the end.

Also pins the read-setup probe the next run needs: HYPER_QWEN4_READ_TRACE names every silent step
between the phase swap and the first layer, is off unless the value is exactly "1", and adds no
branch the engine decides on.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]


def main() -> int:
    s = Suite("qwen4_read_setup_guard")
    stage = (DEV / "src/hyper/arch/qwen4/runtime/engine/stage.cpp").read_text(encoding="utf-8")
    prompt = (DEV / "src/hyper/arch/qwen4/runtime/engine/prompt.cpp").read_text(encoding="utf-8")

    # 1. the queue refuses a slot the slice list cannot serve, before the thread that would copy into it
    s.has(stage, "staging slice %d has no buffer", "stage_read_queue names a slot with no slice")
    s.check(stage.index("staging slice %d has no buffer")
            < stage.index("read_stage_th_ = std::thread"),
            "the slice refusal runs before the staging thread is spawned")
    s.check(stage.index("(size_t) slot > stage_more_.size()")
            < stage.index("read_stage_th_ = std::thread"),
            "the refusal is the slice list's own size, not the event table's")

    # 2. the pointer helper is bounded by the list it indexes
    s.has(stage, "return (size_t) slot <= stage_more_.size() ? stage_more_[(size_t) slot - 1] : stage_;",
          "stage_slot_base bounds the slice index by stage_more_.size()")
    s.lacks(stage, "return stage_more_[(size_t) slot - 1];", "the unguarded slice pointer is gone")

    # 3. both read() sites bound the layer's key by the slice list as well as the event table
    s.eq(prompt.count("key <= slices && key < (int) stage_set_il_.size()"), 2,
         "both stage_set_ sites test the slice count")
    s.eq(prompt.count("stage_set_ > 0 && stage_set_ <= slices ? stage_more_[(size_t) stage_set_ - 1]"), 2,
         "both stage_at_ sites index stage_more_ only inside the list")
    s.check(prompt.index("key <= slices") < prompt.index("stage_read_next(il,"),
            "the guard runs before the layer asks for its next layer's copy")

    # 4. the probe that names the silent step
    s.has(prompt, 'HYPER_QWEN4_READ_TRACE', "the read-setup probe reads its arm")
    s.has(prompt, "v != nullptr && v[0] == '1' && v[1] == '\\0'",
          "the probe is armed only by the exact value 1")
    s.has(prompt, '"hyper: qwen4 read trace: %s n=%d calls=%d a=%lld b=%lld\\n"',
          "the probe prints the step, the read's size and its calls")
    steps = ["enter", "phase", "axes", "ids", "ple-issue", "widen", "slices", "arena",
             "stage-start", "embed", "layer-enter"]
    for step in steps:
        s.has(prompt, f'read_trace("{step}"', f"the probe names the {step} boundary")
    s.has(prompt, 'read_trace("eval-path"', "the probe names the per-call eval path too")

    # 5. the boundaries are in the read's own order, so the last printed line is the step that ran
    order = [prompt.index(f'read_trace("{step}"') for step in
             ["phase", "ids", "ple-issue", "widen", "slices", "arena", "stage-start", "embed", "layer-enter"]]
    s.check(order == sorted(order), "the probed boundaries appear in read() order")
    s.check(prompt.index('read_trace("stage-start"') < prompt.index('read_trace("embed"'),
            "the first layer's copy is asked before the group's embed copy")

    # 6. it is a probe, not a branch: no engine decision reads the arm
    s.eq(prompt.count("read_trace_on()"), 2, "only the printer reads the arm (definition + guard)")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
