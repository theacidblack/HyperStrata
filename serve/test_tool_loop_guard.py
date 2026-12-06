"""serve/test_tool_loop_guard.py - a model that repeats one MCP call must not hammer the tool.

The failed session of 2026-12-06 wrote the same malformed call about ten times; the tool loop then ran the
same call over and over until the round limit.  run_with_mcp now refuses the third identical (name, arguments)
in one request, returns one error result and ends the turn.  These tests drive run_with_mcp with a scripted
service, so they need no GPU, no pack and no MCP server.

    python -m pytest serve/test_tool_loop_guard.py -q
"""
from __future__ import annotations

import contextlib
import io
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import Event, ToolCall  # noqa: E402
from serve.server import run_with_mcp  # noqa: E402


class ScriptedService:
    """One scripted answer a call; the last one repeats, like a model that cannot stop.  Records every prompt."""

    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.prompts = 0

    def run(self, ids, thinking, tools, max_new, sampling, cancel):
        script = self.scripts[min(self.prompts, len(self.scripts) - 1)]
        self.prompts += 1
        for call in script:
            yield "event", Event(kind="tool_start", call=call)
            yield "event", Event(kind="tool_call", call=call)
        yield "done", {"completion_tokens": 1, "finish": "stop"}

    def prepare(self, messages, tools, kw, max_req, cancel=None):
        self.prepared = getattr(self, "prepared", 0) + 1
        return [1, 2, 3], False, max_req


class FakeServer:
    name = "fake"


class FakeHub:
    def __init__(self, max_rounds=10):
        self.settings = {"max_rounds": max_rounds}
        self.calls = []

    def routes(self):
        return {"fake__echo": (FakeServer(), "echo")}

    def call(self, name, arguments, cancel=None):
        self.calls.append((name, dict(arguments)))
        return {"ok": True, "text": "ok", "chars": 2, "truncated": False, "ms": 0}


def call(name="fake__echo", **args):
    return ToolCall(name=name, arguments=dict(args))


def drive(scripts, max_rounds=10):
    svc, hub = ScriptedService(scripts), FakeHub(max_rounds)
    hub.log = io.StringIO()
    with contextlib.redirect_stdout(hub.log):
        out = list(run_with_mcp(svc, hub, [], [], {}, [0], True, 64, 64, None, threading.Event(),
                                {"fake__echo"}))
    mcp = [x for kind, x in out if kind == "mcp"]
    done = [x for kind, x in out if kind == "done"][-1]
    return svc, hub, mcp, done


class RepeatGuard(unittest.TestCase):
    def test_the_third_identical_call_over_rounds_is_refused(self):
        svc, hub, mcp, done = drive([[call(text="hi")]])       # the same call every round
        self.assertEqual(len(hub.calls), 2)                    # rounds 1 and 2 ran; the third was refused
        self.assertEqual(len(svc.scripts), 1)
        self.assertEqual(svc.prompts, 3)                       # the model was asked three times, then stopped
        last = mcp[-1]
        self.assertEqual((last["event"], last["ok"], last.get("repeated")), ("result", False, True))
        self.assertIn("already made twice", last["text"])
        self.assertEqual(done["finish"], "stop")
        self.assertEqual([m["event"] for m in mcp].count("call"), 2)

    def test_three_identical_in_one_reply_run_twice_then_stop(self):
        one = [call(text="hi"), call(text="hi"), call(text="hi")]
        svc, hub, mcp, done = drive([one])
        self.assertEqual(len(hub.calls), 2)
        self.assertEqual(done["finish"], "stop")
        self.assertFalse(hasattr(svc, "prepared"))              # the turn stopped before the model was asked again
        self.assertTrue(mcp[-1].get("repeated"))

    def test_another_argument_order_is_the_same_call(self):
        scripts = [[call(a=1, b=2)], [call(b=2, a=1)], [call(a=1, b=2)]]
        svc, hub, mcp, done = drive(scripts)
        self.assertEqual(len(hub.calls), 2)
        self.assertTrue(mcp[-1].get("repeated"))

    def test_different_arguments_are_not_refused(self):
        scripts = [[call(text="one")], [call(text="two")], [call(text="three")], []]
        svc, hub, mcp, done = drive(scripts)
        self.assertEqual(len(hub.calls), 3)
        self.assertFalse([m for m in mcp if m.get("repeated")])
        self.assertEqual(svc.prompts, 4)                       # three calls, then the empty answer

    def test_a_finished_answer_after_two_calls_still_stops(self):
        svc, hub, mcp, done = drive([[call(text="hi")], [call(text="hi")], []])
        self.assertEqual(len(hub.calls), 2)                    # the third round ran no tool: the answer
        self.assertFalse([m for m in mcp if m.get("repeated")])
        self.assertEqual(done["finish"], "stop")

    def test_error_shape_and_one_log_line(self):
        svc, hub, mcp, done = drive([[call(text="hi")], [call(text="hi")], [call(text="hi")]])
        last = mcp[-1]
        self.assertFalse(last["ok"])
        self.assertTrue(last["text"].startswith("error:"))
        self.assertIn("not run again", last["text"])
        self.assertEqual((last["chars"], last["truncated"], last["ms"]), (0, False, 0))
        log = hub.log.getvalue()
        self.assertEqual(log.count("repeats=3"), 1)
        self.assertIn("fake__echo", log)

    def test_a_reply_with_no_tools_is_unchanged(self):
        svc, hub, mcp, done = drive([[]])
        self.assertEqual(hub.calls, [])
        self.assertEqual(mcp, [])
        self.assertEqual(done["finish"], "stop")
        self.assertNotIn("repeats=3", hub.log.getvalue())

    def test_the_count_resets_for_a_new_turn(self):
        for _ in range(2):
            svc, hub, mcp, done = drive([[call(text="hi"), call(text="hi")], []])
            self.assertEqual(len(hub.calls), 2)
            self.assertFalse([m for m in mcp if m.get("repeated")])
            self.assertNotIn("repeats=3", hub.log.getvalue())

    def test_the_round_limit_still_wins(self):
        svc, hub, mcp, done = drive([[call(text="hi")]], max_rounds=2)
        self.assertEqual(len(hub.calls), 2)
        self.assertIn({"event": "limit", "max_rounds": 2}, mcp)
        self.assertTrue(mcp[-1].get("skipped"))


if __name__ == "__main__":
    unittest.main()
