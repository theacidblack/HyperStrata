"""serve/test_mcp_history_guard.py - a client that loops one MCP call across requests must still be stopped.

The pi session of 2026-12-06 sent every round as its own request carrying the whole conversation.  The model wrote
`mcp {action: "status"}` in round 3, again in round 5, again in round 7, and the per-request guard in
run_with_mcp never saw a repeat, because each round was a fresh request with a count of zero.  The client looped
until it was killed by hand.

run_with_mcp now reads the transcript it is given, so the third copy of a call that the conversation already
answered is refused and the turn ends - in the round it arrives, not in the client.

These tests need no GPU, no pack and no MCP server.

    python -m pytest serve/test_mcp_history_guard.py -q
"""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import Event, ToolCall  # noqa: E402
from serve.server import (  # noqa: E402
    looping_tools,
    mcp_call_key,
    mcp_calls_in_history,
    run_with_mcp,
    stuck_in_a_loop,
)


def answer(call_id: str, text: str = "ok") -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def said(call_id: str, name: str, arguments) -> dict:
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": call_id, "function": {"name": name, "arguments": arguments}}]}


class Counting(unittest.TestCase):
    """The transcript helper, on the shapes a client really sends."""

    def test_two_answered_copies_count_two(self) -> None:
        history = [
            {"role": "user", "content": "hi"},
            said("a", "mcp__blender", {"action": "status"}), answer("a"),
            said("b", "mcp__blender", {"action": "status"}), answer("b"),
        ]
        assert mcp_calls_in_history(history) == {("mcp__blender", '{"action": "status"}'): 2}

    def test_key_order_and_string_arguments_are_the_same_call(self) -> None:
        history = [
            said("a", "t", {"a": 1, "b": 2}), answer("a"),
            said("b", "t", '{"b": 2, "a": 1}'), answer("b"),
        ]
        assert mcp_calls_in_history(history) == {("t", '{"a": 1, "b": 2}'): 2}

    def test_a_call_with_no_answer_never_ran(self) -> None:
        # the client's own tools end the turn instead of running here: not a repeat
        assert mcp_calls_in_history([said("a", "own_tool", {"x": 1})]) == {}

    def test_an_error_answer_still_counts_as_the_same_call(self) -> None:
        # the pi loop of 2026-12-06: every blender call failed validation, so every call was an error answer and the
        # guard skipped all of them; the turn never ended.  A retried broken call is the loop, not an exception to it.
        history = [
            said("a", "t", {"x": 1}), answer("a", "error: the tool failed"),
            said("b", "t", {"x": 1}), answer("b", "error: the tool failed"),
        ]
        assert mcp_calls_in_history(history) == {("t", '{"x": 1}'): 2}

    def test_one_good_answer_among_errors_still_counts(self) -> None:
        history = [
            said("a", "t", {"x": 1}), answer("a", "error: nope"),
            said("b", "t", {"x": 1}), answer("b", "fine"),
        ]
        assert mcp_calls_in_history(history) == {("t", '{"x": 1}'): 2}

    def test_a_malformed_transcript_is_not_a_crash(self) -> None:
        assert mcp_calls_in_history([None, 3, {"role": "assistant", "tool_calls": "x"}]) == {}


class ScriptedService:
    """One scripted answer a call; the last one repeats, like a model that cannot stop."""

    def __init__(self, scripts) -> None:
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
        return [1, 2, 3], False, max_req


class FakeServer:
    name = "fake"


class FakeHub:
    def __init__(self, max_rounds: int = 10) -> None:
        self.settings = {"max_rounds": max_rounds}
        self.calls: list = []

    def routes(self) -> dict:
        return {"fake__echo": (FakeServer(), "echo")}

    def call(self, name, arguments, cancel=None):
        self.calls.append((name, dict(arguments)))
        return {"ok": True, "text": "ok", "chars": 2, "truncated": False, "ms": 0}


def call(**args) -> ToolCall:
    return ToolCall(name="fake__echo", arguments=dict(args))


def drive(scripts, messages, max_rounds: int = 10):
    svc, hub = ScriptedService(scripts), FakeHub(max_rounds)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        events = list(run_with_mcp(svc, hub, messages, None, {}, [1], False, 16, 16, {}, _NeverSet(),
                                   {"fake__echo"}))
    return events, hub, out.getvalue()


class _NeverSet:
    def is_set(self) -> bool:
        return False

    def set(self) -> None:
        pass


class LoopAcrossRequests(unittest.TestCase):
    """The round the client sends after the history already holds two copies."""

    def test_the_third_copy_arriving_in_a_new_request_is_refused(self) -> None:
        history = [
            {"role": "user", "content": "go"},
            said("a", "fake__echo", {"x": 1}), answer("a"),
            said("b", "fake__echo", {"x": 1}), answer("b"),
        ]
        events, hub, log = drive([[call(x=1)]], history)
        results = [x for kind, x in events if kind == "mcp" and x.get("event") == "result"]
        assert results and results[-1].get("repeated") is True, events
        assert hub.calls == [], "the third copy must not reach the tool"
        done = [x for kind, x in events if kind == "done"][-1]
        assert done["finish"] == "stop"
        assert "repeats=3" in log

    def test_one_copy_in_history_still_lets_the_second_run(self) -> None:
        history = [
            {"role": "user", "content": "go"},
            said("a", "fake__echo", {"x": 1}), answer("a"),
        ]
        events, hub, _log = drive([[call(x=1)]], history)
        assert hub.calls == [("fake__echo", {"x": 1})], hub.calls
        assert [x for kind, x in events if kind == "done"][-1]["finish"] == "stop"

    def test_a_different_argument_is_a_different_call(self) -> None:
        history = [
            said("a", "fake__echo", {"x": 1}), answer("a"),
            said("b", "fake__echo", {"x": 1}), answer("b"),
        ]
        _events, hub, _log = drive([[call(x=2)], []], history)
        assert hub.calls == [("fake__echo", {"x": 2})], hub.calls

    def test_an_errored_history_still_stops_the_retry(self) -> None:
        # an error answer counts: a client retrying the same broken call forever is the loop to stop
        history = [
            said("a", "fake__echo", {"x": 1}), answer("a", "error: broken"),
            said("b", "fake__echo", {"x": 1}), answer("b", "error: broken"),
        ]
        events, hub, _log = drive([[call(x=1)], []], history)
        assert hub.calls == [], "the third copy must not reach the tool"
        results = [x for kind, x in events if kind == "mcp" and x.get("event") == "result"]
        assert results and results[-1].get("repeated") is True, events

    def test_the_key_a_parsed_call_makes_is_the_key_the_history_makes(self) -> None:
        # the in-request guard and the history guard must agree, or a loop slips between the two
        parsed = call(x=1)
        assert mcp_call_key(parsed) == ("fake__echo", '{"x": 1}')
        assert mcp_calls_in_history([said("a", parsed.name, parsed.arguments), answer("a")]) == {
            mcp_call_key(parsed): 1
        }


class Stuck(unittest.TestCase):
    """The tail of a conversation that cannot leave a tool loop on its own."""

    TOOLS = [{"name": "mcp__blender", "parameters": {}}, {"name": "read_file", "parameters": {}}]

    def test_the_same_answer_twice_is_a_loop(self) -> None:
        # Qwen4 copied its own plan verbatim instead of reading the tool result.
        first = {"role": "assistant", "content": "I will list the directory.",
                 "tool_calls": [{"id": "a", "function": {"name": "mcp__blender", "arguments": {"tool": "x"}}}]}
        second = {"role": "assistant", "content": "I will list the directory.",
                  "tool_calls": [{"id": "b", "function": {"name": "mcp__blender", "arguments": {"tool": "x"}}}]}
        history = [{"role": "user", "content": "go"}, first, answer("a", "error: failed"), second]
        assert stuck_in_a_loop(history)
        assert looping_tools(history, self.TOOLS) == []

    def test_three_failed_tool_answers_in_a_row_is_a_loop(self) -> None:
        history = [{"role": "user", "content": "go"}]
        for i, text in enumerate(("validation failed: expected {'tool': ...}",
                                  "Failed to connect to blender", "error: not listening")):
            history.append(said(str(i), "mcp__blender", {"action": "status"}))
            history.append(answer(str(i), text))
        assert stuck_in_a_loop(history)
        assert looping_tools(history, self.TOOLS) == []

    def test_a_good_tool_answer_clears_the_count(self) -> None:
        history = [
            {"role": "user", "content": "go"},
            said("a", "t", {"x": 1}), answer("a", "error: nope"),
            said("b", "t", {"x": 1}), answer("b", "error: nope"),
            said("c", "t", {"x": 1}), answer("c", "1 file found"),
            said("d", "t", {"x": 2}), answer("d", "error: nope"),
        ]
        assert not stuck_in_a_loop(history)
        assert looping_tools(history, self.TOOLS) == self.TOOLS

    def test_a_normal_session_is_not_a_loop(self) -> None:
        history = [{"role": "user", "content": "go"},
                   said("a", "t", {"x": 1}), answer("a", "ok"),
                   {"role": "assistant", "content": "Done."}]
        assert not stuck_in_a_loop(history)
        assert looping_tools(history, self.TOOLS) == self.TOOLS


if __name__ == "__main__":
    unittest.main()
