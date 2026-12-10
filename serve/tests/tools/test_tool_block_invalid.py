"""W1.1: a tool block that opens no call, or names an undeclared tool, ends the turn instead of streaming as text."""
import contextlib
import io
import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate, OutputParser
from serve.server import ByteTokenizer, MockEngine, Service

ROOT = Path(__file__).resolve().parents[3]
TOOLS = [{"name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]
CALL = "<tool_call>\n<function=lookup>\n<parameter=q>\nabc\n</parameter>\n</function>\n</tool_call>"
BAD = ("<tool_call>\n<=mcp__blender>\n<parameter=tool>\nmcp__blender>\n</parameter>\n"
       "</function>\n</tool_call>")


def run_parser(raw, chunk=None, tools=TOOLS):
    p = OutputParser(thinking=False, tools=tools, stream_tools=False)
    evs = []
    step = len(raw) if chunk is None else chunk
    for i in range(0, len(raw), step):
        evs += p.feed(raw[i:i + step])
    evs += p.finish()
    return p, evs


def content(evs):
    return "".join(e.text for e in evs if e.kind == "content")


class InvalidToolBlock(unittest.TestCase):
    def test_valid_call_passes(self):
        p, evs = run_parser("Before\n" + CALL + "\nAfter")
        self.assertFalse(p.turn_end)
        self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["lookup"])
        self.assertIn("Before", content(evs))

    def test_malformed_block_ends_the_turn(self):
        raw = "Before\n" + BAD + "\nAfter"
        for chunk in (None, 1, 5):
            with self.subTest(chunk=chunk):
                p, evs = run_parser(raw, chunk)
                self.assertTrue(p.turn_end)
                self.assertEqual(content(evs), "Before")
                self.assertNotIn("mcp__blender", content(evs))
                self.assertNotIn("<tool_call>", content(evs))
                self.assertNotIn("After", content(evs))
                self.assertEqual([e for e in evs if e.kind == "tool_call"], [])

    def test_truncated_block_is_unchanged(self):
        raw = "Before\n<tool_call>\n<=mcp__blender>"
        p, evs = run_parser(raw)
        self.assertFalse(p.turn_end)
        self.assertEqual(content(evs), raw)

    def test_literal_tag_in_prose_is_unchanged(self):
        raw = "I can write <tool_call> in a sentence, with no closing tag."
        p, evs = run_parser(raw)
        self.assertFalse(p.turn_end)
        self.assertEqual(content(evs), raw)

    def test_unknown_tool_ends_the_turn(self):
        raw = "Before\n" + CALL.replace("lookup", "invented") + "\nAfter"
        p, evs = run_parser(raw)
        self.assertTrue(p.turn_end)
        self.assertEqual(content(evs), "Before")
        self.assertEqual([e for e in evs if e.kind == "tool_call"], [])

    def test_a_run_of_empty_wrappers_is_dropped_not_chat_text(self):
        # 2026-12-10: a model emitting "<tool_call><tool_call><tool_call>..." leaked each tag into
        # chat as content.  An empty wrapper before another wrapper is stray, dropped like noise.
        raw = "Before\n<tool_call><tool_call><tool_call>" + CALL.split("\n", 1)[1]
        p, evs = run_parser(raw)
        self.assertNotIn("<tool_call>", content(evs))
        self.assertIn("Before", content(evs))

    def test_a_stray_think_closer_in_the_answer_is_not_chat_text(self):
        p, evs = run_parser("Answer one</think>Answer two")
        self.assertNotIn("</think>", content(evs))
        self.assertIn("Answer one", content(evs))
        self.assertIn("Answer two", content(evs))

    def test_known_tool_with_tools_declared_passes(self):
        p, evs = run_parser("Before\n" + CALL)
        self.assertFalse(p.turn_end)
        self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["lookup"])


class ServerEndsTheTurn(unittest.TestCase):
    def run_reply(self, raw, tools=None):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, raw, max_context=4096), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        out = []
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            for kind, payload in svc.run(tok.encode("hi"), False, tools, 4000, {}, threading.Event()):
                out.append((kind, payload))
        done = [p for k, p in out if k == "done"][0]
        return done, "".join(p.text or "" for k, p in out if k == "event" and p.kind == "content"), log.getvalue()

    def test_malformed_block_finishes_with_stop(self):
        done, text, log = self.run_reply("Before\n" + BAD + "\nAfter")
        self.assertEqual(done["finish"], "stop")
        self.assertNotIn("mcp__blender", text)
        self.assertNotIn("<tool_call>", text)
        self.assertIn("Before", text)
        self.assertIn("malformed tool call block", log)

    def test_unknown_tool_finishes_with_stop(self):
        done, text, log = self.run_reply(CALL.replace("lookup", "invented"), TOOLS)
        self.assertEqual(done["finish"], "stop")
        self.assertNotIn("<tool_call>", text)
        self.assertIn("unknown tool", log)

    def test_known_tool_with_tools_declared_is_a_call(self):
        done, _text, _log = self.run_reply(CALL, TOOLS)
        self.assertEqual(done["finish"], "stop")


if __name__ == "__main__":
    unittest.main()
