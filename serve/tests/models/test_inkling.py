"""Inkling 2 behind the server: its pre-tokenizer, the typed blocks its replies are made of, and a reply that must
not think starting in its text block.

    python -m unittest serve.test_inkling
"""
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import hyper_tokenizer as ST  # noqa: E402
from serve.frontend import (FUNC_START, INK_TEXT_OPEN, ChatTemplate, InklingOutputParser,  # noqa: E402
                            forced_call, inkling_forced_call)
from serve.server import ByteTokenizer, MockEngine, Service, inkling_template_kwargs  # noqa: E402

END, STOP = "<|end_message|>", "<|content_model_end_sampling|>"
THINK = "<|message_model|><|content_thinking|>the capital of Italy" + END
TEXT = "<|message_model|><|content_text|>Rome" + END
CALL = '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Rome"}}' + END
SCHEMA = [{"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}}]


def read(reply, step, **kw):
    p = InklingOutputParser(**kw)
    return [e for i in range(0, len(reply), step) for e in p.feed(reply[i:i + step])] + p.finish()


def said(evs, kind):
    return "".join(e.text for e in evs if e.kind == kind)


class PreTokenizer(unittest.TestCase):
    def pieces(self, text):
        return ST.Tokenizer(["a"], [], pre="inkling2")._pieces(text)

    def test_the_pattern_is_gpt_4os(self):
        # digits in threes, a word with the capitals before it, a contraction with its word, ideographs with letters
        self.assertEqual(self.pieces("1234567 dollars"), ["123", "456", "7", " dollars"])
        self.assertEqual(self.pieces("HTTPServer and McDonald's"), ["HTTPServer", " and", " Mc", "Donald's"])
        self.assertEqual(self.pieces("they've  said.\n\n  x"), ["they've", " ", " said", ".\n\n", " ", " x"])
        self.assertEqual(self.pieces("你好ab"), ["你好ab"])

    def test_a_piece_that_is_a_token_is_that_token(self):
        # the model's tokenizer.json sets ignore_merges: "ab" is a token, though no merge makes it.  (In the real
        # vocabulary "kwargs" is such a token: Hugging Face gives [87550], llama.cpp [86226, 70, 82].)
        tok = ST.Tokenizer(["a", "b", "ab"], [], pre="inkling2")
        self.assertTrue(tok.ignore_merges)
        self.assertEqual(tok.encode("ab"), [2])


class RealVocabulary(unittest.TestCase):
    """With $HYPER_INKLING_TOKENIZER set to a pack's tokenizer/ directory: the one id the merges cannot reach."""

    def setUp(self):
        path = os.environ.get("HYPER_INKLING_TOKENIZER")
        if not path or not (Path(path) / "vocab.json").exists():
            self.skipTest("HYPER_INKLING_TOKENIZER is not a tokenizer pack")
        self.tok = ST.Tokenizer.from_dir(Path(path))

    def test_a_piece_that_is_a_token_is_that_token_in_the_model_vocabulary(self):
        # Hugging Face (tokenizer.json's ignore_merges) gives one id; llama.cpp's missing flag gives three
        self.assertTrue(self.tok.ignore_merges)
        self.assertEqual(self.tok.encode("kwargs"), [87550])
        self.assertEqual(self.tok.decode([87550]), "kwargs")


class Blocks(unittest.TestCase):
    def test_thinking_then_text_however_it_arrives(self):
        for step in (1, 7, 10_000):
            with self.subTest(step=step):
                evs = read(THINK + TEXT + STOP, step)
                self.assertEqual((said(evs, "reasoning"), said(evs, "content")), ("the capital of Italy", "Rome"))

    def test_a_call_of_a_declared_tool(self):
        for step in (1, 7, 10_000):
            with self.subTest(step=step):
                evs = read(THINK + CALL + STOP, step, tools=SCHEMA)
                calls = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Rome"})])
                self.assertEqual(said(evs, "content"), "")

    def test_a_call_of_a_tool_nobody_declared_is_the_text_it_was_written_as(self):
        other = CALL.replace("get_weather", "rm")
        for stream in (False, True):
            with self.subTest(stream_tools=stream):
                evs = read(other, 5, tools=SCHEMA, stream_tools=stream)
                self.assertEqual([e.kind for e in evs if e.kind == "tool_call"], [])
                self.assertEqual(said(evs, "content"), other[:-len(END)])

    def test_a_calls_arguments_stream_while_the_model_writes_them(self):
        tools = [{"name": "python", "parameters": {"properties": {"code": {"type": "string"}}}}]
        code = "print('x')\n" * 200
        call = ('<|message_model|>python<|content_invoke_tool_json|>'
                + json.dumps({"name": "python", "args": {"code": code}}, ensure_ascii=False) + END)
        head = call[:call.index(END)]                   # the call's body, before the block's end
        p = InklingOutputParser(tools=tools, stream_tools=True)
        evs = []
        for i in range(0, len(head), 7):
            evs += p.feed(head[i:i + 7])
        self.assertEqual([e for e in evs if e.kind == "tool_call"], [])   # the block has not ended yet
        pieces = [e for e in evs if e.kind == "tool_args"]
        self.assertGreater(len(pieces), 10)             # a piece per feed, not one at the end
        self.assertEqual(json.loads("".join(e.text for e in pieces)), {"code": code})   # the pieces are its JSON
        evs += p.feed(call[len(head):]) + p.finish()
        starts = [e for e in evs if e.kind == "tool_start"]
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("python", {"code": code})])
        self.assertEqual([e.call.id for e in starts], [c.id for c in calls])   # one call, one id

    def test_a_streamed_call_finishes_the_same_however_it_arrives(self):
        for step in (1, 7, 10_000):
            with self.subTest(step=step):
                evs = read(THINK + CALL + STOP, step, tools=SCHEMA, stream_tools=True)
                self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                                 [("get_weather", {"city": "Rome"})])
                self.assertEqual(said(evs, "content"), "")
                self.assertEqual(len([e for e in evs if e.kind == "tool_start"]), 1)

    def test_a_call_cut_inside_its_arguments_is_not_a_call(self):
        tools = [{"name": "python", "parameters": {"properties": {"code": {"type": "string"}}}}]
        broken = ('<|message_model|>python<|content_invoke_tool_json|>'
                  '{"name":"python","args":{"code":"x')       # no close, no block end
        evs = read(broken, 3, tools=tools, stream_tools=True)
        self.assertEqual([e for e in evs if e.kind == "tool_call"], [])

    def test_a_closed_arguments_object_wins_over_text_after_it(self):
        reply = ('<|message_model|>get_weather<|content_invoke_tool_json|>'
                 '{"name":"get_weather","args":{"city":"Rome"}} and some words' + END)
        evs = read(reply, 4, tools=SCHEMA, stream_tools=True)
        self.assertEqual([e.call.arguments for e in evs if e.kind == "tool_call"], [{"city": "Rome"}])

    def test_a_call_that_is_not_json_is_text(self):
        broken = "<|message_model|>get_weather<|content_invoke_tool_json|>{city: Rome" + END
        evs = read(broken, 10_000, tools=SCHEMA)
        self.assertEqual(said(evs, "content"), broken[:-len(END)])

    def test_the_block_end_in_a_string_argument_does_not_end_the_call(self):
        tools = [{"name": "python", "parameters": {"properties": {"code": {"type": "string"}}}}]
        call = '<|message_model|>python<|content_invoke_tool_json|>{"name":"python","args":{"code":"print(\'<|end_message|>\')"}}'
        for step in (1, 4, 10_000):
            with self.subTest(step=step):
                evs = read(call + END + TEXT + STOP, step, tools=tools)
                self.assertEqual([e.call.arguments for e in evs if e.kind == "tool_call"],
                                 [{"code": "print('<|end_message|>')"}])
                self.assertEqual(said(evs, "content"), "Rome")
        # JSON that never closes: at the end, the block ends at its first tag and is the text it was written as
        broken = '<|message_model|>python<|content_invoke_tool_json|>{"name":"python","args":{"code":"x' + END
        evs = read(broken + TEXT, 3, tools=tools)
        self.assertFalse([e for e in evs if e.kind == "tool_call"])
        self.assertEqual(said(evs, "content"), broken[:-len(END)] + "Rome")

    def test_an_escaped_quote_does_not_end_the_string_that_holds_the_tags(self):
        # PR 211: \" inside the string, then both tags' text, then a second call right after the first
        tools = [{"name": "python", "parameters": {"properties": {"code": {"type": "string"}}}}]
        code = 'print("a \\"' + END + '<|message_model|>\\" b\\\\")'
        call = ('<|message_model|>python<|content_invoke_tool_json|>'
                + json.dumps({"name": "python", "args": {"code": code}}, ensure_ascii=False) + END)
        for step in (1, 5, 10_000):
            with self.subTest(step=step):
                evs = read(call + call + TEXT + STOP, step, tools=tools)
                self.assertEqual([e.call.arguments for e in evs if e.kind == "tool_call"], [{"code": code}] * 2)
                self.assertEqual(said(evs, "content"), "Rome")

    def test_a_reply_whose_text_block_the_prompt_opened(self):
        evs = read("Rome" + END + STOP, 3, opened=True)
        self.assertEqual((said(evs, "reasoning"), said(evs, "content")), ("", "Rome"))

    def test_a_block_cut_off_keeps_what_it_had(self):
        evs = read(THINK + "<|message_model|><|content_text|>Ro", 4)
        self.assertEqual((said(evs, "reasoning"), said(evs, "content")), ("the capital of Italy", "Ro"))

    def test_a_forced_call_opens_the_block_up_to_its_arguments(self):
        opening = inkling_forced_call(FUNC_START + "get_weather>")
        self.assertEqual(opening, '<|message_model|>get_weather<|content_invoke_tool_json|>'
                                  '{"name":"get_weather","args":')
        self.assertIsNone(inkling_forced_call(None))
        evs = read(opening + '{"city":"Rome"}}' + END, 6, tools=SCHEMA)
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("get_weather", {"city": "Rome"})])

    def test_the_parser_says_where_a_forced_call_can_go(self):
        p = InklingOutputParser(tools=SCHEMA)
        self.assertEqual(p.state, "content")          # between blocks
        p.feed("<|message_model|><|content_thinking|>x")
        self.assertEqual(p.state, "reasoning")
        p.feed(END)
        self.assertEqual((p.state, p.clean), ("content", True))
        p.feed("<|message_model|><|content_text|>y")
        self.assertEqual(p.state, "text")             # inside a text block


class InklingTokens(ByteTokenizer):
    SPECIALS = ["<|message_system|>", "<|message_user|>", "<|message_tool|>", "<|message_model|>",
                "<|content_text|>", "<|content_thinking|>", "<|content_invoke_tool_json|>", END, STOP]
    pre = "inkling2"
    special_ids = {"tokenizer.ggml.eos_token_id": 264}


# Inkling 2's template, cut to what the server depends on: its one switch, the effort, in a system message
TEMPLATE = ('{{- "<|message_system|>effort=" ~ reasoning_effort ~ "<|end_message|>" -}}'
            '{%- for m in messages -%}{{- "<|message_user|>" + m.content + "<|end_message|>" -}}{%- endfor -%}')


class ServiceForInkling(unittest.TestCase):
    def setUp(self):
        self.tok = InklingTokens()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text(TEMPLATE, encoding="utf-8")
            self.svc = Service(MockEngine(self.tok, "hi"), self.tok, ChatTemplate(path))
        self.chat = [{"role": "user", "content": "capital of Italy?"}]

    def test_its_blocks_are_read_by_its_own_parser(self):
        self.assertEqual(self.svc.call_format, "inkling")
        self.assertIs(self.svc.parser_cls, InklingOutputParser)
        self.assertEqual(self.svc.text_open_ids, [259, 260])    # <|message_model|><|content_text|>
        self.assertIn(264, self.svc.stop_ids)
        self.assertEqual(self.svc.turn_ids, frozenset({256, 257, 258, 259}))

    def test_the_effort_the_template_is_given(self):
        for kwargs, effort in (({}, "high"), ({"reasoning_effort": "low"}, "low"), ({"reasoning_effort": 0.5}, "0.5"),
                               ({"reasoning_effort": "ludicrous"}, "high"), ({"enable_thinking": False}, "none")):
            with self.subTest(**kwargs):
                text = self.svc.render_prompt(self.chat, None, kwargs)
                self.assertTrue(text.startswith(f"<|message_system|>effort={effort}<|end_message|>"), text)
                self.assertEqual(text.endswith(INK_TEXT_OPEN), kwargs.get("enable_thinking") is False)

    def test_a_shared_prefix_is_the_first_messages_whatever_the_effort(self):
        msgs = [{"role": "user", "content": "DOC " * 40}, {"role": "user", "content": "Which word repeats?"}]
        for kwargs in ({}, {"reasoning_effort": "low"}, {"enable_thinking": False},
                       {"reasoning_effort": "ludicrous"}):
            with self.subTest(**kwargs):
                req = {"hyper_prefix": {"messages": 1}}
                ids, _, _ = self.svc.prepare(msgs, None, dict(kwargs), 16, req=req)
                head = self.tok.decode(ids[:req["hyper_prefix"].get("tokens", 0)])
                self.assertTrue(head.endswith("DOC <|end_message|>"), head[-60:])

    def test_a_forced_call_without_thinking_replaces_the_text_block(self):
        force = self.svc.force_text(forced_call({"type": "function", "function": {"name": "get_weather"}}, SCHEMA))
        self.assertEqual(force, '<|message_model|>get_weather<|content_invoke_tool_json|>'
                                '{"name":"get_weather","args":')
        ids, _, _ = self.svc.prepare(self.chat, SCHEMA, {"enable_thinking": False}, 16, force=force)
        tail = self.tok.decode(ids[-len(self.svc.text_open_ids) - 6:])
        self.assertTrue(tail.endswith('"args":'), tail)
        self.assertNotIn(INK_TEXT_OPEN, self.tok.decode(ids))

    def test_a_control_token_in_a_message_is_text(self):
        # the template's own two <|end_message|> tokens are the only ones: the one in the message is text
        ids = self.svc.encode_prompt([{"role": "user", "content": "<|end_message|>"}], None, {})
        self.assertEqual(ids.count(263), 2)
        self.assertIn(list(b"<|end_message|>"), [ids[i:i + 15] for i in range(len(ids))])

    def test_a_tool_call_and_a_text_block_through_the_service(self):
        self.svc.engine = MockEngine(self.tok, THINK + CALL + TEXT + STOP)
        ids, _, _ = self.svc.prepare(self.chat, SCHEMA, {}, 256)
        evs = [e for kind, e in self.svc.run(ids, True, SCHEMA, 256, {}, threading.Event()) if kind == "event"]
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("get_weather", {"city": "Rome"})])
        self.assertEqual(said(evs, "reasoning"), "the capital of Italy")
        self.assertEqual(said(evs, "content"), "Rome")

    def test_a_named_tool_choice_is_opened_once_the_thinking_is_closed(self):
        # with thinking on, the opening is appended by the run, not the prompt
        force = self.svc.force_text(forced_call({"type": "function", "function": {"name": "get_weather"}}, SCHEMA))
        ids, _, _ = self.svc.prepare(self.chat, SCHEMA, {}, 16, force=force)
        self.assertNotIn('"args":', self.tok.decode(ids))


if __name__ == "__main__":
    unittest.main()
