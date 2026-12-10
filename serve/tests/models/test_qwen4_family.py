"""Qwen4's serve-side row: both end tokens, the mechanism note, and the refusal of an unknown arch.

Qwen4's generation config stops on 248044 and 248046.  The tokenizer may name only one of them, so the family
row in serve/archs.py carries both.  A request answered while a Qwen4 environment switch is set away from its
default logs the switch and its value once, before the answer starts.

    python -m unittest serve.test_qwen4_family -v
"""
import os
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import archs
from serve.frontend import ChatTemplate
from serve.server import MockEngine, Service

ROOT = Path(__file__).resolve().parents[3]


class Qwen4Tokens:
    """A stand-in Qwen4 tokenizer: both end tokens are the real ids, and <|im_end|> is not one token.

    The im_end is deliberately multi-token here, so the base stop set (what the tokenizer itself names) holds
    only the GGUF's eos.  Only the family row can add 248044, which is what makes the stop test fail on revert.
    """

    pre = "qwen4"
    special_ids = {"tokenizer.ggml.eos_token_id": 248046, "tokenizer.ggml.eot_token_id": 248050}
    SPECIALS = {"<|im_start|>": 248045, "<|endoftext|>": 248044, "<|im_end|>": 248046}
    max_special_len = max(len(s) for s in SPECIALS)

    @property
    def control_tokens(self):
        return list(self.SPECIALS)

    def encode_marked(self, text, parse_special=False, plain=()):
        out, marks, i = [], [], 0
        while i < len(text):
            for s, sid in self.SPECIALS.items():
                if parse_special and s != "<|im_end|>" and text.startswith(s, i):
                    out.append(sid)
                    i += len(s)
                    marks.append((i, len(out)))
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out, marks

    def encode(self, text, parse_special=False, plain=()):
        return self.encode_marked(text, parse_special, plain)[0]

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            token = next((s for s, v in self.SPECIALS.items() if v == t), None)
            raw += token.encode() if token else bytes([t])
        return raw.decode("utf-8", errors=errors)


class ScriptEngine(MockEngine):
    """Yields a fixed list of ids, whatever the prompt: the stop path needs a chosen sequence."""

    def __init__(self, tok, ids):
        super().__init__(tok, "x")
        self.fixed = list(ids)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        for t in self.fixed:
            yield t


class Qwen4Service(unittest.TestCase):
    def setUp(self):
        self.tok = Qwen4Tokens()
        self.svc = Service(ScriptEngine(self.tok, []), self.tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.model_arch = "qwen4exp"
        self.svc.add_family_stop_ids()

    def run_ids(self, tokens):
        self.svc.engine.fixed = list(tokens)
        events = list(self.svc.run([ord("p")], False, None, 8, {}, threading.Event()))
        text = "".join(e.text for kind, e in events
                       if kind == "event" and getattr(e, "kind", "") == "content")
        done = next(e for kind, e in events if kind == "done")
        return text, done


class StopIds(Qwen4Service):
    def test_the_family_row_adds_both_end_tokens(self):
        self.assertIn(248044, self.svc.stop_ids)
        self.assertIn(248046, self.svc.stop_ids)

    def test_a_qwen4_stream_stops_on_either_end_token(self):
        for stop in (248044, 248046):
            with self.subTest(stop=stop):
                text, done = self.run_ids([ord("a"), stop, ord("b")])
                self.assertEqual(text, "a")
                self.assertEqual(done["finish"], "stop")

    def test_a_file_naming_only_its_eos_does_not_stop_on_endoftext(self):
        # A Qwen3.6-like pack: <|im_end|> is one token and the GGUF names eos=248046 only; 248044 is its
        # BOS.  The server stop set must be the file's own keys, not im_end plus endoftext (2026-12-10:
        # that wider set cut replies mid-sentence and reported a natural stop).
        class Qwen36Tokens(Qwen4Tokens):
            def encode(self, text, parse_special=False, plain=()):
                if parse_special and text in self.SPECIALS:
                    return [self.SPECIALS[text]]
                return super().encode(text, parse_special, plain)

        tok = Qwen36Tokens()
        svc = Service(MockEngine(tok, "hi"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.model_arch = "qwen35moe"
        svc.add_family_stop_ids()
        self.assertIn(248046, svc.stop_ids)
        self.assertNotIn(248044, svc.stop_ids)

    def test_another_family_keeps_its_own_stop_set(self):
        from serve.server import ByteTokenizer
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "hi"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        before = set(svc.stop_ids)
        svc.model_arch = "qwen35moe"
        svc.add_family_stop_ids()
        self.assertEqual(svc.stop_ids, before)
        self.assertNotIn(248044, svc.stop_ids)


class MechanismNote(Qwen4Service):
    def lines(self, **env):
        base = {k: v for k, v in os.environ.items()
                if k not in ("HYPER_QWEN4_PLE", "HYPER_QWEN4_QSA")}
        base.update(env)
        self.svc.engine.fixed = [ord("h")]
        with mock.patch.dict(os.environ, base, clear=True), \
                mock.patch("serve.server.console.event") as event:
            list(self.svc.run([ord("p")], False, None, 4, {}, threading.Event()))
        return [str(c.args[0]) for c in event.call_args_list if c.args]

    def test_ple_off_is_named_with_its_value(self):
        lines = self.lines(HYPER_QWEN4_PLE="0")
        self.assertTrue(any("HYPER_QWEN4_PLE=0" in x for x in lines), lines)

    def test_qsa_dense_is_named_with_its_value(self):
        lines = self.lines(HYPER_QWEN4_QSA="0")
        self.assertTrue(any("HYPER_QWEN4_QSA=0" in x for x in lines), lines)

    def test_defaults_log_nothing(self):
        lines = self.lines(HYPER_QWEN4_PLE="on", HYPER_QWEN4_QSA="1")
        self.assertFalse(any("HYPER_QWEN4" in x for x in lines), lines)

    def test_another_family_logs_nothing(self):
        self.svc.model_arch = "qwen36"
        lines = self.lines(HYPER_QWEN4_PLE="0", HYPER_QWEN4_QSA="0")
        self.assertFalse(any("HYPER_QWEN4" in x for x in lines), lines)


class FamilyRow(unittest.TestCase):
    def test_qwen4exp_resolves_and_carries_both_end_tokens(self):
        self.assertEqual(archs.resolve("qwen4exp"), "qwen4")
        ids = archs.family_stop_ids("qwen4exp")
        self.assertIn(248044, ids)
        self.assertIn(248046, ids)
        for other in ("qwen35moe", "flint", "inkling2"):
            with self.subTest(arch=other):
                self.assertEqual(archs.family_stop_ids(other), ())

    def test_the_metadata_stop_is_kept(self):
        ids = archs.family_stop_ids("qwen4exp", {"tokenizer.ggml.eos_token_id": 248050})
        self.assertTrue({248044, 248046, 248050} <= set(ids))

    def test_an_unknown_arch_is_still_refused(self):
        self.assertIsNone(archs.resolve("llama"))
        self.assertEqual(archs.family_stop_ids("llama"), ())


if __name__ == "__main__":
    unittest.main()
