"""The touched server sources stay pure ASCII, and a U+FFFD sentinel still works.

`dev/AGENTS.md` keeps the source files pure ASCII.  `serve/server.py` carried a
literal U+FFFD at the detokenizer sentinel; the escape `"\ufffd"` is the same
value in ASCII source.  These tests fail on revert: the file stops decoding as
ASCII, or the sentinel stops dropping a reply that ends in the replacement
character.

    python -m pytest serve/test_source_ascii.py -q
"""
import unittest
from pathlib import Path

from serve.server import Detokenizer

HERE = Path(__file__).resolve().parent
ASCII_SOURCES = (
    "server.py",
    "frontend.py",
    "archs.py",
    "config.py",
    "engine_service.py",
    "runconfig.py",
    "chat_template.jinja",
)


class SourceAsciiTest(unittest.TestCase):
    def test_the_touched_sources_are_ascii(self):
        for name in ASCII_SOURCES:
            path = HERE / name
            if not path.exists():
                continue
            data = path.read_bytes()
            if data.startswith(b"\xef\xbb\xbf"):
                data = data[3:]
            bad = [i for i, byte in enumerate(data) if byte > 127]
            self.assertEqual(bad, [], "%s is not ASCII at byte(s) %s"
                             % (name, bad[:10]))


class _StubTokenizer:
    """A tokenizer without token_bytes, so Detokenizer re-decodes every time."""

    def __init__(self, text):
        self.text = text

    def decode(self, ids):
        return self.text


class SentinalBehaviourTest(unittest.TestCase):
    def test_a_reply_ending_in_the_replacement_character_is_dropped(self):
        detok = Detokenizer(_StubTokenizer("ok\ufffd"))
        self.assertEqual(detok.push(1), "")

    def test_a_ready_reply_passes_through(self):
        detok = Detokenizer(_StubTokenizer("ok"))
        self.assertEqual(detok.push(1), "ok")


if __name__ == "__main__":
    unittest.main()
