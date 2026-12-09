"""The native-template rule is one registry fact per family (archs.NATIVE_TEMPLATE), not a name check in server.py:
qwen36 may fall back to serve/chat_template.jinja, flint and inkling2 are refused when their own template is missing.

    python -m unittest serve.test_native_template_registry
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import serve.server as S
from serve.archs import FAMILIES, NATIVE_TEMPLATE, needs_native_template


class RegistryFact(unittest.TestCase):
    def test_one_explicit_row_per_family(self):
        self.assertEqual(NATIVE_TEMPLATE,
                         {"qwen36": False, "flint": True, "inkling2": True, "qwen4": False})
        self.assertEqual(set(NATIVE_TEMPLATE), set(FAMILIES))

    def test_family_names_and_aliases_resolve_through_the_registry(self):
        for alias in ("qwen36", "qwen35moe", "clover_moe", "tiel36", "qwen4exp"):
            self.assertFalse(needs_native_template(alias), alias)
        for alias in ("flint", "inkling2"):
            self.assertTrue(needs_native_template(alias), alias)

    def test_an_unknown_architecture_keeps_the_fallback(self):
        self.assertFalse(needs_native_template("llama"))
        self.assertFalse(needs_native_template(None))


class ChatTemplateLoader(unittest.TestCase):
    def test_qwen_falls_back_to_the_bundled_template(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(S, "gguf_chat_template", return_value=None):
            t = S.load_chat_template({"arch": "clover_moe"}, Path(d))
        self.assertEqual(t.source, (S.ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8"))

    def test_flint_and_inkling_raise_the_same_sentence(self):
        for arch in ("flint", "inkling2"):
            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(S, "gguf_chat_template", return_value=None):
                pack = Path(d)
                with self.assertRaises(ValueError) as e:
                    S.load_chat_template({"arch": arch, "model": "some.gguf"}, pack)
            self.assertEqual(
                str(e.exception),
                f"the {arch} model has no chat template: {pack / 'chat_template.jinja'} is missing and its GGUF "
                f"has none; rebuild the tokenizer pack ({pack}) or set tokenizer.chat_template in the model")


if __name__ == "__main__":
    unittest.main()
