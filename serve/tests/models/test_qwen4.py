"""Qwen4 behind the server: tokenizer and reasoning levels come from the GGUF, not a family table.

A finetune may name a new architecture string and keep the tokenizer.  The tokenizer's pre-tokenizer
comes from `tokenizer.ggml.pre`, and the accepted thinking levels plus their default come from the
model's own `tokenizer.chat_template`.  Nothing here needs a per-model row.

    python -m unittest serve.test_qwen4
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import hyper_tokenizer as ST  # noqa: E402
from serve.frontend import ChatTemplate, effort_kwargs, effort_spec  # noqa: E402

# A template in the shape the Qwen4 GGUF carries: its own level list and its own default.
QWEN4_TEMPLATE = (
    "{%- set r = reasoning_effort|default('high') -%}"
    "{%- if r not in ('xhigh', 'high', 'low', 'off') -%}"
    "{{- raise_exception('Unexpected reasoning effort ' ~ r) }}"
    "{%- endif -%}"
    "{{ r }}"
)


class PreTokenizer(unittest.TestCase):
    def test_a_declared_pre_wins_over_an_unknown_architecture(self):
        # a finetune nobody has seen before, carrying the qwen4 tokenizer
        md = {"general.architecture": "a-finetune-never-seen", "tokenizer.ggml.pre": "qwen4"}
        self.assertEqual(ST.pre_from_metadata(md, "gpt2"), "qwen4")

    def test_that_pre_carries_ignore_merges_and_the_whole_token_id(self):
        md = {"general.architecture": "a-finetune-never-seen", "tokenizer.ggml.pre": "qwen4"}
        tok = ST.Tokenizer(["a", "b", "ab"], [], pre=ST.pre_from_metadata(md, "gpt2"))
        self.assertTrue(tok.ignore_merges)
        self.assertEqual(tok.encode("ab"), [tok.ids["ab"]])

    def test_an_unknown_architecture_with_no_pre_still_refuses(self):
        with self.assertRaises(ValueError):
            ST.pre_from_metadata({"general.architecture": "a-finetune-never-seen"}, "gpt2")

    def test_the_three_existing_families_keep_their_ids(self):
        # no ignore_merges: "ab" is two pieces; with it: one whole token.  Same as before this change.
        cases = (("qwen35", [0, 1]), ("flint", [0, 1]), ("inkling2", [2]))
        for pre, want in cases:
            with self.subTest(pre=pre):
                tok = ST.Tokenizer(["a", "b", "ab"], [], pre=pre)
                self.assertEqual(tok.encode("ab"), want)


class Effort(unittest.TestCase):
    def test_the_levels_and_default_come_from_the_template(self):
        spec = effort_spec(QWEN4_TEMPLATE)
        self.assertEqual(spec["levels"], ("xhigh", "high", "low", "off"))
        self.assertEqual(spec["default"], "high")
        self.assertEqual(effort_kwargs(None, spec), {"reasoning_effort": "high"})
        self.assertEqual(effort_kwargs("high", spec), {"reasoning_effort": "high"})

    def test_a_level_the_template_does_not_declare_is_refused(self):
        spec = effort_spec(QWEN4_TEMPLATE)
        with self.assertRaises(ValueError) as caught:
            effort_kwargs("medium", spec)
        self.assertIn("medium", str(caught.exception))
        self.assertIn("high", str(caught.exception))

    def test_the_templates_own_render_agrees(self):
        template = ChatTemplate.from_source(QWEN4_TEMPLATE)
        self.assertEqual(template.render([], add_generation_prompt=False, **effort_kwargs(None, template.effort)),
                         "high")
        with self.assertRaises(Exception):
            template.render([], add_generation_prompt=False, reasoning_effort="medium")

    def test_a_template_with_no_list_keeps_the_old_table(self):
        self.assertIsNone(effort_spec("{{ messages }}"))
        self.assertEqual(effort_kwargs("medium"), {"reasoning_effort": "medium"})
        self.assertEqual(effort_kwargs("high"), {"reasoning_effort": "xhigh"})
        self.assertEqual(effort_kwargs(None), {})

    def test_the_bundled_qwen_template_keeps_its_accepted_levels(self):
        template = ChatTemplate(ROOT / "serve/chat_template.jinja")
        self.assertEqual(template.effort["levels"], ("xhigh", "medium", "low"))
        for given, want in ((None, "xhigh"), ("low", "low"), ("medium", "medium"), ("high", "xhigh"),
                            ("xhigh", "xhigh"), ("max", "xhigh")):
            with self.subTest(given=given):
                self.assertEqual(effort_kwargs(given, template.effort), {"reasoning_effort": want})
        for given in ("none", "off", "minimal", False):
            with self.subTest(given=given):
                self.assertEqual(effort_kwargs(given, template.effort), {"enable_thinking": False})


if __name__ == "__main__":
    unittest.main()
