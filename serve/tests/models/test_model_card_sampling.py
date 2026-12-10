"""serve/test_model_card_sampling.py - a request that sends no sampling gets the model card's, not greedy (mock engine).

Qwen3.6's card: thinking mode temperature 1.0 / top_p 0.95 / top_k 20 / presence_penalty 1.5, non-thinking
0.6 / 0.95 / 20 with no presence penalty.  Every family has a card row; an unknown architecture keeps the
request/config value.  The request's own fields win, then the Chat settings shared with apps, then the config's
`sampling` block, then the card.  Temperature 0 in thinking mode gets the card's thinking temperature (greedy
decoding loops while thinking); in non-thinking mode it is greedy.

    python -m unittest serve.test_model_card_sampling -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, HyperEngine, model_card_sampling, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


class Recording(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.sampling = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class ModelCardSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = Recording(cls.tok, "<think>\nhm\n</think>\n\nok", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.model_arch = "qwen35moe"
        self.svc.sampling_defaults = {}
        self.svc.shared = {}
        self.svc.config_effort = None

    def tearDown(self):
        self.svc.model_arch = None

    def keys(self, **body):
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, **body}
        self.engine.sampling = {}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
        return HyperEngine.sampling_keys(self.engine.sampling)

    def test_tables(self):
        self.assertEqual(model_card_sampling("qwen35moe", True),
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5})
        self.assertEqual(model_card_sampling("clover_moe", False),
                         {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0})
        self.assertEqual(model_card_sampling("tiel36", True), model_card_sampling("qwen35moe", True))
        self.assertEqual(model_card_sampling("flint", True),
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5})
        self.assertEqual(model_card_sampling("inkling2", True),
                         {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "presence_penalty": 1.5})
        self.assertEqual(model_card_sampling(None, True), {})
        self.assertEqual(model_card_sampling("unknown", False), {})

    def test_thinking_default(self):
        k = self.keys()
        self.assertIn("temperature=1.0", k)
        self.assertIn("top_p=0.95", k)
        self.assertIn("top_k=20", k)
        self.assertIn("penalty_present=1.5", k)

    def test_non_thinking_default(self):
        k = self.keys(reasoning_effort="none")
        self.assertIn("temperature=0.6", k)
        self.assertIn("top_p=0.95", k)
        self.assertNotIn("penalty_present", k)              # the instruct set carries no presence penalty

    def test_an_unknown_arch_keeps_the_request_and_config(self):
        self.svc.model_arch = "llama"
        self.assertEqual(self.keys(), "")
        self.svc.sampling_defaults = {"temperature": 0.6}
        self.assertEqual(self.keys().strip(), "temperature=0.6")

    def test_request_wins_and_zero_is_greedy(self):
        k = self.keys(temperature=0)                        # thinking: the card's floor replaces greedy
        self.assertIn("temperature=1.0", k)
        self.assertIn("top_k=20", k)
        k = self.keys(temperature=0, reasoning_effort="none")   # non-thinking: greedy is honored
        self.assertNotIn("temperature", k)
        self.assertIn("top_k=20", k)
        k = self.keys(temperature=0.3, top_p=0.5)
        self.assertIn("temperature=0.3", k)
        self.assertIn("top_p=0.5", k)

    def test_config_block_and_shared_settings_win_over_the_card(self):
        self.svc.sampling_defaults = {"temperature": 0.6, "top_k": 40}
        k = self.keys()
        self.assertIn("temperature=0.6", k)
        self.assertIn("top_k=40", k)
        self.assertIn("top_p=0.95", k)
        self.svc.shared = {"temperature": 0.2}
        self.assertIn("temperature=0.2", self.keys())
        self.svc.sampling_defaults = {"temperature": 0}
        self.svc.shared = {}
        self.assertIn("temperature=1.0", self.keys())    # thinking: a config that asks for greedy gets the floor
        self.assertNotIn("temperature", self.keys(reasoning_effort="none"))   # non-thinking: greedy is honored

    def test_no_family_no_defaults(self):
        self.svc.model_arch = None
        self.assertEqual(self.keys(), "")


if __name__ == "__main__":
    unittest.main()
