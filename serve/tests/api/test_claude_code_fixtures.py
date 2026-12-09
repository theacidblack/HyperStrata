"""Claude Code's request shapes, replayed from dev/serve/fixtures/claude_code (V-API-06).

Every fixture is a recorded body; the mock engine answers it, so the test needs no model, GPU or port 8080.
The one live test is marked hw and skipped with its reason: it needs a pinned Claude Code binary on this
machine and the real engine.
"""
import json
import os
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate, anthropic_to_messages
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "claude_code"
CTX = 131072


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class Shapes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "ok", max_context=CTX), tok,
                          ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "anthropic-version": "2023-06-01",
                                              "anthropic-beta": "prompt-caching-2024-07-31"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    def messages(self, name, path="/v1/messages"):
        code, text = self.post(path, fixture(name))
        self.assertEqual(code, 200, (name, text[:500]))
        return text

    def test_system_with_the_billing_header(self):
        text = self.messages("01-system-billing.json")
        self.assertIn("event: message_start", text)
        self.assertIn("event: message_stop", text)
        # The stamp is pinned: the same request with another cch is the same prompt (the cache reuses it).
        body = fixture("01-system-billing.json")
        pinned = anthropic_to_messages(body)[0][0]["content"]
        self.assertIn("cch=fffff;", pinned)
        self.assertIn("cc_version=2.1.170.fff;", pinned)

    def test_tools(self):
        text = self.messages("02-tools.json")
        self.assertIn("event: message_start", text)
        self.assertIn("event: message_stop", text)

    def test_tool_result_with_an_image_parses(self):
        # A vision part needs the model's projector, which this suite never starts: the parser is the test.
        body = fixture("03-tool-result-image.json")
        messages, _, _ = anthropic_to_messages(body)
        results = [m for m in messages if m.get("role") == "tool"]
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["tool_call_id"], "toolu_01AbCdEf")
        parts = results[0]["content"]
        self.assertIsInstance(parts, list)
        image = next(p for p in parts if p.get("type") == "image")
        self.assertTrue(image["source"].startswith("data:image/png;base64,"))

    def test_thinking_on_and_off(self):
        on = anthropic_to_messages(fixture("04-thinking-on.json"))[2]
        self.assertIsNot(on.get("enable_thinking"), False)
        off = anthropic_to_messages(fixture("05-thinking-off.json"))[2]
        self.assertIs(off.get("enable_thinking"), False)
        self.assertIn("event: message_start", self.messages("04-thinking-on.json"))

    def test_count_tokens(self):
        code, text = self.post("/v1/messages/count_tokens", fixture("06-count-tokens.json"))
        self.assertEqual(code, 200, text[:500])
        self.assertGreater(json.loads(text)["input_tokens"], 0)

    def test_beta_query_string(self):
        text = self.messages("07-beta-query.json", "/v1/messages?beta=true")
        self.assertIn("content", json.loads(text))


class Live(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("HYPER_CLAUDE_CODE_LIVE"),
                         "hw: needs a pinned Claude Code binary and the real engine; this suite runs neither")
    def test_live_claude_code_smoke(self):
        self.skipTest("hw: the live smoke test is run by hand against a pinned Claude Code version")
