"""The monitor stays opt-in, and its export is bounded (V-API-09)."""
import json
import unittest
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[3]
CTX = 131072


class Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "ok", max_context=CTX), tok,
                          ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        cls.svc.api_monitor = True
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def chat(self, text="hi"):
        req = urllib.request.Request(self.base + "/v1/chat/completions",
                                     data=json.dumps({"messages": [{"role": "user", "content": text}]}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()

    def test_the_summary_says_prompts_are_retained(self):
        self.chat()
        with urllib.request.urlopen(self.base + "/api/requests", timeout=30) as r:
            body = json.loads(r.read())
        self.assertIs(body["prompts_retained"], True)
        self.assertEqual(body["retention"], 100)
        self.assertEqual(body["export"], "/api/requests?export=1")

    def test_the_export_is_jsonl_without_internal_clocks(self):
        self.chat("export me")
        with urllib.request.urlopen(self.base + "/api/requests?export=1", timeout=30) as r:
            self.assertEqual(r.headers["Content-Type"], "application/x-ndjson")
            self.assertIn("attachment", r.headers["Content-Disposition"])
            self.assertEqual(r.headers["X-Monitor-Truncated"], "false")
            lines = [line for line in r.read().decode().splitlines() if line]
        self.assertGreaterEqual(len(lines), 1)
        newest = json.loads(lines[0])
        self.assertEqual(newest["path"], "/v1/chat/completions")
        self.assertIn("export me", newest["input"])
        self.assertNotIn("_clock", newest)

    def test_the_export_is_bounded(self):
        for i in range(5):
            self.chat("record " + str(i))
        text, count, truncated = self.svc.export_requests(max_bytes=200)
        self.assertTrue(truncated)
        self.assertLess(count, len(self.svc.api_requests))
        self.assertLessEqual(len(text.encode()), 200)
        text, count, truncated = self.svc.export_requests(max_bytes=8 << 20)
        self.assertFalse(truncated)
        self.assertEqual(count, len(self.svc.api_requests))
