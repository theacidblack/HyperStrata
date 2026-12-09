"""GET /v1/models carries OpenAI's standard fields, and the router extras stay optional (V-API-04)."""
import json
import unittest
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[3]
CTX = 131072


class StandardFields(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "ok", max_context=CTX), tok,
                          ChatTemplate(ROOT / "serve" / "chat_template.jinja"), model_name="m")
        cls.svc.set_aliases(["local"])
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_every_entry(self):
        with urllib.request.urlopen(self.base + "/v1/models", timeout=30) as r:
            data = json.loads(r.read())["data"]
        self.assertEqual([m["id"] for m in data], ["m", "local"])
        for model in data:
            with self.subTest(model=model["id"]):
                self.assertEqual(model["object"], "model")
                self.assertIsInstance(model["created"], int)
                self.assertEqual(model["owned_by"], "hyper")
                # the router extras are still there, and optional for a client to read
                self.assertIn("status", model)
                self.assertIn("meta", model)
                self.assertIn("architecture", model)
