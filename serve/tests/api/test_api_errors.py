"""Each dialect's error shape for 400/404/409/503 (V-API-08, dev/docs/API.md).

  OpenAI     {"error": {"type", "message", "code"}}
  Anthropic  {"type": "error", "error": {"type", "message"}}
  Responses  {"error": {"message", "type", "param", "code"}}

The helper is tested for every status and dialect; HTTP tests cover the statuses a mock server can reach.
"""
import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.dialects.errors import ANTHROPIC_ERROR_TYPES, anthropic_error_body, error_body, openai_error_body, \
    responses_error_body
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[3]
CTX = 131072
STATUSES = (400, 404, 409, 503)


class Shapes(unittest.TestCase):
    def test_openai(self):
        for status in STATUSES:
            with self.subTest(status=status):
                body = error_body("openai", status, "boom")
                self.assertEqual(set(body), {"error"})
                err = body["error"]
                self.assertEqual(err["message"], "boom")
                self.assertEqual(err["type"], "server_error" if status >= 500 else "invalid_request_error")
                self.assertNotIn("code", err)
                self.assertEqual(set(openai_error_body("boom", code="x")["error"]), {"type", "message", "code"})

    def test_anthropic(self):
        for status in STATUSES:
            with self.subTest(status=status):
                body = error_body("anthropic", status, "boom")
                self.assertEqual(set(body), {"type", "error"})
                self.assertEqual(body["type"], "error")
                self.assertEqual(set(body["error"]), {"type", "message"})
                self.assertEqual(body["error"]["type"], ANTHROPIC_ERROR_TYPES[status])
                self.assertNotIn("code", body["error"])
        self.assertEqual(anthropic_error_body("boom", 418)["error"]["type"], "invalid_request_error")

    def test_responses(self):
        for status in STATUSES:
            with self.subTest(status=status):
                body = error_body("responses", status, "boom")
                self.assertEqual(set(body), {"error"})
                self.assertEqual(set(body["error"]), {"message", "type", "param", "code"})
                self.assertEqual(body["error"]["type"], "server_error" if status >= 500 else "invalid_request_error")
                self.assertEqual(responses_error_body("boom", code="c", param="p")["error"]["code"], "c")


class OverHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "ok", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read() or b"{}")

    def test_400_per_dialect(self):
        cases = (("/v1/chat/completions", {"messages": 5}, "openai"),
                 ("/v1/messages", {"messages": "hi", "max_tokens": 4}, "anthropic"),
                 ("/v1/responses", {"input": "hi", "temperature": "hot"}, "responses"))
        for path, body, api in cases:
            with self.subTest(path=path), mock.patch("builtins.print"):
                code, out = self.post(path, body)
            self.assertEqual(code, 400, out)
            if api == "anthropic":
                self.assertEqual((out["type"], out["error"]["type"]), ("error", "invalid_request_error"))
            elif api == "responses":
                self.assertEqual(out["error"]["type"], "invalid_request_error")
            else:
                self.assertEqual(out["error"]["type"], "invalid_request_error")

    def test_404_per_reachable_dialect(self):
        code, out = self.post("/v1/nothing", {})
        self.assertEqual((code, out["error"]["type"]), (404, "invalid_request_error"))
        code, out = self.post("/v1/responses/abc", {})
        self.assertEqual((code, out["error"]["code"], out["error"]["type"]), (404, "not_found", "invalid_request_error"))

    def test_409_openai(self):
        with self.svc.fifo:
            code, out = self.post("/v1/load", {})
        self.assertEqual(code, 409, out)
        self.assertEqual(out["error"]["type"], "model_busy")

    def test_503_per_dialect(self):
        cases = (("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, "openai"),
                 ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}, "anthropic"),
                 ("/v1/responses", {"input": "hi"}, "responses"))
        for path, body, api in cases:
            with self.subTest(path=path), \
                    mock.patch.object(self.engine, "generate", side_effect=EngineDied("stopped")):
                code, out = self.post(path, body)
            self.assertEqual(code, 503, out)
            if api == "anthropic":
                self.assertEqual((out["type"], out["error"]["type"]), ("error", "overloaded_error"))
            elif api == "responses":
                self.assertEqual((out["error"]["type"], out["error"]["code"]), ("server_error", "server_error"))
            else:
                self.assertEqual(out["error"]["type"], "server_error")
