"""The route table (V-API-07): every row's auth answer, checked against a live mock server.

A row with auth yes is 401 without the key and not 401 with it; a row with auth no is never 401.
"""
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.dialects import ROUTES, auth_required, api_of
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[3]
CTX = 131072
KEY = "secret"

# A concrete path for each wildcard row.
SAMPLES = {"/web/*": "/web/app.js",
           "/fonts/*": "/fonts/outfit-latin-wght.woff2",
           "/v1/images/files/*": "/v1/images/files/none.png",
           "/slots/*": "/slots/0",
           "/v1/responses/*": "/v1/responses/abc",
           "*": "/v1/models"}


def sample(route):
    return SAMPLES.get(route.path, route.path)


class Table(unittest.TestCase):
    def test_no_duplicate_rows(self):
        seen = [(r.method, r.path) for r in ROUTES]
        self.assertEqual(len(seen), len(set(seen)))

    def test_every_row_answers_its_own_auth(self):
        for route in ROUTES:
            with self.subTest(method=route.method, path=route.path):
                self.assertEqual(auth_required(route.method, sample(route)), route.auth)

    def test_query_and_trailing_slash_are_ignored(self):
        self.assertTrue(auth_required("GET", "/v1/models?x=1"))
        self.assertFalse(auth_required("GET", "/health/"))
        self.assertIsNone(auth_required("GET", "/not-a-route"))

    def test_api_of(self):
        self.assertEqual(api_of("/v1/messages"), "anthropic")
        self.assertEqual(api_of("/v1/messages/count_tokens?beta=true"), "anthropic")
        self.assertEqual(api_of("/v1/responses/abc"), "responses")
        self.assertEqual(api_of("/v1/chat/completions"), "openai")
        self.assertEqual(api_of("/status"), "openai")


class EveryRowOverHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "ok", max_context=CTX), tok,
                          ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        cls.svc.api_key = KEY
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def status(self, method, path, headers=None, body=None):
        req = urllib.request.Request(self.base + path, data=body, method=method,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                r.read()
                return r.status
        except urllib.error.HTTPError as e:
            with e:
                e.read()
                return e.code

    def test_get_rows(self):
        for route in ROUTES:
            if route.method != "GET":
                continue
            path = sample(route)
            with self.subTest(path=route.path):
                code = self.status("GET", path)
                if route.auth:
                    self.assertEqual(code, 401, path)
                    self.assertNotEqual(self.status("GET", path, {"Authorization": f"Bearer {KEY}"}), 401, path)
                else:
                    self.assertNotEqual(code, 401, path)

    def test_post_rows_need_the_key(self):
        for route in ROUTES:
            if route.method != "POST":
                continue
            with self.subTest(path=route.path):
                self.assertEqual(self.status("POST", sample(route), body=b"{}"), 401)

    def test_options_is_open(self):
        self.assertNotEqual(self.status("OPTIONS", "/v1/models"), 401)
