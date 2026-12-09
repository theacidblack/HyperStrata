"""serve/test_vision_arch.py - the picture capability per family (serve/archs.py) and Flint's clean refusal.

    python -m unittest serve.test_vision_arch -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from serve.archs import FAMILIES, VISION, vision_support  # noqa: E402
from serve.frontend import ChatTemplate, anthropic_to_messages  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CTX = 4096
IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}


class Projectors(unittest.TestCase):
    def test_every_family_has_a_row(self):
        self.assertEqual(set(VISION), set(FAMILIES))

    def test_qwen_and_its_distills_have_the_qwen3vl_projector(self):
        for arch in ("qwen35moe", "tiel36", "qwen36"):
            with self.subTest(arch=arch):
                projector, reason = vision_support(arch)
                self.assertIn("qwen3vl", projector)
                self.assertIn("mmproj-Q8_0", projector)
                self.assertIsNone(reason)

    def test_inkling2_has_the_inkling2v_projector(self):
        projector, reason = vision_support("inkling2")
        self.assertIn("inkling2v", projector)
        self.assertIn("mmproj-BF16", projector)
        self.assertIsNone(reason)

    def test_qwen4_has_the_qwen3vl_projector(self):
        projector, reason = vision_support("qwen4exp")
        self.assertIn("qwen3vl", projector)
        self.assertIn("mmproj-BF16", projector)
        self.assertIsNone(reason)

    def test_clover_has_none_and_says_why(self):
        projector, reason = vision_support("clover_moe")
        self.assertIsNone(projector)
        self.assertIn("reads text only", reason)

    def test_flint_has_none_and_says_why(self):
        projector, reason = vision_support("flint")
        self.assertIsNone(projector)
        self.assertIn("no picture projector", reason)
        self.assertIn("Flint reads text only", reason)

    def test_unknown_architecture_has_none(self):
        self.assertIsNone(vision_support("llama")[0])


class NeverEncodes:
    """A configured encoder that must not run for a family with no projector."""

    def encode(self, source):
        raise AssertionError("Flint has no projector: the encoder must not be reached")


class FlintPictures(unittest.TestCase):
    MSG = [{"role": "user", "content": [{"type": "text", "text": "what is it?"}, IMAGE]}]

    def service(self, arch, vision=None):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=CTX), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision)
        svc.model_arch = arch
        return tok, svc

    def test_prepare_refuses_a_picture(self):
        for vision in (None, NeverEncodes()):
            with self.subTest(vision=vision is not None):
                tok, svc = self.service("flint", vision)
                with self.assertRaisesRegex(ValueError, "Flint reads text only"):
                    svc.prepare(self.MSG, None, {})

    def test_over_http_is_a_400_not_a_crash(self):
        tok, svc = self.service("flint", NeverEncodes())
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            body = {"model": "m", "max_tokens": 8, "messages": self.MSG}
            req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                        headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(req, timeout=30)
            with caught.exception as e:
                self.assertEqual(e.code, 400)
                err = json.loads(e.read().decode())["error"]
            self.assertEqual(err["type"], "invalid_request_error")
            self.assertIn("Flint reads text only", err["message"])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_a_tool_picture_is_a_note(self):
        tok, svc = self.service("flint", NeverEncodes())
        call = {"role": "assistant",
                "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a.png"}}]}
        msgs = [{"role": "user", "content": "look"}, call,
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [IMAGE]}]}]
        m, _, _ = anthropic_to_messages({"messages": msgs})
        ids, _, _ = svc.prepare(m, None, {})
        self.assertIn("[image omitted: this model has no picture projector; Flint reads text only]", tok.decode(ids))

    def test_qwen_without_an_encoder_still_answers_with_a_note(self):
        tok, svc = self.service("qwen35moe", None)
        ids, _, _ = svc.prepare(self.MSG, None, {})
        self.assertIn("[image omitted: this server was started without the vision encoder", tok.decode(ids))


if __name__ == "__main__":
    unittest.main()
