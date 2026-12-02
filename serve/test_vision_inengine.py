"""serve/test_vision_inengine.py - the server's one choice of image encoder per run.

A run with a vision block and --mmproj on the engine's arguments uses the engine's own encoder.  A run
without either keeps the separate encoder, and a text-only run loads no projector at all.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import serve.server as server


class VisionMode(unittest.TestCase):
    def test_text_only_config_has_no_encoder(self):
        """No vision block: no projector, and the engine arguments are untouched."""
        self.assertIsNone(server.vision_mode({"arch": "qwen35moe", "args": ["--model", "m.gguf"]}))

    def test_vision_block_without_mmproj_uses_the_separate_encoder(self):
        cfg = {"arch": "qwen35moe", "args": ["--model", "m.gguf"],
               "vision": {"exe": "strata-vision", "mmproj": "mmproj.gguf"}}
        self.assertEqual(server.vision_mode(cfg), "separate")

    def test_vision_block_with_mmproj_uses_the_engine(self):
        cfg = {"arch": "qwen35moe", "args": ["--model", "m.gguf", "--mmproj", "mmproj.gguf"],
               "vision": {"exe": "strata-vision", "mmproj": "mmproj.gguf"}}
        self.assertEqual(server.vision_mode(cfg), "in-engine")

    def test_clover_moe_never_uses_the_engine_encoder(self):
        cfg = {"arch": "clover_moe", "args": ["--mmproj", "mmproj.gguf"],
               "vision": {"exe": "strata-vision", "mmproj": "mmproj.gguf"}}
        self.assertEqual(server.vision_mode(cfg), "separate")

    def test_flint_never_uses_the_engine_encoder(self):
        cfg = {"arch": "flint", "args": ["--mmproj", "mmproj.gguf"],
               "vision": {"exe": "strata-vision", "mmproj": "mmproj.gguf"}}
        self.assertEqual(server.vision_mode(cfg), "separate")

    def test_inkling2_uses_the_engine_encoder(self):
        cfg = {"arch": "inkling2", "args": ["--mmproj", "mmproj.gguf"],
               "vision": {"exe": "strata-vision", "mmproj": "mmproj.gguf"}}
        self.assertEqual(server.vision_mode(cfg), "in-engine")


class EngineVisionEncode(unittest.TestCase):
    class FakeEngine:
        def __init__(self):
            self.calls = []
            self.spawn = ("hyper", ["--mmproj", "mmproj.gguf"])

        def alive(self):
            return True

        def encode_image(self, image, out):
            self.calls.append((image, out))
            pathlib.Path(out).write_bytes(b"SVE1")
            return 7

    def test_encode_goes_through_the_engine_and_is_cached(self):
        png = b"\x89PNG\r\n\x1a\n" + b"x" * 16
        engine = self.FakeEngine()
        v = server.EngineVision(engine, {})
        try:
            out, n = v.encode(png)
            self.assertEqual(n, 7)
            self.assertTrue(pathlib.Path(out).is_file())
            self.assertEqual(len(engine.calls), 1)
            again, n2 = v.encode(png)
            self.assertEqual((again, n2), (out, 7))
            self.assertEqual(len(engine.calls), 1, "the same picture is encoded once")
        finally:
            v.shutdown()

    def test_non_engine_arch_keeps_the_separate_encoder(self):
        """The server's choice is the same table the engine's --mmproj check reads."""
        from serve import archs
        self.assertIsNotNone(archs.vision_support("qwen35moe")[0])
        self.assertIsNone(archs.vision_support("clover_moe")[0])


FAKE_ENGINE = """
import sys
print("INFO sessions=0")
print("READY 4096 stop")
sys.stdout.flush()
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
"""


class StartModelTextOnly(unittest.TestCase):
    def test_text_only_start_creates_no_vision_encoder(self):
        """A config without a vision block starts the engine and no projector, end to end."""
        with tempfile.TemporaryDirectory() as d:
            script = pathlib.Path(d) / "fake_hyper.py"
            script.write_text(FAKE_ENGINE, encoding="utf-8")
            real = server.subprocess.Popen

            def popen(cmd, **kw):
                return real([sys.executable, str(script), *cmd[1:]], **kw)

            cfg = {"exe": "fake-hyper", "args": ["--model", "m.gguf"], "arch": "qwen35moe",
                   "log": str(pathlib.Path(d) / "engine.log")}
            with mock.patch.object(server.subprocess, "Popen", popen):
                engine, vision, _sampling, _effort, groups = server.start_model(cfg, object())
            try:
                self.assertIsNone(vision, "a text-only config loads no projector")
                self.assertEqual(groups, [])
            finally:
                engine.unload()


if __name__ == "__main__":
    unittest.main()
