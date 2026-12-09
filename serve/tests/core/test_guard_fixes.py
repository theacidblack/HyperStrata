"""CPU-only regression: the family stop ids reach the engine, and a stop string cuts reasoning too."""
import json
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from serve import archs  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402


def service(script, max_context=32768):
    tok = ByteTokenizer()
    return Service(MockEngine(tok, script, max_context=max_context), tok,
                   ChatTemplate(ROOT / "serve/chat_template.jinja"))


class FamilyStopIdsReachTheEngine(unittest.TestCase):
    def test_qwen4_family_ids_join_the_engine_eos(self):
        svc = service("ok")
        svc.model_arch = "qwen4"
        svc.add_family_stop_ids()
        self.assertIn(248044, svc.engine.eos_ids)
        self.assertIn(248046, svc.engine.eos_ids)

    def test_a_family_without_a_row_leaves_the_engine_untouched(self):
        svc = service("ok")
        svc.model_arch = "qwen36"
        before = svc.engine.eos_ids
        svc.add_family_stop_ids()
        self.assertEqual(svc.engine.eos_ids, before)


class StopCutsReasoningToo(unittest.TestCase):
    def test_a_stop_string_inside_reasoning_ends_the_reply(self):
        svc = service("thinking about ZEBRA and more")
        httpd = serve(svc, port=0)
        try:
            body = {"model": "x", "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 500, "stream": True, "stop": ["ZEBRA"]}
            req = urllib.request.Request(
                f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode()
        finally:
            httpd.shutdown()
            httpd.server_close()
        reasoning, finish = "", None
        for line in raw.splitlines():
            if not line.startswith("data: {"):
                continue
            ev = json.loads(line[6:])
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}
                for key in ("reasoning_content", "reasoning"):
                    if isinstance(delta.get(key), str):
                        reasoning += delta[key]
                finish = choice.get("finish_reason") or finish
        self.assertNotIn("ZEBRA", reasoning)
        self.assertTrue(reasoning, "the reasoning before the stop string must have been sent")
        self.assertEqual(finish, "stop")


class Qwen4PresencePenalty(unittest.TestCase):
    def test_both_qwen4_sets_carry_the_card_penalty(self):
        self.assertEqual(archs.model_card_sampling("qwen4", True)["presence_penalty"], 1.5)
        self.assertEqual(archs.model_card_sampling("qwen4", False),
                         {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})


if __name__ == "__main__":
    unittest.main()
