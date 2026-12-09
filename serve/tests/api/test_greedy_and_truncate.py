"""CPU-only regression: a thinking request is never sampled greedily, and truncate_middle cuts whole messages."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from serve import archs  # noqa: E402
from serve.server import ByteTokenizer, CTX_SLACK, HIGH_EFFORT, MockEngine, Service  # noqa: E402


class NoGreedyThinking(unittest.TestCase):
    def test_a_family_with_a_card_row_leaves_greedy_thinking(self):
        tok = ByteTokenizer()
        for arch in archs.FAMILIES:
            svc = Service(MockEngine(tok, "ok"), tok, None)
            svc.model_arch = arch
            asked = {"temperature": 0.0, "system": HIGH_EFFORT}
            out = svc.no_greedy_thinking(asked, True)
            self.assertGreater(out["temperature"], 0.0, arch)
            self.assertEqual(out["system"], HIGH_EFFORT, arch)
            self.assertEqual(svc.no_greedy_thinking({"temperature": 0.0}, False)["temperature"], 0.0, arch)
            # None is not an ask for greedy: it must pass through untouched, not be reported as 0.
            self.assertIsNone(svc.no_greedy_thinking({"temperature": None}, True).get("temperature"), arch)
            self.assertEqual(svc.no_greedy_thinking({}, True), {}, arch)


class TruncateMiddleKeepsWholeMessages(unittest.TestCase):
    def test_the_head_and_tail_start_at_a_message_boundary(self):
        tok = ByteTokenizer()
        start = tok.encode("<|im_start|>", parse_special=True)
        self.assertEqual(len(start), 1)
        ids = [i for block in ([start + list(range(10))] * 60) for i in block]   # 60 messages of 11 ids
        svc = Service(MockEngine(tok, "ok", max_context=300), tok, None)
        out = svc.truncate_prompt_middle(ids, max_new=1)
        prompt_room = 300 - CTX_SLACK - 1
        why = f"prompt_room={prompt_room} ids={len(ids)} out={len(out)} first={out[:12]} last={out[-12:]}"
        self.assertLess(len(out), len(ids), why)
        self.assertEqual(out[0], start[0], why)
        # The head ends at the last message start that fits keep_start, so the kept tail starts right after it.
        keep_start = (prompt_room + 1) // 2
        head_len = ((keep_start - 1) // 11) * 11
        self.assertGreater(head_len, 0, why)
        self.assertEqual(len(out) % 11, 0, why)
        self.assertEqual(out[head_len], start[0], why)
        # Every 11 ids begins one whole message: a raw cut would leave a fragment and shift this cadence.
        for i in range(0, len(out), 11):
            self.assertEqual(out[i], start[0], why)


if __name__ == "__main__":
    unittest.main()
