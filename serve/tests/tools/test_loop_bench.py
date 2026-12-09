"""The loop bench (loop-free plan, Layer D): it measures repetition, not guesses it.

Every test uses pure helpers or a synthetic record, so there is no server, no
network, no sleep and no wall-clock assertion.  The tests fail when the
measure changes: a repeated phrase stops being repeated, a novel answer starts
being counted as a loop, a capped request stops being capped, the summary stops
counting, or the fixed prompt sets lose an arch.

    python -m pytest serve/test_loop_bench.py -q
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from loop_bench import (  # noqa: E402
    ARCHS, REPEAT_MIN, format_summary, is_capped, is_repeated, load_prompts,
    longest_repeat, make_record, summarize,
)


def phrase(count):
    return " ".join("token%02d" % i for i in range(count))


class LongestRepeatTest(unittest.TestCase):
    def test_a_30_word_phrase_repeated_three_times_is_a_loop(self):
        text = " ".join([phrase(30)] * 3)
        record = make_record("qwen4", "arith", 0, 900, "stop", 1.0, text, 8192)
        self.assertGreaterEqual(record["longest_repeat"], 30)
        self.assertTrue(record["repeated"])
        self.assertTrue(is_repeated(record["longest_repeat"]))

    def test_a_loop_in_the_reasoning_text_is_counted(self):
        reasoning = " ".join([phrase(30)] * 3)
        record = make_record("qwen4", "proof", 0, 4096, "length", 30.0, "",
                             8192, reasoning=reasoning)
        self.assertEqual(record["longest_repeat"], 0)
        self.assertGreaterEqual(record["longest_reasoning_repeat"], 30)
        self.assertTrue(record["repeated"])

    def test_read_answer_keeps_the_reasoning_content(self):
        from loop_bench import read_answer
        reply = {"choices": [{"message": {"content": "ok",
                                          "reasoning_content": "think"},
                              "finish_reason": "stop"}],
                 "usage": {"completion_tokens": 7}}
        self.assertEqual(read_answer(reply), ("ok", "think", 7, "stop"))

    def test_a_novel_answer_is_not_a_loop(self):
        text = " ".join("fresh%02d" % i for i in range(40))
        record = make_record("qwen4", "riddle", 1, 120, "stop", 0.5, text, 8192)
        self.assertEqual(longest_repeat(text), 0)
        self.assertFalse(record["repeated"])

    def test_a_short_cycle_stays_below_the_loop_threshold(self):
        text = " ".join([phrase(12)] * 2)
        self.assertLess(longest_repeat(text), REPEAT_MIN)
        self.assertFalse(is_repeated(longest_repeat(text)))

    def test_empty_text_has_no_repeat(self):
        self.assertEqual(longest_repeat(""), 0)
        self.assertEqual(longest_repeat("one"), 0)


class CappedTest(unittest.TestCase):
    def test_a_response_at_the_cap_is_capped(self):
        self.assertTrue(is_capped(8192, 8192))
        self.assertTrue(is_capped(8176, 8192))
        record = make_record("flint", "plan", 2, 8192, "length", 900.0, "x", 8192)
        self.assertTrue(record["capped"])
        self.assertEqual(record["finish_reason"], "length")

    def test_a_response_below_the_cap_is_not_capped(self):
        self.assertFalse(is_capped(8000, 8192))
        self.assertFalse(is_capped(8175, 8192))
        record = make_record("flint", "plan", 2, 8000, "stop", 10.0, "x", 8192)
        self.assertFalse(record["capped"])


class SummaryTest(unittest.TestCase):
    def test_the_summary_counts_requests_capped_and_repeated(self):
        records = [
            {"arch": "qwen4", "completion_tokens": 100,
             "capped": False, "repeated": False},
            {"arch": "qwen4", "completion_tokens": 8192,
             "capped": True, "repeated": True},
            {"arch": "qwen36", "completion_tokens": 40,
             "capped": False, "repeated": False},
        ]
        summary = summarize(records)
        self.assertEqual(summary["qwen4"]["requests"], 2)
        self.assertEqual(summary["qwen4"]["capped"], 1)
        self.assertEqual(summary["qwen4"]["repeated"], 1)
        self.assertEqual(summary["qwen4"]["max_tokens"], 8192)
        self.assertEqual(summary["qwen36"]["requests"], 1)
        self.assertEqual(summary["qwen36"]["max_tokens"], 40)

    def test_a_missing_arch_prints_pending(self):
        summary = summarize([{"arch": "qwen4", "completion_tokens": 10,
                              "capped": False, "repeated": False}])
        lines = format_summary(summary, ["qwen4", "flint"])
        self.assertTrue(any("qwen4: requests 1" in line for line in lines))
        self.assertTrue(any("flint: PENDING" in line for line in lines))


class PromptFileTest(unittest.TestCase):
    def test_every_arch_has_eight_ascii_prompts(self):
        prompts = load_prompts()
        self.assertEqual(set(prompts), set(ARCHS))
        for arch in ARCHS:
            items = prompts[arch]
            self.assertEqual(len(items), 8, arch)
            self.assertEqual(len({item["id"] for item in items}), 8, arch)
            for item in items:
                item["text"].encode("ascii")
                self.assertTrue(item["text"].strip())


if __name__ == "__main__":
    unittest.main()
