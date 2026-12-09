"""The loop incidence report (loop-free plan, Layer D): it counts what the logs really say.

The tests build small synthetic log text, so they need no real log file, no server and no
network.  They fail when the counting changes: a capped request stops being capped, a marker
stops being counted, an empty log starts crashing or inventing a number.

    python -m pytest serve/test_loop_report.py -q
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from loop_report import DEFAULT_CAP, parse_text, read_log, repeated_ngrams, summarize  # noqa: E402

REQUEST = ("[hyper] request prompt 1,000 cached 0 output {out} prompt_read 10 ms "
           "total 20 ms prefill 100.0 tok/s decode 50.0 tok/s")


def log_with(*outputs):
    return "\n".join(REQUEST.format(out=o) for o in outputs) + "\n"


class CappedRequestTest(unittest.TestCase):
    def test_a_request_at_the_cap_is_capped(self):
        report = parse_text(log_with("8,192"))
        self.assertEqual(report.requests, 1)
        self.assertEqual(report.max_output, 8192)
        self.assertEqual(report.capped, 1)
        self.assertEqual(report.cap, DEFAULT_CAP)

    def test_a_request_below_the_cap_is_not_capped(self):
        report = parse_text(log_with("8,000"))
        self.assertEqual(report.requests, 1)
        self.assertEqual(report.capped, 0)

    def test_near_the_cap_counts_and_just_below_near_does_not(self):
        report = parse_text(log_with("8,180", "8,100"))
        self.assertEqual(report.capped, 1)

    def test_the_cap_declared_in_the_log_wins(self):
        text = "  note   thinking capped at 6,144 of 16,384\n" + log_with("16,384")
        report = parse_text(text)
        self.assertEqual(report.cap, 16384)
        self.assertEqual(report.cap_source, "log")
        self.assertEqual(report.capped, 1)

    def test_an_option_cap_overrides_the_log(self):
        text = "  note   thinking capped at 6,144 of 16,384\n" + log_with("8,192")
        report = parse_text(text, cap=8192, cap_given=True)
        self.assertEqual(report.cap, 8192)
        self.assertEqual(report.cap_source, "option")
        self.assertEqual(report.capped, 1)


class MarkerTest(unittest.TestCase):
    def test_each_budget_and_recovery_marker_is_counted_once(self):
        text = "\n".join([
            "[hyper] thinking budget reached (6144 tokens): wrapping up the thinking",
            "  note   reasoning_budget_tokens is in effect",
            "[hyper] repeated reasoning detected at 100 tokens: ending the reasoning",
            "[hyper] the reply repeated a phrase of 3 tokens at 200 tokens: ended",
            '  warn   reasoning_loop_recovery: "stop" ended the reply',
            "  warn   no answer: max tokens ended while thinking",
        ]) + "\n"
        report = parse_text(text)
        self.assertEqual(report.markers["thinking budget"], 1)
        self.assertEqual(report.markers["reasoning_budget_tokens"], 1)
        self.assertEqual(report.markers["repeated reasoning detected"], 1)
        self.assertEqual(report.markers["reply repeated a phrase"], 1)
        self.assertEqual(report.markers["reasoning_loop_recovery"], 1)
        self.assertEqual(report.markers["max tokens ended while thinking"], 1)

    def test_markers_are_counted_per_occurrence(self):
        report = parse_text("[hyper] thinking budget reached (6144 tokens)\n"
                            "[hyper] thinking budget reached (6144 tokens)\n")
        self.assertEqual(report.markers["thinking budget"], 2)


class NoTextTest(unittest.TestCase):
    def test_an_empty_log_yields_zero_counts_and_no_crash(self):
        report = parse_text("")
        self.assertEqual(report.requests, 0)
        self.assertEqual(report.capped, 0)
        self.assertEqual(report.text_chars, 0)
        self.assertEqual(report.ngram_total, 0)
        for name, count in report.markers.items():
            self.assertEqual(count, 0, name)

    def test_an_unrecognised_log_yields_zero_counts(self):
        report = parse_text("some other program\nnothing to count here\n")
        self.assertEqual(report.requests, 0)
        self.assertEqual(report.capped, 0)
        self.assertEqual(report.text_chars, 0)
        self.assertEqual(report.ngram_total, 0)

    def test_a_log_without_text_reports_no_ngram_numbers(self):
        report = parse_text(log_with("100"))
        self.assertEqual(report.text_chars, 0)
        self.assertEqual(report.ngram_total, 0)
        self.assertEqual(report.ngram_repeated, 0)


class TextNgramTest(unittest.TestCase):
    def test_the_ngram_measure_counts_only_what_the_log_prints(self):
        report = parse_text("answer: one two three four five six seven eight nine ten\n")
        self.assertGreater(report.ngram_total, 0)
        self.assertEqual(report.ngram_repeated, 0)

    def test_a_repeated_phrase_is_seen(self):
        total, repeated = repeated_ngrams("a b c d e f g h " * 3, 8)
        self.assertEqual(total, 17)
        self.assertEqual(repeated, 9)

    def test_short_text_has_no_ngrams(self):
        self.assertEqual(repeated_ngrams("answer: a b c", 8), (0, 0))


class LogFileTest(unittest.TestCase):
    def test_a_utf16_log_is_read_like_a_utf8_one(self):
        import tempfile
        body = log_with("8,192")
        with tempfile.TemporaryDirectory() as tmp:
            utf16 = Path(tmp) / "utf16.log"
            utf8 = Path(tmp) / "utf8.log"
            utf16.write_bytes(body.encode("utf-16"))
            utf8.write_bytes(body.encode("utf-8"))
            for path in (utf16, utf8):
                text, _, truncated = read_log(path)
                self.assertFalse(truncated)
                report = parse_text(text)
                self.assertEqual(report.requests, 1, path.name)
                self.assertEqual(report.capped, 1, path.name)

    def test_the_limit_reports_itself(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "big.log"
            path.write_bytes(log_with("10", "20", "30").encode("utf-8"))
            text, lines, truncated = read_log(path, limit=2)
            self.assertTrue(truncated)
            self.assertEqual(lines, 2)
            self.assertEqual(parse_text(text).requests, 2)


class SummaryTest(unittest.TestCase):
    def test_the_summary_names_every_counter(self):
        summary = summarize([parse_text(log_with("8,192"))])
        for name in ("requests", "capped", "thinking budget", "reasoning_budget_tokens",
                     "repeated reasoning detected", "reply repeated a phrase",
                     "reasoning_loop_recovery"):
            self.assertIn(name, summary)


if __name__ == "__main__":
    unittest.main()
