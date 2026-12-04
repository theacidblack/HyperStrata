"""Tests for tools/qwen4_ab.py: recorded log strings, no card, no model, no engine.

    python -m unittest tools.test_qwen4_ab
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import qwen4_ab as AB  # noqa: E402

TEL_EQ = ("TEL reqend id=1 prefill_ms=13223.2 dec_tok=268 dec_ms=3755.3 mean_ms=14.012 "
          "max_ms=-1 cache_hit_pct=0.6108 swap_bytes=-1 draft_acc=0.7765")
TEL_SPACE = ("TEL reqend id 7 dec_tok 250 dec_ms 5000 mean_ms 20.0 draft_acc 0.90 steps 100")
SERVE_LINE = ("strata serve: prompt 14000 tokens = 0 reused + 14000 read in 9000 ms (1555.6 tok/s), "
              "256 generated in 3000 ms (85.3 tok/s), drafts accepted 190 of 240")
ONCE_LINE = ("prompt 14000 tokens 1555.6 tok/s, generated 256 tokens 85.30 tok/s (length); experts from VRAM "
             "91.0%, CPU experts 1.0 ms/token, router wait 0.2 ms/token, 3 experts swapped into VRAM, "
             "1 left out, 190 of 240 guessed tokens right")
GENERATED_LINE = "generated 128 tokens in 1600 ms (80.00 tok/s)"
LOOKUP_LINE = "lookup: 41 proposals, 33 accepted (80%), 3.2 tokens/step"


class LogParsing(unittest.TestCase):
    def test_tel_reqend_key_equals(self):
        got = AB.parse_tel_reqend(TEL_EQ)
        self.assertIsNotNone(got)
        self.assertEqual(got["source"], "TEL reqend")
        self.assertEqual(got["dec_tok"], 268)
        self.assertAlmostEqual(got["tps"], 268 / 3755.3 * 1000.0, places=6)
        self.assertAlmostEqual(got["acceptance"], 0.7765, places=6)
        self.assertIsNone(got["tokens_step"])

    def test_tel_reqend_space_separated_and_steps(self):
        got = AB.parse_tel_reqend(TEL_SPACE)
        self.assertIsNotNone(got)
        self.assertEqual(got["dec_tok"], 250)
        self.assertAlmostEqual(got["tps"], 50.0, places=6)
        self.assertAlmostEqual(got["acceptance"], 0.90, places=6)
        self.assertAlmostEqual(got["tokens_step"], 2.5, places=6)

    def test_engine_serve_line(self):
        got = AB.parse_engine_line(SERVE_LINE)
        self.assertIsNotNone(got)
        self.assertEqual(got["source"], "engine line")
        self.assertEqual(got["dec_tok"], 256)
        self.assertAlmostEqual(got["tps"], 85.3, places=6)
        self.assertAlmostEqual(got["acceptance"], 190 / 240, places=6)

    def test_engine_one_shot_line(self):
        got = AB.parse_engine_line(ONCE_LINE)
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got["tps"], 85.30, places=6)
        self.assertAlmostEqual(got["acceptance"], 190 / 240, places=6)

    def test_engine_generated_line(self):
        got = AB.parse_engine_line(GENERATED_LINE)
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got["tps"], 80.0, places=6)

    def test_non_log_lines_return_none(self):
        self.assertIsNone(AB.parse_tel_reqend("hyper: loaded in 7.9 s"))
        self.assertIsNone(AB.parse_engine_line("TEL reqend id=1 dec_tok=1 dec_ms=10"))
        self.assertIsNone(AB.parse_answer("nothing here"))

    def test_answer_prefers_tel_and_attaches_lookup_step(self):
        text = "\n".join([SERVE_LINE, TEL_EQ, LOOKUP_LINE])
        got = AB.parse_answer(text)
        self.assertEqual(got["source"], "TEL reqend")
        self.assertAlmostEqual(got["tps"], 268 / 3755.3 * 1000.0, places=6)
        self.assertAlmostEqual(got["tokens_step"], 3.2, places=6)

    def test_answer_sums_two_tel_lines(self):
        first = "TEL reqend id=1 dec_tok=100 dec_ms=1000 draft_acc=0.50"
        second = "TEL reqend id=2 dec_tok=300 dec_ms=3000 draft_acc=0.90"
        got = AB.parse_answer(first + "\n" + second)
        self.assertEqual(got["dec_tok"], 400)
        self.assertAlmostEqual(got["dec_ms"], 4000.0, places=6)
        self.assertAlmostEqual(got["tps"], 100.0, places=6)

    def test_answer_falls_back_to_engine_line(self):
        got = AB.parse_answer(SERVE_LINE + "\n" + LOOKUP_LINE)
        self.assertEqual(got["source"], "engine line")
        self.assertAlmostEqual(got["tokens_step"], 3.2, places=6)


class VerdictBand(unittest.TestCase):
    def test_tie_inside_the_band(self):
        self.assertEqual(AB.verdict(100.0, 104.0, 5.0), "TIE")
        self.assertEqual(AB.verdict(100.0, 96.0, 5.0), "TIE")
        self.assertEqual(AB.verdict(100.0, 100.0, 5.0), "TIE")

    def test_win_above_the_band(self):
        self.assertEqual(AB.verdict(100.0, 106.0, 5.0), "WIN")

    def test_loss_below_the_band(self):
        self.assertEqual(AB.verdict(100.0, 94.0, 5.0), "LOSS")

    def test_pending_without_two_medians(self):
        self.assertEqual(AB.verdict(None, 100.0), "PENDING")
        self.assertEqual(AB.verdict(100.0, None), "PENDING")
        self.assertEqual(AB.verdict(0.0, 100.0), "PENDING")

    def test_band_edge_is_a_tie(self):
        self.assertEqual(AB.verdict(100.0, 105.0, 5.0), "TIE")
        self.assertEqual(AB.verdict(100.0, 95.0, 5.0), "TIE")


class StaleGuard(unittest.TestCase):
    def test_older_binary_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            source = src / "engine.cpp"
            binary = root / "hyper.exe"
            source.write_text("// newest\n", encoding="ascii")
            binary.write_bytes(b"x")
            os.utime(binary, (1000.0, 1000.0))
            os.utime(source, (2000.0, 2000.0))
            stale, why = AB.stale_binary(binary, src)
            self.assertTrue(stale)
            self.assertIn("older", why)

    def test_fresh_binary_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            source = src / "engine.cpp"
            binary = root / "hyper.exe"
            source.write_text("// old\n", encoding="ascii")
            binary.write_bytes(b"x")
            os.utime(source, (1000.0, 1000.0))
            os.utime(binary, (2000.0, 2000.0))
            stale, _why = AB.stale_binary(binary, src)
            self.assertFalse(stale)

    def test_missing_binary_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            stale, why = AB.stale_binary(Path(tmp) / "missing.exe", Path(tmp) / "src")
            self.assertTrue(stale)
            self.assertIn("does not exist", why)


class ArmOrder(unittest.TestCase):
    def test_arm_list_keeps_the_given_order(self):
        arms = AB.parse_arms(["baseline", "+mtp-guesses=5", "+window=12", "baseline"])
        self.assertEqual([name for name, _flags in arms],
                         ["baseline", "mtp-guesses=5", "window=12", "baseline"])

    def test_plus_arm_becomes_engine_flags(self):
        arms = AB.parse_arms(["+mtp-guesses=5"])
        self.assertEqual(arms[0][1], ["--mtp-guesses", "5"])

    def test_named_arm_with_flags(self):
        arms = AB.parse_arms(["no-draft --no-draft --window 8"])
        self.assertEqual(arms[0][0], "no-draft")
        self.assertEqual(arms[0][1], ["--no-draft", "--window", "8"])

    def test_empty_arm_is_refused(self):
        with self.assertRaises(ValueError):
            AB.parse_arm("  ")


class OneRunLock(unittest.TestCase):
    def test_second_run_is_refused_until_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = AB.acquire_lock(tmp)
            self.assertIsNotNone(first)
            self.assertIsNone(AB.acquire_lock(tmp))
            AB.release_lock(first)
            again = AB.acquire_lock(tmp)
            self.assertIsNotNone(again)
            AB.release_lock(again)


if __name__ == "__main__":
    unittest.main()
