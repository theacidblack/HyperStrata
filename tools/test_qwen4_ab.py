"""Tests for tools/qwen4_ab_bin.py (the direct-binary A/B; the server/preset harness is tools/qwen4_ab.py): recorded log strings, no card, no model, no engine.

    python -m unittest tools.test_qwen4_ab
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import qwen4_ab_bin as AB  # noqa: E402

TEL_EQ = ("TEL reqend id=1 prefill_ms=13223.2 dec_tok=268 dec_ms=3755.3 mean_ms=14.012 "
          "max_ms=-1 cache_hit_pct=0.6108 swap_bytes=-1 draft_acc=0.7765")
TEL_SPACE = ("TEL reqend id 7 dec_tok 250 dec_ms 5000 mean_ms 20.0 draft_acc 0.90 steps 100")
SERVE_LINE = ("hyper serve: prompt 14000 tokens = 0 reused + 14000 read in 9000 ms (1555.6 tok/s), "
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


FAKE_ENGINE = '''import os
log = os.environ.get("FAKE_ENV_LOG")
if log:
    with open(log, "a", encoding="ascii") as handle:
        handle.write("%s %s\\n" % (os.environ.get("HYPER_SPEC_FIXED", "<unset>"),
                                   os.environ.get("HYPER_FREEZE_EXPERTS", "<unset>")))
print("TEL reqend id=1 dec_tok=250 dec_ms=1000 draft_acc=0.9 steps=100")
print("lookup: 41 proposals, 33 accepted (80%), 3.3 tokens/step")
'''


def _arm_args():
    return types.SimpleNamespace(samples=1, context=131072, seed=1, max_new=8, timeout=60)


class FrozenPair(unittest.TestCase):
    def test_both_variables_are_set_on_every_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "env.txt"
            engine = root / "fake_engine.py"
            engine.write_text(FAKE_ENGINE, encoding="ascii")
            os.environ["FAKE_ENV_LOG"] = str(log)
            try:
                env = AB.frozen_env()
                for arm in (("base", []), ("plus", ["--no-draft"])):
                    samples = AB.run_arm(engine, "model.gguf", [1, 2], arm, _arm_args(),
                                         env=env)
                    self.assertIsNotNone(samples[0])
            finally:
                del os.environ["FAKE_ENV_LOG"]
            lines = log.read_text(encoding="ascii").splitlines()
            self.assertEqual(lines, ["1 1", "1 1"])

    def test_a_caller_value_other_than_one_is_refused_by_name(self):
        with self.assertRaises(ValueError) as caught:
            AB.frozen_env({"HYPER_SPEC_FIXED": "0"})
        self.assertIn("HYPER_SPEC_FIXED", str(caught.exception))
        self.assertIn("'0'", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            AB.frozen_env({"HYPER_FREEZE_EXPERTS": "true"})
        self.assertIn("HYPER_FREEZE_EXPERTS", str(caught.exception))
        self.assertIn("'true'", str(caught.exception))

    def test_main_refuses_a_wrong_pair_before_any_run(self):
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, {"HYPER_SPEC_FIXED": "0"}, clear=False):
            with contextlib.redirect_stderr(stderr):
                code = AB.main(["--bin", "missing.exe", "--model", "m.gguf",
                                "--arm", "base"])
        self.assertEqual(code, 2)
        self.assertIn("HYPER_SPEC_FIXED", stderr.getvalue())
        self.assertIn("'0'", stderr.getvalue())


class LiveExperts(unittest.TestCase):
    """--live-experts clears both freeze variables; the default still forces both to "1"."""

    def test_default_env_forces_both_freeze_switches(self):
        env = AB.frozen_env({})
        self.assertEqual(env["HYPER_SPEC_FIXED"], "1")
        self.assertEqual(env["HYPER_FREEZE_EXPERTS"], "1")
        self.assertEqual(AB._frozen_label(env), "yes")

    def test_live_env_clears_both_even_when_the_caller_set_them(self):
        env = AB.frozen_env({"HYPER_SPEC_FIXED": "1", "HYPER_FREEZE_EXPERTS": "1"}, live=True)
        self.assertNotIn("HYPER_SPEC_FIXED", env)
        self.assertNotIn("HYPER_FREEZE_EXPERTS", env)
        self.assertNotEqual(AB._frozen_label(env), "yes")

    def test_live_env_is_what_the_arm_process_sees(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "env.txt"
            engine = root / "fake_engine.py"
            engine.write_text(FAKE_ENGINE, encoding="ascii")
            os.environ["FAKE_ENV_LOG"] = str(log)
            try:
                env = AB.frozen_env(dict(os.environ), live=True)
                samples = AB.run_arm(engine, "model.gguf", [1, 2], ("live", []), _arm_args(),
                                     env=env)
                self.assertIsNotNone(samples[0])
            finally:
                del os.environ["FAKE_ENV_LOG"]
            self.assertEqual(log.read_text(encoding="ascii").splitlines(), ["<unset> <unset>"])

    def test_live_header_says_the_cache_moves(self):
        summary = AB.summarize([AB.parse_answer(TEL_EQ)])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            AB.report([("base", summary, "BASE")], info=AB.binary_info(__file__),
                      env=AB.frozen_env({}, live=True), live=True)
        text = out.getvalue()
        self.assertIn("LIVE (--live-experts)", text)
        self.assertIn("moves during the run", text)
        self.assertIn("engine clock only", text)
        self.assertNotIn("HYPER_FREEZE_EXPERTS=1", text)

    def test_main_passes_the_switch_to_the_env_and_defaults_off(self):
        for argv, expected in (([], False), (["--live-experts"], True)):
            with mock.patch.object(AB, "frozen_env", return_value={}) as env_fn, \
                    mock.patch.object(AB, "stale_binary", return_value=(True, "stale")):
                code = AB.main(["--bin", "missing.exe", "--model", "m.gguf",
                                "--arm", "base"] + argv)
            self.assertEqual(code, 2)
            env_fn.assert_called_once_with(live=expected)


class ParsedEngineFields(unittest.TestCase):
    def test_lookup_counts_and_tokens_step_are_attached(self):
        got = AB.parse_answer(TEL_EQ.replace("draft_acc=0.7765", "") + "\n" + LOOKUP_LINE)
        self.assertEqual(got["accepted"], 33)
        self.assertEqual(got["offered"], 41)
        self.assertAlmostEqual(got["accept_pct"], 80.0, places=6)
        self.assertAlmostEqual(got["tokens_step"], 3.2, places=6)
        self.assertAlmostEqual(got["accepted_per_round"], 3.2, places=6)

    def test_expert_hit_rate_is_read_when_printed(self):
        got = AB.parse_engine_line(ONCE_LINE)
        self.assertAlmostEqual(got["hit_rate"], 91.0, places=6)
        self.assertEqual(got["accepted"], 190)
        self.assertEqual(got["offered"], 240)

    def test_missing_tokens_step_stays_pending(self):
        got = AB.parse_answer("TEL reqend id=1 dec_tok=250 dec_ms=1000 draft_acc=0.9")
        self.assertIsNone(got["tokens_step"])
        summary = AB.summarize([got])
        self.assertIsNone(summary["tokens_step"])
        self.assertEqual(AB._fmt(summary["tokens_step"]), "PENDING")


class BuildIdentity(unittest.TestCase):
    def test_header_carries_the_hash_and_mtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "hyper.exe"
            binary.write_bytes(b"fake engine bytes")
            os.utime(binary, (2000.0, 2000.0))
            info = AB.binary_info(binary)
            self.assertEqual(info["sha256"], hashlib.sha256(b"fake engine bytes").hexdigest())
            header = AB.header_text(info, AB.frozen_env({}))
            self.assertIn(info["sha256"], header)
            self.assertIn("mtime", header)
            self.assertIn(info["mtime_text"], header)
            self.assertIn("HYPER_SPEC_FIXED=1", header)
            self.assertIn("HYPER_FREEZE_EXPERTS=1", header)

    def test_stale_binary_names_the_newer_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src" / "hyper" / "arch" / "qwen4"
            src.mkdir(parents=True)
            newest = src / "qwen4_new.cu"
            newest.write_text("// newer\n", encoding="ascii")
            binary = root / "hyper.exe"
            binary.write_bytes(b"x")
            os.utime(binary, (1000.0, 1000.0))
            os.utime(newest, (3000.0, 3000.0))
            stale, why = AB.stale_binary(binary, root / "src" / "hyper")
            self.assertTrue(stale)
            self.assertIn("qwen4_new.cu", why)

    def test_report_shows_the_frozen_pair(self):
        summary = AB.summarize([AB.parse_answer(TEL_EQ)])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            AB.report([("base", summary, "BASE")], info=AB.binary_info(__file__),
                      env=AB.frozen_env({}))
        text = out.getvalue()
        self.assertIn("frozen", text)
        self.assertIn("yes", text)


if __name__ == "__main__":
    unittest.main()
