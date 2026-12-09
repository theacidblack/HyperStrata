"""Tests for tools/qwen4_ab.py: parsing, statistics, verdicts, refusals, dry-run.

No card, no model, no server: a fake command runner is injected, so no
subprocess is ever started.

    python dev/tests/core/qwen4_ab_test.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import qwen4_ab as AB  # noqa: E402

TEL_LINE = ("TEL reqend id=1 prefill_ms=13223.2 dec_tok=268 dec_ms=3755.3 "
            "mean_ms=14.012 max_ms=-1 cache_hit_pct=0.6108 swap_bytes=-1 draft_acc=0.7765")
ENGINE_LINE = ("hyper serve: prompt 53750 tokens = 53244 reused + 506 read in 6025 ms "
               "(84.0 tok/s), 136 generated in 4689 ms (29.0 tok/s), drafts accepted 49 of 88")


def engine_line(gen, gen_ms, read=1000, read_ms=1000, reused=0):
    prompt = reused + read
    return ("hyper serve: prompt %d tokens = %d reused + %d read in %.1f ms "
            "(%.1f tok/s), %d generated in %.1f ms (%.1f tok/s)"
            % (prompt, reused, read, read_ms, read / read_ms * 1000.0,
               gen, gen_ms, gen / gen_ms * 1000.0))


def tel_line(dec_tok, dec_ms, prefill_ms=100.0):
    return "TEL reqend id=1 prefill_ms=%.1f dec_tok=%d dec_ms=%.1f" % (
        prefill_ms, dec_tok, dec_ms)


class FakeRunner:
    """A command runner that starts nothing and returns scripted log text."""

    def __init__(self, timings=None, healthy=True, already=False, post_ok=True):
        self.timings = list(timings or [])
        self.healthy = healthy
        self.already = already
        self.post_ok = post_ok
        self.index = 0
        self.started = []
        self.stopped = []
        self.active = 0
        self.max_active = 0

    def health_ok(self, port):
        return self.already

    def start(self, command, env, cwd, server_log):
        self.started.append((list(command), dict(env), str(cwd)))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        return {"handle": len(self.started)}

    def wait_healthy(self, port, timeout):
        return self.healthy

    def post_prompt(self, port, prompt, max_new, timeout):
        return self.post_ok

    def wait_log(self, log_path, offset, timeout):
        text = self.timings[self.index] if self.index < len(self.timings) else ""
        self.index += 1
        return text, offset + len(text)

    def stop(self, handle):
        self.active -= 1
        self.stopped.append(handle)


class NoCallRunner(FakeRunner):
    """A runner that fails the test if any method is used (for --dry-run)."""

    def _no(self, *args, **kwargs):
        raise AssertionError("the runner must not be used on --dry-run")

    health_ok = _no
    start = _no
    wait_healthy = _no
    post_prompt = _no
    wait_log = _no
    stop = _no


def write_preset(directory):
    path = Path(directory) / "preset.json"
    path.write_text(json.dumps({"exe": "hyper.exe", "args": ["--max-context", "131072"],
                                "env": {"HYPER_GDN_MMA": "x"}}), encoding="utf-8")
    return path


def write_prompt(directory):
    path = Path(directory) / "prompt.md"
    path.write_text("a fixed prompt\n", encoding="utf-8")
    return path


class LogParsing(unittest.TestCase):
    def test_tel_reqend_decode(self):
        got = AB.parse_tel_reqend(TEL_LINE)
        self.assertIsNotNone(got)
        self.assertEqual(got["source"], "TEL reqend")
        self.assertEqual(got["dec_tok"], 268)
        self.assertAlmostEqual(got["dec_ms"], 3755.3, places=6)

    def test_tel_reqend_rejects_a_line_without_decode(self):
        self.assertIsNone(AB.parse_tel_reqend("TEL reqend id=1 prefill_ms=10.0"))

    def test_engine_line_reads_prefill_and_decode(self):
        got = AB.parse_engine_line(ENGINE_LINE)
        self.assertIsNotNone(got)
        self.assertEqual(got["read_tok"], 506)
        self.assertAlmostEqual(got["read_ms"], 6025.0, places=6)
        self.assertEqual(got["gen_tok"], 136)
        self.assertAlmostEqual(got["prefill_tps"], 506 / 6025 * 1000.0, places=6)
        self.assertAlmostEqual(got["decode_tps"], 136 / 4689 * 1000.0, places=6)

    def test_a_line_that_is_not_timing_returns_none(self):
        self.assertIsNone(AB.parse_engine_line("hyper: loaded in 7.9 s"))
        self.assertIsNone(AB.sample_from_log("nothing here"))

    def test_sample_prefers_tel_for_decode_and_engine_line_for_prefill(self):
        text = TEL_LINE + "\n" + ENGINE_LINE
        got = AB.sample_from_log(text)
        self.assertEqual(got["source"], "TEL reqend")
        self.assertEqual(got["dec_tok"], 268)
        self.assertEqual(got["prefill_tok"], 506)
        self.assertAlmostEqual(got["prefill_ms"], 6025.0, places=6)

    def test_two_tel_lines_are_summed(self):
        text = tel_line(100, 1000.0) + "\n" + tel_line(300, 3000.0)
        got = AB.sample_from_log(text)
        self.assertEqual(got["dec_tok"], 400)
        self.assertAlmostEqual(got["dec_ms"], 4000.0, places=6)

    def test_engine_line_is_the_decode_fallback(self):
        got = AB.sample_from_log(engine_line(80, 1000))
        self.assertEqual(got["source"], "engine line")
        self.assertEqual(got["dec_tok"], 80)
        self.assertAlmostEqual(got["dec_ms"], 1000.0, places=6)


class Statistics(unittest.TestCase):
    def test_percentile_on_a_known_list(self):
        values = [10, 20, 30, 40, 50]
        self.assertAlmostEqual(AB.percentile(values, 10), 14.0, places=6)
        self.assertAlmostEqual(AB.percentile(values, 50), 30.0, places=6)
        self.assertAlmostEqual(AB.percentile(values, 90), 46.0, places=6)

    def test_percentile_of_one_value_and_of_none(self):
        self.assertAlmostEqual(AB.percentile([7], 90), 7.0, places=6)
        self.assertIsNone(AB.percentile([], 50))

    def test_summarize_uses_medians_p10_p90(self):
        samples = [
            {"dec_tok": 100, "dec_ms": 1000.0, "prefill_tok": 1000, "prefill_ms": 1000.0},
            {"dec_tok": 120, "dec_ms": 1000.0, "prefill_tok": 2000, "prefill_ms": 1000.0},
            {"dec_tok": 140, "dec_ms": 1000.0, "prefill_tok": 3000, "prefill_ms": 1000.0},
        ]
        summary = AB.summarize(samples)
        self.assertEqual(summary["decode"]["n"], 3)
        self.assertAlmostEqual(summary["decode"]["median"], 120.0, places=6)
        self.assertAlmostEqual(summary["decode"]["p10"], 104.0, places=6)
        self.assertAlmostEqual(summary["decode"]["p90"], 136.0, places=6)
        self.assertAlmostEqual(summary["prefill"]["median"], 2000.0, places=6)


class VerdictBoundaries(unittest.TestCase):
    def test_better_above_the_band(self):
        self.assertEqual(AB.verdict(100.0, 106.0), "better")

    def test_worse_below_the_band(self):
        self.assertEqual(AB.verdict(100.0, 94.0), "worse")

    def test_same_inside_the_band(self):
        self.assertEqual(AB.verdict(100.0, 100.0), "same")
        self.assertEqual(AB.verdict(100.0, 104.0), "same")
        self.assertEqual(AB.verdict(100.0, 96.0), "same")

    def test_the_edge_itself_is_same(self):
        self.assertEqual(AB.verdict(100.0, 105.0), "same")
        self.assertEqual(AB.verdict(100.0, 95.0), "same")

    def test_missing_medians_stay_pending(self):
        self.assertEqual(AB.verdict(None, 100.0), "PENDING")
        self.assertEqual(AB.verdict(100.0, None), "PENDING")
        self.assertEqual(AB.verdict(0.0, 100.0), "PENDING")


class ArmParsing(unittest.TestCase):
    def test_name_value(self):
        self.assertEqual(AB.parse_arm("HYPER_GDN_MMA=1"), ("HYPER_GDN_MMA", "1"))

    def test_an_empty_value_is_allowed(self):
        self.assertEqual(AB.parse_arm("HYPER_X="), ("HYPER_X", ""))

    def test_no_equals_is_refused_by_name(self):
        with self.assertRaises(AB.Refusal) as caught:
            AB.parse_arm("nasty")
        self.assertIn("unknown arm", str(caught.exception))
        self.assertIn("nasty", str(caught.exception))

    def test_an_invalid_variable_name_is_refused(self):
        with self.assertRaises(AB.Refusal):
            AB.parse_arm("1BAD=2")
        with self.assertRaises(AB.Refusal):
            AB.parse_arm("BAD-NAME=2")


class Refusals(unittest.TestCase):
    def test_missing_preset_is_named(self):
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.json"
            with contextlib.redirect_stderr(stderr):
                code = AB.main(["--preset", str(missing), "--arm", "A=1",
                                "--out", tmp], runner=FakeRunner())
        self.assertEqual(code, 2)
        self.assertIn("does not exist", stderr.getvalue())
        self.assertIn("nope.json", stderr.getvalue())

    def test_unknown_arm_is_named(self):
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            preset = write_preset(tmp)
            with contextlib.redirect_stderr(stderr):
                code = AB.main(["--preset", str(preset), "--arm", "nasty",
                                "--out", tmp], runner=FakeRunner())
        self.assertEqual(code, 2)
        self.assertIn("unknown arm", stderr.getvalue())

    def test_port_already_answering_is_refused(self):
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            preset = write_preset(tmp)
            prompt = write_prompt(tmp)
            with contextlib.redirect_stderr(stderr):
                code = AB.main(["--preset", str(preset), "--arm", "A=1",
                                "--prompt", str(prompt), "--out", tmp],
                               runner=FakeRunner(already=True))
        self.assertEqual(code, 2)
        self.assertIn("already answering", stderr.getvalue())

    def test_a_run_without_a_timing_line_is_refused_and_stopped(self):
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            preset = write_preset(tmp)
            prompt = write_prompt(tmp)
            runner = FakeRunner(timings=["no timing here"])
            with contextlib.redirect_stderr(stderr):
                code = AB.main(["--preset", str(preset), "--arm", "A=1",
                                "--prompt", str(prompt), "--out", tmp,
                                "--runs", "1"], runner=runner)
        self.assertEqual(code, 2)
        self.assertIn("no timing line", stderr.getvalue())
        self.assertEqual(len(runner.stopped), 1)
        self.assertEqual(runner.active, 0)


class DryRun(unittest.TestCase):
    def test_dry_run_prints_commands_and_starts_nothing(self):
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            preset = write_preset(tmp)
            runner = NoCallRunner()
            with contextlib.redirect_stdout(stdout):
                code = AB.main(["--preset", str(preset),
                                "--arm", "HYPER_GDN_MMA=0",
                                "--arm", "HYPER_GDN_MMA=1",
                                "--out", tmp, "--dry-run"], runner=runner)
        self.assertEqual(code, 0)
        text = stdout.getvalue()
        self.assertIn("--engine hyper", text)
        self.assertIn("--config", text)
        self.assertIn("HYPER_GDN_MMA=0", text)
        self.assertIn("HYPER_GDN_MMA=1", text)
        self.assertIn("control", text)

    def test_dry_run_writes_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            preset = write_preset(tmp)
            out = Path(tmp) / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                AB.main(["--preset", str(preset), "--arm", "A=1",
                         "--out", str(out), "--dry-run"], runner=NoCallRunner())
            self.assertFalse(out.exists())


class FullRunWithFakeRunner(unittest.TestCase):
    def test_better_verdict_one_server_at_a_time_and_preset_untouched(self):
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            preset = write_preset(tmp)
            before = preset.read_bytes()
            prompt = write_prompt(tmp)
            timings = [engine_line(100, 1000) for _ in range(3)]
            timings += [engine_line(110, 1000) for _ in range(3)]
            runner = FakeRunner(timings=timings)
            with contextlib.redirect_stdout(stdout):
                code = AB.main(["--preset", str(preset),
                                "--arm", "HYPER_GDN_MMA=0",
                                "--arm", "HYPER_GDN_MMA=1",
                                "--prompt", str(prompt), "--out", tmp,
                                "--runs", "3"], runner=runner)
            self.assertEqual(code, 0)
            self.assertEqual(preset.read_bytes(), before)
            self.assertEqual(len(runner.started), 2)
            self.assertEqual(len(runner.stopped), 2)
            self.assertEqual(runner.max_active, 1)
            first_env = runner.started[0][1]
            second_env = runner.started[1][1]
            self.assertEqual(first_env["HYPER_GDN_MMA"], "0")
            self.assertEqual(second_env["HYPER_GDN_MMA"], "1")
            self.assertEqual(first_env["HYPER_SPEC_FIXED"], "1")
            self.assertEqual(first_env["HYPER_FREEZE_EXPERTS"], "1")
            report = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["arms"]), 2)
            self.assertEqual(report["arms"][0]["verdict"], "control")
            self.assertEqual(report["arms"][1]["verdict"], "better")
            self.assertIn("better", (Path(tmp) / "report.txt").read_text(encoding="utf-8"))
            derived = json.loads((Path(tmp) / "arm_00.config.json").read_text(encoding="utf-8"))
            self.assertEqual(derived["env"]["HYPER_GDN_MMA"], "0")
            self.assertTrue(derived["log"].endswith("arm_00.engine.log"))

    def test_same_verdict_inside_the_band(self):
        with tempfile.TemporaryDirectory() as tmp:
            preset = write_preset(tmp)
            prompt = write_prompt(tmp)
            timings = [engine_line(100, 1000), engine_line(104, 1000)]
            runner = FakeRunner(timings=timings)
            with contextlib.redirect_stdout(io.StringIO()):
                code = AB.main(["--preset", str(preset),
                                "--arm", "A=0", "--arm", "A=1",
                                "--prompt", str(prompt), "--out", tmp,
                                "--runs", "1"], runner=runner)
            self.assertEqual(code, 0)
            report = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["arms"][1]["verdict"], "same")


if __name__ == "__main__":
    unittest.main()
