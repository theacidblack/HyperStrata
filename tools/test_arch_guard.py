#!/usr/bin/env python3
"""Tests for tools/arch_guard.py.  No card, no engine, no real run."""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

import arch_guard as AG


def _bench(arch="qwen35", decode=100.0, sealed="no", history=None):
    text = AG.seed_bench(arch)
    bench = AG.parse_bench(text)
    bench["meta"]["arch"] = arch
    bench["meta"]["sealed"] = sealed
    bench["meta"]["date"] = "2026-12-04"
    bench["meta"]["binary"] = "build/hyper.exe"
    bench["meta"]["binary_mtime"] = "2026-12-04T10:00:00"
    if decode is not None:
        bench["metrics"]["decode_tps"]["pinned"] = decode
        bench["metrics"]["prefill_tps"]["pinned"] = 1000.0
    if history:
        bench["history"] = list(history)
    return bench


def _row(commit, decode, date="2026-12-04", prefill=1000.0, best="yes"):
    return {
        "date": date, "commit": commit, "binary_mtime": "2026-12-04T10:00:00",
        "decode": decode, "prefill": prefill, "tok_step": 2.0, "accept": 70.0,
        "hit": 60.0, "cause": "test", "tag": "",
        "best": best,
    }


class CompareTests(unittest.TestCase):
    def test_tolerance_edges(self):
        self.assertEqual(AG.verdict(100.0, 105.0, 5.0), "TIE")
        self.assertEqual(AG.verdict(100.0, 105.01, 5.0), "WIN")
        self.assertEqual(AG.verdict(100.0, 95.0, 5.0), "TIE")
        self.assertEqual(AG.verdict(100.0, 94.99, 5.0), "REGRESSION")
        self.assertEqual(AG.verdict(100.0, 100.0, 5.0), "TIE")

    def test_win_and_pending(self):
        self.assertEqual(AG.verdict(100.0, 130.0, 5.0), "WIN")
        self.assertEqual(AG.verdict(None, 130.0, 5.0), "PENDING")
        self.assertEqual(AG.verdict(100.0, None, 5.0), "MISSING")

    def test_compare_rows(self):
        rows = AG.compare({"decode_tps": 100.0, "prefill_tps": 1000.0},
                          {"decode_tps": 90.0, "prefill_tps": 1100.0}, 5.0)
        self.assertEqual([r[0] for r in rows], ["decode_tps", "prefill_tps"])
        self.assertEqual(rows[0][4], "REGRESSION")
        self.assertEqual(rows[1][4], "WIN")


class BenchFileTests(unittest.TestCase):
    def test_record_round_trip_through_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qwen35" / "BENCH.md"
            bench = _bench("qwen35", decode=101.5)
            bench["history"] = [_row("abc1234", 101.5)]
            text = AG.render_bench("qwen35", bench["meta"], bench["metrics"],
                                   bench["history"], bench["seal_log"])
            AG.write_bench(path, text)
            self.assertIn(b"\r\n", path.read_bytes())
            got = AG.load_bench(path)
            self.assertEqual(got["meta"]["arch"], "qwen35")
            self.assertAlmostEqual(got["metrics"]["decode_tps"]["pinned"], 101.5)
            self.assertEqual(len(got["history"]), 1)
            self.assertEqual(got["history"][0]["commit"], "abc1234")

    def test_section_order_is_stable(self):
        text = AG.seed_bench("flint")
        names = ["## Best three", "## What is pinned", "## Sealed", "## The prompt",
                 "## The config", "## The binary and date", "## The metrics table",
                 "## PENDING until measured", "## History", "## Seal log"]
        positions = [text.index(name) for name in names]
        self.assertEqual(positions, sorted(positions))

    def test_seed_metrics_are_pending(self):
        bench = AG.parse_bench(AG.seed_bench("qwen4"))
        for metric, _unit, _source in AG.METRICS:
            self.assertIsNone(bench["metrics"][metric]["pinned"])
            self.assertIn(metric, AG.seed_bench("qwen4"))
        self.assertIn("PENDING until measured", AG.seed_bench("qwen4"))


class ParseTests(unittest.TestCase):
    TEL = ("TEL reqend id=1 prefill_ms=13223.2 dec_tok=268 dec_ms=3755.3 "
           "mean_ms=14.012 cache_hit_pct=0.6108 draft_acc=0.7765")
    SERVE = ("strata serve: prompt 120 tokens = 0 reused + 120 read in 40 ms "
             "(3000.0 tok/s), 256 generated in 3000 ms (85.3 tok/s), "
             "drafts accepted 190 of 240")

    def test_tel_format(self):
        got = AG.parse_tel_reqend(self.TEL)
        self.assertEqual(got["dec_tok"], 268)
        self.assertAlmostEqual(got["dec_ms"], 3755.3)
        self.assertAlmostEqual(got["hit_rate"], 61.08, places=2)

    def test_engine_line_format(self):
        got = AG.parse_engine_line(self.SERVE)
        self.assertEqual(got["dec_tok"], 256)
        self.assertAlmostEqual(got["tps"], 85.3)
        self.assertAlmostEqual(got["prefill_tps"], 3000.0)

    def test_tel_wins_and_sums(self):
        text = self.TEL + "\nTEL reqend id=2 dec_tok=32 dec_ms=744.7\n"
        got = AG.parse_answer(text)
        self.assertEqual(got["source"], "TEL reqend")
        self.assertEqual(got["dec_tok"], 300)
        agg = AG.aggregate([got], 120)
        self.assertAlmostEqual(agg["decode_tps"], 300.0 / 4500.0 * 1000.0, places=6)

    def test_engine_fallback(self):
        got = AG.parse_answer("hyper: loaded in 7.9 s\n" + self.SERVE)
        self.assertEqual(got["source"], "engine line")
        self.assertAlmostEqual(AG.aggregate([got], 120)["decode_tps"], 85.3)


class RefusalTests(unittest.TestCase):
    def test_unknown_arch_refused(self):
        self.assertEqual(AG.main(["--arch", "not-an-arch", "--status"]), 0)
        self.assertEqual(AG.main(["--arch", "not-an-arch"]), 2)

    def test_missing_bench_refused_on_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(AG.main(["--arch", "qwen35", "--bench-dir", tmp,
                                      "--bin", "x", "--model", "y"]), 2)

    def test_stale_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            (src / "a.cpp").write_text("int a;\n")
            binary = root / "hyper.exe"
            binary.write_text("x")
            os.utime(binary, (100, 100))
            os.utime(src / "a.cpp", (200, 200))
            stale, why = AG.stale_binary(binary, src)
            self.assertTrue(stale)
            self.assertIn("older", why)
            os.utime(binary, (300, 300))
            self.assertFalse(AG.stale_binary(binary, src)[0])

    def test_second_run_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = AG.acquire_lock(tmp)
            self.assertIsNotNone(first)
            self.assertIsNone(AG.acquire_lock(tmp))
            AG.release_lock(first)
            again = AG.acquire_lock(tmp)
            self.assertIsNotNone(again)
            AG.release_lock(again)

    def test_dirty_record_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "qwen35" / "BENCH.md"
            AG.write_bench(path, AG.render_bench("qwen35", *_bench_parts()))
            binary = root / "hyper.exe"
            binary.write_text("x")
            model = root / "m.gguf"
            model.write_text("x")
            old_status = AG.git_status_hyper
            old_stale = AG.stale_binary
            AG.git_status_hyper = lambda repo: " M src/hyper/arch/qwen35/model/qwen35.cpp\n"
            AG.stale_binary = lambda b, s: (False, "fresh")
            try:
                args = AG.argparse.Namespace(
                    bin=str(binary), model=str(model), src_dir=str(root), repo=str(root),
                    prompt_file=None, tokenizer_dir=None, samples=1, lock_dir=None,
                    timeout=1.0, date="2026-12-04", cause="x", improve=False)
                with self.assertRaises(AG.Refusal) as caught:
                    AG.cmd_record(args, "qwen35", path)
                self.assertIn("qwen35.cpp", str(caught.exception))
            finally:
                AG.git_status_hyper = old_status
                AG.stale_binary = old_stale


def _bench_parts(arch="qwen35"):
    bench = _bench(arch)
    return bench["meta"], bench["metrics"], bench["history"], bench["seal_log"]


class SealTests(unittest.TestCase):
    def test_seal_then_equal_run_stays_sealed(self):
        bench = _bench("qwen35", decode=100.0)
        AG.seal_bench(bench, "2026-12-04", "owner")
        self.assertEqual(bench["meta"]["sealed"], "yes")
        self.assertIn("seal", [r["action"] for r in bench["seal_log"]])
        rows = AG.compare({"decode_tps": 100.0}, {"decode_tps": 100.0}, 5.0)
        self.assertEqual(rows[0][4], "TIE")
        self.assertEqual(bench["meta"]["sealed"], "yes")

    def test_faster_only_moves_with_improve(self):
        bench = _bench("qwen35", decode=100.0, sealed="yes")
        AG.improve_metrics(bench, {"decode_tps": 110.0, "prefill_tps": 900.0})
        self.assertAlmostEqual(bench["metrics"]["decode_tps"]["pinned"], 110.0)
        self.assertAlmostEqual(bench["metrics"]["prefill_tps"]["pinned"], 1000.0)
        AG.improve_metrics(bench, {"decode_tps": 105.0})
        self.assertAlmostEqual(bench["metrics"]["decode_tps"]["pinned"], 110.0)

    def test_seal_with_pending_metrics_refused(self):
        bench = _bench("qwen35", decode=None)
        with self.assertRaises(AG.Refusal):
            AG.seal_bench(bench, "2026-12-04", "owner")

    def test_slower_sealed_run_is_loud(self):
        rows = AG.compare({"decode_tps": 100.0}, {"decode_tps": 80.0}, 5.0)
        message = AG._sealed_message("qwen35", rows)
        self.assertIn("SEALED", message)
        self.assertIn("qwen35", message)
        self.assertIn("decode_tps", message)
        self.assertIn("80.00", message)

    def test_unseal_needs_reason_and_writes_it(self):
        bench = _bench("qwen35", sealed="yes")
        with self.assertRaises(AG.Refusal):
            AG.unseal_bench(bench, "", "2026-12-04", "owner")
        AG.unseal_bench(bench, "new card", "2026-12-04", "owner")
        self.assertEqual(bench["meta"]["sealed"], "no")
        self.assertEqual(bench["meta"]["unseal_reason"], "new card")
        self.assertEqual(bench["meta"]["unseal_by"], "owner")
        self.assertEqual(bench["seal_log"][-1]["action"], "unseal")

    def test_status_lists_all_four_from_synthetic_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for arch in AG.ARCH_REGISTRY:
                AG.write_bench(Path(tmp) / arch / "BENCH.md", AG.seed_bench(arch))
            rows = AG.status_rows(tmp)
            self.assertEqual([r["arch"] for r in rows], list(AG.ARCH_REGISTRY))
            self.assertTrue(all(not r["missing"] for r in rows))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                AG.print_status(tmp)
            for arch in AG.ARCH_REGISTRY:
                self.assertIn(arch, out.getvalue())


class RecordRuleTests(unittest.TestCase):
    def test_unsealed_record_pins_new_numbers(self):
        bench = _bench("qwen35", decode=100.0)
        self.assertTrue(AG.apply_record(bench, {"decode_tps": 90.0}, False))
        self.assertAlmostEqual(bench["metrics"]["decode_tps"]["pinned"], 90.0)

    def test_sealed_equal_record_does_not_move_pin(self):
        bench = _bench("qwen35", decode=100.0, sealed="yes")
        self.assertTrue(AG.apply_record(bench, {"decode_tps": 100.0}, False))
        self.assertAlmostEqual(bench["metrics"]["decode_tps"]["pinned"], 100.0)

    def test_sealed_faster_record_without_improve_keeps_pin(self):
        bench = _bench("qwen35", decode=100.0, sealed="yes")
        self.assertTrue(AG.apply_record(bench, {"decode_tps": 110.0}, False))
        self.assertAlmostEqual(bench["metrics"]["decode_tps"]["pinned"], 100.0)

    def test_sealed_faster_improve_moves_pin(self):
        bench = _bench("qwen35", decode=100.0, sealed="yes")
        self.assertTrue(AG.apply_record(bench, {"decode_tps": 110.0}, True))
        self.assertAlmostEqual(bench["metrics"]["decode_tps"]["pinned"], 110.0)

    def test_sealed_slower_improve_refused(self):
        bench = _bench("qwen35", decode=100.0, sealed="yes")
        with self.assertRaises(AG.Refusal):
            AG.apply_record(bench, {"decode_tps": 90.0}, True)

    def test_sealed_slower_record_kept_but_excluded(self):
        bench = _bench("qwen35", decode=100.0, sealed="yes")
        self.assertFalse(AG.apply_record(bench, {"decode_tps": 90.0}, False))
        row = AG.record_row("qwen35", "aaa1111", "2026-12-04", "now",
                            {"decode_tps": 90.0}, "slower", prompt="rts-v1", config="ctx=1")
        row["best"] = "no"
        AG.append_history(bench["history"], row)
        self.assertEqual(len(bench["history"]), 1)
        self.assertNotIn("aaa1111", [r["commit"] for r in AG.best_three(bench["history"], "qwen35")])

    def test_history_is_append_only(self):
        bench = _bench("qwen35")
        for i, decode in enumerate((100.0, 90.0, 110.0)):
            AG.append_history(bench["history"], AG.record_row(
                "qwen35", "c%d" % i, "2026-12-04", "now", {"decode_tps": decode}, "x",
                prompt="rts-v1", config="ctx=1"))
        self.assertEqual([r["decode"] for r in bench["history"]], [100.0, 90.0, 110.0])
        text = AG.render_bench("qwen35", bench["meta"], bench["metrics"],
                               bench["history"], bench["seal_log"])
        history = text.split("## History", 1)[1]
        self.assertEqual(history.count("| c0 |"), 1)
        self.assertEqual(history.count("| c1 |"), 1)
        self.assertEqual(history.count("| c2 |"), 1)

    def test_history_row_stores_prompt_and_config(self):
        row = AG.record_row("qwen35", "abc1234", "2026-12-04", "now",
                            {"decode_tps": 100.0}, "cause", prompt="rts-v1", config="ctx=131072")
        self.assertEqual(row["prompt"], "rts-v1")
        self.assertEqual(row["config"], "ctx=131072")


class BestTests(unittest.TestCase):
    def test_best_three_recomputes_and_keeps_history(self):
        history = [_row("aaa1111", 100), _row("bbb2222", 120),
                   _row("ccc3333", 110), _row("ddd4444", 90)]
        best = AG.best_three(history, "qwen35")
        self.assertEqual([r["commit"] for r in best], ["bbb2222", "ccc3333", "aaa1111"])
        history.append(_row("eee5555", 130))
        best = AG.best_three(history, "qwen35")
        self.assertEqual([r["commit"] for r in best], ["eee5555", "bbb2222", "ccc3333"])
        self.assertEqual(len(history), 5)

    def test_excluded_slower_run_never_enters(self):
        history = [_row("aaa1111", 100), _row("bbb2222", 140, best="no")]
        best = AG.best_three(history, "qwen35")
        self.assertEqual([r["commit"] for r in best], ["aaa1111"])

    def test_best_rows_name_their_tags(self):
        history = [_row("ba21bb8", 100, date="2026-12-04")]
        best = AG.best_three(history, "qwen4")
        self.assertEqual(best[0]["tag"], "perf/qwen4/ba21bb8-20261204")
        bench = _bench("qwen4", history=history)
        text = AG.render_bench("qwen4", bench["meta"], bench["metrics"],
                               bench["history"], bench["seal_log"])
        self.assertIn("perf/qwen4/ba21bb8-20261204", text)

    def test_tag_name_and_commands_are_exact(self):
        self.assertEqual(AG.tag_name("qwen4", "ba21bb8dead", "2026-12-04"),
                         "perf/qwen4/ba21bb8-20261204")
        cmds = AG.tag_commands("qwen4", "ba21bb8dead", "2026-12-04", 5.4, 123.4)
        self.assertEqual(
            cmds[0],
            'git tag -a perf/qwen4/ba21bb8-20261204 ba21bb8dead '
            '-m "qwen4 decode 5.40 t/s, prefill 123.40 t/s, tests PASS"')
        pointers = AG.pointer_commands("qwen4", [{"commit": "ba21bb8"},
                                                {"commit": "aaa1111"},
                                                {"commit": "bbb2222"}])
        self.assertEqual(pointers[0], "git tag -f perf/qwen4/best1 ba21bb8")
        self.assertEqual(pointers[2], "git tag -f perf/qwen4/best3 bbb2222")

    def test_best_prints_checkout_and_rebuild_and_warns_missing(self):
        bench = _bench("qwen4", history=[_row("ba21bb8", 100, date="2026-12-04")])
        old_tags, old_exists = AG.repo_tags, AG.tag_exists
        AG.repo_tags = lambda repo: set()
        AG.tag_exists = lambda repo, tag: False
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                AG.print_best("qwen4", bench, ".")
            text = out.getvalue()
            self.assertIn("git checkout perf/qwen4/ba21bb8-20261204", text)
            self.assertIn("cmake --build build-hyper", text)
            self.assertIn("WARNING: tag perf/qwen4/ba21bb8-20261204 is missing", text)
        finally:
            AG.repo_tags, AG.tag_exists = old_tags, old_exists

    def test_best_has_no_tag_warning_when_present(self):
        bench = _bench("qwen4", history=[_row("ba21bb8", 100, date="2026-12-04")])
        old_tags, old_exists = AG.repo_tags, AG.tag_exists
        AG.repo_tags = lambda repo: {"perf/qwen4/ba21bb8-20261204"}
        AG.tag_exists = lambda repo, tag: True
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                AG.print_best("qwen4", bench, ".")
            self.assertNotIn("WARNING", out.getvalue())
        finally:
            AG.repo_tags, AG.tag_exists = old_tags, old_exists

    def test_tool_runs_only_read_only_git(self):
        bench = _bench("qwen4", history=[_row("ba21bb8", 100)])
        calls = []
        old = AG._git
        AG._git = lambda args, repo, timeout=15: calls.append(list(args)) or (
            "perf/qwen4/ba21bb8-20261204\n" if args[:2] == ["tag", "--list"] else "ok\n")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                AG.print_best("qwen4", bench, ".")
        finally:
            AG._git = old
        self.assertTrue(calls)
        for args in calls:
            self.assertTrue(args[0] in ("tag", "rev-parse"), args)
            self.assertNotIn("-a", args)
            self.assertNotIn("-f", args)
            self.assertNotIn("commit", args)


class DirtyTests(unittest.TestCase):
    STATUS = (" M src/hyper/arch/qwen35/model/qwen35.cpp\n"
              "?? src/hyper/arch/qwen4/model/qwen4.cpp\n"
              " M src/hyper/kernels.cu\n"
              " M src/hyper/arch/qwen35/AGENTS.md\n"
              " M serve/server.py\n")

    def test_arch_gets_own_and_shared_not_other_arch(self):
        got = AG.dirty_for_arch(self.STATUS, "qwen35")
        self.assertIn("src/hyper/arch/qwen35/model/qwen35.cpp", got)
        self.assertIn("src/hyper/kernels.cu", got)
        self.assertNotIn("src/hyper/arch/qwen4/model/qwen4.cpp", got)
        self.assertNotIn("serve/server.py", got)
        self.assertNotIn("src/hyper/arch/qwen35/AGENTS.md", got)

    def test_clean_status(self):
        self.assertEqual(AG.dirty_for_arch("", "qwen4"), [])


class SharedChangedTests(unittest.TestCase):
    CMAKE = """
    add_executable(hyper src/hyper/shell/main.cpp src/hyper/arch/qwen35/runtime/engine.cpp
                            src/hyper/arch/qwen35/model/qwen35.cpp src/hyper/arch/flint/model/flint.cpp
                            src/hyper/arch/inkling2/model/inkling2.cpp src/hyper/arch/inkling2/model/inkling2.cu
                            src/hyper/arch/qwen4/model/qwen4.cpp src/hyper/arch/qwen4/attention/qwen4_qsa.cu
                            src/hyper/kernels.cu src/core/conversation.cpp)
    add_executable(other src/other/ignored.cpp)
    """

    def test_source_list_parser(self):
        sources = AG.parse_hyper_sources(self.CMAKE)
        self.assertIn("src/hyper/arch/qwen35/runtime/engine.cpp", sources)
        self.assertIn("src/hyper/arch/qwen4/attention/qwen4_qsa.cu", sources)
        self.assertNotIn("src/other/ignored.cpp", sources)

    def test_shared_file_marks_all_four(self):
        sources = AG.parse_hyper_sources(self.CMAKE)
        need, unknown = AG.map_shared_changes(["src/hyper/kernels.cu"], sources)
        self.assertEqual(unknown, [])
        for arch in AG.ARCH_REGISTRY:
            self.assertIn("src/hyper/kernels.cu", need[arch])

    def test_arch_file_marks_one(self):
        sources = AG.parse_hyper_sources(self.CMAKE)
        need, _unknown = AG.map_shared_changes(["src/hyper/arch/qwen4/attention/qwen4_qsa.cu"], sources)
        self.assertIn("src/hyper/arch/qwen4/attention/qwen4_qsa.cu", need["qwen4"])
        self.assertEqual(need["qwen35"], [])
        self.assertEqual(need["flint"], [])
        self.assertEqual(need["inkling2"], [])

    def test_unknown_file_is_reported(self):
        sources = AG.parse_hyper_sources(self.CMAKE)
        need, unknown = AG.map_shared_changes(["src/hyper/not_in_build.cpp"], sources)
        self.assertEqual(unknown, ["src/hyper/not_in_build.cpp"])
        self.assertTrue(all(not files for files in need.values()))

    def test_no_source_list_says_unavailable(self):
        self.assertEqual(AG.parse_hyper_sources("project(x)\n"), [])
        with tempfile.TemporaryDirectory() as tmp:
            args = AG.argparse.Namespace(shared_changed=["a.cpp"], cmake=str(Path(tmp) / "none.txt"))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = AG.cmd_shared(args)
            self.assertEqual(code, 2)
            self.assertIn("unavailable", out.getvalue())


if __name__ == "__main__":
    unittest.main()
