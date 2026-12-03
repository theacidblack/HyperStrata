"""serve/test_console.py - the live lines, the turn summary, and the unified log wrapper."""

import collections
import contextlib
import io
import os
import re
import threading
import time
import types
import unittest

from serve.console import (Console, UnifiedOut, format_external, note_line, phase_line,
                           read_line, request_line, status_line, summary_rows)
from serve.server import Service, tick_seconds


def strip(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


class Unified(unittest.TestCase):
    def test_a_long_line_wraps_under_the_width(self):
        out = UnifiedOut(io.StringIO())
        os.environ["COLUMNS"] = "80"
        try:
            out.write("[hyper] " + "word " * 60 + "\n")
        finally:
            os.environ.pop("COLUMNS", None)
        text = strip(out.raw.getvalue())
        self.assertTrue(text.startswith("  "))
        self.assertTrue(all(len(line) <= 80 for line in text.splitlines()))
        self.assertGreater(len(text.splitlines()), 1)
        # continuation lines line up under the message, not under the tag
        self.assertTrue(text.splitlines()[1].startswith(" " * 8))

    def test_the_tag_comes_from_the_message(self):
        for line, tag in (("[hyper] server ready on http://x", "ready"),
                          ("[hyper] load: weights mapped in 3 s", "load"),
                          ("[hyper] the warm start failed", "err"),
                          ("[hyper] an option was ignored", "warn"),
                          ("[hyper] the model is now Qwen", "info")):
            self.assertIn(f"  {tag}", strip(format_external(line)), line)

    def test_a_machine_prefix_never_reaches_the_raw_stream(self):
        out = UnifiedOut(io.StringIO())
        out.write("[hyper] done: 10 tokens\n")
        self.assertNotIn("[hyper]", strip(out.raw.getvalue()))

    def test_partial_writes_join_before_formatting(self):
        out = UnifiedOut(io.StringIO())
        out.write("[hyper] the model ")
        out.write("is now Qwen\n")
        self.assertIn("the model is now Qwen", strip(out.raw.getvalue()))
        self.assertEqual(strip(out.raw.getvalue()).count("Qwen"), 1)

    def test_already_formatted_lines_pass_through(self):
        line = "\x1b[36mreq  \x1b[0m  40 fresh"
        self.assertEqual(format_external(line), line)
        self.assertEqual(format_external("Traceback (most recent call last):"),
                         "Traceback (most recent call last):")

    def test_ready_does_not_repeat_its_own_word(self):
        s = strip(format_external("ready: http://127.0.0.1:8080/v1"))
        self.assertNotIn("ready: ready", s)
        self.assertIn("http://127.0.0.1:8080/v1", s)

    def test_an_answer_cut_short_is_a_warning(self):
        s = strip(format_external("[hyper] the reply reached max tokens while still thinking"))
        self.assertTrue(s.lstrip().startswith("warn"), s)


class LineShape(unittest.TestCase):
    def test_the_two_owner_lines_are_exact(self):
        self.assertEqual(read_line(2000, 20000, 2000, 1, False),
                         "[hyper] prefill  2,000t/s    1s    2,000/20,000")
        self.assertEqual(phase_line("writing", 170, 0, 170, 2, False),
                         "[hyper] decode   170t/s      2s      170")

    def test_a_live_row_shows_how_far_it_has_read_or_written(self):
        self.assertEqual(read_line(5698, 24567, 1212, 3, False),
                         "[hyper] prefill  1,212t/s    3s    5,698/24,567")
        self.assertEqual(phase_line("writing", 7689, 10000, 170, 12, False),
                         "[hyper] decode   170t/s     12s    7,689/10,000")

    def test_the_count_keeps_its_columns_as_it_grows(self):
        rows = [read_line(n, 131072, 100, 1, False) for n in (0, 9, 999, 9999, 131072)]
        # The slash that joins the count to its total stays in one column from 0 to 131,072.
        self.assertEqual({row.index("/") for row in rows}, {rows[0].index("/")})
        self.assertEqual(rows[-1].endswith("131,072/131,072"), True)

    def test_every_live_row_keeps_its_columns(self):
        rows = [
            read_line(2000, 20000, 2000, 1, False),
            read_line(2000, 20000, 1850, 2, False),
            phase_line("thinking", 120, 0, 120, 3, False),
            phase_line("writing", 170, 0, 170, 4, False),
            phase_line("writing", 165, 0, 165, 12, False),
        ]
        for row in rows:
            self.assertTrue(row.startswith("[hyper] "), row)
            self.assertEqual(len(row[8:15]), 7)
            # The rate cell starts at 17 and the seconds cell starts at 26 on every row.
            self.assertEqual(len(row[17:25]), 8)
            self.assertEqual(row[25], " ")
            self.assertEqual(len(row[26:31]), 5)
            self.assertEqual(row[31:33], "  ")
            self.assertEqual(row, row.rstrip())
        self.assertEqual({row[:8] for row in rows}, {"[hyper] "})
        self.assertLessEqual(max(len(row) for row in rows), 80)

    def test_rates_and_seconds_share_their_cells(self):
        slow = phase_line("writing", 0, 0, 9.9, 9, False)
        mid = phase_line("writing", 0, 0, 170, 12, False)
        fast = phase_line("writing", 0, 0, 1850, 64, False)
        # The rate cell is columns 17..25 and the seconds cell starts at 26 on every row.
        self.assertEqual([row[17:25] for row in (slow, mid, fast)],
                         ["9.9t/s  ", "170t/s  ", "1,850t/s"])
        self.assertEqual([row[25] for row in (slow, mid, fast)], [" "] * 3)
        self.assertEqual([row[26:31] for row in (slow, mid, fast)], ["   9s", "  12s", "1m04s"])
        self.assertEqual({row[31:33] for row in (slow, mid, fast)}, {"  "})

    def test_a_tool_call_has_its_own_label(self):
        row = phase_line("writing a tool call: edit", 0, 0, 96, 4, False, suffix="edit")
        self.assertTrue(row.startswith("[hyper] tool    "), row)

    def test_no_row_for_an_idle_tick(self):
        class Stub(Service):
            def __init__(self):
                self.tick = 1.0
                self.status_lock = threading.Lock()
                self.engine = types.SimpleNamespace(progress=None)
                self.rate = collections.deque()
                self.live_reqs = {}
                now = time.time()
                self.status = {"busy": True, "phase": "writing", "started": now - 10,
                               "first_token": now - 5, "generated": 100, "max_tokens": 200,
                               "tool": ""}

        before = os.environ.get("STRATA_CONSOLE")
        os.environ["STRATA_CONSOLE"] = "plain"
        try:
            stub = Stub()
            out = io.StringIO()
            now = time.time()
            with contextlib.redirect_stdout(out):
                stub._progress(now - 2, st=stub.status)
                stub._progress(now - 2, st=stub.status)   # same count: nothing new
            self.assertEqual(len(out.getvalue().splitlines()), 1, out.getvalue())
        finally:
            if before is None:
                os.environ.pop("STRATA_CONSOLE", None)
            else:
                os.environ["STRATA_CONSOLE"] = before

    def test_the_summary_is_one_line_and_aligned(self):
        rows = summary_rows(182, 200, 0.82, 0.64, None, False)
        self.assertEqual(rows, ["[hyper] drafts   182 of 200 91%   experts  82%   cache    64%"])
        self.assertTrue(rows[0].startswith("[hyper] "))
        # The widest the three fields can get still fits a narrow 80-column window.
        worst = summary_rows(1000, 1000, 1.0, 1.0, None, False)[0]
        self.assertLessEqual(len(worst), 80)

    def test_a_summary_keeps_the_live_label_grid(self):
        self.assertEqual(summary_rows(182, 200, None, None, None, False),
                         ["[hyper] drafts   182 of 200 91%"])
        self.assertEqual(summary_rows(0, 0, 0.82, None, None, False),
                         ["[hyper] experts  82%"])
        self.assertEqual(summary_rows(0, 0, None, 0.64, None, False),
                         ["[hyper] cache    64%"])

    def test_a_summary_field_is_omitted_without_a_real_value(self):
        self.assertEqual(summary_rows(0, 0, None, None, None, False), [])
        self.assertEqual(summary_rows(1, 2, None, None, None, False),
                         ["[hyper] drafts   1 of 2 50%"])

    def test_request_line_separates_fresh_from_cached(self):
        s = strip(request_line(15639, 15599, 40, 468, 3028, 85.4, 101.4, 89, 93, True))
        self.assertIn("15,639", s)
        self.assertIn("15,599", s)
        self.assertIn("468 ms", s)
        self.assertIn("85.4 tok/s", s)
        self.assertIn("101.4 tok/s", s)
        self.assertIn("drafts 89/93", s)

    def test_the_plain_line_is_the_same_text(self):
        plain = read_line(4173, 14259, 2029.0, 3.0, False)
        self.assertNotIn("\x1b", plain)
        self.assertEqual(plain, strip(read_line(4173, 14259, 2029.0, 3.0, True)))
        self.assertIn("2,029t/s", plain)
        self.assertTrue(plain.startswith("[hyper] prefill "))

    def test_every_number_is_the_accent(self):
        s = read_line(4173, 14259, 2029.0, 3.0, True)
        self.assertIn("\x1b[38;2;226;171;90m2,029", s)
        block = summary_rows(182, 200, 0.82, 0.64, None, True)[0]
        self.assertIn("\x1b[38;2;226;171;90m182", block)
        self.assertIn("\x1b[38;2;226;171;90m82", block)
        self.assertIn("\x1b[38;2;226;171;90m64", block)

    def test_a_status_line_has_a_tag_where_the_eye_looks(self):
        for tag in ("load", "ready", "info"):
            self.assertTrue(strip(status_line(tag, "x", False)).startswith(f"  {tag}"), tag)

    def test_tick_clamps_to_one_through_five(self):
        self.assertEqual(tick_seconds(0), 1.0)
        self.assertEqual(tick_seconds(6), 5.0)
        self.assertEqual(tick_seconds(3), 3.0)
        self.assertEqual(tick_seconds("x"), 1.0)

    def test_tick_sets_the_progress_interval(self):
        class Stub(Service):
            def __init__(self, tick):
                self.tick = tick
                self.status_lock = threading.Lock()
                self.engine = types.SimpleNamespace(progress=None)
                self.rate = collections.deque()
                self.live_reqs = {}
                now = time.time()
                self.status = {"busy": True, "phase": "writing", "started": now - 10,
                               "first_token": now - 5, "generated": 100, "max_tokens": 200,
                               "tool": ""}

        before = os.environ.get("STRATA_CONSOLE")
        os.environ["STRATA_CONSOLE"] = "plain"
        try:
            quiet = Stub(5)
            now = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(quiet._progress(now - 4, st=quiet.status), now - 4)
            busy = Stub(1)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertGreater(busy._progress(now - 4, st=busy.status), now - 4)
        finally:
            if before is None:
                os.environ.pop("STRATA_CONSOLE", None)
            else:
                os.environ["STRATA_CONSOLE"] = before

    def test_note_is_print_once(self):
        before = os.environ.get("STRATA_CONSOLE")
        os.environ["STRATA_CONSOLE"] = "rich"
        try:
            c = Console()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                c.note(note_line("same", True))
                c.note(note_line("same", True))
                c.note(note_line("other", True))
            self.assertEqual(len(out.getvalue().splitlines()), 2)
        finally:
            if before is None:
                os.environ.pop("STRATA_CONSOLE", None)
            else:
                os.environ["STRATA_CONSOLE"] = before

    def test_plain_mode_has_no_escapes(self):
        before = os.environ.get("STRATA_CONSOLE")
        os.environ["STRATA_CONSOLE"] = "plain"
        try:
            self.assertFalse(Console().rich())
        finally:
            if before is None:
                os.environ.pop("STRATA_CONSOLE", None)
            else:
                os.environ["STRATA_CONSOLE"] = before


if __name__ == "__main__":
    unittest.main()
