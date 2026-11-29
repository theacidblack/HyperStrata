"""serve/test_console.py - the human-facing line's shape, and that a redirected log keeps the old one."""

import contextlib
import io
import os
import re
import unittest

from serve.console import (Console, UnifiedOut, done_line, format_external, note_line, phase_line,
                           read_line, request_line, status_line, summary_line)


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
    def test_phases_share_a_column(self):
        a = strip(phase_line("reading the prompt", 41232, 141220, 2002.0, 2.0, True))
        b = strip(phase_line("thinking", 24, 12288, 70.2, 1.0, True))
        c = strip(phase_line("writing a tool call: edit", 294, 16384, 96.9, 4.0, True, suffix="edit"))
        self.assertNotIn("[hyper]", a)
        self.assertTrue(a.lstrip().startswith("read "))
        self.assertTrue(b.lstrip().startswith("think"))
        self.assertTrue(c.lstrip().startswith("write"))
        # the "tok/s" marker and the seconds end in the same column in all three
        self.assertEqual([len(x.split("tok/s")[0]) for x in (a, b, c)],
                         [len(a.split("tok/s")[0])] * 3)

    def test_every_line_puts_its_numbers_in_the_same_cells(self):
        # One grid: count, total, time, rate, second rate. The digits stack down the page.
        rows = [strip(read_line(41232, 141220, 2002.0, 2.0, True)),
                strip(phase_line("thinking", 24, 12288, 70.2, 61.0, True)),
                strip(phase_line("writing a tool call: edit", 294, 16384, 96.9, 4.0, True, suffix="edit")),
                strip(done_line(1869, 101.4, 61.0, "stop", False, 0.585, 0.0, 1316, 1431, True)),
                strip(summary_line(15639, 15599, 468.0, 85.4, 101.4, True))]
        rate_cell = rows[0].index(" tok/s")
        for row in rows:
            self.assertEqual(row.index(" tok/s"), rate_cell, row)
        # 41,232 and 1,869 end at the same cell, and so do the totals under the slash
        self.assertEqual(rows[0].index("41,232") + len("41,232"), rows[3].index("1,869") + len("1,869"))

    def test_read_without_a_total_still_reads(self):
        s = strip(read_line(15639, 0, None, 1.0, True))
        self.assertIn("15,639", s)
        self.assertNotIn("/ ", s)

    def test_done_carries_the_numbers_that_matter(self):
        s = strip(done_line(1869, 101.4, 18.9, "stop", False, 0.585, 0.0, 1316, 1431, True))
        self.assertIn("101.4 tok/s", s)
        self.assertIn("92%", s)
        self.assertIn("58.5%", s)
        self.assertIn("18.9 s", s)

    def test_request_line_separates_fresh_from_cached(self):
        s = strip(request_line(15639, 15599, 40, 468, 3028, 85.4, 101.4, 89, 93, True))
        self.assertIn("15,639", s)
        self.assertIn("15,599", s)
        self.assertIn("468 ms", s)
        self.assertIn("85.4 tok/s", s)
        self.assertIn("101.4 tok/s", s)
        self.assertIn("drafts 89/93", s)

    def test_the_plain_line_is_the_same_text(self):
        # What a log keeps is the designed line with no escapes: a column in one is a column in
        # the other, and a reader of the file sees no code words.
        plain = read_line(4173, 14259, 2029.0, 3.0, False)
        self.assertNotIn("\x1b", plain)
        self.assertEqual(plain, strip(read_line(4173, 14259, 2029.0, 3.0, True)))
        self.assertIn("2,029 tok/s", plain)
        self.assertNotIn("[hyper]", plain)

    def test_every_number_is_the_accent(self):
        s = read_line(4173, 14259, 2029.0, 3.0, True)
        self.assertIn("\x1b[38;2;226;171;90m4,173", s)
        self.assertIn("\x1b[38;2;226;171;90m2,029", s)

    def test_a_status_line_has_a_tag_where_the_eye_looks(self):
        for tag in ("load", "ready", "info"):
            self.assertTrue(strip(status_line(tag, "x", False)).startswith(f"  {tag}"), tag)

    def test_the_summary_keeps_prompt_read_and_decode_apart(self):
        s = strip(summary_line(15639, 15599, 468.0, 85.4, 101.4, False))
        self.assertIn("15,639", s)          # prompt
        self.assertIn("15,599", s)          # held by the cache
        self.assertIn("468 ms", s)          # read time
        self.assertIn("85.4 tok/s", s)      # read rate
        self.assertIn("101.4 tok/s", s)     # decode rate
        self.assertLess(s.index("468 ms"), s.index("85.4 tok/s"))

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
