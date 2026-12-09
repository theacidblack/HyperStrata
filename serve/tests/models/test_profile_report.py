"""serve/test_profile_report.py - the engine's expert profile line at load: the server reports it once as a
designed `load` line, keeps the facts in the service state, and /metrics shows them; an engine that writes
no such line (an older build) is "absent" and the server says nothing.

    python -m unittest serve.test_profile_report
"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service


class LogEngine(MockEngine):
    """The mock engine plus the log a start writes: what read_expert_profile() scans."""

    def __init__(self, tokenizer, log_path, log_start=0):
        super().__init__(tokenizer, "ok", max_context=4096)
        self.log_path, self.log_start = str(log_path), log_start


class ExpertProfileReport(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "engine.log"
        self.template = ChatTemplate(Path(__file__).resolve().parents[2] / "chat_template.jinja")

    def tearDown(self):
        self.tmp.cleanup()

    def service(self, text, start=0):
        """A Service over an engine whose log, from `start`, holds `text`; returns (service, what it printed)."""
        self.log.write_text(text, encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            svc = Service(LogEngine(self.tok, self.log, start), self.tok, self.template)
        return svc, out.getvalue()

    def test_matched(self):
        svc, printed = self.service(
            "hyper: loaded in 9.4 s; 120 experts\n"
            "hyper: expert profile: matched, 2.0 h, 96 hot + 12 used slots of 128, weights hot 0.98 used 0.71 "
            "partner 0.42\n"
            "READY 4096 stop\n")
        self.assertEqual(printed, "  load   profile matched  96 hot + 12 used of 128   2.0 h\n")
        facts = {"state": "matched", "matched": True, "age": "2.0 h", "hot": 96, "used": 12, "total": 128,
                 "weights": {"hot": 0.98, "used": 0.71, "partner": 0.42}}
        self.assertEqual(svc.expert_profile, facts)
        self.assertEqual(svc.metrics()["expert_profile"], facts)

    def test_matched_just_written(self):
        svc, printed = self.service(
            "hyper: expert profile: matched, just written, 96 hot + 12 used slots of 128, weights hot 0.98 used "
            "0.71 partner 0.42\n")
        self.assertEqual(printed, "  load   profile matched  96 hot + 12 used of 128   just written\n")
        self.assertEqual(svc.metrics()["expert_profile"]["age"], "just written")

    def test_the_three_cold_lines(self):
        for line, state in (("hyper: expert profile: another build, cold start", "mismatch"),
                            ("hyper: expert profile: cold start, no file", "cold"),
                            ("hyper: expert profile: unreadable, cold start", "unreadable")):
            with self.subTest(state=state):
                svc, printed = self.service(line + "\nREADY 4096 stop\n")
                self.assertEqual(printed, f"  load   profile {state}  the experts start cold\n")
                facts = {"state": state, "matched": False, "age": None, "hot": None, "used": None, "total": None,
                         "weights": None}
                self.assertEqual(svc.expert_profile, facts)
                self.assertEqual(svc.metrics()["expert_profile"], facts)

    def test_absent(self):
        svc, printed = self.service("hyper: loaded in 9.4 s; 120 experts\nREADY 4096 stop\n")
        self.assertEqual(printed, "")
        self.assertEqual(svc.expert_profile, {"state": "absent"})
        self.assertEqual(svc.metrics()["expert_profile"], {"state": "absent"})

    def test_an_earlier_starts_line_is_not_read(self):
        old = "hyper: expert profile: matched, 2.0 h, 96 hot + 12 used slots of 128, weights hot 0.98 used 0.71 " \
              "partner 0.42\n"
        svc, printed = self.service(old + "hyper: loaded in 9.4 s\nREADY 4096 stop\n", start=len(old.encode()))
        self.assertEqual(printed, "")
        self.assertEqual(svc.metrics()["expert_profile"], {"state": "absent"})


if __name__ == "__main__":
    unittest.main()
