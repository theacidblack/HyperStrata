"""The per-token control read builds no string when the batch trace is off.

HYPER_BATCH_TRACE is off by default, so the trace's arguments are pure cost on the token path: `line.strip()[:60]`
allocates a new string for every T line the engine writes.  The trace call is therefore guarded by the flag, not
only by btrace()'s own check (whose arguments are evaluated before the call)."""
import os
import queue
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serve import engine_service, server  # noqa: E402


def _engine(lines):
    """A HyperEngine with the control lines fed from a queue (no process, no card)."""
    eng = object.__new__(server.HyperEngine)
    eng.lines = queue.Queue()
    for l in lines:
        eng.lines.put(l)
    eng.sent = []
    eng._send = eng.sent.append
    eng._ctl_mode = "solo"
    eng._ctl_result = None
    eng.progress = None
    eng.progress_ms = 0
    eng.prefill_tok_s_mean = None
    eng._last_done = None
    eng._ctl_erred = False
    eng._yielded = None
    eng._parse_done = lambda line: None
    return eng


class ControlTraceOffTest(unittest.TestCase):
    def test_no_trace_call_per_token_when_off(self):
        calls = []
        eng = _engine(["T 5", "T 6", "T 7", "DONE 3 10 1.0 2.0 stop"])
        with mock.patch.object(engine_service, "_BTRACE", False), \
                mock.patch.object(engine_service, "btrace", lambda *a: calls.append(a)):
            tokens = []
            for _ in eng._control(threading.Event(), tokens.append):
                pass
        self.assertEqual(tokens, [5, 6, 7])          # the tokens still arrive
        self.assertEqual(calls, [])                  # and nothing was formatted for the trace

    def test_the_trace_still_reads_when_on(self):
        calls = []
        eng = _engine(["T 5", "DONE 1 10 1.0 2.0 stop"])
        with mock.patch.object(engine_service, "_BTRACE", True), \
                mock.patch.object(engine_service, "btrace", lambda *a: calls.append(a)):
            for _ in eng._control(threading.Event(), lambda t: None):
                pass
        self.assertTrue(calls)
        self.assertEqual(calls[0][0], "ctl<")
        self.assertEqual(calls[0][2], "T 5")         # the line, formatted


if __name__ == "__main__":
    unittest.main()
