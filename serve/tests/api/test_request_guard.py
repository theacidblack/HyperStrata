"""#2062: a request whose engine has finished but whose client stops reading must end, and free the engine.

The incident: a streamed answer was produced in 6.4 s, the engine printed its DONE and went idle, and the server
then held its single turn for 38 minutes - the response write was blocked on a client that had stopped reading,
while the streaming consumer was suspended at a yield inside the engine's turn, past every engine-side watchdog.

These tests drive the real HTTP surface the way the folder's other fake-engine tests do.  The guard's deadline is
the engine's own silence budget, so a small `silence_s` makes the test short without patching wall-clock time.
"""
import io
import json
import socket
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import engine_service, server

TEMPLATE = Path(__file__).resolve().parents[2] / "chat_template.jinja"


def make_service(script, silence_s):
    tok = server.ByteTokenizer()
    engine = server.MockEngine(tok, script, max_context=131072)
    engine.silence_s = silence_s                       # the guard derives its idle deadline from this
    svc = server.Service(engine, tok, server.ChatTemplate(TEMPLATE))
    return svc, engine


def fifo_is_free(svc):
    """True when the request's turn is not held: the next request can take it."""
    if not svc.fifo.acquire(blocking=False):
        return False
    svc.fifo.release()
    return True


class RequestGuardHttp(unittest.TestCase):
    def serve(self, svc):
        http = server.serve(svc, port=0)
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        return http.server_address[1]

    def test_a_client_that_stops_reading_ends_within_the_deadline(self):
        # a long answer: its SSE events fill the socket buffers, so the server's write blocks once the client stops
        svc, engine = make_service("x" * 20000, 2.0)
        port = self.serve(svc)
        out = io.StringIO()
        body = json.dumps({"model": "m", "stream": True, "max_tokens": 20000,
                           "messages": [{"role": "user", "content": "hi"}],
                           "reasoning_effort": "none"}).encode()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(10)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)   # a tiny receive window: it fills at once
        self.addCleanup(sock.close)
        sock.connect(("127.0.0.1", port))
        request = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                   b"Content-Type: application/json\r\nContent-Length: " + str(len(body)).encode() +
                   b"\r\n\r\n" + body)
        started = time.monotonic()
        with mock.patch.object(server.sys, "stdout", out):
            sock.sendall(request)
            # the client never reads: the request must be ended by the guard, not by its own 30 s socket timeout
            deadline = started + 15
            while time.monotonic() < deadline and "made no progress" not in out.getvalue():
                time.sleep(0.02)
            self.assertIn("made no progress", out.getvalue(),
                          "the guard did not fire on a client that stopped reading")
            self.assertLess(time.monotonic() - started, 15,
                            "the request was not ended within the deadline")
            while time.monotonic() < deadline and not fifo_is_free(svc):
                time.sleep(0.02)
            self.assertTrue(fifo_is_free(svc), "the wedged request kept the engine's turn")
            # the engine is left usable: the next request answers, no restart
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         data=json.dumps({"messages": [{"role": "user", "content": "hi"}],
                                                          "max_tokens": 1,
                                                          "reasoning_effort": "none"}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as response:
                answer = json.load(response)
        self.assertEqual(answer["choices"][0]["message"]["content"], "x")
        self.assertIs(engine, svc.engine)

    def test_a_normal_request_is_untouched(self):
        svc, engine = make_service("Hello.", 2.0)
        port = self.serve(svc)
        out = io.StringIO()
        body = json.dumps({"model": "m", "stream": True, "max_tokens": 8,
                           "messages": [{"role": "user", "content": "hi"}],
                           "reasoning_effort": "none"}).encode()
        with mock.patch.object(server.sys, "stdout", out):
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as response:
                text = response.read().decode()
        self.assertIn("data: [DONE]", text)
        self.assertNotIn("made no progress", out.getvalue(), "a normal request must never meet the guard")
        self.assertEqual(engine.turns, 0)               # one script: the engine answered in place, no turn switch
        self.assertTrue(engine.last_prompt, "the engine ran the request")
        self.assertTrue(fifo_is_free(svc))


class StopDrainIsBounded(unittest.TestCase):
    def test_the_stop_drain_never_waits_forever_when_silence_is_off(self):
        # engine_silence_s 0 means "wait forever" everywhere else; the STOP drain still gets a finite deadline,
        # or an early-closed stream would hold the FIFO forever and no guard could end it.
        engine = object.__new__(server.HyperEngine)
        engine.proc = mock.Mock()
        engine.proc.poll.return_value = None
        engine.proc.stdin = io.StringIO()
        engine.lines = mock.Mock()
        engine.can_stop, engine.silence_s, engine.last = True, 0, {}
        waits = []

        def get(timeout):
            waits.append(timeout)
            if len(waits) == 1:
                return "T 90"
            raise engine_service.queue.Empty

        engine.lines.get.side_effect = get
        with mock.patch.object(engine_service, "REQUEST_IDLE_FALLBACK_S", 0.01):
            gen = engine.generate([7], 10, {}, threading.Event())
            self.assertEqual(next(gen), 90)
            with self.assertRaises(server.EngineSilent):
                gen.close()
        self.assertTrue(waits, "the drain must read the engine")
        self.assertIsNotNone(waits[-1], "an unbounded lines.get would block the request forever")
        self.assertLessEqual(waits[-1], 1.0, "the drain's wait must be finite and small here")
        engine.proc.kill.assert_called_once()


if __name__ == "__main__":
    unittest.main()
