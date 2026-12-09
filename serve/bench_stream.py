"""serve/bench_stream.py - the server's per-token cost on the streaming path, with no engine, no GPU,
no model and no server.

It drives the real per-token functions (Detokenizer, OutputParser, repeated_cycle, the OpenAI chunk
shape and its json encode) over a synthetic token stream.  The write stage uses a socketpair whose
reader drains in a thread, so each token is one real send() as the handler's _SocketWriter makes it
(the handler's wfile is unbuffered: one write is one syscall, and flush() is a no-op).  The cycle
guard is measured twice in one run: the current function and the pre-fix body kept here as the
"reference" arm, so before and after come from the same run.

A number here is a bench number, not a model number: it says what the server spends per token, not
how fast an engine decodes.

    python -m serve.bench_stream            # 4096 tokens
    python -m serve.bench_stream 8192
"""
from __future__ import annotations

import collections
import json
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import Event, OutputParser                                     # noqa: E402
from serve.server import (LOOP_CYCLE_CHECK, LOOP_CYCLE_LEAST, LOOP_CYCLE_MIN,      # noqa: E402
                          LOOP_CYCLE_PERIOD, LOOP_CYCLE_REPEATS, Detokenizer,
                          repeated_cycle)
from serve.streaming import openai_chunks                                          # noqa: E402

# Small ASCII pieces, all valid UTF-8 on their own, like ordinary answer text.
PIECES = (b"the ", b"quick ", b"brown ", b"fox ", b"jumps ", b"over ",
          b"the ", b"lazy ", b"dog. ", b"Again ", b"and ", b"again. ")


def piece(t: int) -> bytes:
    return PIECES[t % len(PIECES)]


class FakeTokenizer:
    """The one thing Detokenizer needs: token_bytes()."""

    def token_bytes(self, t: int) -> bytes:
        return piece(t)


def reference_repeated_cycle(ids, period=LOOP_CYCLE_PERIOD, repeats=LOOP_CYCLE_REPEATS,
                             least=LOOP_CYCLE_MIN):
    """The pre-fix body of repeated_cycle: the bench's before arm and the test's oracle."""
    n = len(ids)
    for p in range(LOOP_CYCLE_LEAST, min(period, n) + 1):
        need = max(repeats, -(-least // p))
        span = p * need
        if span > n:
            continue
        start = n - span
        if all(ids[start + i] == ids[start] for i in range(1, p)):
            continue
        short = next((q for q in range(2, int(p ** 0.5) + 1) if p % q == 0
                      and (all(ids[start + i] == ids[start + (i % q)] for i in range(p))
                           or all(ids[start + i] == ids[start + (i % (p // q))] for i in range(p)))), None)
        if short is not None:
            continue
        if all(ids[k] == ids[k - p] for k in range(start + p, n)):
            return p
    return 0


DONE = {"finish": "stop", "completion_tokens": 0, "reused": 0, "timings": None,
        "reasoning_tokens": 0, "reasoning_recoveries": 0, "prompt_tokens": 0}


class ReplayService:
    """A fake engine that yields fixed events: the chunk+json stage, with no per-token work of its own."""

    def __init__(self, events):
        self.events = events

    def model_for(self, req):
        return "bench"

    def run(self, ids, thinking, tools, max_new, req, cancel, force=None):
        for ev in self.events:
            yield "event", ev
        done = dict(DONE, completion_tokens=len(self.events), prompt_tokens=len(ids))
        yield "done", done


def progress_fast(last_print, every=1.0):
    """Service._progress' per-token path: one clock read and a compare, no lock, no line."""
    now = time.time()
    if now - last_print < every:
        return last_print
    return now


class PathService(ReplayService):
    """A fake engine that does the handler's per-token work while it yields the events."""

    def __init__(self):
        super().__init__([])
        self.lock = threading.Lock()
        self.status = {"busy": True, "phase": "answering", "generated": 0, "first_token": None,
                       "started": time.time(), "tail": "", "max_tokens": 4096, "tool": None,
                       "thinking_budget": None, "prompt_tokens": 0}
        self.rate = collections.deque(maxlen=32)
        self.last_print = time.time()
        self.raw = []

    def _note(self, n, evs):
        """Service._note, reduced to one request: the status write under its lock, the rate sample, the tail."""
        with self.lock:
            s = self.status
            s["generated"] = n
            if s.get("first_token") is None:
                s["first_token"] = time.time()
            self.rate.append((time.time(), n))
            for ev in evs:
                if ev.kind == "content":
                    s["phase"] = "answering"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]

    def run(self, ids, thinking, tools, max_new, req, cancel, force=None):
        detok = Detokenizer(FakeTokenizer())
        parser = OutputParser(thinking=False)
        self.status["prompt_tokens"] = len(ids)
        for n, t in enumerate(ids, 1):
            self.raw.append(t)
            if n % LOOP_CYCLE_CHECK == 0:
                repeated_cycle(self.raw)
            text = detok.push(t)
            evs = parser.feed(text)
            self._note(n, evs)
            self.last_print = progress_fast(self.last_print)
            for ev in evs:
                yield "event", ev
        yield "done", dict(DONE, completion_tokens=len(ids), prompt_tokens=len(ids))


def _drain(sock, into):
    try:
        while True:
            data = sock.recv(65536)
            if not data:
                return
            into[0] += len(data)
    except OSError:
        return


def _pair():
    """A socketpair with a draining reader thread: the fake client, written at line rate."""
    w, r = socket.socketpair()
    seen = [0]
    th = threading.Thread(target=_drain, args=(r, seen), daemon=True)
    th.start()
    return w, r, th, seen


def stages(ids):
    """-> OrderedDict of stage name -> microseconds per token, plus (writes, bytes) per token."""
    n = len(ids)
    out = collections.OrderedDict()
    texts = [piece(t).decode() for t in ids]
    events = [Event("content", text) for text in texts]

    def timed(name, work):
        t0 = time.perf_counter()
        work()
        out[name] = (time.perf_counter() - t0) * 1e6 / n

    def detok_work():
        d = Detokenizer(FakeTokenizer())
        for t in ids:
            d.push(t)

    def tail_work():
        tail = ""
        for text in texts:
            tail = (tail + text)[-2:]

    def parser_work():
        p = OutputParser(thinking=False)
        for text in texts:
            p.feed(text)

    def note_work():
        lock = threading.Lock()
        st = {"generated": 0, "first_token": None, "phase": "answering", "tail": ""}
        rate = collections.deque(maxlen=32)
        for n, ev in enumerate(events, 1):
            with lock:
                st["generated"] = n
                if st.get("first_token") is None:
                    st["first_token"] = time.time()
                rate.append((time.time(), n))
                if ev.kind == "content":
                    st["phase"] = "answering"
                st["tail"] = ((st.get("tail") or "") + (ev.text or ""))[-600:]

    def progress_work():
        last = time.time()
        for _ in ids:
            last = progress_fast(last)

    def cycle_work(check):
        raw = []
        for i, t in enumerate(ids):
            raw.append(t)
            if (i + 1) % LOOP_CYCLE_CHECK == 0:
                check(raw)

    timed("detok.push", detok_work)
    timed("tail = (tail + piece)[-2:]", tail_work)
    timed("parser.feed", parser_work)
    timed("_note (status_lock + rate + tail)", note_work)
    timed("_progress fast path (clock + compare)", progress_work)
    timed("repeated_cycle / %d (current)" % LOOP_CYCLE_CHECK, lambda: cycle_work(repeated_cycle))
    timed("repeated_cycle / %d (pre-fix)" % LOOP_CYCLE_CHECK,
          lambda: cycle_work(reference_repeated_cycle))

    def encode_work():
        svc = ReplayService(events)
        for c in openai_chunks(svc, {}, ids, False, None, n, threading.Event()):
            json.dumps(c, ensure_ascii=False).encode()

    timed("openai_chunks + json.dumps", encode_work)

    def encode_orjson():
        from serve.server import json_bytes
        svc = ReplayService(events)
        for c in openai_chunks(svc, {}, ids, False, None, n, threading.Event()):
            json_bytes(c)

    timed("openai_chunks + json_bytes (orjson)", encode_orjson)

    payload = b"data: " + json.dumps({"choices": [{"delta": {"content": "word "}}]}).encode() + b"\n\n"

    def write_work():
        w, r, th, seen = _pair()
        wf = w.makefile("wb", 0)
        for _ in ids:
            wf.write(payload)
            wf.flush()
        wf.close()
        w.close()
        th.join(1.0)
        r.close()

    timed("wfile.write + flush (one send per token)", write_work)
    out["_bytes_per_token"] = len(payload)

    def batch_work():
        """Coalesce a turn's chunks into one send: the same bytes, fewer syscalls.

        A turn is the chunks one loop iteration produced.  The bench batches in
        groups of 4: a small answer token often arrives with its neighbours in
        the same iteration, and the real writer sends whatever is ready.
        """
        w, r, th, seen = _pair()
        wf = w.makefile("wb", 0)
        group = b""
        for i, _ in enumerate(ids, 1):
            group += payload
            if i % 4 == 0:
                wf.write(group)
                wf.flush()
                group = b""
        if group:
            wf.write(group)
            wf.flush()
        wf.close()
        w.close()
        th.join(1.0)
        r.close()

    timed("wfile.write batched (one send per 4 tokens)", batch_work)

    def combined_work():
        w, r, th, seen = _pair()
        wf = w.makefile("wb", 0)
        svc = PathService()
        for c in openai_chunks(svc, {}, ids, False, None, n, threading.Event()):
            wf.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
            wf.flush()
        wf.write(b"data: [DONE]\n\n")
        wf.flush()
        wf.close()
        w.close()
        th.join(1.0)
        r.close()

    timed("TOTAL combined (all stages, one token path)", combined_work)
    return out


def main(argv):
    n = int(argv[1]) if len(argv) > 1 else 4096
    ids = list(range(n))
    print("bench_stream: %d tokens; no engine, no GPU, no model, no server start" % n)
    out = stages(ids)
    width = max(len(k) for k in out)
    for name, value in out.items():
        if name == "_bytes_per_token":
            continue
        print("  %-*s %9.2f us/token" % (width, name, value))
    print("  wfile writes: 1 per chunk; bytes per SSE event %d" % out["_bytes_per_token"])
    print("  (bench numbers, not model numbers: they measure the server, not the engine)")
    return out


if __name__ == "__main__":
    main(sys.argv)
