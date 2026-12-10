"""Qwen4 speed check against a running server (default http://127.0.0.1:8080).

Decode:   3 x 192 tokens at temperature 1.0, thinking on, then prints best and weighted t/s.
Prefill:  one 9,516-token prompt, 8 output tokens, prints the read time and t/s.

Usage (server already started from the lab):
    python tools/bench_qwen4_speed.py
    python tools/bench_qwen4_speed.py --base http://127.0.0.1:8080 --model Qwen4-35B-A3B-UD-Q4_K_M
    python tools/bench_qwen4_speed.py --decode-only
"""
import argparse
import json
import sys
import time
import urllib.request

FIB = "Write a Python function that returns the nth Fibonacci number. Code only, no prose."


def post(base, body, timeout=1800):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    raw = urllib.request.urlopen(req, timeout=timeout).read().decode()
    return json.loads(raw), time.time() - t0


def human(tok, dt):
    return "%.2f t/s" % (tok / dt if dt else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="Qwen4-35B-A3B-UD-Q4_K_M")
    ap.add_argument("--tokens", type=int, default=192)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--prompt-file", default=None,
                    help="file whose text is the prefill prompt (default: the 9,516-token probe)")
    ap.add_argument("--decode-only", action="store_true")
    ap.add_argument("--prefill-only", action="store_true")
    a = ap.parse_args()

    def chat(prompt, n):
        return post(a.base, {"model": a.model, "messages": [{"role": "user", "content": prompt}],
                             "max_tokens": n, "temperature": 1.0, "stream": False})

    # a short read first, so the timed runs are decode and not a cold file read
    chat("Say ok.", 4)

    if not a.prefill_only:
        rows = []
        for i in range(a.runs):
            j, dt = chat(FIB, a.tokens)
            ct = j.get("usage", {}).get("completion_tokens", 0)
            rows.append((ct, dt))
            print("run%d  tokens=%d wall=%.2f tps=%s finish=%s"
                  % (i + 1, ct, dt, human(ct, dt), j["choices"][0].get("finish_reason")))
        best = max(ct / dt for ct, dt in rows if dt)
        weighted = sum(ct for ct, _ in rows) / sum(dt for _, dt in rows)
        print("DECODE  best=%.2f  weighted=%.2f t/s  (over %d runs)" % (best, weighted, len(rows)))

    if not a.decode_only:
        if a.prompt_file:
            prompt = open(a.prompt_file, encoding="utf-8").read()
        else:
            prompt = ("Read this log and answer with one word: which stage is slowest?\n"
                      + ("step 12 stage=experts ms=29.8 note=grouped seq\n" * 190))
        j, dt = chat(prompt, 8)
        u = j.get("usage", {})
        pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        print("PREFILL %d tokens wall=%.2fs %s  then %d tokens at %s"
              % (pt, dt, human(pt, dt), ct, human(ct, dt)))


if __name__ == "__main__":
    sys.exit(main())
