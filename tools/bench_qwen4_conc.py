"""Qwen4 concurrency check against a running server (default http://127.0.0.1:8080).

Fires N requests at once, each asking for the same number of tokens at temperature 1.0 with
thinking on, and prints each request's own rate plus the aggregate.  Start the model with the
matching concurrency first: the lab's "sequences" field, or --concurrency N.

Usage (server already started):
    python tools/bench_qwen4_conc.py            # 3 requests, 128 tokens each
    python tools/bench_qwen4_conc.py 2 192      # 2 requests, 192 tokens each
"""
import json
import sys
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8080"
MODEL = "Qwen4-35B-A3B-UD-Q4_K_M"
PROMPTS = [
    "Write a Python function that returns the nth Fibonacci number. Code only, no prose.",
    "Write a Python function that reverses a linked list. Code only, no prose.",
    "Write a Python function that merges two sorted lists. Code only, no prose.",
    "Write a Python function that counts words in a file. Code only, no prose.",
    "Write a Python function that checks a palindrome. Code only, no prose.",
    "Write a Python function that flattens a nested list. Code only, no prose.",
    "Write a Python function that finds the longest common prefix. Code only, no prose.",
    "Write a Python function that rotates a matrix. Code only, no prose.",
]


def post(body, timeout=1800):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    raw = urllib.request.urlopen(req, timeout=timeout).read().decode()
    return json.loads(raw), time.time() - t0


def one(i, n, out):
    j, dt = post({"model": MODEL, "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
                  "max_tokens": n, "temperature": 1.0, "stream": False})
    out[i] = (j.get("usage", {}).get("completion_tokens", 0), dt)


def main():
    n_req = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    n_tok = int(sys.argv[2]) if len(sys.argv) > 2 else 128

    one(0, 4, {0: None})            # warm read, so the run is decode

    out = [None] * n_req
    threads = [threading.Thread(target=one, args=(i, n_tok, out)) for i in range(n_req)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t0

    total = 0
    for i, (ct, dt) in enumerate(out):
        total += ct
        print("req%d  tokens=%d wall=%.2f tps=%.2f" % (i + 1, ct, dt, ct / dt if dt else 0.0))
    print("CONCURRENT %d requests  wall=%.2fs  %d tokens  aggregate %.2f t/s  (%.2f t/s a request)"
          % (n_req, wall, total, total / wall if wall else 0.0, total / wall / n_req if wall else 0.0))


if __name__ == "__main__":
    sys.exit(main())
