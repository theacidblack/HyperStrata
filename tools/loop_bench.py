"""Loop incidence bench for the four HyperStrata arches (loop-free plan, Layer D).

The log report (``tools/loop_report.py``) counts cap hits and guard markers in
text that carries no answer.  This bench is the other half: it sends a fixed
prompt set per arch to a running server, N seeds each, and records one JSON
line per request with the facts that tell a loop from a clean answer: the
output length, the finish reason, and the longest verbatim n-gram that the
answer repeats.  A loop is counted as ``repeated`` when that n-gram is at
least 24 words long, and as ``capped`` when the output stops within 16 tokens
of the cap.

The bench never invents a number: a request that fails is not recorded, and an
arch that produced no record prints PENDING.

    python tools/loop_bench.py --arch qwen4
    python tools/loop_bench.py --arch all --seeds 3 --out loop_bench.jsonl
    python tools/loop_bench.py --arch flint --base-url http://127.0.0.1:8080/v1
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ARCHS = ("qwen4", "qwen36", "flint", "inkling2")
PROMPTS_PATH = Path(__file__).resolve().parent / "loop_prompts.json"
REPEAT_MIN = 24          # a verbatim n-gram at least this long is a loop
CAP_MARGIN = 16          # inside this many tokens of the cap counts as capped
DEFAULT_BASE = "http://127.0.0.1:8080/v1"
DEFAULT_SEEDS = 3
DEFAULT_MAX_TOKENS = 8192
DEFAULT_TIMEOUT = 1800
WORD_RE = re.compile(r"\S+")


def _words(text):
    return WORD_RE.findall(text or "")


def _has_duplicate(words, n):
    """True when some n-word window appears at least twice, at two positions."""
    if n <= 0 or len(words) < n + 1:
        return False
    seen = set()
    for i in range(len(words) - n + 1):
        gram = tuple(words[i:i + n])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def longest_repeat(text):
    """Longest n-gram, in words, that the text repeats verbatim.  0 when none.

    The predicate "some n-gram repeats" is monotone in n (a repeated n-gram
    repeats its own prefix at n-1), so the longest length is found by binary
    search over n.  Words are whitespace separated, exact match, case kept.
    """
    words = _words(text)
    if len(words) < 2:
        return 0
    lo, hi = 0, len(words) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _has_duplicate(words, mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def is_repeated(longest, threshold=REPEAT_MIN):
    return int(longest) >= threshold


def is_capped(completion_tokens, max_tokens, margin=CAP_MARGIN):
    return int(completion_tokens) >= int(max_tokens) - margin


def make_record(arch, prompt_id, seed, completion_tokens, finish_reason,
                elapsed_s, text, max_tokens, reasoning=None):
    """One JSONL line's worth of facts, from the numbers the server returned.

    A thinking loop lives in the reasoning text, not in the answer, so the
    reasoning is scanned too; ``repeated`` is true when either text loops.
    """
    longest = longest_repeat(text)
    longest_reasoning = longest_repeat(reasoning)
    tokens = int(completion_tokens or 0)
    return {
        "arch": arch,
        "prompt": prompt_id,
        "seed": seed,
        "completion_tokens": tokens,
        "finish_reason": finish_reason,
        "elapsed_s": round(float(elapsed_s), 3),
        "longest_repeat": longest,
        "longest_reasoning_repeat": longest_reasoning,
        "repeated": is_repeated(longest) or is_repeated(longest_reasoning),
        "capped": is_capped(tokens, max_tokens),
    }


def summarize(records):
    """Per-arch totals: requests, capped, repeated, max tokens.  Pure."""
    out = {}
    for record in records:
        arch = record.get("arch", "?")
        row = out.get(arch)
        if row is None:
            row = out[arch] = {"arch": arch, "requests": 0, "capped": 0,
                               "repeated": 0, "max_tokens": 0}
        tokens = int(record.get("completion_tokens", 0) or 0)
        row["requests"] += 1
        row["capped"] += 1 if record.get("capped") else 0
        row["repeated"] += 1 if record.get("repeated") else 0
        row["max_tokens"] = max(row["max_tokens"], tokens)
    return out


def format_summary(summary, arches=None):
    """One line per arch, PENDING when the run could not happen for it."""
    names = list(arches) if arches else sorted(summary)
    lines = []
    for arch in names:
        row = summary.get(arch)
        if not row or not row["requests"]:
            lines.append("%s: PENDING no requests completed" % arch)
            continue
        lines.append("%s: requests %d  capped %d  repeated %d  max tokens %d"
                     % (arch, row["requests"], row["capped"], row["repeated"],
                        row["max_tokens"]))
    return lines


def load_prompts(path=PROMPTS_PATH):
    """Load and validate the fixed prompt sets.  Raises OSError or ValueError."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("prompt file is not a JSON object")
    missing = [arch for arch in ARCHS if arch not in data]
    if missing:
        raise ValueError("prompt file lacks arch key(s): %s" % ", ".join(missing))
    for arch in ARCHS:
        items = data[arch]
        if not isinstance(items, list) or len(items) != 8:
            raise ValueError("%s must hold exactly 8 prompts" % arch)
        ids = set()
        for item in items:
            if not isinstance(item, dict) or not item.get("id") or not item.get("text"):
                raise ValueError("%s has a prompt without id/text" % arch)
            if item["id"] in ids:
                raise ValueError("%s repeats prompt id %s" % (arch, item["id"]))
            ids.add(item["id"])
    return {arch: data[arch] for arch in ARCHS}


def chat_payload(model, prompt, seed, max_tokens, temperature, top_k, top_p):
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "seed": seed,
        "stream": False,
    }


def post_chat(base_url, payload, timeout=DEFAULT_TIMEOUT):
    """POST one non-streaming chat request; raises on transport or HTTP error."""
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def read_answer(response):
    """(answer, reasoning, completion_tokens, finish_reason) from an OpenAI reply."""
    choices = response.get("choices") or []
    choice = choices[0] if choices else {}
    message = choice.get("message") or {}
    text = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    usage = response.get("usage") or {}
    tokens = usage.get("completion_tokens")
    if tokens is None:
        tokens = 0
    return text, reasoning, int(tokens), choice.get("finish_reason")


def build_parser():
    p = argparse.ArgumentParser(
        description="Loop incidence bench: fixed prompts per arch, N seeds, "
                    "one JSONL record per request.")
    p.add_argument("--base-url", default=DEFAULT_BASE,
                   help="OpenAI-compatible base URL (default %s)" % DEFAULT_BASE)
    p.add_argument("--arch", choices=list(ARCHS) + ["all"], default="qwen4",
                   help="arch prompt set to run, or all four")
    p.add_argument("--model", default=None,
                   help="model name sent in the request (default: the arch key)")
    p.add_argument("--seeds", type=int, default=DEFAULT_SEEDS,
                   help="seeds per prompt (default %d)" % DEFAULT_SEEDS)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                   help="output cap per request (default %d)" % DEFAULT_MAX_TOKENS)
    p.add_argument("--temperature", type=float, default=0.6,
                   help="sampling temperature (default 0.6)")
    p.add_argument("--top-k", type=int, default=20,
                   help="sampling top_k (default 20)")
    p.add_argument("--top-p", type=float, default=0.95,
                   help="sampling top_p (default 0.95)")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                   help="seconds per request before giving up (default %d)"
                        % DEFAULT_TIMEOUT)
    p.add_argument("--prompts", default=str(PROMPTS_PATH),
                   help="prompt JSON file (default tools/loop_prompts.json)")
    p.add_argument("--out", default="loop_bench.jsonl",
                   help="JSONL output path (default loop_bench.jsonl)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.seeds < 1:
        print("loop_bench: --seeds must be at least 1", file=sys.stderr)
        return 1
    if args.max_tokens < 1:
        print("loop_bench: --max-tokens must be at least 1", file=sys.stderr)
        return 1
    try:
        prompts = load_prompts(args.prompts)
    except (OSError, ValueError) as exc:
        print("loop_bench: cannot load prompts %s: %s" % (args.prompts, exc),
              file=sys.stderr)
        return 1

    arches = list(ARCHS) if args.arch == "all" else [args.arch]
    records = []
    failures = 0
    try:
        fh = open(args.out, "w", encoding="utf-8", newline="\n")
    except OSError as exc:
        print("loop_bench: cannot write %s: %s" % (args.out, exc), file=sys.stderr)
        return 1

    with fh:
        for arch in arches:
            model = args.model or arch
            for item in prompts[arch]:
                for seed in range(args.seeds):
                    payload = chat_payload(
                        model, item["text"], seed, args.max_tokens,
                        args.temperature, args.top_k, args.top_p)
                    started = time.perf_counter()
                    try:
                        response = post_chat(args.base_url, payload, args.timeout)
                    except urllib.error.HTTPError as exc:
                        failures += 1
                        print("loop_bench: %s %s seed %d: HTTP %s %s"
                              % (arch, item["id"], seed, exc.code, exc.reason),
                              file=sys.stderr)
                        continue
                    except (urllib.error.URLError, OSError) as exc:
                        reason = getattr(exc, "reason", exc)
                        print("loop_bench: cannot reach %s: %s"
                              % (args.base_url, reason), file=sys.stderr)
                        return 2
                    except ValueError as exc:
                        failures += 1
                        print("loop_bench: %s %s seed %d: bad JSON reply: %s"
                              % (arch, item["id"], seed, exc), file=sys.stderr)
                        continue
                    elapsed = time.perf_counter() - started
                    text, reasoning, tokens, finish = read_answer(response)
                    record = make_record(arch, item["id"], seed, tokens, finish,
                                         elapsed, text, args.max_tokens,
                                         reasoning=reasoning)
                    records.append(record)
                    fh.write(json.dumps(record, ensure_ascii=True) + "\n")
                    fh.flush()

    summary = summarize(records)
    for line in format_summary(summary, arches):
        print(line)
    if failures:
        print("loop_bench: %d request(s) failed and were not recorded" % failures,
              file=sys.stderr)
    print("loop_bench: wrote %d record(s) to %s" % (len(records), args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
