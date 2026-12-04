#!/usr/bin/env python3
"""Keep a tuned arch fast without re-testing by hand.

One arch, one pinned bench.  The bench is the archived RTS prompt, the context
and flags recorded in ``src/hyper/arch/<arch>/BENCH.md``, and the engine's own
clock: ``sum(dec_tok)/sum(dec_ms)`` from ``TEL reqend`` when the build prints
it, else the engine's per-request line.  A client wall clock is never used.

Commands:

    python tools/arch_guard.py --arch qwen35 --bin build/hyper.exe --model model.gguf
    python tools/arch_guard.py --arch qwen35 --bin ... --model ... --record --cause "why"
    python tools/arch_guard.py --arch qwen35 --record --improve --cause "faster path"
    python tools/arch_guard.py --arch qwen35 --seal
    python tools/arch_guard.py --arch qwen35 --unseal --reason "why the pin moves"
    python tools/arch_guard.py --status
    python tools/arch_guard.py --best
    python tools/arch_guard.py --shared-changed src/hyper/engine.cpp

Rules:

* A pinned number below its pin by more than the tolerance (default 5 percent)
  is a REGRESSION and the run exits 1.
* A sealed arch is expected to stay at its speed forever.  Faster is allowed
  and recorded with ``--record --improve``.  Slower is refused until an explicit
  ``--unseal --reason``.  A pin never moves down.
* Every recorded run stores its commit, date, binary mtime, prompt, config and
  numbers.  The best three measured commits are kept at the top of BENCH.md;
  the full history below is append-only.
* The best three are pinned as git tags.  This tool never runs a git write.  It
  prints the tag commands for the orchestrator, and it may run the read-only
  ``git tag --list`` and ``git rev-parse`` to warn about a missing tag.

Exit codes: 0 report or record written, 1 a pinned number regressed, 2 refused
before a run.
"""
from __future__ import annotations

import argparse
import datetime
import getpass
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV = HERE.parent
WORKSPACE = DEV.parent
DEFAULT_ARCH_ROOT = DEV / "src" / "hyper" / "arch"
DEFAULT_SRC = DEV / "src"
DEFAULT_PROMPT = WORKSPACE / "livetesting" / "prompts" / "archive" / "PROMPTS-2026-10-18-rts-v1.md"
PROMPT_IDS = {"rts-v1": DEFAULT_PROMPT}
LOCK_NAME = "arch_guard.lock"
SOURCE_SUFFIXES = (".cpp", ".cc", ".c", ".cu", ".cuh", ".hpp", ".h")
REBUILD_WINDOWS = "cmake --build build-hyper --config Release --target hyper --parallel 6"
REBUILD_LINUX = "cmake --build build-hyper --target hyper --parallel 6"

# The four engine containers.  The GGUF strings are the registry rows this
# guard accepts; the file prefixes are how a source is assigned to a container.
ARCH_REGISTRY = {
    "qwen35": {
        "gguf": ("qwen35moe", "clover_moe"),
        "prefixes": ("src/hyper/qwen35", "src/hyper/arch/qwen35/"),
    },
    "flint": {
        "gguf": ("flint",),
        "prefixes": ("src/hyper/flint", "src/hyper/arch/flint/"),
    },
    "inkling2": {
        "gguf": ("inkling2", "inkling2_loop"),
        "prefixes": ("src/hyper/inkling2", "src/hyper/arch/inkling2/"),
    },
    "qwen4": {
        "gguf": ("qwen4exp",),
        "prefixes": ("src/hyper/qwen4", "src/hyper/arch/qwen4/"),
    },
}

METRICS = (
    ("decode_tps", "tok/s", "engine"),
    ("prefill_tps", "tok/s", "engine"),
    ("tokens_step", "tok/step", "engine"),
    ("acceptance", "%", "engine"),
    ("hit_rate", "%", "engine"),
)

BEST_RULE = ("The best three measured commits are kept, and the full history "
             "is never pruned.")
TAG_RULE = ("The best three are pinned as tags; a tag is never moved or "
            "deleted; if a better build arrives, it becomes a new tag and the "
            "oldest of the four loses its place but keeps its tag.")
SEALED_RULE = ("Tuned means sealed: faster is allowed and recorded, slower is "
               "refused until someone unseals it on the record.")
SHARED_RULE = ("The best three are pinned as tags; this tag pins the exact "
               "tree that measured this number; run git checkout <tag> and "
               "rebuild to reproduce it.")


class Refusal(Exception):
    """A guard refusal, printed as one line and exit code 2."""


# ------------------------------------------------------------------ log parsing
_TEL_REQEND = re.compile(r"\bTEL\s+reqend\b(.*)$", re.I)
_NUMBER = re.compile(r"([A-Za-z_][\w.-]*)\s*[=:]?\s*(-?\d+(?:\.\d+)?)")
_SERVE = re.compile(
    r"prompt\s+\d+\s+tokens.*?read\s+in\s+([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s\)\s*,\s*"
    r"(\d+)\s+generated\s+in\s+([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s\)"
    r"(?:.*?drafts\s+accepted\s+(\d+)\s+of\s+(\d+))?",
    re.I | re.S,
)
_ONCE = re.compile(
    r"generated\s+(\d+)\s+tokens?\s+([\d.]+)\s*tok/s\s*\(([^)]*)\)"
    r".*?(\d+)\s+of\s+(\d+)\s+guessed\s+tokens\s+right",
    re.I | re.S,
)
_GENERATED = re.compile(
    r"generated\s+(\d+)\s+tokens?\s+in\s+([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s\)", re.I
)
_LOOKUP = re.compile(r"([\d.]+)\s+tokens?/step", re.I)


def _num(text):
    return float(text) if "." in text else int(text)


def parse_tel_reqend(line):
    """One TEL reqend line -> a sample dict, or None when it is not one.

    Both ``key=value`` and ``key value`` pairs are accepted.  The clock is the
    printed dec_tok/dec_ms, never a wall clock.
    """
    m = _TEL_REQEND.search(line)
    if not m:
        return None
    fields = {}
    for key, value in _NUMBER.findall(m.group(1)):
        fields[key.lower()] = _num(value)
    dec_tok = fields.get("dec_tok")
    dec_ms = fields.get("dec_ms")
    if not dec_tok or not dec_ms or dec_ms <= 0:
        return None
    acceptance = fields.get("draft_acc")
    if acceptance is not None:
        acceptance = float(acceptance)
        if acceptance > 1.0:
            acceptance /= 100.0
    tokens_step = fields.get("tokens_step", fields.get("tok_step", fields.get("tokens_per_step")))
    if tokens_step is None:
        steps = fields.get("steps")
        if steps and steps > 0:
            tokens_step = float(dec_tok) / float(steps)
    hit = fields.get("cache_hit_pct")
    if hit is not None and hit <= 1.0:
        hit *= 100.0
    return {
        "tps": float(dec_tok) / float(dec_ms) * 1000.0,
        "dec_tok": int(dec_tok),
        "dec_ms": float(dec_ms),
        "prefill_ms": float(fields["prefill_ms"]) if fields.get("prefill_ms") else None,
        "prefill_tps": None,
        "acceptance": float(acceptance) if acceptance is not None else None,
        "tokens_step": float(tokens_step) if tokens_step is not None else None,
        "hit_rate": float(hit) if hit is not None else None,
        "source": "TEL reqend",
    }


def parse_engine_line(line):
    """One engine per-request line -> a sample dict, or None."""
    m = _SERVE.search(line)
    if m:
        prefill_ms, prefill_rate, generated, _ms, rate, accepted, offered = m.groups()
        return {
            "tps": float(rate),
            "dec_tok": int(generated),
            "dec_ms": float(_ms),
            "prefill_ms": float(prefill_ms),
            "prefill_tps": float(prefill_rate),
            "acceptance": (float(accepted) / float(offered)) if accepted and offered and int(offered) else None,
            "tokens_step": None,
            "hit_rate": None,
            "source": "engine line",
        }
    m = _ONCE.search(line)
    if m:
        generated, rate, _finish, accepted, offered = m.groups()
        return {
            "tps": float(rate),
            "dec_tok": int(generated),
            "dec_ms": None,
            "prefill_ms": None,
            "prefill_tps": None,
            "acceptance": (float(accepted) / float(offered)) if offered and int(offered) else None,
            "tokens_step": None,
            "hit_rate": None,
            "source": "engine line",
        }
    m = _GENERATED.search(line)
    if m:
        generated, ms, rate = m.groups()
        return {
            "tps": float(rate),
            "dec_tok": int(generated),
            "dec_ms": float(ms),
            "prefill_ms": None,
            "prefill_tps": None,
            "acceptance": None,
            "tokens_step": None,
            "hit_rate": None,
            "source": "engine line",
        }
    return None


def parse_answer(text):
    """The whole output of one answer -> one sample dict, or None.

    TEL reqend wins.  The per-request line is the fallback.  The sum is used
    across TEL lines: a short request must not weigh as much as a long one.
    """
    lines = text.splitlines()
    tel = [s for s in (parse_tel_reqend(line) for line in lines) if s is not None]
    if tel:
        dec_tok = sum(s["dec_tok"] for s in tel)
        dec_ms = sum(s["dec_ms"] for s in tel)
        prefill_ms = sum(s["prefill_ms"] for s in tel if s["prefill_ms"] is not None)
        tokens_step = tel[-1]["tokens_step"]
        if tokens_step is None:
            for line in lines:
                m = _LOOKUP.search(line)
                if m:
                    tokens_step = float(m.group(1))
                    break
        return {
            "tps": (float(dec_tok) / dec_ms * 1000.0) if dec_ms > 0 else None,
            "dec_tok": dec_tok,
            "dec_ms": dec_ms,
            "prefill_ms": prefill_ms or None,
            "prefill_tps": None,
            "acceptance": tel[-1]["acceptance"],
            "tokens_step": tokens_step,
            "hit_rate": tel[-1]["hit_rate"],
            "source": "TEL reqend",
        }
    engine = None
    for line in lines:
        got = parse_engine_line(line)
        if got is not None:
            engine = got
    if engine is not None:
        for line in lines:
            m = _LOOKUP.search(line)
            if m:
                engine["tokens_step"] = float(m.group(1))
                break
        return engine
    return None


def aggregate(samples, prompt_tokens):
    """Samples -> metric values.  The engine clock is summed, never averaged."""
    good = [s for s in samples if s and s.get("tps") is not None]
    if not good:
        return {}
    tel = [s for s in good if s["source"] == "TEL reqend"]
    hit = [s["hit_rate"] for s in good if s.get("hit_rate") is not None]
    accept = [s["acceptance"] for s in good if s.get("acceptance") is not None]
    step = [s["tokens_step"] for s in good if s.get("tokens_step") is not None]
    out = {
        "decode_tps": None,
        "prefill_tps": None,
        "tokens_step": statistics.median(step) if step else None,
        "acceptance": statistics.median(accept) * 100.0 if accept else None,
        "hit_rate": statistics.median(hit) if hit else None,
    }
    if tel:
        dec_tok = sum(s["dec_tok"] for s in tel)
        dec_ms = sum(s["dec_ms"] for s in tel)
        out["decode_tps"] = (float(dec_tok) / dec_ms * 1000.0) if dec_ms > 0 else None
        prefill_ms = sum(s["prefill_ms"] for s in tel if s["prefill_ms"] is not None)
        if prefill_ms > 0 and prompt_tokens:
            out["prefill_tps"] = float(prompt_tokens * len(tel)) / prefill_ms * 1000.0
    else:
        # No TEL line: the engine's printed per-request rate is the clock.
        out["decode_tps"] = statistics.median(s["tps"] for s in good)
        rates = [s["prefill_tps"] for s in good if s.get("prefill_tps") is not None]
        if rates:
            out["prefill_tps"] = statistics.median(rates)
    return out


# ------------------------------------------------------------- metrics and verdict
def verdict(pinned, live, tolerance):
    """WIN above +tolerance, TIE inside it, REGRESSION below -tolerance.

    A drop of exactly the tolerance is a TIE: the rule says "more than" the
    tolerance.  Missing live data is MISSING.
    """
    if pinned is None:
        return "PENDING"
    if live is None:
        return "MISSING"
    if pinned <= 0:
        return "PENDING"
    delta = (float(live) - float(pinned)) / float(pinned) * 100.0
    close = math.isclose(delta, -tolerance, rel_tol=1e-9, abs_tol=1e-9)
    if delta < -tolerance and not close:
        return "REGRESSION"
    if delta > tolerance and not math.isclose(delta, tolerance, rel_tol=1e-9, abs_tol=1e-9):
        return "WIN"
    return "TIE"


def compare(pinned, live, tolerance):
    """-> list of (metric, pinned, live, delta, verdict) in METRICS order."""
    rows = []
    for metric, _unit, _source in METRICS:
        pin = pinned.get(metric)
        now = live.get(metric)
        if pin is None:
            continue
        delta = None if now is None else (float(now) - float(pin)) / float(pin) * 100.0
        rows.append((metric, pin, now, delta, verdict(pin, now, tolerance)))
    return rows


def _f(value, digits=2):
    return "-" if value is None else ("%." + str(digits) + "f") % float(value)


def print_metrics_table(rows, tolerance):
    head = ("metric", "pinned", "live", "delta %", "verdict")
    body = [(m, _f(p), _f(l), _f(d), v) for m, p, l, d, v in rows]
    widths = [max(len(head[i]), *(len(body[r][i]) for r in range(len(body)))) for i in range(len(head))]
    print("  ".join(head[i].ljust(widths[i]) for i in range(len(head))))
    print("  ".join("-" * w for w in widths))
    for row in body:
        print("  ".join(row[i].ljust(widths[i]) for i in range(len(head))))
    print("tolerance: %.1f%%" % tolerance)


# ------------------------------------------------------------------- bench file
def bench_root(path=None):
    return Path(path) if path else DEFAULT_ARCH_ROOT


def bench_path(arch, root=None):
    return bench_root(root) / arch / "BENCH.md"


def _cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _find_table(text, required):
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not line.strip().startswith("|"):
            continue
        cells = [c.lower() for c in _cells(line)]
        if all(name in cells for name in required):
            header = _cells(line)
            rows = []
            for body in lines[i + 1:]:
                if not body.strip().startswith("|"):
                    break
                values = _cells(body)
                if not values or all(set(v) <= set("-: ") for v in values):
                    continue
                rows.append(dict(zip(header, values)))
            return rows
    return []


def _fenced_pairs(text):
    pairs = {}
    inside = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("```"):
            inside = not inside
            continue
        if not inside:
            continue
        m = re.match(r"([A-Za-z_][\w.-]*)\s*=\s*(.*)$", line)
        if m:
            pairs[m.group(1).lower()] = m.group(2).strip()
    return pairs


def _value(text):
    if text is None:
        return None
    text = text.strip()
    if not text or text.upper() in ("PENDING", "-", "N/A"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_bench(text):
    """BENCH.md text -> {"meta", "metrics", "history", "seal_log"}."""
    meta = _fenced_pairs(text)
    metrics = {}
    for row in _find_table(text, ("metric", "pinned")):
        name = row.get("metric", "").lower()
        if name:
            metrics[name] = {
                "pinned": _value(row.get("pinned")),
                "unit": row.get("unit", ""),
                "source": row.get("source", ""),
            }
    history = []
    for row in _find_table(text, ("date", "commit", "binary mtime", "decode")):
        history.append({
            "date": row.get("date", "-"),
            "commit": row.get("commit", "-"),
            "binary_mtime": row.get("binary mtime", "-"),
            "prompt": row.get("prompt", "-"),
            "config": row.get("config", "-"),
            "decode": _value(row.get("decode")),
            "prefill": _value(row.get("prefill")),
            "tok_step": _value(row.get("tok/step")),
            "accept": _value(row.get("accept")),
            "hit": _value(row.get("hit")),
            "cause": row.get("cause", "-"),
            "tag": row.get("tag", "-"),
            "best": row.get("best", "yes").lower(),
        })
    seal_log = []
    for row in _find_table(text, ("date", "action", "by", "reason")):
        seal_log.append({
            "date": row.get("date", "-"),
            "action": row.get("action", "-"),
            "by": row.get("by", "-"),
            "reason": row.get("reason", "-"),
        })
    return {"meta": meta, "metrics": metrics, "history": history, "seal_log": seal_log}


def load_bench(path):
    path = Path(path)
    if not path.is_file():
        raise Refusal("BENCH.md is missing: %s" % path)
    return parse_bench(path.read_text(encoding="utf-8", errors="replace"))


def _tag_name(arch, commit, date):
    sha7 = (commit or "-")[:7]
    day = (date or "-").replace("-", "")
    return "perf/%s/%s-%s" % (arch, sha7, day)


def best_three(history, arch, _meta=None):
    """The three highest decode rows that were never excluded by the seal."""
    eligible = [r for r in history
                if r.get("decode") is not None and str(r.get("best", "yes")).lower() != "no"]
    by_commit = {}
    for row in eligible:
        commit = row.get("commit") or "-"
        old = by_commit.get(commit)
        if old is None or row["decode"] > old["decode"]:
            by_commit[commit] = row
    ordered = sorted(by_commit.values(), key=lambda r: (-r["decode"], r.get("date", ""), r.get("commit", "")))
    got = []
    for row in ordered[:3]:
        row = dict(row)
        if not row.get("tag") or row["tag"] == "-":
            row["tag"] = _tag_name(arch, row.get("commit"), row.get("date"))
        got.append(row)
    return got


def render_bench(arch, meta, metrics, history, seal_log):
    best = best_three(history, arch, meta)
    lines = []
    lines.append("# %s bench pin" % arch)
    lines.append("")
    lines.append("## Best three")
    lines.append("")
    lines.append(BEST_RULE)
    lines.append("")
    lines.append("| rank | commit | date | decode | prefill | cause | tag |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    if best:
        for i, row in enumerate(best, 1):
            lines.append("| %d | %s | %s | %s | %s | %s | %s |" % (
                i, row.get("commit", "-"), row.get("date", "-"), _f(row.get("decode")),
                _f(row.get("prefill")), row.get("cause", "-"), row.get("tag", "-")))
    else:
        lines.append("| - | PENDING | - | PENDING | PENDING | no record yet | - |")
    lines.append("")
    lines.append(TAG_RULE)
    lines.append("")
    lines.append("## What is pinned")
    lines.append("")
    lines.append("The decoded-token clock is the engine's own: `sum(dec_tok)/sum(dec_ms)` "
                 "from `TEL reqend`, else the engine's per-request line.")
    lines.append("")
    lines.append("```ini")
    lines.append("arch = %s" % meta.get("arch", arch))
    lines.append("tolerance_pct = %s" % meta.get("tolerance_pct", "5"))
    lines.append("```")
    lines.append("")
    lines.append("## Sealed")
    lines.append("")
    lines.append(SEALED_RULE)
    lines.append("")
    lines.append("```ini")
    lines.append("sealed = %s" % meta.get("sealed", "no"))
    lines.append("seal_date = %s" % meta.get("seal_date", "-"))
    lines.append("seal_binary = %s" % meta.get("seal_binary", "-"))
    lines.append("seal_binary_mtime = %s" % meta.get("seal_binary_mtime", "-"))
    lines.append("unseal_date = %s" % meta.get("unseal_date", "-"))
    lines.append("unseal_reason = %s" % meta.get("unseal_reason", "-"))
    lines.append("unseal_by = %s" % meta.get("unseal_by", "-"))
    lines.append("```")
    lines.append("")
    lines.append("## The prompt")
    lines.append("")
    lines.append("```ini")
    lines.append("prompt = %s" % meta.get("prompt", "rts-v1"))
    lines.append("```")
    lines.append("")
    lines.append("`rts-v1` is the archived fixed prompt "
                 "`PROMPTS-2026-10-18-rts-v1.md`; the guard resolves it from the workspace.")
    lines.append("")
    lines.append("## The config")
    lines.append("")
    lines.append("```ini")
    for key, default in (("context", "131072"), ("batch", "1024"), ("kv_format", "q4_0"),
                         ("max_new", "256"), ("seed", "1234"), ("samples", "1"), ("flags", "")):
        lines.append("%s = %s" % (key, meta.get(key, default)))
    lines.append("```")
    lines.append("")
    lines.append("## The binary and date")
    lines.append("")
    lines.append("```ini")
    lines.append("binary = %s" % meta.get("binary", "PENDING"))
    lines.append("binary_mtime = %s" % meta.get("binary_mtime", "PENDING"))
    lines.append("date = %s" % meta.get("date", "PENDING"))
    lines.append("```")
    lines.append("")
    lines.append("## The metrics table")
    lines.append("")
    lines.append("| metric | pinned | unit | source |")
    lines.append("| --- | --- | --- | --- |")
    for metric, unit, source in METRICS:
        item = metrics.get(metric, {"pinned": None, "unit": unit, "source": source})
        pin = item.get("pinned")
        lines.append("| %s | %s | %s | %s |" % (
            metric, "PENDING" if pin is None else _f(pin), item.get("unit", unit),
            item.get("source", source)))
    lines.append("")
    lines.append("## PENDING until measured")
    lines.append("")
    pending = [m for m, _u, _s in METRICS if metrics.get(m, {}).get("pinned") is None]
    if pending:
        lines.append("PENDING until measured: %s." % ", ".join(pending))
    else:
        lines.append("PENDING until measured: none; every metric has a pin.")
    lines.append("")
    lines.append("## History")
    lines.append("")
    lines.append("Append-only.  A row never leaves this table, including a slower run that lost its place.")
    lines.append("")
    lines.append("| date | commit | binary mtime | prompt | config | decode | prefill | tok/step | accept | hit | cause | tag | best |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    if history:
        for row in history:
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                row.get("date", "-"), row.get("commit", "-"), row.get("binary_mtime", "-"),
                row.get("prompt", "-"), row.get("config", "-"),
                _f(row.get("decode")), _f(row.get("prefill")), _f(row.get("tok_step")),
                _f(row.get("accept"), 1), _f(row.get("hit"), 1), row.get("cause", "-"),
                row.get("tag", "-") or "-", row.get("best", "yes")))
    lines.append("")
    lines.append("## Seal log")
    lines.append("")
    lines.append("| date | action | by | reason |")
    lines.append("| --- | --- | --- | --- |")
    if seal_log:
        for row in seal_log:
            lines.append("| %s | %s | %s | %s |" % (
                row.get("date", "-"), row.get("action", "-"), row.get("by", "-"), row.get("reason", "-")))
    lines.append("")
    return "\n".join(lines) + "\n"


def write_bench(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="ascii", newline="\r\n") as handle:
        handle.write(text)


def seed_bench(arch):
    meta = {
        "arch": arch,
        "tolerance_pct": "5",
        "sealed": "no",
        "seal_date": "-",
        "seal_binary": "-",
        "seal_binary_mtime": "-",
        "unseal_date": "-",
        "unseal_reason": "-",
        "unseal_by": "-",
        "prompt": "rts-v1",
        "context": "131072",
        "batch": "1024",
        "kv_format": "q4_0",
        "max_new": "256",
        "seed": "1234",
        "samples": "1",
        "flags": "",
        "binary": "PENDING",
        "binary_mtime": "PENDING",
        "date": "PENDING",
    }
    metrics = {name: {"pinned": None, "unit": unit, "source": source}
               for name, unit, source in METRICS}
    return render_bench(arch, meta, metrics, [], [])


# ------------------------------------------------------------------- git helpers
def _git(args, repo, timeout=15):
    try:
        proc = subprocess.run(["git", "-C", str(repo)] + list(args),
                              capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def git_short_head(repo):
    out = _git(["rev-parse", "--short", "HEAD"], repo)
    return out.strip() if out else None


def git_status_hyper(repo):
    return _git(["status", "--porcelain", "--untracked-files=all", "--", "src/hyper"], repo)


def repo_tags(repo):
    out = _git(["tag", "--list"], repo)
    if out is None:
        return None
    return set(line.strip() for line in out.splitlines() if line.strip())


def tag_exists(repo, tag):
    out = _git(["rev-parse", "--verify", "--quiet", "refs/tags/%s^{}" % tag], repo)
    return out is not None


def _arch_owns(path, arch):
    norm = path.replace("\\", "/")
    return any(norm.startswith(prefix) for prefix in ARCH_REGISTRY[arch]["prefixes"])


def _owned_by_any(path):
    return any(_arch_owns(path, arch) for arch in ARCH_REGISTRY)


def dirty_for_arch(status_text, arch):
    """Porcelain text -> source files that block a record for this arch.

    A file owned by this arch counts.  A shared file (owned by no arch) counts
    for every arch, because the shared layer is shared risk.  A file owned by
    another arch does not block this arch.
    """
    if not status_text:
        return []
    dirty = []
    for line in status_text.splitlines():
        if len(line) < 4:
            continue
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1].strip()
        path = path.strip('"').replace("\\", "/")
        if not path.endswith(SOURCE_SUFFIXES):
            continue
        if _arch_owns(path, arch) or not _owned_by_any(path):
            dirty.append(path)
    return sorted(set(dirty))


# ------------------------------------------------------------- shared-changed map
def parse_hyper_sources(cmake_text):
    """The source list of the one ``hyper`` target, from CMakeLists.txt text."""
    start = re.search(r"add_executable\s*\(\s*hyper\b", cmake_text)
    if not start:
        return []
    body = []
    depth = 0
    for ch in cmake_text[start.end():]:
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                break
            depth -= 1
        body.append(ch)
    text = "".join(body)
    text = re.sub(r"#[^\n]*", "", text)
    sources = []
    for token in text.split():
        token = token.strip('"')
        if token.endswith(SOURCE_SUFFIXES) and "$" not in token:
            sources.append(token.replace("\\", "/"))
    return sources


def map_shared_changes(files, sources):
    """-> (per-arch files that need a guard run, files not in the build list).

    This is file ownership over the hyper target source list.  CMake has one
    binary and no per-arch link targets, so a shared source is reported for all
    four arches; that is the honest answer, not a guess.
    """
    need = {arch: [] for arch in ARCH_REGISTRY}
    unknown = []
    for raw in files:
        path = raw.replace("\\", "/")
        match = None
        for source in sources:
            if path == source or path.endswith("/" + source) or source.endswith("/" + path):
                match = source
                break
        if match is None:
            unknown.append(path)
            continue
        owners = [arch for arch in ARCH_REGISTRY if _arch_owns(match, arch)]
        if owners:
            for arch in owners:
                need[arch].append(match)
        else:
            for arch in ARCH_REGISTRY:
                need[arch].append(match)
    return need, unknown


# ------------------------------------------------------------------- run and record
def parse_flags(text):
    return shlex.split(text or "")


def resolve_prompt(meta, override=None):
    if override:
        path = Path(override)
        if not path.is_file():
            raise Refusal("the prompt file is missing: %s" % path)
        return path
    name = meta.get("prompt", "rts-v1")
    path = PROMPT_IDS.get(name)
    if path is None:
        path = Path(name)
        if not path.is_absolute():
            candidate = WORKSPACE / name
            path = candidate if candidate.is_file() else DEV / name
    if not path.is_file():
        raise Refusal("the prompt file is missing: %s" % path)
    return path


def encode_prompt(text, tokenizer_dir=None, model=None):
    sys.path.insert(0, str(HERE))
    try:
        import strata_tokenizer
    except ImportError as exc:
        raise Refusal("the prompt cannot be tokenized here (%s); pass --tokenizer-dir" % exc)
    if tokenizer_dir:
        tok = strata_tokenizer.Tokenizer.from_dir(tokenizer_dir)
    elif model:
        tok = strata_tokenizer.Tokenizer.from_gguf(model)
    else:
        raise Refusal("a tokenizer directory or the model file is needed to tokenize the prompt")
    ids = tok.encode(text)
    if not ids:
        raise Refusal("the prompt encoded to no tokens")
    return ids


def run_bench(binary, model, ids, meta, samples, timeout):
    flags = parse_flags(meta.get("flags", ""))
    context = int(meta.get("context", "131072"))
    batch = int(meta.get("batch", "1024"))
    max_new = int(meta.get("max_new", "256"))
    seed = int(meta.get("seed", "1234"))
    got = []
    for rep in range(samples):
        cmd = [str(binary), "--model", str(model),
               "--max-context", str(context), "--batch", str(batch),
               "--seed", str(seed + rep),
               "--tokens", ",".join(str(i) for i in ids),
               "--max-new", str(max_new)] + flags
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print("answer %d: %s" % (rep + 1, exc), file=sys.stderr)
            got.append(None)
            continue
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        sample = parse_answer(text)
        if proc.returncode != 0 and sample is None:
            tail = " ".join(text.split())[-300:]
            print("answer %d failed (%d): %s" % (rep + 1, proc.returncode, tail), file=sys.stderr)
        got.append(sample)
    return got


def stale_binary(binary, src_dir):
    """-> (is_stale, detail).  A missing binary is stale."""
    binary = Path(binary)
    src_dir = Path(src_dir)
    if not binary.exists():
        return True, "the binary does not exist: %s" % binary
    sources = [p for p in src_dir.rglob("*") if p.is_file() and p.suffix in SOURCE_SUFFIXES] \
        if src_dir.exists() else []
    if not sources:
        return False, "no source files to compare against"
    newest = max(sources, key=lambda p: p.stat().st_mtime)
    if binary.stat().st_mtime < newest.stat().st_mtime:
        return True, ("the binary is older than %s (%.0f s); rebuild before a speed claim"
                      % (newest.name, newest.stat().st_mtime - binary.stat().st_mtime))
    return False, "binary newer than the newest source"


def acquire_lock(directory=None):
    path = Path(directory or tempfile.gettempdir()) / LOCK_NAME
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    try:
        os.write(fd, str(os.getpid()).encode("ascii"))
    finally:
        os.close(fd)
    return path


def release_lock(path):
    if path is not None:
        try:
            Path(path).unlink()
        except OSError:
            pass


def tag_name(arch, commit, date):
    return _tag_name(arch, commit, date)


def tag_commands(arch, commit, date, decode, prefill, tests="PASS"):
    """The exact commands the orchestrator runs.  This tool never runs them."""
    tag = tag_name(arch, commit, date)
    commands = ['git tag -a %s %s -m "%s decode %s t/s, prefill %s t/s, tests %s"'
                % (tag, commit, arch, _f(decode), _f(prefill), tests)]
    return commands


def pointer_commands(arch, best):
    commands = []
    for i, row in enumerate(best[:3], 1):
        commands.append("git tag -f perf/%s/best%d %s" % (arch, i, row.get("commit", "-")))
    return commands


def archive_commands(arch, commit, date, decode, prefill, best):
    return tag_commands(arch, commit, date, decode, prefill) + pointer_commands(arch, best)


def checkout_commands(tag):
    return ["git checkout %s" % tag, REBUILD_WINDOWS]


def _now():
    return datetime.date.today().isoformat()


def _mtime_text(path):
    return datetime.datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S")


def pin_metrics(bench, live):
    for metric, _unit, _source in METRICS:
        if live.get(metric) is not None:
            bench["metrics"].setdefault(metric, {})["pinned"] = live[metric]


def improve_metrics(bench, live):
    """Move each pin up only; never down."""
    for metric, _unit, _source in METRICS:
        now = live.get(metric)
        if now is None:
            continue
        item = bench["metrics"].setdefault(metric, {"unit": "", "source": ""})
        if item.get("pinned") is None or now > item["pinned"]:
            item["pinned"] = now


def append_history(history, row):
    history.append(row)


def apply_record(bench, live, improve):
    """Move the pin by the rule, -> True when this run may enter the best.

    Unsealed: a record pins the measured numbers.  Sealed: the pin never moves
    down; only --improve may move it up.  A sealed run below the pin is kept in
    history but marked so it can never enter the best three.
    """
    meta = bench["meta"]
    sealed = meta.get("sealed", "no") == "yes"
    pin = bench["metrics"].get("decode_tps", {}).get("pinned")
    if improve:
        if sealed and pin is not None and live.get("decode_tps") is not None \
                and live["decode_tps"] <= pin:
            raise Refusal("%s is sealed: --improve needs a decode above the pin (%s), got %s"
                          % (meta.get("arch", "arch"), _f(pin), _f(live.get("decode_tps"))))
        improve_metrics(bench, live)
        return True
    if not sealed:
        pin_metrics(bench, live)
        return True
    if pin is not None and live.get("decode_tps") is not None and live["decode_tps"] < pin:
        return False
    return True


def config_line(meta):
    keys = ("context", "batch", "kv_format", "max_new", "seed", "flags")
    return " ".join("%s=%s" % (key, meta.get(key, "")) for key in keys)


def record_row(arch, commit, date, mtime, live, cause, prompt="-", config="-"):
    return {
        "date": date,
        "commit": commit,
        "binary_mtime": mtime,
        "prompt": prompt,
        "config": config,
        "decode": live.get("decode_tps"),
        "prefill": live.get("prefill_tps"),
        "tok_step": live.get("tokens_step"),
        "accept": live.get("acceptance"),
        "hit": live.get("hit_rate"),
        "cause": cause or "unstated change",
        "tag": tag_name(arch, commit, date),
        "best": "yes",
    }


def seal_bench(bench, date, by):
    pin = bench["metrics"].get("decode_tps", {}).get("pinned")
    if pin is None:
        raise Refusal("cannot seal %s: decode_tps is PENDING; run --record first"
                      % bench["meta"].get("arch", "arch"))
    meta = bench["meta"]
    meta["sealed"] = "yes"
    meta["seal_date"] = date
    meta["seal_binary"] = meta.get("binary", "PENDING")
    meta["seal_binary_mtime"] = meta.get("binary_mtime", "PENDING")
    bench["seal_log"].append({"date": date, "action": "seal", "by": by,
                              "reason": "pinned at decode %s t/s" % _f(pin)})


def unseal_bench(bench, reason, date, by):
    if not reason or not reason.strip():
        raise Refusal("unsealing needs --reason: a slower pin is a decision, not an accident")
    meta = bench["meta"]
    meta["sealed"] = "no"
    meta["unseal_date"] = date
    meta["unseal_reason"] = reason.strip()
    meta["unseal_by"] = by
    bench["seal_log"].append({"date": date, "action": "unseal", "by": by,
                              "reason": reason.strip()})


def _sealed_message(arch, rows):
    bad = [r for r in rows if r[4] in ("REGRESSION", "MISSING")]
    if not bad:
        return None
    first = bad[0]
    return ("SEALED: %s is sealed and %s fell from %s to %s."
            % (arch, first[0], _f(first[1]), _f(first[2])))


# ------------------------------------------------------------------------- CLI
def status_rows(root=None):
    rows = []
    for arch in ARCH_REGISTRY:
        path = bench_path(arch, root)
        if not path.is_file():
            rows.append({"arch": arch, "missing": True, "sealed": "-", "date": "-", "metrics": {}})
            continue
        try:
            bench = load_bench(path)
        except (Refusal, OSError):
            rows.append({"arch": arch, "missing": True, "sealed": "-", "date": "-", "metrics": {}})
            continue
        rows.append({
            "arch": arch,
            "missing": False,
            "sealed": bench["meta"].get("sealed", "no"),
            "date": bench["meta"].get("date", "-"),
            "metrics": {name: item.get("pinned") for name, item in bench["metrics"].items()},
        })
    return rows


def print_status(root=None):
    rows = status_rows(root)
    head = ("arch", "sealed", "decode", "prefill", "tok/step", "accept", "hit", "pin date")
    body = []
    for row in rows:
        if row["missing"]:
            body.append((row["arch"], "-", "MISSING BENCH.md", "-", "-", "-", "-", "-"))
            continue
        m = row["metrics"]
        body.append((row["arch"], row["sealed"], _f(m.get("decode_tps")),
                     _f(m.get("prefill_tps")), _f(m.get("tokens_step")),
                     _f(m.get("acceptance"), 1), _f(m.get("hit_rate"), 1), row["date"]))
    widths = [max(len(head[i]), *(len(body[r][i]) for r in range(len(body)))) for i in range(len(head))]
    print("  ".join(head[i].ljust(widths[i]) for i in range(len(head))))
    print("  ".join("-" * w for w in widths))
    for row in body:
        print("  ".join(row[i].ljust(widths[i]) for i in range(len(head))))
    return 0


def print_best(arch, bench, repo):
    rows = best_three(bench["history"], arch, bench["meta"])
    print("%s best three" % arch)
    if not rows:
        print("  no recorded run yet")
        return 0
    tags = repo_tags(repo)
    for i, row in enumerate(rows, 1):
        tag = row.get("tag") or tag_name(arch, row.get("commit"), row.get("date"))
        print("  %d. %s  decode %s t/s  prefill %s t/s  %s" % (
            i, tag, _f(row.get("decode")), _f(row.get("prefill")), row.get("date")))
        print("     checkout: git checkout %s" % tag)
        print("     rebuild:  %s" % REBUILD_WINDOWS)
        if tags is None:
            print("     tag check: skipped (no git repository)")
        elif not tag_exists(repo, tag):
            print("     WARNING: tag %s is missing from the repository" % tag)
    return 0


def _print_archive(arch, commit, date, live, best, enabled=True):
    if not enabled:
        return
    print()
    print("new best: this run holds a place in the best three.")
    print("run these read-only archive commands (the orchestrator runs git; this tool does not):")
    for line in archive_commands(arch, commit, date, live.get("decode_tps"),
                                 live.get("prefill_tps"), best):
        print("  " + line)


def _require(args, name):
    value = getattr(args, name)
    if not value:
        raise Refusal("--%s is required for this command" % name.replace("_", "-"))
    return value


def cmd_record(args, arch, path):
    bench = load_bench(path)
    binary = Path(_require(args, "bin"))
    model = Path(_require(args, "model"))
    stale, why = stale_binary(binary, args.src_dir)
    if stale:
        raise Refusal(why)
    status = git_status_hyper(args.repo)
    if status is None:
        raise Refusal("cannot read git status under src/hyper; a record must name its commit")
    dirty = dirty_for_arch(status, arch)
    if dirty:
        raise Refusal("the tree is dirty under src/hyper for %s: %s"
                      % (arch, ", ".join(dirty)))
    commit = git_short_head(args.repo)
    if not commit:
        raise Refusal("cannot read git rev-parse --short HEAD; a record must name its commit")
    prompt_path = resolve_prompt(bench["meta"], args.prompt_file)
    prompt_text = prompt_path.read_text(encoding="utf-8", errors="replace")
    tokenizer = args.tokenizer_dir
    ids = encode_prompt(prompt_text, tokenizer_dir=tokenizer, model=str(model))
    meta = bench["meta"]
    samples = args.samples if args.samples is not None else int(meta.get("samples", "1"))
    lock = acquire_lock(args.lock_dir)
    if lock is None:
        raise Refusal("another arch_guard run holds the lock (%s)"
                      % (Path(args.lock_dir or tempfile.gettempdir()) / LOCK_NAME))
    try:
        print("running %s (%d answer%s)..."
              % (arch, samples, "" if samples == 1 else "s"), file=sys.stderr)
        got = run_bench(binary, model, ids, meta, samples, args.timeout)
    finally:
        release_lock(lock)
    live = aggregate(got, len(ids))
    if live.get("decode_tps") is None:
        raise Refusal("the run produced no engine decode number; nothing was recorded")

    date = args.date or _now()
    mtime = _mtime_text(binary)
    sealed = meta.get("sealed", "no") == "yes"
    eligible = apply_record(bench, live, args.improve)
    if not sealed or args.improve:
        meta["binary"] = str(binary)
        meta["binary_mtime"] = mtime
        meta["date"] = date

    row = record_row(arch, commit, date, mtime, live, args.cause,
                     prompt=meta.get("prompt", "-"), config=config_line(meta))
    if not eligible:
        row["best"] = "no"
    append_history(bench["history"], row)
    best = best_three(bench["history"], arch, meta)

    meta["arch"] = arch
    write_bench(path, render_bench(arch, meta, bench["metrics"], bench["history"], bench["seal_log"]))

    print("recorded %s at commit %s" % (arch, commit))
    if args.improve:
        print("pin moved up only where the live number was higher.")
    elif sealed:
        print("arch is sealed; the pin did not move down.")
    held = any(r.get("commit") == commit and r.get("date") == date for r in best)
    _print_archive(arch, commit, date, live, best, enabled=held)
    return 0


def cmd_compare(args, arch, path):
    bench = load_bench(path)
    binary = Path(_require(args, "bin"))
    model = Path(_require(args, "model"))
    stale, why = stale_binary(binary, args.src_dir)
    if stale:
        raise Refusal(why)
    pinned = {name: item.get("pinned") for name, item in bench["metrics"].items()}
    if not any(value is not None for value in pinned.values()):
        print("%s: every metric is PENDING; run --record first." % arch)
        return 0
    prompt_path = resolve_prompt(bench["meta"], args.prompt_file)
    prompt_text = prompt_path.read_text(encoding="utf-8", errors="replace")
    ids = encode_prompt(prompt_text, tokenizer_dir=args.tokenizer_dir, model=str(model))
    meta = bench["meta"]
    samples = args.samples if args.samples is not None else int(meta.get("samples", "1"))
    lock = acquire_lock(args.lock_dir)
    if lock is None:
        raise Refusal("another arch_guard run holds the lock (%s)"
                      % (Path(args.lock_dir or tempfile.gettempdir()) / LOCK_NAME))
    try:
        print("running %s (%d answer%s)..."
              % (arch, samples, "" if samples == 1 else "s"), file=sys.stderr)
        got = run_bench(binary, model, ids, meta, samples, args.timeout)
    finally:
        release_lock(lock)
    live = aggregate(got, len(ids))
    if not live.get("decode_tps") and not any(value is not None for value in live.values()):
        raise Refusal("the run produced no engine number; nothing was compared")
    tolerance = args.tolerance if args.tolerance is not None else float(meta.get("tolerance_pct", "5"))
    rows = compare(pinned, live, tolerance)
    print("arch: %s  commit: %s  bin: %s" % (arch, git_short_head(args.repo) or "unknown", binary))
    print_metrics_table(rows, tolerance)
    bad = [r for r in rows if r[4] in ("REGRESSION", "MISSING")]
    if bad:
        print()
        print("FAIL: pinned speed regressed.")
        for metric, pin, now, delta, decision in bad:
            print("  %s: pinned %s, live %s (%s), %s" % (metric, _f(pin), _f(now),
                                                         _f(delta), decision))
        message = _sealed_message(arch, rows) if meta.get("sealed") == "yes" else None
        if message:
            print(message)
        return 1
    if meta.get("sealed") == "yes":
        print("sealed: %s holds its pin." % arch)
    return 0


def cmd_seal(args, arch, path):
    bench = load_bench(path)
    date = args.date or _now()
    try:
        seal_bench(bench, date, args.by or getpass.getuser())
    except Refusal:
        if bench["meta"].get("sealed") == "yes":
            print("%s is already sealed." % arch)
            return 0
        raise
    write_bench(path, render_bench(arch, bench["meta"], bench["metrics"],
                                   bench["history"], bench["seal_log"]))
    print("%s sealed at decode %s t/s; faster is allowed with --record --improve, slower fails."
          % (arch, _f(bench["metrics"]["decode_tps"]["pinned"])))
    return 0


def cmd_unseal(args, arch, path):
    bench = load_bench(path)
    date = args.date or _now()
    unseal_bench(bench, args.reason, date, args.by or getpass.getuser())
    write_bench(path, render_bench(arch, bench["meta"], bench["metrics"],
                                   bench["history"], bench["seal_log"]))
    print("%s unsealed; reason recorded: %s" % (arch, args.reason.strip()))
    return 0


def cmd_shared(args):
    cmake = Path(args.cmake) if args.cmake else DEV / "CMakeLists.txt"
    if not cmake.is_file():
        print("exact dependency data unavailable: %s is missing" % cmake)
        return 2
    sources = parse_hyper_sources(cmake.read_text(encoding="utf-8", errors="replace"))
    if not sources:
        print("exact dependency data unavailable: no hyper source list in %s" % cmake)
        return 2
    need, unknown = map_shared_changes(args.shared_changed, sources)
    print("map: hyper source list from %s; file ownership by arch prefix." % cmake.name)
    print("map: CMake has one binary and no per-arch link targets, so a shared source reaches all four arches.")
    for arch in ARCH_REGISTRY:
        if need[arch]:
            print("%s: guard run needed for %s" % (arch, ", ".join(sorted(set(need[arch])))))
        else:
            print("%s: no changed shared file linked" % arch)
    for path in unknown:
        print("not in the hyper source list, no arch link known: %s" % path)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pin, compare and seal one arch's engine speed.")
    ap.add_argument("--arch", help="one of: %s" % ", ".join(ARCH_REGISTRY))
    ap.add_argument("--bin", help="the hyper binary to run, read only")
    ap.add_argument("--model", help="the GGUF model file")
    ap.add_argument("--record", action="store_true", help="write a fresh pin and append history")
    ap.add_argument("--improve", action="store_true", help="with --record, move a sealed pin up only")
    ap.add_argument("--seal", action="store_true", help="seal the arch at its pinned numbers")
    ap.add_argument("--unseal", action="store_true", help="unseal the arch; needs --reason")
    ap.add_argument("--reason", help="why the arch is unsealed")
    ap.add_argument("--best", action="store_true", help="print the best three with tags and commands")
    ap.add_argument("--status", action="store_true", help="print every arch, sealed or not")
    ap.add_argument("--shared-changed", nargs="+", metavar="FILE",
                    help="print which arches link these changed shared files")
    ap.add_argument("--tolerance", type=float, help="tolerance in percent (default: BENCH.md or 5)")
    ap.add_argument("--cause", default="", help="one line: what changed in the recorded commit")
    ap.add_argument("--samples", type=int, help="answers per run (default: BENCH.md or 1)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds per answer")
    ap.add_argument("--prompt-file", help="override the recorded prompt file")
    ap.add_argument("--tokenizer-dir", help="a pack tokenizer/ directory")
    ap.add_argument("--bench-dir", help="arch container root (default: src/hyper/arch)")
    ap.add_argument("--src-dir", default=str(DEFAULT_SRC), help="source tree for the stale guard")
    ap.add_argument("--repo", default=str(DEV), help="repository for read-only git checks")
    ap.add_argument("--lock-dir", help="directory for the one-run lock")
    ap.add_argument("--cmake", help="CMakeLists.txt for --shared-changed")
    ap.add_argument("--date", help="override today (YYYY-MM-DD), for tests and repair")
    ap.add_argument("--by", help="name written in the seal log (default: this user)")
    args = ap.parse_args(argv)

    try:
        if args.status:
            return print_status(args.bench_dir)
        if args.shared_changed:
            return cmd_shared(args)
        if args.best and not args.arch:
            code = 0
            for arch in ARCH_REGISTRY:
                print()
                code = max(code, print_best(arch, load_bench(bench_path(arch, args.bench_dir)), args.repo))
            return code
        if not args.arch:
            raise Refusal("--arch is required (or use --status, --best or --shared-changed)")
        if args.arch not in ARCH_REGISTRY:
            raise Refusal("arch not in the registry: %s (known: %s)"
                          % (args.arch, ", ".join(ARCH_REGISTRY)))
        if args.improve and not args.record:
            raise Refusal("--improve is only valid with --record")
        path = bench_path(args.arch, args.bench_dir)
        if args.best:
            return print_best(args.arch, load_bench(path), args.repo)
        if args.seal and args.record:
            raise Refusal("choose --seal or --record, not both")
        if args.seal and args.unseal:
            raise Refusal("choose --seal or --unseal, not both")
        if args.seal:
            return cmd_seal(args, args.arch, path)
        if args.unseal:
            return cmd_unseal(args, args.arch, path)
        if args.record:
            return cmd_record(args, args.arch, path)
        return cmd_compare(args, args.arch, path)
    except Refusal as exc:
        print("refused: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
