#!/usr/bin/env python3
"""One command for a same-binary A/B of the Qwen4 engine clock.

Why this exists.  Speed claims used to depend on hand-run commands, so the numbers were not
comparable: a different prompt, a different seed or a different build could move the result
more than the flag under test.  This tool runs every arm against the same model file, the same
prompt, the same context and the same seed, in sequence, and prints the engine's own clock.

    python tools/qwen4_ab.py --bin <hyper.exe> --model <model.gguf> \
        --arm baseline --arm "+mtp-guesses=5" --samples 8

Rules this tool keeps:

* An arm is a flag set.  ``--arm baseline`` adds no flags; ``--arm "+mtp-guesses=5"`` adds
  ``--mtp-guesses 5``.  Arms run one after another, never at the same time.
* The prompt is the archived RTS prompt when it exists, or ``--prompt-file``.  A missing prompt
  is refused; this tool never writes one of its own.
* The clock is the engine's: ``sum(dec_tok)/sum(dec_ms)`` from ``TEL reqend`` when the build
  prints it, else the engine's per-request line.  Wall time is never turned into a token rate.
* ``--samples`` answers per arm (default 8) give median, p10 and p90.  A difference is called
  only when the medians clear ``--band`` percent (default 5).  Otherwise it is a TIE.
* Every arm runs with ``STRATA_SPEC_FIXED=1`` and ``STRATA_FREEZE_EXPERTS=1``.  Without both, the
  speculative policy picks its windows from measured milliseconds and the same binary, prompt and
  seed diverge, so a mixed pair is not a comparison.  A caller who sets either to another value is
  refused before any arm runs.
* ``--live-experts`` is the explicit opt-in for an expert-cache arm: both variables are removed, so
  the resident set moves during the run.  The answer text may then differ slightly between arms;
  the verdict is still the engine clock only, and the header says so.
* The result header names the exact build: the binary's mtime and the sha256 of its bytes.
* The binary is opened and run, never written.  A binary older than the newest source under
  ``src/hyper`` is refused (stale-binary guard), as is a run without a model, or a second
  concurrent run.
* Missing engine fields stay PENDING.  Nothing is derived from wall time.

Exit codes: 0 report printed, 2 refused before a run, 1 the run itself failed.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
DEFAULT_PROMPT = WORKSPACE / "livetesting" / "prompts" / "archive" / "PROMPTS-2026-10-18-rts-v1.md"
DEFAULT_SRC = WORKSPACE / "dev" / "src" / "hyper"
LOCK_NAME = "qwen4_ab.lock"
FROZEN_VARS = ("STRATA_SPEC_FIXED", "STRATA_FREEZE_EXPERTS")
SOURCE_SUFFIXES = (".cpp", ".cu", ".cuh", ".c", ".hpp", ".h")


# --------------------------------------------------------------------------- log parsing
_TEL_REQEND = re.compile(r"\bTEL\s+reqend\b(.*)$", re.I)
_NUMBER = re.compile(r"([A-Za-z_][\w.-]*)\s*[=:]?\s*(-?\d+(?:\.\d+)?)")

# "strata serve: prompt 120 tokens = 0 reused + 120 read in 40 ms (3000.0 tok/s),
#  256 generated in 3000 ms (85.3 tok/s), drafts accepted 190 of 240"
_SERVE = re.compile(
    r"prompt\s+\d+\s+tokens.*?read\s+in\s+[\d.]+\s*ms\s*\([\d.]+\s*tok/s\)\s*,\s*"
    r"(\d+)\s+generated\s+in\s+([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s\)"
    r"(?:.*?drafts\s+accepted\s+(\d+)\s+of\s+(\d+))?",
    re.I | re.S,
)
# "prompt 120 tokens 3000.0 tok/s, generated 256 tokens 85.30 tok/s (length); ... 190 of 240 guessed tokens right"
_ONCE = re.compile(
    r"generated\s+(\d+)\s+tokens?\s+([\d.]+)\s*tok/s\s*\(([^)]*)\)"
    r".*?(\d+)\s+of\s+(\d+)\s+guessed\s+tokens\s+right",
    re.I | re.S,
)
# "generated 256 tokens in 3000 ms (85.30 tok/s)"
_GENERATED = re.compile(
    r"generated\s+(\d+)\s+tokens?\s+in\s+([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s\)", re.I
)
# "lookup: 41 proposals, 33 accepted (80%), 3.2 tokens/step"
_LOOKUP = re.compile(
    r"lookup:\s*(\d+)\s+proposals,\s*(\d+)\s+accepted\s*\(([\d.]+)%\)"
    r"(?:,\s*([\d.]+)\s+tokens?/step)?",
    re.I,
)
# "3.2 tokens/step", when the lookup line is older or partial
_TOKENS_STEP = re.compile(r"([\d.]+)\s+tokens?/step", re.I)
# "experts from VRAM 91.0%": the expert cache's hit rate, printed by the one-shot line
_EXPERT_HIT = re.compile(r"experts\s+from\s+VRAM\s+([\d.]+)\s*%", re.I)


def _num(text):
    return float(text) if "." in text else int(text)


def _accept_pct(acceptance):
    return None if acceptance is None else float(acceptance) * 100.0


def parse_lookup(line):
    """One "lookup: ... proposals ... accepted ... tokens/step" line -> its fields, or None.

    ``tokens_step`` and ``accepted_per_round`` are the same printed ratio; both names exist because
    the log and the bench table use different words for it.
    """
    m = _LOOKUP.search(line)
    if m:
        offered, accepted, pct, per_step = m.groups()
        value = float(per_step) if per_step is not None else None
        return {
            "offered": int(offered),
            "accepted": int(accepted),
            "accept_pct": float(pct),
            "tokens_step": value,
            "accepted_per_round": value,
        }
    m = _TOKENS_STEP.search(line)
    if m:
        value = float(m.group(1))
        return {
            "offered": None,
            "accepted": None,
            "accept_pct": None,
            "tokens_step": value,
            "accepted_per_round": value,
        }
    return None


def parse_tel_reqend(line):
    """One TEL reqend line -> a sample dict, or None when the line is not one.

    Accepts "key=value" and "key value" pairs, because the archived builds show both.  The
    clock is the printed dec_tok/dec_ms, never a wall clock.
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
    accepted = fields.get("draft_ok", fields.get("draft_accepted", fields.get("accepted")))
    offered = fields.get("draft_n", fields.get("draft_offered", fields.get("offered")))
    hit_rate = fields.get("hit_rate", fields.get("expert_hit", fields.get("hit_pct")))
    return {
        "tps": float(dec_tok) / float(dec_ms) * 1000.0,
        "dec_tok": int(dec_tok),
        "dec_ms": float(dec_ms),
        "acceptance": acceptance,
        "accept_pct": _accept_pct(acceptance),
        "accepted": int(accepted) if accepted is not None else None,
        "offered": int(offered) if offered is not None else None,
        "tokens_step": float(tokens_step) if tokens_step is not None else None,
        "accepted_per_round": float(tokens_step) if tokens_step is not None else None,
        "hit_rate": float(hit_rate) if hit_rate is not None else None,
        "source": "TEL reqend",
    }


def parse_engine_line(line):
    """One engine per-request line -> a sample dict, or None.

    Handles the serve line ("generated N in M ms (R tok/s)"), the one-shot line
    ("generated N tokens R tok/s (...)") and the bare "generated N tokens in M ms" form.
    The rate is the one the engine printed; it is not recomputed from a client clock.
    """
    m = _SERVE.search(line)
    if m:
        generated, _ms, rate, accepted, offered = m.groups()
        acceptance = (float(accepted) / float(offered)) if accepted and offered and int(offered) else None
        return {
            "tps": float(rate),
            "dec_tok": int(generated),
            "acceptance": acceptance,
            "accept_pct": _accept_pct(acceptance),
            "accepted": int(accepted) if accepted else None,
            "offered": int(offered) if offered else None,
            "tokens_step": None,
            "accepted_per_round": None,
            "hit_rate": None,
            "source": "engine line",
        }
    m = _ONCE.search(line)
    if m:
        generated, rate, _finish, accepted, offered = m.groups()
        acceptance = (float(accepted) / float(offered)) if offered and int(offered) else None
        hit = _EXPERT_HIT.search(line)
        return {
            "tps": float(rate),
            "dec_tok": int(generated),
            "acceptance": acceptance,
            "accept_pct": _accept_pct(acceptance),
            "accepted": int(accepted),
            "offered": int(offered),
            "tokens_step": None,
            "accepted_per_round": None,
            "hit_rate": float(hit.group(1)) if hit else None,
            "source": "engine line",
        }
    m = _GENERATED.search(line)
    if m:
        generated, _ms, rate = m.groups()
        hit = _EXPERT_HIT.search(line)
        return {
            "tps": float(rate),
            "dec_tok": int(generated),
            "acceptance": None,
            "accept_pct": None,
            "accepted": None,
            "offered": None,
            "tokens_step": None,
            "accepted_per_round": None,
            "hit_rate": float(hit.group(1)) if hit else None,
            "source": "engine line",
        }
    return None


def parse_answer(text):
    """The whole output of one answer -> one sample dict, or None.

    TEL reqend wins when present.  The per-request line is the fallback.  The repeat lookup's
    counts and tokens/step, and the expert hit rate, are attached when printed; a field the engine
    did not print stays None and is reported as PENDING.
    """
    lines = text.splitlines()
    telems = [parse_tel_reqend(line) for line in lines]
    telems = [s for s in telems if s is not None]
    if telems:
        # The engine clock is the sum, not an average of per-request rates: a short request
        # must not weigh as much as a long one.
        dec_tok = sum(s["dec_tok"] for s in telems)
        dec_ms = sum(s["dec_ms"] for s in telems)
        last = telems[-1]
        sample = {
            "tps": (float(dec_tok) / dec_ms * 1000.0) if dec_ms > 0 else None,
            "dec_tok": dec_tok,
            "dec_ms": dec_ms,
            "acceptance": last["acceptance"],
            "accept_pct": last["accept_pct"],
            "accepted": last["accepted"],
            "offered": last["offered"],
            "tokens_step": last["tokens_step"],
            "accepted_per_round": last["accepted_per_round"],
            "hit_rate": last["hit_rate"],
            "source": "TEL reqend",
        }
        _attach_lookup(sample, lines)
        return sample
    engine = None
    for line in lines:
        got = parse_engine_line(line)
        if got is not None:
            engine = got
    if engine is not None:
        _attach_lookup(engine, lines)
        return engine
    return None


def _attach_lookup(sample, lines):
    """Fill the lookup's counts and tokens/step from its line when the main line lacks them.

    A main line's own acceptance (MTP drafts) outranks the repeat lookup's, because the two count
    different proposals; the lookup then contributes only its tokens/step.
    """
    for line in lines:
        got = parse_lookup(line)
        if got is None:
            continue
        keys = ["tokens_step", "accepted_per_round"]
        if sample.get("acceptance") is None:
            keys += ["accepted", "offered", "accept_pct"]
        for key in keys:
            if sample.get(key) is None and got.get(key) is not None:
                sample[key] = got[key]


# --------------------------------------------------------------------------- statistics and verdict
def percentile(values, p):
    """Linear-interpolated percentile, 0 <= p <= 100.  Empty input returns None."""
    ordered = sorted(values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return float(ordered[0])
    at = (len(ordered) - 1) * (float(p) / 100.0)
    lo = int(at)
    hi = min(lo + 1, len(ordered) - 1)
    frac = at - lo
    return float(ordered[lo]) * (1.0 - frac) + float(ordered[hi]) * frac


def verdict(baseline_median, arm_median, band=5.0):
    """WIN above +band, LOSS below -band, TIE inside it, PENDING without two medians."""
    if baseline_median is None or arm_median is None:
        return "PENDING"
    if baseline_median <= 0:
        return "PENDING"
    delta = (arm_median - baseline_median) / baseline_median * 100.0
    if abs(delta) <= band:
        return "TIE"
    return "WIN" if delta > band else "LOSS"


# --------------------------------------------------------------------------- guards
def stale_binary(binary, src_dir):
    """-> (is_stale, detail).  A missing binary is refused as stale; a missing source tree is not."""
    binary = Path(binary)
    src_dir = Path(src_dir)
    if not binary.exists():
        return True, "the binary does not exist: %s" % binary
    sources = []
    if src_dir.exists():
        sources = [p for p in src_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() in SOURCE_SUFFIXES]
    if not sources:
        return False, "no source under src/hyper to compare against"
    newest = max(sources, key=lambda p: p.stat().st_mtime)
    if binary.stat().st_mtime < newest.stat().st_mtime:
        return True, ("the binary is older than %s (%.0f s); rebuild before a speed claim"
                      % (newest.name, newest.stat().st_mtime - binary.stat().st_mtime))
    return False, "binary newer than the newest source"


def frozen_env(environ=None, live=False):
    """-> the environment every arm runs under.

    Default: both freeze switches are forced to "1".  ``live=True`` (``--live-experts``) removes
    both instead: ``STRATA_SPEC_FIXED=1`` alone makes the engine freeze the experts' split, so a
    live cache needs neither variable set.  In the default mode, a caller value other than "1" is
    refused by name: one frozen arm and one unfrozen arm are not a comparison, so the run must
    stop before the first answer rather than produce a mixed pair.
    """
    env = dict(os.environ if environ is None else environ)
    if live:
        for name in FROZEN_VARS:
            env.pop(name, None)
        return env
    for name in FROZEN_VARS:
        value = env.get(name)
        if value is not None and value != "1":
            raise ValueError("%s is set to %r; every A/B arm needs %s=1, so a mixed pair is "
                             "refused" % (name, value, name))
    for name in FROZEN_VARS:
        env[name] = "1"
    return env


def binary_info(binary):
    """-> the exact build's path, size, mtime (raw and readable) and sha256 of its bytes."""
    path = Path(binary)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    stat = path.stat()
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        "mtime_text": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
        "sha256": digest.hexdigest(),
    }


def header_text(info, env, live=False):
    """The result header: the freeze pair (or the live notice) and the exact build a result names."""
    lines = [
        "binary: %s" % info["path"],
        "binary mtime: %s (%.0f), size %d bytes"
        % (info["mtime_text"], info["mtime"], info["size"]),
        "binary sha256: %s" % info["sha256"],
    ]
    if live:
        lines.append("expert cache: LIVE (--live-experts) - the resident set moves during the run, "
                     "so answer text may differ slightly between arms; the verdict is the engine "
                     "clock only")
    else:
        lines.append("frozen pair: STRATA_SPEC_FIXED=%s STRATA_FREEZE_EXPERTS=%s"
                     % (env.get("STRATA_SPEC_FIXED"), env.get("STRATA_FREEZE_EXPERTS")))
    return "\n".join(lines)


def acquire_lock(directory=None):
    """-> lock Path, or None when another run holds it.  A lock file is not a shared-state store."""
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


# --------------------------------------------------------------------------- arms
def _arm_flags(text):
    """Turn "mtp-guesses=5 window 12 --no-draft" into ["--mtp-guesses", "5", "--window", "12", "--no-draft"]."""
    flags = []
    for token in shlex.split(text):
        if token.startswith("-"):
            flags.append(token)
        elif "=" in token:
            key, value = token.split("=", 1)
            flags.extend(["--" + key, value])
        else:
            flags.append(token)
    return flags


def parse_arm(spec):
    """One --arm value -> (name, flags).  A leading '+' means the whole string is the flag set."""
    text = spec.strip()
    if not text:
        raise ValueError("an arm cannot be empty")
    if text.startswith("+"):
        body = text[1:].strip()
        return body, _arm_flags(body)
    parts = text.split(None, 1)
    name = parts[0]
    return name, _arm_flags(parts[1]) if len(parts) > 1 else []


def parse_arms(specs):
    """Return the arms in the order given; duplicates are kept because order is the contract."""
    return [parse_arm(spec) for spec in specs]


# --------------------------------------------------------------------------- prompt and run
def encode_prompt(text, tokenizer_dir=None, model=None):
    """Text -> token ids through the repository tokenizer.  Raises ValueError, never invents ids."""
    sys.path.insert(0, str(HERE))
    try:
        import strata_tokenizer
    except ImportError as exc:  # the tokenizer module is part of this tree, not a new dependency
        raise ValueError("the prompt cannot be tokenized here (%s); pass --tokenizer-dir" % exc)
    if tokenizer_dir:
        tok = strata_tokenizer.Tokenizer.from_dir(tokenizer_dir)
    elif model:
        tok = strata_tokenizer.Tokenizer.from_gguf(model)
    else:
        raise ValueError("a tokenizer directory or the model file is needed to tokenize the prompt")
    ids = tok.encode(text)
    if not ids:
        raise ValueError("the prompt encoded to no tokens")
    return ids


def _default_tokenizer():
    """The qwen4 tokenizer pack when this machine has one; otherwise None (the GGUF is used)."""
    for name in ("qwen4", "qwen4exp"):
        candidate = WORKSPACE / "build" / "HyperStrata-data" / "packs" / name / "tokenizer"
        if candidate.is_dir():
            return candidate
    return None


def _invocation(binary):
    """-> the argv prefix for the binary.  A .py file is the fake engine, run by this interpreter."""
    path = Path(binary)
    if path.suffix.lower() == ".py":
        return [sys.executable, str(path)]
    return [str(path)]


def run_arm(binary, model, ids, arm, args, env=None):
    """Run the arm's N answers in sequence, one fresh process each, and collect samples."""
    _name, flags = arm
    samples = []
    for rep in range(args.samples):
        cmd = _invocation(binary) + [
            "--model", str(model),
            "--max-context", str(args.context),
            "--seed", str(args.seed + rep),
            "--tokens", ",".join(str(i) for i in ids),
            "--max-new", str(args.max_new),
        ] + list(flags)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout,
                                  env=env)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print("arm %s answer %d: %s" % (arm[0], rep + 1, exc), file=sys.stderr)
            samples.append(None)
            continue
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        got = parse_answer(text)
        if proc.returncode != 0 and got is None:
            tail = " ".join(text.split())[-300:]
            print("arm %s answer %d failed (%d): %s"
                  % (arm[0], rep + 1, proc.returncode, tail), file=sys.stderr)
        samples.append(got)
    return samples


def summarize(samples):
    values = [s["tps"] for s in samples if s and s.get("tps") is not None]
    steps = [s["tokens_step"] for s in samples if s and s.get("tokens_step") is not None]
    accepts = [s["acceptance"] for s in samples if s and s.get("acceptance") is not None]
    accept_pcts = [s["accept_pct"] for s in samples if s and s.get("accept_pct") is not None]
    accepted = [s["accepted"] for s in samples if s and s.get("accepted") is not None]
    offered = [s["offered"] for s in samples if s and s.get("offered") is not None]
    hits = [s["hit_rate"] for s in samples if s and s.get("hit_rate") is not None]
    return {
        "n": len(values),
        "median": statistics.median(values) if values else None,
        "p10": percentile(values, 10) if values else None,
        "p90": percentile(values, 90) if values else None,
        "tokens_step": statistics.median(steps) if steps else None,
        "acceptance": statistics.median(accepts) if accepts else None,
        "accept_pct": statistics.median(accept_pcts) if accept_pcts else None,
        "accepted": statistics.median(accepted) if accepted else None,
        "offered": statistics.median(offered) if offered else None,
        "hit_rate": statistics.median(hits) if hits else None,
        "source": next((s["source"] for s in samples if s), None),
    }


def _fmt(value, digits=2):
    """A number, or PENDING when the engine did not print it.  Never a value from wall time."""
    return "PENDING" if value is None else ("%." + str(digits) + "f") % value


def _accept_count(summary):
    if summary["accepted"] is None and summary["offered"] is None:
        return None
    accepted = "-" if summary["accepted"] is None else "%d" % summary["accepted"]
    offered = "-" if summary["offered"] is None else "%d" % summary["offered"]
    return "%s/%s" % (accepted, offered)


def _frozen_label(env):
    if env and all(env.get(name) == "1" for name in FROZEN_VARS):
        return "yes"
    return "NO"


def report(rows, info=None, env=None, live=False):
    """rows: list of (name, summary, verdict).  One stable table, ASCII only.

    The frozen column is the same on every arm by construction; it is printed so a result is
    visibly comparable with another arm.  With ``live=True`` the column reads NO and the header
    says the expert cache moved during the run.
    """
    if info is not None:
        print(header_text(info, env or {}, live=live))
        print()
    head = ("arm", "median t/s", "p10", "p90", "tok/step", "acc", "accept %", "hit %",
            "frozen", "verdict")
    body = []
    for name, s, decision in rows:
        body.append((
            name,
            _fmt(s["median"]),
            _fmt(s["p10"]),
            _fmt(s["p90"]),
            _fmt(s["tokens_step"], 2),
            _accept_count(s) or "PENDING",
            _fmt(s["accept_pct"], 1),
            _fmt(s["hit_rate"], 1),
            _frozen_label(env),
            decision,
        ))
    widths = [max(len(str(head[i])), *(len(str(r[i])) for r in body)) for i in range(len(head))]
    line = "  ".join(str(head[i]).ljust(widths[i]) for i in range(len(head)))
    print(line)
    print("  ".join("-" * w for w in widths))
    for row in body:
        print("  ".join(str(row[i]).ljust(widths[i]) for i in range(len(head))))
    source = next((s["source"] for _n, s, _v in rows if s["source"]), None)
    print()
    print("clock: %s%s" % (source or "none", "; N answers per arm" if source else ""))
    print("notes: a delta inside the band is a TIE; bars are targets, not promises.")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Same-binary Qwen4 A/B on the engine clock.")
    ap.add_argument("--bin", required=True, help="the hyper binary to run, by path (read only)")
    ap.add_argument("--model", help="the GGUF model file every arm shares")
    ap.add_argument("--arm", action="append", default=[],
                    help='an arm: "baseline", "+mtp-guesses=5" or "name --flag value"')
    ap.add_argument("--samples", type=int, default=8, help="answers per arm (default 8)")
    ap.add_argument("--band", type=float, default=5.0, help="noise band in percent (default 5)")
    ap.add_argument("--context", type=int, default=131072, help="max context (default 131072)")
    ap.add_argument("--max-new", type=int, default=256, help="generated tokens per answer")
    ap.add_argument("--seed", type=int, default=1234, help="base seed; answer i uses seed+i")
    ap.add_argument("--prompt-file", default=str(DEFAULT_PROMPT), help="the fixed prompt file")
    ap.add_argument("--tokenizer-dir", default=None, help="a pack tokenizer/ directory")
    ap.add_argument("--src-dir", default=str(DEFAULT_SRC), help="src/hyper for the stale guard")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds per answer")
    ap.add_argument("--lock-dir", default=None, help="directory for the one-run lock")
    ap.add_argument("--live-experts", action="store_true",
                    help="run the arms with the expert cache live (no STRATA_SPEC_FIXED or "
                         "STRATA_FREEZE_EXPERTS); default keeps both freeze switches on")
    args = ap.parse_args(argv)

    if not args.model:
        ap.error("--model is required: there is no run without a model file")
    if not args.arm:
        ap.error("at least one --arm is required")
    try:
        arms = parse_arms(args.arm)
    except ValueError as exc:
        ap.error(str(exc))

    try:
        env = frozen_env(live=args.live_experts)
    except ValueError as exc:
        print("refused: %s" % exc, file=sys.stderr)
        return 2

    binary = Path(args.bin)
    stale, why = stale_binary(binary, args.src_dir)
    if stale:
        print("refused: %s" % why, file=sys.stderr)
        return 2
    info = binary_info(binary)

    prompt_path = Path(args.prompt_file)
    if not prompt_path.is_file():
        print("refused: the prompt file is missing: %s" % prompt_path, file=sys.stderr)
        return 2
    prompt = prompt_path.read_text(encoding="utf-8", errors="replace")
    if not prompt.strip():
        print("refused: the prompt file is empty: %s" % prompt_path, file=sys.stderr)
        return 2

    tokenizer = Path(args.tokenizer_dir) if args.tokenizer_dir else _default_tokenizer()
    try:
        ids = encode_prompt(prompt, tokenizer_dir=tokenizer, model=args.model)
    except Exception as exc:  # noqa: BLE001 - any tokenizer failure is a refusal, not a made-up prompt
        print("refused: %s" % exc, file=sys.stderr)
        return 2

    lock = acquire_lock(args.lock_dir)
    if lock is None:
        print("refused: another qwen4_ab run holds the lock (%s)"
              % (Path(args.lock_dir or tempfile.gettempdir()) / LOCK_NAME), file=sys.stderr)
        return 2

    rows = []
    try:
        baseline = None
        for arm in arms:
            print("running arm %s (%d answers)..." % (arm[0], args.samples), file=sys.stderr)
            samples = run_arm(binary, args.model, ids, arm, args, env=env)
            summary = summarize(samples)
            if baseline is None:
                baseline = summary["median"]
                decision = "BASE"
            else:
                decision = verdict(baseline, summary["median"], args.band)
            rows.append((arm[0], summary, decision))
    finally:
        release_lock(lock)

    report(rows, info=info, env=env, live=args.live_experts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
