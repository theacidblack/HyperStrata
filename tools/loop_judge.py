#!/usr/bin/env python3
"""tools/loop_judge.py - a fixed-token-stream judge for engine-caused looping.

A looping answer is a symptom.  This tool finds the address: it feeds the same tokens to two engine runs and
reports the first step where their distributions differ.  It never samples on its own and it never changes a
sampling default.  The tokens are fixed with --follow, so every run sees the same stream.

Two modes:

  tokens   Compare one engine run against another with the same prompt and fixed answer, under settings that
           must not move the result:

               chunk    --prompt-batch 1 or 64 against the base batch (the read path changes)
               draft    --no-draft against the draft block (MTP must not move the logits)
               kv       --kv q8_0 or fp16 against q4_0 (a wider cache is a numeric reference)
               repeat   the same run twice (determinism)

           The engine prints --top-probs N at every step.  That is the compared row.

  resume   Start one engine, read a long prompt, then answer a second prompt that is a prefix of the first plus
           a suffix.  The engine resumes from a checkpoint inside the first prompt.  Compare that answer with a
           fresh engine on the same second prompt.  The first differing token is the checkpoint's defect.

Neither mode is a speed test.  Both exit 1 on a divergence and 0 when every compared step agrees.

Examples:
  python tools/loop_judge.py tokens --engine build/hyper.exe --model M.gguf \
      --prompt-file RAW/prompt.json --follow-file RAW/follow.json --variants chunk,draft,repeat
  python tools/loop_judge.py resume --engine build/hyper.exe --model M.gguf \
      --prompt-file RAW/prompt.json --split 4096 --max-new 24

A prompt/follow file is a JSON list of ids, or {"tokens": [...]}, or comma/newline separated integers.
This tool is a diagnostic.  The owner runs it; it is not part of the live server.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Iterable

TOP = re.compile(r"^top((?: -?\d+:\S+)+)$")
DONE = re.compile(r"^DONE ")
T = re.compile(r"^T (-?\d+)$")
READY = re.compile(r"^READY ")


def load_ids(path: str | None, inline: str | None) -> list[int]:
    if inline:
        return [int(x) for x in re.findall(r"-?\d+", inline)]
    if not path:
        raise SystemExit("one of --prompt/--prompt-file is required")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get("tokens", data.get("ids"))
        if isinstance(data, list):
            return [int(x) for x in data]
    except json.JSONDecodeError:
        pass
    return [int(x) for x in re.findall(r"-?\d+", text)]


def csv(ids: Iterable[int]) -> str:
    return ",".join(str(int(x)) for x in ids)


@dataclass
class Run:
    steps: list[list[tuple[int, float]]] = field(default_factory=list)
    ids: list[int] = field(default_factory=list)
    finish: str = ""
    rc: int = 0
    err: str = ""


def run_once(engine: str, model: str, args: list[str], prompt: list[int], follow: list[int],
             top: int, ctx: int, timeout: float) -> Run:
    cmd = [engine, "--model", model, "--max-context", str(ctx), "--tokens", csv(prompt),
           "--follow", csv(follow), "--max-new", str(max(len(follow), 1)), "--top-probs", str(top),
           "--temperature", "0", *args]
    out = Run()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        out.rc, out.err = 124, f"engine timed out after {timeout:.0f} s"
        _parse(out, (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
        return out
    out.rc = p.returncode
    _parse(out, p.stderr)
    # the answer's ids are the first non-empty stdout line, comma separated
    for line in p.stdout.splitlines():
        line = line.strip()
        if line and re.fullmatch(r"-?\d+(,-?\d+)*", line):
            out.ids = [int(x) for x in line.split(",")]
            break
    return out


def _parse(out: Run, stderr: str) -> None:
    for line in stderr.splitlines():
        line = line.strip()
        m = TOP.match(line)
        if m:
            row: list[tuple[int, float]] = []
            for part in m.group(1).split():
                ident, prob = part.split(":", 1)
                row.append((int(ident), float(prob)))
            out.steps.append(row)
        elif DONE.match(line):
            parts = line.split()
            if len(parts) >= 6:
                out.finish = parts[5]


@dataclass
class Diff:
    at: int = -1          # step index of the first divergence, or -1
    kind: str = ""        # "count", "id", "prob"
    detail: str = ""
    worst: float = 0.0


def compare(a: Run, b: Run, prob_tol: float = 2e-3) -> Diff:
    """The first step where two runs differ.  `a` is the reference, `b` is the run under test."""
    if len(a.steps) != len(b.steps):
        return Diff(at=min(len(a.steps), len(b.steps)), kind="count",
                    detail=f"reference has {len(a.steps)} steps, test has {len(b.steps)}")
    worst = 0.0
    for step, (ra, rb) in enumerate(zip(a.steps, b.steps)):
        if [i for i, _ in ra] != [i for i, _ in rb]:
            return Diff(at=step, kind="id", detail=f"top ids {[i for i, _ in ra]} against {[i for i, _ in rb]}")
        for (ia, pa), (ib, pb) in zip(ra, rb):
            d = abs(pa - pb)
            worst = max(worst, d)
            if d > prob_tol:
                return Diff(at=step, kind="prob",
                            detail=f"id {ia}: probability {pa:.6g} against {pb:.6g} ({d:.3g} apart)")
    return Diff(at=-1, worst=worst)


def _say(msg: str) -> None:
    print(msg, flush=True)


def cmd_tokens(a: argparse.Namespace) -> int:
    prompt = load_ids(a.prompt_file, a.prompt)
    follow = load_ids(a.follow_file, a.follow)
    ctx = a.ctx or max(len(prompt) + len(follow) + 64, 2048)
    base = run_once(a.engine, a.model, ["--prompt-batch", str(a.base_batch)], prompt, follow,
                    a.top, ctx, a.timeout)
    if base.rc != 0:
        _say(f"base run failed (rc {base.rc}): {base.err or 'see the engine log'}")
        return 2
    _say(f"base: {len(base.steps)} steps, finish {base.finish or '?'}")
    variants: list[tuple[str, list[str]]] = []
    for name in a.variants.split(","):
        name = name.strip()
        if not name:
            continue
        if name == "chunk":
            variants.append(("chunk1", ["--prompt-batch", "1"]))
            variants.append(("chunk64", ["--prompt-batch", "64"]))
        elif name == "draft":
            variants.append(("nodraft", ["--no-draft"]))
        elif name == "kv":
            variants.append(("kv_q8", ["--kv", "q8_0"]))
            variants.append(("kv_fp16", ["--kv", "fp16"]))
        elif name == "quality":
            # the shipped lab answers drop experts outside VRAM and use wider guess windows.  These variants say
            # whether the answer moves because of that policy (a quality knob) or because the engine path is wrong.
            variants.append(("tail_skip0", ["--tail-skip", "0"]))
            variants.append(("skip_weight0", ["--skip-weight", "0"]))
            variants.append(("window1", ["--window", "1"]))
            variants.append(("lookup0", ["--lookup", "0"]))
        elif name == "rotate":
            variants.append(("kv_rotate", ["--kv-rotate"]))
        elif name == "repeat":
            variants.append(("repeat", ["--prompt-batch", str(a.base_batch)]))
        else:
            _say(f"unknown variant {name!r}")
            return 2
    bad = 0
    for name, extra in variants:
        r = run_once(a.engine, a.model, extra, prompt, follow, a.top, ctx, a.timeout)
        if r.rc != 0:
            _say(f"{name}: FAILED to run (rc {r.rc}): {r.err or 'see the engine log'}")
            bad += 1
            continue
        if r.ids and base.ids and r.ids != base.ids:
            at = next((i for i, (x, y) in enumerate(zip(base.ids, r.ids)) if x != y), min(len(base.ids), len(r.ids)))
            _say(f"{name}: token {at} differs: {base.ids[at] if at < len(base.ids) else '-'} against "
                 f"{r.ids[at] if at < len(r.ids) else '-'}")
            bad += 1
        d = compare(base, r)
        if d.at < 0:
            _say(f"{name}: every step agrees (largest probability difference {d.worst:.3g})")
        else:
            _say(f"{name}: first divergence at step {d.at} ({d.kind}): {d.detail}")
            bad += 1
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"mode": "tokens", "steps": len(base.steps), "divergent": bad,
                       "base_ids": base.ids}, f, indent=2)
    _say("PASS: the same tokens gave the same distributions" if bad == 0
         else f"FAIL: {bad} comparison(s) diverged")
    return 0 if bad == 0 else 1


class Serve:
    """A minimal `hyper --serve` client: send GEN, read T lines and DONE."""

    def __init__(self, argv: list[str], timeout: float):
        self.timeout = timeout
        env = dict(os.environ)
        env.setdefault("STRATA_FREEZE_EXPERTS", "1")   # a greedy answer must not move with the expert cache
        env.setdefault("PYTHONIOENCODING", "utf-8")
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
        self._wait(READY)

    def _wait(self, pat: re.Pattern) -> str:
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            line = self.p.stdout.readline()
            if not line:
                break
            line = line.strip()
            if pat.match(line):
                return line
        raise RuntimeError("the engine did not report READY")

    def gen(self, ids: list[int], max_new: int, extra: str = "") -> list[int]:
        self.p.stdin.write(f"GEN {max_new}{extra} {csv(ids)}\n")
        self.p.stdin.flush()
        got: list[int] = []
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("the engine stopped during GEN")
            line = line.strip()
            m = T.match(line)
            if m:
                got.append(int(m.group(1)))
            elif DONE.match(line):
                return got
            elif line.startswith("ERR"):
                raise RuntimeError(line)
        raise RuntimeError("GEN timed out")

    def close(self) -> None:
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
        except Exception:
            pass
        try:
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def cmd_resume(a: argparse.Namespace) -> int:
    prompt = load_ids(a.prompt_file, a.prompt)
    suffix = load_ids(a.suffix_file, a.suffix)
    if a.split <= 0 or a.split >= len(prompt):
        _say(f"--split must be inside the prompt (1..{len(prompt) - 1})")
        return 2
    # The second prompt: the first `split` tokens, then a suffix.  The engine can resume at a checkpoint at or
    # below `split`; a checkpoint is taken every --conversation-cache-every tokens (default 2048).
    second = prompt[:a.split] + suffix
    ctx = a.ctx or max(len(prompt), len(second)) + a.max_new + 64
    common = ["--serve", "--model", a.model, "--max-context", str(ctx), "--no-draft",
              "--kv-whole", "--expert-swaps", "0", "--prompt-batch", str(a.base_batch),
              "--conversation-cache-mib", "0", "--conversation-cache-checkpoints", "8",
              "--conversation-cache-every", str(a.every)]
    try:
        warm = Serve([a.engine, *common], a.timeout)
        try:
            warm.gen(prompt, a.warm_new)                       # read the long prompt, take its checkpoints
            resumed = warm.gen(second, a.max_new)               # resume inside it, then answer
        finally:
            warm.close()
        fresh = Serve([a.engine, *common], a.timeout)
        try:
            want = fresh.gen(second, a.max_new)                 # the same second prompt with no history
        finally:
            fresh.close()
    except Exception as e:  # noqa: BLE001 - a diagnostic reports its own failure
        _say(f"resume judge could not run: {e}")
        return 2
    n = min(len(resumed), len(want))
    at = next((i for i in range(n) if resumed[i] != want[i]), n)
    if at == n and len(resumed) == len(want):
        _say(f"PASS: {n} tokens after the resume match a fresh read")
        return 0
    _say(f"FAIL: token {at} after the resume differs: resumed {resumed[at] if at < len(resumed) else '-'} "
         f"against fresh {want[at] if at < len(want) else '-'}")
    _say(f"  resumed: {resumed}")
    _say(f"  fresh:   {want}")
    return 1


def self_test() -> int:
    """The comparison rules, on synthetic rows.  No model."""
    a = Run(steps=[[(1, 0.5), (2, 0.3)], [(3, 0.6), (4, 0.2)]])
    b = Run(steps=[[(1, 0.5), (2, 0.3)], [(3, 0.6), (4, 0.2)]])
    assert compare(a, b).at == -1
    c = Run(steps=[[(1, 0.5), (2, 0.3)], [(3, 0.6), (9, 0.2)]])
    d = compare(a, c)
    assert d.at == 1 and d.kind == "id", d
    e = Run(steps=[[(1, 0.5), (2, 0.3)]])
    assert compare(a, e).kind == "count"
    f = Run(steps=[[(1, 0.5), (2, 0.3)], [(3, 0.6), (4, 0.5)]])
    g = compare(a, f)
    assert g.at == 1 and g.kind == "prob", g
    # A difference inside the tolerance does not fire.
    h = Run(steps=[[(1, 0.5 + 1e-4), (2, 0.3)], [(3, 0.6), (4, 0.2)]])
    assert compare(a, h).at == -1
    print("loop_judge self-test: passed")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="fixed-token-stream differential judge (diagnostic)")
    ap.add_argument("mode", choices=["tokens", "resume", "self-test"])
    ap.add_argument("--engine", default=os.path.join("build", "hyper.exe"))
    ap.add_argument("--model", help="the GGUF file")
    ap.add_argument("--prompt")
    ap.add_argument("--prompt-file")
    ap.add_argument("--follow")
    ap.add_argument("--follow-file")
    ap.add_argument("--suffix")
    ap.add_argument("--suffix-file")
    ap.add_argument("--ctx", type=int, default=0, help="context for the judge (default: prompt + answer + 64)")
    ap.add_argument("--top", type=int, default=5, help="ids compared at every step")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--base-batch", type=int, default=1024)
    ap.add_argument("--variants", default="chunk,draft,repeat")
    ap.add_argument("--split", type=int, default=2048)
    ap.add_argument("--every", type=int, default=2048)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--warm-new", type=int, default=1)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if a.mode == "self-test":
        return self_test()
    if not a.model:
        raise SystemExit("--model is required")
    if a.mode == "tokens":
        return cmd_tokens(a)
    return cmd_resume(a)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
