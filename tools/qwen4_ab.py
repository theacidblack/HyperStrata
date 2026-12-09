#!/usr/bin/env python3
"""Same-binary A/B runner for the Qwen4 engine, one variable at a time.

This is the tuning harness the Qwen4 program needs: it drives the existing
server from a lab run config (a preset), changes one environment variable per
arm, sends the same prompt N times, and reports the engine's own clock.

    python tools/qwen4_ab.py --preset hyper-lab/run/qwen4-auto.json \\
        --arm HYPER_GDN_MMA=0 --arm HYPER_GDN_MMA=1 --runs 3 \\
        --prompt livetesting/prompts/PROMPTS-2026-10-18-rts-v1.md --out out/ab

CLI surface
    --preset PATH    a hyper-lab/run/*.json run config (read only, never edited)
    --arm NAME=VALUE repeatable; sets an environment variable for that arm only.
                     The first arm is the control. Every later arm is judged
                     against it.
    --runs N         answers per arm (default 3)
    --prompt FILE    the fixed prompt every arm sends (default: the archived
                     RTS prompt)
    --out DIR        report.txt, report.json and the per-arm logs go here
    --port N         the server port (default 8080)
    --dry-run        print the exact commands and exit 0; start nothing

Clock
    Decode is sum(dec_tok)/sum(dec_ms) from ``TEL reqend`` when the build
    prints it, else ``generated N in M ms`` from the engine's per-request
    line. Prefill is the read tokens over the read milliseconds from the
    engine's ``prompt ... read in ... ms (R tok/s), ... generated in ...``
    line. Wall time is never turned into a token rate.

Verdict
    delta = (arm_median - control_median) / control_median * 100
    delta >  band (5 percent)  -> better
    delta < -band (5 percent)  -> worse
    otherwise                  -> same (the boundary itself is same)

Refusals (exit 2), named in the message
    the preset does not exist
    the port is already answering before the run starts
    an arm is not NAME=VALUE with NAME an environment variable name
    a run produced no timing line

Exit codes: 0 report printed, 2 refused before or during the run, 1 the
server itself failed to start or answer.

Reproducibility: each arm runs with HYPER_SPEC_FIXED=1 and
HYPER_FREEZE_EXPERTS=1 unless the arm or the caller sets them, so a repeat of
the same binary, prompt and config does not diverge.

The arm environment is passed through the server's environment and also
written into a derived config under --out, because the server applies a
config's own ``env`` block after its process environment. The preset file is
never modified. The derived config carries the same ``args`` and only points
``log`` at this arm's engine log.

stdlib only: argparse, json, os, statistics, subprocess, sys, time,
urllib.request, urllib.error.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV = HERE.parent
REPO = DEV.parent
DEFAULT_PROMPT = REPO / "livetesting" / "prompts" / "PROMPTS-2026-10-18-rts-v1.md"
BAND = 5.0
HEALTH_TIMEOUT = 1.0


class Refusal(Exception):
    """A named refusal: the run must not start, or must stop by name."""


class RunError(Exception):
    """The server itself failed: it did not start, or a request failed."""


# --------------------------------------------------------------------------- log parsing
_TEL_REQEND = re.compile(r"\bTEL\s+reqend\b(.*)$", re.I)
_TEL_FIELD = re.compile(r"([A-Za-z_][\w.-]*)\s*[=:]?\s*(-?\d+(?:\.\d+)?)")
# hyper serve: prompt 53750 tokens = 53244 reused + 506 read in 6025 ms
# (84.0 tok/s), 136 generated in 4689 ms (29.0 tok/s), drafts accepted 49 of 88
_ENGINE_REQUEST = re.compile(
    r"prompt\s+(?P<prompt>\d+)\s+tokens\s*=?\s*(?P<reused>\d+)\s+reused\s*\+\s*"
    r"(?P<read>\d+)(?:\s+of\s+\d+)?\s+read\s+in\s+(?P<read_ms>[\d.]+)\s*ms\s*"
    r"\((?P<pp>[\d.]+)\s*tok/s\)\s*,\s*"
    r"(?P<gen>\d+)\s+generated\s+in\s+(?P<gen_ms>[\d.]+)\s*ms\s*"
    r"\((?P<tg>[\d.]+)\s*tok/s\)",
    re.I,
)


def _to_int(text):
    return int(float(text))


def _to_float(text):
    return float(text)


def parse_tel_reqend(line):
    """One ``TEL reqend`` line -> its decode and (when printed) prefill fields.

    The recorded line is
    ``TEL reqend id=1 prefill_ms=13223.2 dec_tok=268 dec_ms=3755.3 ...``.
    Decode tokens and milliseconds are the engine's own sum. Prefill tokens
    are read when the build prints them; otherwise the engine line supplies
    the prefill rate.
    """
    match = _TEL_REQEND.search(line)
    if not match:
        return None
    fields = {}
    for key, value in _TEL_FIELD.findall(match.group(1)):
        fields[key.lower()] = value
    if "dec_tok" not in fields or "dec_ms" not in fields:
        return None
    dec_tok = _to_int(fields["dec_tok"])
    dec_ms = _to_float(fields["dec_ms"])
    if dec_tok <= 0 or dec_ms <= 0:
        return None
    sample = {"source": "TEL reqend", "dec_tok": dec_tok, "dec_ms": dec_ms}
    prefill_ms = _to_float(fields["prefill_ms"]) if "prefill_ms" in fields else None
    prefill_tok = None
    for name in ("prefill_tok", "prompt_tok", "pp_tok", "read_tok"):
        if name in fields:
            prefill_tok = _to_int(fields[name])
            break
    if prefill_ms is not None and prefill_ms > 0 and prefill_tok:
        sample["prefill_tok"] = prefill_tok
        sample["prefill_ms"] = prefill_ms
    return sample


def parse_engine_line(line):
    """One engine per-request line -> its read (prefill) and generated counts.

    The recorded line is
    ``hyper serve: prompt 53750 tokens = 53244 reused + 506 read in 6025 ms
    (84.0 tok/s), 136 generated in 4689 ms (29.0 tok/s), ...``.
    """
    match = _ENGINE_REQUEST.search(line)
    if not match:
        return None
    read = _to_int(match.group("read"))
    read_ms = _to_float(match.group("read_ms"))
    gen = _to_int(match.group("gen"))
    gen_ms = _to_float(match.group("gen_ms"))
    return {
        "source": "engine line",
        "read_tok": read,
        "read_ms": read_ms,
        "gen_tok": gen,
        "gen_ms": gen_ms,
        "prefill_tps": (read / read_ms * 1000.0) if read > 0 and read_ms > 0 else None,
        "decode_tps": (gen / gen_ms * 1000.0) if gen > 0 and gen_ms > 0 else None,
    }


def sample_from_log(text):
    """One answer's appended log text -> one timing sample, or None.

    TEL reqend wins for decode because it is the engine's own sum. The engine
    line supplies prefill when TEL reqend does not print it. A text with no
    timing line at all returns None, and the caller refuses by name.
    """
    tel = []
    engine = []
    for line in text.splitlines():
        got = parse_tel_reqend(line)
        if got is not None:
            tel.append(got)
        got = parse_engine_line(line)
        if got is not None:
            engine.append(got)
    sample = None
    if tel:
        sample = {
            "source": "TEL reqend",
            "dec_tok": sum(t["dec_tok"] for t in tel),
            "dec_ms": sum(t["dec_ms"] for t in tel),
        }
        generated = [t for t in tel if t.get("prefill_tok") and t.get("prefill_ms")]
        if generated:
            sample["prefill_tok"] = sum(t["prefill_tok"] for t in generated)
            sample["prefill_ms"] = sum(t["prefill_ms"] for t in generated)
    elif engine and any(e["decode_tps"] is not None for e in engine):
        last = engine[-1]
        sample = {
            "source": "engine line",
            "dec_tok": last["gen_tok"],
            "dec_ms": last["gen_ms"],
        }
    if sample is None:
        return None
    if "prefill_ms" not in sample:
        prefilled = [e for e in engine if e["read_tok"] > 0 and e["read_ms"] > 0]
        if prefilled:
            sample["prefill_tok"] = prefilled[-1]["read_tok"]
            sample["prefill_ms"] = prefilled[-1]["read_ms"]
    return sample


# --------------------------------------------------------------------------- statistics and verdict
def percentile(values, fraction):
    """Linear-interpolated percentile at 0 <= fraction <= 100. None when empty."""
    ordered = sorted(values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return float(ordered[0])
    at = (len(ordered) - 1) * (float(fraction) / 100.0)
    lo = int(at)
    hi = min(lo + 1, len(ordered) - 1)
    weight = at - lo
    return float(ordered[lo]) * (1.0 - weight) + float(ordered[hi]) * weight


def _stats(values):
    if not values:
        return {"median": None, "p10": None, "p90": None, "n": 0}
    return {
        "median": statistics.median(values),
        "p10": percentile(values, 10),
        "p90": percentile(values, 90),
        "n": len(values),
    }


def verdict(control_median, arm_median, band=BAND):
    """better above +band, worse below -band, same inside it (the edge is same)."""
    if control_median is None or arm_median is None or control_median <= 0:
        return "PENDING"
    delta = (arm_median - control_median) / control_median * 100.0
    if delta > band:
        return "better"
    if delta < -band:
        return "worse"
    return "same"


def summarize(samples):
    """Per-arm medians, p10 and p90 of the decode and prefill rates."""
    decode = []
    prefill = []
    for sample in samples:
        if not sample:
            continue
        if sample.get("dec_tok") and sample.get("dec_ms"):
            decode.append(sample["dec_tok"] / sample["dec_ms"] * 1000.0)
        if sample.get("prefill_tok") and sample.get("prefill_ms"):
            prefill.append(sample["prefill_tok"] / sample["prefill_ms"] * 1000.0)
    return {"decode": _stats(decode), "prefill": _stats(prefill), "answers": len(samples)}


# --------------------------------------------------------------------------- arms
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def parse_arm(spec):
    """One --arm value -> (name, value). Refuses anything but NAME=VALUE."""
    if "=" not in spec:
        raise Refusal('unknown arm %r: expected NAME=VALUE, for example HYPER_X=1' % spec)
    name, value = spec.split("=", 1)
    name = name.strip()
    if not name or not _ENV_NAME.match(name):
        raise Refusal('unknown arm %r: %r is not an environment variable name'
                      % (spec, name))
    return name, value


def parse_arms(specs):
    """The arms in the order given. The first one is the control."""
    arms = [parse_arm(spec) for spec in specs]
    if not arms:
        raise Refusal("at least one --arm NAME=VALUE is required")
    return arms


def arm_label(arm):
    return "%s=%s" % (arm[0], arm[1])


# --------------------------------------------------------------------------- server plumbing
def load_preset(preset):
    """Read a lab run config. Refuses a file that is not a JSON object."""
    try:
        data = json.loads(Path(preset).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise Refusal("the preset is not valid JSON: %s (%s)" % (preset, exc)) from None
    if not isinstance(data, dict):
        raise Refusal("the preset is not a JSON object: %s" % preset)
    return data


def derived_config(preset_data, arm, config_path, log_path):
    """A per-arm copy of the preset: same args, this arm's env and log.

    The preset file is never written. The arm's variable is put into the
    config's ``env`` block because the server applies that block to the
    engine after its own process environment; the subprocess environment also
    carries it.
    """
    data = json.loads(json.dumps(preset_data))   # a deep copy
    data["log"] = str(log_path)
    env = dict(data.get("env") or {})
    env[arm[0]] = arm[1]
    data["env"] = env
    Path(config_path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def arm_environment(base_env, arm):
    """The server's environment for one arm: the frozen pair, then the arm."""
    env = dict(base_env)
    env.setdefault("HYPER_SPEC_FIXED", "1")
    env.setdefault("HYPER_FREEZE_EXPERTS", "1")
    env[arm[0]] = arm[1]
    return env


def server_command(config_path, port):
    """The exact server command, run by this interpreter from dev/."""
    return [
        sys.executable,
        "-m",
        "serve.server",
        "--engine",
        "hyper",
        "--config",
        str(config_path),
        "--port",
        str(port),
    ]


def _cmdline(argv):
    parts = []
    for token in argv:
        if any(ch in token for ch in ' \t"'):
            parts.append('"' + token.replace('"', '\\"') + '"')
        else:
            parts.append(token)
    return " ".join(parts)


def plan_text(preset, arms, out_dir, port):
    """The --dry-run text: every arm's environment and exact command."""
    lines = ["preset: %s" % preset, "out: %s" % out_dir, "port: %d" % port, ""]
    for index, arm in enumerate(arms):
        config_path = Path(out_dir) / ("arm_%02d.config.json" % index)
        command = server_command(config_path, port)
        role = "control" if index == 0 else "arm %d" % index
        lines.append("# %s: %s" % (role, arm_label(arm)))
        lines.append("set %s=%s" % (arm[0], arm[1]))
        lines.append(_cmdline(command))
        lines.append("")
    return "\n".join(lines)


def read_appended(path, offset):
    """Bytes written past offset -> (text, new offset). Missing file: empty."""
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            data = handle.read()
    except OSError:
        return "", offset
    return data.decode("utf-8", "replace"), offset + len(data)


class ServerHandle:
    def __init__(self, process, stream):
        self.process = process
        self.stream = stream


class RealRunner:
    """The real server lifecycle, HTTP probe and engine-log reader."""

    def health_ok(self, port, timeout=HEALTH_TIMEOUT):
        """True when anything answers on the port, whatever the status."""
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % port,
                                        timeout=timeout) as response:
                response.read()
            return True
        except urllib.error.HTTPError:
            return True
        except Exception:
            return False

    def _health_status(self, port, timeout=HEALTH_TIMEOUT):
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % port,
                                        timeout=timeout) as response:
                return response.getcode()
        except urllib.error.HTTPError as exc:
            return exc.code
        except Exception:
            return None

    def start(self, command, env, cwd, server_log):
        stream = open(server_log, "a", encoding="utf-8")
        try:
            process = subprocess.Popen(command, cwd=str(cwd), env=env,
                                       stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT)
        except Exception:
            stream.close()
            raise
        return ServerHandle(process, stream)

    def wait_healthy(self, port, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._health_status(port) == 200:
                return True
            time.sleep(0.5)
        return False

    def post_prompt(self, port, prompt, max_new, timeout):
        payload = json.dumps({
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new,
            "stream": False,
        }).encode("utf-8")
        request = urllib.request.Request(
            "http://127.0.0.1:%d/v1/chat/completions" % port,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                response.read()
            return True
        except Exception:
            return False

    def wait_log(self, log_path, offset, timeout):
        deadline = time.time() + timeout
        text, new_offset = "", offset
        while time.time() < deadline:
            text, new_offset = read_appended(log_path, offset)
            if text and sample_from_log(text) is not None:
                return text, new_offset
            time.sleep(0.2)
        return read_appended(log_path, offset)

    def stop(self, handle):
        process = handle.process
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            try:
                handle.stream.close()
            except OSError:
                pass


# --------------------------------------------------------------------------- run and report
def wait_port_free(runner, port, timeout=30.0):
    """Block until nothing answers on the port, so the next arm can bind it."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not runner.health_ok(port):
            return True
        time.sleep(0.5)
    return not runner.health_ok(port)


def run_arms(runner, preset_data, arms, args, out_dir, prompt_text):
    """Run every arm in sequence, one server at a time, and collect samples."""
    base_env = dict(os.environ)
    results = []
    for index, arm in enumerate(arms):
        tag = "arm_%02d" % index
        config_path = out_dir / (tag + ".config.json")
        log_path = out_dir / (tag + ".engine.log")
        server_log = out_dir / (tag + ".server.log")
        derived_config(preset_data, arm, config_path, log_path)
        command = server_command(config_path, args.port)
        env = arm_environment(base_env, arm)
        offset = os.path.getsize(log_path) if log_path.exists() else 0
        handle = runner.start(command, env, DEV, server_log)
        try:
            if not runner.wait_healthy(args.port, args.ready_timeout):
                raise RunError("the server did not answer /health on port %d for arm %s"
                               % (args.port, arm_label(arm)))
            samples = []
            for run in range(args.runs):
                if not runner.post_prompt(args.port, prompt_text, args.max_new,
                                          args.post_timeout):
                    raise RunError("the request failed for arm %s run %d"
                                   % (arm_label(arm), run + 1))
                text, offset = runner.wait_log(log_path, offset, args.log_timeout)
                sample = sample_from_log(text)
                if sample is None:
                    raise Refusal("arm %s run %d produced no timing line (TEL reqend or "
                                  "the engine's prompt line)" % (arm_label(arm), run + 1))
                samples.append(sample)
        finally:
            runner.stop(handle)
        if not wait_port_free(runner, args.port):
            raise RunError("port %d did not become free after arm %s"
                           % (args.port, arm_label(arm)))
        results.append({
            "arm": arm,
            "samples": samples,
            "config": config_path,
            "log": log_path,
        })
    return results


def evaluate(results, band=BAND):
    """Summaries and verdicts. The first result is the control."""
    control_summary = summarize(results[0]["samples"])
    rows = []
    for index, result in enumerate(results):
        summary = summarize(result["samples"])
        if index == 0:
            decode_verdict = "control"
            prefill_verdict = "control"
        else:
            decode_verdict = verdict(control_summary["decode"]["median"],
                                     summary["decode"]["median"], band)
            prefill_verdict = verdict(control_summary["prefill"]["median"],
                                      summary["prefill"]["median"], band)
        rows.append({
            "name": result["arm"][0],
            "value": result["arm"][1],
            "label": arm_label(result["arm"]),
            "samples": result["samples"],
            "decode": summary["decode"],
            "prefill": summary["prefill"],
            "verdict": decode_verdict,
            "prefill_verdict": prefill_verdict,
            "log": str(result["log"]),
            "config": str(result["config"]),
        })
    return rows


def _fmt(value, digits=2):
    return "PENDING" if value is None else ("%." + str(digits) + "f") % value


def report_text(preset, rows, band):
    lines = [
        "preset: %s" % preset,
        "control arm: %s" % (rows[0]["label"] if rows else "none"),
        "noise band: %.1f percent (the edge itself is same)" % band,
        "clock: sum(dec_tok)/sum(dec_ms); prefill from the engine's read-in line",
        "",
    ]
    head = ["arm", "runs", "decode med", "p10", "p90", "verdict",
            "prefill med", "p10", "p90", "verdict"]
    body = []
    for row in rows:
        body.append([
            row["label"],
            str(row["decode"]["n"]),
            _fmt(row["decode"]["median"]),
            _fmt(row["decode"]["p10"]),
            _fmt(row["decode"]["p90"]),
            row["verdict"],
            _fmt(row["prefill"]["median"]),
            _fmt(row["prefill"]["p10"]),
            _fmt(row["prefill"]["p90"]),
            row["prefill_verdict"],
        ])
    widths = [max([len(head[i])] + [len(row[i]) for row in body])
              for i in range(len(head))]
    lines.append("  ".join(head[i].ljust(widths[i]) for i in range(len(head))))
    lines.append("  ".join("-" * widths[i] for i in range(len(head))))
    for row in body:
        lines.append("  ".join(row[i].ljust(widths[i]) for i in range(len(head))))
    lines.append("")
    lines.append("notes: rates are tokens per second from the engine's own lines;")
    lines.append("       a delta inside the band is same; the first arm is the control.")
    return "\n".join(lines)


def write_report(out_dir, preset, rows, band):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"preset": str(preset), "band": band, "arms": rows}
    (out_dir / "report.json").write_text(json.dumps(payload, indent=2),
                                         encoding="utf-8")
    text = report_text(preset, rows, band)
    (out_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    return text


def main(argv=None, runner=None):
    parser = argparse.ArgumentParser(
        description="Same-binary Qwen4 A/B: one environment variable per arm.")
    parser.add_argument("--preset", required=True,
                        help="a hyper-lab/run/*.json run config (read only)")
    parser.add_argument("--arm", action="append", default=[],
                        help="NAME=VALUE; repeatable; the first arm is the control")
    parser.add_argument("--runs", type=int, default=3,
                        help="answers per arm (default 3)")
    parser.add_argument("--prompt", default=str(DEFAULT_PROMPT),
                        help="the fixed prompt file every arm sends")
    parser.add_argument("--out", required=True,
                        help="directory for report.txt, report.json and logs")
    parser.add_argument("--port", type=int, default=8080,
                        help="the server port (default 8080)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the exact commands and exit 0; start nothing")
    parser.add_argument("--band", type=float, default=BAND,
                        help="noise band in percent (default 5)")
    parser.add_argument("--max-new", type=int, default=256,
                        help="max tokens per answer (default 256)")
    parser.add_argument("--ready-timeout", type=float, default=1800.0,
                        help="seconds to wait for /health per arm (default 1800)")
    parser.add_argument("--post-timeout", type=float, default=3600.0,
                        help="seconds per request (default 3600)")
    parser.add_argument("--log-timeout", type=float, default=30.0,
                        help="seconds to wait for a timing line (default 30)")
    args = parser.parse_args(argv)

    preset = Path(args.preset).expanduser()
    out_dir = Path(args.out).expanduser()
    try:
        if not preset.is_file():
            raise Refusal("the preset does not exist: %s" % preset)
        arms = parse_arms(args.arm)
        if args.runs < 1:
            raise Refusal("--runs must be at least 1")
        if args.dry_run:
            print(plan_text(preset, arms, out_dir, args.port))
            return 0
        prompt_path = Path(args.prompt).expanduser()
        if not prompt_path.is_file():
            raise Refusal("the prompt file does not exist: %s" % prompt_path)
        prompt_text = prompt_path.read_text(encoding="utf-8", errors="replace")
        if not prompt_text.strip():
            raise Refusal("the prompt file is empty: %s" % prompt_path)
        preset_data = load_preset(preset)
        runner = runner or RealRunner()
        if runner.health_ok(args.port):
            raise Refusal("port %d is already answering before the run starts"
                          % args.port)
        out_dir.mkdir(parents=True, exist_ok=True)
        results = run_arms(runner, preset_data, arms, args, out_dir, prompt_text)
    except Refusal as exc:
        print("refused: %s" % exc, file=sys.stderr)
        return 2
    except RunError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1

    rows = evaluate(results, args.band)
    text = write_report(out_dir, preset, rows, args.band)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
