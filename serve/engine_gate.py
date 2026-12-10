"""Startup gate: drop a flag the engine rejects, retry, and leave a note for the lab.

The engine is the only authority on what it runs.  When it exits before READY
with a message that names one option and says the option is unknown or not
supported, the server removes exactly that option (and its value), writes the
edited run config, and starts the engine again.  It never guesses: an error that
names no option stops the start as before.

A sidecar `<config>.gate.json` records the removed flags.  The lab reads it,
removes the same flags from the model's launcher, and deletes the sidecar, so
the next launch does not repeat the message.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path

# Up to this many flags are removed in one start.  Each try is a full load.
GATE_MAX_TRIES = 6

# Never removed for an "unknown option": without these the engine cannot run.
ALWAYS_KEEP = {"--model", "--serve"}

# A rejection message often names the option that FIXES the problem, not the
# one that caused it.  These stay even when the line names them.
ADVICE_KEEP = {
    "--model", "--serve", "--max-context", "--threads", "--prompt-batch",
    "--cpu-cores", "--cpu-threads", "--expert-profile",
    "--no-draft", "--draft-vocab", "--draft-model",
    "--ram-experts-mib", "--vram-reserve-mib",
    "--batch", "--batch-mtp", "--slots",
    "--kv", "--vision",
}

# The option the engine says it does not have.  Nothing else is removed: a
# value that is wrong ("outside 1..8", "must be a multiple of 32", "takes 3",
# "invalid", "needs") is the run config's to fix, and stopping the start is
# honest about it - deleting a flag would hide a working option.
_UNKNOWN = re.compile(r"unknown option\s+(--[A-Za-z0-9][A-Za-z0-9_-]*)")
_OPTION = r"(--[A-Za-z0-9][A-Za-z0-9_-]*)"
_NOT_SUPPORTED = re.compile(_OPTION + r"\s+is not supported\b", re.IGNORECASE)
_DOES_NOT_READ = re.compile(_OPTION + r"(?:\s+\S+){0,6}?\s+does not read\b", re.IGNORECASE)
_APPLIES_ONLY = re.compile(_OPTION + r"(?:\s+\S+){0,8}?\s+applies to\b[^.;]{0,80}?\bonly\b", re.IGNORECASE)
_OPTION_REFUSALS = (_NOT_SUPPORTED, _DOES_NOT_READ, _APPLIES_ONLY)


def _hyper_lines(text: str):
    """The engine's own error lines, last first."""
    for line in reversed(str(text or "").splitlines()):
        s = line.strip()
        if s.lower().startswith("hyper:"):
            yield s


def removal_from_error(text: str) -> tuple[str | None, str]:
    """(flag, reason) when the last engine error says one OPTION is unknown or not supported.

    Only a line that starts with `hyper:` is read.  `unknown option --X` is a
    direct answer; a line that says `--X is not supported`, `--X ... does not
    read` or `--X ... applies to ... only` names the option itself.  A line
    about a value (`--X is outside 1..8`, `--X must be ...`, `--X takes N`)
    names no removable option: (None, "").  A line with no option does too.
    """
    for line in _hyper_lines(text):
        m = _UNKNOWN.search(line)
        if m and m.group(1) not in ALWAYS_KEEP and m.group(1) not in ADVICE_KEEP:
            return m.group(1), line
        for refusal in _OPTION_REFUSALS:
            m = refusal.search(line)
            if m and m.group(1) not in ALWAYS_KEEP and m.group(1) not in ADVICE_KEEP:
                return m.group(1), line
    return None, ""


def remove_flag(cfg: dict, flag: str) -> bool:
    """Remove every occurrence of one option and its value from cfg["args"].

    A switch has no value; a value is the next token when it does not start
    with `--` (so -1 is a value, --foo is not).  Returns True when changed.
    """
    args = cfg.get("args")
    if not isinstance(args, list):
        return False
    out: list = []
    changed = False
    i = 0
    while i < len(args):
        a = str(args[i])
        if a == flag or a.startswith(flag + "="):
            changed = True
            if a == flag and i + 1 < len(args):
                nxt = str(args[i + 1])
                if not nxt.startswith("--"):
                    i += 1                      # drop the value too
            i += 1
            continue
        out.append(args[i])
        i += 1
    if changed:
        cfg["args"] = out
    # engine_args() also builds a few options from config keys, never from
    # args.  Clear the owning key too, so the option cannot come back.
    return drop_config_key(cfg, flag) or changed


# The options serve/config.py's engine_args() adds from a config key, and the
# key that owns each one.  Removing the key stops the option being re-sent.
_SYNTHESIZED = {
    "--layer-split": ("layer_split", "split_skip_if_fits"),
    "--split-skip-if-fits": ("split_skip_if_fits",),
    "--vram-elastic": ("vram_elastic", "vram_segment_mib"),
    "--vram-segment-mib": ("vram_segment_mib",),
    "--batch": ("parallel",),
    "--parallel": ("parallel",),
    "--concurrency": ("parallel",),
    "--vision": ("vision",),
}


def drop_config_key(cfg: dict, flag: str) -> bool:
    """Clear the config key that makes engine_args() send `flag`; True if one went."""
    keys = _SYNTHESIZED.get(flag)
    if not keys:
        return False
    changed = False
    for key in keys:
        if key in cfg:
            cfg.pop(key, None)
            changed = True
    return changed


def config_path_of(cfg: dict) -> str | None:
    p = cfg.get("_config_path")
    return str(p) if p else None


def save_config(path: str | None, cfg: dict) -> bool:
    """Write the edited config atomically, after one backup copy.  False when it was not written (an OSError: on
    Windows another program can hold the file open), so the caller knows the file still carries the old text."""
    if not path:
        return False
    p = Path(path)
    try:
        if p.exists() and not p.with_suffix(p.suffix + ".gate.bak").exists():
            p.with_suffix(p.suffix + ".gate.bak").write_bytes(p.read_bytes())
        text = json.dumps({k: v for k, v in cfg.items() if not str(k).startswith("_")},
                          indent=4, ensure_ascii=False)
        fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            os.replace(tmp, p)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError as error:
        print(f"[hyper] engine gate: the run config {p} was not written ({error}); the flag was removed for this "
              "start only", flush=True)
        return False
    return True


def gate_sidecar(path: str | None) -> Path | None:
    if not path:
        return None
    return Path(str(path) + ".gate.json")


def write_gate_result(cfg: dict, path: str | None, removed: list[str], reason: str) -> None:
    """Leave the removed flags for the lab to apply to the launcher."""
    side = gate_sidecar(path)
    if side is None:
        return
    data = {
        "launcher_id": cfg.get("launcher_id") or "",
        "config": os.path.basename(str(path)),
        "removed": list(dict.fromkeys(removed)),
        "reason": str(reason or "")[-500:],
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        tmp = side.with_suffix(side.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=4), encoding="utf-8")
        os.replace(tmp, side)
    except OSError:
        pass
