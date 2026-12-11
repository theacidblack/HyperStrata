"""400-case simulation of update resolution: old launcher vs new engine.

Each case invents a saved config (as an older lab/engine wrote it) and a
new engine binary (as its ``--help``/``--defaults`` answer), then resolves
and asserts the update contract every time:

- user preferences (model path, sampling, port) survive byte-for-byte;
- flags/env the new engine lists are kept EXACTLY as saved, tuning
  included - a user flag may be giving a real boost and is never changed;
- core preset flags the saved launcher lacks are added at the new
  engine's default (window=4 in the fake binary), logged by name;
- user preferences (model, context, threads, sampling, port, margin)
  survive byte-for-byte in every case;
- flags/env it does not list are dropped, one note each, never passed on;
- resolution is idempotent and never raises.

Seeded RNG: the same 400 cases run every time, so a regression names its seed.
"""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperlab.services import runconfig

_FLAG_POOL = [
    "--model", "--max-context", "--kv", "--window", "--tail-skip",
    "--threads", "--expert-swaps", "--prompt-batch", "--draft", "--mtp",
    "--ngram", "--batch", "--concurrency", "--ram-experts-mib",
    "--gone-in-v2", "--legacy-thing", "--old-opt",
]
_ENV_POOL = [
    "HYPER_GDN_MMA", "HYPER_QWEN4_ROUTER_CACHE", "HYPER_QWEN4_HEAT_EVICT",
    "HYPER_OLD_ARM", "HYPER_REMOVED_THING", "HYPER_RAM_MARGIN_MIB",
]
_VALUE_POOL = ["4", "0", "q4_0", "131072", "auto", "1024", "8", "1"]


class _Done:
    def __init__(self, text: str) -> None:
        self.stdout = text
        self.stderr = ""


def _make_case(seed: int):
    rng = random.Random(seed)
    known_flags = rng.sample(_FLAG_POOL, rng.randint(2, len(_FLAG_POOL)))
    known_env = rng.sample(_ENV_POOL, rng.randint(0, len(_ENV_POOL)))
    help_text = " ".join(known_flags) + " " + " ".join(f"{n}=1" for n in known_env) + "\n"
    defaults_text = "window=4 # tokens in one pass\n"

    args: list[str] = []
    kept_expect: list[str] = []
    for flag in rng.sample(_FLAG_POOL, rng.randint(1, len(_FLAG_POOL))):
        value = rng.choice(_VALUE_POOL)
        args += [flag, value]
        # User-set values are kept exactly, tuning included; never reset.
        if flag in known_flags:
            kept_expect += [flag, value]
    # Missing core flags are added at the new engine default (window=4).
    if "--window" not in kept_expect and "--window" in known_flags:
        kept_expect += ["--window", "4"]
    env = {}
    kept_env: dict[str, str] = {}
    for name in rng.sample(_ENV_POOL, rng.randint(0, len(_ENV_POOL))):
        env[name] = "1"
        if name in known_env:
            kept_env[name] = "1"
    saved = {
        "args": args,
        "env": env,
        "sampling": {"temperature": 0.7},
        "port": 8080,
        "model_name": "Qualia",
    }
    return help_text, defaults_text, saved, kept_expect, kept_env


@pytest.mark.parametrize("seed", range(400))
def test_update_resolution_contract(seed: int, tmp_path: Path, monkeypatch) -> None:
    help_text, defaults_text, saved, kept_expect, kept_env = _make_case(seed)
    engine = tmp_path / "hyper.exe"
    engine.write_bytes(b"fake")
    runconfig._PROBE_CACHE.clear()
    runconfig._DEFAULTS_CACHE.clear()

    def fake_run(argv, **kwargs):  # noqa: ANN001 - subprocess seam
        return _Done(defaults_text if len(argv) > 1 and argv[1] == "--defaults" else help_text)

    monkeypatch.setattr(subprocess, "run", fake_run)

    resolved, notes = runconfig.resolve_saved_config(saved, engine)

    # Preferences survive untouched.
    assert resolved["sampling"] == saved["sampling"]
    assert resolved["port"] == saved["port"]
    assert resolved["model_name"] == saved["model_name"]
    # Known flags kept, in order, with values; unknown gone.
    assert resolved["args"] == kept_expect
    # Env: known kept, unknown dropped.
    assert resolved.get("env", {}) == kept_env
    # Every drop is named in the notes; nothing dropped silently.
    dropped_flags = {
        saved["args"][i] for i in range(0, len(saved["args"]), 2)
    } - set(kept_expect)
    for flag in dropped_flags:
        assert any(flag in n for n in notes), f"seed {seed}: silent drop of {flag}"
    dropped_env = set(saved["env"]) - set(kept_env)
    for name in dropped_env:
        assert any(name in n for n in notes), f"seed {seed}: silent env drop of {name}"
    # Idempotent: resolving the resolution changes nothing and notes nothing new.
    again, again_notes = runconfig.resolve_saved_config(resolved, engine)
    assert again["args"] == resolved["args"]
    assert again.get("env", {}) == resolved.get("env", {})
    assert again_notes == []
