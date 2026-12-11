"""Saved launchers re-resolve against the new engine binary, never corrupt.

The engine ships its preset (--help / --defaults).  A config saved under an
old binary keeps the user's preferences (model, context, KV, sampling,
port) while flags and env names the new engine does not list are dropped
or renamed, with one note each.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperlab.services import runconfig


class _FakeDone:
    def __init__(self, text: str) -> None:
        self.stdout = text
        self.stderr = ""


def _fake_run_factory(help_text: str, defaults_text: str):
    def run(argv, **kwargs):  # noqa: ANN001 - mirrors subprocess.run seam
        flag = argv[1] if len(argv) > 1 else ""
        if flag == "--defaults":
            return _FakeDone(defaults_text)
        return _FakeDone(help_text)

    return run


def _install(monkeypatch, tmp_path: Path, help_text: str, defaults_text: str) -> Path:
    engine = tmp_path / "hyper.exe"
    engine.write_bytes(b"fake")
    runconfig._PROBE_CACHE.clear()
    runconfig._DEFAULTS_CACHE.clear()
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(help_text, defaults_text))
    return engine


_HELP = "--model F --max-context N --window N --tail-skip N --kv FMT HYPER_QWEN4_ROUTER_CACHE=1\n"
_DEFAULTS = "window=4 # tokens in one pass\ntail-skip=0 # picks dropped\n"


def test_engine_defaults_parsed_from_binary(tmp_path, monkeypatch):
    engine = _install(monkeypatch, tmp_path, _HELP, _DEFAULTS)
    got = runconfig.engine_preset_defaults(engine)
    assert got == {"window": "4", "tail-skip": "0"}


def test_saved_config_drops_unknown_flag_and_env_keeps_prefs(tmp_path, monkeypatch):
    engine = _install(monkeypatch, tmp_path, _HELP, _DEFAULTS)
    saved = {
        "exe": str(engine),
        "args": [
            "--model", "m.gguf",
            "--window", "8",
            "--gone-flag", "1",
            "--kv", "q4_0",
            "--max-context", "131072",
        ],
        "env": {"HYPER_QWEN4_ROUTER_CACHE": "1", "HYPER_OLD_THING": "1"},
        "sampling": {"temperature": 1.0},
        "port": 8080,
    }
    resolved, notes = runconfig.resolve_saved_config(saved, engine)
    args = resolved["args"]
    assert "--model" in args and "m.gguf" in args
    assert "--kv" in args and "q4_0" in args
    assert "--max-context" in args and "131072" in args
    assert "--gone-flag" not in args and "1" not in args[args.index("--kv"):]
    # A saved env value is user tuning: kept exactly, never reset.
    assert resolved["env"] == {"HYPER_QWEN4_ROUTER_CACHE": "1"}
    assert resolved["sampling"] == {"temperature": 1.0}
    assert resolved["port"] == 8080
    assert any("--gone-flag" in n for n in notes)
    assert any("HYPER_OLD_THING" in n for n in notes)
    assert resolved["engine_notes"] == notes


def test_saved_config_renames_declared_flag(tmp_path, monkeypatch):
    engine = _install(monkeypatch, tmp_path, _HELP, _DEFAULTS)
    monkeypatch.setitem(runconfig.FLAG_RENAMES, "--old-window", "--window")
    saved = {"exe": str(engine), "args": ["--model", "m.gguf", "--old-window", "4"]}
    resolved, notes = runconfig.resolve_saved_config(saved, engine)
    # Renamed in place; core flags still missing join at engine defaults.
    assert resolved["args"] == [
        "--model", "m.gguf", "--window", "4", "--tail-skip", "0",
    ]
    assert any("renamed --old-window" in n for n in notes)
    assert any("added --tail-skip 0" in n for n in notes)


def test_preset_overlay_takes_engine_values_and_keeps_sentinels():
    from hyperlab.services import presets

    shipped = {
        "name": "Qwen4 131k",
        "fields": {
            "window": 8,
            "tail_skip": 2,
            "swaps": 64,
            "phase_prefill": "",
            "threads": "auto",
            "kv": "q4_0",
            "ctx": 131072,
        },
    }
    defaults = {
        "window": "4",
        "tail-skip": "0",
        "expert-swaps": "-1",
        "phase-prefill-mib": "-1",
        "threads": "0",
        "kv": "q4_0",
        "max-context": "8192",
    }
    out = presets.overlay_engine_defaults(shipped, defaults)
    fields = out["fields"]
    assert fields["window"] == 4
    assert fields["tail_skip"] == 0
    assert fields["swaps"] == -1
    assert fields["phase_prefill"] == ""  # sentinel: shipped spelling kept
    assert fields["threads"] == "auto"  # sentinel: shipped spelling kept
    assert fields["ctx"] == 8192  # engine truth wins where it prints a row
    assert shipped["fields"]["window"] == 8  # shipped row not mutated


def test_versions_screen_changes_lines_from_engine_record(monkeypatch):
    from hyperlab.pages.engine.screens.versions import changes_lines
    from hyperlab.services import engines

    monkeypatch.setattr(
        engines,
        "engine_changes",
        lambda _target: [
            {"version": "0.3.0", "items": ["--window default 8 to 4", "added --tail-skip"]},
            {"version": "0.2.0", "items": ["initial"]},
        ],
    )
    lines = changes_lines({"file": "/engines/hyper.exe"})
    assert lines[0] == "0.3.0: --window default 8 to 4"
    assert lines[1] == "0.3.0: added --tail-skip"
    assert changes_lines(None) == []


def test_downgrade_newer_launcher_against_older_engine(tmp_path, monkeypatch):
    # Rollback direction: a launcher saved under a NEWER engine (with flags
    # the older binary never had) resolves against the older binary the
    # same safe way: unknown dropped+logged, user values kept.
    help_text = "--model F --window N --kv FMT\n"
    engine = _install(monkeypatch, tmp_path, help_text, "window=4 # t\n")
    saved = {
        "exe": str(engine),
        "args": ["--model", "m.gguf", "--window", "8", "--future-flag", "1", "--kv", "q4_0"],
        "sampling": {"temperature": 0.5},
        "port": 8080,
    }
    resolved, notes = runconfig.resolve_saved_config(saved, engine)
    assert resolved["args"] == ["--model", "m.gguf", "--window", "8", "--kv", "q4_0"]
    assert any("--future-flag" in n for n in notes)
    assert resolved["sampling"] == {"temperature": 0.5}


def test_engine_sort_is_version_aware_newest_first():
    from hyperlab.services.catalog_store import sort_rows

    rows = [
        {"id": "a", "family": "qwen4", "exe": r"C:\engines\hyper-0.9.0.exe", "name": "old"},
        {"id": "b", "family": "qwen4", "exe": r"C:\engines\hyper-0.10.0.exe", "name": "new"},
        {"id": "c", "family": "qwen4", "name": "no engine named"},
    ]
    ordered = [r["id"] for r in sort_rows(rows)]
    assert ordered.index("b") < ordered.index("a")  # 0.10.0 ahead of 0.9.0


def test_arch_probe_falls_back_to_plain_defaults(tmp_path, monkeypatch):
    engine = tmp_path / "hyper.exe"
    engine.write_bytes(b"fake")
    runconfig._DEFAULTS_CACHE.clear()

    def fake_run(argv, **kwargs):  # noqa: ANN001
        if "--arch" in argv:
            return _FakeDone("unknown option --arch\n")
        return _FakeDone("window=4 # t\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert runconfig.probe_engine_defaults(engine, "qwen4") == {"window": "4"}


def test_updated_marker_shows_once_per_resolution(tmp_path, monkeypatch):
    from hyperlab.services import model_rows, runconfig

    engine = tmp_path / "hyper.exe"
    engine.write_bytes(b"fake")
    runconfig._PROBE_CACHE.clear()
    runconfig._DEFAULTS_CACHE.clear()
    monkeypatch.setattr(
        subprocess, "run",
        _fake_run_factory("--model F --window N --kv FMT\n", "window=4 # t\n"),
    )
    monkeypatch.setattr(runconfig, "resolve_engine", lambda _lab: engine)
    monkeypatch.setattr(model_rows, "_lab", lambda lab=None: object())
    # The marker is cache-only (never blocks a load): pre-warm the probe.
    runconfig.probe_engine_options(engine)
    runconfig.probe_engine_defaults(engine)
    row = {"id": "a", "args": {"--model": "m.gguf", "--gone-flag": "1"}}
    model_rows._mark_updated_once([row], None)
    assert row.get("_updated_once") is True
    assert row.get("_resolved_seen")
    # What changed is carried on the row for the editor to show.
    assert any("--gone-flag" in n for n in row.get("_resolved_notes") or [])
    # Second load with the stamp persisted: no marker again.
    row2 = dict(row)
    row2.pop("_updated_once", None)
    model_rows._mark_updated_once([row2], None)
    assert "_updated_once" not in row2


def test_unprobeable_engine_never_guesses_a_drop(tmp_path, monkeypatch):
    engine = _install(monkeypatch, tmp_path, "", "")
    saved = {"exe": str(engine), "args": ["--model", "m.gguf", "--anything", "1"]}
    resolved, notes = runconfig.resolve_saved_config(saved, engine)
    assert resolved["args"] == saved["args"]
    assert notes == []
