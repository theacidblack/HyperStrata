"""The server log imprint: the engine binary's build stamp is probed from --version and cached.

Fails on revert: without engine_build_stamp the start line carries no commit, and a logged
speed record cannot be traced back to the source state that produced it.
"""
from pathlib import Path

from serve import engine_service as es


class _Done:
    stdout = "hyper 0.2.0\nbuild 2026-12-10T21:47:00Z+74eacd05a\ncuda arch 86\n"
    stderr = ""


def test_engine_build_stamp_parses_the_build_line(tmp_path: Path, monkeypatch) -> None:
    exe = tmp_path / "hyper_74eacd05a.exe"
    exe.write_bytes(b"engine")
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        return _Done()

    monkeypatch.setattr(es.subprocess, "run", fake_run)
    stamp = es.engine_build_stamp(exe)
    assert stamp == "2026-12-10T21:47:00Z+74eacd05a"
    assert calls[0][1] == "--version"
    # Cached per file identity: a second ask does not re-probe.
    assert es.engine_build_stamp(exe) == stamp
    assert len(calls) == 1


def test_engine_build_stamp_missing_file_is_empty(tmp_path: Path) -> None:
    assert es.engine_build_stamp(tmp_path / "no-such-engine.exe") == ""
