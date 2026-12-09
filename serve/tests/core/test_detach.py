"""The --detach relaunch: the child command line, the log path, the flags, the marker.

A regression here is silent - the server starts but dies with the terminal - so the
test pins the pieces that make the difference: --detach removed from the child
argv, the child marker in the environment, and the detached creation flags.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from serve import detach


class _FakeProc:
    pid = 4242


def test_child_argv_drops_only_detach():
    argv = ["--engine", "hyper", "--config", "run.json", "--detach", "--port", "8080"]
    assert detach.child_argv(argv) == ["--engine", "hyper", "--config", "run.json", "--port", "8080"]


def test_log_path_defaults_to_the_port(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert detach.log_path(8080, None) == str(tmp_path / "server-detached-8080.log")
    assert detach.log_path(8080, "x/y.log") == str((tmp_path / "x" / "y.log").resolve())


def test_log_path_follows_the_run_config(tmp_path):
    # A config in <lab>/run means the lab reads <lab>/logs/<stem>.log: a server
    # started outside the lab must write exactly there or its log is invisible.
    run = tmp_path / "run"
    logs = tmp_path / "logs"
    run.mkdir()
    logs.mkdir()
    cfg = run / "qwen4-1.json"
    assert detach.log_path(8080, None, str(cfg)) == str(logs / "qwen4-1.log")


def test_detach_relaunches_with_the_marker_and_flags(tmp_path, monkeypatch):
    seen = {}

    def fake_popen(cmd, **kw):
        seen["cmd"] = cmd
        seen.update(kw)
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    log = tmp_path / "s.log"
    rc = detach.detach_self(8080, ["--engine", "mock", "--detach"], str(log))

    assert rc == 0
    assert seen["cmd"][0] == detach.python_executable()
    if os.name == "nt" and getattr(sys, "_base_executable", sys.executable) != sys.executable:
        # Revert: launching the venv launcher lets its child open a console window.
        assert seen["cmd"][0] == sys._base_executable
        assert seen["env"]["__PYVENV_LAUNCHER__"] == sys.executable
    assert "--detach" not in seen["cmd"]
    assert seen["env"][detach._CHILD_ENV] == "1"
    assert log.exists()
    if os.name == "nt":
        assert seen["creationflags"] & detach._DETACHED_PROCESS
        assert seen["creationflags"] & detach._CREATE_NEW_PROCESS_GROUP
    else:
        assert seen["start_new_session"] is True
