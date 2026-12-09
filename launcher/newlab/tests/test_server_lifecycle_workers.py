"""Server lifecycle work is cached and moved off the frame.

These tests pin the fixes for the Server-page cluster: pid liveness is cached,
the phase cache keys both logs, a snapshot computes phase once, a failed stop
keeps its handle and says so, a crashed child is reported, and an adopted stop
says it was forced.  The stream ring and the run record are bounded and durable.
No engine, server, socket or real subprocess runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab.pages.server import inference  # noqa: E402
from hyperlab.pages.server.panels.stream.panel import InferencePanel  # noqa: E402
from hyperlab.pages.server.summary import (  # noqa: E402
    context_text,
    kv_from_run_file,
    model_file_text,
    run_facts,
)
from hyperlab.services import runtime_state  # noqa: E402
from hyperlab.services import server as server_module  # noqa: E402
from hyperlab.services.server import (  # noqa: E402
    AdoptedProcess,
    PortHolder,
    ServerService,
    _pid_alive,
)

REQUEST_LINE = (
    "hyper serve: prompt 10 tokens = 0 reused + 10 read in 10 ms "
    "(1000.0 tok/s), 5 generated in 5 ms (1000.0 tok/s)"
)


def make_lab(tmp_path: Path) -> catalog.LabPaths:
    dev = tmp_path / "dev"
    home = tmp_path / "lab"
    for folder in (dev / "serve", home / "logs", home / "run"):
        folder.mkdir(parents=True, exist_ok=True)
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=home / "models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=dev / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=home / "gpu_lanes.json",
        logs_dir=home / "logs",
        run_dir=home / "run",
    )


# --------------------------------------------------------------------------
# V-SRV-02: liveness is cached per pid
# --------------------------------------------------------------------------
def test_pid_liveness_is_cached_for_a_second(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(argv: list[str]) -> str:
        calls.append(argv)
        return '"python.exe","123","Console","1","10,000 K"\n'

    monkeypatch.setattr(server_module, "_run_text", fake_run)
    monkeypatch.setattr(server_module.platform, "is_windows", lambda: True)
    server_module._PID_ALIVE_CACHE.clear()

    assert _pid_alive(123, now=10.0) is True
    assert _pid_alive(123, now=10.5) is True, "a second poll inside the TTL is cached"
    assert len(calls) == 1
    assert _pid_alive(123, now=11.5) is True
    assert len(calls) == 2, "the answer is asked again after the TTL"


# --------------------------------------------------------------------------
# V-SRV-08: the phase cache keys both logs
# --------------------------------------------------------------------------
def test_phase_cache_key_follows_the_engine_log(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc = ServerService(lab)
    svc._model = {"id": "qwen-test"}
    svc._run_file = lab.run_dir / "qwen-test.json"
    engine = svc.engine_log_path()
    server = svc.log_path()
    assert engine is not None and server is not None
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_text("READY\n", encoding="utf-8")
    server.write_text("listening\n", encoding="utf-8")

    before = svc._feed_key()
    assert svc._feed_key() == before, "an unchanged feed keeps one key"
    engine.write_text("READY\nprefill 10/10\n", encoding="utf-8")
    assert svc._feed_key() != before, "a change only in the engine log is seen"


# --------------------------------------------------------------------------
# V-SRV-09: one phase per snapshot
# --------------------------------------------------------------------------
def test_a_snapshot_computes_phase_once(tmp_path: Path) -> None:
    svc = ServerService(make_lab(tmp_path))
    calls: list[str] = []

    def counted() -> str:
        calls.append("phase")
        return "ready"

    svc.phase = counted  # type: ignore[method-assign]
    snap = svc.snapshot()
    assert snap.phase == "ready"
    assert len(calls) == 1, "state and phase must share one read"


# --------------------------------------------------------------------------
# V-SRV-22/23/24: a stop tells the truth
# --------------------------------------------------------------------------
class StubbornProcess:
    pid = 99

    def poll(self):
        return None

    def terminate(self) -> None:
        raise OSError("cannot terminate")

    def wait(self, timeout=None):
        raise OSError("cannot wait")

    def kill(self) -> None:
        raise OSError("cannot kill")


class CrashedProcess:
    def __init__(self, code: int = 3) -> None:
        self.pid = 77
        self.code = code

    def poll(self):
        return self.code

    def terminate(self) -> None:
        pass

    def wait(self, timeout=None):
        return self.code

    def kill(self) -> None:
        pass


def test_a_failed_stop_keeps_the_handle_and_records_the_state(tmp_path: Path) -> None:
    svc = ServerService(make_lab(tmp_path))
    stubborn = StubbornProcess()
    svc._process = stubborn
    svc._probe = lambda port: False
    result = svc.stop()
    assert result.ok is False
    assert svc._process is stubborn, "the handle to an unstopped process is never dropped"
    assert "Task Manager" in result.message
    assert svc.snapshot().state == "failed"


def test_a_crashed_child_is_reported_with_its_line_and_a_way_out(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc = ServerService(lab)
    svc._run_file = lab.run_dir / "qwen-test.json"
    svc._model = {"id": "qwen-test"}
    log = svc.log_path()
    assert log is not None
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("fatal: out of memory\n", encoding="utf-8")
    svc._process = CrashedProcess(3)
    svc._probe = lambda port: False
    result = svc.stop()
    assert result.ok is False
    assert "out of memory" in result.message.lower() or "memory" in result.message.lower()
    assert "retry" in result.message.lower()


def test_an_adopted_stop_says_it_was_forced(tmp_path: Path) -> None:
    class QuickAdopted(AdoptedProcess):
        def wait(self, timeout=None):
            self._ended = 0
            return 0

    ended: list[tuple[int, bool]] = []
    adopted = QuickAdopted(
        55, alive=lambda pid: True, end=lambda pid, force: ended.append((pid, force))
    )
    svc = ServerService(make_lab(tmp_path))
    svc._process = adopted
    svc._probe = lambda port: False
    result = svc.stop()
    assert result.ok is True
    assert "forced stop" in result.message and "adopted" in result.message
    assert ended == [(55, True)]


# --------------------------------------------------------------------------
# V-SRV-12: a bounded ring with running totals
# --------------------------------------------------------------------------
def _request(prompt: int, decode: float) -> inference.Request:
    return inference.Request(
        prompt=prompt, output=1, decode=decode, prefill=10.0, read_ms=1.0, decode_ms=1.0
    )


def test_the_running_totals_match_a_full_rescan() -> None:
    rows = [_request(10, 100.0), _request(20, 50.0), _request(30, 60.0)]
    acc = inference.SummaryAccumulator()
    for row in rows:
        acc.add(row)
    assert acc.summary() == inference.summarise(rows)

    # The peak leaves the window: it is recomputed, not kept stale.
    acc.remove(rows[0])
    rest = rows[1:]
    acc.add(_request(40, 70.0))
    rest = rest + [_request(40, 70.0)]
    assert acc.summary() == inference.summarise(rest)


def test_the_stream_ring_stays_bounded_and_its_summary_agrees() -> None:
    panel = InferencePanel()
    lines = [REQUEST_LINE] * (inference.MAX_RECORDS + 100)
    panel.advance(lines)
    assert len(panel._rows) == inference.MAX_RECORDS
    # The ring is bounded for display; the summary is the whole parsed run.
    assert panel.summary() == inference.summarise(inference.scan(lines).records)

    lines = lines + [REQUEST_LINE]
    panel.advance(lines)
    assert len(panel._rows) == inference.MAX_RECORDS
    assert panel.summary() == inference.summarise(inference.scan(lines).records)


# --------------------------------------------------------------------------
# V-SRV-03: one parse of the run config
# --------------------------------------------------------------------------
def test_run_facts_are_parsed_once_and_reused(tmp_path: Path) -> None:
    run = tmp_path / "qwen.json"
    run.write_text(
        json.dumps(
            {
                "args": [
                    "--model",
                    "C:/models/qwen.gguf",
                    "--max-context",
                    "1024",
                    "--kv",
                    "q4_0",
                ]
            }
        ),
        encoding="utf-8",
    )
    facts = run_facts(run)
    assert facts.model.endswith("qwen.gguf")
    assert facts.context == 1024 and facts.kv == "q4_0"
    missing = tmp_path / "gone.json"
    assert context_text(None, missing, facts=facts) == "1,024"
    assert kv_from_run_file(missing, facts=facts) == "q4_0"
    assert model_file_text(missing, facts=facts).endswith("qwen.gguf")


# --------------------------------------------------------------------------
# V-CORE-08: durable run record and boot reconciliation
# --------------------------------------------------------------------------
def test_the_run_record_is_written_atomically_and_read_back(tmp_path: Path) -> None:
    record = {
        "schema": runtime_state.SCHEMA,
        "launcher_id": "qwen-test",
        "pid": 123,
        "port": 8080,
        "state": "ready",
        "model": "Qwen",
        "updated_at": 1.0,
    }
    path = runtime_state.write_record(tmp_path, record)
    assert path is not None and path.name == "qwen-test.runtime.json"
    assert runtime_state.read_record(path) == record
    assert runtime_state.latest_record(tmp_path) == (path, record)


def test_boot_reconciliation_marks_a_dead_record_and_never_kills_a_stranger(
    tmp_path: Path,
) -> None:
    dead = {
        "schema": runtime_state.SCHEMA,
        "launcher_id": "dead",
        "pid": 1,
        "port": 8080,
        "state": "ready",
        "model": "Qwen",
        "updated_at": 1.0,
    }
    runtime_state.write_record(tmp_path, dead)
    sentence = runtime_state.reconcile(
        tmp_path,
        pid_alive=lambda pid: False,
        port_holder=lambda port: None,
        port_open=lambda port: False,
        updated_at=2.0,
    )
    assert "is gone" in sentence
    _path, record = runtime_state.latest_record(tmp_path)
    assert record["state"] == "stopped"

    # A live pid that does not hold the port is named and left alone.
    stranger = dict(dead, launcher_id="alive", pid=2, state="ready", updated_at=3.0)
    runtime_state.write_record(tmp_path, stranger)
    sentence = runtime_state.reconcile(
        tmp_path,
        pid_alive=lambda pid: True,
        port_holder=lambda port: PortHolder(port, "other.exe", 999),
        port_open=lambda port: True,
        updated_at=4.0,
    )
    assert "left alone" in sentence
    _path, record = runtime_state.latest_record(tmp_path)
    assert record["state"] == "unresponsive"


@pytest.mark.parametrize("suffix", [".runtime.json"])
def test_a_runtime_record_is_never_read_as_a_run_config(tmp_path: Path, suffix: str) -> None:
    from hyperlab.pages.server.runfiles import is_run_config

    assert is_run_config(tmp_path / f"qwen{suffix}") is False
