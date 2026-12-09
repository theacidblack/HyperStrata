"""The Lab's half of ``dev/docs/RUN-CONTRACT.md``.

The contract is the one description of what the Lab writes and the server
reads.  This test reads the document and checks the Lab's side against it: the
run config schema, the runtime record schema, the engine lines the feed parser
recognises, and the shared state vocabulary.  It never imports the server.

The thread probe is checked here too: it must catch a real UI-thread disk read
that still exists (V-CORE-07, ``ServerService.feed_lines``) and must be clean
for the same work on a worker thread.
"""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import pytest

from hyperlab import catalog
from hyperlab.services import run_feed, runtime_state, server
from support.labfixtures import make_lab
from support.thread_probe import ThreadProbe

DOC = Path(__file__).resolve().parents[3] / "docs" / "RUN-CONTRACT.md"

# --------------------------------------------------------------------------
# The document
# --------------------------------------------------------------------------


def _doc() -> str:
    return DOC.read_text(encoding="utf-8")


def _block_after(heading: str) -> dict:
    """The first ```json block after one heading, as a value."""
    text = _doc()
    start = text.index(heading)
    fence = text.index("```json", start) + len("```json")
    end = text.index("```", fence)
    return json.loads(text[fence:end])


def _table_after(heading: str) -> list[list[str]]:
    """The rows of the first markdown table after one heading, header dropped."""
    lines = _doc().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == heading)
    rows: list[list[str]] = []
    for line in lines[start + 1:]:
        if line.startswith("#"):
            break
        if not line.strip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(set(cell) <= {"-", ":"} for cell in cells):
            continue
        rows.append(cells)
    return rows[1:]


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------

CONFIG_REQUIRED = (
    "launcher_id",
    "args",
    "cwd",
    "tokenizer",
    "model_name",
    "display_name",
    "log",
    "port",
    "open_browser",
    "tick",
    "sampling",
)
CONFIG_TYPES = {
    "schema": int,
    "launcher_id": str,
    "args": list,
    "cwd": str,
    "tokenizer": str,
    "model_name": str,
    "display_name": str,
    "log": str,
    "port": int,
    "open_browser": bool,
    "tick": int,
    "sampling": dict,
    "exe": str,
    "arch": str,
    "env": dict,
    "preset": str,
    "engine_notes": list,
    "engine_probed": bool,
    "preserve_thinking": bool,
    "reasoning_loop_recovery": str,
    "vision": dict,
    "vision_in_engine": bool,
}
SAMPLING_TYPES = {
    "temperature": float,
    "top_p": float,
    "top_k": int,
    "min_p": float,
    "presence_penalty": float,
}


def _kind(value, expected) -> bool:
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, expected)


def validate_run_config(value) -> list[str]:
    """The contract's rules for a run config, as a list of problems."""
    if not isinstance(value, dict):
        return ["run config is not an object"]
    errors = [f"missing {key}" for key in CONFIG_REQUIRED if key not in value]
    for key, expected in CONFIG_TYPES.items():
        if key in value and not _kind(value[key], expected):
            errors.append(f"{key} is not {expected.__name__}")
    if "schema" in value and value["schema"] != 1:
        errors.append(f"schema {value['schema']!r} is not 1")
    if isinstance(value.get("args"), list) and not all(
        isinstance(arg, str) for arg in value["args"]
    ):
        errors.append("args holds a non-string")
    if isinstance(value.get("env"), dict) and not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value["env"].items()
    ):
        errors.append("env holds a non-string")
    if isinstance(value.get("port"), int) and not 1 <= value["port"] <= 65535:
        errors.append("port is out of range")
    if isinstance(value.get("tick"), int) and not 1 <= value["tick"] <= 5:
        errors.append("tick is out of range")
    sampling = value.get("sampling")
    if isinstance(sampling, dict):
        for key, expected in SAMPLING_TYPES.items():
            if key not in sampling:
                errors.append(f"sampling is missing {key}")
            elif not _kind(sampling[key], expected):
                errors.append(f"sampling.{key} has the wrong type")
    return errors


RUNTIME_REQUIRED = ("schema", "updated_at")
RUNTIME_TYPES = {
    "schema": int,
    "launcher_id": str,
    "run_config": str,
    "pid": (int, type(None)),
    "port": int,
    "state": str,
    "phase": str,
    "model": str,
    "started_at": (int, float, type(None)),
    "updated_at": (int, float),
    "exit_code": (int, type(None)),
    "server_log": str,
    "engine_log": str,
    "last_error": str,
    "last_task": (dict, type(None)),
}


def validate_runtime_record(value) -> list[str]:
    """The contract's rules for a runtime record, as a list of problems."""
    if not isinstance(value, dict):
        return ["runtime record is not an object"]
    errors = [f"missing {key}" for key in RUNTIME_REQUIRED if key not in value]
    for key, expected in RUNTIME_TYPES.items():
        if key in value and not isinstance(value[key], expected):
            errors.append(f"{key} has the wrong type")
    if value.get("schema") != 1:
        errors.append(f"schema {value.get('schema')!r} is not 1")
    task = value.get("last_task")
    if isinstance(task, dict):
        for key, expected in (("name", str), ("state", str), ("at", (int, float))):
            if not isinstance(task.get(key), expected):
                errors.append(f"last_task.{key} has the wrong type")
    return errors


def test_the_documented_run_config_matches_the_schema() -> None:
    sample = _block_after("### Run config example")
    assert validate_run_config(sample) == []
    assert sample["schema"] == 1
    for key in CONFIG_REQUIRED:
        broken = dict(sample)
        broken.pop(key)
        assert validate_run_config(broken), key


def test_the_run_config_schema_rejects_a_wrong_type() -> None:
    sample = _block_after("### Run config example")
    assert validate_run_config(dict(sample, port="8080"))
    assert validate_run_config(dict(sample, args="--model x"))
    assert validate_run_config(dict(sample, schema=2))
    assert validate_run_config(dict(sample, sampling={"temperature": "hot"}))


def test_a_config_without_schema_is_version_one() -> None:
    """Phase 0: the writer does not emit schema yet, so a missing one means 1."""
    sample = dict(_block_after("### Run config example"))
    sample.pop("schema")
    assert validate_run_config(sample) == []


def test_the_documented_runtime_record_matches_the_schema() -> None:
    sample = _block_after("### Runtime record example")
    assert validate_runtime_record(sample) == []
    assert sample["schema"] == runtime_state.SCHEMA
    for key in RUNTIME_REQUIRED:
        broken = dict(sample)
        broken.pop(key)
        assert validate_runtime_record(broken), key
    assert validate_runtime_record(dict(sample, schema=2))
    assert validate_runtime_record(dict(sample, last_task={"name": "start"}))
    # The record is a cache under run/.runtime/, not a run config beside them.
    path = runtime_state.runtime_path(Path("run"), sample["launcher_id"])
    assert path.parent.name == ".runtime"
    assert path.name == f"{sample['launcher_id']}{runtime_state.SUFFIX}"


# --------------------------------------------------------------------------
# Log grammar and vocabulary
# --------------------------------------------------------------------------


def test_the_documented_engine_lines_name_the_phase_the_feed_parser_reads() -> None:
    examples = _block_after("### Log line examples")["engine"]
    assert examples
    for case in examples:
        assert server.phase_of([case["line"]]) == case["phase"], case


def test_the_state_vocabulary_is_one_table() -> None:
    expected = {
        "idle",
        "queued",
        "preparing",
        "loading",
        "ready",
        "working",
        "draining",
        "stopping",
        "stopped",
        "failed",
        "unresponsive",
        "recovering",
        "cancelling",
        "cancelled",
    }
    rows = _table_after("## 5. Run state vocabulary")
    states = [row[0].strip("`") for row in rows]
    assert set(states) == expected
    assert len(states) == len(set(states))
    for row in rows:
        state, base = row[0].strip("`"), row[1]
        assert run_feed.base_state(state) == base.split()[0], row
    # Phases and the finished word are not states.
    for word in ("prefill", "answering", "done"):
        assert word not in states


# --------------------------------------------------------------------------
# Thread probe
# --------------------------------------------------------------------------


def _service_with_log(tmp_path: Path) -> server.ServerService:
    lab = make_lab(tmp_path)
    service = server.ServerService(lab)
    service._model = {"id": "qwen-test", "name": "Qwen test", "port": 8099}
    log = catalog.run_logs_dir(lab) / "qwen-test.engine.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("ready: http://127.0.0.1:8099\n", encoding="utf-8")
    return service


def test_the_probe_records_a_file_read_on_the_thread_that_made_it(tmp_path: Path) -> None:
    path = tmp_path / "read-me.txt"
    path.write_text("x", encoding="utf-8")
    with ThreadProbe() as probe:
        path.read_text(encoding="utf-8")
    assert probe.ui_events("file-read")


def test_the_probe_records_subprocess_and_socket_calls(monkeypatch) -> None:
    import socket

    calls: list[tuple] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: calls.append(args))

    class FakeSocket:
        def connect(self, address):
            calls.append(address)

    monkeypatch.setattr(socket, "socket", FakeSocket)
    with ThreadProbe() as probe:
        subprocess.Popen(["echo"])
        socket.socket().connect(("127.0.0.1", 1))
    assert probe.ui_events("subprocess")
    assert probe.ui_events("socket")


@pytest.mark.xfail(
    strict=True,
    reason="V-CORE-07: ServerService.feed_lines reads both logs on the UI thread; Phase 1 moves it to a worker",
)
def test_the_known_offender_does_no_ui_thread_io(tmp_path: Path) -> None:
    service = _service_with_log(tmp_path)
    with ThreadProbe() as probe:
        service.feed_lines()
    assert probe.ui_events() == []


def test_a_worker_path_does_no_ui_thread_io(tmp_path: Path) -> None:
    service = _service_with_log(tmp_path)
    lines: list[list[str]] = []

    def work() -> None:
        lines.append(service.feed_lines())

    with ThreadProbe() as probe:
        worker = threading.Thread(target=work, name="run-feed-worker")
        worker.start()
        worker.join()
    assert lines and lines[0], "the worker read no line"
    assert probe.ui_events() == []
    assert probe.events_on("run-feed-worker", "file-read"), "the read did not happen on the worker"


@pytest.mark.xfail(
    strict=True,
    reason="V-SRV-01: adopt() probes the port and looks up its holder on the UI thread; Phase 1 moves it to a worker",
)
def test_the_known_adoption_offender_does_no_ui_thread_io(tmp_path: Path, monkeypatch) -> None:
    import socket

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: None)

    class FakeSocket:
        def connect(self, address):
            return None

    monkeypatch.setattr(socket, "socket", FakeSocket)
    lab = make_lab(tmp_path)

    def probe(port: int) -> bool:
        socket.socket().connect(("127.0.0.1", port))
        return True

    def holder(port: int) -> server.PortHolder:
        subprocess.Popen(["netstat", "-ano"])
        return server.PortHolder(port, "other.exe", 999, "other.exe")

    service = server.ServerService(lab, probe=probe, holder=holder)
    service._record_runtime = lambda: None
    with ThreadProbe() as probe_ctx:
        result = service.adopt()
    assert result.ok is False, result.message
    assert probe_ctx.ui_events() == []
