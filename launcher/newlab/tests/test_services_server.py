"""Fake server lifecycle, health states and the port refusal.

No engine, no server, no socket: the factory, the HTTP getter, the port probe
and the holder lookup are all injected.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab.services import server as server_module  # noqa: E402
from hyperlab.services.server import (  # noqa: E402
    HEALTH_BUDGET_S,
    PortHolder,
    ServerService,
)


class FakeProcess:
    def __init__(self, events: list, pid: int = 4242) -> None:
        self.events = events
        self.pid = pid
        self.code: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self.code

    def terminate(self) -> None:
        self.terminated = True
        self.code = 0
        self.events.append("terminate")

    def wait(self, timeout: float | None = None) -> int | None:
        self.events.append("wait")
        return self.code

    def kill(self) -> None:
        self.terminated = True
        self.code = 1


def make_lab(tmp_path: Path) -> catalog.LabPaths:
    dev = tmp_path / "dev"
    (dev / "serve").mkdir(parents=True, exist_ok=True)
    (dev / "serve" / "server.py").write_text("print('fake')", encoding="utf-8")
    home = tmp_path / "lab"
    (home / "logs").mkdir(parents=True, exist_ok=True)
    (home / "run").mkdir(parents=True, exist_ok=True)
    engine = dev / "build" / "hyper.exe"
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_bytes(b"engine")
    models = home / "models.json"
    models.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "qwen-test",
                        "name": "Qwen test",
                        "title": "Qwen test",
                        "gguf": str(tmp_path / "model.gguf"),
                        "port": 8099,
                        "ctx": "131072",
                        "kv": "q4_0",
                        "threads": "6",
                        "batch": "1024",
                        "draft": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return replace(
        catalog.paths(),
        dev_root=dev,
        lab_home=home,
        runtime_models_file=models,
        models_file=home / "models.repo.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=engine,
        logs_dir=home / "logs",
        run_dir=home / "run",
    )


def service(tmp_path: Path, http, *, probe=None, holder=None, factory=None):
    events: list = []
    lab = make_lab(tmp_path)
    calls: list = []

    def default_factory(argv, cwd, log):
        calls.append((argv, cwd, log))
        return FakeProcess(events)

    proc = ServerService(
        lab,
        process_factory=factory or default_factory,
        http=http,
        probe=probe or (lambda port: False),
        holder=holder or (lambda port: None),
        clock=lambda: 1000.0,
    )
    return proc, events, calls


def test_start_writes_config_uses_serve_and_stops_by_pid(tmp_path: Path) -> None:
    last: dict = {}

    def http(url: str, timeout: float):
        last["url"] = url
        last["timeout"] = timeout
        return 200, json.dumps({"loaded": True, "max_context": 131072, "model": "qwen-test"})

    svc, events, calls = service(tmp_path, http)
    started = svc.start()
    assert started.ok, started.message
    assert started.message.startswith("started Qwen test on port 8099")
    argv, cwd, log = calls[0]
    assert argv[1] == str(Path("serve") / "server.py")
    assert argv[2:5] == ["--engine", "strata", "--port"]
    # The port the run file and the page name is the port the server binds.
    assert argv[5] == "8099"
    assert argv[6] == "--config"
    run_file = Path(argv[7])
    assert run_file.is_file()
    config = json.loads(run_file.read_text(encoding="utf-8"))
    assert config["args"][:2] == ["--model", str(tmp_path / "model.gguf")]
    assert config["port"] == 8099
    assert config["args"].count("--no-draft") == 1
    assert svc.is_alive()
    assert svc.snapshot().pid == 4242
    assert log == tmp_path / "lab" / "logs" / "qwen-test.log"

    health = svc.check_health()
    assert health.state == "ready"
    assert health.loaded is True
    assert health.ctx == 131072
    assert last["url"] == "http://127.0.0.1:8099/health"
    assert last["timeout"] == HEALTH_BUDGET_S == 1.5
    assert svc.status_word() == "READY"

    stopped = svc.stop()
    assert stopped.ok
    assert svc.snapshot().pid is None
    assert svc.check_health().state == "stopped"


def test_health_states_loading_failed_and_starting(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path, lambda url, timeout: (200, '{"loaded": false}'))
    svc.start()
    assert svc.check_health().state == "loading"
    assert svc.status_word() == "LOADING"

    svc2, _e, _c = service(tmp_path, lambda url, timeout: (503, "busy"))
    svc2.start()
    bad = svc2.check_health()
    assert bad.state == "failed" and bad.status_code == 503

    def boom(url: str, timeout: float):
        raise OSError("refused")

    svc3, _e, _c = service(tmp_path, boom)
    svc3.start()
    starting = svc3.check_health()
    assert starting.state == "starting"

    # The same request after the startup grace is a failure, not a ready word.
    svc4, _e, _c = service(tmp_path, boom)
    svc4.start()
    svc4._started_at = svc4._started_at - 120  # noqa: SLF001 - simulate elapsed time
    assert svc4.check_health().state == "failed"


def test_port_in_use_refusal_names_holder_and_pid(tmp_path: Path) -> None:
    holder = PortHolder(8099, "python.exe", 7777)
    svc, _events, calls = service(
        tmp_path, lambda url, timeout: (200, "{}"), probe=lambda port: True,
        holder=lambda port: holder,
    )
    result = svc.start()
    assert result.ok is False
    assert "python.exe" in result.message and "7777" in result.message
    assert "will not stop it" in result.message
    assert calls == []
    assert not list((tmp_path / "lab" / "run").glob("*.json"))
    assert svc.snapshot().holder == holder


def test_restart_stops_the_first_process_and_starts_a_second(tmp_path: Path) -> None:
    pids = iter((11, 22))
    events: list = []
    calls: list = []
    lab = make_lab(tmp_path)

    def factory(argv, cwd, log):
        calls.append(argv)
        return FakeProcess(events, pid=next(pids))

    svc = ServerService(
        lab, process_factory=factory, http=lambda url, timeout: (200, '{"loaded": true}'),
        probe=lambda port: False, clock=lambda: 5.0,
    )
    assert svc.start().ok
    result = svc.restart()
    assert result.ok, result.message
    assert len(calls) == 2
    assert "terminate" in events
    assert svc.snapshot().pid == 22


def test_start_warns_once_when_the_model_needs_more_ram(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(server_module, "model_need_gib", lambda model: 21.0)

    def make(ram_gib: float, where: Path):
        (where / "model.gguf").parent.mkdir(parents=True, exist_ok=True)
        (where / "model.gguf").write_bytes(b"gguf")
        lab = make_lab(where)
        events: list = []
        calls: list = []

        def factory(argv, cwd, log):
            calls.append(argv)
            return FakeProcess(events)

        svc = ServerService(
            lab,
            process_factory=factory,
            http=lambda url, timeout: (200, '{"loaded": true}'),
            probe=lambda port: False,
            holder=lambda port: None,
            clock=lambda: 1000.0,
            stage_runner=lambda argv, on_line, cwd: 0,
            ram_gib=ram_gib,
        )
        return svc, calls, events

    enough, calls, _events = make(64.0, tmp_path / "enough")
    started = enough.start()
    assert started.ok, started.message
    assert started.message.startswith("started")
    assert calls

    low, low_calls, low_events = make(16.0, tmp_path / "low")
    refused = low.start()
    assert refused.ok is False
    assert "21 GB" in refused.message and "16 GB" in refused.message
    assert "page to disk" in refused.message
    assert low_calls == []
    assert "terminate" not in low_events

    confirmed = low.start(confirm=True)
    assert confirmed.ok, confirmed.message
    assert len(low_calls) == 1


def test_a_dead_process_reads_failed_with_its_last_log_line(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path, lambda url, timeout: (200, '{"loaded": true}'))
    svc.start()
    log = tmp_path / "lab" / "logs" / "qwen-test.log"
    log.write_text("starting\nhyper: unknown option --foo\n", encoding="utf-8")
    svc._process.code = 3  # noqa: SLF001 - the fake child exited
    assert svc.is_alive() is False
    snap = svc.snapshot()
    assert snap.state == "failed"
    assert "--foo" in snap.detail


def test_a_started_model_gets_its_launcher_arguments_and_no_unlisted_image_flag(
    tmp_path: Path,
) -> None:
    """The run config is the row's own argv, not a bare base plus --mmproj."""
    row = {
        "id": "qwen-test",
        "name": "Qwen test",
        "title": "Qwen test",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": str(tmp_path / "model.gguf"),
        "mmproj": str(tmp_path / "mmproj.gguf"),
        "vision": True,
        "port": 8099,
        "batch": "1024",
        "draft": True,
        "kv_rotate": True,
        "temp": "0.6",
        "lookup": "2",
        "tail_skip": "2",
        "args": {
            "--max-context": "131072",
            "--kv": "q4_0",
            "--kv-rotate": "on",
            "--prompt-batch": "1024",
            "--batch": "0",
            "--tail-skip": "2",
            "--temperature": "0.6",
        },
    }
    svc, _events, calls = service(
        tmp_path, lambda url, timeout: (200, '{"loaded": true}')
    )
    svc.lab.runtime_models_file.write_text(
        json.dumps({"models": [row]}), encoding="utf-8"
    )
    started = svc.start(row)
    assert started.ok, started.message
    config = json.loads(Path(calls[0][0][7]).read_text(encoding="utf-8"))
    args = config["args"]
    assert args[:2] == ["--model", str(tmp_path / "model.gguf")]
    assert '--kv-rotate' in args, args
    for flag, value in (
        ("--tail-skip", "2"),
        ("--temperature", "0.6"),
        ("--batch", "0"),
        ("--max-context", "131072"),
    ):
        assert flag in args, args
        assert args[args.index(flag) + 1] == value, args
    # This engine's --help does not list --mmproj, so no run may send it.
    assert "--mmproj" not in args, args
    assert "vision" not in config, config


def test_the_run_feed_carries_the_engine_percentage_then_the_server(
    tmp_path: Path,
) -> None:
    """The load view must see the engine's own "load: 42%" while the server starts."""
    svc, _events, _calls = service(tmp_path, lambda url, timeout: (200, "{}"))
    svc._model = {"id": "qwen-test"}  # noqa: SLF001 - the service's own row
    logs = svc.lab.logs_dir
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "qwen-test.engine.log").write_text(
        "hyper: load: 42% (weights)\n", encoding="utf-8"
    )
    (logs / "qwen-test.log").write_text(
        "chat http://127.0.0.1:8099/\n", encoding="utf-8"
    )
    lines = svc.feed_lines()
    assert any("42%" in line for line in lines), lines
    assert any("chat http" in line for line in lines), lines


def test_a_started_server_reads_loading_before_any_health_probe(tmp_path: Path) -> None:
    """A live process is loading or ready; a stale probe must not say stopped.

    The load view and the chip read this word, so a "stopped" here meant no
    load animation and a failed-looking launch (owner report 2026-12-02).
    """
    svc, _events, calls = service(tmp_path, lambda url, timeout: (200, '{"loaded": true}'))
    started = svc.start()
    assert started.ok, started.message
    assert calls, "the server process was started"
    assert svc.snapshot().state == "loading"
    assert svc.status_word() == "LOADING"
