"""Fake server lifecycle, health states and the port refusal.

No engine, no server, no socket: the factory, the HTTP getter, the port probe
and the holder lookup are all injected.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from gguf_stub import write_gguf  # noqa: E402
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
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    # A ready tokenizer pack, so a start goes straight to the process.
    pack = home / "packs" / "qwen-test" / "tokenizer"
    pack.mkdir(parents=True, exist_ok=True)
    for name in ("vocab.json", "token_type.json", "tokenizer.json", "merges.txt"):
        (pack / name).write_text("{}", encoding="utf-8")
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
    # These tests were written when every run wrote both logs.  Keep that
    # here; the Settings default is exercised by test_log_switches.py.
    (home / "settings.json").write_text(
        json.dumps({"server_log": True, "engine_log": True}), encoding="utf-8"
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
    assert argv[2:5] == ["--engine", "hyper", "--port"]
    # The port the run file and the page name is the port the server binds.
    assert argv[5] == "8099"
    assert argv[6] == "--config"
    run_file = Path(argv[7])
    assert run_file.is_file()
    config = json.loads(run_file.read_text(encoding="utf-8"))
    assert config["args"][:2] == ["--model", str(tmp_path / "model.gguf")]
    assert config["port"] == 8099
    assert config["args"].count("--draft") == 1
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
    (tmp_path / "mmproj.gguf").write_bytes(b"projector")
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


# --------------------------------------------------------------------------
# The start path's own refusals and the failed-run clear
# --------------------------------------------------------------------------
def test_a_factory_that_raises_leaves_a_failed_state_with_a_detail(
    tmp_path: Path,
) -> None:
    """C3: an app-pushed load view must finish at once, not after 180 s."""

    def boom(argv, cwd, log):
        raise OSError("no python here")

    svc, _events, _calls = service(
        tmp_path, lambda url, timeout: (200, "{}"), factory=boom
    )
    result = svc.start()
    assert result.ok is False
    assert "no python here" in result.message
    snap = svc.snapshot()
    assert snap.state == "failed"
    assert snap.detail
    assert "no python here" in snap.detail


def test_a_retry_clears_the_previous_failure_before_the_tokenizer_runs(
    tmp_path: Path,
) -> None:
    """C4: the load view is pushed before start, so the old error goes first."""
    svc, _events, _calls = service(tmp_path, lambda url, timeout: (200, "{}"))
    svc._last_error = "the server did not start: old news"  # noqa: SLF001
    svc._health = server_module.Health("failed", svc._last_error)  # noqa: SLF001
    seen: list = []

    def stage(argv, on_line, cwd):
        seen.append(svc.snapshot().state)
        return 0

    svc._stage = stage  # noqa: SLF001 - the tokenizer stage stand-in
    # A stale pack forces the stage, which then reads the state a load view sees.
    vocab = tmp_path / "lab" / "packs" / "qwen-test" / "tokenizer" / "vocab.json"
    vocab.write_text("{}", encoding="utf-8")
    gguf = tmp_path / "model.gguf"
    os.utime(vocab, (gguf.stat().st_atime, gguf.stat().st_mtime - 10))
    started = svc.start()
    assert started.ok, started.message
    # The start is visible from its first gate: the load view sees "starting",
    # not the previous run's failure and not a stopped server.
    assert seen == ["starting"], seen
    assert svc.snapshot().state == "loading"


def test_a_failed_run_can_be_cleared_without_a_start(tmp_path: Path) -> None:
    """H2: the clear drops the error, the health word and the phase cache."""
    svc, _events, _calls = service(tmp_path, lambda url, timeout: (200, "{}"))
    svc._last_error = "the server exited (code 1)"  # noqa: SLF001
    svc._health = server_module.Health("failed", svc._last_error)  # noqa: SLF001
    svc._phase_word = "failed"  # noqa: SLF001
    assert svc.snapshot().state == "failed"

    cleared = svc.clear_failure()
    assert cleared.ok, cleared.message
    snap = svc.snapshot()
    assert snap.state == "stopped"
    assert snap.detail == "no server is running"
    assert svc.status_word() == "STOPPED"


def test_models_reads_the_catalog_not_shipped_seeds(tmp_path: Path) -> None:
    """The Launchers list is the Models list: seeds with no file never show."""
    svc, _events, _calls = service(tmp_path, lambda url, timeout: (200, "{}"))
    seeds = [
        {
            "id": f"seed-{index}",
            "name": f"Shipped {index}",
            "title": f"Shipped {index}",
            "gguf": "",
        }
        for index in range(3)
    ]
    svc.lab.models_file.write_text(json.dumps({"models": seeds}), encoding="utf-8")
    svc.lab.runtime_models_file.write_text(
        json.dumps({"models": seeds}), encoding="utf-8"
    )
    assert svc.models() == []


def test_start_refuses_the_first_validate_row_error_before_a_process(
    tmp_path: Path,
) -> None:
    """A context the editor refuses must not reach a process."""
    svc, _events, calls = service(tmp_path, lambda url, timeout: (200, "{}"))
    row = {
        "id": "qwen-test",
        "name": "Qwen test",
        "title": "Qwen test",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": str(tmp_path / "model.gguf"),
        "port": 8099,
        "ctx": "4096",
        "kv": "q4_0",
        "threads": "6",
        "batch": "1024",
        "draft": False,
    }
    svc.lab.runtime_models_file.write_text(
        json.dumps({"models": [row]}), encoding="utf-8"
    )
    started = svc.start()
    assert started.ok is False
    assert "context is outside 131072..262144" in started.message
    assert calls == []


def test_the_port_holder_carries_the_command_so_an_own_server_is_known(
    tmp_path: Path, monkeypatch
) -> None:
    """H3: a stale serve/server.py on the port is recognised, not refused."""
    netstat = "  TCP    127.0.0.1:8099    0.0.0.0:0    LISTENING    4321\n"
    tasklist = '"python.exe","4321","Console","1","10,000 K"\n'
    command = "python.exe serve/server.py --engine hyper --port 8099\n"

    def fake_run(argv):
        name = Path(argv[0]).name.lower()
        if name == "netstat":
            return netstat
        if name == "tasklist":
            return tasklist
        if name == "powershell":
            return command
        return ""

    monkeypatch.setattr(server_module, "_run_text", fake_run)
    monkeypatch.setattr(server_module.platform, "is_windows", lambda: True)
    holder = server_module.port_holder(8099)
    assert holder is not None
    assert holder.pid == 4321
    assert holder.command.strip() == command.strip()
    assert holder.is_server is True

    # A failed read keeps the old fallback: no command, a foreign refusal.
    monkeypatch.setattr(server_module, "_run_text", lambda argv: "")
    fallback = server_module.port_holder(8099)
    assert fallback is not None
    assert fallback.command == ""
    assert fallback.is_server is False

    # POSIX reads the same command through /proc.
    monkeypatch.setattr(
        server_module,
        "_command_posix",
        lambda pid: "/usr/bin/python serve/server.py --port 8099",
    )
    monkeypatch.setattr(
        server_module,
        "_run_text",
        lambda argv: 'users:(("python",pid=4321,fd=3))\n',
    )
    monkeypatch.setattr(server_module.platform, "is_windows", lambda: False)
    posix = server_module.port_holder(8099)
    assert posix is not None
    assert posix.is_server is True


def test_a_module_started_server_is_recognised_as_our_own() -> None:
    """A headless run may be `python -m serve.server`, not only a script path.

    The lab must adopt the server a subagent or a shell started, and must still
    refuse a stranger: only the serve entry point counts, the port alone never.
    """
    module = PortHolder(
        8099, "python.exe", 7, '"py" -m serve.server --engine hyper --port 8099'
    )
    assert module.is_server is True

    script = PortHolder(8099, "python.exe", 7, '"py" serve/server.py --port 8099')
    assert script.is_server is True

    for command in (
        '"py" -m something.else --port 8099',
        '"py" -m serve.serverish --port 8099',
        "nginx.exe -g daemon off",
        "",
    ):
        stranger = PortHolder(8099, "other.exe", 7, command)
        assert stranger.is_server is False, command


def test_start_refuses_a_model_the_engine_cannot_load(tmp_path: Path) -> None:
    """H9: the gate names the reason and no process is spawned."""
    svc, _events, calls = service(tmp_path, lambda url, timeout: (200, "{}"))
    (tmp_path / "model.gguf").unlink()
    missing = svc.start()
    assert missing.ok is False
    assert "cannot start" in missing.message
    assert "not there" in missing.message
    assert calls == []
    assert svc.snapshot().state == "failed"

    refused_svc, _e2, refused_calls = service(
        tmp_path, lambda url, timeout: (200, "{}")
    )
    # An architecture no family owns, written after make_lab.  The Inkling loop layout was
    # refused here once, but the lab loads it now, so it no longer tests the gate.
    write_gguf(tmp_path / "model.gguf", "llama")
    refused = refused_svc.start()
    assert refused.ok is False
    assert "cannot start" in refused.message
    assert "llama" in refused.message
    assert refused_calls == []


def test_one_shared_word_per_state() -> None:
    """The bar, the page and the load view name a state the same way."""
    assert server_module.state_word("starting") == "loading"
    assert server_module.state_word("loading") == "loading"
    assert server_module.state_word("resolve") == "loading"
    assert server_module.state_word("prefill") == "working"
    assert server_module.state_word("answering") == "working"
    assert server_module.state_word("done") == "ready"
    assert server_module.state_word("stopping") == "unloading"
    assert server_module.state_word("failed") == "failed"
    assert server_module.state_word("stopped") == "stopped"


def test_a_crashed_run_keeps_its_exit_code_in_the_snapshot(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path, lambda url, timeout: (200, "{}"))
    assert svc.start().ok
    (tmp_path / "lab" / "logs" / "qwen-test.log").write_text(
        "hyper: unknown option --foo\n", encoding="utf-8"
    )
    svc._process.code = 7  # noqa: SLF001 - the fake child exited
    snap = svc.snapshot()
    assert snap.state == "failed"
    assert snap.exit_code == 7, snap.exit_code
    assert "exit" in snap.detail.lower() or "--foo" in snap.detail
    assert svc.clear_failure().ok
    assert svc.snapshot().exit_code is None



def test_a_server_left_by_a_dead_lab_is_taken_over_and_can_be_stopped(
    tmp_path: Path,
) -> None:
    """The orphan of 2026-12-06: the lab died, the engine stayed loaded and unstoppable.

    A crash in the lab process left serve/server.py and hyper.exe running with the model in RAM.  The next
    lab had no handle, so the run was invisible and Stop was refused.  adopt() reads the port, accepts only
    this lab's own serve/server.py, and gives stop the pid it needs.
    """
    ends: list[tuple[int, bool]] = []
    held = PortHolder(8099, "python.exe", 5150,
                      '"py" serve/server.py --engine hyper --port 8099 --config run.json')
    run_file = (tmp_path / "dev" / "run.json").resolve()
    run_file.parent.mkdir(parents=True, exist_ok=True)
    run_file.write_text(json.dumps({"args": ["--model", "D:/models/Qwen3.6-Test.gguf",
                                             "--port", "8099"]}), encoding="utf-8")

    class FakeAdopted:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.code: int | None = None

        def poll(self) -> int | None:
            return self.code

        def terminate(self) -> None:
            ends.append((self.pid, False))
            self.code = 0

        def wait(self, timeout: float | None = None) -> int | None:
            return self.code

        def kill(self) -> None:
            ends.append((self.pid, True))
            self.code = 1

    svc, _events, _calls = service(
        tmp_path,
        lambda url, timeout: (200, "{}"),
        probe=lambda port: True,
        holder=lambda port: held,
    )
    svc._adopt_handle = FakeAdopted
    assert svc.snapshot().pid is None, "a fresh lab owns no server"
    taken = svc.adopt()
    assert taken.ok is True, taken.message
    assert svc.is_alive() is True
    assert svc.snapshot().pid == 5150
    assert "took over the running server" in taken.message
    # The command's --config names the run, so the adopted server still has a
    # model name and a log the page can show.
    assert svc.snapshot().run_file == run_file
    assert svc.log_path() == svc.lab.logs_dir / "run.log"
    assert svc.model_name == "Qwen3.6-Test"
    stopped = svc.stop()
    assert stopped.ok is True, stopped.message
    assert ends and ends[0][0] == 5150


def test_the_run_logs_are_read_once_per_change(tmp_path: Path, monkeypatch) -> None:
    """feed_lines runs several times a tick; an unchanged log is not read again."""
    svc, _events, _calls = service(tmp_path, lambda url, timeout: (200, "{}"))
    svc._model = {"id": "qwen-test", "gguf": str(tmp_path / "model.gguf")}
    for path in (svc.log_path(), svc.engine_log_path()):
        assert path is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("ready\n", encoding="utf-8")
    calls: list = []
    real = catalog.tail_text

    def counting(path, max_lines=400):
        calls.append(path)
        return real(path, max_lines=max_lines)

    monkeypatch.setattr(catalog, "tail_text", counting)
    svc.feed_lines()
    svc.feed_lines()
    assert len(calls) == 2                      # the server log and the engine log, once each
    svc.log_path().write_text("ready\ndone\n", encoding="utf-8")
    svc.feed_lines()
    assert len(calls) == 3                      # only the changed log is read again


def test_a_stranger_on_the_port_is_never_adopted(tmp_path: Path) -> None:
    """Only this lab's own serve/server.py is taken over; another program is left alone."""
    stranger = PortHolder(8099, "nginx.exe", 999, "nginx.exe -g daemon off")
    svc, _events, _calls = service(
        tmp_path,
        lambda url, timeout: (200, "{}"),
        probe=lambda port: True,
        holder=lambda port: stranger,
    )
    refused = svc.adopt()
    assert refused.ok is False
    assert svc.snapshot().pid is None, "a stranger is still reported as no server of ours"


def test_adopt_does_nothing_when_the_lab_already_owns_a_server(tmp_path: Path) -> None:
    svc, _events, _calls = service(
        tmp_path,
        lambda url, timeout: (200, json.dumps({"loaded": True, "max_context": 131072})),
        probe=lambda port: False,
        holder=lambda port: PortHolder(8099, "python.exe", 4242, "serve/server.py"),
    )
    assert svc.start().ok is True
    own = svc.snapshot().pid
    skipped = svc.adopt()
    assert skipped.ok is False
    assert "owns" in skipped.message
    assert svc.snapshot().pid == own, "the lab's own handle is never replaced by an adopted one"


def test_an_asked_unload_reads_as_unloading_before_the_stop_finishes(
    tmp_path: Path,
) -> None:
    """The unload answers its question at once; the blocking stop follows on a worker.

    2026-12-06: pressing Unload showed nothing for about ten seconds - the worker was probing the port and
    waiting for the child - and only then the model vanished.  begin_unload records the intent, so the one
    shared word says "unloading" while the stop is still running.
    """
    svc, _events, _calls = service(
        tmp_path,
        lambda url, timeout: (200, json.dumps({"loaded": True, "max_context": 131072})),
    )
    assert svc.start().ok is True
    assert svc.snapshot().state != "unloading", "a live run is not unloading yet"
    assert svc.begin_unload().ok is True
    assert svc.snapshot().state == "unloading"
    assert svc.phase() == "unloading"
    # The stop still ends the run; the early mark never stands in for it.
    assert svc.stop().ok is True
    assert svc.snapshot().state == "unloading"
    svc.check_unload()
    assert svc.snapshot().state in ("stopped", "unloading")


def test_begin_unload_with_nothing_running_is_not_a_stop(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path, lambda url, timeout: (200, "{}"))
    assert svc.begin_unload().ok is False
    assert svc.snapshot().state == "stopped"


def test_a_cancel_reaches_a_start_between_stages(tmp_path: Path) -> None:
    """A stop during the tokenizer stage ends the start at the next boundary."""
    import shutil

    lab = make_lab(tmp_path)
    # A missing pack forces the tokenizer stage; it is removed after make_lab,
    # which writes a ready one, so the stage really runs.
    shutil.rmtree(lab.lab_home / "packs", ignore_errors=True)
    holder: dict = {}

    def stage(argv, on_line, cwd) -> int:
        holder["svc"].request_cancel()
        return 0

    svc = ServerService(
        lab,
        process_factory=lambda *args: (_ for _ in ()).throw(
            AssertionError("no process may start after a cancel")
        ),
        http=lambda url, timeout: (200, "{}"),
        probe=lambda port: False,
        holder=lambda port: None,
        stage_runner=stage,
    )
    holder["svc"] = svc
    result = svc.start()
    assert result.ok is False
    assert "cancelled" in result.message.lower()
    assert svc.snapshot().state in ("stopped", "cancelled")
