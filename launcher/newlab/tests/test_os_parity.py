"""Windows and Linux get one behaviour from one source.

Every OS difference the lab needs is answered by :mod:`hyperlab.platform` or by
the one run-file name rule.  Nothing here starts a process, a socket or a file
manager: the process launcher, the tree killer, the folder opener and the shell
lookup are injected, exactly as the services accept them.
"""

from __future__ import annotations

import io
import json
import signal
import subprocess
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import platform  # noqa: E402
from hyperlab.services import process as process_module  # noqa: E402
from hyperlab.services import runconfig  # noqa: E402
from hyperlab.services import server as server_module  # noqa: E402
from hyperlab.services.server import ServerService, SubprocessProcess  # noqa: E402
from support.labfixtures import make_lab, model_row, write_json  # noqa: E402


# --------------------------------------------------------------------------
# A child process, a group and a tree
# --------------------------------------------------------------------------
class RecordingChild:
    """A Popen-shaped object that records the calls a stop makes."""

    def __init__(self, pid: int = 4242, events: list | None = None) -> None:
        self.pid = pid
        self.events = events if events is not None else []
        self.stdout = io.StringIO("")

    def poll(self) -> int | None:
        return 0

    def wait(self, timeout: float | None = None) -> int:
        self.events.append("wait")
        return 0

    def terminate(self) -> None:
        self.events.append("terminate")

    def kill(self) -> None:
        self.events.append("kill")


def test_a_child_starts_in_its_own_process_group(monkeypatch) -> None:
    """A build or a server must be stoppable as a tree, on both hosts."""
    recorded: dict = {}

    def popen(argv, **kwargs):
        recorded["argv"] = argv
        recorded["kwargs"] = kwargs
        return RecordingChild()

    monkeypatch.setattr(subprocess, "Popen", popen)
    runner = process_module.Runner()
    runner.start(["python", "script.py"])
    kwargs = recorded["kwargs"]
    if platform.host_os() == platform.WINDOWS:
        flags = kwargs.get("creationflags") or 0
        assert flags & subprocess.CREATE_NEW_PROCESS_GROUP
        # No console window is allocated for a child that logs to a file.
        assert flags & getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    else:
        assert kwargs.get("start_new_session") is True


def test_stop_escalates_from_the_tree_to_a_forced_kill(monkeypatch) -> None:
    """A child that ignores SIGTERM/taskkill is killed, not left behind."""
    calls: list[bool] = []

    def end_tree(popen, *, force: bool = False, **_kwargs) -> bool:
        calls.append(force)
        return True

    class Stubborn(RecordingChild):
        def __init__(self) -> None:
            super().__init__()
            self.waited = 0

        def poll(self) -> int | None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            self.waited += 1
            self.events.append("wait")
            if self.waited == 1:
                raise subprocess.TimeoutExpired("child", timeout or 0)
            return 0

    monkeypatch.setattr(process_module.platform, "end_process_tree", end_tree)
    runner = process_module.Runner()
    child = Stubborn()
    runner.process = child
    assert runner.stop(timeout=0.01) == 0
    assert calls == [False, True]


def test_end_process_tree_uses_taskkill_on_windows() -> None:
    calls: list[list[str]] = []
    child = RecordingChild(pid=55)

    def run(command, **_kwargs):
        calls.append(list(command))
        return None

    assert platform.end_process_tree(child, host=platform.WINDOWS, run=run)
    assert calls[-1] == ["taskkill", "/PID", "55", "/T"]
    assert platform.end_process_tree(child, force=True, host=platform.WINDOWS, run=run)
    assert calls[-1] == ["taskkill", "/PID", "55", "/T", "/F"]


def test_end_process_tree_signals_the_group_on_posix() -> None:
    calls: list[tuple[int, int]] = []
    child = RecordingChild(pid=77)

    def killpg(group: int, number: int) -> None:
        calls.append((group, number))

    assert platform.end_process_tree(
        child, host=platform.LINUX, getpgid=lambda pid: 700, killpg=killpg
    )
    assert calls[-1] == (700, signal.SIGTERM)
    assert platform.end_process_tree(
        child, force=True, host=platform.LINUX, getpgid=lambda pid: 700, killpg=killpg
    )
    force_number = getattr(signal, "SIGKILL", 9)
    assert calls[-1] == (700, force_number)


def test_end_process_tree_falls_back_to_the_child_without_a_group() -> None:
    child = RecordingChild(pid=9)

    def no_group(pid: int) -> int:
        raise ProcessLookupError(pid)

    def not_called(group: int, number: int) -> None:
        raise AssertionError("a child without a group must not be signalled")

    assert platform.end_process_tree(
        child, host=platform.LINUX, getpgid=no_group, killpg=not_called
    )
    assert child.events == ["terminate"]
    assert platform.end_process_tree(
        child, force=True, host=platform.LINUX, getpgid=no_group, killpg=not_called
    )
    assert child.events == ["terminate", "kill"]


def test_end_process_tree_ignores_a_missing_pid() -> None:
    calls: list = []
    assert not platform.end_process_tree(object(), host=platform.WINDOWS, run=calls.append)
    assert calls == []


# --------------------------------------------------------------------------
# Opening a folder
# --------------------------------------------------------------------------
def test_open_folder_uses_startfile_runner_and_open() -> None:
    started: list[str] = []
    assert platform.open_folder(
        "/tmp/models", host=platform.WINDOWS, starter=started.append
    )
    assert started == ["/tmp/models"]

    for host, opener in ((platform.LINUX, "xdg-open"), (platform.MACOS, "open")):
        calls: list[list[str]] = []

        def runner(argv, **_kwargs):
            calls.append(list(argv))
            return None

        assert platform.open_folder("/tmp/models", host=host, runner=runner)
        assert calls == [[opener, "/tmp/models"]]


def test_open_folder_refuses_when_no_opener_exists() -> None:
    def missing(argv, **_kwargs):
        raise FileNotFoundError(argv[0])

    assert not platform.open_folder("/tmp/models", host=platform.LINUX, runner=missing)

    def no_start(path: str) -> None:
        raise FileNotFoundError(path)

    assert not platform.open_folder(
        "C:/models", host=platform.WINDOWS, starter=no_start
    )


def test_the_build_page_uses_the_one_folder_seam(monkeypatch) -> None:
    from hyperlab.pages.engine import page as engine_page

    seen: list[str] = []
    monkeypatch.setattr(platform, "open_folder", lambda folder, **_kw: seen.append(str(folder)) or True)
    assert engine_page.open_folder("/tmp/lab")
    assert seen == ["/tmp/lab"]


# --------------------------------------------------------------------------
# One run-file name on every host
# --------------------------------------------------------------------------
class FakeChild:
    def __init__(self, events: list | None = None, pid: int = 4242) -> None:
        self.events = events if events is not None else []
        self.pid = pid
        self.code: int | None = None

    def poll(self) -> int | None:
        return self.code

    def terminate(self) -> None:
        self.events.append("terminate")
        self.code = 0

    def wait(self, timeout: float | None = None) -> int | None:
        self.events.append("wait")
        return self.code

    def kill(self) -> None:
        self.events.append("kill")
        self.code = 1


def _service(tmp_path: Path) -> tuple[ServerService, list, list]:
    lab = make_lab(tmp_path)
    (lab.dev_root / "serve").mkdir(parents=True, exist_ok=True)
    (lab.dev_root / "serve" / "server.py").write_text("print('fake')", encoding="utf-8")
    # A real start needs a built engine; this fixture only needs a fake child.
    lab.engine_file.parent.mkdir(parents=True, exist_ok=True)
    lab.engine_file.write_bytes(b"engine")
    calls: list = []
    events: list = []
    # This test reads the engine log path in the run config, so it asks for it.
    lab.settings_file.write_text(
        json.dumps({"server_log": True, "engine_log": True}), encoding="utf-8"
    )

    def factory(argv, cwd, log):
        calls.append((argv, cwd, log))
        return FakeChild(events)

    service = ServerService(
        lab,
        process_factory=factory,
        http=lambda url, timeout: (200, '{"loaded": true}'),
        probe=lambda port: False,
        holder=lambda port: None,
        clock=lambda: 1000.0,
        stage_runner=lambda argv, on_line, cwd: 0,
    )
    return service, events, calls


def test_a_model_id_with_spaces_or_a_colon_gives_one_ascii_file_name(
    tmp_path: Path,
) -> None:
    service, _events, calls = _service(tmp_path)
    gguf = write_gguf(tmp_path / "model.gguf", "qwen35moe", nextn=1)
    row = model_row(
        id="Qwen Test: v2",
        name="Qwen Test",
        title="Qwen Test",
        gguf=str(gguf),
    )
    write_json(service.lab.runtime_models_file, {"models": [row]})
    started = service.start(row)
    assert started.ok, started.message
    argv = calls[0][0]
    written = Path(argv[argv.index("--config") + 1])
    assert written.name == "qwen-test-v2.json"
    assert written == runconfig.run_config_path(service.lab, row)
    assert service.run_file == written
    assert service.log_path() == service.lab.logs_dir / "qwen-test-v2.log"
    assert service.engine_log_path() == service.lab.logs_dir / "qwen-test-v2.engine.log"
    config = json.loads(written.read_text(encoding="utf-8"))
    assert Path(config["log"]).name == "qwen-test-v2.engine.log"
    assert ":" not in written.name


def test_a_stubborn_server_is_killed_and_waited_for(tmp_path: Path) -> None:
    """A forced stop must reap the child before it reports success."""
    service, _events, _calls = _service(tmp_path)
    events: list[str] = []

    class Stubborn(FakeChild):
        def wait(self, timeout: float | None = None) -> int:
            self.events.append("wait")
            if "kill" not in self.events:
                raise subprocess.TimeoutExpired("child", timeout or 0)
            return 0

    service._factory = lambda argv, cwd, log: Stubborn(events)  # noqa: SLF001
    row = model_row(
        id="stubborn", gguf=str(write_gguf(tmp_path / "stubborn.gguf", "qwen35moe"))
    )
    assert service.start(row).ok
    result = service.stop()
    assert result.ok, result.message
    assert events == ["terminate", "wait", "kill", "wait"]


def test_run_config_path_and_the_engine_log_share_the_stem() -> None:
    assert runconfig.model_stem({"id": " My Model "}) == "my-model"
    assert runconfig.model_stem({"id": "A:B*C?"}) == "a-b-c"
    assert runconfig.model_stem({}) == "model"


def test_the_models_service_uses_the_same_run_file_rule(tmp_path: Path) -> None:
    from hyperlab.services import models

    lab = make_lab(tmp_path)
    row = model_row(id="Qwen Test: v2")
    assert models.run_config_path(lab, row) == runconfig.run_config_path(lab, row)
    assert models.run_config_path(lab, row).name == "qwen-test-v2.json"


# --------------------------------------------------------------------------
# The child environment: UTF-8, unbuffered
# --------------------------------------------------------------------------
def test_the_server_child_gets_utf8_and_an_unbuffered_stream(monkeypatch) -> None:
    recorded: dict = {}

    def popen(argv, **kwargs):
        recorded["argv"] = argv
        recorded["kwargs"] = kwargs
        return RecordingChild()

    monkeypatch.setattr(subprocess, "Popen", popen)
    child = SubprocessProcess(["python", "serve/server.py"], None, None)
    assert child.pid == 4242
    env = recorded["kwargs"]["env"]
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert recorded["kwargs"].get("shell") is None
    if platform.host_os() == platform.WINDOWS:
        flags = recorded["kwargs"].get("creationflags") or 0
        assert flags & subprocess.CREATE_NEW_PROCESS_GROUP
        assert flags & getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    else:
        assert recorded["kwargs"].get("start_new_session") is True


def test_the_tokenizer_stage_also_gets_the_utf8_child_environment(monkeypatch) -> None:
    recorded: dict = {}

    def popen(argv, **kwargs):
        recorded["kwargs"] = kwargs
        child = RecordingChild()
        child.stdout = io.StringIO("tokenizer ready\n")
        return child

    monkeypatch.setattr(subprocess, "Popen", popen)
    lines: list[str] = []
    server_module.run_stage(["python", "-u", "tools/hyper_tokenizer.py"], lines.append, None)
    assert lines == ["tokenizer ready"]
    assert recorded["kwargs"]["env"]["PYTHONUTF8"] == "1"


# --------------------------------------------------------------------------
# Port holder on Linux must name the program
# --------------------------------------------------------------------------
def test_the_posix_port_holder_names_the_listening_program(monkeypatch) -> None:
    ss = (
        "State  Recv-Q Send-Q Local Address:Port Peer Address:Port Process\n"
        'LISTEN 0      128    127.0.0.1:8099   0.0.0.0:*     '
        'users:(("python3",pid=4321,fd=7))\n'
    )
    monkeypatch.setattr(server_module, "_run_text", lambda argv: ss)
    holder = server_module._holder_posix(8099)
    assert holder is not None
    assert (holder.name, holder.pid) == ("python3", 4321)
    assert "python3" in holder.sentence() and "4321" in holder.sentence()

    monkeypatch.setattr(server_module, "_run_text", lambda argv: "no users here\n")
    unknown = server_module._holder_posix(8099)
    assert unknown is not None and unknown.pid == 0


# --------------------------------------------------------------------------
# The venv path rule lives in the seam only
# --------------------------------------------------------------------------
def test_the_venv_path_rule_is_not_copied_outside_the_seam(tmp_path: Path) -> None:
    from hyperlab.services import venv_task

    source = (NEWLAB_DIR / "hyperlab" / "services" / "venv_task.py").read_text(
        encoding="utf-8"
    )
    assert "Scripts/python.exe" not in source
    assert "bin/python" not in source
    lab = make_lab(tmp_path)
    paths = venv_task.venv_paths(lab, windows=False)
    assert paths.python == platform.venv_python(platform.venv_dir(platform.LINUX), platform.LINUX)


# --------------------------------------------------------------------------
# Host checks ask the seam, never the stdlib name
# --------------------------------------------------------------------------
def test_the_host_checks_ask_the_seam_not_the_stdlib(monkeypatch) -> None:
    """A service or the terminal must not re-decide the host from the stdlib."""
    from hyperlab import plan as plan_module
    from hyperlab import terminal as terminal_module
    from hyperlab.services import cpu_topology

    # The stdlib ``platform`` name must not live in the CPU reader at all.
    assert not hasattr(cpu_topology, "platform")
    for module_name in ("plan.py", "terminal.py"):
        source = (NEWLAB_DIR / "hyperlab" / module_name).read_text(encoding="utf-8")
        assert "platform.system()" not in source
        assert 'os.name == "nt"' not in source

    monkeypatch.setattr(terminal_module.platform, "is_windows", lambda: False)
    assert terminal_module.Console(out=io.StringIO())._windows is False
    monkeypatch.setattr(terminal_module.platform, "is_windows", lambda: True)
    assert terminal_module.Console(out=io.StringIO())._windows is True

    monkeypatch.setattr(plan_module.host_platform, "host_os", lambda: platform.LINUX)
    assert plan_module._host_os(plan_module.Host()) == "linux"
    monkeypatch.setattr(plan_module.host_platform, "host_os", lambda: platform.WINDOWS)
    assert plan_module._host_os(plan_module.Host()) == "windows"

    calls: list[str] = []
    monkeypatch.setattr(cpu_topology, "_read_windows", lambda: calls.append("windows"))
    monkeypatch.setattr(cpu_topology, "_read_linux", lambda: calls.append("linux"))
    monkeypatch.setattr(cpu_topology.host_platform, "is_windows", lambda: False)
    cpu_topology.read_topology()
    assert calls == ["linux"]

    monkeypatch.setattr(
        cpu_topology.host_platform, "host_os", lambda: platform.WINDOWS
    )
    assert cpu_topology.platform_note() == "Windows"
    monkeypatch.setattr(cpu_topology.host_platform, "host_os", lambda: platform.LINUX)
    assert cpu_topology.platform_note() == "Linux"



# --------------------------------------------------------------------------
# The services follow the seam, not a second host test
# --------------------------------------------------------------------------
def test_the_services_ask_the_seam_for_the_host(monkeypatch, tmp_path: Path) -> None:
    """Flip the seam and each service must move with it; no os.name may remain."""
    from hyperlab.services import venv_task

    lab = make_lab(tmp_path)
    monkeypatch.setattr(platform, "is_windows", lambda host=None: True)
    assert venv_task.venv_paths(lab).python.name == "python.exe"
    monkeypatch.setattr(platform, "is_windows", lambda host=None: False)
    assert venv_task.venv_paths(lab).python.name == "python"

    calls: list[str] = []

    def windows(port: int):
        calls.append("windows")
        return server_module.PortHolder(port, "w", 1)

    def posix(port: int):
        calls.append("posix")
        return server_module.PortHolder(port, "p", 1)

    monkeypatch.setattr(server_module, "_holder_windows", windows)
    monkeypatch.setattr(server_module, "_holder_posix", posix)
    monkeypatch.setattr(platform, "is_windows", lambda host=None: True)
    assert server_module.port_holder(8080).name == "w"
    monkeypatch.setattr(platform, "is_windows", lambda host=None: False)
    assert server_module.port_holder(8080).name == "p"
    assert calls == ["windows", "posix"]

    for name in ("venv_task.py", "server.py", "build.py", "engines.py"):
        source = (NEWLAB_DIR / "hyperlab" / "services" / name).read_text(
            encoding="utf-8"
        )
        assert "os.name" not in source, name


def test_sensors_and_programs_ask_the_seam_for_the_host(
    monkeypatch, tmp_path: Path
) -> None:
    """The CPU reader and the Windows clip lookup must follow the seam."""
    from hyperlab.services import programs as programs_module
    from hyperlab.services import sensors

    # 1. read_cpu_ram picks its reader set from the seam, never from os.name.
    picked: list[str] = []

    def reader(name: str, value):
        def read():
            picked.append(name)
            return value

        return read

    for host, expected in ((True, "windows"), (False, "linux")):
        monkeypatch.setattr(sensors, "_windows_cpu", reader("windows", (None, "")))
        monkeypatch.setattr(sensors, "_linux_cpu", reader("linux", (None, "")))
        monkeypatch.setattr(sensors, "_windows_mem", reader("windows", (None, None, "")))
        monkeypatch.setattr(sensors, "_linux_mem", reader("linux", (None, None, "")))
        monkeypatch.setattr(sensors, "_windows_counts", reader("windows", (None, None)))
        monkeypatch.setattr(sensors, "_linux_counts", reader("linux", (None, None)))
        picked.clear()
        monkeypatch.setattr(platform, "is_windows", lambda host=None, _w=host: _w)
        sensors.read_cpu_ram()
        assert picked == [expected, expected, expected]

    # 2. The Windows clip fallback only exists when the seam says Windows.
    system = tmp_path / "System32"
    system.mkdir()
    (system / "clip.exe").write_bytes(b"x")
    lab = make_lab(tmp_path)

    def clip_path() -> str:
        service = programs_module.Programs(
            lab,
            which=lambda name: None,
            exists=lambda path: True,
            version_runner=lambda argv: "",
            env={"SystemRoot": str(tmp_path)},
        )
        return service.probe("clip").path

    monkeypatch.setattr(platform, "is_windows", lambda host=None: True)
    assert platform.display_path(clip_path()) == platform.display_path(
        system / "clip.exe"
    )
    monkeypatch.setattr(platform, "is_windows", lambda host=None: False)
    assert clip_path() == ""

    # 3. Neither file may carry its own stdlib host test.
    for name in ("sensors.py", "programs.py"):
        source = (NEWLAB_DIR / "hyperlab" / "services" / name).read_text(
            encoding="utf-8"
        )
        assert "os.name" not in source, name


# --------------------------------------------------------------------------
# The UI pin asks the seam, and says why once
# --------------------------------------------------------------------------
def test_the_ui_pin_asks_the_seam_for_capability(monkeypatch) -> None:
    from hyperlab.services import cpu_affinity

    monkeypatch.delenv("HYPERLAB_NO_PIN", raising=False)
    said: list[str] = []
    monkeypatch.setattr(
        cpu_affinity.platform, "pinning_available", lambda host=None: False
    )
    monkeypatch.setattr(
        cpu_affinity.platform,
        "pinning_reason",
        lambda host=None: "pinning is not available here: test host",
    )
    assert cpu_affinity.pin_ui_thread(say=said.append) is False
    assert said == ["pinning is not available here: test host"]


def test_the_ui_pin_setter_follows_the_seam_not_os_name(monkeypatch) -> None:
    """On a non-Windows host the POSIX setter is used, and a missing one is False."""
    from hyperlab.services import cpu_affinity

    monkeypatch.setattr(cpu_affinity.platform, "is_windows", lambda host=None: False)
    calls: list[tuple[int, set[int]]] = []
    assert (
        cpu_affinity._set_thread_mask(
            [0, 1], set_affinity=lambda pid, cpus: calls.append((pid, set(cpus)))
        )
        is True
    )
    assert calls == [(0, {0, 1})]

    monkeypatch.delattr(cpu_affinity.os, "sched_setaffinity", raising=False)
    assert cpu_affinity._set_thread_mask([0]) is False

