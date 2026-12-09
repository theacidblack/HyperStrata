"""The two optional log switches: settings, spawn paths, env and retention.

Every process here is fake: one factory records the argv, the log path and the
environment.  No server, no engine and no socket is started.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for path in (NEWLAB_DIR, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab.pages.settings.panels.lab.panel import LabPanel  # noqa: E402
from hyperlab.pages.settings.store import SettingsStore  # noqa: E402
from hyperlab.services.server import ServerService, keep_running_on_exit, prune_run_logs  # noqa: E402


class FakeProcess:
    def __init__(self, pid: int = 4242) -> None:
        self.pid = pid
        self.code: int | None = None

    def poll(self) -> int | None:
        return self.code

    def terminate(self) -> None:
        self.code = 0

    def wait(self, timeout: float | None = None) -> int | None:
        return self.code

    def kill(self) -> None:
        self.code = 1


def make_lab(tmp_path: Path, *, logs_dir: Path | None = None) -> catalog.LabPaths:
    """One ready lab: server script, engine, model, tokenizer pack."""
    dev = tmp_path / "dev"
    (dev / "serve").mkdir(parents=True, exist_ok=True)
    (dev / "serve" / "server.py").write_text("print('fake')", encoding="utf-8")
    home = tmp_path / "lab"
    for name in ("logs", "run", "backup"):
        (home / name).mkdir(parents=True, exist_ok=True)
    engine = dev / "build" / "hyper.exe"
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_bytes(b"engine")
    # A separate old logs folder: the new files must never land here.
    old_logs = logs_dir or (dev / "logs")
    old_logs.mkdir(parents=True, exist_ok=True)
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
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
    return replace(
        catalog.paths(),
        dev_root=dev,
        lab_home=home,
        runtime_models_file=models,
        models_file=home / "models.repo.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=engine,
        logs_dir=old_logs,
        run_dir=home / "run",
    )


def write_settings(lab: catalog.LabPaths, **values) -> None:
    lab.settings_file.write_text(
        json.dumps(values, indent=2) + "\n", encoding="utf-8"
    )


def service_with_calls(tmp_path: Path, lab: catalog.LabPaths) -> tuple[ServerService, list]:
    calls: list = []

    def factory(argv, cwd, log, env):
        calls.append({"argv": list(argv), "cwd": cwd, "log": log, "env": env})
        return FakeProcess()

    svc = ServerService(
        lab,
        process_factory=factory,
        http=lambda url, timeout: (503, "not running"),
        probe=lambda port: False,
        holder=lambda port: None,
        clock=lambda: 1000.0,
        python="python",
    )
    return svc, calls


def config_of(call: dict) -> dict:
    argv = call["argv"]
    run_file = Path(argv[argv.index("--config") + 1])
    return json.loads(run_file.read_text(encoding="utf-8"))


def test_settings_round_trip_defaults_false_then_true(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_settings(lab, keep_me=42)
    store = SettingsStore(lab)
    assert store.values.server_log is False
    assert store.values.engine_log is False
    assert store.set_server_log(True) is True
    assert store.set_engine_log(True) is True
    assert store.save() == ""

    again = SettingsStore(lab)
    assert again.values.server_log is True
    assert again.values.engine_log is True
    saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
    assert saved["server_log"] is True and saved["engine_log"] is True
    assert saved["keep_me"] == 42, "an existing key must stay"


def test_settings_rows_show_both_switches_off_and_their_help(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_settings(lab)
    panel = LabPanel(SettingsStore(lab), path_value="", bin_dir=str(tmp_path / "bin"))
    texts = panel.row_texts()
    assert texts["settings-lab-server-log"][0] == "off"
    assert "off by default" in texts["settings-lab-server-log"][1]
    assert texts["settings-lab-engine-log"][0] == "off"
    note = texts["settings-lab-engine-log"][1]
    assert "off by default" in note
    assert "also writes the server log" in note
    assert "HYPER_DEV_LOG=1" in note


def test_both_switches_off_writes_no_log_and_sets_no_env(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_settings(lab, server_log=False, engine_log=False, run_logs=False)
    svc, calls = service_with_calls(tmp_path, lab)
    result = svc.start()
    assert result.ok, result.message
    call = calls[0]
    assert call["log"] is None
    assert "HYPER_DEV_LOG" not in call["env"]
    assert "log" not in config_of(call)
    assert not (lab.lab_home / "logs" / "qwen-test.log").exists()
    assert not (lab.lab_home / "logs" / "qwen-test.engine.log").exists()


def test_server_log_only_writes_the_server_file(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_settings(lab, server_log=True, engine_log=False)
    svc, calls = service_with_calls(tmp_path, lab)
    result = svc.start()
    assert result.ok, result.message
    call = calls[0]
    expected = lab.lab_home / "logs" / "qwen-test.log"
    assert call["log"] == expected
    assert expected.is_file()
    assert "HYPER_DEV_LOG" not in call["env"]
    assert "log" not in config_of(call)
    assert not (lab.lab_home / "logs" / "qwen-test.engine.log").exists()


def test_engine_log_writes_both_files_and_sets_the_dev_env(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_settings(lab, server_log=False, engine_log=True)
    svc, calls = service_with_calls(tmp_path, lab)
    result = svc.start()
    assert result.ok, result.message
    call = calls[0]
    server_log = lab.lab_home / "logs" / "qwen-test.log"
    engine_log = lab.lab_home / "logs" / "qwen-test.engine.log"
    assert call["log"] == server_log
    assert call["env"]["HYPER_DEV_LOG"] == "1"
    assert config_of(call)["log"] == str(engine_log)
    assert server_log.is_file()
    text = svc.logging_text()
    assert "logging:" in text
    assert str(server_log) in text and str(engine_log) in text


def test_log_pathyper_live_under_the_lab_home_not_dev_logs(tmp_path: Path) -> None:
    old_logs = tmp_path / "dev" / "logs"
    lab = make_lab(tmp_path, logs_dir=old_logs)
    write_settings(lab, server_log=False, engine_log=True)
    svc, calls = service_with_calls(tmp_path, lab)
    result = svc.start()
    assert result.ok, result.message
    assert calls[0]["log"].parent == lab.lab_home / "logs"
    assert Path(config_of(calls[0])["log"]).parent == lab.lab_home / "logs"
    assert not list(old_logs.iterdir()), "dev/logs must stay untouched"


def test_retention_keeps_the_newest_20_pairs_and_deletes_only_the_oldest(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    logs = lab.lab_home / "logs"
    stamps = []
    for index in range(21):
        stem = f"run{index:02d}"
        (lab.run_dir / f"{stem}.json").write_text("{}", encoding="utf-8")
        for suffix in (".log", ".engine.log"):
            path = logs / f"{stem}{suffix}"
            path.write_text(f"{stem}{suffix}\n", encoding="utf-8")
        stamps.append(index)
    for index, stamp in enumerate(stamps):
        for suffix in (".log", ".engine.log"):
            os.utime(logs / f"run{index:02d}{suffix}", (stamp, stamp))
    # Files a lab run did not write: never deleted.
    (logs / "notes.txt").write_text("keep me\n", encoding="utf-8")
    (logs / "orphan.log").write_text("no run config\n", encoding="utf-8")

    current = logs / "run20.log"
    removed = prune_run_logs(lab, current_log=current, keep=20)

    assert sorted(path.name for path in removed) == ["run00.engine.log", "run00.log"]
    assert not (logs / "run00.log").exists()
    assert not (logs / "run00.engine.log").exists()
    for index in range(1, 21):
        assert (logs / f"run{index:02d}.log").is_file()
        assert (logs / f"run{index:02d}.engine.log").is_file()
    assert (logs / "notes.txt").is_file()
    assert (logs / "orphan.log").is_file()
    assert "deleted the oldest run pair (run00)" in current.read_text(encoding="utf-8")


def test_run_logs_on_writes_the_server_file_when_server_log_is_absent(tmp_path: Path) -> None:
    # The settings file the owner really has: run_logs true, no server_log key.
    # Reading only server_log wrote no file at all, so no run was recorded and
    # the Server page had nothing live to show.
    lab = make_lab(tmp_path)
    write_settings(lab, run_logs=True)
    svc, calls = service_with_calls(tmp_path, lab)
    result = svc.start()
    assert result.ok, result.message
    assert calls[0]["log"] == lab.lab_home / "logs" / "qwen-test.log"
    assert (lab.lab_home / "logs" / "qwen-test.log").is_file()


def test_an_explicit_server_log_off_wins_over_run_logs_on(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_settings(lab, run_logs=True, server_log=False)
    svc, calls = service_with_calls(tmp_path, lab)
    result = svc.start()
    assert result.ok, result.message
    assert calls[0]["log"] is None


def test_live_status_is_cached_so_a_tick_does_not_block_on_http(
    tmp_path: Path,
) -> None:
    # The Server page asks /status every tick.  Without a cache that is one
    # blocking HTTP read a second; with it, one read serves the tick.
    lab = make_lab(tmp_path)
    write_settings(lab, server_log=True)
    reads: list = []

    def http(url, timeout):
        reads.append(url)
        return 200, json.dumps({"busy": True, "tokens_per_s": 42.0, "generated": 7})

    svc = ServerService(
        lab,
        process_factory=lambda *a: FakeProcess(),
        http=http,
        probe=lambda port: False,
        holder=lambda port: None,
        clock=lambda: 1000.0,
        python="python",
    )
    assert svc.start().ok
    first = svc.live_status()
    assert first["tokens_per_s"] == 42.0
    assert len(reads) == 1
    svc.live_status()
    svc.live_status()
    assert len(reads) == 1, "a second read inside the TTL must not hit the server"

def test_keep_running_on_exit_reads_the_setting(tmp_path: Path) -> None:
    """The "keep running" switch is what makes the server outlive the lab."""
    lab = make_lab(tmp_path)
    assert keep_running_on_exit(lab) is False
    lab.settings_file.write_text(json.dumps({"keep_running_on_exit": True}), encoding="utf-8")
    assert keep_running_on_exit(lab) is True
