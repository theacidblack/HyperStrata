"""Log listing, follow window, level filter and search. Temporary files only."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.pages.logs.tail import (  # noqa: E402
    SEARCH_CONTEXT,
    WINDOW_LINES,
    LogFollower,
    classify,
    list_logs,
    matches_level,
)

SERVER = "\n".join(
    [
        " load   experts loaded: in 8.4 s; 96 of 96 routed experts in VRAM",
        " ready  http://127.0.0.1:8080/v1   ctx 131,072",
        " read      8,192 /   8,192     12.4 s     661 tok/s",
        " answer      41 /     512      0.5 s    81.3 tok/s",
        "[hyper] engine gate: the engine rejected --fused-attn (unknown option)",
        " err    the engine stopped while the GPU runtime was starting",
    ]
)


def write_logs(folder: Path) -> None:
    import os

    folder.mkdir(parents=True, exist_ok=True)
    stamps = {
        "m1.log": 5000,
        "m1.engine.log": 6000,
        "m1.previous.log": 4000,
        "m2.log": 3000,
    }
    (folder / "m1.log").write_text(SERVER, encoding="utf-8")
    (folder / "m1.engine.log").write_text("hyper: loaded in 8.4 s\nREADY 131072 stop\n", encoding="utf-8")
    (folder / "m1.previous.log").write_text("old run\n", encoding="utf-8")
    (folder / "m2.log").write_text("second model\n", encoding="utf-8")
    for name, stamp in stamps.items():
        os.utime(folder / name, (stamp, stamp))


def test_files_are_named_and_newest_first(tmp_path: Path) -> None:
    write_logs(tmp_path)
    entries = list_logs(tmp_path)
    assert [entry.name for entry in entries] == ["m1.engine.log", "m1.log", "m1.previous.log", "m2.log"]
    kinds = {entry.name: entry.kind for entry in entries}
    assert kinds["m1.engine.log"] == "engine"
    assert kinds["m1.previous.log"] == "previous"
    assert kinds["m1.log"] == "server"


def test_classify_and_level_filter() -> None:
    assert "warn+err" in classify("2026-12-01 12:00:00 ERROR engine stopped")
    assert "load+ready" in classify(" load   loading the model")
    assert "request" in classify(" req   8,192 0 12,410 ms 661 tok/s")
    assert matches_level("anything", "all")
    assert not matches_level("answer 41 / 512 81 tok/s", "warn+err")
    assert matches_level("[hyper] the model did not start", "warn+err")


def test_follow_reads_the_end_and_toggles(tmp_path: Path) -> None:
    write_logs(tmp_path)
    follower = LogFollower(tmp_path)
    follower.select()
    view = follower.load()
    assert view.path == tmp_path / "m1.engine.log"
    assert view.follow is True
    assert view.paused_text == "end follows"
    assert view.window[-1].startswith("READY")

    follower.select("m1.log")
    assert follower.toggle_follow() is False
    assert follower.load().paused_text.startswith("paused 0 rows back")
    follower.set_follow(True)
    assert follower.load().follow is True


def test_level_and_search_count_and_walk(tmp_path: Path) -> None:
    write_logs(tmp_path)
    follower = LogFollower(tmp_path)
    follower.select("m1.log")
    assert follower.cycle_level() == "warn+err"
    view = follower.load()
    assert len(view.lines) == 2
    assert all("err" in line.lower() or "rejected" in line.lower() for line in view.lines)

    follower.set_level("all")
    follower.set_search("tok/s")
    view = follower.load()
    assert view.match_count == 2
    assert view.matches[0] == 3
    first = follower.next_match(1)
    second = follower.next_match(1)
    assert first == 4 and second == 3
    follower.set_search("no such words")
    assert follower.load().match_count == 0
    assert follower.next_match(1) == -1


def test_window_is_capped_and_scroll_pauses(tmp_path: Path) -> None:
    write_logs(tmp_path)
    (tmp_path / "big.log").write_text(
        "\n".join(f"line {index} answer" for index in range(600)), encoding="utf-8"
    )
    follower = LogFollower(tmp_path)
    follower.select("big.log")
    view = follower.load()
    assert len(view.window) == WINDOW_LINES == 400
    assert view.window[-1].startswith("line 599")
    follower.scroll(5)
    view = follower.load()
    assert view.follow is False
    assert view.rows_back == 5
    assert view.window[-1].startswith("line 594")


def test_step_between_files(tmp_path: Path) -> None:
    write_logs(tmp_path)
    follower = LogFollower(tmp_path)
    follower.select("m2.log")
    follower.step(-1)
    assert follower.path is not None and follower.path.name != "m2.log"
    follower.step(1)
    assert follower.path is not None


def test_a_search_shows_hits_with_context_and_jumps_to_the_first(
    tmp_path: Path,
) -> None:
    write_logs(tmp_path)
    lines = [f"hyper: step {index} of 120" for index in range(120)]
    lines[89] = "ERROR: RuntimeError while reading the weights"
    lines[109] = "ERROR: Fatal second failure"
    (tmp_path / "many.log").write_text("\n".join(lines), encoding="utf-8")
    follower = LogFollower(tmp_path)
    follower.select("many.log")

    follower.set_search("RuntimeError")
    view = follower.load()
    assert view.match_count == 1
    assert view.follow is False
    assert 0 < len(view.window) <= 2 * SEARCH_CONTEXT + 1, view.window
    assert any("RuntimeError" in line for line in view.window)
    assert not any("step 119" in line for line in view.window)
    assert "line 90" in view.header()
    assert "NO MATCH" not in view.header()

    follower.set_search("no-such-word")
    empty = follower.load()
    assert empty.match_count == 0
    assert empty.window == ()
    assert "NO MATCH" in empty.header()

    follower.set_search("ERROR")
    first = follower.load()
    assert first.match_count == 2
    assert any("RuntimeError" in line for line in first.window)
    assert follower.next_match(1) == 110
    second = follower.load()
    assert any("Fatal second failure" in line for line in second.window)
    assert not any("RuntimeError" in line for line in second.window)


def test_a_file_change_clears_the_search_and_the_level(tmp_path: Path) -> None:
    write_logs(tmp_path)
    follower = LogFollower(tmp_path)
    follower.select("m1.log")
    follower.set_search("tok/s")
    follower.set_level("request")
    assert follower.search and follower.level == "request"

    follower.step(1)
    assert follower.search == ""
    assert follower.level == "all"

    follower.set_search("tok/s")
    follower.select("m2.log")
    assert follower.search == ""
    assert follower.level == "all"


def test_an_unreadable_log_is_an_error_not_an_empty_one(tmp_path: Path) -> None:
    """A read that fails says why; it never passes for a zero-line file."""
    write_logs(tmp_path)

    def denied(path, max_lines=400):
        raise PermissionError(13, "Permission denied")

    follower = LogFollower(tmp_path, reader=denied)
    follower.select("m1.log")
    view = follower.load()
    assert view.lines == ()
    assert view.error == "Permission denied"


def test_a_really_empty_log_has_no_error(tmp_path: Path) -> None:
    """An empty file opens, so it stays the empty state, not an error."""
    write_logs(tmp_path)
    (tmp_path / "empty.log").write_text("", encoding="utf-8")
    follower = LogFollower(tmp_path)
    follower.select("empty.log")
    view = follower.load()
    assert view.lines == ()
    assert view.error == ""


def test_an_unchanged_log_is_read_once(tmp_path: Path) -> None:
    """The cache key (path, size, mtime, window) skips a second read."""
    write_logs(tmp_path)
    calls: list[None] = []

    def counting(path, max_lines=400):
        calls.append(None)
        return "line one\nline two\n"

    follower = LogFollower(tmp_path, reader=counting)
    follower.select("m1.log")
    follower.load()
    assert len(calls) == 1
    follower.load()
    assert len(calls) == 1
    (tmp_path / "m1.log").write_text("line one\nline two\nline three\n", encoding="utf-8")
    follower.load()
    assert len(calls) == 2


def test_the_log_folder_is_listed_once_until_it_changes(tmp_path: Path, monkeypatch) -> None:
    """The page asks for the files every tick; an unchanged folder is not listed again."""
    from hyperlab.pages.logs import tail as tail_module

    write_logs(tmp_path)
    calls: list[None] = []
    real = tail_module.list_logs

    def counting(folder, extra_dirs=()):
        calls.append(None)
        return real(folder, extra_dirs)

    monkeypatch.setattr(tail_module, "list_logs", counting)
    follower = LogFollower(tmp_path)
    follower.files()
    follower.files()
    assert len(calls) == 1
    (tmp_path / "new.log").write_text("line\n", encoding="utf-8")
    follower.files()
    assert len(calls) == 2


def test_logs_in_the_run_log_folder_show_beside_the_logs_dir(tmp_path: Path) -> None:
    """The server writes run logs to <lab home>/logs, not always logs_dir.

    On a default install logs_dir is dev/logs while the run logs live in
    hyper-lab/logs; the Logs page must still list a live run.
    """
    from hyperlab.pages.logs.tail import list_logs

    home = tmp_path / "lab"
    logs_dir = tmp_path / "dev" / "logs"
    run_logs = home / "logs"
    logs_dir.mkdir(parents=True)
    run_logs.mkdir(parents=True)
    (logs_dir / "old.log").write_text("old\n", encoding="utf-8")
    (run_logs / "qwen-test.log").write_text("ready\n", encoding="utf-8")
    names = {entry.name for entry in list_logs(logs_dir, (run_logs,))}
    assert names == {"old.log", "qwen-test.log"}


def test_each_file_has_its_own_read(tmp_path: Path) -> None:
    """Each file gets one read; the third load reuses the first file's cache."""
    write_logs(tmp_path)
    calls: list[None] = []

    def counting(path, max_lines=400):
        calls.append(None)
        return "line one\nline two\n"

    follower = LogFollower(tmp_path, reader=counting)
    follower.select("m1.log")
    follower.load()
    follower.select("m2.log")
    follower.load()
    follower.select("m1.log")
    follower.load()
    assert len(calls) == 2


