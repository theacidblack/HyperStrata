"""Log listing, follow window, level filter and search. Temporary files only."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from strata_lab.pages.logs.tail import (  # noqa: E402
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
