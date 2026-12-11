"""Turbo build pins: all cores, ninja found without PATH, hero self-heal.

- Jobs auto-resolve to every logical core (no core held back).
- Ninja detection falls back to the Windows install locations when the
  lab process PATH does not carry it (the silent VS demotion bug).
- The build hero paints FAILED from page state even if its queued
  finish was dropped, instead of showing BUILDING forever.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hyperlab import plan
from hyperlab.services import build
from hyperlab.pages.engine.screens.build_screen import BuildScreen


def test_jobs_use_every_core():
    host = SimpleNamespace(cores=16)
    assert build.pc_jobs(host) == "16"
    assert build.pc_jobs(SimpleNamespace(cores=0)) == "2"


def test_ninja_detected_from_install_location_without_path(tmp_path, monkeypatch):
    fake_bin = tmp_path / "chocolatey" / "bin"
    fake_bin.mkdir(parents=True)
    (fake_bin / "ninja.exe").write_bytes(b"")
    monkeypatch.setattr(plan.shutil, "which", lambda _name: None)
    monkeypatch.setenv("ProgramData", str(tmp_path))
    found = plan._detect_ninja_path()
    assert found.endswith("ninja.exe")
    assert plan._detect_has_ninja() is True


def test_ninja_absent_everywhere_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(plan.shutil, "which", lambda _name: None)
    monkeypatch.setenv("ProgramData", str(tmp_path / "nowhere"))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "nowhere2"))
    assert plan._detect_ninja_path() == ""


class _FakeHero:
    def __init__(self):
        self.failed = False
        self.finished_calls = []

    def finish(self, ok=True):
        self.finished_calls.append(ok)
        self.failed = not ok

    def set_state(self, **_kwargs):
        pass


class _FakeProgress:
    stage = "building"
    fraction = 0.5

    def elapsed(self):
        return 1.0


def test_hero_self_heals_from_failed_page_state():
    screen = object.__new__(BuildScreen)
    screen.page = SimpleNamespace(_build_state="failed")
    screen.hero = _FakeHero()
    screen.progress = _FakeProgress()
    screen._hero_timer = None
    screen._sync_hero()
    assert screen.hero.finished_calls == [False]
    assert screen.hero.failed is True
    # A second sync must not re-finish.
    screen._sync_hero()
    assert screen.hero.finished_calls == [False]


def test_hero_untouched_while_building():
    screen = object.__new__(BuildScreen)
    screen.page = SimpleNamespace(_build_state="building")
    screen.hero = _FakeHero()
    screen.progress = _FakeProgress()
    screen._hero_timer = None
    screen._sync_hero()
    assert screen.hero.finished_calls == []
