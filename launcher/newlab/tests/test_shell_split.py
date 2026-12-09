"""Phase 2: the shell split, a visible failed page, notices and one stop key."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog, keymap  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.components.notices import NoticeRing, NoticesScreen  # noqa: E402
from hyperlab.shell.chrome import ChromeMixin  # noqa: E402
from hyperlab.shell.commands import CommandsMixin  # noqa: E402
from hyperlab.shell.lifecycle import LifecycleMixin  # noqa: E402
from hyperlab.shell.navigation import NavigationMixin  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def lab_paths(tmp_path: Path) -> catalog.LabPaths:
    base = catalog.paths()
    return replace(
        base,
        lab_home=tmp_path,
        settings_file=tmp_path / "settings.json",
        build_file=tmp_path / "build.json",
        engine_file=tmp_path / "hyper.exe",
        run_dir=tmp_path / "run",
        logs_dir=tmp_path / "logs",
    )


def test_the_shell_is_one_owner_per_concern() -> None:
    for owner in (ChromeMixin, CommandsMixin, LifecycleMixin, NavigationMixin):
        assert owner in HyperLab.__mro__
    # The public and test-facing names still live on the app through the owners.
    for name in (
        "_run_bar_line",
        "_update_chrome",
        "_apply_page",
        "_apply_level",
        "_sync_server_screen",
        "action_stop_model",
        "action_help",
    ):
        assert callable(getattr(HyperLab, name)), name


def test_app_py_stays_under_the_line_budget() -> None:
    source = (NEWLAB_DIR / "hyperlab" / "app.py").read_text(encoding="utf-8")
    lines = len(source.splitlines())
    assert lines <= 400, f"app.py is {lines} lines; the shell split must keep it under 400"


def test_a_failed_page_keeps_its_tab_and_names_the_error(tmp_path: Path) -> None:
    import hyperlab.shell.navigation as navigation

    real_import = navigation.importlib.import_module

    class FakeImport:
        def import_module(self, name: str):
            if name == "hyperlab.pages.launchers.page":
                raise ImportError("the launchers module is missing")
            return real_import(name)

    async def check() -> None:
        app = HyperLab(lab_paths=lab_paths(tmp_path), splash=False, onboarding=False)
        original = navigation.importlib
        navigation.importlib = FakeImport()
        try:
            async with app.run_test(size=(120, 36)) as pilot:
                await pilot.pause()
                assert "launchers" in app.visible_pages()
                page = app.query_one("#page-launchers")
                assert type(page).__name__.startswith("FailedPage")
                assert "failed to load" in str(page.status).lower()
                assert any(
                    "Launchers failed to load" in notice.text
                    for notice in app.notices.items()
                )
        finally:
            navigation.importlib = original
        log = tmp_path / "lab-error.log"
        assert log.is_file()
        assert "the launchers module is missing" in log.read_text(encoding="utf-8")

    run(check())


def test_notices_ring_keeps_the_last_fifty_newest_first() -> None:
    ring = NoticeRing(limit=50)
    for number in range(60):
        ring.add(
            f"result {number}",
            "error" if number % 2 else "information",
            at=datetime(2026, 12, 7, 12, 0, number % 60),
        )
    items = ring.items()
    assert len(items) == 50
    assert items[0].text == "result 59"
    assert items[-1].text == "result 10"
    assert "ERROR" in ring.text()
    assert "12:00:" in ring.text()


def test_the_toast_stays_transient_and_the_notices_ring_keeps_it() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            app.notify("the build failed: no compiler")
            await pilot.pause()
            assert app.toast_text() == "the build failed: no compiler"
            assert app.notices.items()[0].text == "the build failed: no compiler"
            await pilot.press("exclamation_mark")
            await pilot.pause()
            assert isinstance(app.screen, NoticesScreen)
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, NoticesScreen)

    run(check())


def test_stop_has_one_global_key_and_no_page_rebinds_it() -> None:
    from hyperlab.pages.launchers.page import LaunchersPage

    app_keys = {str(binding.key) for binding in HyperLab.BINDINGS}
    assert "x" in app_keys
    assert "k" not in {str(binding.key) for binding in LaunchersPage.BINDINGS}
    assert "k" not in {row.key for row in keymap.screen_keys("launchers")}
    assert "k" not in {row.key for row in keymap.screen_keys("server")}
    assert "x" in {key for key, _what in keymap.GLOBAL_ROWS}
    # A page-local k is allowed only when it is a genuinely different action.
    engine_k = [row for row in keymap.screen_keys("engine") if row.key == "k"]
    assert engine_k and engine_k[0].action == "toolkit"
