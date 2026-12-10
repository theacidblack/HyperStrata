"""Settings update and rollback: check, kept engines and pull, inert until pressed.

Every test runs on a temporary LAB_HOME and a temporary engine store.  No
network, real repository, server or engine is touched: the check and the pull
take injected fakes, and the store is a real one over a temporary root.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from textual.app import App

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab.actions import ActionResult  # noqa: E402
from hyperlab.pages.settings.page import SettingsPage  # noqa: E402
from hyperlab.pages.settings.report import KvRow  # noqa: E402
from hyperlab.pages.settings.store import SettingsStore  # noqa: E402
from hyperlab.services import cpu_topology as topo  # noqa: E402
from hyperlab.services import lab_migrate, release_check  # noqa: E402
from hyperlab.services import update  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def four_core_topology() -> topo.Topology:
    return topo.parse_windows(
        [
            {"efficiency": 1, "threads": [0, 1]},
            {"efficiency": 1, "threads": [2, 3]},
            {"efficiency": 1, "threads": [4, 5]},
            {"efficiency": 1, "threads": [6, 7]},
        ],
        groups=1,
        logical=8,
    )


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> catalog.LabPaths:
    dev = tmp_path / "dev"
    dev.mkdir()
    home = tmp_path / "lab"
    home.mkdir()
    launcher = tmp_path / "launcher"
    launcher.mkdir()
    monkeypatch.setenv("LAB_HOME", str(home))
    monkeypatch.setattr(catalog, "_DEV_ROOT", dev)
    monkeypatch.setattr(catalog, "_LAUNCHER_DIR", launcher)
    monkeypatch.setattr(topo, "read_topology", four_core_topology)
    return catalog.paths()


class PageHarness(App):
    """A minimal host for the settings page alone."""

    def __init__(self, page: SettingsPage) -> None:
        super().__init__()
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME
        self.page = page

    def compose(self):
        yield self.page


def make_page(lab: catalog.LabPaths, **kwargs) -> SettingsPage:
    return SettingsPage(
        SettingsStore(lab),
        topology=four_core_topology(),
        is_running=lambda: False,
        **kwargs,
    )


def release_payload(version: str = "0.3.0") -> dict:
    return {
        "tag_name": f"v{version}",
        "body": "release notes",
        "published_at": "2026-12-09T00:00:00Z",
        "assets": [
            {
                "name": f"hyper-{version}-cu13.zip",
                "browser_download_url": f"https://example.invalid/hyper-{version}.zip",
                "url": f"https://example.invalid/hyper-{version}.zip",
            }
        ],
    }


def test_check_reports_newer_current_or_unavailable(lab: catalog.LabPaths) -> None:
    replies = {"body": (200, json.dumps(release_payload("0.3.0")))}
    calls: list[str] = []

    def fetch(url: str) -> tuple[int, str]:
        calls.append(url)
        return replies["body"]

    page = make_page(lab, update_fetch=fetch, running_version=lambda: "0.2.0")

    page.check_update()
    assert page.last_message.startswith("new version 0.3.0")
    assert "update engine" in page.last_message
    assert page._last_check.state == "newer"
    assert len(calls) == 1, "the check runs once per press"

    replies["body"] = (200, json.dumps(release_payload("0.2.0")))
    page.check_update()
    assert "up to date" in page.last_message
    assert page._last_check.state == "current"

    replies["body"] = (500, "")
    page.check_update()
    assert "unavailable" in page.last_message
    assert "the server answered 500" in page.last_message


def test_a_second_press_does_not_start_a_second_check(lab: catalog.LabPaths) -> None:
    calls: list[str] = []

    def fetch(url: str) -> tuple[int, str]:
        calls.append(url)
        return (200, json.dumps(release_payload("0.3.0")))

    page = make_page(lab, update_fetch=fetch, running_version=lambda: "0.2.0")
    page._update_busy = True

    page.check_update()

    assert calls == [], "one check in flight means the second press does nothing"
    assert "already running" in page.last_message
    assert page._update_busy is True


def test_kept_engines_render_newest_first_and_use_moves_current(
    tmp_path: Path, lab: catalog.LabPaths
) -> None:
    store = update.EngineStore(tmp_path / "store")
    for version in ("0.2.0", "0.1.0", "0.3.0"):
        source = tmp_path / f"src-{version}"
        source.mkdir()
        (source / "hyper.exe").write_bytes(b"engine")
        store.install(source, version, "cu13")
    assert [str(entry.version) for entry in store.entries()] == [
        "0.3.0",
        "0.2.0",
        "0.1.0",
    ]

    page = make_page(lab, engine_store=store)

    async def check() -> None:
        async with PageHarness(page).run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            holder = page.query_one("#settings-engines")
            order = [page.row_id(row) for row in holder.query(KvRow)]
            assert order == [
                "settings-update-engine-0-3-0-cu13",
                "settings-update-engine-0-2-0-cu13",
                "settings-update-engine-0-1-0-cu13",
            ]
            rows = {
                page.row_id(row): str(row.value)
                for row in holder.query(KvRow)
            }
            assert rows["settings-update-engine-0-3-0-cu13"].endswith("current")
            assert rows["settings-update-engine-0-2-0-cu13"].endswith("kept")

            result = page.use_engine("0.2.0-cu13")
            assert result.ok, result.message
            await pilot.pause()
            assert store.current() is not None
            assert store.current().id == "0.2.0-cu13"
            rows = {
                page.row_id(row): str(row.value)
                for row in holder.query(KvRow)
            }
            assert rows["settings-update-engine-0-2-0-cu13"].endswith("current")
            assert rows["settings-update-engine-0-3-0-cu13"].endswith("kept")

    run(check())


def test_the_update_dialog_opens_with_source_plus_rebuild_focused(lab: catalog.LabPaths) -> None:
    from hyperlab.pages.settings.page import UpdateChoiceDialog

    class Host(App):
        def __init__(self) -> None:
            super().__init__()
            for theme in build_themes():
                self.register_theme(theme)
            self.theme = palette.DEFAULT_THEME

    async def check() -> None:
        app = Host()
        async with app.run_test(size=(100, 30)) as pilot:
            dialog = UpdateChoiceDialog(
                "Update the engine",
                "two ways",
                cancel="Cancel",
                choices=[
                    ("source + rebuild (about 1-2 min)", "source"),
                    ("source + ready engine (no build)", "bundle"),
                    ("Cancel", None),
                ],
            )
            app.push_screen(dialog)
            await pilot.pause()
            focused = dialog.focused
            assert focused is not None
            assert focused.id == "dialog-choice-0"

    run(check())


def test_a_dirty_clone_refuses_and_never_runs_a_git_pull(lab: catalog.LabPaths) -> None:
    calls: list[str] = []
    builds: list[str] = []

    def runner(argv: list[str]) -> tuple[int, str, str]:
        joined = " ".join(argv)
        calls.append(joined)
        if joined.endswith("--is-inside-work-tree"):
            return (0, "true\n", "")
        if "@{u}" in joined:
            return (0, "priv/dev\n", "")
        if "status" in argv:
            return (0, " M dev/launcher/x.py\n", "")
        if "--abbrev-ref" in argv:
            return (0, "dev\n", "")
        if argv and argv[-1] == "HEAD":
            return (0, "abc123\n", "")
        return (0, "", "")

    page = make_page(
        lab, repo_runner=runner, build_action=lambda: builds.append("build")
    )
    result = page.pull_repo()

    assert result.ok is False
    assert "uncommitted changes" in result.message
    assert "dirty" in result.message
    assert not any("pull" in call.split() for call in calls)
    assert builds == [], "a refused pull must not start a build"


def _clean_git():
    def runner(argv: list[str]) -> tuple[int, str, str]:
        joined = " ".join(argv)
        if joined.endswith("--is-inside-work-tree"):
            return (0, "true\n", "")
        if "@{u}" in joined:
            return (0, "priv/dev\n", "")
        if "status" in argv:
            return (0, "", "")
        if "--abbrev-ref" in argv:
            return (0, "dev\n", "")
        if argv and argv[-1] == "HEAD":
            return (0, "abc123\n", "")
        if "rev-list" in argv:
            return (0, "2\n", "")
        if argv[-2:] == ["pull", "--ff-only"]:
            return (0, "Fast-forward\n", "")
        return (0, "", "")

    return runner


def test_a_clean_pull_chains_into_the_one_build_entry(lab: catalog.LabPaths) -> None:
    builds: list[str] = []
    page = make_page(
        lab, repo_runner=_clean_git(), build_action=lambda: builds.append("build")
    )

    result = page.pull_repo()

    assert result.ok is True, result.message
    assert builds == ["build"], "a successful pull starts the build exactly once"
    assert "rebuild is running" in result.message


def test_the_update_choices_name_both_ways_and_default_to_source(
    lab: catalog.LabPaths,
) -> None:
    page = make_page(lab)
    labels = [label for label, _value in page.update_choices()]
    assert "source + rebuild (about 1-2 min)" in labels
    assert "source + ready engine (no build)" in labels

    called: list[str] = []
    page.pull_repo = lambda: called.append("source") or ActionResult(True, "pulled")
    page.update_with_bundle = lambda: called.append("bundle")
    page._record = lambda result: result

    page._update_choice_answer("source")
    page._update_choice_answer(None)

    assert called == ["source"], "A never touches the bundle, cancel does nothing"


def test_the_bundle_choice_refuses_a_release_for_another_family(
    lab: catalog.LabPaths,
) -> None:
    from types import SimpleNamespace

    builds: list[str] = []
    page = make_page(
        lab,
        host_probe=lambda: SimpleNamespace(os="windows", gpu_cc="8.6"),
        build_action=lambda: builds.append("build"),
    )
    page._record = lambda result: result
    page.download_update = lambda: (_ for _ in ()).throw(
        AssertionError("a mismatched bundle must not download")
    )
    page._last_check = release_check.CheckResult(
        "newer",
        release_check.Release(
            "0.3.0", "cu12", "", "https://example.invalid/x.zip", "hyper-cu12.zip", ""
        ),
        "0.2.0",
        "",
    )

    result = page.update_with_bundle()

    assert not result.ok
    assert "cu12" in result.message and "cuda13" in result.message
    assert builds == [], "B never builds"


def test_the_bundle_choice_downloads_the_matching_bundle_and_never_builds(
    lab: catalog.LabPaths,
) -> None:
    from types import SimpleNamespace

    builds: list[str] = []
    page = make_page(
        lab,
        host_probe=lambda: SimpleNamespace(os="windows", gpu_cc="8.6"),
        build_action=lambda: builds.append("build"),
    )
    page._record = lambda result: result
    page.download_update = lambda: ActionResult(True, "downloading")
    page._last_check = release_check.CheckResult(
        "newer",
        release_check.Release(
            "0.3.0", "cu13", "", "https://example.invalid/x.zip", "hyper-cu13.zip", ""
        ),
        "0.2.0",
        "",
    )

    result = page.update_with_bundle()

    assert result.ok is True
    assert page._pending_bundle.bundle == "cuda13"
    assert builds == [], "B never builds"


def test_migrate_imports_old_stores_and_never_an_engine(
    lab: catalog.LabPaths, tmp_path: Path
) -> None:
    old = tmp_path / "old" / "hyper-lab"
    old.mkdir(parents=True)
    (old / "settings.json").write_text('{"mode": "old"}', encoding="utf-8")
    (old / "models.json").write_text('[{"id": "m"}]', encoding="utf-8")
    (old / "run").mkdir()
    (old / "run" / "r.json").write_text("{}", encoding="utf-8")
    old_build = old / "build"
    old_build.mkdir()
    (old_build / "hyper.exe").write_bytes(b"engine")

    page = make_page(lab)
    page._record = lambda result: result
    page._push_later = lambda screen, callback: None
    lab.settings_file.write_text('{"mode": "current"}', encoding="utf-8")

    planned = page.migrate_old(str(tmp_path / "old"))
    assert planned.ok
    assert lab.settings_file.read_text(encoding="utf-8") == '{"mode": "current"}'

    result = page.migrate_old(str(tmp_path / "old"), confirm=True)
    assert result.ok, result.message
    assert (lab.run_dir / "r.json").is_file()
    assert not (lab.dev_root / "build" / "hyper.exe").exists(), "no engine binary is copied"


def test_migrate_names_a_current_store_it_would_replace(
    lab: catalog.LabPaths, tmp_path: Path
) -> None:
    import os

    old = tmp_path / "old" / "hyper-lab"
    old.mkdir(parents=True)
    (old / "settings.json").write_text('{"mode": "old"}', encoding="utf-8")
    lab.settings_file.write_text('{"mode": "current"}', encoding="utf-8")
    os.utime(old / "settings.json", (2_000_000_000, 2_000_000_000))

    page = make_page(lab)
    page._record = lambda result: result
    page._push_later = lambda screen, callback: None
    planned = page.migrate_old(str(tmp_path / "old"))

    text = lab_migrate.summary(planned.data)
    assert "settings.json" in text
    assert "replacing a current file" in text
    assert lab.settings_file.read_text(encoding="utf-8") == '{"mode": "current"}', (
        "nothing is replaced before the confirm"
    )


def test_migrate_says_nothing_to_migrate_and_lists_what_it_scanned(
    lab: catalog.LabPaths, tmp_path: Path
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    page = make_page(lab)
    page._record = lambda result: result

    result = page.migrate_old(str(empty))

    assert not result.ok
    assert "nothing to migrate" in result.message
    assert "settings.json" in result.message and "packs/" in result.message


def test_mount_touches_no_network_and_runs_no_action(lab: catalog.LabPaths) -> None:
    calls = {"fetch": 0, "git": 0}

    def fetch(url: str) -> tuple[int, str]:
        calls["fetch"] += 1
        raise AssertionError("the check must not run at mount")

    def runner(argv: list[str]) -> tuple[int, str, str]:
        calls["git"] += 1
        raise AssertionError("git must not run at mount")

    page = make_page(lab, update_fetch=fetch, repo_runner=runner)

    async def check() -> None:
        async with PageHarness(page).run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert calls == {"fetch": 0, "git": 0}
            assert page._update_busy is False
            assert page._last_check is None

    run(check())


def test_engine_row_widget_id_sanitizes_version_dots():
    # Kept-engine folder ids carry version dots ("0.2.0-cu13"); Textual widget
    # ids reject dots, which crashed the lab screen. The row id must be sanitized.
    from types import SimpleNamespace

    from hyperlab.pages.settings.page import UpdateSection, _engine_widget_id

    assert _engine_widget_id("0.2.0-cu13") == "0-2-0-cu13"
    entry = SimpleNamespace(id="0.2.0-cu13", version="0.2.0", lane="cu13", built="", current=False)
    rows = UpdateSection([entry]).engine_rows()
    assert len(rows) == 1
    assert rows[0]._value_id == "settings-update-engine-0-2-0-cu13"
    assert "." not in rows[0]._value_id
