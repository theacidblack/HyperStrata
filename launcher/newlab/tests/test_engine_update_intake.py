"""Engine source intake: inspect, plan, then extract only on a yes.

Every path is a temporary zip.  No engine, no server and no build is started:
the build entry point is faked and only its argument is checked.
"""

from __future__ import annotations

import asyncio
import sys
import zipfile
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.actions import ActionResult  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.services import update_source  # noqa: E402
from test_engine_install import make_lab, make_page  # noqa: E402

CMAKE = "project(hyper VERSION {version} LANGUAGES CXX)\n"


def run(coro):
    return asyncio.run(coro)


def write_source_zip(path: Path, version: str = "0.2.1") -> Path:
    """A source zip with one top-level folder, as a release is packed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("HyperStrata/CMakeLists.txt", CMAKE.format(version=version))
        archive.writestr("HyperStrata/src/hyper.cpp", "int main() { return 0; }\n")
    return path


def test_a_source_zip_is_inspected_and_planned(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page = make_page(lab)
    page.running_version = lambda: "0.2.0"  # type: ignore[method-assign]

    for version, word in (("0.2.1", "newer"), ("0.2.0", "equal"), ("0.1.9", "older")):
        archive = write_source_zip(tmp_path / f"source-{version}.zip", version)
        result = page.intake_source(archive)
        assert result.ok, result.message
        assert result.data.version == version
        assert result.data.relation == word
        assert f"version {version}" in result.message
        assert f"({word})" in result.message
        assert "2 files" in result.message

    # The inspect step alone wrote nothing.
    assert not (lab.lab_home / "updates").exists()


def test_answering_no_writes_nothing(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page = make_page(lab)
    page.running_version = lambda: "0.2.0"  # type: ignore[method-assign]
    archive = write_source_zip(tmp_path / "source.zip")

    asked = page.intake_source(archive)
    assert asked.ok, asked.message
    page._source_confirm_answer(False)

    assert page.source_root is None
    assert not (lab.lab_home / "updates").exists()


def test_answering_yes_extracts_and_hands_the_root_to_the_build(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    page = make_page(lab)
    page.running_version = lambda: "0.2.0"  # type: ignore[method-assign]
    handed: list[Path] = []
    page.prepare_source_build = (  # type: ignore[method-assign]
        lambda root: handed.append(Path(root))
        or ActionResult(True, "source applied")
    )
    archive = write_source_zip(tmp_path / "source.zip")

    page.intake_source(archive)
    page._source_confirm_answer(True)

    assert len(handed) == 1
    root = handed[0]
    assert root.name == "HyperStrata"
    assert root.is_relative_to(lab.lab_home / "updates")
    assert (root / "CMakeLists.txt").is_file()
    assert (root / "src" / "hyper.cpp").is_file()


def test_a_non_source_zip_shows_the_service_refusal(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page = make_page(lab)
    archive = tmp_path / "photos.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("photos/a.txt", "not a source tree\n")

    result = page.update_from(archive)

    assert result.ok is False
    assert "no CMakeLists.txt" in result.message
    assert "project(hyper VERSION" in result.message
    assert page.source_root is None


def test_nothing_runs_at_mount(tmp_path: Path, monkeypatch) -> None:
    """The page may not inspect, plan, extract or build just by opening."""
    lab = make_lab(tmp_path)
    calls: list[str] = []

    def note(name: str):
        def call(*_args, **_kwargs):
            calls.append(name)
            return None

        return call

    monkeypatch.setattr(update_source, "inspect", note("inspect"))
    monkeypatch.setattr(update_source, "plan_update", note("plan_update"))
    monkeypatch.setattr(update_source, "extract", note("extract"))

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.1)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()

    run(check())
    assert calls == []
