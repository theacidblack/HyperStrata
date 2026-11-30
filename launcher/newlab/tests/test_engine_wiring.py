"""Build and Engine wiring, with a fake runner and a fake host.

No real cmake, engine or server is started here.  The host dict describes one
Windows PC with CUDA 13.3 and 12.9, so the plan's argv is deterministic.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from strata_lab import catalog, plan  # noqa: E402
from strata_lab.app import StrataLab  # noqa: E402
from strata_lab.pages.engine.panels.build_settings.panel import (  # noqa: E402
    BuildSettingsPanel,
)
from strata_lab.services import build_config  # noqa: E402
from strata_lab.services.process import FakeRunner  # noqa: E402

TK133 = plan.Toolkit(
    "13.3", "/cuda/13.3", "/cuda/13.3/bin/nvcc", (75, 80, 86, 89, 90, 100, 103, 120)
)
TK129 = plan.Toolkit(
    "12.9", "/cuda/12.9", "/cuda/12.9/bin/nvcc", plan.LANES
)


def run(coro):
    return asyncio.run(coro)


def fake_host() -> plan.Host:
    return plan.Host(
        os="windows",
        arch="AMD64",
        cpu_isa="avx2",
        cpu_name="Fake CPU 8c/16t",
        gpu_cc="8.6",
        gpu_name="NVIDIA GeForce RTX 3090",
        driver_cuda="13.3",
        toolkits=(TK133, TK129),
        vs_cuda_targets=("13.3", "12.9"),
        has_ninja=True,
        has_vcvars=True,
        has_cmake=True,
        cores=8,
        threads=16,
        ram_gib=31.9,
    )


def make_paths(tmp_path: Path) -> catalog.LabPaths:
    home = tmp_path / "lab"
    return catalog.LabPaths(
        dev_root=tmp_path,
        lab_home=home,
        models_file=tmp_path / "models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=tmp_path / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=tmp_path / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
    )


def expected_plan(settings: build_config.BuildSettings) -> plan.Plan:
    return plan.plan(build_config.to_request(settings), fake_host())


def good_runner(current: plan.Plan) -> FakeRunner:
    return FakeRunner(
        {
            tuple(current.command): (["-- Configuring done", "-- Generating done"], 0),
            tuple(current.build): (["[1/2] building hyper", "[2/2] linking hyper"], 0),
        }
    )


def log_text(app: StrataLab) -> str:
    return "\n".join(app.query_one("#page-engine").build_lines)


def test_build_settings_persist_every_field(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(86, 89),
        toolkit="12.9",
        floor="avx2",
        dir="build-mine",
        jobs="6",
        extra="-DFOO=bar",
    )
    build_config.save(paths, settings, lane="86")
    loaded = build_config.load(paths, cores=8)
    assert loaded == settings
    raw = json.loads(paths.build_file.read_text(encoding="utf-8"))
    assert raw["arch"] == "86;89"
    assert raw["cuda"] == "12.9"
    assert raw["isa"] == "avx2"
    assert raw["lane"] == "86"


def test_defaults_when_build_json_is_missing(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    loaded = build_config.load(paths, cores=8)
    assert loaded.arch_text == "auto"
    assert loaded.toolkit == "auto"
    assert loaded.floor == "auto"
    assert loaded.dir == "build-hyper"
    assert loaded.jobs == "7"


def test_page_plan_and_blockers_match_plan(tmp_path: Path) -> None:
    async def check() -> None:
        app = StrataLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(60, 120), toolkit="auto", dir="build-hyper", jobs="4"
            )
            page.reload()
            current = page.current_plan
            assert any("Pascal" in item for item in current.blockers)
            assert current.command[:2] == ["cmake", "-S"]
            assert "--target" in current.build

    run(check())


def test_configure_argv_is_shown_exactly(tmp_path: Path) -> None:
    async def check() -> None:
        app = StrataLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", floor="auto", dir="build-hyper", jobs="6"
            )
            page.settings = settings
            page.reload()
            current = expected_plan(settings)
            assert page.current_plan.command == current.command
            page.open_build()
            await pilot.pause()
            from textual.widgets import Static

            shown = str(
                app.screen.query_one("#engine-configure", Static).render()
            )
            lines = shown.splitlines()
            assert lines[0] == "cmake"
            assert "  -DCMAKE_CUDA_ARCHITECTURES=86-real" in lines
            assert all(line.startswith("  ") for line in lines[1:])

    run(check())


def test_fake_build_streams_and_updates_chip(tmp_path: Path) -> None:
    async def check() -> None:
        paths = make_paths(tmp_path)
        app = StrataLab(lab_paths=paths)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", floor="auto", dir="build-hyper", jobs="6"
            )
            page.reload()
            current = expected_plan(page.settings)
            page.runner = good_runner(current)

            assert page.build().ok is False
            result = page.build(confirm=True)
            assert result.ok, result.message
            assert page.runner.calls == [
                (tuple(current.command), str(paths.dev_root)),
                (tuple(current.build), str(paths.dev_root)),
            ]
            assert "building hyper" in log_text(app)

            saved = json.loads(paths.build_file.read_text(encoding="utf-8"))
            assert saved["lane"] == "86"
            assert catalog.load_build(paths).lane == "86"
            from textual.widgets import Static

            chip = str(app.query_one("#build-chip", Static).render())
            assert chip == "ENGINE - sm_86"

    run(check())


def test_failed_build_keeps_the_old_chip(tmp_path: Path) -> None:
    async def check() -> None:
        paths = make_paths(tmp_path)
        paths.build_file.parent.mkdir(parents=True, exist_ok=True)
        paths.build_file.write_text(
            json.dumps({"arch": "86", "jobs": "6", "dir": "build-hyper", "lane": "86"}),
            encoding="utf-8",
        )
        app = StrataLab(lab_paths=paths)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page.host = fake_host()
            page.reload()
            from textual.widgets import Static

            before = str(app.query_one("#build-chip", Static).render())
            assert before == "ENGINE - sm_86"

            page.settings = build_config.BuildSettings(
                lanes=(120,), toolkit="13.3", dir="build-hyper", jobs="6"
            )
            page.reload()
            current = expected_plan(page.settings)
            page.runner = FakeRunner(
                {tuple(current.command): (["CMake Error: no CUDA"], 2)}
            )
            result = page.build(confirm=True)
            assert result.ok is False
            assert "exit code 2" in result.message
            assert "CMake Error" in log_text(app)

            after = str(app.query_one("#build-chip", Static).render())
            assert after == before == "ENGINE - sm_86"
            saved = json.loads(paths.build_file.read_text(encoding="utf-8"))
            assert saved["lane"] == "86"

    run(check())


def test_start_and_stop_go_through_the_runner(tmp_path: Path) -> None:
    async def check() -> None:
        paths = make_paths(tmp_path)
        exe = paths.dev_root / "build" / "hyper.exe"
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b"fake")
        paths.build_file.parent.mkdir(parents=True, exist_ok=True)
        paths.build_file.write_text(json.dumps({"arch": "86", "lane": "86"}), encoding="utf-8")
        app = StrataLab(lab_paths=paths)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.runner = FakeRunner()
            page.reload()
            # One-second chip refresh can fire during teardown; this test is
            # about the runner, not the timer.
            app._refresh_timer.stop()

            assert page.start().ok is False
            result = page.start(confirm=True)
            assert result.ok, result.message
            assert page.runner.calls[0][0] == (
                str(exe),
                "--serve",
                "--max-context",
                "131072",
            )
            assert page.stop().ok is True
            assert page.runner.stopped is True
            assert page.stop().ok is False

    run(check())


def test_settings_panel_change_saves_build_json(tmp_path: Path) -> None:
    async def check() -> None:
        paths = make_paths(tmp_path)
        app = StrataLab(lab_paths=paths)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            page.open_build()
            await pilot.pause()
            panel = app.screen.query_one(BuildSettingsPanel)
            changed = build_config.BuildSettings(
                lanes=(75,), toolkit="12.9", floor="avx", dir="build-hyper",
                jobs="5", extra="-DBAR=1",
            )
            panel.post_message(BuildSettingsPanel.Changed(changed))
            await pilot.pause()
            loaded = build_config.load(paths, cores=8)
            assert loaded.lanes == (75,)
            assert loaded.toolkit == "12.9"
            assert loaded.floor == "avx"
            assert loaded.jobs == "5"
            assert loaded.extra == "-DBAR=1"

    run(check())


def _rendered_lines(app: StrataLab) -> list[str]:
    update = app.screen._compositor.render_full_update()
    lines: list[str] = []
    for item in update.strips:
        if hasattr(item, "values"):
            candidates = list(item.values())
            item = candidates[0] if candidates else None
        elif isinstance(item, dict):
            candidates = list(item.values())
            item = candidates[0] if candidates else None
        lines.append(
            "".join(segment.text for segment in item) if item is not None else ""
        )
    return lines


def _assert_screen_fits(app: StrataLab, width: int, height: int) -> None:
    screen = app.screen
    for y, text in enumerate(_rendered_lines(app)):
        assert len(text) <= width, (y, len(text), text[: width + 20])
    for widget in screen.walk_children():
        if not widget.display:
            continue
        region = widget.region
        assert region.right <= width, (type(widget).__name__, region)
        assert region.bottom <= height, (type(widget).__name__, region)


@pytest.mark.parametrize(("width", "height"), ((120, 36), (80, 24)))
def test_engine_page_never_overflows(width: int, height: int, tmp_path: Path) -> None:
    async def check() -> None:
        app = StrataLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(width, height)) as pilot:
            await pilot.pause(0.35)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,),
                toolkit="auto",
                floor="auto",
                dir="build-hyper",
                jobs="6",
                extra="",
            )
            page.reload()
            await pilot.pause(0.1)
            _assert_screen_fits(app, width, height)

    run(check())


def test_lane_chips_show_number_tick_and_this_card(tmp_path: Path) -> None:
    async def check() -> None:
        app = StrataLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(lanes=(60, 86))
            page.reload()
            page.open_build()
            await pilot.pause()
            panel = app.screen.query_one(BuildSettingsPanel)
            from strata_lab.components import ActionChip

            for lane in plan.LANES:
                label = str(panel.query_one(f"#lane-{lane}", ActionChip).render())
                assert str(lane) in label
            assert "\u2713" in str(panel.query_one("#lane-60", ActionChip).render())
            assert str(panel.query_one("#lane-86", ActionChip).render()) == "\u2713 86*"

    run(check())


def test_floor_shows_one_value_and_source_separately() -> None:
    host = fake_host()
    auto, auto_note = build_config.floor_display(
        build_config.BuildSettings(floor="auto"), host
    )
    assert auto == "avx2 (host)"
    assert auto_note == ""
    tick, note = build_config.floor_display(
        build_config.BuildSettings(floor="avx2;none"), host
    )
    assert tick == "none (tick)"
    assert "oldest" in note and "none" in note
    assert ";" not in tick


def test_configure_lines_hang_by_two_and_never_exceed_width() -> None:
    from strata_lab.pages.engine.panels.commands.panel import command_lines

    argv = [
        "cmake",
        "-S",
        ".",
        "-B",
        "build-hyper",
        "-DCMAKE_CUDA_COMPILER=C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.3\\bin\\nvcc.exe",
        "-DSTRATA_ISA_FLOOR=none",
    ]
    lines = command_lines(argv, 44)
    assert lines[0] == "cmake"
    assert all(line.startswith("  ") for line in lines[1:])
    assert all(len(line) <= 44 for line in lines)
    assert "  -S" in lines
    assert "  -DSTRATA_ISA_FLOOR=none" in lines


def test_two_key_labels_never_share_a_line(tmp_path: Path) -> None:
    from strata_lab.pages.engine.panels.facts.panel import FACTS_LABELS

    async def check() -> None:
        app = StrataLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.35)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause(0.1)
            for line in _rendered_lines(app):
                found = [label for label in FACTS_LABELS if label in line]
                assert len(found) <= 1, (found, line)

    run(check())


def test_shortened_values_keep_both_ends_and_an_ellipsis(tmp_path: Path) -> None:
    from strata_lab.pages.engine.panels.facts.panel import FactsPanel

    async def check() -> None:
        app = StrataLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.35)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause(0.1)
            facts = app.query_one(FactsPanel)
            for row_id, full in facts.full_values.items():
                shown = facts.rendered_values[row_id]
                if shown == full:
                    continue
                assert "..." in shown, (row_id, full, shown)
                assert shown.startswith(full[:3]), (row_id, full, shown)
                assert shown.endswith(full[-3:]), (row_id, full, shown)

    run(check())
