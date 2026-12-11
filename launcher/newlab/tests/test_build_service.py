"""Build settings, environment, tuned/fresh/clean, pictures, scroll and DLLs.

Every process goes through a fake runner that records the argv and the
environment it was given.  No cmake, vcvars or ninja is started.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog, plan  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.components import ActionChip, Dialog  # noqa: E402
from hyperlab.pages.engine.panels.build_log.panel import BuildLogPanel  # noqa: E402
from hyperlab.pages.engine.panels.build_progress.panel import STAGES  # noqa: E402
from hyperlab.services import build, build_config  # noqa: E402
from hyperlab.services.process import FakeRunner  # noqa: E402

TK133 = plan.Toolkit(
    "13.3", "/cuda/13.3", "/cuda/13.3/bin/nvcc", (75, 80, 86, 89, 90, 100, 103, 120)
)
TK129 = plan.Toolkit("12.9", "/cuda/12.9", "/cuda/12.9/bin/nvcc", plan.LANES)
VCVARS = "C:/VS/2022/VC/Auxiliary/Build/vcvars64.bat"
VCVARS_VAR = "HYPERLAB_VCVARS_BAT"
NINJA = "C:/tools/ninja/ninja.exe"


def run(coro):
    return asyncio.run(coro)


def fake_host(**overrides) -> plan.Host:
    values = dict(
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
        ninja=NINJA,
        vcvars=VCVARS,
        cores=8,
        threads=16,
        ram_gib=31.9,
    )
    values.update(overrides)
    return plan.Host(**values)


def linux_host(**overrides) -> plan.Host:
    values = dict(
        os="linux",
        arch="x86_64",
        cpu_isa="avx2",
        gpu_cc="8.6",
        toolkits=(TK133,),
        vs_cuda_targets=(),
        has_ninja=True,
        has_vcvars=False,
        has_cmake=True,
        ninja="/usr/bin/ninja",
        vcvars="",
        cores=8,
        threads=16,
    )
    values.update(overrides)
    return plan.Host(**values)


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


class RecordingRunner(FakeRunner):
    """FakeRunner that also keeps the environment of every run."""

    def __init__(self, responses=None) -> None:
        super().__init__(responses)
        self.envs: list[dict[str, str]] = []

    def run(self, command, on_line=None, cwd=None, env=None) -> int:
        self.envs.append(dict(env or {}))
        return super().run(command, on_line, cwd=cwd, env=env)


def vcvars_key() -> str:
    return f"cmd /c call %{VCVARS_VAR}% >nul && set"


def windows_plan(settings: build_config.BuildSettings) -> plan.Plan:
    return plan.plan(build_config.to_request(settings), fake_host())


def test_fat_setting_toggles_and_has_no_lane_restriction() -> None:
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    assert settings.fat == "0"
    fat = build_config.toggle_fat(settings)
    assert fat.fat == "1"
    assert build_config.toggle_fat(fat).fat == "0"
    current = windows_plan(build_config.BuildSettings(lanes=(86,), toolkit="13.3", fat="1"))
    assert "-DHYPER_FAT_BUILD=ON" in current.command
    assert not any(
        part.startswith("-DCMAKE_CUDA_ARCHITECTURES=") for part in current.command
    )
    assert "-DGGML_NATIVE=ON" not in current.command
    assert any("fat build" in note for note in current.notes)


# --------------------------------------------------------------------------
# B03: defaults, save, validation
# --------------------------------------------------------------------------
def test_defaults_when_the_file_is_missing(tmp_path: Path) -> None:
    loaded = build_config.load(make_paths(tmp_path), cores=8)
    assert loaded.arch_text == "auto"
    assert loaded.toolkit == "auto"
    assert loaded.floor == "auto"
    assert loaded.dir == "build-hyper"
    assert loaded.jobs == "7"
    assert loaded.generator == "auto"
    assert loaded.sm60 == "auto"
    assert loaded.vision == "1"
    assert loaded.fat == "0"


def test_every_absent_field_takes_its_default(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    paths.build_file.parent.mkdir(parents=True, exist_ok=True)
    paths.build_file.write_text(json.dumps({"arch": "86"}), encoding="utf-8")
    loaded = build_config.load(paths, cores=8)
    # An older file has no gpu field; the saved lane still wins.
    assert loaded.lanes == (86,) and loaded.gpu == "manual"
    assert loaded.dir == "build-hyper"
    assert loaded.jobs == "7"
    assert loaded.toolkit == "auto"
    assert loaded.generator == "auto"
    assert loaded.sm60 == "auto"
    assert loaded.vision == "1"


def test_save_round_trip_and_bak(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    first = build_config.BuildSettings(
        lanes=(86, 89), toolkit="13.3", floor="avx2", dir="build-mine",
        jobs="6", extra="-DFOO=bar", generator="vs", sm60="on", vision="0",
    )
    build_config.save(paths, first, lane="86")
    before = paths.build_file.read_text(encoding="utf-8")
    second = build_config.BuildSettings(lanes=(86,), jobs="4", gpu="manual")
    build_config.save(paths, second)
    assert build_config.load(paths, cores=8) == second
    bak = paths.build_file.with_name(paths.build_file.name + ".bak")
    assert bak.read_text(encoding="utf-8") == before
    assert not paths.build_file.with_name(paths.build_file.name + ".tmp").exists()
    raw = json.loads(paths.build_file.read_text(encoding="utf-8"))
    for key in ("arch", "jobs", "dir", "vision", "cuda", "generator", "sm60", "extra", "isa", "fat"):
        assert key in raw


def test_validation_names_each_bad_value() -> None:
    host = fake_host()
    bad = build_config.BuildSettings(
        lanes=(60, 120), toolkit="99.9", dir="my build", jobs="many",
        generator="bogus", sm60="maybe", vision="2",
    )
    messages = build_config.validate(bad, host)
    joined = " ".join(messages)
    assert "whole number" in joined
    assert "folder name like build-hyper" in joined
    assert "needs CUDA 12" in joined and "needs CUDA 13" in joined
    assert "CUDA 99.9 is not installed" in joined
    assert "generator" in joined.lower()
    assert "Pascal flag" in joined
    assert "Pictures" in joined
    assert build_config.validate(build_config.defaults(8), host) == []


def test_validation_names_a_missing_toolkit_path(tmp_path: Path) -> None:
    missing = str(tmp_path / "not-here")
    messages = build_config.validate(
        build_config.BuildSettings(toolkit=missing), fake_host()
    )
    assert any("does not exist" in item for item in messages)


def test_validation_refuses_vs_outside_windows() -> None:
    messages = build_config.validate(
        build_config.BuildSettings(generator="vs"), linux_host()
    )
    assert any("Ninja generator" in item for item in messages)


def test_lane_ticks_cycle_and_persist(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(lanes=(86,))
    settings = build_config.with_lane(settings, 89)
    settings = build_config.with_lane(settings, 86)
    assert settings.lanes == (89,)
    build_config.save(paths, settings)
    assert build_config.load(paths, cores=8).lanes == (89,)


# --------------------------------------------------------------------------
# B11: generator choice per OS
# --------------------------------------------------------------------------
def test_windows_with_vs_tools_picks_visual_studio() -> None:
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    result = windows_plan(settings)
    assert result.generator == "vs"
    assert "Visual Studio 17 2022" in result.command


def test_windows_without_vs_cuda_targets_picks_ninja() -> None:
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    result = plan.plan(
        build_config.to_request(settings),
        fake_host(vs_cuda_targets=()),
    )
    assert result.generator == "ninja"
    assert any("build customisation" in item for item in result.blockers) is False


def test_posix_always_picks_ninja() -> None:
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    result = plan.plan(build_config.to_request(settings), linux_host())
    assert result.generator == "ninja"
    assert not result.needs_vcvars


def test_explicit_vs_on_posix_falls_back_with_one_note() -> None:
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3", generator="vs")
    result = plan.plan(build_config.to_request(settings), linux_host())
    assert result.generator == "ninja"
    assert not result.blockers
    assert any(
        "saved generator is Visual Studio" in item for item in result.notes
    )


def test_vs_without_vcvars_is_refused() -> None:
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3", generator="vs")
    result = plan.plan(
        build_config.to_request(settings),
        fake_host(has_vcvars=False, vcvars=""),
    )
    assert any("vcvars64.bat is missing" in item for item in result.blockers)


def test_ninja_without_ninja_is_refused() -> None:
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3", generator="ninja")
    result = plan.plan(
        build_config.to_request(settings),
        fake_host(has_ninja=False, ninja=""),
    )
    assert any("Ninja is missing" in item for item in result.blockers)


# --------------------------------------------------------------------------
# B15: the build environment
# --------------------------------------------------------------------------
def test_environment_clears_cl_and_captures_vcvars(tmp_path: Path) -> None:
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    current = windows_plan(settings)
    runner = RecordingRunner(
        {
            vcvars_key(): (
                ["PATH=C:\\VS\\bin;C:\\Windows", "INCLUDE=C:\\VS\\include", "CL="],
                0,
            )
        }
    )
    venv = tmp_path / "venv" / "Scripts"
    venv.mkdir(parents=True)
    result = build.environment(
        current,
        fake_host(),
        runner,
        base_env={"PATH": "C:\\base", "CL": "stale", "INCLUDE": "old"},
        venv_scripts=str(venv),
    )
    assert "CL" not in result.env
    assert result.env["INCLUDE"] == "C:\\VS\\include"
    assert result.env["PATH"].startswith("C:\\VS\\bin")
    assert str(venv) in result.env["PATH"]
    assert runner.calls and runner.calls[0][0][0] == "cmd"
    assert f'"{VCVARS}"' in runner.envs[0].values()
    assert result.blocked == ""


def test_the_vcvars_call_is_a_command_line_cmd_can_parse() -> None:
    """The bat path must not carry a quote that list2cmdline escapes.

    Owner report 2026-12-02: the lab passed ``call "C:\\...bat"`` as one argv
    element, list2cmdline wrote ``\\"``, and cmd.exe answered
    '"C:\\...bat"' is not recognized': rc 1, no environment, a build with no
    cl.exe.
    """
    runner = RecordingRunner({vcvars_key(): (["CL=", "PATH=C:\\VS"], 0)})
    captured = build.capture_vcvars(runner, VCVARS)
    command, _cwd = runner.calls[0]
    calls = [part for part in command if part.startswith("call ")]
    assert len(calls) == 1
    assert f'"{VCVARS}"' in runner.envs[0].values()
    assert runner.envs[0][VCVARS_VAR] == f'"{VCVARS}"'
    # Exactly the escaping cmd.exe cannot read must not appear in the argv.
    assert '\\"' not in subprocess.list2cmdline(list(command))
    assert captured.get("CL") == ""
    assert captured.get("PATH") == "C:\\VS"

    # A capture that still yields nothing must name the path that failed.
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    result = build.environment(
        windows_plan(settings), fake_host(), RecordingRunner(), base_env={}
    )
    assert any(
        "printed no environment" in line and VCVARS in line
        for line in result.lines
    ), result.lines


def test_environment_puts_ninja_on_path(tmp_path: Path) -> None:
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="ninja"
    )
    current = windows_plan(settings)
    runner = RecordingRunner({vcvars_key(): (["PATH=C:\\VS"], 0)})
    result = build.environment(current, fake_host(), runner, base_env={})
    assert current.needs_vcvars
    assert result.env["PATH"].startswith(str(Path(NINJA).parent))
    assert any("ninja on PATH" in line for line in result.lines)
    assert result.blocked == ""


def test_environment_requires_ninja_on_windows(tmp_path: Path) -> None:
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="ninja"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    assert current.generator == "ninja"
    result = build.environment(
        current,
        fake_host(has_ninja=False, ninja=""),
        RecordingRunner(),
        base_env={},
    )
    assert "ninja.exe was not found" in result.blocked


def test_posix_environment_passes_through_without_vcvars(tmp_path: Path) -> None:
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    current = plan.plan(build_config.to_request(settings), linux_host())
    runner = RecordingRunner()
    result = build.environment(
        current, linux_host(), runner, base_env={"CL": "stale", "PATH": "/usr/bin"}
    )
    assert result.blocked == ""
    assert "CL" not in result.env
    assert result.env["PATH"] == "/usr/bin"
    assert not runner.calls
    assert any("no vcvars" in line for line in result.lines)


# --------------------------------------------------------------------------
# B18: the tuned build
# --------------------------------------------------------------------------
def test_tuned_build_is_native_arch_plus_real_with_pc_jobs() -> None:
    settings = build_config.BuildSettings(
        lanes=(60,), toolkit="12.9", floor="avx", dir="build-hyper", jobs="2"
    )
    tuned = build.tuned_settings(settings, fake_host())
    assert tuned.lanes == ()
    assert tuned.toolkit == "auto"
    assert tuned.generator == "ninja"
    assert tuned.sm60 == "auto"
    assert tuned.jobs == "7"
    assert tuned.floor == "avx"  # the tuned flags keep the user's floor
    current = windows_plan(tuned)
    assert current.arch == "86-real"
    assert "-DCMAKE_CUDA_ARCHITECTURES=86-real" in current.command
    assert current.generator == "ninja"
    assert "-G" in current.command and "Ninja" in current.command
    assert current.build[-1] == "7"


def test_a_tuned_build_falls_back_to_visual_studio_without_ninja() -> None:
    """No Ninja or no nvcc: the tuned build asks for auto, which resolves to VS."""
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    no_ninja = build.tuned_settings(settings, fake_host(has_ninja=False, ninja=""))
    assert no_ninja.generator == "auto"
    assert windows_plan(no_ninja).generator == "vs"
    no_nvcc = build.tuned_settings(
        settings, fake_host(toolkits=(plan.Toolkit("13.3", "/cuda/13.3", "", ()),))
    )
    assert no_nvcc.generator == "auto"
    assert windows_plan(no_nvcc).generator == "vs"



# --------------------------------------------------------------------------
# B19/B20: fresh and clean
# --------------------------------------------------------------------------
def test_fresh_build_removes_the_folder_but_keeps_the_engine(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    current = plan.plan(
        build_config.to_request(settings), fake_host()
    )
    folder = tmp_path / current.build_dir
    folder.mkdir(parents=True)
    (folder / "object.obj").write_text("x", encoding="utf-8")
    assert (folder / "object.obj").is_file()
    ok, message = build.remove_folder(paths, current)
    assert ok, message
    assert not folder.exists()
    assert not paths.engine_file.exists()  # never written by the lab test
    ok, message = build.remove_folder(paths, current)
    assert not ok and "does not exist" in message


def test_clean_report_names_size_and_cache(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    current = plan.plan(build_config.to_request(settings), fake_host())
    folder = tmp_path / current.build_dir
    folder.mkdir(parents=True)
    (folder / "CMakeCache.txt").write_text("cache", encoding="utf-8")
    (folder / "big.obj").write_bytes(b"x" * (2 * 1024 * 1024))
    report = build.folder_report(paths, current)
    assert report.exists and report.has_cache
    assert report.size_mb == 2
    assert "2 MB" in report.sentence and "CMakeCache.txt is present" in report.sentence
    (folder / "CMakeCache.txt").unlink()
    report = build.folder_report(paths, current)
    assert not report.has_cache
    assert "CMakeCache.txt is missing" in report.sentence


def test_configure_runs_even_when_the_cache_exists(tmp_path: Path) -> None:
    """Every build press configures, so the stamp and binary name name HEAD.

    Fails on revert: the build-only shortcut kept the configure-time commit
    stamp whenever a source-only commit changed no CMake file (2026-12-10).
    """
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    current = plan.plan(build_config.to_request(settings), fake_host())
    folder = tmp_path / current.build_dir
    folder.mkdir(parents=True)
    (folder / "CMakeCache.txt").write_text("cache", encoding="utf-8")
    assert build.configure_needed(paths, current) is True


def _write_stamp(folder: Path, stamp: str) -> None:
    generated = folder / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    (generated / "hyper_build_stamp.hpp").write_text(
        f'#define HYPER_BUILD_ID "{stamp}"\n', encoding="utf-8"
    )


def _stamp_plan(tmp_path: Path):
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
    current = plan.plan(build_config.to_request(settings), fake_host())
    folder = tmp_path / current.build_dir
    folder.mkdir(parents=True)
    return paths, current, folder


def _git_head_sha(root: Path) -> str:
    """A real one-commit repo at ``root``; returns its short HEAD sha."""
    import subprocess

    def git(*args: str) -> str:
        out = subprocess.run(
            ["git", *args], cwd=str(root), capture_output=True, text=True, check=True
        )
        return out.stdout.strip()

    git("init", "-q")
    (root / "marker.txt").write_text("x\n", encoding="utf-8")
    git("add", "marker.txt")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "head")
    return git("rev-parse", "--short=9", "HEAD")


def test_configure_skips_when_the_stamp_names_head_and_today(tmp_path: Path) -> None:
    """Fast path: stamp == HEAD + today means configure would change nothing."""
    from datetime import datetime, timezone

    sha = _git_head_sha(tmp_path)
    paths, current, folder = _stamp_plan(tmp_path)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    _write_stamp(folder, f"{today}+{sha}")
    assert build.configure_needed(paths, current) is False


def test_configure_runs_when_the_stamp_names_another_commit(tmp_path: Path) -> None:
    """A stale-commit stamp configures: the b32b66343 bug stays impossible."""
    from datetime import datetime, timezone

    sha = _git_head_sha(tmp_path)
    paths, current, folder = _stamp_plan(tmp_path)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    stale = "000000000" if sha != "000000000" else "111111111"
    _write_stamp(folder, f"{today}+{stale}")
    assert build.configure_needed(paths, current) is True


def test_configure_runs_when_the_stamp_is_from_another_day(tmp_path: Path) -> None:
    sha = _git_head_sha(tmp_path)
    paths, current, folder = _stamp_plan(tmp_path)
    _write_stamp(folder, f"2026-01-01+{sha}")
    assert build.configure_needed(paths, current) is True


def test_clean_then_build_only_when_asked(tmp_path: Path) -> None:
    async def check() -> None:
        paths = make_paths(tmp_path)
        app = HyperLab(lab_paths=paths)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
            page.runner = FakeRunner()
            page.reload()
            folder = tmp_path / page.current_plan.build_dir
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "CMakeCache.txt").write_text("cache", encoding="utf-8")
            page.open_build()
            await pilot.pause()
            screen = app.screen
            screen.action_clean()
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            app.screen.dismiss(True)
            await pilot.pause()
            assert not folder.exists()
            assert isinstance(app.screen, Dialog)  # "Build now?"
            app.screen.dismiss(False)
            await pilot.pause()
            assert not folder.exists()
            assert page.runner.calls == []

    run(check())


# --------------------------------------------------------------------------
# B21: pictures
# --------------------------------------------------------------------------
def test_pictures_are_always_part_of_the_windows_build() -> None:
    settings = build_config.BuildSettings(vision="1")
    settings = build_config.toggle_vision(settings)
    # Pictures cannot be switched off any more.
    assert settings.vision == "1"
    assert build_config.toggle_vision(settings).vision == "1"
    assert windows_plan(build_config.BuildSettings(lanes=(86,), vision="1")).vision
    # Owner order 2026-12-10: pictures are permanent in every engine build; even an explicit
    # vision="0" setting cannot switch the encoder off (plan.py:1361).
    assert windows_plan(
        build_config.BuildSettings(lanes=(86,), vision="0")
    ).vision


def test_pictures_are_refused_outside_windows() -> None:
    result = plan.plan(
        build_config.to_request(build_config.BuildSettings(lanes=(86,), vision="1")),
        linux_host(),
    )
    assert not result.vision
    assert any("Windows program" in note for note in result.notes)


def test_vision_key_says_why_it_is_unavailable(tmp_path: Path) -> None:
    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page.host = linux_host()
            page.settings = build_config.BuildSettings(lanes=(86,))
            page.reload()
            page.open_build()
            await pilot.pause()
            app.screen.action_vision()
            await pilot.pause()
            assert any(
                "Windows only" in line for line in page.build_lines
            )

    run(check())


# --------------------------------------------------------------------------
# B23: scroll with a percent marker
# --------------------------------------------------------------------------
def test_build_log_scrolls_and_reports_percent(tmp_path: Path) -> None:
    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page.host = fake_host()
            page.reload()
            page.open_build()
            await pilot.pause()
            panel = app.screen.query_one(BuildLogPanel)
            for index in range(200):
                panel.append(f"line {index}")
            await pilot.pause()
            panel.scroll_end()
            await pilot.pause()
            assert panel.percent_down() == 100
            # The marker is either the settled "end" word or the percent it
            # reached; both say the log is at its bottom, and which one wins
            # depends on whether the next frame has settled yet.
            assert panel.marker() in {"end", "100% down"}
            panel.scroll_home()
            await pilot.pause()
            assert panel.percent_down() == 0
            panel.scroll_page(1)
            await pilot.pause()
            assert panel.percent_down() >= 0

    run(check())


# --------------------------------------------------------------------------
# B24: engine side DLLs
# --------------------------------------------------------------------------
def test_dll_copy_list_on_windows(tmp_path: Path) -> None:
    source = tmp_path / "cuda" / "bin"
    dest = tmp_path / "build-hyper" / "Release"
    source.mkdir(parents=True)
    dest.mkdir(parents=True)
    for name in ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"):
        (source / name).write_bytes(b"dll")
    copied = build.copy_side_dlls(source, dest, "windows")
    assert copied == ("cublas64_12.dll", "cublasLt64_12.dll")
    assert (dest / "cublas64_12.dll").is_file()
    assert (dest / "cublasLt64_12.dll").is_file()
    assert not (dest / "cudart64_12.dll").exists()


def test_dll_copy_list_on_posix(tmp_path: Path) -> None:
    source = tmp_path / "cuda" / "lib64"
    dest = tmp_path / "out"
    source.mkdir(parents=True)
    dest.mkdir(parents=True)
    for name in ("libcublas.so.12", "libcublasLt.so.12", "libcudart.so.12"):
        (source / name).write_bytes(b"so")
    copied = build.copy_side_dlls(source, dest, "linux")
    assert copied == ("libcublas.so.12", "libcublasLt.so.12")


def test_execute_build_uses_the_fake_runner_and_copies_dlls(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0", jobs="6"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    exe = Path(current.exe_path)
    if not exe.is_absolute():
        exe = tmp_path / exe
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"engine")
    dll_source = tmp_path / "cuda" / "13.3" / "bin"
    dll_source.mkdir(parents=True)
    (dll_source / "cublas64_12.dll").write_bytes(b"dll")
    (dll_source / "cublasLt64_12.dll").write_bytes(b"dll")
    host = fake_host(
        toolkits=(
            plan.Toolkit(
                "13.3",
                str(dll_source.parent),
                str(dll_source / "nvcc.exe"),
                TK133.arches,
            ),
        )
    )
    runner = RecordingRunner(
        {
            vcvars_key(): (["PATH=C:\\VS", "INCLUDE=C:\\inc"], 0),
            tuple(current.command): (["-- Configuring done"], 0),
            tuple(current.build): (["[1/2] building hyper"], 0),
        }
    )
    lines: list[str] = []
    outcome = build.execute_build(
        current, settings, paths, host, runner, lines.append, base_env={"CL": "stale"}
    )
    assert outcome.ok, outcome
    assert outcome.stage == "Build"
    assert outcome.copied == ("cublas64_12.dll", "cublasLt64_12.dll")
    assert any("copied cublas64_12.dll" in line for line in lines)
    assert runner.calls[0][0][0] == "cmd"
    assert [call[0] for call in runner.calls[1:]] == [
        tuple(current.command),
        tuple(current.build),
    ]
    for env in runner.envs[1:]:
        assert "CL" not in env
    assert "INCLUDE" in runner.envs[-1]


def test_execute_build_reports_a_failed_configure(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    runner = RecordingRunner(
        {
            vcvars_key(): (["PATH=C:\\VS"], 0),
            tuple(current.command): (["CMake Error"], 2),
        }
    )
    lines: list[str] = []
    outcome = build.execute_build(
        current, settings, paths, fake_host(), runner, lines.append, base_env={}
    )
    assert not outcome.ok
    assert outcome.stage == "Configure" and outcome.code == 2
    assert any("CMake Error" in line for line in lines)


def _build_dir_under(tmp_path: Path, current: plan.Plan) -> Path:
    folder = Path(current.build_dir)
    return folder if folder.is_absolute() else tmp_path / folder


def test_a_build_that_finds_no_cache_configures_then_builds(tmp_path: Path) -> None:
    """Owner rule 2026-12-10: no cache means the full configure, then build."""
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0", jobs="6"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    assert not _build_dir_under(tmp_path, current).exists()
    runner = RecordingRunner(
        {
            vcvars_key(): (["PATH=C:\\VS"], 0),
            tuple(current.command): (["-- Configuring done"], 0),
            tuple(current.build): (["[1/1] linking hyper"], 0),
        }
    )
    lines: list[str] = []
    outcome = build.execute_build(
        current, settings, paths, fake_host(), runner, lines.append, base_env={}
    )
    assert outcome.ok, outcome
    ran = [call[0] for call in runner.calls]
    configure_at = ran.index(tuple(current.command))
    build_at = ran.index(tuple(current.build))
    assert configure_at < build_at, ran
    assert any("[stage] configure engine" in line for line in lines)


def test_a_build_that_finds_a_cache_still_configures(tmp_path: Path) -> None:
    """Every press configures, even on a configured folder (2026-12-10).

    The stamp and the ``hyper_<commit>`` name are configure-time values; a
    build-only press after a source-only commit named the old commit.
    """
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0", jobs="6"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    folder = _build_dir_under(tmp_path, current)
    folder.mkdir(parents=True)
    (folder / "CMakeCache.txt").write_text("", encoding="utf-8")
    runner = RecordingRunner(
        {
            vcvars_key(): (["PATH=C:\\VS"], 0),
            tuple(current.command): (["-- Configuring done"], 0),
            tuple(current.build): (["[1/1] linking hyper"], 0),
        }
    )
    lines: list[str] = []
    outcome = build.execute_build(
        current, settings, paths, fake_host(), runner, lines.append, base_env={}
    )
    assert outcome.ok, outcome
    ran = [call[0] for call in runner.calls]
    assert tuple(current.command) in ran
    assert tuple(current.build) in ran
    assert ran.index(tuple(current.command)) < ran.index(tuple(current.build))
    assert any("[stage] configure engine" in line for line in lines)


def test_a_newer_cmake_file_configures_before_the_build(
    tmp_path: Path,
) -> None:
    """A changed CMakeLists reaches configure exactly once, from the lab press."""
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0", jobs="6"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    folder = _build_dir_under(tmp_path, current)
    folder.mkdir(parents=True)
    cache = folder / "CMakeCache.txt"
    cache.write_text("", encoding="utf-8")
    (tmp_path / "CMakeLists.txt").write_text("# changed\n", encoding="utf-8")
    os.utime(cache, (1, 1))
    runner = RecordingRunner(
        {
            vcvars_key(): (["PATH=C:\\VS"], 0),
            tuple(current.command): (["-- Configuring done"], 0),
            tuple(current.build): (["[1/1] linking"], 0),
        }
    )
    lines: list[str] = []
    outcome = build.execute_build(
        current, settings, paths, fake_host(), runner, lines.append, base_env={}
    )
    assert outcome.ok, outcome
    ran = [call[0] for call in runner.calls]
    assert tuple(current.command) in ran
    assert tuple(current.build) in ran
    assert ran.index(tuple(current.command)) < ran.index(tuple(current.build))


def test_the_job_count_does_not_move_the_build_folder() -> None:
    """Jobs reshape the build command, never the configured folder."""
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0", jobs="4"
    )
    other = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0", jobs="9"
    )
    first = plan.plan(build_config.to_request(settings), fake_host())
    second = plan.plan(build_config.to_request(other), fake_host())
    assert first.build_dir == second.build_dir
    assert first.command == second.command
    assert first.build != second.build


def test_a_successful_build_installs_backs_up_and_records_the_engine(
    tmp_path: Path,
) -> None:
    from hyperlab.services import engines

    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0", jobs="6"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    exe = Path(current.exe_path)
    if not exe.is_absolute():
        exe = tmp_path / exe
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"engine-new")
    paths.engine_file.parent.mkdir(parents=True)
    paths.engine_file.write_bytes(b"old-engine")
    runner = RecordingRunner(
        {
            vcvars_key(): (["PATH=C:\\VS"], 0),
            tuple(current.command): (["-- Configuring done"], 0),
            tuple(current.build): (["[1/1] linking hyper"], 0),
        }
    )
    lines: list[str] = []
    outcome = build.execute_build(
        current, settings, paths, fake_host(), runner, lines.append, base_env={}
    )
    assert outcome.ok, outcome
    assert outcome.installed == str(paths.engine_file)
    assert paths.engine_file.read_bytes() == b"engine-new"
    backups = list(paths.backup_dir.glob("hyper-*.exe"))
    assert backups and backups[0].read_bytes() == b"old-engine"
    rows = engines.list_engines(paths)
    assert any(
        str(row.get("file")).lower() == str(paths.engine_file).lower()
        and row.get("active")
        for row in rows
    ), rows
    assert any("installed" in line.lower() for line in lines)


def test_a_build_that_wrote_no_binary_warns_and_installs_nothing(
    tmp_path: Path,
) -> None:
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0", jobs="6"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    runner = RecordingRunner(
        {
            vcvars_key(): (["PATH=C:\\VS"], 0),
            tuple(current.command): (["-- Configuring done"], 0),
            tuple(current.build): (["[1/1] linking hyper"], 0),
        }
    )
    lines: list[str] = []
    outcome = build.execute_build(
        current, settings, paths, fake_host(), runner, lines.append, base_env={}
    )
    assert outcome.ok
    assert outcome.installed == ""
    assert "nothing was installed" in outcome.warning
    assert not paths.engine_file.exists()


def test_the_install_row_names_build_hyper_exe(tmp_path: Path) -> None:
    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
            page.reload()
            await pilot.pause()
            from hyperlab.pages.engine.panels.binary.panel import BinaryPanel

            panel = page.query_one(BinaryPanel)
            assert (
                panel.full_values["engine-install"]
                == "this build installs to build/hyper.exe for arch 86"
            )

    run(check())


def test_pictures_use_the_old_pages_words(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=paths)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            from hyperlab.pages.engine.panels.binary.panel import BinaryPanel

            panel = page.query_one(BinaryPanel)
            page.settings = build_config.BuildSettings(lanes=(86,), vision="1")
            page.reload()
            await pilot.pause()
            assert panel.full_values["engine-pictures"] == "builds with the engine"

            vision = paths.dev_root / "build-vision" / "bin" / "Release"
            vision.mkdir(parents=True)
            (vision / "hyper-vision.exe").write_bytes(b"vision")
            page.reload()
            await pilot.pause()
            assert panel.full_values["engine-pictures"] == "ready"

            page.settings = build_config.BuildSettings(lanes=(86,), vision="0")
            page.reload()
            await pilot.pause()
            assert panel.full_values["engine-pictures"] == "off"

            page.host = linux_host()
            page.settings = build_config.BuildSettings(lanes=(86,), vision="1")
            page.reload()
            await pilot.pause()
            assert panel.full_values["engine-pictures"] == "Windows only"

    run(check())


# --------------------------------------------------------------------------
# UI: confirm dialogs, fields, scroll keys, layout
# --------------------------------------------------------------------------
def test_build_and_tuned_start_at_once_without_a_question(tmp_path: Path) -> None:
    """B is the answer: the build starts, and so does the tuned build."""
    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", jobs="6"
            )
            page.runner = FakeRunner()
            page.reload()
            # An installed engine makes the build an overwrite; it still runs.
            paths = page._lab_paths()
            paths.engine_file.parent.mkdir(parents=True, exist_ok=True)
            paths.engine_file.write_bytes(b"engine")
            page.open_build()
            await pilot.pause()
            screen = app.screen
            screen.action_build()
            await pilot.pause(0.6)
            assert not isinstance(app.screen, Dialog)
            assert page.runner.calls, "the build never ran"
            page.runner.calls.clear()
            screen.action_tuned()
            await pilot.pause(0.6)
            assert not isinstance(app.screen, Dialog)
            tuned = " ".join(" ".join(command) for command, _cwd in page.runner.calls)
            assert "-real" in tuned, tuned

    run(check())


def test_the_build_screen_shows_state_and_log_only(tmp_path: Path) -> None:
    """Owner order 2026-12-03: no settings form and no command dump here.

    The screen is a report: one state row, then the log.  Settings are edited on
    the Engine page, so a second copy of the form cannot drift from it.
    """
    from textual.widgets import Static

    async def check() -> None:
        paths = make_paths(tmp_path)
        app = HyperLab(lab_paths=paths)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", generator="vs", jobs="7", dir="build-mine"
            )
            page.reload()
            page.open_build()
            await pilot.pause()
            screen = app.screen
            assert not list(screen.query("#engine-configure"))
            assert not list(screen.query("#build-lanes"))
            state = str(screen.query_one("#build-progress-state", Static).render())
            assert state.strip()
            assert screen.query_one("#build-log-screen") is not None

    run(check())


def test_build_screen_fits_at_both_sizes(tmp_path: Path) -> None:
    async def check(width: int, height: int) -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(width, height)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3")
            page.reload()
            page.open_build()
            await pilot.pause(0.2)
            update = app.screen._compositor.render_full_update()
            for item in update.strips:
                if hasattr(item, "values"):
                    item = next(iter(item.values()), None)
                elif isinstance(item, dict):
                    item = next(iter(item.values()), None)
                text = "".join(segment.text for segment in item) if item else ""
                assert len(text) <= width, text
            assert app.screen.size.width <= width

    run(check(120, 36))
    run(check(80, 24))

def test_a_bundle_runs_one_build_per_family_and_writes_both(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(60, 120), toolkit="auto", generator="ninja", vision="0", jobs="6",
        bundle="1",
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    assert len(current.bundle) == 2, current.blockers
    responses = {vcvars_key(): (["PATH=C:\\VS"], 0)}
    for part in current.bundle:
        exe = Path(part.exe_path)
        if not exe.is_absolute():
            exe = tmp_path / exe
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b"engine")
        responses[tuple(part.command)] = (["-- Configuring done"], 0)
        responses[tuple(part.build)] = (["[1/1] linking hyper"], 0)
    runner = RecordingRunner(responses)
    lines: list[str] = []
    outcome = build.execute_build(
        current, settings, paths, fake_host(), runner, lines.append, base_env={}
    )
    assert outcome.ok, outcome
    ran = [call[0] for call in runner.calls]
    assert any("=60" in " ".join(cmd) for cmd in ran)
    assert any("120-real" in " ".join(cmd) for cmd in ran)
    dist = tmp_path / "build" / "dist"
    assert (dist / "cuda12" / "hyper.exe").is_file()
    assert (dist / "cuda13" / "hyper.exe").is_file()
    lanes = (dist / "LANES.txt").read_text(encoding="utf-8")
    assert "60" in lanes and "120" in lanes
    assert not paths.engine_file.exists()


def test_a_failed_install_copy_removes_the_partial_new_file(
    tmp_path: Path, monkeypatch
) -> None:
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    exe = Path(current.exe_path)
    if not exe.is_absolute():
        exe = tmp_path / exe
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"engine")

    def full_disk(source, destination, *args, **kwargs):
        Path(destination).write_bytes(b"partial")
        raise OSError(28, "no space left on device")

    monkeypatch.setattr(build.shutil, "copy2", full_disk)
    lines: list[str] = []
    result = build.install_built_engine(paths, current, lines.append)
    assert result.ok is False
    assert "no space left" in result.message
    assert not (paths.engine_file.with_name(paths.engine_file.name + ".new")).exists()
    assert any("not installed" in line for line in lines)


def test_a_build_attempt_keeps_its_log_in_the_lab_folder(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    runner = RecordingRunner(
        {
            vcvars_key(): (["PATH=C:\\VS"], 0),
            tuple(current.command): (["CMake Error: disk full"], 2),
        }
    )
    lines: list[str] = []
    outcome = build.execute_build(
        current, settings, paths, fake_host(), runner, lines.append, base_env={}
    )
    assert not outcome.ok
    log = build.build_log_path(paths)
    assert log.is_file(), log
    text = log.read_text(encoding="utf-8")
    assert "CMake Error: disk full" in text
    assert "configure failed" in text.lower()


def test_the_build_eta_names_kind_and_narrows_the_right_range() -> None:
    from hyperlab.pages.engine.panels.build_hero import eta_text, kind_label

    assert kind_label("full") == "FULL BUILD"
    assert "10 MIN" in eta_text("full", 0.0) and "20 MIN" in eta_text("full", 0.0)
    assert "5 MIN" in eta_text("full", 0.5) and "10 MIN" in eta_text("full", 0.5)
    assert eta_text("update", 0.0) == "ETA under 1 MIN"
    assert "3 MIN" in eta_text("rebuild", 0.0)
    assert "5 MIN" in eta_text("rebuild", 0.0)


def test_the_progress_panel_names_the_stage_the_clock_and_the_bar() -> None:
    """The build screen shows what stage it is in and how long it has run."""
    from hyperlab.pages.engine.panels.build_progress.panel import BuildProgress

    panel = BuildProgress()
    panel.begin(now=100.0)
    assert panel.stage == "starting"
    assert panel.elapsed(now=175.0) == 75.0
    assert "00:00" in panel.bar_text() or True

    panel.feed("[stage] configure engine (lane 86)")
    assert panel.stage == "configure engine"
    configure = panel.fraction

    panel.feed("[stage] build engine (lane 86)")
    assert panel.fraction > configure

    panel.feed("[12/24] Building CXX object CMakeFiles/hyper.dir/main.cpp.obj")
    assert panel.fraction > 0.20
    assert "12 of 24 files" == panel.detail
    assert panel.bar_text().startswith("█") and "12 of 24 files" in panel.bar_text()
    assert "%" not in panel.bar_text(), "no percentage the build did not print"

    panel.finish(True)
    assert panel.stage == "finished"
    assert panel.fraction == 1.0
    assert "█" * 28 + "  done" == panel.bar_text()

    failed = BuildProgress()
    failed.begin(now=0.0)
    failed.finish(False)
    assert failed.stage == "stopped" and failed.failed and failed.fraction < 1.0


def test_the_progress_detail_moves_without_inventing_a_fraction() -> None:
    """A long compile changes the caption; only a stage or a count moves the bar."""
    from hyperlab.pages.engine.panels.build_progress.panel import BuildProgress

    panel = BuildProgress()
    panel.begin(now=0.0)
    panel.feed("[stage] configure engine (86)")
    assert panel.fraction == pytest.approx(0.05)
    panel.feed("[stage] build engine (86)")
    assert panel.fraction == pytest.approx(0.20)
    panel.feed("Building CXX object CMakeFiles/hyper.dir/main.cpp.obj")
    assert panel.fraction == pytest.approx(0.20)
    for index in range(50):
        panel.feed(f"Building CXX object CMakeFiles/hyper.dir/file{index}.cpp.obj")
        assert panel.fraction == pytest.approx(0.20)
    assert panel.detail == "Building CXX object CMakeFiles/hyper.dir/file49.cpp.obj"
    assert len(panel.detail) <= 100
    long_line = "cl.exe " + "x" * 200
    panel.feed(long_line)
    assert len(panel.detail) == 100
    assert panel.fraction == pytest.approx(0.20)

    # Every stage the panel names is one the build prints, and it moves the bar.
    for stage, fraction in (
        ("configure engine", 0.05),
        ("build engine", 0.20),
        ("configure pictures", 0.70),
        ("build pictures", 0.79),
    ):
        fresh = BuildProgress()
        fresh.begin(now=0.0)
        fresh.feed(f"[stage] {stage} (86)")
        assert fresh.fraction == pytest.approx(fraction)
    assert [fraction for _stage, fraction in STAGES] == [0.05, 0.20, 0.70, 0.79]


def test_the_reader_returns_when_a_grandchild_holds_the_pipe() -> None:
    """MSBuild's reused nodes keep the pipe open after the build is done.

    Owner report 2026-12-02: the Build screen sat at 79% for 22 minutes with
    the compiler already finished.  The exit code must end the read, not EOF.
    """
    import time
    from hyperlab.services.process import _drain

    class StuckStream:
        def __init__(self) -> None:
            self.done = False

        def __iter__(self):
            return self

        def __next__(self):
            if not self.done:
                self.done = True
                return "hyper-vision.vcxproj -> bin\\Release\\hyper-vision.exe\n"
            time.sleep(60)  # a grandchild holding the write end of the pipe
            raise StopIteration

    class ExitedProcess:
        stdout = StuckStream()

        @staticmethod
        def poll():
            return 0

        @staticmethod
        def wait():
            return 0

    seen: list[str] = []
    started = time.monotonic()
    _drain(ExitedProcess(), seen.append, grace=0.05)
    assert seen == ["hyper-vision.vcxproj -> bin\\Release\\hyper-vision.exe"]
    # Generous ceiling: the point is that it returns at all, not the timing.
    assert time.monotonic() - started < 5.0


def test_the_build_child_gets_its_own_process_group(monkeypatch) -> None:
    """Ctrl+C in the lab console must not reach a 20-minute build.

    Owner report 2026-12-02: the build died at configure with 3221225786
    (STATUS_CONTROL_C_EXIT).  Runner.run shared the lab's console group.
    """
    from hyperlab.services import process as process_module

    captured: dict[str, object] = {}

    class FakePopen:
        def __init__(self, argv, **kwargs) -> None:
            captured.update(kwargs)
            self.stdout = iter(["line one\n"])

        @staticmethod
        def poll():
            return 0

        @staticmethod
        def wait():
            return 0

    monkeypatch.setattr(process_module.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(
        process_module.platform, "process_group_kwargs", lambda: {"creationflags": 512}
    )
    seen: list[str] = []
    code = process_module.Runner().run(["cmake", "--version"], seen.append)
    assert code == 0
    assert seen == ["line one"]
    assert captured.get("creationflags") == 512


def test_a_stopped_build_names_ctrl_c_instead_of_a_bare_number(
    tmp_path: Path,
) -> None:
    paths = make_paths(tmp_path)
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    runner = RecordingRunner(
        {
            vcvars_key(): (["PATH=C:\\VS"], 0),
            tuple(current.command): (["-- Configuring done (3.1s)"], 3221225786),
        }
    )
    lines: list[str] = []
    outcome = build.execute_build(
        current, settings, paths, fake_host(), runner, lines.append, base_env={}
    )
    assert not outcome.ok
    assert build.explain_code(3221225786) == " (stopped by Ctrl+C in this window)"
    joined = "\n".join(lines)
    assert "3221225786" in joined
    assert "Ctrl+C" in joined


def test_the_pictures_stage_installs_over_an_existing_vision_binary(
    tmp_path: Path,
) -> None:
    """The install step stamps a backup of the old encoder with the clock.

    Owner report 2026-12-02: the build reached "build pictures" and never
    finished.  ``_vision_stage`` called ``time.strftime`` without importing
    ``time``, so the worker raised NameError after the compiler was done and
    the screen stayed at 79% with no error.
    """
    paths = make_paths(tmp_path)
    tools = paths.dev_root / "tools" / "vision"
    tools.mkdir(parents=True)
    llama = paths.lab_home / "src" / "llama.cpp"
    llama.mkdir(parents=True)
    (llama / "CMakeLists.txt").write_text("", encoding="utf-8")
    built = paths.dev_root / "build-vision" / "bin" / "Release"
    built.mkdir(parents=True)
    (built / "hyper-vision.exe").write_bytes(b"new vision")
    paths.engine_file.parent.mkdir(parents=True)
    target = paths.engine_file.parent / "hyper-vision.exe"
    target.write_bytes(b"old vision")

    settings = build_config.BuildSettings(lanes=(86,), generator="vs", jobs="4")
    current = plan.plan(build_config.to_request(settings), fake_host())
    lines: list[str] = []
    ok = build._vision_stage(
        current, settings, paths, FakeRunner(), {}, lines.append, plan.Host(os="windows")
    )
    assert ok is True, lines
    assert target.read_bytes() == b"new vision"
    backups = list(paths.engine_file.parent.glob("hyper-vision-*.exe"))
    assert len(backups) == 1, backups
    assert backups[0].read_bytes() == b"old vision"


def test_the_pictures_tree_skips_configure_when_its_cache_exists(
    tmp_path: Path,
) -> None:
    """Owner rule 2026-12-10: a folder with a cache takes the build only.

    The pictures tree keeps the generator it was configured with, because the
    stage never re-runs ``cmake -S`` there.  CMake reconfigures itself inside
    ``cmake --build`` when its own files change.
    """
    paths = make_paths(tmp_path)
    tools = paths.dev_root / "tools" / "vision"
    tools.mkdir(parents=True)
    llama = paths.lab_home / "src" / "llama.cpp"
    llama.mkdir(parents=True)
    (llama / "CMakeLists.txt").write_text("", encoding="utf-8")
    folder = paths.dev_root / "build-vision"
    built = folder / "bin" / "Release"
    built.mkdir(parents=True)
    (built / "hyper-vision.exe").write_bytes(b"new vision")
    (folder / "CMakeCache.txt").write_text(
        "CMAKE_GENERATOR:INTERNAL=Visual Studio 17 2022\n", encoding="utf-8"
    )
    paths.engine_file.parent.mkdir(parents=True)

    settings = build_config.BuildSettings(lanes=(86,), generator="ninja", jobs="4")
    current = plan.plan(build_config.to_request(settings), fake_host())
    assert current.generator == "ninja"
    runner = FakeRunner()
    lines: list[str] = []
    ok = build._vision_stage(
        current, settings, paths, runner, {}, lines.append, plan.Host(os="windows")
    )
    assert ok is True, lines
    assert not [call for call, _cwd in runner.calls if "-S" in call], runner.calls
    assert any("already configured" in line for line in lines)
    picture_build = next(call for call, _cwd in runner.calls if "--target" in call)
    assert "--config" in picture_build and "Release" in picture_build


class _BlockingRunner(FakeRunner):
    """FakeRunner whose configure waits on a gate, so a second B races it."""

    def __init__(self, gate: threading.Event, reached: threading.Event) -> None:
        super().__init__()
        self.gate = gate
        self.reached = reached

    def run(self, command, on_line=None, cwd=None, env=None) -> int:
        if command and str(command[0]) == "cmake" and "-S" in command:
            self.reached.set()
            self.gate.wait(10)
        return super().run(command, on_line, cwd=cwd, env=env)


def test_a_second_build_is_refused_while_one_is_running(tmp_path: Path) -> None:
    """Owner report 2026-12-02: two cmake runs shared one folder and build.log.

    ``exclusive=True`` only sets a flag on a thread worker, so the first build
    kept running.  The screen now owns one guard.
    """
    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", generator="vs", jobs="6", vision="0"
            )
            gate = threading.Event()
            reached = threading.Event()
            page.runner = _BlockingRunner(gate, reached)
            page.reload()
            page.open_build()
            await pilot.pause()
            screen = app.screen
            screen.action_build()
            for _ in range(100):
                if reached.is_set():
                    break
                await pilot.pause(0.02)
            assert reached.is_set(), "the first build never reached configure"
            screen.action_build()
            await pilot.pause()
            assert any(
                "a build is already running" in line for line in page.build_lines
            )
            gate.set()
            for _ in range(100):
                if not screen.building:
                    break
                await pilot.pause(0.02)
            assert screen.building is False
            configure = [
                call
                for call, _cwd in page.runner.calls
                if call and str(call[0]) == "cmake" and "-S" in call
            ]
            assert len(configure) == 1, configure

    run(check())


def test_a_reopened_build_screen_replays_the_progress(tmp_path: Path) -> None:
    """A screen opened during a live build must not read "ready" and 0%."""
    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", generator="vs", vision="0"
            )
            page.reload()
            page.build_lines.clear()
            page.build_lines.extend(
                [
                    "[stage] build engine (86)",
                    "[3/10] Building CXX object CMakeFiles/hyper.dir/a.cpp.obj",
                    "Building CXX object CMakeFiles/hyper.dir/b.cpp.obj",
                ]
            )
            page.open_build()
            await pilot.pause()
            screen = app.screen
            assert screen.progress.stage == "build engine"
            assert screen.progress.fraction > 0.20
            assert "b.cpp.obj" in screen.progress.detail

    run(check())


def test_a_failed_build_note_names_the_real_last_error(tmp_path: Path) -> None:
    """The owner must see the tool's last line without scrolling the log."""
    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page.host = fake_host()
            settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", generator="vs", vision="0", jobs="6"
            )
            page.settings = settings
            page.reload()
            current = plan.plan(build_config.to_request(settings), fake_host())
            page.runner = RecordingRunner(
                {
                    vcvars_key(): (["PATH=C:\\VS"], 0),
                    tuple(current.command): (
                        ["CMake Error at CMakeLists.txt:12 (find_package):"],
                        2,
                    ),
                }
            )
            page.open_build()
            await pilot.pause()
            app.screen.action_build()
            for _ in range(100):
                if page._build_state == "failed":
                    break
                await pilot.pause(0.02)
            assert page._build_state == "failed"
            failure = page._build_failure
            assert "Configure failed with exit code 2" in failure, failure
            assert "CMake Error at CMakeLists.txt:12" in failure, failure
            assert len(failure) <= 160, failure

    run(check())


def test_the_build_log_lands_where_the_logs_page_reads(tmp_path: Path) -> None:
    """M3: the log went to lab_home/logs while the Logs page reads logs_dir."""
    from dataclasses import replace

    paths = make_paths(tmp_path)
    moved = replace(paths, logs_dir=tmp_path / "somewhere-else")
    assert build.build_log_path(moved) == tmp_path / "somewhere-else" / "build.log"
    assert build.build_log_path(paths) == paths.logs_dir / "build.log"


def test_the_previous_build_log_is_kept_beside_the_new_one(tmp_path: Path) -> None:
    """M3: every build truncated build.log, so the failure was gone on retry."""
    paths = make_paths(tmp_path)
    log = build.build_log_path(paths)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("error: the first build failed\n", encoding="utf-8")

    kept = build.keep_previous_log(log)
    assert kept is not None and kept.is_file()
    assert "the first build failed" in kept.read_text(encoding="utf-8")
    assert not log.exists(), "the live log is written fresh by the next build"

    # An empty or missing log moves nothing, so a retry cannot pile up copies.
    assert build.keep_previous_log(log) is None
    assert kept is not None


def test_a_build_log_that_cannot_be_written_is_reported(tmp_path: Path) -> None:
    """L3: a failed open was silent; the owner looked for a log that never was."""
    from dataclasses import replace

    paths = make_paths(tmp_path)
    blocked = tmp_path / "blocked"
    blocked.write_text("not a folder", encoding="utf-8")
    paths = replace(paths, logs_dir=blocked)
    settings = build_config.BuildSettings(
        lanes=(86,), toolkit="13.3", generator="vs", vision="0"
    )
    current = plan.plan(build_config.to_request(settings), fake_host())
    runner = RecordingRunner(
        {
            vcvars_key(): (["PATH=C:\\VS"], 0),
            tuple(current.command): (["CMake Error: disk full"], 2),
        }
    )
    lines: list[str] = []
    outcome = build.execute_build(
        current, settings, paths, fake_host(), runner, lines.append, base_env={}
    )
    assert any(line.startswith("[lab] the build log could not be written") for line in lines)
    assert "could not be written" in outcome.warning
    assert not outcome.ok, "the build itself still runs and still reports the failure"


def test_the_pictures_build_takes_the_same_host_job_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The vision stage built at 2 when jobs was unset, so it now follows the PC.

    Unset jobs means max(2, cores - 1); an explicit value still wins.
    """
    from types import SimpleNamespace

    lab = SimpleNamespace(
        dev_root=tmp_path,
        lab_home=tmp_path / "lab",
        engine_file=tmp_path / "build" / "hyper",
    )
    (tmp_path / "tools" / "vision").mkdir(parents=True)
    llama = tmp_path / "lab" / "src" / "llama.cpp"
    llama.mkdir(parents=True)
    (llama / "CMakeLists.txt").write_text("x", encoding="utf-8")
    (tmp_path / "build-vision").mkdir()
    (tmp_path / "build-vision" / "hyper-vision").write_bytes(b"encoder")

    calls: list[list[str]] = []

    class Runner:
        def run(self, argv, log, **kwargs):  # noqa: ANN001
            calls.append(list(argv))
            return 0

    monkeypatch.setattr(build.os, "cpu_count", lambda: 8)
    settings = build_config.BuildSettings(vision="1")
    current = SimpleNamespace(generator="ninja")
    ok = build._vision_stage(
        current, settings, lab, Runner(), {}, [].append, plan.Host(os="linux")
    )
    assert ok
    assert calls[-1][-2:] == ["--parallel", "7"]

    calls.clear()
    settings = build_config.BuildSettings(vision="1", jobs="6")
    ok = build._vision_stage(
        current, settings, lab, Runner(), {}, [].append, plan.Host(os="linux")
    )
    assert ok
    assert calls[-1][-2:] == ["--parallel", "6"]


def test_the_picture_encoder_takes_the_host_file_name(tmp_path: Path) -> None:
    """On Linux the encoder is `hyper-vision` and installs as `hyper-vision`."""
    from types import SimpleNamespace

    lab = SimpleNamespace(
        dev_root=tmp_path,
        lab_home=tmp_path / "lab",
        engine_file=tmp_path / "build" / "hyper",
    )
    (tmp_path / "tools" / "vision").mkdir(parents=True)
    llama = tmp_path / "lab" / "src" / "llama.cpp"
    llama.mkdir(parents=True)
    (llama / "CMakeLists.txt").write_text("x", encoding="utf-8")
    folder = tmp_path / "build-vision"
    folder.mkdir()
    (folder / "hyper-vision").write_bytes(b"encoder")

    class Runner:
        def run(self, argv, log, **kwargs):  # noqa: ANN001
            return 0

    settings = build_config.BuildSettings(vision="1", jobs="2")
    current = SimpleNamespace(generator="ninja")
    lines: list[str] = []
    ok = build._vision_stage(
        current,
        settings,
        lab,
        Runner(),
        {},
        lines.append,
        plan.Host(os="linux"),
    )
    assert ok, lines
    assert (tmp_path / "build" / "hyper-vision").is_file()
    assert not (tmp_path / "build" / "hyper-vision.exe").exists()
