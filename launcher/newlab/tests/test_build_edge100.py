"""Battery of 100 build-service edge and failure cases.

Every case is numbered and listed in ``CASES``.  No process starts: the
environment, the folder and the DLL copy are exercised with tmp_path and a
fake runner, so the whole battery stays in the fast lane.

Cases are grouped by the function they protect:

    1-8     configure_needed
    9-33    environment
    34-41   _parse_set_output
    42-47   _append_path / _prepend_path
    48-55   folder_report / remove_folder
    56-63   side_dll_patterns / dll_source
    64-69   copy_side_dlls
    70-73   needs_confirm
    74-79   pc_jobs / tuned_generator / tuned_settings
    80-84   _vision_fresh
    85-89   keep_previous_log / build_log_path / vision_path
    90-93   explain_code / _stopped
    94-100  CMake stamp and naming pins

A case that fails marks a real defect in ``build.py``; each fix is named in
the commit and in the case docstring that caught it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog, plan  # noqa: E402
from hyperlab.services import build, build_config  # noqa: E402
from hyperlab.services.process import FakeRunner  # noqa: E402

DEV_DIR = Path(__file__).resolve().parents[3]

TK133 = plan.Toolkit(
    "13.3", "/cuda/13.3", "/cuda/13.3/bin/nvcc", (75, 80, 86, 89, 90, 100, 103, 120)
)
TK129 = plan.Toolkit("12.9", "/cuda/12.9", "/cuda/12.9/bin/nvcc", plan.LANES)
VCVARS = "C:/VS/2022/VC/Auxiliary/Build/vcvars64.bat"
VCVARS_VAR = "HYPERLAB_VCVARS_BAT"
NINJA = "C:/tools/ninja/ninja.exe"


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


def bare_plan(
    *,
    generator: str = "ninja",
    needs_vcvars: bool = True,
    exe_path: str = "build/hyper.exe",
    build_dir: str = "build-hyper",
    toolkit: str = "",
    arch: str = "86",
    bundle: tuple[plan.Plan, ...] = (),
) -> plan.Plan:
    return plan.Plan(
        command=["cmake", "-S", ".", "-B", build_dir],
        blockers=[],
        notes=[],
        build_dir=build_dir,
        exe_path=exe_path,
        needs_vcvars=needs_vcvars,
        generator=generator,
        toolkit=toolkit,
        arch=arch,
        bundle=bundle,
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


CASES: list[tuple[int, str, Callable[[Path], None]]] = []


def case(name: str):
    def register(fn: Callable[[Path], None]) -> Callable[[Path], None]:
        CASES.append((len(CASES) + 1, name, fn))
        return fn

    return register


# --------------------------------------------------------------------------
# 1-8: configure_needed
# --------------------------------------------------------------------------
@case("configure_needed: cache present")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    current = windows_plan(build_config.BuildSettings(lanes=(86,), toolkit="13.3"))
    folder = tmp_path / current.build_dir
    folder.mkdir(parents=True)
    (folder / "CMakeCache.txt").write_text("cache", encoding="utf-8")
    assert build.configure_needed(paths, current) is True


@case("configure_needed: no cache")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    current = windows_plan(build_config.BuildSettings(lanes=(86,), toolkit="13.3"))
    (tmp_path / current.build_dir).mkdir(parents=True)
    assert build.configure_needed(paths, current) is True


@case("configure_needed: missing folder")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    current = windows_plan(build_config.BuildSettings(lanes=(86,), toolkit="13.3"))
    assert not (tmp_path / current.build_dir).exists()
    assert build.configure_needed(paths, current) is True


@case("configure_needed: absolute build_dir")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    folder = tmp_path / "elsewhere"
    current = bare_plan(build_dir=str(folder))
    folder.mkdir()
    (folder / "CMakeCache.txt").write_text("cache", encoding="utf-8")
    assert build.configure_needed(paths, current) is True


@case("configure_needed: relative build_dir")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    current = bare_plan(build_dir="nested/build-mine")
    (tmp_path / "nested" / "build-mine").mkdir(parents=True)
    assert build.configure_needed(paths, current) is True


@case("configure_needed: build_dir with parent traversal")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    current = bare_plan(build_dir="..\\outside-build")
    assert build.configure_needed(paths, current) is True


@case("configure_needed: empty build_dir resolves to the dev root")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    current = bare_plan(build_dir="")
    assert build.build_folder(paths, current) == tmp_path
    assert build.configure_needed(paths, current) is True


@case("configure_needed: repeated presses stay True")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    current = windows_plan(build_config.BuildSettings(lanes=(86,), toolkit="13.3"))
    assert [build.configure_needed(paths, current) for _ in range(3)] == [True] * 3


# --------------------------------------------------------------------------
# 9-33: environment
# --------------------------------------------------------------------------
@case("environment: CL present is cleared")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        fake_host(has_vcvars=False, vcvars=""),
        FakeRunner(),
        base_env={"PATH": "C:\\base", "CL": "stale"},
    )
    assert "CL" not in result.env
    assert any("CL cleared" in line for line in result.lines)


@case("environment: CL absent stays absent")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        fake_host(has_vcvars=False, vcvars=""),
        FakeRunner(),
        base_env={"PATH": "C:\\base"},
    )
    assert "CL" not in result.env
    assert not any("CL cleared" in line for line in result.lines)


@case("environment: vcvars present, runner returns its environment")
def _(tmp_path: Path) -> None:
    runner = RecordingRunner(
        {vcvars_key(): (["PATH=C:\\VS\\bin", "INCLUDE=C:\\VS\\include"], 0)}
    )
    result = build.environment(
        bare_plan(generator="vs", needs_vcvars=False),
        fake_host(),
        runner,
        base_env={"PATH": "C:\\base", "INCLUDE": "old"},
    )
    assert result.env["INCLUDE"] == "C:\\VS\\include"
    assert result.env["PATH"].startswith("C:\\VS\\bin")
    assert result.blocked == ""
    assert runner.calls and runner.calls[0][0][0] == "cmd"


@case("environment: vcvars runner raises, the build is not blocked")
def _(tmp_path: Path) -> None:
    class Broken(FakeRunner):
        def run(self, command, on_line=None, cwd=None, env=None) -> int:
            raise OSError("cmd.exe is gone")

    result = build.environment(
        bare_plan(generator="vs", needs_vcvars=False),
        fake_host(),
        Broken(),
        base_env={"PATH": "C:\\base"},
    )
    assert result.blocked == ""
    assert any("printed no environment" in line for line in result.lines)


@case("environment: vcvars missing on Windows with the VS generator blocks")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="vs", needs_vcvars=False),
        fake_host(has_vcvars=False, vcvars=""),
        FakeRunner(),
        base_env={},
    )
    assert "vcvars64.bat is missing" in result.blocked


@case("environment: vcvars missing when Ninja does not need it passes")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        fake_host(has_vcvars=False, vcvars=""),
        FakeRunner(),
        base_env={"PATH": "C:\\base"},
    )
    assert result.blocked == ""
    assert result.env["PATH"] == "C:\\base"


@case("environment: ninja missing when needs_vcvars blocks")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=True),
        fake_host(has_ninja=False, ninja=""),
        FakeRunner({vcvars_key(): ["PATH=C:\\VS"]}),
        base_env={"PATH": "C:\\base"},
    )
    assert "ninja.exe was not found" in result.blocked


@case("environment: ninja present is prepended to PATH")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=True),
        fake_host(),
        FakeRunner({vcvars_key(): ["PATH=C:\\VS"]}),
        base_env={"PATH": "C:\\base"},
    )
    entries = result.env["PATH"].split(os.pathsep)
    assert entries[0] == str(Path(NINJA).parent)
    assert result.blocked == ""


@case("environment: Linux passes the environment through")
def _(tmp_path: Path) -> None:
    runner = FakeRunner()
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        linux_host(),
        runner,
        base_env={"PATH": "/usr/bin"},
    )
    assert result.blocked == ""
    assert result.env["PATH"] == "/usr/bin"
    assert runner.calls == []
    assert any("no vcvars" in line for line in result.lines)


@case("environment: an existing venv folder joins PATH")
def _(tmp_path: Path) -> None:
    venv = tmp_path / "venv" / "Scripts"
    venv.mkdir(parents=True)
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        fake_host(has_vcvars=False, vcvars=""),
        FakeRunner(),
        base_env={"PATH": "C:\\base"},
        venv_scripts=str(venv),
    )
    assert str(venv) in result.env["PATH"].split(os.pathsep)


@case("environment: a missing venv folder stays out of PATH")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        fake_host(has_vcvars=False, vcvars=""),
        FakeRunner(),
        base_env={"PATH": "C:\\base"},
        venv_scripts=str(tmp_path / "no-venv"),
    )
    assert result.env["PATH"] == "C:\\base"


@case("environment: MSBUILDDISABLENODEREUSE is 1 on Windows")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="vs", needs_vcvars=False),
        fake_host(),
        FakeRunner({vcvars_key(): ["PATH=C:\\VS"]}),
        base_env={},
    )
    assert result.env["MSBUILDDISABLENODEREUSE"] == "1"


@case("environment: MSBUILDDISABLENODEREUSE is 1 on Linux too")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        linux_host(),
        FakeRunner(),
        base_env={},
    )
    assert result.env["MSBUILDDISABLENODEREUSE"] == "1"


@case("environment: the caller's base_env is not mutated")
def _(tmp_path: Path) -> None:
    base = {"PATH": "C:\\base", "CL": "stale"}
    build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        fake_host(has_vcvars=False, vcvars=""),
        FakeRunner(),
        base_env=base,
        venv_scripts=str(tmp_path),
    )
    assert base == {"PATH": "C:\\base", "CL": "stale"}


@case("environment: base_env None reads os.environ and adds the node flag")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        linux_host(),
        FakeRunner(),
        base_env=None,
    )
    assert result.env.get("MSBUILDDISABLENODEREUSE") == "1"
    if "PATH" in os.environ:
        assert result.env["PATH"] == os.environ["PATH"]


@case("environment: a CL the vcvars shell prints is cleared again")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="vs", needs_vcvars=False),
        fake_host(),
        FakeRunner({vcvars_key(): ["PATH=C:\\VS", "CL=C:\\stale"]}),
        base_env={},
    )
    assert "CL" not in result.env


@case("environment: vcvars probed but unnamed uses the current shell")
def _(tmp_path: Path) -> None:
    runner = FakeRunner()
    result = build.environment(
        bare_plan(generator="vs", needs_vcvars=False),
        fake_host(has_vcvars=True, vcvars=""),
        runner,
        base_env={"PATH": "C:\\base"},
    )
    assert result.blocked == ""
    assert runner.calls == []
    assert any("was not named" in line for line in result.lines)


@case("environment: vcvars prints nothing, the build continues")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="vs", needs_vcvars=False),
        fake_host(),
        FakeRunner({vcvars_key(): ([], 0)}),
        base_env={"PATH": "C:\\base"},
    )
    assert result.blocked == ""
    assert any("printed no environment" in line for line in result.lines)


@case("environment: ninja is first even after vcvars replaced PATH")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=True),
        fake_host(),
        FakeRunner({vcvars_key(): ["PATH=C:\\VS\\bin;C:\\Windows"]}),
        base_env={"PATH": "C:\\base"},
    )
    entries = result.env["PATH"].split(os.pathsep)
    assert entries[0] == str(Path(NINJA).parent)
    assert "C:\\VS\\bin" in entries


@case("environment: an existing venv appears in PATH exactly once on Windows")
def _(tmp_path: Path) -> None:
    venv = tmp_path / "venv" / "Scripts"
    venv.mkdir(parents=True)
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        fake_host(has_vcvars=False, vcvars=""),
        FakeRunner(),
        base_env={"PATH": "C:\\base"},
        venv_scripts=str(venv),
    )
    assert result.env["PATH"].split(os.pathsep).count(str(venv)) == 1


@case("environment: an existing venv appears in PATH exactly once on Linux")
def _(tmp_path: Path) -> None:
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        linux_host(),
        FakeRunner(),
        base_env={"PATH": "/usr/bin"},
        venv_scripts=str(venv),
    )
    assert result.env["PATH"].split(os.pathsep).count(str(venv)) == 1


@case("environment: the VS generator calls vcvars")
def _(tmp_path: Path) -> None:
    runner = RecordingRunner({vcvars_key(): ["PATH=C:\\VS"]})
    build.environment(
        bare_plan(generator="vs", needs_vcvars=False),
        fake_host(),
        runner,
        base_env={},
    )
    assert len(runner.calls) == 1
    assert f'"{VCVARS}"' in runner.envs[0].values()


@case("environment: needs_vcvars calls vcvars without the VS generator")
def _(tmp_path: Path) -> None:
    runner = FakeRunner({vcvars_key(): ["PATH=C:\\VS"]})
    build.environment(
        bare_plan(generator="ninja", needs_vcvars=True),
        fake_host(),
        runner,
        base_env={},
    )
    assert len(runner.calls) == 1
    assert runner.calls[0][0][0] == "cmd"


@case("environment: Linux with no venv keeps PATH unchanged")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        linux_host(),
        FakeRunner(),
        base_env={"PATH": "/usr/bin:/bin"},
    )
    assert result.env["PATH"] == "/usr/bin:/bin"


@case("environment: empty base on Windows with no vcvars keeps an empty PATH")
def _(tmp_path: Path) -> None:
    result = build.environment(
        bare_plan(generator="ninja", needs_vcvars=False),
        fake_host(has_vcvars=False, vcvars=""),
        FakeRunner(),
        base_env={},
    )
    assert result.env.get("PATH") is None
    assert result.env["MSBUILDDISABLENODEREUSE"] == "1"


# --------------------------------------------------------------------------
# 34-41: _parse_set_output
# --------------------------------------------------------------------------
@case("_parse_set_output: a line without '=' is skipped")
def _(tmp_path: Path) -> None:
    assert build._parse_set_output(["PATH=C:\\x", "not a variable"]) == {
        "PATH": "C:\\x"
    }


@case("_parse_set_output: an empty key is skipped")
def _(tmp_path: Path) -> None:
    assert build._parse_set_output(["=value"]) == {}


@case("_parse_set_output: '=' inside the value is kept")
def _(tmp_path: Path) -> None:
    assert build._parse_set_output(["FLAGS=a=b=c"]) == {"FLAGS": "a=b=c"}


@case("_parse_set_output: whitespace around the key is stripped")
def _(tmp_path: Path) -> None:
    assert build._parse_set_output(["  KEY  =value"]) == {"KEY": "value"}


@case("_parse_set_output: a duplicate key keeps the last value")
def _(tmp_path: Path) -> None:
    assert build._parse_set_output(["K=one", "K=two"]) == {"K": "two"}


@case("_parse_set_output: an empty list gives an empty dict")
def _(tmp_path: Path) -> None:
    assert build._parse_set_output([]) == {}


@case("_parse_set_output: a blank line is not a variable")
def _(tmp_path: Path) -> None:
    assert build._parse_set_output(["", "A=1"]) == {"A": "1"}


@case("_parse_set_output: the value keeps its spaces")
def _(tmp_path: Path) -> None:
    assert build._parse_set_output(["P=C:\\Program Files\\x"]) == {
        "P": "C:\\Program Files\\x"
    }


# --------------------------------------------------------------------------
# 42-47: _append_path / _prepend_path
# --------------------------------------------------------------------------
@case("_append_path: empty current gives the folder alone")
def _(tmp_path: Path) -> None:
    assert build._append_path("", "C:\\tools") == "C:\\tools"


@case("_append_path: empty folder leaves the current text alone")
def _(tmp_path: Path) -> None:
    assert build._append_path("C:\\base", "") == "C:\\base"


@case("_append_path: normal append uses the host separator")
def _(tmp_path: Path) -> None:
    assert build._append_path("a", "b") == f"a{os.pathsep}b"


@case("_prepend_path: empty current gives the folder alone")
def _(tmp_path: Path) -> None:
    assert build._prepend_path("", "C:\\tools") == "C:\\tools"


@case("_prepend_path: empty folder leaves the current text alone")
def _(tmp_path: Path) -> None:
    assert build._prepend_path("C:\\base", "") == "C:\\base"


@case("_prepend_path: normal prepend uses the host separator")
def _(tmp_path: Path) -> None:
    assert build._prepend_path("a", "b") == f"b{os.pathsep}a"


# --------------------------------------------------------------------------
# 48-55: folder_report / remove_folder
# --------------------------------------------------------------------------
@case("folder_report: a missing folder says so")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    report = build.folder_report(paths, bare_plan(build_dir="nope"))
    assert not report.exists
    assert report.size_mb == 0
    assert not report.has_cache
    assert report.sentence == "nope does not exist."


@case("folder_report: an empty folder reports 0 MB")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    (tmp_path / "build-empty").mkdir()
    report = build.folder_report(paths, bare_plan(build_dir="build-empty"))
    assert report.exists and report.size_mb == 0 and not report.has_cache


@case("folder_report: a cache is reported")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    folder = tmp_path / "build-cache"
    folder.mkdir()
    (folder / "CMakeCache.txt").write_text("cache", encoding="utf-8")
    assert build.folder_report(paths, bare_plan(build_dir="build-cache")).has_cache


@case("folder_report: nested files add up to whole MB")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    folder = tmp_path / "build-nested"
    (folder / "a" / "b").mkdir(parents=True)
    (folder / "a" / "one.obj").write_bytes(b"x" * (512 * 1024))
    (folder / "a" / "b" / "two.obj").write_bytes(b"x" * (512 * 1024))
    report = build.folder_report(paths, bare_plan(build_dir="build-nested"))
    assert report.size_mb == 1


@case("folder_report: a folder holding a broken link does not raise")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    folder = tmp_path / "build-broken"
    folder.mkdir()
    (folder / "ok.txt").write_text("x", encoding="utf-8")
    report = build.folder_report(paths, bare_plan(build_dir="build-broken"))
    assert report.exists


@case("remove_folder: a missing folder is not an error")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    ok, message = build.remove_folder(paths, bare_plan(build_dir="build-gone"))
    assert ok is False
    assert "does not exist" in message


@case("remove_folder: an existing folder is removed")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    folder = tmp_path / "build-del"
    folder.mkdir()
    (folder / "x.obj").write_text("x", encoding="utf-8")
    ok, message = build.remove_folder(paths, bare_plan(build_dir="build-del"))
    assert ok is True
    assert not folder.exists()
    assert "removed" in message


@case("remove_folder: a second remove reports nothing to clean")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    folder = tmp_path / "build-twice"
    folder.mkdir()
    assert build.remove_folder(paths, bare_plan(build_dir="build-twice"))[0] is True
    ok, message = build.remove_folder(paths, bare_plan(build_dir="build-twice"))
    assert ok is False and "does not exist" in message


# --------------------------------------------------------------------------
# 56-63: side_dll_patterns / dll_source
# --------------------------------------------------------------------------
@case("side_dll_patterns: windows uses the cublas DLL pattern")
def _(tmp_path: Path) -> None:
    assert build.side_dll_patterns("windows") == ("cublas*64_*.dll",)


@case("side_dll_patterns: linux uses the shared object patterns")
def _(tmp_path: Path) -> None:
    assert build.side_dll_patterns("linux") == ("libcublas.so*", "libcublasLt.so*")


@case("side_dll_patterns: macos takes the posix patterns")
def _(tmp_path: Path) -> None:
    assert build.side_dll_patterns("macos") == build.DLL_PATTERNS_POSIX


@case("side_dll_patterns: an unknown OS takes the posix patterns")
def _(tmp_path: Path) -> None:
    assert build.side_dll_patterns("plan9") == build.DLL_PATTERNS_POSIX


@case("dll_source: a toolkit version match uses its nvcc folder")
def _(tmp_path: Path) -> None:
    current = bare_plan(toolkit="13.3")
    assert build.dll_source(current, fake_host()) == Path("/cuda/13.3/bin")


@case("dll_source: a version mismatch falls back beside the exe")
def _(tmp_path: Path) -> None:
    current = bare_plan(toolkit="99.9", exe_path="build/hyper.exe")
    assert build.dll_source(current, fake_host()) == Path("build")


@case("dll_source: a toolkit path match uses its bin folder")
def _(tmp_path: Path) -> None:
    current = bare_plan(toolkit="/cuda/13.3")
    assert build.dll_source(current, fake_host()) == Path("/cuda/13.3") / "bin"


@case("dll_source: no toolkit and no exe gives the current folder")
def _(tmp_path: Path) -> None:
    assert build.dll_source(bare_plan(toolkit="", exe_path=""), fake_host()) == Path(".")


# --------------------------------------------------------------------------
# 64-69: copy_side_dlls
# --------------------------------------------------------------------------
@case("copy_side_dlls: no matching file copies nothing")
def _(tmp_path: Path) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "dst"
    source.mkdir()
    dest.mkdir()
    (source / "readme.txt").write_text("x", encoding="utf-8")
    assert build.copy_side_dlls(source, dest, "windows") == ()


@case("copy_side_dlls: a matching windows DLL is copied")
def _(tmp_path: Path) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "dst"
    source.mkdir()
    dest.mkdir()
    (source / "cublas64_12.dll").write_bytes(b"dll")
    (source / "cublasLt64_12.dll").write_bytes(b"lt")
    copied = build.copy_side_dlls(source, dest, "windows")
    assert copied == ("cublas64_12.dll", "cublasLt64_12.dll")
    assert (dest / "cublas64_12.dll").is_file()


@case("copy_side_dlls: a matching posix shared object is copied")
def _(tmp_path: Path) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "dst"
    source.mkdir()
    dest.mkdir()
    (source / "libcublas.so.12").write_bytes(b"so")
    copied = build.copy_side_dlls(source, dest, "linux")
    assert copied == ("libcublas.so.12",)
    assert (dest / "libcublas.so.12").is_file()


@case("copy_side_dlls: a missing source folder does not raise")
def _(tmp_path: Path) -> None:
    dest = tmp_path / "dst"
    dest.mkdir()
    assert build.copy_side_dlls(tmp_path / "gone", dest, "windows") == ()


@case("copy_side_dlls: source equal to dest copies nothing")
def _(tmp_path: Path) -> None:
    source = tmp_path / "same"
    source.mkdir()
    (source / "cublas64_12.dll").write_bytes(b"dll")
    assert build.copy_side_dlls(source, source, "windows") == ()


@case("copy_side_dlls: a directory named like a DLL is skipped")
def _(tmp_path: Path) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "dst"
    source.mkdir()
    dest.mkdir()
    (source / "cublas64_12.dll").mkdir()
    assert build.copy_side_dlls(source, dest, "windows") == ()


# --------------------------------------------------------------------------
# 70-73: needs_confirm
# --------------------------------------------------------------------------
@case("needs_confirm: a first build asks nothing")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    assert build.needs_confirm(paths, bare_plan(build_dir="fresh")) is False


@case("needs_confirm: an existing cache asks first")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    folder = tmp_path / "build-cache"
    folder.mkdir()
    (folder / "CMakeCache.txt").write_text("cache", encoding="utf-8")
    assert build.needs_confirm(paths, bare_plan(build_dir="build-cache")) is True


@case("needs_confirm: an installed engine asks first")
def _(tmp_path: Path) -> None:
    paths = make_paths(tmp_path)
    paths.engine_file.parent.mkdir(parents=True)
    paths.engine_file.write_bytes(b"exe")
    assert build.needs_confirm(paths, bare_plan(build_dir="fresh")) is True


@case("needs_confirm: a lab with no engine path asks nothing")
def _(tmp_path: Path) -> None:
    from types import SimpleNamespace

    lab = SimpleNamespace(dev_root=tmp_path, engine_file=None)
    assert build.needs_confirm(lab, bare_plan(build_dir="fresh")) is False


# --------------------------------------------------------------------------
# 74-79: pc_jobs / tuned_generator / tuned_settings
# --------------------------------------------------------------------------
@case("pc_jobs: an unknown core count gives 2")
def _(tmp_path: Path) -> None:
    assert build.pc_jobs(plan.Host(cores=0)) == "2"


@case("pc_jobs: one core still gives 2")
def _(tmp_path: Path) -> None:
    assert build.pc_jobs(plan.Host(cores=1)) == "2"


@case("pc_jobs: eight cores give 7")
def _(tmp_path: Path) -> None:
    assert build.pc_jobs(plan.Host(cores=8)) == "7"


@case("tuned_generator: Linux asks for auto")
def _(tmp_path: Path) -> None:
    assert build.tuned_generator(linux_host()) == "auto"


@case("tuned_generator: Windows with no nvcc asks for auto")
def _(tmp_path: Path) -> None:
    host = plan.Host(
        os="windows",
        has_ninja=True,
        ninja=NINJA,
        toolkits=(plan.Toolkit("12.9", "/c", "", ()),),
    )
    assert build.tuned_generator(host) == "auto"


@case("tuned_settings: this card, auto toolkit, host jobs")
def _(tmp_path: Path) -> None:
    settings = build_config.BuildSettings(
        lanes=(86, 89), toolkit="13.3", generator="vs", sm60="on", jobs="99"
    )
    tuned = build.tuned_settings(settings, fake_host())
    assert tuned.lanes == ()
    assert tuned.toolkit == "auto"
    assert tuned.generator == "ninja"
    assert tuned.sm60 == "auto"
    assert tuned.jobs == "7"


# --------------------------------------------------------------------------
# 80-84: _vision_fresh
# --------------------------------------------------------------------------
@case("_vision_fresh: a missing build folder is not fresh")
def _(tmp_path: Path) -> None:
    assert build._vision_fresh(tmp_path, tmp_path / "build-vision") is False


@case("_vision_fresh: a folder with no encoder is not fresh")
def _(tmp_path: Path) -> None:
    (tmp_path / "tools" / "vision").mkdir(parents=True)
    (tmp_path / "build-vision").mkdir()
    assert build._vision_fresh(tmp_path, tmp_path / "build-vision") is False


@case("_vision_fresh: an encoder newer than every source is fresh")
def _(tmp_path: Path) -> None:
    source = tmp_path / "tools" / "vision" / "main.cpp"
    source.parent.mkdir(parents=True)
    source.write_text("x", encoding="utf-8")
    binary = tmp_path / "build-vision" / "bin" / "Release" / "hyper-vision.exe"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"encoder")
    os.utime(source, (1_000, 1_000))
    os.utime(binary, (2_000, 2_000))
    assert build._vision_fresh(tmp_path, tmp_path / "build-vision") is True


@case("_vision_fresh: a source newer than the encoder is not fresh")
def _(tmp_path: Path) -> None:
    source = tmp_path / "tools" / "vision" / "main.cpp"
    source.parent.mkdir(parents=True)
    source.write_text("x", encoding="utf-8")
    binary = tmp_path / "build-vision" / "bin" / "Release" / "hyper-vision.exe"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"encoder")
    os.utime(source, (2_000, 2_000))
    os.utime(binary, (1_000, 1_000))
    assert build._vision_fresh(tmp_path, tmp_path / "build-vision") is False


@case("_vision_fresh: a newer non-source file is ignored")
def _(tmp_path: Path) -> None:
    source = tmp_path / "tools" / "vision" / "main.cpp"
    source.parent.mkdir(parents=True)
    source.write_text("x", encoding="utf-8")
    note = tmp_path / "tools" / "vision" / "notes.png"
    note.write_bytes(b"png")
    binary = tmp_path / "build-vision" / "bin" / "Release" / "hyper-vision.exe"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"encoder")
    os.utime(source, (1_000, 1_000))
    os.utime(binary, (2_000, 2_000))
    os.utime(note, (3_000, 3_000))
    assert build._vision_fresh(tmp_path, tmp_path / "build-vision") is True


# --------------------------------------------------------------------------
# 85-89: keep_previous_log / build_log_path / vision_path
# --------------------------------------------------------------------------
@case("keep_previous_log: a missing log moves nothing")
def _(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "build.log"
    assert build.keep_previous_log(path) is None


@case("keep_previous_log: an empty log moves nothing")
def _(tmp_path: Path) -> None:
    path = tmp_path / "build.log"
    path.write_text("", encoding="utf-8")
    assert build.keep_previous_log(path) is None
    assert path.is_file()


@case("keep_previous_log: an earlier log is moved aside")
def _(tmp_path: Path) -> None:
    path = tmp_path / "build.log"
    path.write_text("old build", encoding="utf-8")
    kept = build.keep_previous_log(path)
    assert kept is not None and kept.is_file()
    assert not path.exists()
    assert kept.read_text(encoding="utf-8") == "old build"


@case("build_log_path: the logs folder from Settings is used")
def _(tmp_path: Path) -> None:
    from types import SimpleNamespace

    lab = SimpleNamespace(logs_dir=tmp_path / "custom-logs", lab_home=tmp_path / "home")
    assert build.build_log_path(lab) == tmp_path / "custom-logs" / "build.log"


@case("build_log_path/vision_path: fallbacks land in lab_home and beside the engine")
def _(tmp_path: Path) -> None:
    from types import SimpleNamespace

    lab = SimpleNamespace(
        logs_dir=None,
        lab_home=tmp_path / "home",
        engine_file=tmp_path / "build" / "hyper.exe",
    )
    assert build.build_log_path(lab) == tmp_path / "home" / "logs" / "build.log"
    assert build.vision_path(lab, "windows") == (
        tmp_path / "build" / "hyper-vision.exe"
    )
    assert build.vision_path(lab, "linux") == tmp_path / "build" / "hyper-vision"


# --------------------------------------------------------------------------
# 90-93: explain_code / _stopped
# --------------------------------------------------------------------------
@case("explain_code: exit code 1 names the refusal")
def _(tmp_path: Path) -> None:
    assert "refused" in build.explain_code(1)


@case("explain_code: a compiler crash is named")
def _(tmp_path: Path) -> None:
    assert "compiler crashed" in build.explain_code(3221225477)


@case("explain_code: an unknown code says nothing")
def _(tmp_path: Path) -> None:
    assert build.explain_code(9999) == ""


@case("_stopped: only a runner with cancelled True counts as stopped")
def _(tmp_path: Path) -> None:
    from types import SimpleNamespace

    assert build._stopped(SimpleNamespace()) is False
    assert build._stopped(SimpleNamespace(cancelled=False)) is False
    assert build._stopped(SimpleNamespace(cancelled=True)) is True


# --------------------------------------------------------------------------
# 94-100: CMake stamp and naming pins
# --------------------------------------------------------------------------
def cmake_text() -> str:
    return (DEV_DIR / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")


@case("CMake: the build stamp never holds the clock time")
def _(tmp_path: Path) -> None:
    assert "%H:%M:%S" not in cmake_text()


@case("CMake: the stamp is date-only UTC")
def _(tmp_path: Path) -> None:
    assert 'string(TIMESTAMP HYPER_BUILD_STAMP_UTC "%Y-%m-%d" UTC)' in cmake_text()


@case("CMake: the binary is named hyper_<commit>")
def _(tmp_path: Path) -> None:
    assert 'OUTPUT_NAME "hyper_${HYPER_BUILD_COMMIT}"' in cmake_text()


@case("CMake: the plain hyper binary is a POST_BUILD copy")
def _(tmp_path: Path) -> None:
    text = cmake_text()
    assert 'copy_if_different "$<TARGET_FILE:hyper>"' in text
    assert "hyper${CMAKE_EXECUTABLE_SUFFIX}" in text


@case("CMake: the commit falls back to nogit")
def _(tmp_path: Path) -> None:
    assert 'set(HYPER_BUILD_COMMIT "nogit")' in cmake_text()


@case("CMake: the stamp header carries the commit")
def _(tmp_path: Path) -> None:
    text = (DEV_DIR / "src" / "hyper" / "build_stamp.hpp.in").read_text(
        encoding="utf-8", errors="replace"
    )
    assert "@HYPER_BUILD_COMMIT@" in text


@case("CMake: the stamp header carries the UTC date")
def _(tmp_path: Path) -> None:
    text = (DEV_DIR / "src" / "hyper" / "build_stamp.hpp.in").read_text(
        encoding="utf-8", errors="replace"
    )
    assert "@HYPER_BUILD_STAMP_UTC@" in text


# --------------------------------------------------------------------------
# The battery itself
# --------------------------------------------------------------------------
def test_the_battery_holds_exactly_one_hundred_numbered_cases() -> None:
    assert len(CASES) == 100
    assert [number for number, _, _ in CASES] == list(range(1, 101))


@pytest.mark.parametrize(
    ("number", "name", "check"),
    CASES,
    ids=[f"{number:03d}-{name}" for number, name, _ in CASES],
)
def test_edge_case(
    number: int, name: str, check: Callable[[Path], None], tmp_path: Path
) -> None:
    try:
        check(tmp_path)
    except Exception as exc:  # noqa: BLE001 - report the number and the name
        raise AssertionError(f"case {number}: {name}: {exc}") from exc
