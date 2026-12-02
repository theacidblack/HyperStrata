"""The Linux target: WSL argv, refusals and the artifact path.

Every probe takes an injected ``which`` and ``run``, so no test starts WSL and
no test compiles anything.  The Windows path is asserted against the exact
command list the lab produced before this feature existed.
"""

from __future__ import annotations

import io
import sys
import tarfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import plan  # noqa: E402
from hyperlab.services import build_config, linux_build  # noqa: E402

ARCHES = (75, 80, 86, 89, 90, 100, 103, 120, 121)
TK130 = plan.Toolkit("13.0", "/usr/local/cuda-13.0", "nvcc", ARCHES)
TK133 = plan.Toolkit("13.3", "C:/cuda/13.3", "C:/cuda/13.3/bin/nvcc", ARCHES)

WINDOWS_HOST = plan.Host(
    os="windows",
    arch="AMD64",
    cpu_isa="avx2",
    cpu_name="fake",
    gpu_cc="8.6",
    gpu_name="fake",
    driver_cuda="13.0",
    toolkits=(TK133,),
    vs_cuda_targets=("13.3",),
    has_ninja=True,
    has_vcvars=True,
    has_cmake=True,
    cores=12,
)
LINUX_HOST = plan.Host(
    os="linux",
    arch="x86_64",
    cpu_isa="avx2",
    cpu_name="fake",
    gpu_cc="8.6",
    gpu_name="fake",
    driver_cuda="13.0",
    toolkits=(TK130,),
    has_ninja=True,
    has_cmake=True,
    cores=12,
)

TODAY_COMMAND = [
    "cmake",
    "-S",
    ".",
    "-B",
    "build-hyper",
    "-G",
    "Visual Studio 17 2022",
    "-A",
    "x64",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DSTRATA_ENABLE_CUDA=ON",
    "-DSTRATA_ENABLE_VISION=ON",
    "-DCMAKE_CUDA_ARCHITECTURES=86-real",
    "-DGGML_NATIVE=ON",
]


def test_target_defaults_to_auto_and_windows_keeps_todays_argv() -> None:
    settings = build_config.BuildSettings()
    assert settings.target == "auto"
    assert build_config.target_value(settings) == "auto"
    assert build_config.resolved_target(settings, WINDOWS_HOST) == "windows"
    assert build_config.resolved_target(settings, LINUX_HOST) == "linux"

    result = plan.plan(
        plan.BuildRequest(
            arch="86", toolkit="auto", generator="auto", jobs="8", target="auto"
        ),
        WINDOWS_HOST,
    )
    assert result.command == TODAY_COMMAND
    assert "wsl" not in " ".join(result.command)
    assert result.target == "windows"


def test_linux_target_uses_the_linux_toolkit() -> None:
    result = plan.plan(
        plan.BuildRequest(arch="86", toolkit="auto", generator="auto", target="linux"),
        LINUX_HOST,
    )
    assert result.target == "linux"
    assert result.toolkit == "13.0"
    assert result.generator == "ninja"
    assert "wsl" not in " ".join(result.command)


def test_linux_build_argv_order_distro_and_lanes() -> None:
    commands = linux_build.build_commands(
        "C:/Windows/System32/wsl.exe", "Ubuntu-24.04", "86-real", "6"
    )
    assert len(commands) == 2
    for command in commands:
        assert command[:5] == [
            "C:/Windows/System32/wsl.exe",
            "-d",
            "Ubuntu-24.04",
            "bash",
            "-lc",
        ]
    configure = commands[0][-1]
    build = commands[1][-1]
    assert "cmake -S . -B build-hyper -G Ninja" in configure
    assert "-DCMAKE_CUDA_ARCHITECTURES=86-real" in configure
    assert "cmake --build build-hyper --target hyper --parallel 6" in build


def test_each_refusal_sentence_has_its_cause() -> None:
    missing = linux_build.probe(which=lambda _name: None)
    assert missing.sentence == linux_build.WSL_MISSING

    def no_distro(argv):
        if "-l" in argv:
            return 0, "OtherDistro\n", ""
        return 0, "", ""

    wrong = linux_build.probe(
        "Ubuntu-24.04", which=lambda _name: "C:/wsl.exe", run=no_distro
    )
    assert wrong.sentence == linux_build.DISTRO_MISSING

    def no_nvcc(argv):
        if "-l" in argv:
            return 0, "Ubuntu-24.04\n", ""
        return 1, "", "not found"

    no_cuda = linux_build.probe(
        "Ubuntu-24.04", which=lambda _name: "C:/wsl.exe", run=no_nvcc
    )
    assert no_cuda.sentence == linux_build.NVCC_MISSING.format(distro="Ubuntu-24.04")

    assert linux_build.sync_failed("Ubuntu-24.04") == (
        linux_build.SYNC_FAILED.format(distro="Ubuntu-24.04")
    )


def test_explanation_is_the_exact_sentence_per_cause() -> None:
    status = linux_build.WslStatus(False, linux_build.WSL_MISSING)
    assert (
        linux_build.explanation("linux", "windows", status)
        == "needs WSL2 with a distribution that has CUDA 13.0: "
        "wsl --install -d Ubuntu-24.04"
    )
    distro = linux_build.WslStatus(False, linux_build.DISTRO_MISSING)
    assert (
        linux_build.explanation("linux", "windows", distro)
        == "no Linux distribution is installed: wsl --install -d Ubuntu-24.04"
    )
    nvcc = linux_build.WslStatus(
        False, linux_build.NVCC_MISSING.format(distro="Ubuntu-24.04")
    )
    assert (
        linux_build.explanation("linux", "windows", nvcc)
        == "the distribution has no CUDA toolkit: "
        "install cuda-toolkit-13-0 inside Ubuntu-24.04"
    )
    assert linux_build.explanation("auto", "windows", status) == ""
    assert (
        linux_build.explanation(
            "linux", "windows", linux_build.WslStatus(True)
        )
        == linux_build.WSL_MISSING
    )
    assert (
        linux_build.explanation("windows", "linux")
        == linux_build.WINDOWS_FROM_LINUX
    )


def test_selector_has_two_entries_and_auto_is_default() -> None:
    settings = build_config.BuildSettings()
    windows = build_config.target_choices(settings, WINDOWS_HOST)
    assert [row[1] for row in windows] == ["auto", "linux"]
    assert windows[0][0] == "auto (windows)"
    assert windows[1][0] == "linux (wsl)"

    linux = build_config.target_choices(settings, LINUX_HOST)
    assert [row[1] for row in linux] == ["auto", "windows"]
    assert linux[0][0] == "auto (linux)"
    assert linux[1][0] == "windows"


def test_excludes_do_not_match_lab_python() -> None:
    assert linux_build.EXCLUDES == (
        "/build/",
        "/build-*/",
        "/hyper-lab/",
        "/packs/",
        "__pycache__/",
        ".pytest_cache/",
        "/.git/",
        "*.gguf",
    )
    for path in (NEWLAB_DIR / "hyperlab").rglob("*.py"):
        relative = path.relative_to(NEWLAB_DIR).as_posix()
        assert not linux_build.excluded(relative), relative
    assert linux_build.excluded("build/tool")
    assert linux_build.excluded("build-hyper/CMakeCache.txt")
    assert linux_build.excluded("hyperlab/__pycache__/x.pyc")
    assert not linux_build.excluded("hyperlab/services/build.py")
    assert not linux_build.excluded("hyperlab/services/build_config.py")


def test_tar_keeps_the_build_service_and_drops_the_build_folder(
    tmp_path: Path,
) -> None:
    source = tmp_path / "src"
    (source / "hyperlab" / "services").mkdir(parents=True)
    (source / "hyperlab" / "services" / "build.py").write_text(
        "x = 1\n", encoding="utf-8"
    )
    (source / "hyperlab" / "services" / "build_config.py").write_text(
        "x = 2\n", encoding="utf-8"
    )
    (source / "build-hyper").mkdir()
    (source / "build-hyper" / "CMakeCache.txt").write_text("x", encoding="utf-8")
    (source / "hyper-lab").mkdir()
    (source / "hyper-lab" / "settings.json").write_text("{}", encoding="utf-8")
    (source / "model.gguf").write_bytes(b"gguf")

    names = tarfile.open(fileobj=io.BytesIO(linux_build.tar_bytes(source))).getnames()
    assert any(name.endswith("hyperlab/services/build.py") for name in names)
    assert any(name.endswith("hyperlab/services/build_config.py") for name in names)
    assert not any("build-hyper" in name for name in names)
    assert not any("hyper-lab" in name for name in names)
    assert not any(name.endswith(".gguf") for name in names)


def test_build_json_reads_target_and_an_old_file_is_auto(tmp_path: Path) -> None:
    lab = SimpleNamespace(build_file=tmp_path / "build.json")
    lab.build_file.write_text('{"arch": "86"}', encoding="utf-8")
    assert build_config.load(lab).target == "auto"

    settings = replace(build_config.defaults(), target="linux")
    build_config.save(lab, settings)
    assert build_config.load(lab).target == "linux"


def test_artifact_is_a_linux_hyper_not_an_exe(tmp_path: Path) -> None:
    lab = SimpleNamespace(dev_root=tmp_path)
    current = plan.Plan(
        command=[],
        blockers=[],
        notes=[],
        build_dir="build-hyper",
        exe_path="",
        needs_vcvars=False,
        arch="86-real",
        toolkit="13.0",
        isa="avx2",
    )
    target = linux_build.artifact_path(lab, current)
    assert target == (
        tmp_path / "build" / "dist" / "linux-x64" / "cuda13" / "hyper"
    )
    assert target.name == "hyper"
    assert target.suffix == ""
    assert "/build/dist/linux-x64/" in target.as_posix()
    row = linux_build.lanes_row(current)
    assert "os=linux" in row and "arch=x64" in row and "CUDA 13.0" in row
