"""The platform seam: one engine name, one display path, no second copy.

A host is passed in explicitly, so this test never depends on the machine that
runs it.  The page and service scan keeps the OS name in ``platform.py`` only:
a literal engine name in a screen or a service is how the Linux build grew an
ELF named ``hyper.exe``.
"""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import platform  # noqa: E402

PACKAGE_DIR = NEWLAB_DIR / "hyperlab"

# A literal that must stay gets one row here, keyed by file and line, with the
# reason.  Empty today: every engine name comes from platform.engine_name().
ALLOWED: dict[tuple[str, int], str] = {}


def test_engine_name_follows_the_constructed_host() -> None:
    assert platform.engine_name(platform.WINDOWS) == "hyper.exe"
    assert platform.engine_name("windows") == "hyper.exe"
    assert platform.engine_name(platform.LINUX) == "hyper"
    assert platform.engine_name(platform.MACOS) == "hyper"
    assert platform.binary_suffix(platform.WINDOWS) == ".exe"
    assert platform.binary_suffix(platform.LINUX) == ""


def test_engine_path_and_venv_python_follow_the_host() -> None:
    assert platform.engine_path("root", platform.WINDOWS) == Path(
        "root", "build", "hyper.exe"
    )
    assert platform.engine_path("root", platform.LINUX) == Path("root", "build", "hyper")
    assert platform.venv_python("venv", platform.WINDOWS) == Path(
        "venv", "Scripts", "python.exe"
    )
    assert platform.venv_python("venv", platform.LINUX) == Path("venv", "bin", "python")


def test_display_path_is_forward_slashes_for_both_inputs() -> None:
    assert platform.display_path("build\\hyper.exe") == "build/hyper.exe"
    assert platform.display_path("build/hyper") == "build/hyper"
    assert platform.display_path(Path("build") / "hyper") == "build/hyper"


def test_no_engine_name_literal_outside_the_seam() -> None:
    found: list[str] = []
    for folder in ("pages", "services"):
        for path in sorted((PACKAGE_DIR / folder).rglob("*.py")):
            relative = path.relative_to(PACKAGE_DIR).as_posix()
            for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1
            ):
                if "hyper.exe" not in line:
                    continue
                if (relative, number) in ALLOWED:
                    continue
                found.append(f"{relative}:{number}: {line.strip()}")
    assert not found, "engine name outside platform.py:\n" + "\n".join(found)


# The process and opener rules live in the same seam.  A page or a service
# that writes one of these again has grown a second OS branch.
_SEAM_ONLY = (
    "taskkill",
    "killpg",
    "CREATE_NEW_PROCESS_GROUP",
    "start_new_session",
    "xdg-open",
    "os.startfile",
)


def test_process_and_opener_rules_live_in_the_seam_only() -> None:
    found: list[str] = []
    for folder in ("pages", "services"):
        for path in sorted((PACKAGE_DIR / folder).rglob("*.py")):
            relative = path.relative_to(PACKAGE_DIR).as_posix()
            for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1
            ):
                if any(token in line for token in _SEAM_ONLY):
                    found.append(f"{relative}:{number}: {line.strip()}")
    assert not found, "process or opener rule outside platform.py:\n" + "\n".join(found)


# --------------------------------------------------------------------------
# Host vocabulary: a Mac is a Mac, never a Linux PC
# --------------------------------------------------------------------------
def test_the_host_word_is_three_valued() -> None:
    assert platform.host_kind(platform.WINDOWS) == "windows"
    assert platform.host_kind(platform.LINUX) == "linux"
    assert platform.host_kind(platform.MACOS) == "macos"
    assert platform.host_kind("darwin") == "macos"
    assert platform.host_kind("nt") == "windows"
    assert platform.is_macos(platform.MACOS) is True
    assert platform.is_macos(platform.LINUX) is False


def test_a_mac_cannot_build_the_engine() -> None:
    ok, sentence = platform.engine_build(platform.MACOS)
    assert ok is False
    assert sentence == (
        "this PC builds no engine: the engine needs CUDA, and there is no Metal build"
    )
    assert platform.engine_buildable(platform.MACOS) is False
    for host in (platform.WINDOWS, platform.LINUX):
        assert platform.engine_build(host) == (True, "")


def test_the_lab_entry_name_follows_the_host() -> None:
    assert platform.launcher_name(platform.WINDOWS) == "newlab.bat"
    assert platform.launcher_name(platform.LINUX) == "newlab.sh"
    assert platform.launcher_name(platform.MACOS) == "newlab.command"
    assert platform.launcher_path("dev", platform.LINUX) == Path(
        "dev", "launcher", "newlab.sh"
    )


def test_the_settings_launcher_path_exists_on_this_tree() -> None:
    """The old page built dev/launcher/newlab/newlab.bat, a file that is not there."""
    dev_root = NEWLAB_DIR.parents[1]
    target = platform.launcher_path(dev_root, platform.host_os())
    assert target.is_file(), target
    assert target.parent.name == "launcher"


def test_the_venv_folder_is_the_one_the_entry_script_creates() -> None:
    """The venv lives in the package: <lab home>/venv, beside dev. LAB_HOME wins."""
    workspace = NEWLAB_DIR.parents[2]
    default = platform.venv_dir(platform.WINDOWS, {})
    assert default == workspace / "hyper-lab" / "venv"
    assert platform.venv_dir(platform.LINUX, {}) == workspace / "hyper-lab" / "venv"
    override = platform.venv_dir(platform.WINDOWS, {"LAB_HOME": r"D:\portable"})
    assert override == Path(r"D:\portable") / "venv"

    # The profile path is kept only for a read-only package.
    assert platform.venv_fallback_dir(
        platform.WINDOWS, {"LOCALAPPDATA": r"C:\Users\me\AppData\Local"}
    ) == Path(r"C:\Users\me\AppData\Local") / "HyperStrata" / "venv"

    launcher = NEWLAB_DIR.parents[1] / "launcher"
    bat = (launcher / "newlab.bat").read_text(encoding="utf-8")
    sh = (launcher / "newlab.sh").read_text(encoding="utf-8")
    assert "hyper-lab" in bat and "LAB_HOME" in bat
    assert "hyper-lab" in sh and "LAB_HOME" in sh


def test_the_shim_folder_honours_xdg_bin_home() -> None:
    assert platform.user_bin_dir(
        platform.LINUX, {"XDG_BIN_HOME": "/opt/bin"}
    ) == Path("/opt/bin")
    assert platform.user_bin_dir(
        platform.WINDOWS, {"LOCALAPPDATA": r"C:\Local"}
    ) == Path(r"C:\Local") / "HyperStrata" / "bin"


def test_cmake_refuses_macos_before_it_enables_cuda() -> None:
    """A Mac must get one sentence, not a raw CUDA toolkit error."""
    source = (NEWLAB_DIR.parents[1] / "CMakeLists.txt").read_text(encoding="utf-8")
    guard = source.index("macOS builds no engine")
    cuda = source.index("enable_language(CUDA)", guard)
    assert guard < cuda


def test_ci_compiles_both_cuda_families_and_a_cpu_floor() -> None:
    """The CUDA 12 branch and the AVX2 floor are exercised somewhere."""
    workflow = (
        NEWLAB_DIR.parents[1] / ".github" / "workflows" / "linux.yml"
    ).read_text(encoding="utf-8")
    assert "cuda-toolkit-12-4" in workflow
    assert 'CMAKE_CUDA_ARCHITECTURES="61;75;86;89"' in workflow
    assert "STRATA_EXPERIMENTAL_SM60=ON" in workflow
    assert "STRATA_ISA_FLOOR=avx2" in workflow
