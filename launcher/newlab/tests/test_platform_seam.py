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
