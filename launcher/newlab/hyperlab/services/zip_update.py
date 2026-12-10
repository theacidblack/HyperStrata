"""Update the lab from one code zip or one picked folder.

Two shapes and nothing else:

* a ready engine (``build/hyper.exe``, ``build/hyper``, ``hyper.exe`` or
  ``hyper``); it is installed through the existing engine install entry and
  nothing is built;
* a source tree (``CMakeLists.txt`` or ``launcher/`` at its root); its code
  files overwrite this repository in place, and every other path is left
  alone, so user state kept outside the code tree survives.

One archive and one folder share the same detection and the same write rules.
No network, no subprocess and no build here: the page decides what to do with
the plan.  An entry that escapes the archive is refused by name before a byte
is written.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from hyperlab import platform

# The code areas a source update may replace.  Everything else in the
# repository is build output, logs or user state, and is never touched: the
# lab's data (settings, models, presets, run configs) lives in LAB_HOME
# outside the tree.  The shipped presets.json/models.json are read-only seeds;
# an update leaves them alone, and a manual edit is refused by the git pull's
# dirty-tree check.
CODE_DIRS = ("src", "launcher", "serve", "tools", "tests", "include")
CODE_FILES = ("CMakeLists.txt",)

_DRIVE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True)
class ZipPlan:
    """What one archive or folder holds: a ready engine, source, or neither."""

    ok: bool
    kind: str
    root: str = ""
    member: str = ""
    reason: str = ""

    @property
    def label(self) -> str:
        if self.kind == "engine":
            return f"a ready engine ({self.member})"
        if self.kind == "source":
            return "a source tree"
        return "no update"


def _refuse(reason: str) -> ZipPlan:
    return ZipPlan(False, "none", reason=reason)


def _unsafe(name: str) -> bool:
    """True for an entry that would land outside the folder it came in."""
    text = str(name or "").replace("\\", "/")
    if not text or text.startswith("/") or _DRIVE.match(text):
        return True
    return ".." in text.split("/")


def _root_prefix(names: list[str]) -> str:
    """The one wrapping folder shared by every entry, as ``name/``, or ''."""
    files = [name for name in names if name and not name.endswith("/")]
    firsts = {name.split("/", 1)[0] for name in files if "/" in name}
    if len(firsts) != 1:
        return ""
    head = next(iter(firsts))
    if head in CODE_DIRS or head in CODE_FILES:
        return ""
    if all(name.startswith(head + "/") for name in files):
        return head + "/"
    return ""


def _from_names(names: list[str]) -> ZipPlan:
    """The plan for a list of archive-relative names."""
    for name in names:
        if _unsafe(name):
            return _refuse(f"the zip has an entry outside its folder: {name}")

    root = _root_prefix(names)
    relative = [name[len(root):] for name in names if name.startswith(root)]
    files = [name for name in relative if name and not name.endswith("/")]

    for candidate in (
        "build/hyper.exe",
        "build/hyper",
        "hyper.exe",
        "hyper",
    ):
        if candidate in files:
            return ZipPlan(True, "engine", root=root, member=root + candidate)

    if "CMakeLists.txt" in files or any(
        name.startswith("launcher/") for name in files
    ):
        return ZipPlan(True, "source", root=root)
    return _refuse(
        "the zip is not a HyperStrata code update: it has no CMakeLists.txt or "
        "launcher/ at its root"
    )


def inspect(archive: str | Path) -> ZipPlan:
    """Read the archive's names and say which shape this PC was given."""
    target = Path(str(archive or ""))
    if not target.is_file():
        return _refuse(f"the zip does not exist: {target}")
    try:
        with zipfile.ZipFile(target) as handle:
            names = handle.namelist()
    except (OSError, zipfile.BadZipFile) as exc:
        return _refuse(f"the zip could not be read: {exc}")
    return _from_names(names)


def inspect_folder(folder: str | Path) -> ZipPlan:
    """Read one picked folder and say which shape it holds."""
    root = Path(str(folder or "")).expanduser()
    if not root.is_dir():
        return _refuse(f"the folder does not exist: {root}")
    try:
        names = [
            item.relative_to(root).as_posix()
            for item in root.rglob("*")
            if item.is_file()
        ]
    except OSError as exc:
        return _refuse(f"the folder could not be read: {exc}")
    plan = _from_names(names)
    if not plan.ok:
        return _refuse(
            f"{root} is not a HyperStrata code update: it has no CMakeLists.txt "
            "or launcher/ at its root"
        )
    return plan


def _new_folder(lab: object) -> Path:
    base = Path(str(getattr(lab, "lab_home", "") or "")) / "updates"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = base / stamp
    counter = 2
    while folder.exists():
        folder = base / f"{stamp}-{counter}"
        counter += 1
    return folder


def extract_engine(
    lab: object, archive: str | Path, plan: ZipPlan
) -> tuple[Path | None, str]:
    """Write the zip's built engine to the lab's update folder; nothing else."""
    if not plan.ok or plan.kind != "engine" or not plan.member:
        return None, plan.reason or "the zip holds no ready engine"
    folder = _new_folder(lab)
    name = platform.engine_name(platform.host_os())
    target = folder / name
    try:
        with zipfile.ZipFile(Path(str(archive))) as handle:
            data = handle.read(plan.member)
        folder.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        return None, f"the engine was not unpacked: {exc}"
    return target, ""


def engine_in(folder: str | Path, plan: ZipPlan) -> tuple[Path | None, str]:
    """The built engine a picked folder already holds, if it has one."""
    if not plan.ok or plan.kind != "engine" or not plan.member:
        return None, plan.reason or "the folder holds no ready engine"
    target = Path(str(folder)).expanduser() / plan.member
    if not target.is_file():
        return None, f"the ready engine is missing: {target}"
    return target, ""


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _allowed(relative: str) -> bool:
    """True when one relative name is code this update may replace."""
    if not relative or _unsafe(relative):
        return False
    first = relative.split("/", 1)[0]
    return first in CODE_DIRS or relative in CODE_FILES


def _write_code(root: Path, relative: str, data: bytes) -> bool:
    destination = root / relative
    if not _inside(destination, root):
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return True


def apply_source(
    lab: object, archive: str | Path, plan: ZipPlan
) -> tuple[int, str]:
    """Overwrite the allowed code paths from a zip; return the count.

    A member outside :data:`CODE_DIRS` / :data:`CODE_FILES` is skipped, so
    build folders, logs, packs and every lab-home file are never replaced.
    """
    if not plan.ok or plan.kind != "source":
        return 0, plan.reason or "the zip holds no source tree"
    root = Path(str(getattr(lab, "dev_root", "") or ""))
    if not str(root):
        return 0, "the lab does not know where its source lives"
    written = 0
    try:
        with zipfile.ZipFile(Path(str(archive))) as handle:
            for name in handle.namelist():
                if not name or name.endswith("/") or not name.startswith(plan.root):
                    continue
                relative = name[len(plan.root):]
                if not _allowed(relative):
                    continue
                try:
                    if _write_code(root, relative, handle.read(name)):
                        written += 1
                except OSError as exc:
                    return written, f"{relative} was not written: {exc}"
    except (OSError, zipfile.BadZipFile) as exc:
        return written, f"the zip could not be read: {exc}"
    if written == 0:
        return 0, "the zip held no code files for this lab"
    return written, ""


def apply_source_folder(lab: object, folder: str | Path) -> tuple[int, str]:
    """Overwrite the allowed code paths from a picked folder; return the count.

    The same allowlist and zip-slip guard as :func:`apply_source`: the folder
    is the twin of the zip, not a second update concept.
    """
    source = Path(str(folder or "")).expanduser()
    if not source.is_dir():
        return 0, f"the folder does not exist: {source}"
    root = Path(str(getattr(lab, "dev_root", "") or ""))
    if not str(root):
        return 0, "the lab does not know where its source lives"
    written = 0
    try:
        files = [item for item in source.rglob("*") if item.is_file()]
    except OSError as exc:
        return 0, f"the folder could not be read: {exc}"
    for item in files:
        relative = item.relative_to(source).as_posix()
        if not _allowed(relative):
            continue
        try:
            if _write_code(root, relative, item.read_bytes()):
                written += 1
        except OSError as exc:
            return written, f"{relative} was not written: {exc}"
    if written == 0:
        return 0, "the folder held no code files for this lab"
    return written, ""


__all__ = [
    "CODE_DIRS",
    "CODE_FILES",
    "ZipPlan",
    "apply_source",
    "apply_source_folder",
    "engine_in",
    "extract_engine",
    "inspect",
    "inspect_folder",
]
