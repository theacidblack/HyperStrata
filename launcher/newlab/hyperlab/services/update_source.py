"""Source intake for a local update: inspect, extract, plan.

The user drops a source zip, picks a file in the system dialog, or points at an
already unpacked folder.  This module answers three questions and nothing else:

``inspect``   what was chosen, which version it carries, where the project root
              is, and how big it is.
``extract``   put a safe copy in a target folder and return the root to build.
``plan``      the one line a confirmation dialog shows before anything is built.

Nothing here touches the network, starts a build, starts a server or runs git.
Every refusal is a :class:`SourceError` whose message is a sentence a screen can
print.  The archive checks run before a single byte is written, and every write
is proved to land inside the target folder.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

# ``project(hyper VERSION 0.2.0 LANGUAGES CXX)`` in the build file.  The space
# between the name and VERSION is optional for a hand-written file.
_VERSION_RE = re.compile(
    r"project\s*\(\s*hyper\b[^)]*?\bVERSION\s+([0-9][0-9A-Za-z.+-]*)",
    re.IGNORECASE,
)

_ZIP_SUFFIX = ".zip"

# Names Windows silently rewrites or reserves.  A file that lands under one of
# them is not the file the archive named, so the archive is refused.
RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{index}" for index in range(1, 10)}
    | {f"LPT{index}" for index in range(1, 10)}
)
_INVALID_CHARS = frozenset('<>:"|?*')
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class SourceError(Exception):
    """A source the lab will not use, with a message a screen can print."""


@dataclass(frozen=True)
class SourceInfo:
    """What ``inspect`` found.  ``root`` is relative to the chosen path.

    For a zip it is the top-level folder inside the archive (``""`` when the
    files sit at the archive root).  For a directory it is the one child folder
    that holds the project (``""`` when the folder is the project itself).
    """

    path: Path
    kind: str
    version: str = ""
    root: str = ""
    files: int = 0
    bytes: int = 0
    reason: str = ""

    @property
    def usable(self) -> bool:
        """A source the lab can extract and build, not merely a known shape."""
        return self.kind in ("zip", "directory") and not self.reason


@dataclass(frozen=True)
class UpdatePlan:
    """The facts a confirmation line needs, and the line itself."""

    version: str
    current_version: str
    relation: str
    root: Path
    files: int
    bytes: int
    label: str


# --------------------------------------------------------------------------
# Version
# --------------------------------------------------------------------------
def read_source_version(root: Path | str) -> str:
    """The version in ``CMakeLists.txt``, or ``""`` when there is none.

    Only the build file at ``root`` is read here.  The service reads
    ``project(hyper VERSION ...)`` itself because the lab has no separate
    version module yet.
    """
    build_file = Path(root) / "CMakeLists.txt"
    try:
        text = build_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return _version_in(text)


def _version_in(text: str) -> str:
    match = _VERSION_RE.search(text or "")
    return match.group(1) if match else ""


def _version_tuple(text: str) -> tuple[int, ...]:
    """A comparable tuple from ``0.2.1`` or ``0.2.1-rc1``; empty when unreadable."""
    parts: list[int] = []
    for chunk in str(text or "").strip().split("."):
        match = re.match(r"\d+", chunk)
        if match is None:
            break
        parts.append(int(match.group(0)))
    return tuple(parts)


def _relation(current: str, source: str) -> str:
    """``newer``, ``equal``, ``older``, or ``unknown`` when one side is blank."""
    current_parts = _version_tuple(current)
    source_parts = _version_tuple(source)
    if not current_parts or not source_parts:
        return "unknown"
    width = max(len(current_parts), len(source_parts))
    left = current_parts + (0,) * (width - len(current_parts))
    right = source_parts + (0,) * (width - len(source_parts))
    if right > left:
        return "newer"
    if right < left:
        return "older"
    return "equal"


# --------------------------------------------------------------------------
# Archive member safety
# --------------------------------------------------------------------------
def _member_parts(name: str) -> list[str]:
    """Split one archive name into safe parts, or refuse it.

    The checks are the whole safety rule: no absolute path, no ``..``, no
    symlink (checked by the caller from the member mode), no Windows reserved
    name and no character Windows rewrites.
    """
    text = str(name or "").replace("\\", "/").strip()
    if not text:
        raise SourceError("the archive holds an entry with no name")
    if text.startswith("/") or PurePosixPath(text).is_absolute():
        raise SourceError(f"the archive holds an absolute path: {name}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts:
        raise SourceError(f"the archive holds an entry with no name: {name}")
    if _DRIVE_RE.match(parts[0]):
        raise SourceError(f"the archive holds an absolute path: {name}")
    for part in parts:
        if part == "..":
            raise SourceError(
                f"the archive holds a path that leaves the target: {name}"
            )
        if part.split(".")[0].upper() in RESERVED_NAMES:
            raise SourceError(
                f"the archive holds a Windows reserved name: {name}"
            )
        if part.endswith((" ", ".")):
            raise SourceError(
                f"the archive holds a name Windows would rewrite: {name}"
            )
        if any(char in _INVALID_CHARS for char in part):
            raise SourceError(
                f"the archive holds a name Windows cannot write: {name}"
            )
    return parts


def _is_symlink(member: zipfile.ZipInfo) -> bool:
    mode = (member.external_attr >> 16) & 0o170000
    return mode == 0o120000


def _validated_members(
    archive: zipfile.ZipFile,
) -> list[tuple[zipfile.ZipInfo, list[str]]]:
    """Every file member with safe parts.  Raises before anything is written."""
    members: list[tuple[zipfile.ZipInfo, list[str]]] = []
    for member in archive.infolist():
        parts = _member_parts(member.filename)
        if member.is_dir():
            continue
        if _is_symlink(member):
            raise SourceError(
                f"the archive holds a symlink, which is not allowed: {member.filename}"
            )
        members.append((member, parts))
    if not members:
        raise SourceError("the archive is empty")
    return members


# --------------------------------------------------------------------------
# Project root resolution
# --------------------------------------------------------------------------
def _zip_root(members: list[tuple[zipfile.ZipInfo, list[str]]]) -> str:
    """The single top-level folder when every file sits inside one, else ``""``."""
    tops = {parts[0] for _, parts in members}
    bare = any(len(parts) == 1 for _, parts in members)
    if len(tops) == 1 and not bare:
        return next(iter(tops))
    return ""


def _under(prefix: str, name: str) -> str:
    return f"{prefix}/{name}" if prefix else name


def _zip_project(
    archive: zipfile.ZipFile,
    members: list[tuple[zipfile.ZipInfo, list[str]]],
    root: str,
) -> tuple[str, str, str]:
    """Return ``(version, root, reason)`` for the project inside the archive."""
    names = {"/".join(parts) for _, parts in members}
    build_name = _under(root, "CMakeLists.txt")

    def version_of(member_name: str) -> str:
        try:
            with archive.open(member_name) as handle:
                text = handle.read().decode("utf-8", errors="replace")
        except (KeyError, OSError, zipfile.BadZipFile):
            return ""
        return _version_in(text)

    if build_name in names:
        version = version_of(build_name)
        if version:
            return version, root, ""

    # A source tree may wrap the build folder: the repository root has its own
    # CMakeLists.txt but the version lives in exactly one child, such as dev/.
    children: list[tuple[str, str]] = []
    for name in names:
        if not name.endswith("/CMakeLists.txt"):
            continue
        folder = name[: -len("/CMakeLists.txt")]
        if root:
            if folder == root:
                continue
            if not folder.startswith(root + "/"):
                continue
            relative = folder[len(root) + 1 :]
        else:
            relative = folder
        if "/" in relative:
            continue
        version = version_of(name)
        if version:
            children.append((version, folder))
    if len(children) == 1:
        version, folder = children[0]
        return version, folder, ""
    if len(children) > 1:
        names_text = ", ".join(sorted(folder for _, folder in children))
        return "", root, f"the archive holds more than one project folder: {names_text}"
    if build_name in names:
        return "", root, (
            f"the archive's CMakeLists.txt has no project(hyper VERSION: {build_name}"
        )
    return "", root, "the archive has no CMakeLists.txt with project(hyper VERSION"


def _dir_project(base: Path) -> tuple[str, str, str]:
    """Return ``(version, relative_root, reason)`` for a folder on disk."""
    build_file = base / "CMakeLists.txt"
    if build_file.is_file():
        version = _version_in(
            build_file.read_text(encoding="utf-8", errors="replace")
        )
        if version:
            return version, "", ""

    children: list[tuple[str, str]] = []
    try:
        items = sorted(item for item in base.iterdir() if item.is_dir())
    except OSError as exc:
        return "", "", f"the folder cannot be read: {exc}"
    for child in items:
        candidate = child / "CMakeLists.txt"
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        version = _version_in(text)
        if version:
            children.append((version, child.name))
    if len(children) == 1:
        version, folder = children[0]
        return version, folder, ""
    if len(children) > 1:
        names_text = ", ".join(sorted(folder for _, folder in children))
        return "", "", f"the folder holds more than one project folder: {names_text}"
    if build_file.is_file():
        return "", "", f"the CMakeLists.txt has no project(hyper VERSION: {build_file}"
    return "", "", f"the folder has no CMakeLists.txt: {base}"


# --------------------------------------------------------------------------
# Inspection
# --------------------------------------------------------------------------
def _tree_size(folder: Path) -> tuple[int, int]:
    """File count and total bytes under a folder, symlinks skipped."""
    count = 0
    total = 0
    try:
        entries = list(folder.rglob("*"))
    except OSError:
        return 0, 0
    for path in entries:
        try:
            if path.is_symlink() or not path.is_file():
                continue
            count += 1
            total += path.stat().st_size
        except OSError:
            continue
    return count, total


def inspect(path: Path | str) -> SourceInfo:
    """Describe a zip, an unpacked folder, or a file that is neither."""
    source = Path(path)
    if not source.exists():
        return SourceInfo(source, "unsupported", reason=f"the path does not exist: {source}")
    if source.is_dir():
        version, root, reason = _dir_project(source)
        count, total = _tree_size(source)
        return SourceInfo(source, "directory", version, root, count, total, reason)
    if not source.is_file():
        return SourceInfo(source, "unsupported", reason=f"the path is not a file or folder: {source}")
    if source.suffix.lower() != _ZIP_SUFFIX:
        return SourceInfo(
            source,
            "unsupported",
            reason=(
                f"{source.name} is not a zip archive; pick the source zip "
                f"or the unpacked source folder"
            ),
        )
    try:
        with zipfile.ZipFile(source) as archive:
            members = _validated_members(archive)
            root = _zip_root(members)
            version, project_root, reason = _zip_project(archive, members, root)
            total = sum(member.file_size for member, _ in members)
    except SourceError as exc:
        return SourceInfo(source, "zip", reason=str(exc))
    except (OSError, zipfile.BadZipFile) as exc:
        return SourceInfo(source, "zip", reason=f"the zip could not be read: {exc}")
    return SourceInfo(
        source, "zip", version, project_root, len(members), total, reason
    )


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------
def _inside(target: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(target.resolve())
        return True
    except (OSError, ValueError):
        return False


def _target_ready(target: Path) -> None:
    if not target.exists():
        return
    if not target.is_dir():
        raise SourceError(f"the target is not a folder: {target}")
    try:
        if any(target.iterdir()):
            raise SourceError(f"the target folder is not empty: {target}")
    except OSError as exc:
        raise SourceError(f"the target folder cannot be read: {exc}") from exc


def extract(source: Path | str, target_dir: Path | str) -> Path:
    """Unpack a zip or copy a folder into ``target_dir``; return the project root.

    Every archive name is checked first.  A refused archive leaves the target
    untouched, not half written.
    """
    source_path = Path(source)
    target = Path(target_dir)
    info = inspect(source_path)
    if not info.usable:
        raise SourceError(info.reason or f"the source cannot be used: {source_path}")
    _target_ready(target)

    if info.kind == "zip":
        try:
            with zipfile.ZipFile(source_path) as archive:
                members = _validated_members(archive)
                target.mkdir(parents=True, exist_ok=True)
                for member, parts in members:
                    destination = target.joinpath(*parts)
                    if not _inside(target, destination):
                        raise SourceError(
                            f"the archive would write outside the target: {member.filename}"
                        )
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as reader, destination.open("wb") as writer:
                        shutil.copyfileobj(reader, writer)
        except SourceError:
            _remove_tree(target)
            raise
        except (OSError, zipfile.BadZipFile) as exc:
            _remove_tree(target)
            raise SourceError(f"the zip could not be unpacked: {exc}") from exc
        root = target.joinpath(*info.root.split("/")) if info.root else target
    else:
        target.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copytree(
                source_path, target, dirs_exist_ok=True, symlinks=False
            )
        except (OSError, shutil.Error) as exc:
            _remove_tree(target)
            raise SourceError(f"the folder could not be copied: {exc}") from exc
        root = target / info.root if info.root else target

    if not root.is_dir():
        raise SourceError(f"the project root is not a folder after extraction: {root}")
    return root


def _remove_tree(target: Path) -> None:
    """Remove what this call created; never a folder that held files before."""
    try:
        if target.is_dir():
            shutil.rmtree(target)
    except OSError:
        pass


# --------------------------------------------------------------------------
# The confirmation plan
# --------------------------------------------------------------------------
def _size_text(total: int) -> str:
    value = float(total)
    for unit in ("B", "kB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{total} B"


def _label(
    version: str,
    current: str,
    relation: str,
    root: Path,
    files: int,
    total: int,
) -> str:
    running = current.strip() or "unknown"
    if relation == "newer":
        head = f"update to {version} from {running}"
    elif relation == "equal":
        head = f"rebuild {version} from {running}"
    elif relation == "older":
        head = f"install {version} instead of {running}"
    else:
        head = f"install {version}; the running version is unknown"
    return (
        f"{head} ({relation}); build {root} "
        f"({files} files, {_size_text(total)}) y/n"
    )


def plan_update(current_version: str, source_root: Path | str) -> UpdatePlan:
    """The confirmation facts for building the source at ``source_root``.

    Equal and older sources are allowed, and the label says which they are so
    the dialog never presents an old tree as a new engine.
    """
    source_path = Path(source_root)
    info = inspect(source_path)
    if not info.usable:
        raise SourceError(info.reason or f"the source cannot be used: {source_path}")
    if not info.version:
        raise SourceError(f"the source has no readable version: {source_path}")
    root = source_path / info.root if info.root else source_path
    relation = _relation(current_version, info.version)
    current = str(current_version or "").strip()
    return UpdatePlan(
        version=info.version,
        current_version=current,
        relation=relation,
        root=root,
        files=info.files,
        bytes=info.bytes,
        label=_label(info.version, current, relation, root, info.files, info.bytes),
    )


__all__ = [
    "RESERVED_NAMES",
    "SourceError",
    "SourceInfo",
    "UpdatePlan",
    "extract",
    "inspect",
    "plan_update",
    "read_source_version",
]
