"""The engine registry: engines.json, the keep count, backups and versions.

Ported from ``legacy/lab/engines.ps1`` for the data half.  The screens come
later; this layer is callable and tested now.

* ``engines.json`` holds ``{"keep": 5, "engines": [...]}``.  A damaged file
  falls back to its ``.bak``; a missing file is not damage.
* the keep count is clamped 1..20 on read and on write.
* a backup is a dated ``hyper-<yyyy-MM-dd-HHmm>.exe`` copy; pruning removes
  only files the lab made and never the active engine.
* ``probe_version`` runs ``hyper --version`` under a short timeout and caches
  the answer by path, size and write time, so a dead file cannot stall a page.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .. import platform
from . import catalog_store, update

DEFAULT_KEEP = 5
MIN_KEEP = 1
MAX_KEEP = 20
PROBE_TIMEOUT = 2.0

# A backup keeps the engine name and adds the engine suffix this host uses
# (``.exe`` on Windows, none elsewhere).  The optional suffix lets a backup
# copied from the other OS still list and prune.
_BACKUP_RE = re.compile(
    r"(?i)^hyper-[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{4}(?:\.[A-Za-z0-9]+)?$"
)
_LOOSE_RE = re.compile(r"(?i)^hyper-sm[0-9]+(?:\.[A-Za-z0-9]+)?$")


@dataclass(frozen=True)
class EngineRow:
    id: str = ""
    file: str = ""
    label: str = ""
    version: str = ""
    built: str = ""
    size: int = 0
    sha256: str = ""
    arch: tuple[str, ...] = ()
    source: str = "this-pc"
    active: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "file": self.file,
            "label": self.label,
            "version": self.version,
            "built": self.built,
            "size": self.size,
            "sha256": self.sha256,
            "arch": list(self.arch),
            "source": self.source,
            "active": self.active,
        }


@dataclass(frozen=True)
class EngineState:
    keep: int = DEFAULT_KEEP
    rows: list[dict[str, Any]] = field(default_factory=list)
    status: str = ""


@dataclass(frozen=True)
class VersionInfo:
    version: str = ""
    arch: tuple[str, ...] = ()
    cached: bool = False
    error: str = ""
    build: str = ""  # the binary's HYPER_BUILD_ID line: UTC configure time + commit sha


_PROBE_CACHE: dict[tuple[str, int, int], VersionInfo] = {}


def clamp_keep(value: Any) -> int:
    """The keep count, always 1..20."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return DEFAULT_KEEP
    return max(MIN_KEEP, min(MAX_KEEP, number))


def engines_file(lab: Any) -> Path:
    return Path(lab.engines_file)


def _arch_list(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return ()
    out: list[str] = []
    for item in value:
        digits = re.sub(r"[^0-9]", "", str(item or ""))
        if digits and digits not in out:
            out.append(digits)
    return tuple(out)


def normalize_row(raw: Any) -> dict[str, Any]:
    """One row with every field the screens read, a damaged field a default."""
    if not isinstance(raw, dict):
        return EngineRow().as_dict()
    return EngineRow(
        id=str(raw.get("id") or ""),
        file=str(raw.get("file") or ""),
        label=str(raw.get("label") or ""),
        version=str(raw.get("version") or ""),
        built=str(raw.get("built") or ""),
        size=_int(raw.get("size")),
        sha256=str(raw.get("sha256") or ""),
        arch=_arch_list(raw.get("arch")),
        source=str(raw.get("source") or "this-pc"),
        active=bool(raw.get("active")),
    ).as_dict()


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def load_state(lab: Any) -> EngineState:
    """Read engines.json, falling back to .bak; a missing file is not damage."""
    path = engines_file(lab)
    state = catalog_store.read_json_state(path)
    source = state.json if state.ok else None
    status = f"{path.name}" if state.ok else ""
    if source is None:
        backup = catalog_store.read_json_state(path.with_name(path.name + ".bak"))
        if backup.ok:
            source = backup.json
            status = f"{path.name} (from .bak)"
    if not isinstance(source, dict):
        return EngineState(DEFAULT_KEEP, [], status or f"missing: {path.name}")
    keep = clamp_keep(source.get("keep", DEFAULT_KEEP))
    rows: list[dict[str, Any]] = []
    raw_rows = source.get("engines")
    if isinstance(raw_rows, list):
        rows = [normalize_row(row) for row in raw_rows if isinstance(row, dict)]
    return EngineState(keep, rows, status or f"{len(rows)} engine(s) from {path.name}")


def save_state(
    lab: Any, keep: int, rows: Iterable[dict[str, Any]]
) -> Path | catalog_store.WriteFailure:
    path = engines_file(lab)
    payload = {
        "keep": clamp_keep(keep),
        "engines": [normalize_row(row) for row in rows],
    }
    try:
        catalog_store.atomic_write(path, json.dumps(payload, indent=2) + "\n")
    except OSError as exc:
        return catalog_store.write_failure(path, "the engine list", exc)
    return path


def get_keep(lab: Any) -> int:
    return clamp_keep(load_state(lab).keep)


def set_keep(lab: Any, value: Any) -> int:
    keep = clamp_keep(value)
    state = load_state(lab)
    save_state(lab, keep, state.rows)
    return keep


def _is_active(lab: Any, row: dict[str, Any]) -> bool:
    engine = str(getattr(lab, "engine_file", "") or "")
    if not engine:
        return bool(row.get("active"))
    return str(row.get("file") or "").lower() == engine.lower()


def active(lab: Any) -> dict[str, Any] | None:
    """The active row: the one that names the installed engine path."""
    state = load_state(lab)
    for row in state.rows:
        if _is_active(lab, row):
            return row
    for row in state.rows:
        if row.get("active"):
            return row
    engine = Path(str(getattr(lab, "engine_file", "") or ""))
    if str(engine) and engine.is_file():
        return _row_from_file(lab, engine)
    return None


def list_engines(lab: Any) -> list[dict[str, Any]]:
    """One row per engine file on disk, active first, newest build first."""
    state = load_state(lab)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in state.rows:
        path = str(row.get("file") or "")
        if not path or not Path(path).is_file():
            continue
        key = path.lower()
        if key in seen:
            continue
        seen.add(key)
        row = dict(row)
        row["active"] = _is_active(lab, row)
        if not row.get("label"):
            row["label"] = Path(path).stem
        rows.append(row)
    for row in _store_rows(lab):
        key = str(row.get("file") or "").lower()
        if not key or key in seen:
            continue
        seen.add(key)
        rows.append(dict(row))
    for path in _files_on_disk(lab):
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        rows.append(_row_from_file(lab, path))
    rows.sort(key=lambda row: (not row.get("active"), str(row.get("built") or ""), str(row.get("file") or "")))
    return rows


def _store_rows(lab: Any) -> list[dict[str, Any]]:
    """The kept-engine store's entries as rows, one per binary it holds."""
    home = str(getattr(lab, "lab_home", "") or "")
    if not home:
        return []
    try:
        entries = update.EngineStore(home).entries()
    except (update.UpdateError, OSError):
        return []
    rows: list[dict[str, Any]] = []
    for entry in entries:
        binary = _exe_in(entry.path)
        if binary is None:
            continue
        row = EngineRow(
            id=entry.id,
            file=str(binary),
            label=f"hyper {entry.version}",
            version=str(entry.version),
            built=entry.built,
            source="store",
            active=entry.current,
        ).as_dict()
        try:
            row["size"] = binary.stat().st_size
        except OSError:
            pass
        rows.append(row)
    return rows


def _files_on_disk(lab: Any) -> list[Path]:
    out: dict[str, Path] = {}
    engine = str(getattr(lab, "engine_file", "") or "")
    if engine and Path(engine).is_file():
        out[engine.lower()] = Path(engine)
    folder = Path(str(getattr(lab, "backup_dir", "") or ""))
    if folder.is_dir():
        try:
            for item in folder.iterdir():
                if item.is_file() and (_BACKUP_RE.match(item.name) or _LOOSE_RE.match(item.name)):
                    out[str(item).lower()] = item
        except OSError:
            pass
    return [out[key] for key in sorted(out)]


def _row_from_file(lab: Any, path: Path) -> dict[str, Any]:
    row = EngineRow(
        file=str(path),
        label=path.stem,
        source="rollback" if _BACKUP_RE.match(path.name) else "this-pc",
        active=_is_active(lab, {"file": str(path)}),
    ).as_dict()
    try:
        stat = path.stat()
        row["size"] = stat.st_size
        row["built"] = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%dT%H:%M:%SZ")
    except OSError:
        pass
    return row


def add_row(
    lab: Any,
    path: str | Path,
    source: str = "this-pc",
    arch: Iterable[str] = (),
    version: str = "",
    *,
    probe: bool = True,
) -> dict[str, Any] | None:
    """Add or update the row for one engine file; no file gets two rows.

    ``probe=False`` never starts the engine: a file a build just wrote gets its
    row from its name, size and time, and ``--version`` waits for the screen.
    """
    target = Path(str(path or ""))
    if not target.is_file():
        return None
    full = str(target)
    state = load_state(lab)
    row: dict[str, Any] | None = None
    for current in state.rows:
        if str(current.get("file") or "").lower() == full.lower():
            row = current
            break
    if row is None:
        row = _row_from_file(lab, target)
        state.rows.append(row)
    archs = _arch_list(list(arch))
    if archs:
        row["arch"] = list(archs)
    if version:
        row["version"] = version
        row["label"] = f"hyper {version}"
    elif not row.get("version") and probe:
        info = probe_version(full)
        if info.version:
            row["version"] = info.version
            row["label"] = f"hyper {info.version}"
            if info.build:
                row["build"] = info.build
                row["label"] = f"hyper {info.version} [{info.build}]"
        if info.arch and not row.get("arch"):
            row["arch"] = list(info.arch)
    elif not row.get("label"):
        row["label"] = Path(full).stem
    if source:
        row["source"] = source
    row["active"] = _is_active(lab, row)
    if row["active"]:
        for other in state.rows:
            if other is not row:
                other["active"] = False
    save_state(lab, state.keep, state.rows)
    return row


def set_active(lab: Any, ident: str | Path) -> dict[str, Any] | None:
    """Mark one row active and every other row not; a path or an id is accepted."""
    want = str(ident or "")
    if not want:
        return None
    state = load_state(lab)
    hit: dict[str, Any] | None = None
    is_path = Path(want).is_file()
    for row in state.rows:
        match = str(row.get("file") or "").lower() == want.lower() if is_path else row.get("id") == want
        if match:
            hit = row
        row["active"] = False
    if hit is None:
        return None
    hit["active"] = True
    save_state(lab, state.keep, state.rows)
    return hit


def backup_engine(
    lab: Any,
    exe: str | Path | None = None,
    log_file: str | Path | None = None,
    stamp: str = "",
) -> Path | None:
    """Copy the engine a build is about to replace to a dated backup."""
    source = Path(str(exe or getattr(lab, "engine_file", "") or ""))
    if not source.is_file():
        return None
    folder = Path(str(getattr(lab, "backup_dir", "") or source.parent))
    try:
        folder.mkdir(parents=True, exist_ok=True)
        marker = stamp or datetime.now().strftime("%Y-%m-%d-%H%M")
        target = folder / f"hyper-{marker}{source.suffix or platform.binary_suffix()}"
        shutil.copyfile(source, target)
        if _sha256(source) != _sha256(target):
            target.unlink(missing_ok=True)
            return None
    except OSError as exc:
        if log_file:
            try:
                Path(log_file).open("a", encoding="utf-8").write(
                    f"[WARN] engine backup skipped: {exc}\n"
                )
            except OSError:
                pass
        return None
    try:
        add_row(lab, target, "rollback")
        prune(lab)
    except (OSError, catalog_store.CatalogUnreadable):
        pass
    return target


def restore_engine(lab: Any, source: str | Path) -> Path | None:
    """Copy one backup over the installed engine and mark it active."""
    origin = Path(str(source or ""))
    if not origin.is_file():
        return None
    engine = Path(str(getattr(lab, "engine_file", "") or ""))
    if not str(engine):
        return None
    try:
        engine.parent.mkdir(parents=True, exist_ok=True)
        temp = engine.with_name(engine.name + ".tmp")
        shutil.copyfile(origin, temp)
        os.replace(temp, engine)
    except OSError:
        return None
    row = add_row(lab, engine, "this-pc")
    if row is not None:
        set_active(lab, row.get("id") or str(engine))
    return engine


def _prunable(row: dict[str, Any]) -> bool:
    name = Path(str(row.get("file") or "")).name
    return bool(_BACKUP_RE.match(name) or (_LOOSE_RE.match(name) and row.get("source") == "chosen-cards"))


def prune(lab: Any) -> list[str]:
    """Keep the newest backups, never the active engine, oldest first."""
    state = load_state(lab)
    keep = clamp_keep(state.keep)
    engine = str(getattr(lab, "engine_file", "") or "").lower()
    kept: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for row in state.rows:
        path = str(row.get("file") or "")
        if path.lower() == engine:
            row["active"] = True
            kept.append(row)
            continue
        row["active"] = False
        if not Path(path).is_file():
            continue
        if not _prunable(row):
            kept.append(row)
            continue
        candidates.append(row)
    candidates.sort(key=lambda row: str(row.get("built") or ""))
    excess = len(candidates) - keep
    removed: list[str] = []
    for index, row in enumerate(candidates):
        if index < excess:
            try:
                Path(str(row.get("file"))).unlink()
                removed.append(str(row.get("file")))
                continue
            except OSError:
                pass
        kept.append(row)
    if removed:
        save_state(lab, keep, kept)
    return removed


def probe_version(
    path: str | Path,
    timeout: float = PROBE_TIMEOUT,
    runner: Callable[[Sequence[str], float], tuple[int, bytes, bytes]] | None = None,
) -> VersionInfo:
    """Run ``hyper --version`` once per file version; a dead file cannot stall."""
    target = Path(str(path or ""))
    try:
        stat = target.stat()
    except OSError:
        return VersionInfo(error="the file does not exist")
    if not target.is_file():
        return VersionInfo(error="the file does not exist")
    key = (str(target).lower(), stat.st_size, int(stat.st_mtime))
    cached = _PROBE_CACHE.get(key)
    if cached is not None:
        return VersionInfo(cached.version, cached.arch, True, cached.error, cached.build)
    text = ""
    error = ""
    try:
        if runner is None:
            flags = 0
            if platform.is_windows():
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            completed = subprocess.run(
                [str(target), "--version"],
                capture_output=True,
                timeout=timeout,
                creationflags=flags,
            )
            stdout, stderr = completed.stdout, completed.stderr
        else:
            _code, stdout, stderr = runner([str(target), "--version"], timeout)
        text = (stdout or b"").decode("utf-8", errors="replace")
        if not text:
            text = (stderr or b"").decode("utf-8", errors="replace")
        if not text.strip():
            error = "the engine did not answer --version"
    except subprocess.TimeoutExpired:
        error = f"the engine did not answer --version within {timeout:.0f} s"
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        error = f"the engine could not be asked for its version: {_one_line(exc)}"
    version = ""
    build = ""
    arch: tuple[str, ...] = ()
    for line in text.splitlines():
        match = re.match(r"^\s*hyper\s+(\S+)\s*$", line)
        if match:
            version = match.group(1)
        match = re.match(r"^\s*build\s+(\S+)\s*$", line)
        if match:
            build = match.group(1)
        match = re.match(r"^\s*cuda arch ([0-9;,\s]+?)\s*$", line)
        if match:
            arch = _arch_list([part for part in re.split(r"[;,]", match.group(1)) if part.strip()])
    info = VersionInfo(version, arch, False, error, build)
    if len(_PROBE_CACHE) > 64:
        _PROBE_CACHE.clear()
    _PROBE_CACHE[key] = info
    return info


def _one_line(value: Any, limit: int = 160) -> str:
    text = " ".join(str(value).split())
    return text[:limit]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: str | Path) -> dict[str, Any]:
    """Name, size, SHA-256 and build time for one engine file."""
    target = Path(str(path or ""))
    out: dict[str, Any] = {
        "path": str(target),
        "size": 0,
        "sha256": "",
        "short": "",
        "built": "",
        "ok": False,
    }
    try:
        stat = target.stat()
    except OSError:
        return out
    if not target.is_file():
        return out
    out["size"] = stat.st_size
    out["built"] = datetime.fromtimestamp(stat.st_mtime).strftime("%d %b %Y %H:%M")
    out["ok"] = True
    try:
        out["sha256"] = _sha256(target)
        out["short"] = out["sha256"][:8]
    except OSError:
        pass
    return out


def _exe_in(folder: Path) -> Path | None:
    names = (platform.engine_name("windows"), platform.engine_name("linux"))
    relatives = (*names, *(f"build/{name}" for name in names))
    for relative in relatives:
        candidate = folder / relative
        if candidate.is_file():
            return candidate
    return None


def find_target(path: str | Path) -> tuple[str, Path | None, str]:
    """What the lab was given: an engine file, a source tree, a zip or none."""
    text = str(path or "").strip().strip('"').strip("'")
    if not text:
        return "none", None, "no path was given"
    target = Path(text).expanduser()
    if target.is_file():
        if target.suffix.lower() == ".zip":
            return "zip", target, ""
        return "file", target, ""
    if not target.is_dir():
        return "none", None, f"the path does not exist: {target}"
    current = target
    for depth in range(4):
        exe = _exe_in(current)
        if (current / "CMakeLists.txt").is_file():
            note = ""
            if exe is not None:
                note = (
                    f"this source folder also holds a built engine at {exe.name}; "
                    f"the source is what will build"
                )
            return "source", current, note
        if exe is not None:
            return "file", exe, ""
        try:
            children = [
                item
                for item in current.iterdir()
                if item.is_dir() and item.name != "__MACOSX"
            ]
        except OSError:
            children = []
        if depth < 3 and len(children) == 1:
            current = children[0]
            continue
        break
    return "none", None, f"no CMakeLists.txt and no hyper engine in {target}"


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def extract_zip(lab: Any, archive: str | Path) -> tuple[Path | None, str]:
    """Unpack a zip under the lab home; never inside the source tree."""
    target = Path(str(archive or ""))
    if not target.is_file():
        return None, "the zip does not exist"
    base = Path(str(getattr(lab, "lab_home", "") or "")) / "updates"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = base / stamp
    counter = 2
    while dest.exists():
        dest = base / f"{stamp}-{counter}"
        counter += 1
    dev_root = Path(str(getattr(lab, "dev_root", "") or ""))
    if str(dev_root) and _inside(dest, dev_root):
        return None, "the update would unpack inside the source tree; choose another lab folder"
    try:
        base.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target) as handle:
            handle.extractall(dest)
    except (OSError, zipfile.BadZipFile) as exc:
        shutil.rmtree(dest, ignore_errors=True)
        return None, f"the zip was not unpacked: {_one_line(exc)}"
    return dest, ""


def engine_changes(
    engine_dir_or_arch: Any = None,
    *,
    dev_root: Any = None,
    exe_dir: Any = None,
    arch: Any = None,
) -> list[dict[str, Any]]:
    """One engine's shipped changes, from its UPDATES.md.

    Accepts an arch name, an engine folder, the engine binary, or a lab.
    Delegates to :mod:`hyperlab.services.update`, which owns the parse.
    """
    return update.engine_changes(
        engine_dir_or_arch, dev_root=dev_root, exe_dir=exe_dir, arch=arch
    )


def changes_since(
    engine: Any,
    seen_version: Any,
    *,
    dev_root: Any = None,
    exe_dir: Any = None,
    arch: Any = None,
) -> list[dict[str, Any]]:
    """The engine's entries newer than ``seen_version`` (everything above it)."""
    return update.changes_since(
        engine, seen_version, dev_root=dev_root, exe_dir=exe_dir, arch=arch
    )


def parse_updates_text(text: Any) -> list[dict[str, Any]]:
    """Parse one UPDATES.md body; see :func:`hyperlab.services.update`."""
    return update.parse_updates_text(text)


def install_change_notes(
    lab: Any,
    origin: Any = None,
    install: Any = None,
) -> list[str]:
    """``"<arch> <version>: <item>"`` lines for every engine an install ships.

    The dev tree's ``src/hyper/arch/<arch>/UPDATES.md`` files are the record
    when the lab knows its dev root; otherwise the neighbourhood of the
    chosen file or the installed binary is read. Empty when no engine
    ships a changes file.
    """
    notes: list[str] = []
    dev_root = str(getattr(lab, "dev_root", "") or "")
    if dev_root:
        arch_root = Path(dev_root) / "src" / "hyper" / "arch"
        if arch_root.is_dir():
            try:
                folders = sorted(
                    item for item in arch_root.iterdir() if item.is_dir()
                )
            except OSError:
                folders = []
            for folder in folders:
                for note in update.change_notes(update.engine_changes(folder)):
                    notes.append(f"{folder.name} {note}")
    if notes:
        return notes
    for candidate in (origin, install):
        if candidate:
            found = update.change_notes(update.engine_changes(candidate))
            if found:
                return found
    return []


def _write_install_note(
    lab: Any,
    source: Path,
    install: Path,
    identity: dict[str, Any],
    info: VersionInfo,
    backup: Path | None,
    change_notes: Iterable[str] = (),
) -> None:
    folder = Path(str(getattr(lab, "lab_home", "") or ""))
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = (
        f"{stamp}  installed {source.name} ({identity['size']} bytes, "
        f"built {identity['built'] or 'unknown'}) sha-256 {identity['sha256'] or '(unreadable)'} "
        f"version {info.version or 'unknown'} -> {install}"
    )
    if backup is not None:
        line += f"; the previous engine is {backup.name}"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "engine-install.txt").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            for note in change_notes:
                handle.write(f"  changes: {note}\n")
    except OSError:
        pass


def install_engine(
    lab: Any,
    source: str | Path,
    sha: str = "",
) -> tuple[bool, str, Path | None]:
    """Back up the installed engine, hash-check the copy, install, note, probe."""
    origin = Path(str(source or ""))
    if not origin.is_file():
        return False, "that file does not exist", None
    install = Path(str(getattr(lab, "engine_file", "") or ""))
    if not str(install):
        return False, "the lab does not know where the engine goes", None
    try:
        same = install.is_file() and origin.resolve() == install.resolve()
    except OSError:
        same = False
    if same:
        return False, "that is the installed engine already", None
    identity = file_identity(origin)
    if sha and identity["sha256"] and not identity["sha256"].startswith(sha.lower()):
        return False, "the chosen file does not match the hash it was confirmed with", None
    backup: Path | None = None
    if install.is_file():
        backup = backup_engine(lab, install)
        if backup is None:
            return False, f"could not back up the present engine: {install}", None
    try:
        install.parent.mkdir(parents=True, exist_ok=True)
        temp = install.with_name(install.name + ".new")
        shutil.copy2(origin, temp)
        if not platform.is_windows():
            temp.chmod(0o755)
        copied = file_identity(temp)
        if identity["sha256"] and copied["sha256"] != identity["sha256"]:
            temp.unlink(missing_ok=True)
            return False, "the copy does not match the chosen engine's hash; nothing changed", None
        os.replace(temp, install)
        if not platform.is_windows():
            install.chmod(0o755)
    except OSError as exc:
        return False, f"the engine was not installed: {_one_line(exc)}", None
    info = probe_version(install)
    add_row(lab, install, "this-pc", info.arch, info.version)
    notes = install_change_notes(lab, origin, install)
    _write_install_note(lab, origin, install, identity, info, backup, notes)
    message = f"installed {origin.name} ({info.version or 'no version'})"
    if backup is not None:
        message += f"; the previous engine is in {backup.name}"
    if notes:
        message += "; changes: " + "; ".join(notes)
    return True, message, backup


def activate_engine(lab: Any, ident: str | Path) -> tuple[bool, str, Path | None]:
    """Make one listed engine the installed one; the file is copied, never moved."""
    want = str(ident or "")
    if not want:
        return False, "no engine was chosen", None
    for row in list_engines(lab):
        if str(row.get("id")) == want or str(row.get("file") or "").lower() == want.lower():
            if row.get("active"):
                return False, "that engine is active already", None
            return install_engine(lab, str(row.get("file") or ""))
    return False, "that engine is not in the list", None


def backup_rows(lab: Any) -> list[dict[str, Any]]:
    """The newest nine backups, numbered from 1, with version and active mark."""
    state = load_state(lab)
    folder = Path(str(getattr(lab, "backup_dir", "") or ""))
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in state.rows:
        path = Path(str(row.get("file") or ""))
        if not path.is_file():
            continue
        in_folder = False
        try:
            in_folder = bool(str(folder)) and path.parent.resolve() == folder.resolve()
        except OSError:
            in_folder = False
        if not in_folder and not (_BACKUP_RE.match(path.name) or _LOOSE_RE.match(path.name)):
            continue
        key = str(path).lower()
        if key in seen or key == str(getattr(lab, "engine_file", "")).lower():
            continue
        seen.add(key)
        rows.append(_backup_row(lab, path, row))
    for path in _files_on_disk(lab):
        if not folder.is_dir():
            break
        try:
            if path.parent.resolve() != folder.resolve():
                continue
        except OSError:
            continue
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        rows.append(_backup_row(lab, path, None))
    rows.sort(key=lambda item: str(item.get("built") or ""), reverse=True)
    out: list[dict[str, Any]] = []
    for index, row in enumerate(rows[:9], start=1):
        row = dict(row)
        path = Path(str(row.get("path") or row.get("file") or ""))
        info = probe_version(path)
        if info.version:
            row["version"] = info.version
        if info.arch and not row.get("arch"):
            row["arch"] = list(info.arch)
        row["probe_error"] = info.error
        row["number"] = index
        out.append(row)
    return out


def _backup_row(lab: Any, path: Path, row: dict[str, Any] | None) -> dict[str, Any]:
    row = dict(row or _row_from_file(lab, path))
    row["name"] = path.name
    row["path"] = str(path)
    row["file"] = str(path)
    row["active"] = _is_active(lab, row)
    return row


def restore_backup(lab: Any, index: int = 1) -> tuple[bool, str, Path | None]:
    """Save the present engine, then copy backup ``index`` over it."""
    rows = backup_rows(lab)
    if not rows:
        return False, "there is no engine backup to restore", None
    if index < 1 or index > len(rows):
        return False, f"backup {index} does not exist; {len(rows)} are saved", None
    chosen = rows[index - 1]
    install = Path(str(getattr(lab, "engine_file", "") or ""))
    if not str(install):
        return False, "the lab does not know where the engine goes", None
    if install.is_file() and backup_engine(lab, install) is None:
        return False, "the present engine could not be backed up", None
    try:
        install.parent.mkdir(parents=True, exist_ok=True)
        temp = install.with_name(install.name + ".restore")
        shutil.copy2(Path(str(chosen["path"])), temp)
        if not platform.is_windows():
            temp.chmod(0o755)
        os.replace(temp, install)
        if not platform.is_windows():
            install.chmod(0o755)
    except OSError as exc:
        return False, f"the backup was not restored: {_one_line(exc)}", None
    info = probe_version(install)
    add_row(lab, install, "this-pc", info.arch, info.version)
    return (
        True,
        f"restored {chosen['name']} ({info.version or 'no version'})",
        Path(str(chosen["path"])),
    )


def delete_engine(lab: Any, ident: str | Path) -> tuple[bool, str]:
    """Delete one listed engine file; never the active one, never the last."""
    want = str(ident or "")
    rows = list_engines(lab)
    hit: dict[str, Any] | None = None
    for row in rows:
        if str(row.get("id")) == want or str(row.get("file") or "").lower() == want.lower():
            hit = row
            break
    if hit is None:
        return False, "that engine is not in the list"
    engine = str(getattr(lab, "engine_file", "") or "").lower()
    if hit.get("active") or str(hit.get("file") or "").lower() == engine:
        return False, "this is the active engine; activate another one first"
    if len(rows) <= 1:
        return False, "that is the only engine in the list; keep one engine"
    path = Path(str(hit.get("file") or ""))
    try:
        if path.is_file():
            path.unlink()
    except OSError as exc:
        return False, f"the file was not deleted: {_one_line(exc)}"
    state = load_state(lab)
    keep = [
        row
        for row in state.rows
        if str(row.get("id")) != str(hit.get("id"))
        and str(row.get("file") or "").lower() != str(path).lower()
    ]
    save_state(lab, state.keep, keep)
    return True, f"deleted {path.name}"


def state_note(lab: Any) -> str:
    """The engines.json status, including the ``.bak`` fallback note."""
    return load_state(lab).status


__all__ = [
    "DEFAULT_KEEP",
    "EngineRow",
    "EngineState",
    "MAX_KEEP",
    "MIN_KEEP",
    "PROBE_TIMEOUT",
    "VersionInfo",
    "activate_engine",
    "active",
    "add_row",
    "backup_engine",
    "backup_rows",
    "changes_since",
    "clamp_keep",
    "engine_changes",
    "delete_engine",
    "engines_file",
    "extract_zip",
    "file_identity",
    "find_target",
    "get_keep",
    "install_change_notes",
    "install_engine",
    "list_engines",
    "load_state",
    "normalize_row",
    "parse_updates_text",
    "probe_version",
    "prune",
    "restore_backup",
    "restore_engine",
    "save_state",
    "set_active",
    "set_keep",
    "state_note",
]
