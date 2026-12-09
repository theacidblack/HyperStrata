"""The durable run record: what the last server was, across a Lab restart.

``run/<id>.runtime.json`` is written atomically on every lifecycle transition
and read at boot.  It is a cache of the last known state, never the authority:
the port and the process decide.  Keeping it on disk means a Lab that crashed
can still name the model, the pid, the logs and the last failure when it opens
again (design.md 16.2-16.3).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

SCHEMA = 1
SUFFIX = ".runtime.json"


def runtime_path(run_dir: Path, run_id: str) -> Path:
    """The record a run id owns, under ``run/.runtime/``.

    It sits in a subfolder, not beside the run configs, because
    ``catalog.newest_run`` lists every file in the run folder and would name a
    record as the newest run (that module is outside this change's paths).
    """
    safe = "".join(
        char if char.isalnum() or char in "-_." else "_" for char in str(run_id)
    ).strip("._") or "run"
    return Path(run_dir) / ".runtime" / f"{safe}{SUFFIX}"


def write_record(run_dir: Path, record: dict[str, Any]) -> Path | None:
    """Write one record with an atomic replace; never raises into a transition."""
    run_id = str(record.get("launcher_id") or record.get("run_config") or "run")
    path = runtime_path(Path(run_dir), Path(run_id).stem)
    payload = dict(record)
    payload.setdefault("schema", SCHEMA)
    payload["updated_at"] = float(payload.get("updated_at") or time.time())
    temp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temp, path)
    except OSError:
        try:
            temp.unlink()
        except OSError:
            pass
        return None
    return path


def read_record(path: Path | None) -> dict[str, Any] | None:
    """One record, or None when it is missing, unreadable or the wrong schema."""
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict) or int(data.get("schema") or 0) != SCHEMA:
        return None
    return data


def records(run_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Every readable record, newest first."""
    found: list[tuple[float, Path, dict[str, Any]]] = []
    try:
        items = list((Path(run_dir) / ".runtime").glob(f"*{SUFFIX}"))
    except OSError:
        return []
    for path in items:
        record = read_record(path)
        if record is None:
            continue
        try:
            when = float(record.get("updated_at") or path.stat().st_mtime)
        except OSError:
            when = 0.0
        found.append((when, path, record))
    found.sort(key=lambda item: item[0], reverse=True)
    return [(path, record) for _when, path, record in found]


def latest_record(run_dir: Path) -> tuple[Path, dict[str, Any]] | None:
    rows = records(run_dir)
    return rows[0] if rows else None


def reconcile(
    run_dir: Path,
    *,
    pid_alive,
    port_holder,
    port_open,
    updated_at: float | None = None,
) -> str:
    """One sentence for the boot check of the newest record, or "".

    The record is a cache: a dead pid or a free port marks it stopped, and a
    live pid that still holds the port is left for the adoption path to take
    over.  A stranger on the port is never touched.  Never raises.
    """
    found = latest_record(run_dir)
    if found is None:
        return ""
    path, record = found
    pid = int(record.get("pid") or 0)
    port = int(record.get("port") or 0)
    try:
        alive = bool(pid and pid_alive(pid))
    except Exception:  # noqa: BLE001 - an unreadable pid is not a live one
        alive = False
    if alive:
        try:
            holder = port_holder(port) if port and port_open(port) else None
        except Exception:  # noqa: BLE001 - an unreadable holder is not ours
            holder = None
        if holder is not None and int(getattr(holder, "pid", 0) or 0) == pid:
            return ""
        record = dict(record)
        if holder is None:
            record["state"] = "recovering"
            record["last_error"] = (
                f"pid {pid} is alive but port {port} is free; it may still be starting"
            )
        else:
            record["state"] = "unresponsive"
            record["last_error"] = (
                f"pid {pid} is alive but port {port} is held by pid "
                f"{int(getattr(holder, 'pid', 0) or 0)}; it was left alone"
            )
        record["updated_at"] = float(updated_at or time.time())
        write_record(run_dir, record)
        return str(record["last_error"])
    if str(record.get("state") or "") in ("stopped", "failed", "cancelled"):
        return ""
    record = dict(record)
    exit_code = record.get("exit_code")
    record["state"] = "failed" if exit_code not in (None, 0) else "stopped"
    record["updated_at"] = float(updated_at or time.time())
    write_record(run_dir, record)
    model = str(record.get("model") or "the server")
    return f"the last server ({model}) is gone; its record is now {record['state']}"


__all__ = [
    "SCHEMA",
    "SUFFIX",
    "latest_record",
    "read_record",
    "reconcile",
    "records",
    "runtime_path",
    "write_record",
]
