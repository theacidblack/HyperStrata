"""ENDPOINT section: the address and the run facts, values wrapping.

A missing value is left blank; a long path wraps under the value column and is
never cut at the label.  The run file is the newest real run config, never a
``.bak`` or a ``.tmp``.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab.components import KvRow, Section

from ...runfiles import run_log_path, shown_run_file

ROWS = (
    ("port", "server-port"),
    ("pid", "server-pid"),
    ("model", "server-model"),
    ("log", "server-log"),
    ("started", "server-started"),
    ("run file", "server-runfile"),
)


class EndpointPanel(Section):
    def __init__(self, service) -> None:
        super().__init__("Endpoint")
        self.service = service

    def compose(self) -> ComposeResult:
        yield self.header()
        yield KvRow("url", "http://127.0.0.1:8080", value_id="server-url")
        for label, row_id in ROWS:
            yield KvRow(label, "", value_id=row_id)

    def reload(self) -> None:
        snap = self.service.snapshot()
        lab = getattr(self.app, "lab_paths", None) or getattr(self.service, "lab", None)
        run = shown_run_file(lab, snap) if lab is not None else snap.run_file
        log = run_log_path(lab, run, snap) if lab is not None else snap.log_path
        url = f"http://127.0.0.1:{snap.port}"
        started = self.service.started_text()
        values = {
            "server-url": url,
            "server-port": str(snap.port),
            "server-pid": str(snap.pid) if snap.pid else "",
            "server-model": snap.model or "",
            "server-log": str(log) if log else "",
            "server-started": "" if started == "--" else started,
            "server-runfile": str(run) if run else "",
        }
        for row_id, value in values.items():
            try:
                self.query_one(f"#{row_id}", Static).update(value)
            except Exception:  # noqa: BLE001 - first frame may precede the row
                pass


__all__ = ["EndpointPanel", "ROWS"]
