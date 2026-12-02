"""The RUN section: lane, VRAM, context, KV and the run state."""

from __future__ import annotations

from textual.app import ComposeResult

from hyperlab import catalog

from hyperlab.components import KvRow, Section


class RunSummaryPanel(Section):
    ROWS = (
        ("lane", "stat-lane"),
        ("vram", "stat-vram"),
        ("context", "stat-context"),
        ("kv", "stat-kv"),
        ("state", "stat-state"),
    )

    def __init__(self, **kwargs) -> None:
        super().__init__("Run", **kwargs)
        self._rows: dict[str, KvRow] = {}

    def compose(self) -> ComposeResult:
        yield self.header()
        for label, row_id in self.ROWS:
            row = KvRow(label, "", value_id=row_id)
            self._rows[row_id] = row
            yield row

    def set_value(self, row_id: str, value: str) -> None:
        row = self._rows.get(row_id)
        if row is not None:
            row.set_value(value)

    def reload(self) -> None:
        lab = getattr(self.app, "lab_paths", None)
        build = catalog.load_build(lab)
        models, _ = catalog.load_models(lab)
        model = models[0] if models else None

        lane = catalog.lane_text(build.lane) if build.exists else ""
        self.set_value("stat-lane", lane or "not built")
        self.set_value("stat-vram", "not read")
        self.set_value("stat-context", model.context if model else "")
        self.set_value("stat-kv", model.kv if model else "")
        server = getattr(self.app, "server", None)
        state = ""
        try:
            state = str(server.status_word()) if server is not None else ""
        except Exception:  # noqa: BLE001 - a missing service is not a crash
            state = ""
        self.set_value("stat-state", state.lower() or "stopped")
