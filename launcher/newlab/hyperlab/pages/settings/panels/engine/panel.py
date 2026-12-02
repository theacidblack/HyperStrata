"""ENGINE section, as the old Settings page prints it."""

from __future__ import annotations

from datetime import datetime

from textual.app import ComposeResult
from textual.widgets import Static

from ...report import KvRow, Section, hint_line
from hyperlab.services import engines
from ...install import EngineUpdater, Probe


class EnginePanel(Section):
    def __init__(
        self, updater: EngineUpdater, default_engine: str = ""
    ) -> None:
        super().__init__("Engine")
        self.updater = updater
        self.default_engine = str(default_engine or "")
        self.probe: Probe | None = None
        self.message = ""

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield KvRow("path", "-", value_id="settings-engine-path")
        yield KvRow("built", "-", value_id="settings-engine-built")
        yield KvRow("size", "-", value_id="settings-engine-size")
        yield Static(
            hint_line("U", "install an engine file you built or trust", "Build is the normal path"),
            classes="hint-row",
        )
        yield Static(
            hint_line("F", "build from a source folder", "the current engine is saved first"),
            classes="hint-row",
        )
        yield KvRow("kept", "-", value_id="settings-engine-kept")
        yield Static("", id="settings-engine-note", classes="note")

    def reload(self) -> None:
        engine = self.updater.lab.engine_file
        built = "-"
        size = "-"
        if engine.is_file():
            stat = engine.stat()
            built = datetime.fromtimestamp(stat.st_mtime).strftime("%d %b %Y %H:%M")
            size = f"{stat.st_size / (1024 * 1024):.1f} MB"
        keep = engines.DEFAULT_KEEP
        try:
            keep = engines.get_keep(self.updater.lab)
        except Exception:  # noqa: BLE001 - a damaged registry is not a page error
            keep = engines.DEFAULT_KEEP
        path_text = str(engine)
        if self.default_engine:
            if path_text == self.default_engine:
                path_text += "   default"
            else:
                path_text += f"   changed; default {self.default_engine}"
        path_text += f"   saved in {self.updater.lab.settings_file.name}"
        values = {
            "settings-engine-path": path_text,
            "settings-engine-built": built,
            "settings-engine-size": size,
        }
        for row_id, value in values.items():
            try:
                self.query_one(f"#{row_id}", Static).update(value)
            except Exception:  # noqa: BLE001 - not mounted yet
                continue
        try:
            row = self.query_one("#settings-engine-kept", Static).parent
        except Exception:  # noqa: BLE001 - not mounted yet
            row = None
        if isinstance(row, KvRow):
            row.set_value(str(keep), "older copies kept in backup")
        try:
            self.query_one("#settings-engine-note", Static).update(
                self.message or self._probe_note()
            )
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    def _probe_note(self) -> str:
        if self.probe is None:
            return ""
        if not self.probe.ok:
            return f"probe: {self.probe.reason}"
        return self.probe.label


__all__ = ["EnginePanel"]
