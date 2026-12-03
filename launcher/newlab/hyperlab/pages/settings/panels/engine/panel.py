"""ENGINE section: the installed binary, its copies and every engine action.

The facts come first (path, date, size, version, kept copies).  The rows under
them are the actions the hidden keys used to hold: check, update, build,
versions and restore.  Each one names where it goes and what it saves before
it touches the file.
"""

from __future__ import annotations

from datetime import datetime

from textual.app import ComposeResult
from textual.widgets import Static

from ...report import KvRow, Section
from hyperlab.services import engines
from ...install import EngineUpdater, Probe

CATEGORY = "engine"


class EnginePanel(Section):
    def __init__(
        self, updater: EngineUpdater, default_engine: str = ""
    ) -> None:
        super().__init__("Engine", category=CATEGORY)
        self.updater = updater
        self.default_engine = str(default_engine or "")
        self.probe: Probe | None = None
        self.message = ""

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield KvRow("path", "-", value_id="settings-engine-path")
        yield KvRow("built", "-", value_id="settings-engine-built")
        yield KvRow("size", "-", value_id="settings-engine-size")
        yield KvRow("version", "-", value_id="settings-engine-version")
        yield KvRow("kept", "-", value_id="settings-engine-kept")
        yield KvRow("check", "-", value_id="settings-engine-probe", kind="action")
        yield KvRow("update", "-", value_id="settings-engine-update", kind="action")
        yield KvRow("build", "-", value_id="settings-engine-build", kind="action")
        yield KvRow("versions", "-", value_id="settings-engine-versions", kind="action")
        yield KvRow("restore", "-", value_id="settings-engine-restore", kind="danger")
        yield Static("", id="settings-engine-note", classes="note", markup=False)

    def keep_count(self) -> int:
        try:
            return int(engines.get_keep(self.updater.lab))
        except Exception:  # noqa: BLE001 - a damaged registry is not a page error
            return int(engines.DEFAULT_KEEP)

    def path_note(self) -> str:
        if not self.default_engine:
            return f"saved in {self.updater.lab.settings_file.name}"
        if str(self.updater.lab.engine_file) == self.default_engine:
            return f"default - saved in {self.updater.lab.settings_file.name}"
        return (
            f"changed from default - saved in {self.updater.lab.settings_file.name}"
        )

    def version_text(self) -> str:
        if self.probe is None:
            return "not checked"
        if not self.probe.ok:
            return "check failed"
        return self.probe.version or "no version line"

    def row_texts(self) -> dict[str, tuple[str, str]]:
        engine = self.updater.lab.engine_file
        built = "-"
        size = "-"
        if engine.is_file():
            stat = engine.stat()
            built = datetime.fromtimestamp(stat.st_mtime).strftime("%d %b %Y %H:%M")
            size = f"{stat.st_size / (1024 * 1024):.1f} MB"
        version_note = "enter runs --version on the installed file"
        if self.probe is not None:
            version_note = self._probe_note() or version_note
        return {
            "settings-engine-path": (str(engine), self.path_note()),
            "settings-engine-built": (built, "from the file's timestamp"),
            "settings-engine-size": (size, ""),
            "settings-engine-version": (self.version_text(), version_note),
            "settings-engine-kept": (
                str(self.keep_count()),
                "older copies in backup - enter opens the list",
            ),
            "settings-engine-probe": (
                "run --version",
                "reads the installed file; the keys never wait on it",
            ),
            "settings-engine-update": (
                "install a built engine",
                "asks for a file or folder; the present engine is backed up first",
            ),
            "settings-engine-build": (
                "from a source folder",
                "opens Build; the current engine is saved first",
            ),
            "settings-engine-versions": (
                "open the engine list",
                "restore or remove a saved copy",
            ),
            "settings-engine-restore": (
                "newest backup",
                "asks first; replaces the present engine",
            ),
        }

    def _probe_note(self) -> str:
        if self.probe is None:
            return ""
        if not self.probe.ok:
            return f"probe: {self.probe.reason}"
        return self.probe.label

    def section_note(self) -> str:
        return self.message or self._probe_note()

    def reload(self) -> None:
        for row_id, (value, note) in self.row_texts().items():
            try:
                row = self.query_one(f"#{row_id}", Static).parent
            except Exception:  # noqa: BLE001 - not mounted yet
                continue
            if isinstance(row, KvRow):
                row.set_value(value, note)
        try:
            self.query_one("#settings-engine-note", Static).update(self.section_note())
        except Exception:  # noqa: BLE001 - not mounted yet
            pass


__all__ = ["CATEGORY", "EnginePanel"]
