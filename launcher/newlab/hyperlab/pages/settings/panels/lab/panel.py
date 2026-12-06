"""BEHAVIOUR section: how the lab looks and how it closes.

It holds the settings that change the lab itself, not a file: the refresh
period, the theme, run logs, the start card, the keep-running choice and the
``hyperlab`` command on PATH.  Paths have their own section; the destructive
choices live under Maintenance.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab.tokens import palette
from ...report import KvRow, Section
from ...store import SettingsStore
from . import ops

# The row's setting key(s) in the store, so a row can say it changed since
# load.  The command row is the shim on PATH, not a setting in the file.
CHANGED_KEYS = {
    "settings-lab-tick": ("tick",),
    "settings-lab-theme": ("theme",),
    "settings-lab-logs": ("run_logs",),
    "settings-lab-server-log": ("server_log",),
    "settings-lab-engine-log": ("engine_log",),
    "settings-lab-boot": ("boot_anim",),
    "settings-lab-keep": ("keep_running",),
}

CATEGORY = "behaviour"


class LabPanel(Section):
    def __init__(
        self,
        store: SettingsStore,
        *,
        path_value: str | None = None,
        bin_dir: str | None = None,
    ) -> None:
        super().__init__("Behaviour", category=CATEGORY)
        self.store = store
        self.path_value = path_value
        self.bin_dir = bin_dir

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield KvRow("refresh", "-", value_id="settings-lab-tick", kind="choice")
        yield KvRow("theme", "-", value_id="settings-lab-theme", kind="action")
        yield KvRow("run logs", "-", value_id="settings-lab-logs", kind="toggle")
        yield KvRow("server log", "-", value_id="settings-lab-server-log", kind="toggle")
        yield KvRow("engine log", "-", value_id="settings-lab-engine-log", kind="toggle")
        yield KvRow("boot screen", "-", value_id="settings-lab-boot", kind="toggle")
        yield KvRow("keep running", "-", value_id="settings-lab-keep", kind="toggle")
        yield KvRow("command", "-", value_id="settings-lab-command", kind="action")
        yield Static("", id="settings-lab-note", classes="note", markup=False)

    def shim(self) -> ops.ShimState:
        return ops.shim_state(self.bin_dir, self.path_value)

    def command_text(self) -> str:
        return self.shim().word

    def changed_mark(self, row_id: str) -> str:
        keys = CHANGED_KEYS.get(row_id, ())
        return "changed, not saved" if keys and self.store.is_changed(*keys) else ""

    def _note(self, row_id: str, *parts: str) -> str:
        """A row note: the changed marker first, then the facts about it."""
        words = [self.changed_mark(row_id), *parts]
        return " - ".join(part for part in words if part)

    def row_texts(self) -> dict[str, tuple[str, str]]:
        """Every row as ``value, note``: the value alone, the facts beside it."""
        values = self.store.values
        state = self.shim()
        command_note = (
            "on PATH - enter removes the command; the folder and PATH stay"
            if state.installed
            else (state.reason or "enter adds a hyperlab command to a folder on PATH")
        )
        return {
            "settings-lab-tick": (
                f"every {values.tick} s",
                self._note(
                    "settings-lab-tick",
                    "1 to 5 s; + and - step it",
                ),
            ),
            "settings-lab-theme": (
                f"{values.theme} - {palette.ACCENT_NAMES.get(values.theme, '')}",
                self._note(
                    "settings-lab-theme",
                    f"enter previews {len(palette.THEME_ORDER)} themes",
                ),
            ),
            "settings-lab-logs": (
                "on" if values.run_logs else "off",
                self._note(
                    "settings-lab-logs",
                    "each run writes one file; off keeps none",
                ),
            ),
            "settings-lab-server-log": (
                "on" if values.server_log else "off",
                self._note(
                    "settings-lab-server-log",
                    "writes the server's output and errors to logs/<run>.log under the lab home; off by default",
                ),
            ),
            "settings-lab-engine-log": (
                "on" if values.engine_log else "off",
                self._note(
                    "settings-lab-engine-log",
                    "writes the engine's own output to logs/<run>.engine.log and sets STRATA_DEV_LOG=1; also writes the server log; off by default",
                ),
            ),
            "settings-lab-boot": (
                "on" if values.boot_anim else "off",
                self._note(
                    "settings-lab-boot",
                    "the one-second card at start",
                ),
            ),
            "settings-lab-keep": (
                "on" if values.keep_running else "off",
                self._note(
                    "settings-lab-keep",
                    "on keeps the engine loaded and its memory in use after the lab closes",
                ),
            ),
            "settings-lab-command": (state.word, command_note),
        }

    def row_states(self) -> dict[str, tuple[str, str, str, bool | None]]:
        """``value, note, kind, on`` for the rows that carry a checkbox."""
        out: dict[str, tuple[str, str, str, bool | None]] = {}
        for row_id, (value, note) in self.row_texts().items():
            if row_id in (
                "settings-lab-logs",
                "settings-lab-server-log",
                "settings-lab-engine-log",
                "settings-lab-boot",
                "settings-lab-keep",
            ):
                out[row_id] = (value, note, "toggle", value == "on")
            elif row_id == "settings-lab-tick":
                out[row_id] = (value, note, "choice", None)
            else:
                out[row_id] = (value, note, "action", None)
        return out

    def section_note(self) -> str:
        """One line under the rows: where they are stored, and any refusal."""
        state = self.shim()
        parts = [f"stored in {self.store.config_file.name} - each change saves at once"]
        if not state.installed and state.reason:
            parts.append(state.reason)
        return " - ".join(parts)

    def reload(self) -> None:
        for row_id, (value, note, kind, on) in self.row_states().items():
            try:
                row = self.query_one(f"#{row_id}", Static).parent
            except Exception:  # noqa: BLE001 - not mounted yet
                continue
            if isinstance(row, KvRow):
                row.set_kind(kind, on)
                row.set_value(value, note)
        try:
            self.query_one("#settings-lab-note", Static).update(self.section_note())
        except Exception:  # noqa: BLE001 - not mounted yet
            pass


__all__ = ["CATEGORY", "CHANGED_KEYS", "LabPanel"]
