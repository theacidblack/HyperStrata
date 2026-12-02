"""LAB section: refresh tick, the hyperlab command and run logs."""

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
    "settings-lab-paths": ("lab_home", "models_file", "build_file", "engine_file", "logs_dir", "run_dir", "backup_dir"),
    "settings-lab-logs": ("run_logs",),
    "settings-lab-boot": ("boot_anim",),
    "settings-lab-keep": ("keep_running",),
    "settings-lab-defaults": ("tick", "theme", "run_logs", "boot_anim", "keep_running"),
}


class LabPanel(Section):
    def __init__(
        self,
        store: SettingsStore,
        *,
        path_value: str | None = None,
        bin_dir: str | None = None,
    ) -> None:
        super().__init__("Lab")
        self.store = store
        self.path_value = path_value
        self.bin_dir = bin_dir

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield KvRow("refresh", "-", value_id="settings-lab-tick")
        yield KvRow("theme", "-", value_id="settings-lab-theme")
        yield KvRow("paths", "-", value_id="settings-lab-paths")
        yield KvRow("command", "-", value_id="settings-lab-command")
        yield KvRow("run logs", "-", value_id="settings-lab-logs")
        yield KvRow("boot animation", "-", value_id="settings-lab-boot")
        yield KvRow("keep running on close", "-", value_id="settings-lab-keep")
        yield KvRow("defaults", "-", value_id="settings-lab-defaults")
        yield Static("", id="settings-lab-note", classes="note")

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
        """Every row as ``value, note``: the value alone, the facts beside it.

        The file name lives once, on the section's own note line, so no row
        repeats it and every value column stays short enough to read alone.
        """
        values = self.store.values
        defaults = self.store.defaults()
        state = self.shim()
        return {
            "settings-lab-tick": (
                f"{values.tick} s",
                self._note("settings-lab-tick", f"default {defaults.tick} s"),
            ),
            "settings-lab-theme": (
                f"{values.theme} ({palette.ACCENT_NAMES.get(values.theme, '')})",
                self._note(
                    "settings-lab-theme",
                    f"default {defaults.theme}",
                    f"{len(palette.THEME_ORDER)} themes",
                ),
            ),
            "settings-lab-paths": (
                "7 paths",
                self._note(
                    "settings-lab-paths",
                    "restart the server to use new paths",
                ),
            ),
            "settings-lab-command": (
                state.word,
                "on PATH" if state.installed else (state.reason or ""),
            ),
            "settings-lab-logs": (
                "on" if values.run_logs else "off",
                self._note(
                    "settings-lab-logs",
                    f"default {'on' if defaults.run_logs else 'off'}",
                    "off keeps no file after a run",
                ),
            ),
            "settings-lab-boot": (
                "on" if values.boot_anim else "off",
                self._note(
                    "settings-lab-boot",
                    f"default {'on' if defaults.boot_anim else 'off'}",
                    "applied at next start",
                ),
            ),
            "settings-lab-keep": (
                "on" if values.keep_running else "off",
                self._note(
                    "settings-lab-keep",
                    f"default {'on' if defaults.keep_running else 'off'}",
                    "applied when the lab closes",
                ),
            ),
            "settings-lab-defaults": (
                "shipped defaults",
                "backup first - keeps models, launchers and logs",
            ),
        }

    def section_note(self) -> str:
        """One line under the rows: where they are stored, and any refusal."""
        state = self.shim()
        parts = [f"stored in {self.store.config_file.name}"]
        if not state.installed and state.reason:
            parts.append(state.reason)
        return " - ".join(parts)

    def reload(self) -> None:
        for row_id, (value, note) in self.row_texts().items():
            try:
                row = self.query_one(f"#{row_id}", Static).parent
            except Exception:  # noqa: BLE001 - not mounted yet
                continue
            if isinstance(row, KvRow):
                row.set_value(value, note)
        try:
            self.query_one("#settings-lab-note", Static).update(self.section_note())
        except Exception:  # noqa: BLE001 - not mounted yet
            pass


__all__ = ["CHANGED_KEYS", "LabPanel"]
