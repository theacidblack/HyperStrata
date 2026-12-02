"""LAB section: refresh tick, the hyperlab command and run logs."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab.tokens import palette
from ...report import KvRow, Section
from ...store import SettingsStore
from . import ops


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
        state = self.shim()
        word = state.word
        tail = "P installs" if not state.installed else "P removes"
        return f"{word}   {tail}"

    def reload(self) -> None:
        values = self.store.values
        defaults = self.store.defaults()
        state = self.shim()
        rows = {
            "settings-lab-tick": (
                f"{values.tick} s   T changes   default {defaults.tick} s"
                f"   saved in {self.store.config_file.name}"
            ),
            "settings-lab-theme": (
                f"{values.theme}  ({palette.ACCENT_NAMES.get(values.theme, '')})"
                f"   enter to pick, {len(palette.THEME_ORDER)} themes"
                f"   default {defaults.theme}"
                f"   saved in {self.store.config_file.name}"
            ),
            "settings-lab-paths": (
                f"7 paths   E edits   saved in {self.store.config_file.name}"
                "   restart the server to use new paths"
            ),
            "settings-lab-command": f"{state.word}   P {'removes' if state.installed else 'installs'}",
            "settings-lab-logs": (
                f"{'on' if values.run_logs else 'off'}"
                f"   L toggles; off keeps no file after a run   default "
                f"{'on' if defaults.run_logs else 'off'}"
                f"   saved in {self.store.config_file.name}"
            ),
            "settings-lab-boot": (
                f"{'on' if values.boot_anim else 'off'}"
                f"   enter toggles; on shows the boot card at start   default "
                f"{'on' if defaults.boot_anim else 'off'}"
                f"   applied at next start"
            ),
            "settings-lab-keep": (
                f"{'on' if values.keep_running else 'off'}"
                f"   enter toggles; on leaves the engine running after the lab closes"
                f"   default {'on' if defaults.keep_running else 'off'}"
                f"   applied when the lab closes"
            ),
            "settings-lab-defaults": (
                "Z restores   settings and build choices, backup first"
                "   keeps models, launchers and logs"
            ),
        }
        for row_id, value in rows.items():
            try:
                self.query_one(f"#{row_id}", Static).update(value)
            except Exception:  # noqa: BLE001 - not mounted yet
                continue
        note = state.reason if not state.installed and state.reason else ""
        try:
            self.query_one("#settings-lab-note", Static).update(note)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass


__all__ = ["LabPanel"]
