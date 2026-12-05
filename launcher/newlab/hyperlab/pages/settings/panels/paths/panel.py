"""FILES section: the seven lab paths, one row each.

Every row shows the path the lab really uses.  Enter on a row opens the paths
form with that field focused; ``e`` opens it at the first field.  The form
validates before it closes, so a refused value never loses the other six.
"""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.widgets import Static

from ...report import KvRow, Section
from ...store import PATH_KEYS, SettingsStore

CATEGORY = "files"

#: One row label and the fact it carries.  Labels stay within 12 cells.
PATH_ROWS: tuple[tuple[str, str, str], ...] = (
    ("lab home", "lab_home", "the folder that holds settings, logs, runs and backups"),
    ("models file", "models_file", "the model list the lab and the server read"),
    ("build file", "build_file", "the saved build choices"),
    ("engine file", "engine_file", "the engine the server starts"),
    ("logs folder", "logs_dir", "one log for each run and build"),
    ("run folder", "run_dir", "one run config for each model"),
    ("backups", "backup_dir", "engine, reset and defaults copies"),
)


class PathsPanel(Section):
    def __init__(self, store: SettingsStore) -> None:
        super().__init__("Files", category=CATEGORY)
        self.store = store

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield KvRow(
            "all paths", "-", value_id="settings-lab-paths", kind="action"
        )
        for label, _key, _role in PATH_ROWS:
            yield KvRow(
                label,
                "-",
                value_id=f"settings-path-{_key}",
                kind="action",
            )
        yield Static("", id="settings-paths-note", classes="note", markup=False)

    def row_ids(self) -> list[str]:
        return ["settings-lab-paths"] + [
            f"settings-path-{key}" for _label, key, _role in PATH_ROWS
        ]

    def path_text(self, key: str) -> str:
        values = self.store.values
        return str(values.as_dict().get(key, "") or "")

    def note_text(self, key: str, role: str) -> str:
        """The row's one fact; a default is only worth a word when it moved."""
        default = str(self.store.defaults().as_dict().get(key, "") or "")
        current = self.path_text(key)
        if str(current) == default:
            return role
        return f"{role} - changed from default"

    def row_texts(self) -> dict[str, tuple[str, str]]:
        out: dict[str, tuple[str, str]] = {
            "settings-lab-paths": (
                f"{len(PATH_ROWS)} paths",
                "one form for all seven; enter a row below to edit it alone",
            )
        }
        for label, key, role in PATH_ROWS:
            out[f"settings-path-{key}"] = (
                self.path_text(key),
                self.note_text(key, role),
            )
        return out

    def section_note(self) -> str:
        return (
            f"stored in {self.store.config_file.name} - a new path applies to the "
            "next run; existing files stay where they are"
        )

    def reload(self) -> None:
        for row_id, (value, note) in self.row_texts().items():
            try:
                row = self.query_one(f"#{row_id}", Static).parent
            except Exception:  # noqa: BLE001 - not mounted yet
                continue
            if isinstance(row, KvRow):
                row.set_kind("action")
                row.set_value(value, note)
        try:
            self.query_one("#settings-paths-note", Static).update(self.section_note())
        except Exception:  # noqa: BLE001 - not mounted yet
            pass


__all__ = ["CATEGORY", "PATH_KEYS", "PATH_ROWS", "PathsPanel"]
