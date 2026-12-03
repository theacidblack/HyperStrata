"""Settings editors: the lab paths form, a search prompt and a source prompt."""

from __future__ import annotations

from typing import Callable

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from hyperlab import platform

from .store import SettingsValues

FIELDS = (
    ("lab_home", "LAB HOME"),
    ("models_file", "MODELS FILE"),
    ("build_file", "BUILD FILE"),
    ("engine_file", "ENGINE FILE"),
    ("logs_dir", "LOGS FOLDER"),
    ("run_dir", "RUN FOLDER"),
    ("backup_dir", "BACKUP FOLDER"),
)

#: The one-line purpose shown beside each field label.
ROLES = {
    "lab_home": "settings, logs, runs and backups",
    "models_file": "the model list the lab reads",
    "build_file": "the saved build choices",
    "engine_file": "the engine the server starts",
    "logs_dir": "one log for each run",
    "run_dir": "one run config for each model",
    "backup_dir": "engine, reset and defaults copies",
}

#: A validator returns ``(key, sentence)``; an empty key means accepted.
Validator = Callable[[dict[str, str]], "tuple[str, str]"]

_INPUT_CSS = """
    .settings-form {
        width: 84;
        height: auto;
        max-height: 32;
        padding: $space-2 $space-3;
        background: $surface-container-high;
        border: $shape-hard $outline;
    }
    .settings-title {
        color: $on-surface;
        text-style: bold;
        margin-bottom: $space-1;
    }
    .settings-label {
        color: $on-surface-variant;
        margin-top: $space-1;
    }
    .settings-hint {
        color: $on-surface-variant;
        margin-top: $space-2;
    }
    .settings-error {
        color: $error;
        height: auto;
    }
    Input {
        background: $surface-container;
        color: $on-surface;
    }
"""


class PathsEditor(ModalScreen[dict[str, str] | None]):
    """Seven inputs, one Save.  Escape cancels and changes nothing.

    The form validates before it closes.  A refused value keeps every field on
    screen, says why in one sentence and puts the cursor on the field to fix.
    """

    DEFAULT_CSS = f"PathsEditor {{ align: center middle; background: $surface 80%; }}{_INPUT_CSS}"
    BINDINGS = [
        Binding("ctrl+s", "save", "Save"),
        Binding("escape", "cancel", "Cancel"),
    ]

    def __init__(
        self,
        values: SettingsValues,
        validate: Validator | None = None,
        focus_key: str = "lab_home",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.values = values
        self.validate = validate
        self.focus_key = focus_key if focus_key in dict(FIELDS) else "lab_home"
        self.message = ""

    def compose(self) -> ComposeResult:
        with Vertical(classes="settings-form"):
            yield Static("Lab paths", classes="settings-title")
            for key, label in FIELDS:
                yield Static(
                    f"{label}  {ROLES.get(key, '')}", classes="settings-label"
                )
                yield Input(value=self.values.as_dict()[key], id=f"field-{key}")
            yield Static("", id="paths-error", classes="settings-error")
            yield Static(
                "Ctrl+S saves - Esc cancels - a full path is required",
                classes="settings-hint",
            )

    def on_mount(self) -> None:
        self._show_error("")
        self.query_one(f"#field-{self.focus_key}", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.action_save()

    def _values(self) -> dict[str, str]:
        return {key: self.query_one(f"#field-{key}", Input).value for key, _label in FIELDS}

    def _show_error(self, message: str) -> None:
        self.message = message
        try:
            widget = self.query_one("#paths-error", Static)
        except Exception:  # noqa: BLE001 - before mount
            return
        widget.update(message)
        widget.display = bool(message)

    def action_save(self) -> None:
        values = self._values()
        if callable(self.validate):
            key, message = self.validate(values)
            if key or message:
                self._show_error(message or f"{key} is not valid")
                if key:
                    try:
                        self.query_one(f"#field-{key}", Input).focus()
                    except Exception:  # noqa: BLE001 - a key with no field
                        pass
                return
        self.dismiss(values)

    def action_cancel(self) -> None:
        self.dismiss(None)


class SearchPrompt(ModalScreen[str | None]):
    """One line that filters the settings below it."""

    DEFAULT_CSS = f"SearchPrompt {{ align: center middle; background: $surface 80%; }}{_INPUT_CSS}"
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, current: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.current = current

    def compose(self) -> ComposeResult:
        with Vertical(classes="settings-form"):
            yield Static("Find a setting", classes="settings-title")
            yield Static(
                "Matches a label, its value or its note, in every group.",
                classes="settings-label",
            )
            yield Input(
                value=self.current,
                placeholder="type words, for example theme or backup",
                id="search-input",
            )
            yield Static(
                "Enter filters   Esc cancels   an empty line shows every setting",
                classes="settings-hint",
            )

    def on_mount(self) -> None:
        field = self.query_one("#search-input", Input)
        field.focus()
        field.cursor_position = len(field.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def action_cancel(self) -> None:
        self.dismiss(None)


class SourcePrompt(ModalScreen[str]):
    """A folder or one engine file to install."""

    DEFAULT_CSS = f"SourcePrompt {{ align: center middle; background: $surface 80%; }}{_INPUT_CSS}"
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, value: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.value = value

    def compose(self) -> ComposeResult:
        windows_name = platform.engine_name(platform.WINDOWS)
        posix_name = platform.engine_name(platform.LINUX)
        with Vertical(classes="settings-form"):
            yield Static("Update the engine", classes="settings-title")
            yield Static(
                f"A folder holding {windows_name} or {posix_name}, "
                "or one built file",
                classes="settings-label",
            )
            yield Input(value=self.value, placeholder="path", id="source-input")
            yield Static("Enter installs   Esc cancels", classes="settings-hint")

    def on_mount(self) -> None:
        self.query_one("#source-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = ["FIELDS", "PathsEditor", "ROLES", "SearchPrompt", "SourcePrompt", "Validator"]
