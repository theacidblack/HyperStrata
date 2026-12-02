"""Settings editors: the lab paths form and a one-line source prompt."""

from __future__ import annotations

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
        color: $dim;
        margin-top: $space-2;
    }
    Input {
        background: $surface-container;
        color: $on-surface;
    }
"""


class PathsEditor(ModalScreen[dict[str, str] | None]):
    """Seven inputs, one Save. Escape cancels and changes nothing."""

    DEFAULT_CSS = f"PathsEditor {{ align: center middle; background: $surface 80%; }}{_INPUT_CSS}"
    BINDINGS = [
        Binding("ctrl+s", "save", "Save"),
        Binding("escape", "cancel", "Cancel"),
    ]

    def __init__(self, values: SettingsValues, **kwargs) -> None:
        super().__init__(**kwargs)
        self.values = values

    def compose(self) -> ComposeResult:
        with Vertical(classes="settings-form"):
            yield Static("Lab paths", classes="settings-title")
            for key, label in FIELDS:
                yield Static(label, classes="settings-label")
                yield Input(value=self.values.as_dict()[key], id=f"field-{key}")
            yield Static("Ctrl+S saves   Esc cancels", classes="settings-hint")

    def on_mount(self) -> None:
        self.query_one("#field-lab_home", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.action_save()

    def _values(self) -> dict[str, str]:
        return {key: self.query_one(f"#field-{key}", Input).value for key, _label in FIELDS}

    def action_save(self) -> None:
        self.dismiss(self._values())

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


__all__ = ["FIELDS", "PathsEditor", "SourcePrompt"]
