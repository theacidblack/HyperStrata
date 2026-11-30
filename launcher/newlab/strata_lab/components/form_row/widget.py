"""A label and its value, with an optional hint."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static

from ...tokens.type import tracked


class FormRow(Horizontal):
    DEFAULT_CSS = """
    FormRow {
        height: 1;
    }
    FormRow .form-label {
        width: 24;
        color: $on-surface-variant;
    }
    FormRow .form-value {
        width: 1fr;
        color: $on-surface;
    }
    FormRow .form-hint {
        width: auto;
        margin-left: $space-2;
        color: $on-surface-variant;
    }
    FormRow.-read-only .form-value {
        color: $on-surface-variant;
    }
    FormRow.-invalid .form-value {
        color: $error;
    }
    """

    def __init__(
        self,
        label: str,
        value: str = "--",
        hint: str = "",
        value_id: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.label = label
        self._value = value
        self._hint = hint
        self._value_id = value_id
        self.add_class("-form-row")

    def compose(self) -> ComposeResult:
        yield Static(tracked(self.label), classes="form-label")
        yield Static(self._value, classes="form-value", id=self._value_id)
        if self._hint:
            yield Static(self._hint, classes="form-hint")

    def set_value(self, value: str) -> None:
        self.query_one(".form-value", Static).update(value)
