"""Modal question.  Always y/n, plus Esc; a typed word is an extra guard.

``y`` or ``s`` confirms and ``n``/Esc cancels on every question, including a
word question.  When ``word`` is given the question also accepts Enter or
Ctrl+S after that word is typed exactly, so a slower path exists for a
destructive action.  ``choices`` makes a three-way question: ``y`` takes the first,
``n``/Esc the cancel value, and each chip takes its own value.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from ..action_chip import ActionChip


class _WordInput(Input):
    """The typed-word box where y and n still answer the question.

    A focused Input would otherwise type the letter.  The owner's rule is
    classic y/n on every question, so this box passes those two keys to the
    dialog and keeps every other key for the word.
    """

    async def _on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        if getattr(event, "key", "") in ("y", "n"):
            event.stop()
            event.prevent_default()
            screen = self.screen
            if event.key == "y":
                screen.action_yes()
            else:
                screen.action_cancel()
            return
        await super()._on_key(event)


class Dialog(ModalScreen[object]):
    DEFAULT_CSS = """
    Dialog {
        align: center middle;
        background: $surface 80%;
    }
    Dialog .dialog {
        width: 90%;
        max-width: 60;
        height: auto;
        max-height: 90%;
        background: $surface-container-high;
        border: $shape-hard $outline;
        padding: $space-2 $space-3;
    }
    Dialog .dialog-title {
        color: $on-surface;
        text-style: bold;
        margin-bottom: $space-1;
    }
    Dialog .dialog-body-scroll {
        height: auto;
        max-height: 100%;
    }
    Dialog .dialog-body {
        color: $on-surface;
        height: auto;
    }
    Dialog .dialog-hint {
        color: $on-surface-variant;
        margin-top: $space-1;
    }
    Dialog .dialog-word {
        margin-top: $space-1;
        background: $surface-container;
        color: $on-surface;
    }
    Dialog .dialog-actions {
        height: 3;
        margin-top: $space-2;
    }
    Dialog .dialog-answer {
        color: $on-surface-variant;
        margin-top: $space-1;
    }
    Dialog .dialog-answer .key {
        color: $on-surface;
        text-style: bold;
    }
    """

    BINDINGS = [
        Binding("y", "yes", "Yes", priority=True),
        # S is the second yes key the owner asks for.  It is not priority, so
        # a typed-word question still types the letter into its box.
        Binding("s", "yes", "Yes", show=False),
        # Enter never confirms by itself: it presses whichever chip is
        # focused, and the safe answer is focused when the question opens.
        Binding("enter", "enter_default", "Run the marked answer"),
        Binding("n", "cancel", "No", priority=True),
        Binding("escape", "cancel", "Cancel"),
        Binding("backspace", "cancel", "Cancel", show=False),
        Binding("ctrl+s", "confirm", "Confirm", show=False),
        # The buttons are real buttons: arrows and Tab move between them, and
        # Enter runs the one that is marked.
        Binding("left", "chip_left", "Move left", show=False),
        Binding("right", "chip_right", "Move right", show=False),
        Binding("tab", "chip_right", "Move right", show=False),
        Binding("shift+tab", "chip_left", "Move left", show=False),
    ]

    def __init__(
        self,
        title: str,
        body: str = "",
        confirm: str = "Confirm",
        cancel: str = "Cancel",
        *,
        word: str | None = None,
        choices: list[tuple[str, object]] | None = None,
    ) -> None:
        super().__init__()
        self._title = title
        self._body = body
        self._confirm = confirm
        self._cancel = cancel
        self._word = str(word) if word else None
        self._choices = list(choices or [])
        self._wrong_word = False

    # --- values ---------------------------------------------------------
    @property
    def confirm_value(self) -> object:
        return self._choices[0][1] if self._choices else True

    @property
    def cancel_value(self) -> object:
        return False if not self._choices else None

    def typed(self) -> str:
        try:
            return self.query_one("#dialog-word", Input).value.strip()
        except Exception:  # noqa: BLE001 - no input in a plain question
            return ""

    def word_matches(self) -> bool:
        if not self._word:
            return True
        return self.typed().lower() == self._word.lower()

    # --- view -----------------------------------------------------------
    def hint_text(self) -> str:
        """One short line that names the classic y/n answer."""
        if self._word:
            return f"y {self._confirm}   n {self._cancel}   or type {self._word}"
        if self._choices:
            first = self._choices[0][0]
            return f"y {first}   n {self._cancel}   arrows then enter to choose"
        return f"y {self._confirm}   n {self._cancel}"

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Static(self._title, classes="dialog-title")
            if self._body:
                with VerticalScroll(classes="dialog-body-scroll"):
                    yield Static(self._body, classes="dialog-body")
            if self._word:
                yield _WordInput(
                    placeholder=self._word, id="dialog-word", classes="dialog-word"
                )
            if self._choices:
                yield Static(self.hint_text(), classes="dialog-hint")
                with Horizontal(classes="dialog-actions"):
                    for index, (label, _value) in enumerate(self._choices):
                        yield ActionChip(
                            label,
                            "filled" if index == 0 else "outlined",
                            id=f"dialog-choice-{index}",
                        )
            else:
                # The owner asked for a plain y/n question, not a box with two
                # buttons and a paragraph of help.  One line carries the keys.
                yield Static(self.hint_text(), id="dialog-answer", classes="dialog-answer")

    def on_mount(self) -> None:
        if self._word:
            field = self.query_one("#dialog-word", Input)
            field.focus()
            try:
                field.select_all()
            except Exception:  # noqa: BLE001 - older Textual keeps the cursor
                pass
            return
        if not self._choices:
            # No buttons to focus: the question owns the keys, and Enter is the
            # safe answer (cancel), exactly as when Cancel was the focused chip.
            return
        chips = self._chip_list()
        if chips:
            # The safe answer is marked: Enter, with the cursor untouched,
            # never destroys anything.  Left/Right move to the other chip.
            safe = self._safe_chip(chips)
            (safe or chips[-1]).focus()

    def _safe_chip(self, chips: list[ActionChip]) -> ActionChip | None:
        """The Cancel/Keep chip: a value of None, a cancel word, else last."""
        if self._choices:
            for index, (label, value) in enumerate(self._choices):
                if value is None or str(value).lower() in ("cancel", "keep", "stay"):
                    if index < len(chips):
                        return chips[index]
            for index, (label, _value) in enumerate(self._choices):
                if str(label).lower().startswith(("cancel", "keep", "stay")):
                    if index < len(chips):
                        return chips[index]
            return chips[-1]
        for chip in chips:
            if str(getattr(chip, "id", "") or "") == "dialog-cancel":
                return chip
        return chips[-1] if chips else None

    def _chip_list(self) -> list[ActionChip]:
        try:
            return list(self.query(ActionChip))
        except Exception:  # noqa: BLE001 - first frame before mount
            return []

    def _step_chip(self, delta: int) -> None:
        chips = self._chip_list()
        if not chips:
            return
        current = 0
        focused = self.focused
        for index, chip in enumerate(chips):
            if chip is focused or chip.has_focus:
                current = index
                break
        chips[(current + delta) % len(chips)].focus()

    def action_chip_left(self) -> None:
        self._step_chip(-1)

    def action_chip_right(self) -> None:
        self._step_chip(1)

    def _refresh_hint(self) -> None:
        try:
            hint = self.query_one(".dialog-hint", Static)
        except Exception:  # noqa: BLE001 - before the first frame
            return
        if self._wrong_word:
            hint.update(f"That is not {self._word}. Type it exactly, or press y.")
        else:
            hint.update(self.hint_text())

    # --- answers --------------------------------------------------------
    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_confirm()

    def on_action_chip_pressed(self, message: ActionChip.Pressed) -> None:
        chip_id = message.chip.id or ""
        if chip_id.startswith("dialog-choice-"):
            index = int(chip_id.rsplit("-", 1)[-1])
            self.dismiss(self._choices[index][1])
            return
        if chip_id == "dialog-confirm":
            self.action_confirm()
        else:
            self.action_cancel()

    def action_yes(self) -> None:
        """The classic yes: confirm on every question, word guard or not."""
        self.dismiss(self.confirm_value)

    def action_confirm(self) -> None:
        if not self.word_matches():
            self._wrong_word = True
            self._refresh_hint()
            return
        self.dismiss(self.confirm_value)

    def action_enter_default(self) -> None:
        """Enter is the safe answer; it never confirms a question by itself.

        A chip owns its own Enter binding.  With no chips, Enter cancels, which
        is what the focused Cancel chip did before the plain y/n question.  A
        typed-word question still confirms on Enter once the word matches.
        """
        if self._word:
            self.action_confirm()
            return
        if not self._choices:
            self.action_cancel()
            return
        chip = self.focused
        if isinstance(chip, ActionChip):
            chip.action_press()

    def action_cancel(self) -> None:
        self.dismiss(self.cancel_value)


__all__ = ["Dialog"]
