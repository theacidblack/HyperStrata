"""The theme picker: four presets, preview on move, Enter keeps one.

It is the same shape as the CPU picker: a modal with a title, an OptionList
and one hint line.  Moving the cursor previews the theme live; Escape or
Backspace puts the previous one back; Enter answers with the chosen name.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from hyperlab.tokens import palette


class ThemePicker(ModalScreen[str | None]):
    """Return the chosen preset name, or None when the picker is cancelled."""

    DEFAULT_CSS = """
    ThemePicker {
        align: center middle;
        background: $surface 80%;
    }
    ThemePicker .theme-form {
        width: 60;
        height: auto;
        padding: $space-2 $space-3;
        background: $surface-container-high;
        border: $shape-hard $outline;
    }
    ThemePicker .theme-title {
        color: $on-surface;
        text-style: bold;
        margin-bottom: $space-1;
    }
    ThemePicker .theme-hint {
        color: $dim;
    }
    ThemePicker OptionList {
        height: auto;
        max-height: 12;
        background: $surface-container;
    }
    """

    BINDINGS = [
        Binding("w", "move(-1)", "Up", show=False),
        Binding("s", "move(1)", "Down", show=False),
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("escape", "cancel", "Cancel"),
        Binding("backspace", "cancel", "Cancel", show=False),
    ]

    def __init__(self, current: str = palette.DEFAULT_THEME, **kwargs) -> None:
        super().__init__(**kwargs)
        self.current = current if current in palette.THEME_ORDER else palette.DEFAULT_THEME
        self.chosen = self.current

    # --- data ----------------------------------------------------------
    def options(self) -> list[Option]:
        out: list[Option] = []
        for name in palette.THEME_ORDER:
            tail = " (default)" if name == palette.DEFAULT_THEME else ""
            out.append(
                Option(
                    f"{name:<8} {palette.ACCENT_NAMES.get(name, '')}{tail}",
                    id=name,
                )
            )
        return out

    def index_of(self, name: str) -> int:
        try:
            return palette.THEME_ORDER.index(name)
        except ValueError:
            return 0

    # --- paint ----------------------------------------------------------
    def compose(self) -> ComposeResult:
        with Vertical(classes="theme-form"):
            yield Static("Theme", id="theme-title", classes="theme-title")
            yield OptionList(*self.options(), id="theme-options")
            yield Static(
                "W/S moves and previews   Enter applies   Esc cancels",
                classes="theme-hint",
            )

    def on_mount(self) -> None:
        listing = self.query_one("#theme-options", OptionList)
        listing.focus()
        listing.highlighted = self.index_of(self.current)

    # --- preview and answer --------------------------------------------
    def _preview(self, name: str) -> None:
        self.chosen = name if name in palette.THEME_ORDER else self.current
        hook = getattr(self.app, "apply_theme", None)
        if callable(hook):
            try:
                hook(self.chosen, save=False)
            except Exception:  # noqa: BLE001 - a preview never closes the picker
                pass

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        option_id = str(getattr(event.option, "id", "") or "")
        self._preview(option_id)

    def action_move(self, delta: int) -> None:
        listing = self.query_one("#theme-options", OptionList)
        count = listing.option_count
        if not count:
            return
        current = listing.highlighted if listing.highlighted is not None else 0
        listing.highlighted = max(0, min(count - 1, current + int(delta)))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.action_apply()

    def action_apply(self) -> None:
        self.dismiss(self.chosen)

    def action_cancel(self) -> None:
        # Leaving without Enter puts the old theme back.
        hook = getattr(self.app, "apply_theme", None)
        if callable(hook):
            try:
                hook(self.current, save=False)
            except Exception:  # noqa: BLE001 - cancelling must always answer
                pass
        self.dismiss(None)


__all__ = ["ThemePicker"]
