"""The one-line model bar under the tabs.

It always says what the engine is doing, and that X unloads it.  A click on
the bar asks the same question the key asks, so the mouse path is never a
second-class one.
"""

from __future__ import annotations

from textual.widgets import Static


class RunBar(Static):
    """One line of engine state; a click is the X key."""

    def on_click(self, event=None) -> None:  # noqa: ANN001 - Textual click event
        if event is not None:
            try:
                event.stop()
            except Exception:  # noqa: BLE001 - an event without stop is fine
                pass
        stop = getattr(self.app, "action_stop_model", None)
        if callable(stop):
            stop()


__all__ = ["RunBar"]
