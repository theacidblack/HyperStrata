"""A status line with a short life (X08).

One message, six seconds, replaced by the next message and cleared by the next
key.  A message that outlives its event starts to read as current state, which
it is not.  The text is always one line: an exception is flattened, never
printed with its traceback.
"""

from __future__ import annotations

import time
from typing import Callable

from textual.widgets import Static

LIFE_SECONDS = 6.0


def one_line(text: object) -> str:
    """Any value as one plain line: no newlines, no tabs, no traceback body."""
    body = " ".join(str(text or "").replace("\r", "\n").split("\n"))
    return " ".join(body.split())


class Toast(Static):
    """The live status line.  ``fresh()`` says whether it is still current."""

    DEFAULT_CSS = """
    Toast {
        height: 1;
        padding: 0 $space-2;
        background: $surface-container-high;
        color: $on-surface;
        display: none;
    }
    Toast.-shown {
        display: block;
    }
    Toast.-error {
        color: $error;
    }
    """

    def __init__(
        self,
        text: str = "",
        *,
        life: float = LIFE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        **kwargs,
    ) -> None:
        super().__init__("", **kwargs)
        self.life = max(0.0, float(life))
        self._clock = clock
        self._at: float | None = None
        self._text = ""
        if text:
            self.show(text)

    # --- reading -------------------------------------------------------
    @property
    def message(self) -> str:
        return self._text

    def fresh(self, now: float | None = None) -> bool:
        if not self._text or self._at is None:
            return False
        moment = self._clock() if now is None else float(now)
        return (moment - self._at) <= self.life

    def age(self, now: float | None = None) -> float:
        if self._at is None:
            return 0.0
        moment = self._clock() if now is None else float(now)
        return max(0.0, moment - self._at)

    # --- writing -------------------------------------------------------
    def show(self, text: object, now: float | None = None) -> str:
        body = one_line(text)
        self._text = body
        self._at = self._clock() if now is None else float(now)
        if body:
            # The word is the message; the class and the colour carry weight.
            self.update(body)
            self.add_class("-shown")
        else:
            self.clear()
        return body

    def clear(self) -> None:
        self._text = ""
        self._at = None
        self.update("")
        self.remove_class("-shown")

    def expire(self, now: float | None = None) -> bool:
        """Drop the message when its life is over.  True when it went."""
        if self._text and not self.fresh(now):
            self.clear()
            return True
        return False


__all__ = ["LIFE_SECONDS", "Toast", "one_line"]
