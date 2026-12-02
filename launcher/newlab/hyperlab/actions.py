"""Result object returned by every page action.

The frontend pass attaches to the page methods; until then each one answers
with a real object instead of touching a process or a file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ActionResult:
    ok: bool
    message: str
    data: Any = None

    @classmethod
    def not_wired(cls, name: str) -> "ActionResult":
        return cls(ok=False, message=f"{name}: not wired yet", data=None)


__all__ = ["ActionResult"]
