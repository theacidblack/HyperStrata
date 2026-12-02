"""The report body: sections stacked with no cards and no grid.

The rows and the CAPS headers come from the shared ``Section`` and ``KvRow``
components; this module owns the page body and the legacy text grid: a two-cell
left gutter, a twelve-cell label column and two spaces before every value, so a
value starts at cell 16 and wraps under its own column.
"""

from __future__ import annotations

from textual.containers import Vertical

from ..tokens import spacing


class Report(Vertical):
    """The page body: sections stacked, short content stays short."""

    DEFAULT_CSS = """
    .report {
        height: auto;
        width: 1fr;
        padding-left: $space-2;
    }
    .report .kv .label {
        width: 12;
        margin-right: $space-2;
    }
    .report .kv .value {
        width: 1fr;
    }
    .report .section-head {
        margin-bottom: 0;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.add_class("report")

    def on_mount(self) -> None:
        self.call_after_refresh(self._fit_labels)

    def _fit_labels(self) -> None:
        """The page's own grid: a 12-cell label column, then two spaces.

        The shared stylesheet still declares the 13-cell row used by other
        pages, and it wins over this class's rule, so the column is set here
        rather than by a selector war.
        """
        try:
            labels = self.query(".kv .label")
        except Exception:  # noqa: BLE001 - first frame
            return
        for label in labels:
            try:
                label.styles.width = 12
                label.styles.margin = (0, spacing.SPACE_2, 0, 0)
            except Exception:  # noqa: BLE001 - a label that is not mounted
                continue


def blank_lines(count: int = 1) -> str:
    return "\n" * count


def dash_rule(width: int) -> str:
    return "-" * max(0, width)


__all__ = ["Report", "blank_lines", "dash_rule"]
