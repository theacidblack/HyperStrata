"""The one multi-panel layout: panels in a responsive grid.

A page composes ``PanelGrid`` around its panels instead of writing its own
``Grid`` and its own breakpoint rules.  The column count and gutter come from
the width classes in ``styles/base.tcss`` (the ``panel-grid`` class), so every
page changes shape at the same widths.  The grid never opens more columns than
the page has panels: a two-panel page stays two columns on a wide screen.
"""

from __future__ import annotations

from textual.containers import Grid


class PanelGrid(Grid):
    DEFAULT_CSS = """
    PanelGrid {
        height: auto;
        width: 1fr;
    }
    /* A page with fewer panels than the width class allows keeps its own
       count, so two panels never become a third of a row each. */
    Screen.-wide PanelGrid.-panels-2,
    Screen.-ultra PanelGrid.-panels-2 {
        grid-size: 2;
        grid-columns: 1fr 1fr;
    }
    Screen.-wide PanelGrid.-panels-1,
    Screen.-ultra PanelGrid.-panels-1 {
        grid-size: 1;
        grid-columns: 1fr;
    }
    Screen.-ultra PanelGrid.-panels-3 {
        grid-size: 3;
        grid-columns: 1fr 1fr 1fr;
    }
    """

    def __init__(self, *children, **kwargs) -> None:
        super().__init__(*children, **kwargs)
        self.add_class("panel-grid")

    def on_mount(self) -> None:
        """Name how many panels this grid holds, for the width rules.

        Children arrive through ``compose`` as often as through the
        constructor, so the count is taken once the grid is mounted, and once
        more after the first refresh in case compose mounted them late.
        """
        self._name_panels()
        self.call_after_refresh(self._name_panels)

    def _name_panels(self) -> None:
        count = len(self.children)
        if not count:
            return
        count = min(count, 4)
        for number in range(1, 5):
            self.remove_class(f"-panels-{number}")
        self.add_class(f"-panels-{count}")


__all__ = ["PanelGrid"]
