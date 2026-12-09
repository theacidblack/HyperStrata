"""Architecture page: the selected model file's own facts (legacy Arch tab).

Read-only.  The report scrolls in its own container: ``w``/``s``, the arrows,
PgUp/PgDn, Home/End and the wheel move it, as the old page did.  ``h``/``l``
step to the previous and next model, which is where the old page kept the
model list.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Static

from hyperlab import catalog, keymap
from hyperlab.pages.base import LabPage
from .facts import Architecture, build_architecture
from .panels.facts.panel import ArchFactsPanel


class ArchitecturePage(LabPage):
    PAGE_NAME = "Architecture"
    DEFAULT_CSS = """
    ArchitecturePage .page-head .title {
        width: auto;
        margin-right: $space-2;
        text-style: bold;
    }
    ArchitecturePage #arch-scroll {
        height: 1fr;
        width: 1fr;
        overflow-y: auto;
        overflow-x: hidden;
    }
    ArchitecturePage ArchFactsPanel {
        height: auto;
        width: 1fr;
    }
    """
    # h/l come from the one key map.  w/s stay the shell's cursor keys, so the
    # reserved ones are left off the page.
    BINDINGS = [
        Binding(row.key, row.action, row.what, show=row.kind != "hidden")
        for row in keymap.screen_keys("architecture")
        if row.key not in keymap.RESERVED_APP_KEYS
    ]

    def __init__(self, lab: catalog.LabPaths | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.lab = lab or catalog.paths()
        self.models: list[catalog.ModelInfo] = []
        self.selected = 0
        self.panel = ArchFactsPanel(id="arch-facts")
        # One report per selection: height and row mapping read the same text.
        self._text_cache: tuple[int, object] | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Architecture", classes="title")
        with VerticalScroll(id="arch-scroll"):
            yield self.panel

    # --- state ---------------------------------------------------------
    def siblings(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (
                str(getattr(model, "title", "") or getattr(model, "name", "") or model.id),
                str(getattr(model, "family", "") or ""),
            )
            for model in self.models
        )

    def reload(self) -> None:
        current_id = ""
        if self.models and 0 <= self.selected < len(self.models):
            current_id = self.models[self.selected].id
        loaded, _status = catalog.load_models(self.lab)
        self.models = loaded
        if current_id:
            for index, model in enumerate(self.models):
                if model.id == current_id:
                    self.selected = index
                    break
        if self.models:
            self.selected = max(0, min(self.selected, len(self.models) - 1))
        else:
            self.selected = 0
        self._repaint_report()

    def _repaint_report(self) -> None:
        """Rebuild the report from the models already in memory.

        Switching models must not read the catalog from disk again: h/l is a
        selection, not a refresh.  ``r`` and a mount still load the files.
        """
        self._text_cache = None
        self.panel.set_architecture(
            self.architecture(),
            f"{self.selected + 1} / {len(self.models)}" if self.models else "",
        )
        self._publish_hint()

    def _report_text(self, width: int | None = None):
        """The report text, built once per width and selection.

        ``_report_height`` and ``selection_row`` used to build it twice for one
        key, which was double work and two chances to measure different text.
        """
        room = int(width if width is not None else self.panel._width())
        if self._text_cache is not None and self._text_cache[0] == room:
            return self._text_cache[1]
        text = self.panel.build_text(room)
        self._text_cache = (room, text)
        return text

    def _publish_hint(self) -> None:
        """Hand the shell the one line it may show above the keys."""
        try:
            setter = getattr(self.app, "set_selection_hint", None)
        except Exception:  # noqa: BLE001 - a page built without an app
            setter = None
        if callable(setter):
            try:
                setter(self.selection_hint())
            except Exception:  # noqa: BLE001 - a hint never stops a reload
                pass

    def selected_model(self) -> catalog.ModelInfo | None:
        if not self.models:
            return None
        return self.models[max(0, min(self.selected, len(self.models) - 1))]

    def architecture(self) -> Architecture:
        return build_architecture(
            self.lab,
            self.selected_model(),
            siblings=self.siblings(),
            selected_index=self.selected,
        )

    def facts(self) -> dict[str, str]:
        return {row.label: row.value for row in self.architecture().rows}

    @property
    def status(self) -> str:
        model = self.selected_model()
        return f"ARCH {model.title or model.name}" if model is not None else "ARCH NO MODEL"

    # --- scrolling ------------------------------------------------------
    def _scroll(self) -> VerticalScroll | None:
        try:
            return self.query_one("#arch-scroll", VerticalScroll)
        except Exception:  # noqa: BLE001 - not mounted yet
            return None

    def _report_height(self) -> int:
        """The report's true height in rows.

        ``max_scroll_y`` is only right after a layout pass, so a report that
        grew in the same tick (h/l to a longer model) would still report the
        old limit.  The built text is current, so measure that instead.
        """
        try:
            width = int(self.panel.content_size.width)
        except Exception:  # noqa: BLE001 - not mounted yet
            return 0
        if width <= 0:
            return 0
        try:
            lines = len(self._report_text(width).plain.splitlines())
            margin = int(self.panel.styles.margin.bottom)
        except Exception:  # noqa: BLE001 - a report that cannot build
            return 0
        return lines + margin if lines else 0

    def scroll_rows(self) -> int:
        """How far the report can move, in rows."""
        body = self._scroll()
        if body is None:
            return 0
        settled = int(getattr(body, "max_scroll_y", 0) or 0)
        height = int(getattr(body.size, "height", 0) or 0)
        reported = self._report_height()
        if height > 0 and reported > 0:
            return max(settled, reported - height)
        return settled

    def _scroll_to(self, target: int) -> bool:
        """Move the report to ``target`` even before the next layout pass."""
        body = self._scroll()
        if body is None:
            return False
        target = max(0, min(self.scroll_rows(), int(target)))
        try:
            body.scroll_to(y=target, animate=False, force=True)
        except TypeError:  # noqa: BLE001 - an older Textual has no force
            body.scroll_to(y=target, animate=False)
            body.scroll_y = target
        return True

    def _scroll_by(self, delta: int) -> bool:
        body = self._scroll()
        if body is None:
            return False
        top = self.scroll_rows()
        if top <= 0:
            return False
        return self._scroll_to(int(body.scroll_y) + int(delta))

    def selection_row(self) -> int:
        """The report line that carries the ``>`` mark of the selected model."""
        try:
            lines = self._report_text().plain.splitlines()
        except Exception:  # noqa: BLE001 - not mounted yet
            return 0
        for index, line in enumerate(lines):
            if line.startswith("  > "):
                return index
        return 0

    def _reveal_selection(self) -> bool:
        """Bring the selected row into view with the least scroll."""
        body = self._scroll()
        if body is None:
            return False
        height = int(getattr(body.size, "height", 0) or 0)
        if height <= 0:
            return False
        row = self.selection_row()
        top = int(body.scroll_y)
        if top <= row < top + height:
            return False
        target = row if row < top else row - height + 1
        return self._scroll_to(target)

    # --- cursor hooks --------------------------------------------------
    def move_cursor(self, delta: int) -> bool:
        return self._scroll_by(int(delta))

    def page_move(self, direction: int) -> bool:
        body = self._scroll()
        if body is None:
            return False
        rows = max(1, int(body.size.height or 20) - 2)
        return self._scroll_by(int(direction) * rows)

    def cursor_home(self) -> bool:
        if self._scroll() is None or self.scroll_rows() <= 0:
            return False
        return self._scroll_to(0)

    def cursor_end(self) -> bool:
        if self._scroll() is None or self.scroll_rows() <= 0:
            return False
        return self._scroll_to(self.scroll_rows())

    def selection_hint(self) -> str:
        """The page body already names the model and its facts.

        While the report fits, the one fact the page cannot show is how the
        model is switched, so the status row says only that.  While it
        scrolls, the row is left empty on purpose: the shell then says how
        many rows are above and below, so the legend and the report are never
        clipped without a word about it.
        """
        if self.selected_model() is None:
            return ""
        if self.scroll_rows() > 0:
            return ""
        return "h/l switches model"

    # --- model list (legacy h/l) ----------------------------------------
    def has_items(self) -> bool:
        """True while the model list has a row to show."""
        try:
            return bool(self.models)
        except Exception:  # noqa: BLE001 - not loaded yet
            return False

    def action_previous_model(self) -> None:
        self.step_model(-1)

    def action_next_model(self) -> None:
        self.step_model(1)

    def step_model(self, delta: int) -> bool:
        if not self.models:
            return False
        before = self.selected
        self.selected = max(0, min(len(self.models) - 1, self.selected + int(delta)))
        if self.selected == before:
            return False
        self._repaint_report()
        # Keep the report where it was, and only move far enough to show
        # the selected row.  The model list never recentres the page.
        self._reveal_selection()
        # The report may have grown past the page: say so at once instead of
        # leaving the old line up until the next shell tick.
        self._publish_hint()
        return True


__all__ = ["ArchitecturePage"]
