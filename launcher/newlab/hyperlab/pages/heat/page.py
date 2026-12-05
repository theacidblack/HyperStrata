"""Expert Heat Map: every layer, every expert, from the engine's own profile.

The page reads ``services/heat_profile.py`` and shows the live feed while it is
fresh, else the saved profile.  It never invents a cell: a missing profile says
what to do, a dense model says it has no routing, and a stale live feed is named
before the saved numbers are shown.
"""

from __future__ import annotations

import time

from textual.app import ComposeResult
from textual.binding import Binding
from textual.timer import Timer

from hyperlab import catalog
from hyperlab.actions import ActionResult
from hyperlab.pages.base import LabPage
from hyperlab.services import heat_profile as hp
from hyperlab.tokens import motion
from .model import busiest_layer, feed_for, mtime, refs_for, top_expert
from .panels.grid.panel import HeatGridPanel


class HeatPage(LabPage):
    PAGE_NAME = "Expert Heat Map"
    SCREEN_KEY = "heat"
    BINDINGS = [
        Binding("a", "previous_expert", "previous expert"),
        Binding("d", "next_expert", "next expert"),
        Binding("h", "previous_model", "previous model"),
        Binding("l", "next_model", "next model"),
        Binding("r", "refresh", "re-read"),
    ]
    DEFAULT_CSS = """
    HeatPage {
        width: 1fr;
        height: 1fr;
    }
    HeatPage HeatGridPanel {
        width: 1fr;
        height: 1fr;
    }
    """

    def __init__(self, lab: catalog.LabPaths | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.lab = lab or catalog.paths()
        self.refs: tuple[hp.ProfileRef, ...] = ()
        self.selected = 0
        self.feed = hp.Feed(profile=hp.ExpertProfile(error="no profile read yet"))
        self.cursor_layer = 0
        self.expert = 0
        self.panel = HeatGridPanel(id="heat-grid")
        self._resize_timer: Timer | None = None
        self._last_size: tuple[int, int] | None = None
        self._loaded = False
        self._cache_key: tuple[str, float, float] | None = None
        self._cache_feed: hp.Feed | None = None

    def compose(self) -> ComposeResult:
        yield self.panel

    # --- data ----------------------------------------------------------
    def reload(self) -> None:
        """Re-read the packs, keep the selected model and cursor when possible."""
        key = self.selected_key()
        self.refs = refs_for(self.lab)
        if key:
            for index, ref in enumerate(self.refs):
                if ref.key == key:
                    self.selected = index
                    break
            else:
                self.selected = 0
        else:
            self.selected = max(0, min(self.selected, len(self.refs) - 1)) if self.refs else 0
        first = not self._loaded
        self._loaded = True
        self._load_selected(reset=first)

    def selected_key(self) -> str:
        if self.refs and 0 <= self.selected < len(self.refs):
            return self.refs[self.selected].key
        return ""

    def _load_selected(self, reset: bool = False) -> None:
        if not self.refs:
            self.feed = hp.Feed(profile=hp.ExpertProfile(error="no model pack found"))
            self.cursor_layer = 0
            self.expert = 0
            self._paint()
            return
        self.selected = max(0, min(self.selected, len(self.refs) - 1))
        ref = self.refs[self.selected]
        cache_key = (ref.key, mtime(ref.path), mtime(hp.live_path(ref.path)))
        if not reset and self._cache_feed is not None and cache_key == self._cache_key:
            cached = self._cache_feed
            if cached.source == "live":
                age = max(0.0, time.time() - cache_key[2])
                self.feed = hp.Feed(
                    profile=cached.profile,
                    key=cached.key,
                    title=cached.title,
                    source="live",
                    note=hp.feed_age_text(age),
                    live_age=age,
                )
            else:
                self.feed = cached
        else:
            self.feed = feed_for(ref)
            self._cache_key = cache_key
            self._cache_feed = self.feed
        profile = self.feed.profile
        if reset or not profile.has_data:
            self.cursor_layer = busiest_layer(profile)
            self.expert = top_expert(profile, self.cursor_layer)
        self._clamp_cursor()
        self._paint()

    def _clamp_cursor(self) -> None:
        profile = self.feed.profile
        if not profile.has_data:
            self.cursor_layer = 0
            self.expert = 0
            return
        self.cursor_layer = max(0, min(self.cursor_layer, profile.layers - 1))
        self.expert = max(0, min(self.expert, profile.experts - 1))

    def _paint(self) -> None:
        if not self._loaded and not self.refs:
            self.panel.show_loading()
            return
        self.panel.show(self.feed, self.cursor_layer, self.expert)

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        # A repaint must never schedule another resize: one size, one debounce.
        size = (int(event.size.width), int(event.size.height))
        if size == self._last_size:
            return
        self._last_size = size
        if self._resize_timer is not None:
            self._resize_timer.stop()
        self._resize_timer = self.set_timer(
            motion.RESIZE_DEBOUNCE_SECONDS, self._paint
        )

    def refresh_now(self) -> ActionResult:
        self.reload()
        return ActionResult(True, "expert profile re-read")

    def action_refresh(self) -> ActionResult:
        return self.refresh_now()

    # --- model ---------------------------------------------------------
    def step_model(self, delta: int) -> bool:
        if not self.refs:
            return False
        before = self.selected
        self.selected = max(0, min(len(self.refs) - 1, self.selected + int(delta)))
        if self.selected == before:
            return False
        self._load_selected(reset=True)
        return True

    def action_previous_model(self) -> None:
        self.step_model(-1)

    def action_next_model(self) -> None:
        self.step_model(1)

    # --- cursor --------------------------------------------------------
    def move_cursor(self, delta: int) -> bool:
        if not self.feed.profile.has_data:
            return False
        before = self.cursor_layer
        self.cursor_layer = max(0, min(self.cursor_layer + int(delta), self.feed.profile.layers - 1))
        if self.cursor_layer == before:
            return False
        self._paint()
        return True

    def page_move(self, direction: int) -> bool:
        step = max(1, int(self.panel.visible_layers))
        return self.move_cursor(int(direction) * step)

    def cursor_home(self) -> bool:
        if not self.feed.profile.has_data:
            return False
        if self.cursor_layer == 0 and self.expert == 0:
            return False
        self.cursor_layer = 0
        self.expert = 0
        self._paint()
        return True

    def cursor_end(self) -> bool:
        if not self.feed.profile.has_data:
            return False
        last = self.feed.profile.layers - 1
        if self.cursor_layer == last and self.expert == 0:
            return False
        self.cursor_layer = last
        self.expert = 0
        self._paint()
        return True

    def action_previous_expert(self) -> None:
        self._step_expert(-1)

    def action_next_expert(self) -> None:
        self._step_expert(1)

    def _step_expert(self, delta: int) -> bool:
        if not self.feed.profile.has_data:
            return False
        before = self.expert
        self.expert = max(
            0, min(self.expert + int(delta), self.feed.profile.experts - 1)
        )
        if self.expert == before:
            return False
        self._paint()
        return True

    def at_first_row(self) -> bool:
        return self.cursor_layer <= 0

    # --- shell ---------------------------------------------------------
    def selection_hint(self) -> str:
        return "w/s layers  a/d experts  h/l model"

    @property
    def status(self) -> str:
        profile = self.feed.profile
        source = self.feed.source
        if not profile.has_data:
            return "HEAT NO PROFILE"
        return f"HEAT {profile.layers}x{profile.experts} {source.upper()}"


__all__ = ["HeatPage"]
