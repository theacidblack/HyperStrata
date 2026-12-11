"""Shell chrome: header, tab bar, run bar, rule, hint bar and the toast.

One owner for painting the frame.  These methods moved out of ``app.py`` and
keep their names, so pages and tests call the same shell.
"""

from __future__ import annotations

import time

from rich.cells import cell_len
from rich.text import Text
from textual.color import Color
from textual.widgets import ContentSwitcher, Static

from .. import brand, catalog, keymap
from ..components import StatusChip, Toast, one_line
from ..pages.task.load import engine_percent, load_state
from ..services.lane_status import lane_line
from ..tokens import breakpoints, motion, palette, spacing
from .navigation import PAGE_PITCH, SHORT_NAMES, _page_name

# Below the compact boundary the bar uses the short names, so the width
# class and the chrome agree: compact always fits every tab on one row.
NARROW_BAR_COLUMNS = breakpoints.WIDTH_CLASSES[1].min_columns


class ChromeMixin:
    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        # One debounced layout pass owns both the classes and the chrome, so a
        # dragged window cannot repaint the frame on every pixel of travel.
        self._schedule_layout()

    def on_ready(self) -> None:
        """The DOM is up: make the hidden tab index mirror the real bar.

        With the boot card up, the pages are mounted behind it; importing them
        here would put the page build back in front of the first frame.
        """
        if getattr(self, "_pages_ready", False):
            self._sync_nav_index()

    def _sync_nav_index(self) -> None:
        """One ``#nav-<key>`` row per page, shown only while the tab is in the bar.

        The index is the accessible mirror of the painted tab bar.  Logs has
        no painted tab (the Server page hosts its surface) but is still a
        page: its row exists and follows the run-logs setting, so a toggle
        hides and shows it without unmounting the page.
        """
        try:
            index = self.query_one("#tab-index")
        except Exception:  # noqa: BLE001 - before the first frame
            return
        for key in self._pages():
            # A numbered page is one a key can open: Logs counts while run
            # logs are on, even though it has no painted tab.
            shown = key in self._numbered_pages()
            try:
                item = self.query_one(f"#nav-{key}", Static)
            except Exception:  # noqa: BLE001 - a page with no row yet
                item = Static(keymap.SCREEN_TITLES.get(key, key.title()), id=f"nav-{key}")
                try:
                    item.display = shown
                    index.mount(item)
                except Exception:  # noqa: BLE001 - a hidden index may not mount
                    continue
            try:
                item.display = shown
            except Exception:  # noqa: BLE001 - a row still mounting
                pass

    def _schedule_layout(self) -> None:
        if self._layout_timer is not None:
            self._layout_timer.stop()
        self._layout_timer = self.set_timer(
            motion.RESIZE_DEBOUNCE_SECONDS, self._apply_layout, name="resize-debounce"
        )

    def _apply_layout(self) -> None:
        self._layout_timer = None
        columns = self.size.width
        rows = self.size.height
        screen = self.screen
        for name in breakpoints.WIDTH_NAMES + breakpoints.HEIGHT_NAMES:
            screen.remove_class(f"-{name}")
        screen.set_class(not breakpoints.is_supported(columns, rows), "-too-small")
        for name in breakpoints.classes_for(columns, rows):
            screen.add_class(name)
        self._clear_window_background()
        self._update_chrome()

    def _clear_window_background(self) -> None:
        """The window is the terminal's own canvas: ANSI default, no alpha.

        ``ansi_default`` keeps the host terminal's background colour, but it
        parses with alpha 1, so the frame would paint an opaque black over the
        editor's theme.  The same colour at alpha 0 is the terminal default and
        lets the canvas through on every page and every preset.
        """
        canvas = Color(0, 0, 0, 0, ansi=-1)
        try:
            self.styles.background = canvas
        except Exception:  # noqa: BLE001 - before the first frame
            pass
        try:
            self.screen.styles.background = canvas
        except Exception:  # noqa: BLE001 - no screen yet
            pass

    def _tab_names(self) -> list[tuple[int, str, str]]:
        """Visible main tabs as (number, page key, name); Settings is separate.

        The number is the tab's place in the real bar, so adding or hiding a
        tab renumbers every later one and the footer/help never drift.
        """
        return [
            (self.page_number(key), key, keymap.SCREEN_TITLES.get(key, key.title()))
            for key in self.visible_pages()
            if key != "settings"
        ]

    def _role(self, name: str) -> str:
        return palette.colour(str(self.theme), name)

    def _header_line(self, width: int) -> Text:
        """The product name, then the installed build where the width allows.

        Compact windows keep the one strong word; a regular or wider window
        adds the muted version, so density follows the width class instead of
        squeezing a second line into the same row.
        """
        text_col = self._role("text")
        muted = self._role("muted")
        dim = self._role("dim")
        version = self.version_text()
        accent = self._role("accent")
        line = Text()
        line.append(brand.PRODUCT, style=f"bold {accent}")
        if width >= breakpoints.WIDTH_CLASSES[1].min_columns:
            if cell_len(line.plain) + 3 + cell_len(version) <= width:
                line.append("  /  ", style=dim)
                line.append(version, style=muted)
        if width >= breakpoints.WIDTH_CLASSES[1].min_columns:
            tag = "   \u00b7  LAB"
            if cell_len(line.plain) + cell_len(tag) <= width:
                line.append(tag, style=dim)
        return line

    def version_text(self) -> str:
        """The engine build in the header: ``0.2.0 experimental``, or a truth.

        The page title used to sit here; the tab row already names the page,
        so the header shows what is actually installed.  The build file's mtime
        is the cache key, so a rebuild shows up without restarting the lab.
        """
        try:
            path = self.lab_paths.build_file
            engine = self.lab_paths.engine_file
            stamp = (
                path.stat().st_mtime if path.is_file() else 0.0,
                engine.stat().st_mtime if engine.is_file() else 0.0,
            )
        except Exception:  # noqa: BLE001 - a fake paths object in a test
            stamp = (0.0, 0.0)
        if getattr(self, "_version_stamp", None) == stamp and getattr(
            self, "_version_cache", None) is not None:
            return self._version_cache
        version = ""
        try:
            version = str(getattr(catalog.load_build(self.lab_paths), "version", "") or "").strip()
        except Exception:  # noqa: BLE001 - never break the header
            version = ""
        if not version:
            try:
                import json

                raw = json.loads(path.read_text(encoding="utf-8"))
                data = raw if isinstance(raw, dict) else {}
                version = str(
                    data.get("version") or data.get("label") or data.get("engine_version") or ""
                ).strip()
            except Exception:  # noqa: BLE001 - a missing or broken file is not a crash
                version = ""
        text = f"{version} experimental" if version else "no engine yet"
        self._version_stamp = stamp
        self._version_cache = text
        return text

    def _short_tab_bar(self, width: int) -> tuple[Text, list[tuple[int, int, str]]]:
        """Every tab at a narrow width, names shortened, Settings pinned right.

        A/D and Tab still walk this list, so a narrow window never changes the
        language of the bar and never hides a tab.  The regions are recorded
        while the line is built, so a click tests the text that was painted.
        """
        accent = self._role("accent")
        muted = self._role("muted")
        current = self.selected_tab if self.focus_level == "nav" else self.current_page
        # The current tab is accent text, not a painted band: one mark, no fill
        # that can look like several tabs are selected at once.
        active_style = f"bold {accent}"
        pages = self.visible_pages()
        body = Text()
        regions: list[tuple[int, int, str]] = []
        for key in pages:
            if key == "settings":
                continue
            label = f" {self.page_number(key)} {SHORT_NAMES.get(key, key.title())} "
            if cell_len(body.plain):
                body.append(" ")
            start = cell_len(body.plain)
            body.append_text(
                Text(label, style=active_style if key == current else muted)
            )
            regions.append((start, start + cell_len(label), key))
        right = Text()
        if "settings" in pages:
            right = Text(
                f" {self.page_number('settings')} Settings ",
                style=active_style if current == "settings" else muted,
            )
        gap = width - cell_len(body.plain) - cell_len(right.plain)
        if right.plain:
            if gap >= 2:
                body.append(" " * gap)
                start = cell_len(body.plain)
                body.append_text(right)
            else:
                start = cell_len(body.plain)
                body.append_text(right)
            regions.append((start, start + cell_len(right.plain), "settings"))
        elif cell_len(body.plain) > width:
            body.truncate(width, overflow="ellipsis")
            regions = [(start, min(end, width), key) for start, end, key in regions if start < width]
        return body, regions

    def _tab_bar(self, width: int) -> Text:
        accent = self._role("accent")
        muted = self._role("muted")
        dim = self._role("dim")
        current = self.selected_tab if self.focus_level == "nav" else self.current_page
        main = self._tab_names()
        settings = "Settings" if "settings" in self.visible_pages() else ""
        active_style = f"bold {accent}"

        def piece(number: int | None, name: str, key: str) -> Text:
            label = f" {number} {name} " if number is not None else f" {name} "
            return Text(label, style=active_style if key == current else muted)

        parts = [piece(number, name, key) for number, key, name in main]
        keys = [key for _number, key, _name in main]
        right = (
            piece(self.page_number("settings"), settings, "settings")
            if settings
            else Text()
        )
        sep = Text(" ", style=muted)
        if width < NARROW_BAR_COLUMNS:
            text, regions = self._short_tab_bar(width)
            self._tab_regions = (text.plain, regions)
            return text
        # The full bar first; if it cannot fit, keep whole tabs only and never
        # cut one in the middle.  Settings is pinned right.
        body = Text()
        regions = []
        for index, part in enumerate(parts):
            if index:
                body.append("│", style=dim)
            if keys[index] == current:
                body.append("▌", style=active_style)
            start = cell_len(body.plain)
            body.append_text(part)
            regions.append((start, start + cell_len(part.plain), keys[index]))
        gap = width - cell_len(body.plain) - cell_len(right.plain)
        if gap >= 2:
            body.append(" " * gap)
            if current == "settings" and right.plain:
                body.append("▌", style=active_style)
            start = cell_len(body.plain)
            body.append_text(right)
            if right.plain:
                regions.append((start, start + cell_len(right.plain), "settings"))
            self._tab_regions = (body.plain, regions)
            return body
        kept: list[tuple[Text, str]] = []
        for part, key in zip(parts, keys):
            trial = Text()
            for index, (old, _old_key) in enumerate(kept + [(part, key)]):
                if index:
                    trial.append_text(sep)
                trial.append_text(old)
            if cell_len(trial.plain) + 2 + cell_len(right.plain) <= width:
                kept.append((part, key))
        if not kept and parts:
            kept = [
                (part, key)
                for part, key in zip(parts, keys)
                if part.plain.strip().endswith(keymap.SCREEN_TITLES.get(current, ""))
            ]
        body = Text()
        regions = []
        for index, (part, key) in enumerate(kept):
            if index:
                body.append_text(sep)
            start = cell_len(body.plain)
            body.append_text(part)
            regions.append((start, start + cell_len(part.plain), key))
        gap = width - cell_len(body.plain) - cell_len(right.plain)
        if gap >= 1:
            body.append(" " * gap)
            start = cell_len(body.plain)
            body.append_text(right)
            if right.plain:
                regions.append((start, start + cell_len(right.plain), "settings"))
        self._tab_regions = (body.plain, regions)
        return body

    def tab_positions(self, width: int | None = None) -> list[tuple[int, int, str]]:
        """``(start, end, page key)`` for every tab label on the current bar.

        The regions come from the line that was painted (``_tab_bar`` records
        them as it builds the text), so a truncation or a wide glyph can never
        make a click land on the wrong tab.
        """
        try:
            width = int(width or self.size.width or 80)
        except Exception:  # noqa: BLE001 - before the first frame
            width = 80
        # Rebuild from the line that would be painted now.  The cached regions
        # could belong to an older title set (a page renamed, or a test that
        # swaps a name), and a click must never land on the previous layout.
        self._tab_bar(width)
        cached = getattr(self, "_tab_regions", None)
        return list(cached[1]) if cached else []

    def _click_widget(self, event):  # noqa: ANN001 - Textual click event
        """The widget actually under the pointer.

        A click that reaches the shell is reported against the screen, whose
        own coordinates start under the header; the tab bar and the run bar
        are rows above that.  Hit-test from the screen point so a tab click
        is a tab click, not a blank spot.
        """
        try:
            found = self.get_widget_at(int(event.screen_x), int(event.screen_y))
            if isinstance(found, tuple):  # newer Textual: (widget, region)
                found = found[0]
            if found is not None:
                return found
        except Exception:  # noqa: BLE001 - a synthetic click may lack a point
            pass
        return getattr(event, "widget", None)

    def on_click(self, event) -> None:  # noqa: ANN001 - Textual click event
        """Tab bar: select and stay neutral.  Page body: engage the page."""
        widget = self._click_widget(event)
        if widget is None:
            return
        if str(getattr(widget, "id", "") or "") == "tab-bar":
            x = int(getattr(event, "screen_x", getattr(event, "x", -1)))
            for start, end, key in self.tab_positions():
                if start <= x < end:
                    if key == "logs" and not self.run_logs:
                        self.notify("run logs are off; turn them on in Settings with L")
                        event.stop()
                        return
                    self._apply_page(key)
                    self.selected_tab = key
                    self._release_engage()
                    self._apply_level("nav")
                    event.stop()
                    return
            return
        if self._page_in_body(widget):
            self._apply_level("page")

    def on_mouse_scroll_down(self, event) -> None:  # noqa: ANN001 - Textual event
        """Ctrl+wheel moves sideways; a plain wheel keeps its own meaning."""
        if self.focus_level == "nav":
            event.stop()
            event.prevent_default()
            return
        if getattr(event, "ctrl", False) and self._scroll_sideways(1):
            event.stop()
            event.prevent_default()

    def on_mouse_scroll_up(self, event) -> None:  # noqa: ANN001 - Textual event
        if self.focus_level == "nav":
            event.stop()
            event.prevent_default()
            return
        if getattr(event, "ctrl", False) and self._scroll_sideways(-1):
            event.stop()
            event.prevent_default()

    def _scroll_sideways(self, direction: int) -> bool:
        """Scroll the focused widget, else the page, along its own X axis."""
        candidates = []
        try:
            candidates.append(self.focused)
        except Exception:  # noqa: BLE001 - no focus before the first frame
            pass
        candidates.append(self._page_widget())
        for widget in candidates:
            if widget is None:
                continue
            try:
                if widget.virtual_size.width <= widget.size.width:
                    continue
                widget.scroll_relative(x=int(direction) * 4, animate=False)
                return True
            except Exception:  # noqa: BLE001 - a widget with no axis ignores it
                continue
        return False

    def _run_state(self) -> tuple[str, str, str, str, str]:
        """(kind, word, colour role, model, detail) from the live service."""
        try:
            snapshot = self.server.snapshot()
            state = self._live_state(snapshot)
            alive = bool(getattr(snapshot, "alive", False)) or state not in (
                "stopped",
                "",
            )
        except Exception:  # noqa: BLE001 - a fake service has no snapshot
            snapshot = None
            state = ""
            try:
                alive = bool(self.server.is_alive())
            except Exception:  # noqa: BLE001 - a dead service is not running
                alive = False
        # Unloading is still a state the owner must see, even though the
        # process is already gone.
        if not alive and state != "unloading":
            return ("off", "stopped", "muted", "", "")
        model = str(getattr(snapshot, "model", "") or getattr(self.server, "model_name", "") or "")
        port = int(getattr(snapshot, "port", 0) or 8080)
        if state == "failed":
            return ("failed", "failed", "bad", model, str(getattr(snapshot, "detail", "") or ""))
        if state in ("stopping", "unloading"):
            return ("stopping", "unloading", "warn", model, "")
        if state in ("starting", "loading"):
            return ("loading", "loading", "text-soft", model, "")
        if state in ("reading", "generating", "queued", "prefill", "answering"):
            return ("working", "working", "text-soft", model, "")
        return ("ready", "ready", "ok", model, f"http://127.0.0.1:{port}")

    def _load_progress_text(self) -> str:
        """The engine's own percentage, else the stage it is on; never a guess."""
        try:
            lines = [str(line) for line in self.server.feed_lines(80)]
        except Exception:  # noqa: BLE001 - a missing feed is not a crash
            lines = []
        found = engine_percent(lines)
        if found is not None:
            return f"{found[0]}%"
        return load_state(None, lines=lines).progress

    def _run_bar_line(self, width: int) -> Text:
        """One line: state word, model, percent or stage, elapsed, x unload.

        Optional parts are dropped whole when the width runs out, so a word is
        never cut in half and ``x unload`` is always on the bar.
        """
        kind, word, colour, model, detail = self._run_state()
        muted = self._role("muted")
        dim = self._role("dim")
        text_col = self._role("text")
        if kind == "off":
            # A bare "stopped" read like an orphaned status floating under the
            # tabs.  The line now says what is true and what the next key does.
            line = Text("stopped", style=muted)
            tail = "   \u00b7   no model loaded   \u00b7   S starts one"
            if cell_len(line.plain) + cell_len(tail) <= width:
                line.append(tail, style=dim)
            return line
        # A state is a word, never a letter: `o` in the bar read as the page
        # key `o` (refresh/open) and taught the wrong key.
        line = Text()
        if kind != "off":
            line.append("● ", style=f"bold {self._role(colour)}")
        line.append(word, style=f"bold {self._role(colour)}")
        gap = " " * spacing.SPACE_3

        # With nothing loaded there is nothing to unload, so the key is not
        # offered; a ded state word already says the engine is off.
        suffix = Text(gap + "[x] unload", style=muted) if kind != "off" else Text()
        optional: list[tuple[str, str]] = []
        if model:
            optional.append((gap + model, f"bold {text_col}"))
        if kind == "loading":
            progress = self._load_progress_text()
            if progress:
                optional.append((gap + progress, muted))
        seconds = self._run_seconds()
        if seconds >= 1 and kind in ("loading", "stopping", "working"):
            optional.append((f"{gap}{seconds} s", muted))
        for text, style in optional:
            if cell_len(line.plain) + cell_len(text) + cell_len(suffix.plain) <= width:
                line.append(text, style=style)
        if self._lane_state is not None:
            label = lane_line(self._lane_state, width)
            if label:
                lane_text = gap + label
                if cell_len(line.plain) + cell_len(lane_text) + cell_len(suffix.plain) <= width:
                    line.append(lane_text, style=muted)
        line.append_text(suffix)

        right = Text()
        if detail:
            right.append(detail, style=dim)
        if right.plain:
            gap = width - cell_len(line.plain) - cell_len(right.plain)
            if gap >= 2:
                line.append(" " * gap)
                line.append_text(right)
        return line

    def _run_seconds(self) -> int:
        try:
            snapshot = self.server.snapshot()
            started = float(getattr(snapshot, "started_at", 0) or 0)
            state = str(getattr(snapshot, "state", "") or "").lower()
            if started and state in ("starting", "loading", "stopping", "unloading"):
                # H1: the service sets started_at from its clock, which defaults
                # to time.monotonic() (server.py:644, passed through at :898),
                # so both ends must read the monotonic clock.
                return max(0, int(time.monotonic() - started))
        except Exception:  # noqa: BLE001 - a fake service has no clock
            pass
        return 0

    def _toast_text(self) -> str:
        toast = self._toast_widget()
        if toast is None or not toast.fresh():
            return ""
        return str(toast.message or "")

    def _footer_rows(self) -> int:
        """Rows the footer may use, set by the height class.

        Short windows keep two rows, normal windows four, tall windows six.
        The width class sets how many pairs fit on a row; the height class
        sets how many rows are spent on them, so every breakpoint changes
        something the owner can see.
        """
        return breakpoints.footer_rows(self.size.height)

    def _hint_line(self, width: int) -> Text:
        """The page's whole key map, wrapped to the rows the height allows.

        Keys are never invented and never trimmed: when the rows run out the
        block rolls.  PgUp/PgDn page through it while the keys are on the tab
        row, and a ``2/3`` marker says where the shown page sits.
        """
        text_col = self._role("text")
        muted = self._role("muted")
        pairs = self.hint_pairs_now(width)
        if pairs != getattr(self, "_footer_pairs_cache", None):
            # A new page or level starts at its first page of keys.
            self._footer_pairs_cache = pairs
            self._footer_offset = 0
        rows, (page, pages) = keymap.footer_view(
            pairs, width, max_rows=self._footer_rows(), offset=getattr(self, "_footer_offset", 0)
        )
        if pages > 1:
            # Re-wrap leaving room for the ``2/3`` marker, so it can never push
            # a row past the edge.  The marker is at most ``   99/99`` wide.
            reserve = 8
            rows, (page, pages) = keymap.footer_view(
                pairs, max(1, width - reserve),
                max_rows=self._footer_rows(),
                offset=getattr(self, "_footer_offset", 0),
            )
        line = Text()
        for index, row in enumerate(rows):
            if index:
                line.append("\n")
            for position, (key, what) in enumerate(row):
                if position:
                    line.append("   ", style=muted)
                line.append(key, style=f"bold {self._role('accent')} underline")
                line.append(" " + what, style=muted)
        if pages > 1:
            marker = f"   {page + 1}/{pages}"
            if rows:
                line.append(marker, style=muted)
            else:
                line.append(marker.strip(), style=muted)
        return line

    def set_selection_hint(self, text: object) -> None:
        """One row about the selected thing, above the footer.

        Pages keep calling this after a reload or a cursor move.  The shell
        shows the first line only; a page that has nothing extra to say
        returns an empty string and the row falls back to the scroll status.
        While the keys are on the tab row the highlighted thing is a tab, so
        a page timer must not paint its own row sentence over the shell's.
        """
        if self.focus_level == "nav":
            return
        self._paint_hint_text(text)

    def _first_line(self, text: object) -> str:
        """The first non-empty line, cut to the window width with one ellipsis."""
        lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
        if not lines:
            return ""
        line = lines[0]
        width = max(1, int(self.size.width or 80))
        if cell_len(line) <= width:
            return line
        kept: list[str] = []
        used = 0
        for char in line:
            size = cell_len(char)
            if used + size > width - 1:
                break
            kept.append(char)
            used += size
        return "".join(kept) + "\u2026"

    def _scroll_box(self, page):  # noqa: ANN001 - a Textual widget
        """The page's one scrolling box, or None when it all fits."""
        nodes = [page, *page.walk_children()]
        for node in nodes:
            try:
                if node.display and int(node.max_scroll_y or 0) > 0:
                    return node
            except Exception:  # noqa: BLE001 - a widget still building
                continue
        return None

    def _scroll_status(self) -> str:
        """'3 rows below - PgUp/PgDn' while the shown page does not all fit."""
        if self.focus_level != "page":
            return ""
        page = self._page_widget()
        if page is None:
            return ""
        # A page whose body draws its own scrollbar says so, and keeps the
        # row for its content instead of repeating the count.
        if getattr(page, "hides_scroll_hint", False):
            return ""
        # A page with a body that scrolls instead of the page itself knows its
        # own numbers; ask it first so one rule paints this row everywhere.
        known = getattr(page, "scroll_hint", None)
        if callable(known):
            try:
                text = str(known() or "").strip()
            except Exception:  # noqa: BLE001 - a scroll hint never fails a frame
                text = ""
            if text:
                return text
        box = self._scroll_box(page)
        if box is None:
            return ""
        try:
            top = int(box.scroll_offset.y)
            height = int(box.size.height)
            total = int(box.virtual_size.height)
        except Exception:  # noqa: BLE001 - before the first layout
            return ""
        below = max(0, total - top - height)
        above = max(0, top)
        if below <= 0 and above <= 0:
            return ""
        parts: list[str] = []
        if above:
            parts.append(f"{above} row{'s' if above != 1 else ''} above")
        if below:
            parts.append(f"{below} row{'s' if below != 1 else ''} below")
        return ", ".join(parts) + " - PgUp/PgDn"

    def _too_small(self) -> bool:
        """True below the supported minimum, where only the one message shows.

        The CSS hides the frame in that state, but this row is shown and
        hidden from code, so the code must honour the same rule: one centred
        message, never a hint painted over it.
        """
        try:
            return bool(self.screen.has_class("-too-small"))
        except Exception:  # noqa: BLE001 - before the first screen
            return False

    def _paint_hint_text(self, text: object) -> None:
        line = self._first_line(text) or self._scroll_status()
        self.selection_hint = line
        try:
            widget = self.query_one("#hint-row", Static)
            stamp = f"{self.theme}|{line}"
            if self._chrome_cache.get("#hint-row") != stamp:
                self._chrome_cache["#hint-row"] = stamp
                widget.update(line)
            shown = bool(line) and not self._too_small()
            if widget.display != shown:
                widget.display = shown
        except Exception:  # noqa: BLE001 - before the first frame
            pass

    def _paint_selection_hint(self) -> None:
        """Repaint the one row from the showing page, then the scroll state."""
        self._sync_selection_hint()

    def _sync_selection_hint(self) -> None:
        """Ask the showing view what its cursor is on; clear when it has none.

        Pages own the words; the shell owns the one place they are painted, so
        a page switch, a cursor move and a periodic reload all agree and a
        stale sentence can never sit under a different page.  On the tab row
        the highlighted item is a tab, so the sentence names the tab's job.
        """
        if self.focus_level == "nav" and self.active_screen_key() == self.shown_page_key():
            key = self.selected_tab if self.selected_tab in self.visible_pages() else self.current_page
            pitch = PAGE_PITCH.get(key, "")
            name = _page_name(key)
            errors = getattr(self, "_page_errors", {}) or {}
            if key in errors:
                self._paint_hint_text(
                    f"{name} failed to load: {one_line(errors[key])}"
                    "  -  enter opens the error"
                )
                return
            self._paint_hint_text(
                f"{name}: {pitch}  -  enter opens it" if pitch else f"{name}  -  enter opens it"
            )
            return
        text = ""
        page = self._page_widget()
        getter = getattr(page, "selection_hint", None)
        if callable(getter):
            try:
                text = str(getter() or "")
            except Exception:  # noqa: BLE001 - a hint never fails the shell
                text = ""
        self.set_selection_hint(text)

    def _update_chrome(self) -> None:
        """Paint the header, tabs, run bar, rule, hint and bottom row.

        A one-second tick repaints this chrome even when nothing changed, so
        each row is compared by its rendered text first.  A theme change
        changes the key, so the same words are still repainted in the new
        colours.
        """
        if not getattr(self, "_pages_ready", False):
            # The boot card owns the first frame; asking for the tab names
            # here would import every page before that frame is painted.
            return
        width = max(1, int(self.size.width or 80))
        try:
            self._paint_chrome("#header-line", self._header_line(width))
            self._paint_chrome("#tab-bar", self._tab_bar(width))
            self._paint_chrome("#run-bar", self._run_bar_line(width))
            self._paint_chrome(
                "#header-rule",
                Text("═" * width, style=self._role("dim")),
            )
            self._paint_chrome("#hint-bar", self._hint_line(width))
            self._paint_selection_hint()
        except Exception:  # noqa: BLE001 - the frame may precede the widgets
            pass

    def _paint_chrome(self, selector: str, value: Text) -> None:
        """Update a chrome row only when its text or theme changed."""
        try:
            widget = self.query_one(selector, Static)
        except Exception:  # noqa: BLE001 - before the first frame
            return
        stamp = f"{self.theme}|{value.plain}|{value.spans!r}"
        if self._chrome_cache.get(selector) == stamp:
            return
        self._chrome_cache[selector] = stamp
        widget.update(value)

    def shown_page_key(self) -> str:
        """The page widget the host is showing: ``editor`` over ``models``.

        The model editor lives in the page host as a second view of Models,
        not as a tab.  Every key and every hint must name the view the owner
        can actually see, so the editor is its own screen key here.
        """
        if self.current_page == "models":
            try:
                switcher = self.query_one("#page-host", ContentSwitcher)
                if str(switcher.current or "") == "page-editor":
                    return "editor"
            except Exception:  # noqa: BLE001 - the host may not be mounted yet
                pass
        return self.current_page

    def active_screen_key(self) -> str:
        """The key of the top pushed screen, else the view on show."""
        for screen in reversed(list(self.screen_stack[1:])):
            key = str(getattr(screen, "SCREEN_KEY", "") or "")
            if key:
                return key
        return self.shown_page_key()

    def hint_pairs_now(self, width: int = 0) -> list[tuple[str, str]]:
        """The showing screen's own keys, at both levels.

        The footer is the page's map (owner order 2026-12-02): it never falls
        back to a global legend because the tab row has the keys.  While the
        keys sit on the tab row the page's verbs do not work, so the footer
        names the tab row's keys instead.  ``width`` is kept so a caller may
        ask for a fitted list.
        """
        if self.focus_level == "nav" and self.active_screen_key() == self.shown_page_key():
            return keymap.tab_pairs()
        screen = self.active_screen_key()
        has_items = True
        if screen == self.shown_page_key():
            has_items = self._page_has_items()
        return keymap.hint_pairs(screen, width, has_items=has_items)

    def _page_has_items(self, page: str | None = None) -> bool:
        """Does the shown page have something its keys can act on?

        A page may answer directly with ``has_items()``.  Pages that predate
        that hook are read through the interface they already expose: an
        empty selection hint means nothing is under the cursor.
        """
        widget = self._page_widget(page)
        probe = getattr(widget, "has_items", None)
        if callable(probe):
            try:
                return bool(probe())
            except Exception:  # noqa: BLE001 - an unknown page keeps its keys
                return True
        hint = getattr(widget, "selection_hint", None)
        if callable(hint):
            try:
                return bool(str(hint() or "").strip())
            except Exception:  # noqa: BLE001 - an unknown page keeps its keys
                return True
        return True

    def hint_text(self) -> str:
        """The page's whole footer legend on one line (the shell wraps it)."""
        return "   ".join(
            f"{key} {what}" for key, what in self.hint_pairs_now(0)
        )

    def _update_hint(self) -> None:
        try:
            width = max(1, int(self.size.width or 80))
            self._paint_chrome("#hint-bar", self._hint_line(width))
            self._paint_selection_hint()
        except Exception:  # noqa: BLE001 - the frame may precede the widget
            pass

    def _update_chip(self) -> None:
        page = self._page_widget()
        if page is None:
            return
        text = str(getattr(page, "status", "") or "READY")
        state = "ok"
        if any(word in text for word in ("FAIL", "ERROR", "REFIX", "WRONG", "REFUSED")):
            state = "error"
        elif any(
            word in text for word in ("NO ", "NOT ", "IDLE", "PLACEHOLDER", "READ-ONLY", "TAIL", "PENDING")
        ):
            state = "neutral"
        chip = self.query("#build-chip")
        if not chip:
            return
        stamp = f"{text}|{state}"
        if getattr(self, "_chip_stamp", None) != stamp:
            self._chip_stamp = stamp
            chip.first(StatusChip).set_text(text, state)

    def _toast_widget(self) -> Toast | None:
        try:
            return self.query_one("#toast-line", Toast)
        except Exception:  # noqa: BLE001 - before the first frame
            return None

    def show_toast(
        self, message: object, *, error: bool = False, severity: str = ""
    ) -> str:
        """Every action result lands here: one line, six seconds.

        The same result is kept in the notices ring, so a message that scrolled
        away can still be read and copied (V-CORE-11).
        """
        text = one_line(message)
        if not text:
            return ""
        recorder = getattr(self, "_record_notice", None)
        if callable(recorder):
            try:
                recorder(text, severity or ("error" if error else "information"))
            except Exception:  # noqa: BLE001 - a notice never fails an action
                pass
        toast = self._toast_widget()
        if toast is None:
            return text
        toast.show(text)
        toast.set_class(bool(error), "-error")
        if self._toast_timer is not None:
            try:
                self._toast_timer.stop()
            except Exception:  # noqa: BLE001 - a dead timer is fine
                pass
            self._toast_timer = None
        try:
            self._toast_timer = self.set_timer(
                toast.life, self._expire_toast, name="toast-life"
            )
        except Exception:  # noqa: BLE001 - no timer before mount
            self._toast_timer = None
        self._update_chrome()
        return text

    def clear_toast(self) -> None:
        toast = self._toast_widget()
        if toast is not None:
            toast.clear()
            toast.remove_class("-error")
        if self._toast_timer is not None:
            try:
                self._toast_timer.stop()
            except Exception:  # noqa: BLE001
                pass
            self._toast_timer = None
        self._update_chrome()

    def toast_text(self) -> str:
        toast = self._toast_widget()
        return toast.message if toast is not None else ""

    def _expire_toast(self) -> None:
        self._toast_timer = None
        toast = self._toast_widget()
        if toast is not None:
            toast.expire()
            if not toast.fresh():
                toast.remove_class("-error")
        self._update_chrome()

    def notify(
        self,
        message: str,
        *,
        title: str = "",
        severity: str = "information",
        timeout: float | None = None,
        markup: bool = True,
    ) -> None:
        """Textual's notification, routed to the one status line."""

        self.show_toast(
            message,
            error=severity in ("error", "warning"),
            severity=severity,
        )
        # An action result means the server may have changed state; keep the
        # load/unload screen in step with it instead of waiting for the tick.
        try:
            self._sync_server_screen()
        except Exception:  # noqa: BLE001 - a status line never fails an action
            pass

    async def _check_bindings(self, key: str, priority: bool = False) -> bool:
        """The next key clears the status line, before it does its own job."""
        self.clear_toast()
        return await super()._check_bindings(key, priority)

    def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        """A key with no binding clears the status line too."""
        self.clear_toast()

