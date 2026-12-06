"""Shell only: rail, tab bar, hint bar, page host, keys.

No panel is built here.  A page is mounted, and the shell asks it for status.
Every key comes from :mod:`hyperlab.keymap`; the shell owns navigation, the
tab bar and the questions that touch the running model.

Tab order is the legacy one: Engine (the old Build tab), Models, Launchers,
Server, Architecture, Logs, with Settings pinned last.  Launchers and
Architecture are optional pages: they are imported lazily, and a page that is
not there yet is skipped instead of stopping the lab.
"""

from __future__ import annotations

import asyncio
import importlib
import time
from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual.app import App, ComposeResult
from textual.await_complete import AwaitComplete
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import ContentSwitcher, Static
from textual.worker import WorkerState

from . import brand, catalog, crashlog, keymap
from .actions import ActionResult
from .components import Dialog, MenuScreen, RunBar, StatusChip, Toast, one_line
from .pages import EnginePage, LogsPage, ModelsPage, ServerPage, SettingsPage
from .pages.onboarding import (
    BootScreen,
    OnboardingScreen,
    PageScreen,
    should_show,
)
from .pages.setup import SetupPage
from .pages.task import LoadScreen, TaskModel, TaskPage, UnloadScreen
from .pages.task.load import engine_percent, load_state
from .services import server as server_service
from .services.lane import ExecutionLane
from .services.lane_status import lane_line
from .tokens import breakpoints, motion, palette, spacing
from .tokens.theme import build_themes, refresh_seconds

# The tabs are the job, in the order the job happens.  Settings is pinned last.
# Logs is no longer a tab: the Server page hosts the same log surface.

_CORE_CLASSES = {
    "engine": EnginePage,
    "models": ModelsPage,
    "server": ServerPage,
    "logs": LogsPage,
    "settings": SettingsPage,
}

# key, glyph, name, module, class, optional
_PAGE_ORDER = (
    ("engine", "\u25c6", "Build", None, None, False),
    ("models", "\u25a4", "Models", None, None, False),
    ("launchers", "\u25a3", "Launchers", "hyperlab.pages.launchers.page", "LaunchersPage", True),
    ("server", "\u25c9", "Server", None, None, False),
    ("architecture", "\u25a7", "Architecture", "hyperlab.pages.architecture.page", "ArchitecturePage", True),
)
_SETTINGS = ("settings", "\u229e", "Settings", None, None, False)

# Composed but never tabbed.  The Server page owns the visible log surface;
# the Logs widget stays mounted so internal links still resolve.
_HIDDEN_PAGES = (
    ("logs", "\u2261", "Logs", None, None, False),
)

# The narrow bar keeps every tab and shortens the names (legacy TabShort).
SHORT_NAMES = {
    "engine": "Build",
    "models": "Models",
    "launchers": "Launch",
    "server": "Server",
    "architecture": "Arch",
    "logs": "Logs",
    "settings": "Settings",
}
# Below the compact boundary the bar uses the short names, so the width
# class and the chrome agree: compact always fits every tab on one row.
NARROW_BAR_COLUMNS = breakpoints.WIDTH_CLASSES[1].min_columns

# One plain sentence per tab, painted under the tab row while the keys are on
# it.  A first-time owner must be able to say what each tab is for without
# opening it.
PAGE_PITCH = {
    "engine": "build and install the engine for this PC",
    "models": "find the model files this PC can run",
    "launchers": "saved ways to start a model, with their settings",
    "server": "what the running server is doing right now",
    "architecture": "one model: layers, routing, KV and context",
    "logs": "the files the lab writes, live",
    "settings": "where the lab keeps its data and how it behaves",
}

_PAGE_NAMES = {row[0]: row[2] for row in (*_PAGE_ORDER, *_HIDDEN_PAGES, _SETTINGS)}

# Every composed page, in tab order, including the hidden ones: the CLI lists
# them and the structure test reads them.  The tab bar itself follows
# _PAGE_ORDER and leaves Logs out.
PAGE_NAMES = [row[2] for row in (*_PAGE_ORDER, *_HIDDEN_PAGES, _SETTINGS)]


def _page_name(key: str) -> str:
    """The tab's own name, as the bar shows it."""
    return _PAGE_NAMES.get(str(key), str(key).replace("_", " ").title())



def _resolve(key: str, module: str | None, name: str | None) -> type | None:
    if key in _CORE_CLASSES:
        return _CORE_CLASSES[key]
    if not module or not name:
        return None
    try:
        loaded = importlib.import_module(module)
        return getattr(loaded, name)
    except Exception:  # noqa: BLE001 - a page another agent is writing is optional
        return None


class HyperLab(App):
    """The lab shell: a rail, a hint bar and one page host."""

    CSS_PATH = str(__import__("pathlib").Path(__file__).with_name("styles") / "base.tcss")
    TITLE = brand.TITLE
    DEFAULT_CSS = """
    #build-chip {
        display: none;
    }
    #tab-index {
        display: none;
    }
    #hint-bar {
        height: auto;
        padding: 0;
        background: transparent;
    }
    #hint-row {
        height: auto;
        max-height: 1;
        padding: 0;
        background: transparent;
    }
    /* A cursor is text, not a painted band: one accent row, no fill that can
       look like several rows are selected while the keys repeat. */
    DataTable > .datatable--cursor {
        background: transparent;
        color: $primary;
    }
    DataTable > .datatable--hover {
        background: transparent;
    }
    DataTable:focus > .datatable--cursor {
        background: transparent;
        color: $primary;
        text-style: bold;
    }
    """
    BINDINGS = [
        *[
            Binding(str(number), f"show_index({number})", f"Page {number}", show=False)
            for number in range(1, 10)
        ],
        Binding("tab", "next_tab", "Next tab", show=False, priority=True),
        Binding("shift+tab", "previous_tab", "Previous tab", show=False, priority=True),
        Binding("left", "tab_previous", "Previous tab", show=False),
        Binding("right", "tab_next", "Next tab", show=False),
        Binding("enter", "nav_open", "Open", show=False),
        # Space is a page key (tick a toggle), never a second Enter.
        Binding("w", "cursor_up", "Up", show=False),
        Binding("s", "cursor_down", "Down", show=False),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("pageup", "page_up", "Page up", show=False),
        Binding("pagedown", "page_down", "Page down", show=False),
        Binding("home", "cursor_home", "First", show=False),
        Binding("end", "cursor_end", "Last", show=False),
        Binding("escape", "back", "Back", show=False),
        Binding("backspace", "backspace", "Back", show=False),
        Binding("q", "ask_quit", "Quit"),
        Binding("question_mark", "help", "Keys"),
        Binding("ctrl+c", "ctrl_c", "Stop or quit", show=False, priority=True),
        Binding("x", "stop_model", "Unload model", show=False),
        Binding("b", "back_to_task", "Back to task", show=False),
        Binding("delete", "remove_selected", "Remove", show=False),
        Binding("0", "show_settings", "Settings", show=False),
    ]

    def __init__(
        self,
        lab_paths: catalog.LabPaths | None = None,
        *,
        splash: bool | None = None,
        onboarding: bool | None = None,
    ) -> None:
        # ANSI colours stay native: ansi_default then means the terminal's own
        # default background, so the window really is transparent and the host
        # editor theme shows through.  A hex role is still emitted as hex.
        super().__init__(ansi_color=True)
        self.lab_paths = lab_paths or catalog.paths()
        self.current_page = "engine"
        # The gearbox: 'nav' means the tab row owns the keys; 'page' means the
        # open page does.  selected_tab is the row highlighted in 'nav'.
        self.focus_level = "nav"
        self.selected_tab = "engine"
        self.run_logs = True
        self.boot_anim = True
        self.refresh_tick = refresh_seconds()
        self._theme_name = palette.DEFAULT_THEME
        self._read_prefs()
        self._layout_timer: Timer | None = None
        self._refresh_timer: Timer | None = None
        self._toast_timer: Timer | None = None
        self._page_classes: dict[str, type] | None = None
        self._chrome_cache: dict[str, str] = {}
        self.server = server_service.get_service()
        self.task_origin: str | None = None
        # The first-run checklist is opt-in in a headless run.  The boot card
        # runs on an interactive start, never headless by default, and only
        # while the persisted boot animation setting is on.
        self.onboarding_wanted = (
            (not self.is_headless) if onboarding is None else bool(onboarding)
        )
        self._onboarding_forced = onboarding is not None
        self._splash_arg = splash
        self.splash_wanted = False
        self._pushed_phase = ""
        self._load_dismissed = ""
        self._unload_shown = False
        self._adopted_server = False
        self._lane_state = None
        self.lane = ExecutionLane(on_change=self._lane_changed)
        self.selection_hint = ""
        self._leave_engine_running = False
        # Always register: _stop_on_exit reads keep_running at close time, so a
        # setting turned on or off during the session is honoured either way.
        import atexit

        atexit.register(self._stop_on_exit)
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = self._theme_name

    def _read_prefs(self) -> None:
        """settings.json before the first frame: run_logs, tick and theme."""
        info = catalog.load_settings(self.lab_paths)
        text = str(info.run_logs or "").strip().lower()
        self.run_logs = True if not text else text not in ("false", "0", "off", "no")
        boot = info.raw.get("boot_anim")
        boot_text = "" if boot is None else str(boot).strip().lower()
        self.boot_anim = boot_text not in ("false", "0", "off", "no")
        try:
            tick = int(str(info.tick).strip())
        except (TypeError, ValueError):
            tick = int(refresh_seconds())
        self.refresh_tick = float(max(1, min(5, tick)))
        saved_theme = str(info.raw.get("theme") or "").strip()
        if saved_theme in palette.THEME_ORDER:
            self._theme_name = saved_theme
        # Opt-in only: closing the lab normally unloads the model and stops
        # the server, so no engine is left holding VRAM.
        keep = info.raw.get("keep_running_on_exit")
        keep_text = "" if keep is None else str(keep).strip().lower()
        self.keep_running = keep_text in ("true", "1", "on", "yes")

    # --- page registry ---------------------------------------------------
    def _pages(self) -> dict[str, type]:
        if self._page_classes is None:
            found: dict[str, type] = {}
            for key, _glyph, _name, module, name, _optional in (
                *_PAGE_ORDER,
                *_HIDDEN_PAGES,
                _SETTINGS,
            ):
                cls = _resolve(key, module, name)
                if cls is not None:
                    found[key] = cls
            self._page_classes = found
        return self._page_classes

    def _tabs(self, *, include_hidden: bool = False) -> list[tuple[str, str, str]]:
        """Visible tabs in bar order: (key, glyph, name), Settings last."""
        pages = self._pages()
        tabs: list[tuple[str, str, str]] = []
        for key, glyph, name, _module, _cls, _optional in (*_PAGE_ORDER, _SETTINGS):
            if key not in pages:
                continue
            if key == "logs" and not self.run_logs and not include_hidden:
                continue
            tabs.append((key, glyph, name))
        return tabs

    def visible_pages(self) -> list[str]:
        return [key for key, _glyph, _name in self._tabs()]

    def _numbered_pages(self) -> list[str]:
        """Every visible tab, in bar order, Settings included."""
        return list(self.visible_pages())

    def page_number(self, page: str) -> int:
        """The digit that opens ``page``, in bar order; 0 when it is hidden."""
        order = self._numbered_pages()
        return order.index(page) + 1 if page in order else 0

    def compose(self) -> ComposeResult:
        pages = self._pages()
        with Vertical(id="root"):
            yield Static("", id="header-line")
            yield Static("", id="tab-bar")
            yield RunBar("", id="run-bar")
            yield Static("", id="header-rule")
            yield ContentSwitcher(
                *[
                    cls(id=f"page-{key}", classes="page")
                    for key, cls in pages.items()
                ],
                id="page-host",
                initial="page-engine",
            )
            yield Toast(id="toast-line")
            yield Static("", id="hint-row")
            yield Static("", id="hint-bar")
            with Vertical(id="tab-index"):
                for key, _glyph, name, _module, _cls, _optional in (*_PAGE_ORDER, _SETTINGS):
                    if key not in pages:
                        continue
                    item = Static(name, id=f"nav-{key}")
                    if key == "logs" and not self.run_logs:
                        item.display = False
                    yield item
            yield StatusChip("STARTING", "neutral", id="build-chip")
            yield Static(
                f"{brand.FAMILY} needs at least "
                f"{breakpoints.MIN_COLUMNS}x{breakpoints.MIN_ROWS}.",
                id="too-small",
            )

    def on_mount(self) -> None:
        for hidden in ("#build-chip", "#tab-index"):
            try:
                self.query_one(hidden).display = False
            except Exception:  # noqa: BLE001 - an optional widget may be absent
                pass
        self._apply_page(self.current_page if self.current_page in self._pages() else "engine")
        self.call_after_refresh(self._apply_layout)
        self.call_after_refresh(self._apply_level, "nav")
        self._refresh_timer = self.set_interval(
            self.refresh_tick, self._refresh_visible, name="visible-refresh"
        )
        self._open_first_run()

    def _open_first_run(self) -> None:
        """The boot card, then the checklist once; never headless by default."""
        requested = (
            (not self.is_headless)
            if self._splash_arg is None
            else bool(self._splash_arg)
        )
        self.splash_wanted = bool(requested and self.boot_anim)
        if self.splash_wanted:
            try:
                self.push_screen(BootScreen(), self._boot_closed)
                return
            except Exception:  # noqa: BLE001 - a boot card never stops the lab
                pass
        self._open_onboarding()

    def _boot_closed(self, _result=None) -> None:
        """The boot card is gone: the lab opens at Build, on the tab row."""
        try:
            self._apply_page("engine")
            self._apply_level("nav")
        except Exception:  # noqa: BLE001 - the shell is already built
            pass
        self.call_after_refresh(self._sync_selection_hint)
        self._open_onboarding()

    def _open_onboarding(self) -> None:
        headless = bool(self.is_headless)
        try:
            if self.onboarding_wanted and should_show(self.lab_paths):
                if not headless or self._onboarding_forced:
                    self.push_screen(OnboardingScreen(self.lab_paths))
        except Exception:  # noqa: BLE001 - a first-run card never stops the lab
            pass

    # --- layout ---------------------------------------------------------
    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        # One debounced layout pass owns both the classes and the chrome, so a
        # dragged window cannot repaint the frame on every pixel of travel.
        self._schedule_layout()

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
        self._update_chrome()

    # --- chrome: header, tab bar, run bar, rule, hint, status -------------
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
        line = Text()
        line.append(brand.PRODUCT, style=f"bold {text_col}")
        if width >= breakpoints.WIDTH_CLASSES[1].min_columns:
            if cell_len(line.plain) + 3 + cell_len(version) <= width:
                line.append("  /  ", style=dim)
                line.append(version, style=muted)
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

    def _short_tab_bar(self, width: int) -> Text:
        """Every tab at a narrow width, names shortened, Settings pinned right.

        A/D and Tab still walk this list, so a narrow window never changes the
        language of the bar and never hides a tab.
        """
        accent = self._role("accent")
        muted = self._role("muted")
        current = self.selected_tab if self.focus_level == "nav" else self.current_page
        # The current tab is accent text, not a painted band: one mark, no fill
        # that can look like several tabs are selected at once.
        active_style = f"bold {accent}"
        pages = self.visible_pages()
        body = Text()
        for key in pages:
            if key == "settings":
                continue
            label = f" {self.page_number(key)} {SHORT_NAMES.get(key, key.title())} "
            if cell_len(body.plain):
                body.append(" ")
            body.append_text(
                Text(label, style=active_style if key == current else muted)
            )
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
                body.append_text(right)
            else:
                body.append_text(right)
        elif cell_len(body.plain) > width:
            body.truncate(width, overflow="ellipsis")
        return body

    def _tab_bar(self, width: int) -> Text:
        accent = self._role("accent")
        muted = self._role("muted")
        current = self.selected_tab if self.focus_level == "nav" else self.current_page
        main = self._tab_names()
        settings = (
            "Settings" if "settings" in self.visible_pages() else ""
        )
        active_style = f"bold {accent}"

        def piece(number: int | None, name: str, key: str) -> Text:
            label = f" {number} {name} " if number is not None else f" {name} "
            return Text(label, style=active_style if key == current else muted)

        parts = [piece(number, name, key) for number, key, name in main]
        right = (
            piece(self.page_number("settings"), settings, "settings")
            if settings
            else Text()
        )
        sep = Text(" ", style=muted)
        if width < NARROW_BAR_COLUMNS:
            return self._short_tab_bar(width)
        # The full bar first; if it cannot fit, keep whole tabs only and never
        # cut one in the middle.  Settings is pinned right.
        body = Text()
        for index, part in enumerate(parts):
            if index:
                body.append_text(sep)
            body.append_text(part)
        gap = width - cell_len(body.plain) - cell_len(right.plain)
        if gap >= 2:
            body.append(" " * gap)
            body.append_text(right)
            return body
        kept: list[Text] = []
        for part in parts:
            trial = Text()
            for index, old in enumerate(kept + [part]):
                if index:
                    trial.append_text(sep)
                trial.append_text(old)
            if cell_len(trial.plain) + 2 + cell_len(right.plain) <= width:
                kept.append(part)
        if not kept and parts:
            kept = [part for part in parts if part.plain.strip().endswith(
                keymap.SCREEN_TITLES.get(current, "")
            )]
        body = Text()
        for index, part in enumerate(kept):
            if index:
                body.append_text(sep)
            body.append_text(part)
        gap = width - cell_len(body.plain) - cell_len(right.plain)
        if gap >= 1:
            body.append(" " * gap)
            body.append_text(right)
        return body

    def tab_positions(self, width: int | None = None) -> list[tuple[int, int, str]]:
        """``(start, end, page key)`` for every tab label on the current bar."""
        try:
            width = int(width or self.size.width or 80)
        except Exception:  # noqa: BLE001 - before the first frame
            width = 80
        if width < NARROW_BAR_COLUMNS:
            out: list[tuple[int, int, str]] = []
            x = 0
            pages = self.visible_pages()
            for key in pages:
                if key == "settings":
                    continue
                label = f" {self.page_number(key)} {SHORT_NAMES.get(key, key.title())} "
                if x:
                    x += 1
                out.append((x, x + len(label), key))
                x += len(label)
            if "settings" in pages:
                label = f" {self.page_number('settings')} Settings "
                start = max(0, width - len(label))
                out.append((start, start + len(label), "settings"))
            return out
        out = []
        x = 0
        for index, (number, key, name) in enumerate(self._tab_names()):
            if index:
                x += 1
            label = f" {number} {name} "
            out.append((x, x + len(label), key))
            x += len(label)
        if "settings" in self.visible_pages():
            label = f" {self.page_number('settings')} Settings "
            start = max(0, width - len(label))
            out.append((start, start + len(label), "settings"))
        return out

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

    def apply_lab_paths(self, lab: catalog.LabPaths) -> None:
        """A saved path change feeds every page; no page keeps the old home."""
        self.lab_paths = lab
        for key in self._pages():
            widget = self._page_widget(key)
            reload = getattr(widget, "reload", None)
            if not callable(reload):
                continue
            try:
                reload()
            except Exception:  # noqa: BLE001 - a missing file is not fatal
                continue
        self._update_chrome()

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

    def submit(self, name: str, work, *, key: str | None = None, priority: int = 0) -> int:
        """Queue one job on the lane; the UI thread never runs it."""
        return self.lane.submit(name, work, key=key, priority=priority)

    def _lane_changed(self, state) -> None:  # noqa: ANN001 - LaneState
        """The lane reports from its own thread; repaint on the UI thread."""
        self._lane_state = state
        try:
            self.call_from_thread(self._paint_lane)
        except Exception:  # noqa: BLE001 - the app may be closing
            pass

    def _paint_lane(self) -> None:
        try:
            self._update_chrome()
        except Exception:  # noqa: BLE001 - before the first frame
            pass

    def _run_bar_line(self, width: int) -> Text:
        """One line: state word, model, percent or stage, elapsed, x unload.

        Optional parts are dropped whole when the width runs out, so a word is
        never cut in half and ``x unload`` is always on the bar.
        """
        kind, word, colour, model, detail = self._run_state()
        muted = self._role("muted")
        dim = self._role("dim")
        text_col = self._role("text")
        # A state is a word, never a letter: `o` in the bar read as the page
        # key `o` (refresh/open) and taught the wrong key.
        line = Text()
        line.append(word, style=f"bold {self._role(colour)}")
        gap = " " * spacing.SPACE_3

        # With nothing loaded there is nothing to unload, so the key is not
        # offered; a ded state word already says the engine is off.
        suffix = Text(gap + "x unload", style=muted) if kind != "off" else Text()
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

        Keys are never invented and never silently dropped: when the rows run
        out, the last row ends with ``+N in ?`` and the help key lists the
        rest.
        """
        text_col = self._role("text")
        muted = self._role("muted")
        rows = keymap.wrap_pairs(
            self.hint_pairs_now(width), width, max_rows=self._footer_rows()
        )
        line = Text()
        for index, row in enumerate(rows):
            if index:
                line.append("\n")
            for position, (key, what) in enumerate(row):
                if position:
                    line.append("   ", style=muted)
                if key.startswith("+"):
                    # The overflow token is a pointer to help, not a key.
                    line.append(key, style=muted)
                    line.append(" " + what, style=muted)
                    continue
                line.append(key, style=f"bold {text_col}")
                line.append(" " + what, style=muted)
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

    def _paint_hint_text(self, text: object) -> None:
        line = self._first_line(text) or self._scroll_status()
        self.selection_hint = line
        try:
            widget = self.query_one("#hint-row", Static)
            stamp = f"{self.theme}|{line}"
            if self._chrome_cache.get("#hint-row") != stamp:
                self._chrome_cache["#hint-row"] = stamp
                widget.update(line)
            shown = bool(line)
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
        width = max(1, int(self.size.width or 80))
        try:
            self._paint_chrome("#header-line", self._header_line(width))
            self._paint_chrome("#tab-bar", self._tab_bar(width))
            self._paint_chrome("#run-bar", self._run_bar_line(width))
            self._paint_chrome("#header-rule", Text("-" * width))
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

    # --- hint bar -------------------------------------------------------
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

    # --- pages ----------------------------------------------------------
    def _page_widget(self, page: str | None = None):
        key = page if page is not None else self.shown_page_key()
        try:
            return self.query_one(f"#page-{key}")
        except Exception:  # noqa: BLE001 - not mounted yet
            return None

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

    def _apply_page(self, page: str) -> None:
        pages = self._pages()
        if page not in pages:
            return
        if page == "logs" and not self.run_logs:
            return
        self.current_page = page
        self.selected_tab = page
        try:
            self.query_one("#page-host", ContentSwitcher).current = f"page-{page}"
        except Exception:  # noqa: BLE001 - the host may not be mounted yet
            pass
        # Show the page first, then read its data.  A page reload can touch the
        # disk; doing it inline made every tab switch wait on file IO.
        self.call_after_refresh(self._reload_page, page)
        if self.focus_level == "nav":
            # A page that is already on screen shows the row the next key
            # would act on; no page arrives with an invisible cursor.
            self._prime_page_selection(page)
        self._update_chip()
        self._update_chrome()
        self._apply_level()

    def _prime_page_selection(self, page: str) -> None:
        widget = self._page_widget(page)
        home = getattr(widget, "cursor_home", None)
        if not callable(home):
            return
        try:
            home()
        except Exception:  # noqa: BLE001 - an empty page has nothing to select
            pass

    # --- gearbox: nav or page ------------------------------------------
    def _apply_level(self, level: str | None = None) -> None:
        """Paint the level class, move focus and repaint the hint bar."""
        if level is not None:
            self.focus_level = "page" if str(level) == "page" else "nav"
        if self.focus_level == "nav":
            self.selected_tab = self.current_page
        try:
            screen = self.screen
        except Exception:  # noqa: BLE001 - before the first screen
            return
        try:
            screen.set_class(self.focus_level == "nav", "-level-nav")
            screen.set_class(self.focus_level == "page", "-level-page")
        except Exception:  # noqa: BLE001 - a screen without classes
            pass
        if self.focus_level == "nav":
            try:
                screen.set_focus(None)
            except Exception:  # noqa: BLE001 - nothing to blur
                pass
        else:
            self._focus_page(self.shown_page_key())
        self._sync_selection_hint()
        self._update_chrome()
        self._update_hint()

    def set_level(self, level: str) -> None:
        self._apply_level(level)

    def _focus_first_row(self) -> None:
        self._hook("cursor_home")

    def _page_at_first(self) -> bool:
        page = self._page_widget()
        check = getattr(page, "at_first_row", None)
        if not callable(check):
            return False
        try:
            return bool(check())
        except Exception:  # noqa: BLE001 - a page hook never crashes the shell
            return False

    def _page_in_body(self, widget) -> bool:  # noqa: ANN001 - a Textual widget
        node = widget
        while node is not None:
            if str(getattr(node, "id", "") or "") == "page-host":
                return True
            if "page" in (getattr(node, "classes", ()) or ()):
                return True
            node = getattr(node, "parent", None)
        return False

    def _allow_page_switch(self) -> bool:
        """True when the page under the chrome may change.

        A modal or a pushed screen owns the keys.  The load view is the one
        documented exception: Tab and a digit leave it, so a long load never
        holds the bar hostage.
        """
        if self._modal_open():
            return False
        if self._pushed("load") is not None:
            self._load_dismissed = "load"
            self._dismiss_pushed("load")
        self._leave_build_screen()
        return len(self.screen_stack) <= 1

    def _leave_build_screen(self) -> None:
        """Leaving the Build screen is navigation, never a block.

        The build runs in a worker and the page keeps its state, so a jump to
        another tab closes the screen and the log keeps filling behind it.
        A dialog still owns the keys; only the build screen is left here.
        """
        if self._modal_open():
            return
        if self._pushed("build") is not None:
            self._dismiss_pushed("build")

    def _select_tab(self, delta: int) -> None:
        if not self._allow_page_switch():
            return
        tabs = self.visible_pages()
        if not tabs:
            return
        try:
            index = tabs.index(self.selected_tab)
        except ValueError:
            index = tabs.index(self.current_page) if self.current_page in tabs else 0
        key = tabs[(index + int(delta)) % len(tabs)]
        if key == "logs" and not self.run_logs:
            key = self.current_page
        if self.focus_level == "nav":
            # A tab switch shows the page and leaves the keys on the tab row:
            # Left/Right flip through tabs, Down/Enter open the one in view.
            self._apply_page(key)
            self._apply_level("nav")
            return
        self.selected_tab = key
        self._update_chrome()
        # Inside a page, a/d (and Tab) reach here when the page had no
        # sideways move of its own.  Show the tab it lands on at once, so the
        # owner is never stuck on one page with only the highlight moving.
        self._apply_page(key)

    def _open_selected(self, *, engage: bool, act: bool = False) -> None:
        page = self.selected_tab if self.selected_tab in self.visible_pages() else self.current_page
        if page == "logs" and not self.run_logs:
            self.notify("run logs are off; turn them on in Settings with L")
            return
        self._apply_page(page)
        if engage:
            self._apply_level("page")
            self._focus_first_row()
            if act:
                self._activate_page_enter()
        else:
            self._apply_level("nav")

    def _activate_page_enter(self) -> None:
        """Run the shown page's own Enter action while keeping focus on it."""
        page = self._page_widget()
        if page is None:
            return
        row = next(
            (item for item in keymap.screen_keys(self.shown_page_key())
             if item.key == "enter" and item.action),
            None,
        )
        if row is None or not getattr(row, "eager", False):
            return
        action = getattr(page, f"action_{row.action}", None)
        if not callable(action):
            return
        try:
            action()
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            self.show_toast(f"the action did not run: {exc}", error=True)

    def _focus_page(self, page: str | None = None) -> None:
        """Put focus on the page, so its own keys and the shell keys both work."""
        widget = self._page_widget(page)
        focus = getattr(widget, "focus", None)
        if callable(focus):
            try:
                focus()
            except Exception:  # noqa: BLE001 - a page may not be focusable yet
                pass
    def _reload_page(self, page: str) -> None:
        widget = self._page_widget(page)
        if widget is None:
            return
        reload = getattr(widget, "reload", None)
        if callable(reload):
            try:
                reload()
            except Exception:  # noqa: BLE001 - a missing file is not fatal
                pass

    def _refresh_visible(self) -> None:
        # One chrome pass per tick: every row is cache-compared, so unchanged
        # text costs a string compare, not a repaint.  The page owns its own
        # file IO; only a page that asks for TICK_RELOAD pays for it, and a
        # pushed screen pays for nothing behind it.
        self._adopt_orphan_server()
        self._sync_server_screen()
        if not self.screen.has_class("-too-small") and not self._view_on_top():
            current = self._page_widget(self.current_page)
            if bool(getattr(current, "TICK_RELOAD", False)):
                self._reload_page(self.current_page)
        self._update_chip()
        self._update_chrome()

    def _view_on_top(self) -> bool:
        """True while a dialog or a pushed screen covers the pages."""
        return self._modal_open() or len(self.screen_stack) > 1

    def action_show_index(self, number: int) -> None:
        if not self._allow_page_switch():
            return
        tabs = self._numbered_pages()
        if 1 <= int(number) <= len(tabs):
            key = tabs[int(number) - 1]
            if key == "logs" and not self.run_logs:
                self.notify("run logs are off; turn them on in Settings with L")
                return
            # A digit opens the tab and engages it: one press, not a press and
            # an Enter.  The page's own keys work straight away, and its keys
            # are listed in the footer.  The page keeps its cursor: Home is a
            # movement key, not part of opening a tab.
            self._apply_page(key)
            self._apply_level("page")
            self._sync_selection_hint()
            self._update_hint()
            self.call_after_refresh(self._update_hint)

    def action_show_settings(self) -> None:
        """0 opens Settings like its own digit does, then engages the page."""
        if "settings" not in self.visible_pages():
            return
        self.action_show_index(self.page_number("settings"))

    def action_show_page(self, page: str) -> None:
        """A hotkey opens the page engaged, with its first row focused."""
        self._leave_build_screen()
        if self._view_on_top():
            return
        if page == "logs" and not self.run_logs:
            self.notify("run logs are off; turn them on in Settings with L")
            return
        self._apply_page(page)
        self._apply_level("page")
        self._focus_first_row()
        self._sync_selection_hint()
        self._update_hint()
        # The scroll sizes settle one frame after the switch; ask again then so
        # a long page reports its rows below instead of a blank row.
        self.call_after_refresh(self._update_hint)

    def land_on_page(self, page: str) -> None:
        """Move to a page at the tab row without resetting its cursor or feed.

        A launch uses this: the Server page keeps following the run log
        instead of jumping to its first row.
        """
        self._apply_page(page)
        self._apply_level("nav")

    # --- tabs -----------------------------------------------------------
    def _cycle_tabs(self, delta: int) -> None:
        """Tab/Shift+Tab change the page (a page reached this way is 'nav').

        Tab is a priority binding, so it reaches the shell even under a pushed
        screen.  A load view is the one screen it may leave; any other pushed
        screen keeps the page it covers.
        """
        if not self._allow_page_switch():
            return
        tabs = self.visible_pages()
        if not tabs:
            return
        try:
            index = tabs.index(self.current_page)
        except ValueError:
            index = 0
        self._apply_page(tabs[(index + int(delta)) % len(tabs)])
        self._apply_level("nav")

    def action_next_tab(self) -> None:
        self._cycle_tabs(1)

    def action_previous_tab(self) -> None:
        self._cycle_tabs(-1)

    def action_tab_next(self) -> None:
        """Right: select the next tab at the tab row, change a value inside."""
        self._leave_build_screen()
        if self._view_on_top():
            return
        if self.focus_level == "nav":
            self._select_tab(1)
            return
        if not self._hook("side_right"):
            self._select_tab(1)

    def action_tab_previous(self) -> None:
        self._leave_build_screen()
        if self._view_on_top():
            return
        if self.focus_level == "nav":
            self._select_tab(-1)
            return
        if not self._hook("side_left"):
            self._select_tab(-1)

    # --- cursor hooks ---------------------------------------------------
    def _hook(self, name: str, *args) -> bool:
        if self._modal_open():
            return False
        page = self._page_widget()
        if page is None:
            return False
        func = getattr(page, name, None)
        if not callable(func):
            return False
        try:
            moved = bool(func(*args))
        except Exception:  # noqa: BLE001 - a page hook never crashes the shell
            moved = False
        self._sync_selection_hint()
        return moved

    def action_nav_open(self) -> None:
        """Enter/Space opens the selected tab and engages it.

        At the page level Space opens the page's own action list, so every
        verb a letter reaches also has a visible row and Enter.
        """
        if self.focus_level == "nav":
            # The page is already on screen; Enter engages it and runs its own
            # Enter verb, so a shown page costs one key, not two.  Down/S is
            # still the key that only enters the page to browse.
            self._open_selected(engage=True, act=True)
            return
        self._open_page_actions()

    def page_action_rows(self) -> list[tuple[str, str, str]]:
        """``(what, key, action name)`` for the showing page's verbs."""
        screen = self.active_screen_key()
        page = self._page_widget()
        rows: list[tuple[str, str, str]] = []
        seen: set[str] = set()
        for row in keymap.screen_keys(screen):
            action = str(row.action or "")
            if not action or "(" in action or action in seen:
                continue
            func = getattr(page, f"action_{action}", None)
            if not callable(func):
                continue
            seen.add(action)
            rows.append((str(row.what), str(row.label), action))
        return rows

    def _open_page_actions(self) -> None:
        rows = self.page_action_rows()
        if not rows:
            self.notify("this page has no other action")
            return
        title = f"{keymap.SCREEN_TITLES.get(self.active_screen_key(), 'Page')} actions"
        self.push_screen(MenuScreen(title, list(rows)), self._page_action_answer)

    def _page_action_answer(self, answer: object) -> None:
        action = str(answer or "")
        if not action:
            return
        page = self._page_widget()
        func = getattr(page, f"action_{action}", None)
        if callable(func):
            try:
                func()
            except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
                self.show_toast(f"the action did not run: {exc}", error=True)

    def action_cursor_up(self) -> None:
        if self.focus_level == "nav":
            return  # the tab row owns the keys; the page takes nothing
        if self._page_at_first() or not self._hook("move_cursor", -1):
            self._apply_level("nav")

    def action_cursor_down(self) -> None:
        # WASD is movement only: on the tab row it does nothing, so `s` can
        # never open a page and `d` can never delete a row.
        if self.focus_level == "nav":
            return
        self._hook("move_cursor", 1)

    def action_page_up(self) -> None:
        if self.focus_level == "nav":
            return
        self._hook("page_move", -1)

    def action_page_down(self) -> None:
        if self.focus_level == "nav":
            return
        self._hook("page_move", 1)

    def action_cursor_home(self) -> None:
        if self.focus_level == "nav":
            return
        self._hook("cursor_home")

    def action_cursor_end(self) -> None:
        if self.focus_level == "nav":
            return
        self._hook("cursor_end")

    # --- back one level -------------------------------------------------
    def action_backspace(self) -> None:
        """Backspace ticks the selected box or value.

        Enter applies or opens; Esc cancels and climbs.  Backspace is the
        toggle key, so it never leaves a screen by surprise.
        """
        if self._modal_open():
            screen = self.screen
            for name in ("action_cancel", "action_close"):
                close = getattr(screen, name, None)
                if callable(close):
                    try:
                        close()
                        return
                    except Exception:  # noqa: BLE001 - a screen that cannot close
                        break
            return
        if self.focus_level != "page":
            return
        if self._hook("toggle_row"):
            return
        if self._hook("change_row"):
            return
        self._hook("toggle")

    # --- escape ---------------------------------------------------------
    def action_back(self) -> None:
        """Esc climbs the same ladder as Backspace, one level at a time.

        A page's own sub-level (the log viewer) closes first, then the page
        falls back to the tab row, then the tab row returns to Build.  A page
        that answers True from ``back()`` never traps the owner.
        """
        if self._modal_open():
            return
        if self._leave_second_view():
            return
        if self.focus_level == "page":
            if self._hook("back"):
                return
            self._apply_level("nav")
            return
        if self._hook("back"):
            return
        # On the tab row there is nowhere further back: stay put, never jump
        # to another page.
        self.notify("a/d changes tabs, s opens the page, ? shows every key")

    def _leave_second_view(self) -> bool:
        """Return from the editor view to the Models tab it belongs to."""
        try:
            switcher = self.query_one("#page-host", ContentSwitcher)
            wanted = f"page-{self.current_page}"
            if switcher.current != wanted:
                # The editor is a second view with unsaved edits.  Leaving it
                # by the shell's back key uses the editor's own save-and-back
                # verb, so Esc never drops a typed value without a word.
                editor = self.query_one("#page-editor")
                saver = getattr(editor, "action_save_back", None)
                if callable(saver) and getattr(editor, "model_row", None) is not None:
                    saver()
                    return True
                switcher.current = wanted
                self._sync_selection_hint()
                self._update_hint()
                return True
        except Exception:  # noqa: BLE001 - the host is there after mount
            pass
        return False

    # --- running model --------------------------------------------------
    def pop_screen(self) -> AwaitComplete:
        """Never pop the base screen; a stale screen or timer cannot crash.

        Closing a modal or a pushed screen must not hand the keys back to a
        page that is hidden under the host.  Once the stack is back to the
        shell, focus is put on the shown page (page level) or cleared (tab
        row), never left on an invisible page.
        """
        if len(self.screen_stack) <= 1:
            return AwaitComplete.nothing()
        result = super().pop_screen()
        try:
            self.call_after_refresh(self._restore_focus_after_view)
        except Exception:  # noqa: BLE001 - no loop before the first frame
            pass
        return result

    def _restore_focus_after_view(self) -> None:
        if len(self.screen_stack) > 1:
            return
        if self.focus_level == "nav":
            try:
                self.screen.set_focus(None)
            except Exception:  # noqa: BLE001 - nothing to blur
                pass
        else:
            focused = self.focused
            if focused is None or not self._widget_on_shown_page(focused):
                self._focus_page(self.shown_page_key())
        self._sync_selection_hint()
        self._update_chrome()
        self._update_hint()

    def _widget_on_shown_page(self, widget) -> bool:  # noqa: ANN001 - a Textual widget
        target = f"page-{self.shown_page_key()}"
        node = widget
        while node is not None:
            if str(getattr(node, "id", "") or "") == target:
                return True
            node = getattr(node, "parent", None)
        return False

    def _modal_open(self) -> bool:
        return any(
            isinstance(screen, ModalScreen) for screen in self.screen_stack[1:]
        )

    def _model_state(self) -> tuple[bool, str]:
        try:
            alive = bool(self.server.is_alive())
        except Exception:  # noqa: BLE001 - a dead service is not a running model
            alive = False
        if not alive:
            return False, ""
        name = ""
        try:
            name = str(self.server.model_name or "")
        except Exception:  # noqa: BLE001 - the name is a nicety
            name = ""
        return True, name or "the running model"

    def note_task(self, page: str) -> None:
        """Remember the page that started a task, for the global B key.

        A launch from Launchers also opens the one load view at once, so the
        wait has a dedicated screen from the first frame instead of appearing
        a refresh later.
        """
        self.task_origin = page
        if page == "server" and self.current_page == "launchers":
            self._open_load_screen(self._launch_title())

    def _launch_title(self) -> str:
        """The selected launcher's name, for the load view's first frame."""
        page = self._page_widget("launchers")
        row = getattr(page, "selected_row", None)
        if callable(row):
            try:
                found = row()
                return str(getattr(found, "title", "") or "")
            except Exception:  # noqa: BLE001 - a missing row is not a crash
                return ""
        return ""

    # --- toast (X08) ----------------------------------------------------
    def _toast_widget(self) -> Toast | None:
        try:
            return self.query_one("#toast-line", Toast)
        except Exception:  # noqa: BLE001 - before the first frame
            return None

    def show_toast(self, message: object, *, error: bool = False) -> str:
        """Every action result lands here: one line, six seconds."""
        text = one_line(message)
        if not text:
            return ""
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

        self.show_toast(message, error=severity in ("error", "warning"))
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

    # --- crashes (X10) --------------------------------------------------
    def _handle_exception(self, error: Exception) -> None:
        """Write the log, say one sentence, and keep the lab usable.

        The owner wants the lab to stay open where it can: an error in one
        action must not close the window or lose the other pages.  The log
        keeps the traceback, the status line keeps one sentence, and the run
        continues.  The terminal is not restored mid-run; that would break the
        live screen.
        """
        page = self.active_screen_key()
        crashlog.write_crash_log(error, page, self.lab_paths)
        self.show_toast(crashlog.error_sentence(error), error=True)

    # --- pushed pages (Setup, Task, Load, Unload) -----------------------
    def open_setup(self) -> None:
        self.push_page(SetupPage(self.lab_paths), self._setup_closed)

    def _onboarding_build(self) -> None:
        """The checklist's B key: the Engine page, then its build question."""
        try:
            page = self.query_one("#page-engine")
        except Exception:  # noqa: BLE001 - the page may not be mounted yet
            return
        build = getattr(page, "action_build", None)
        if callable(build):
            try:
                build()
            except Exception:  # noqa: BLE001 - a build never starts by accident
                pass

    def _setup_closed(self, result: Any) -> None:
        text = one_line(result)
        if text:
            self.show_toast(text)
            self._reload_page(self.current_page)

    def open_task(self, model: TaskModel) -> TaskPage:
        page = TaskPage(model)
        self.note_task(self.current_page)
        self.push_page(page)
        return page

    def open_private_python(self) -> None:
        """Make the lab's own Python, shown on the one task screen (X04)."""
        from .services.process import Runner
        from .services.venv_task import VenvTask

        model = TaskModel.for_stages(
            "Making a private Python for the lab", ("venv", "pip", "requirements", "imports")
        )
        page = self.open_task(model)
        task = VenvTask(self.lab_paths, runner=Runner(), on_line=page.append_line)
        try:
            result = task.run()
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            model.fail(str(exc))
            page.reload()
            return
        if result.ok:
            for stage in model.stages:
                model.set_stage(stage.name, "done")
            model.finish(True)
        else:
            model.note = result.reason or "the private Python failed"
            model.state = "failed"
        page.reload()

    def push_page(self, page, on_close=None) -> None:  # noqa: ANN001 - a LabPage
        key = str(getattr(page, "SCREEN_KEY", "") or "")
        screen = PageScreen(page, screen_key=key)
        self.push_screen(screen, on_close)
        self._update_hint()

    def _pushed(self, key: str):
        for screen in self.screen_stack[1:]:
            if str(getattr(screen, "SCREEN_KEY", "") or "") == key:
                return screen
        return None

    def _dismiss_pushed(self, key: str, result: Any = None) -> bool:
        screen = self._pushed(key)
        if screen is None:
            return False
        try:
            screen.dismiss(result)
            return True
        except Exception:  # noqa: BLE001 - already going away
            return False

    def _server_state(self) -> str:
        try:
            return self._live_state(self.server.snapshot())
        except Exception:  # noqa: BLE001 - a fake service has no snapshot
            return ""

    @staticmethod
    def _live_state(snapshot) -> str:  # noqa: ANN001 - a service Snapshot
        """What the engine is doing now: its run phase, not the last probe.

        The health probe only runs when a page asks for it, so ``state`` can
        still say ``stopped`` while the model loads.  The phase is read from
        the run feed on every tick, so it is the honest word for the chip and
        for the load view.
        """
        state = str(getattr(snapshot, "state", "") or "").lower()
        phase = str(getattr(snapshot, "phase", "") or "").lower()
        if phase and state not in ("failed", "unloading"):
            return phase
        return state

    def _adopt_orphan_server(self) -> None:
        """Take over a server an earlier lab started and then lost, once.

        The lab can die while its server runs (2026-12-06: a NameError in this process).  The server keeps the
        model loaded and the port bound, and the next lab cannot see or stop it.  The service adopts its own
        serve/server.py found on the port, so the run shows again and the Stop control works.

        Only this lab's own server is adopted, never a stranger on the port, and only when this lab owns no
        process of its own: a start in flight is left alone.
        """
        if self._adopted_server:
            # The adopted server may have ended since (a stop, a crash, a new
            # headless run): then the next server on the port is a new one to
            # take over.  Keeping the flag set forever hid every later model.
            try:
                if self.server.is_alive():
                    return
            except Exception:  # noqa: BLE001 - a missing service is not a live one
                return
            self._adopted_server = False
        adopt = getattr(self.server, "adopt", None)
        if not callable(adopt):
            return
        try:
            result = adopt()
        except Exception:  # noqa: BLE001 - an adoption never fails a tick
            return
        if getattr(result, "ok", False):
            self._adopted_server = True
            message = str(getattr(result, "message", "") or "took over the running server")
            show = getattr(self, "show_toast", None)
            if callable(show):
                try:
                    show(message)
                except Exception:  # noqa: BLE001 - the note is a nicety
                    pass

    def _sync_server_screen(self) -> None:
        """Keep the pushed views in step with the service, without a wait wall.

        A load and an unload each get their own animated view once.  Leaving
        either is allowed, and the run bar then carries the same state.
        """
        if self._modal_open() or self._pushed("setup") or self._pushed("task"):
            return
        state = self._server_state()
        if state in ("loading", "starting"):
            self._dismiss_pushed("unload")
            self._unload_shown = False
            # The old lab ended a launch on the Server tab: its state line and
            # the run log, with the page still usable.
            if (
                state != self._pushed_phase
                and self.current_page == "launchers"
                and self.active_screen_key() == "launchers"
            ):
                self.land_on_page("server")
            if not self._load_dismissed:
                self._open_load_screen()
        elif state == "unloading":
            # One unload view, pushed once: a user who leaves it keeps the
            # run bar's word instead of being trapped in a view that returns.
            self._load_dismissed = ""
            self._dismiss_pushed("load")
            if not self._unload_shown:
                self._open_unload_screen()
        else:
            self._dismiss_pushed("unload")
            self._unload_shown = False
            # Reset the "left it" mark only when this load is over; a launch
            # still preparing must not reopen a view the user already left.
            if state in ("ready", "failed") or self._pushed_phase in (
                "loading",
                "starting",
                "unloading",
            ):
                self._load_dismissed = ""
        self._pushed_phase = state

    def _open_load_screen(self, title: str = "") -> None:
        """Push the one load view; a user who left it is never trapped again."""
        if self._pushed("load") is not None:
            return
        if not title:
            try:
                title = str(self.server.model_name or "")
            except Exception:  # noqa: BLE001
                title = ""
        try:
            screen = LoadScreen.for_launch(self.server, {}, title)
        except Exception:  # noqa: BLE001 - no overlay never stops a start
            return
        self.push_screen(
            PageScreen(screen, screen_key="load"), self._load_closed
        )
        self._update_hint()

    def _load_closed(self, _result: Any = None) -> None:
        """The load view is gone: keep it gone until this load ends."""
        self._load_dismissed = "load"

    def open_unload_view(self) -> None:
        """Show the unload view on demand; a stop also opens it by itself."""
        self._open_unload_screen()

    def _open_unload_screen(self) -> None:
        if self._pushed("unload") is not None:
            self._unload_shown = True
            return
        title = ""
        port = 8080
        try:
            snapshot = self.server.snapshot()
            title = str(snapshot.model or "")
            port = int(snapshot.port or 8080)
        except Exception:  # noqa: BLE001 - a fake service
            pass
        try:
            from .services.server import port_is_open
        except Exception:  # noqa: BLE001 - no probe still shows the state
            port_is_open = None
        screen = UnloadScreen(
            title or "the model",
            port,
            probe=port_is_open,
        )
        screen.SCREEN_KEY = "unload"
        self._unload_shown = True
        self.push_screen(PageScreen(screen, screen_key="unload"))
        self._update_hint()

    # --- global actions -------------------------------------------------
    def action_stop_model(self) -> None:
        if self._modal_open():
            return
        running, name = self._model_state()
        # X is always the offload key: it asks, even with nothing left to
        # stop, so a failed start's state and a stuck port can be cleared.
        self.push_screen(
            Dialog(
                "Unload the model?" if running else "Clear the failed run?",
                f"Stop {name}? The engine unloads and the card is free."
                if running
                else "No server is running now; this clears the failed run's state.",
                confirm="Unload" if running else "Clear",
                cancel="Keep" if running else "Cancel",
            ),
            self._stop_answer,
        )

    def _stop_answer(self, answer: object) -> None:
        if answer:
            self._announce_unloading()
            self._stop_in_background()

    def _announce_unloading(self) -> None:
        """Say the unload started now, not when the blocking stop returns.

        The stop probes the port and then waits up to 15 s for the child to end, on a worker.  Until the worker
        answered, the screen showed nothing and the user could not tell a slow unload from a dead button
        (2026-12-06: ten seconds of nothing, then the model was gone).  The service records the intent the moment
        the answer is given, so the one shared word turns to "unloading" at once and the unload view opens.
        """
        mark = getattr(self.server, "begin_unload", None)
        if callable(mark):
            try:
                mark()
            except Exception:  # noqa: BLE001 - the note is a nicety, never a failed stop
                pass
        self._sync_server_screen()
        self._reload_page(self.current_page)
        self._update_chip()

    def _stop_in_background(self) -> None:
        # H11: the probe and the terminate/wait can take up to ~15 s, so the
        # X and Ctrl+C paths run the blocking half on a thread worker and the
        # page updates when it finishes.  Quit stays synchronous: the app is
        # closing, and _stop_on_exit frees the server at exit.
        try:
            asyncio.get_running_loop()
            self.run_worker(
                self._stop_call,
                thread=True,
                name="stop",
                group="stop",
                exclusive=True,
                exit_on_error=False,
            )
            return
        except Exception:  # noqa: BLE001 - no worker loop: stop here
            pass
        self._stop_running()

    def _stop_running(self) -> None:
        """Stop now, on this thread: the quit path must finish before exit."""
        self._stopped(self._stop_call())

    def _stop_call(self) -> ActionResult:
        """The blocking half: a live stop, else H2's clear of a failed run."""
        running, _name = self._model_state()
        try:
            if not running:
                clear = getattr(self.server, "clear_failure", None)
                if callable(clear):
                    return clear()
            return self.server.stop()
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            return ActionResult(False, f"the stop failed: {exc}")

    def _stopped(self, result: ActionResult) -> None:
        message = str(getattr(result, "message", "") or "stopped")
        self.show_toast(message)
        self._sync_server_screen()
        self._reload_page(self.current_page)
        self._update_chip()

    def on_worker_state_changed(self, event) -> None:  # noqa: ANN001 - Textual event
        if str(getattr(event.worker, "name", "")) != "stop":
            return
        if event.state is WorkerState.SUCCESS and event.worker.result is not None:
            self._stopped(event.worker.result)
        elif event.state is WorkerState.ERROR:
            self._stopped(ActionResult(False, f"the stop failed: {event.worker.error}"))

    def action_back_to_task(self) -> None:
        if self._modal_open():
            return
        origin = self.task_origin
        if origin and origin in self.visible_pages():
            self._apply_page(origin)
            return
        self.notify("no task to go back to")

    def action_remove_selected(self) -> None:
        if self._modal_open():
            return
        if self._hook("remove_selected"):
            return
        page = self._page_widget()
        remove = getattr(page, "action_remove", None)
        if callable(remove):
            remove()
            return
        self.notify("this screen has nothing to remove")

    def selected_text(self) -> str:
        """The text under the mouse selection, or an empty string."""
        try:
            return str(self.screen.get_selected_text() or "")
        except Exception:  # noqa: BLE001 - a screen without selection support
            return ""

    def action_ctrl_c(self) -> None:
        """Copy a selection and stay; only an empty selection asks to stop or quit.

        The terminal sends Ctrl+C for a copy as well as for an interrupt, so the
        selected text wins.  Nothing is ever stopped or quit while text is
        selected (K08, control law 8).
        """
        selection = self.selected_text()
        if selection:
            self.copy_to_clipboard(selection)
            self.show_toast(f"copied {len(selection)} characters")
            return
        if self._modal_open():
            return
        running, name = self._model_state()
        if running:
            self.push_screen(
                Dialog(
                    "Stop the model?",
                    f"Ctrl+C stops {name}. The lab stays open; q quits it.",
                    confirm="Stop",
                    cancel="Keep",
                ),
                self._stop_answer,
            )
            return
        self._ask_quit_simple()

    # --- quit -----------------------------------------------------------
    def action_ask_quit(self) -> None:
        if self._modal_open():
            return
        running, name = self._model_state()
        if not running:
            self._ask_quit_simple()
            return
        if self.keep_running:
            choices = [
                ("Stop and quit", "stop_quit"),
                ("Quit, leave running", "quit_leave"),
                ("Cancel", "cancel"),
            ]
            body = (
                f"{name} is running. Stop it and quit, quit and leave it "
                "running (the settings allow that), or stay in the lab."
            )
        else:
            choices = [("Stop and quit", "stop_quit"), ("Cancel", "cancel")]
            body = (
                f"{name} is running. Closing the lab unloads it; turn that off "
                "in Settings first if you want the engine kept."
            )
        self.push_screen(
            Dialog(
                f"Quit {brand.FAMILY}?",
                body,
                choices=choices,
            ),
            self._quit_answer,
        )

    def _ask_quit_simple(self) -> None:
        self.push_screen(
            Dialog(
                f"Quit {brand.FAMILY}?",
                "Nothing is running. The engine and server are not touched.",
                confirm="Quit",
                cancel="Cancel",
            ),
            self._quit_answer,
        )

    def _quit_answer(self, answer: object) -> None:
        if answer == "quit_leave" and self.keep_running:
            self._exit_leaving()
            return
        if answer in (True, "stop_quit"):
            self._stop_running()
            self.exit()
            return
        if answer == "quit_leave":
            # The setting is off: never leave an engine holding VRAM.
            self._stop_running()
            self.exit()

    def _stop_on_exit(self) -> None:
        """A normal close frees the card: unload the model, stop the server."""
        try:
            self.lane.close(drain=False, timeout=0.5)
        except Exception:  # noqa: BLE001 - a closing lab must not raise
            pass
        if self._leave_engine_running or self.keep_running:
            return
        try:
            if self.server.is_alive():
                self.server.stop()
        except Exception:  # noqa: BLE001 - a closing lab must not raise
            pass

    def _exit_leaving(self) -> None:
        self._leave_engine_running = True
        self.exit()

    # --- settings hooks -------------------------------------------------
    def set_run_logs(self, on: bool) -> None:
        """Show or hide the Logs tab; the page stays mounted in the host.

        Turning logs on also makes their folder, so the first run has a home
        for its log file instead of failing to write one.
        """
        self.run_logs = bool(on)
        if self.run_logs:
            self._make_logs_dir()
        try:
            self.query_one("#nav-logs").display = self.run_logs
        except Exception:  # noqa: BLE001 - before the first frame
            pass
        if not self.run_logs and self.current_page == "logs":
            self._apply_page("engine")
        self._update_chrome()

    def _make_logs_dir(self) -> None:
        """Create the run-log folder on demand; a failed mkdir never blocks."""
        try:
            logs = getattr(self.lab_paths, "logs_dir", None)
            if logs is not None:
                logs.mkdir(parents=True, exist_ok=True)
        except Exception:  # noqa: BLE001 - no folder is a missing log, not a crash
            pass

    def apply_refresh_tick(self, seconds: float) -> None:
        """Restart the visible refresh from the saved tick, never below 1 s."""
        try:
            period = float(max(1.0, min(5.0, float(seconds))))
        except (TypeError, ValueError):
            return
        self.refresh_tick = period
        if self._refresh_timer is not None:
            self._refresh_timer.stop()
            self._refresh_timer = None
        try:
            self._refresh_timer = self.set_interval(
                period, self._refresh_visible, name="visible-refresh"
            )
        except Exception:  # noqa: BLE001 - before mount the next mount reads it
            self._refresh_timer = None

    def _key_help(self) -> str:
        """Tab numbers and the screen's own keys, as one plain block.

        The digits come from the real visible bar, Settings included, so the
        block can never name a tab number that does not open that tab.
        """
        lines = [
            f"{self.page_number(page)}  {keymap.SCREEN_TITLES.get(page, page.title())}"
            for page in self.visible_pages()
        ]
        if "settings" in self.visible_pages():
            lines.append("0  Settings (same as its tab number)")
        lines.extend(
            [
                "?  this help",
                "esc / backspace  back one level",
                "q  quit with a confirm",
                "ctrl+c  copy the selection; with none, stop or quit",
            ]
        )
        return "\n".join(lines)

    def on_nav_item_selected(self, message) -> None:  # noqa: ANN001 - NavItem message
        self._apply_page(message.page)

    # --- theme -----------------------------------------------------------
    def apply_theme(self, name: str, *, save: bool = True) -> str:
        """Set one registered preset, paint the chrome and remember it."""
        chosen = str(name) if str(name) in palette.THEME_ORDER else palette.DEFAULT_THEME
        self._theme_name = chosen
        self.theme = chosen
        self._update_chrome()
        if save:
            self._save_theme(chosen)
        return chosen

    def _save_theme(self, name: str) -> None:
        """Write the preset to settings.json, so a restart shows it again."""
        try:
            store = None
            page = self._page_widget("settings")
            store = getattr(page, "store", None)
            if store is None or not hasattr(store, "set_theme"):
                from .pages.settings.store import SettingsStore

                store = SettingsStore(self.lab_paths)
            store.set_theme(name)
            store.save()
        except Exception:  # noqa: BLE001 - a theme never fails an action
            return

    # --- settings hand-offs ----------------------------------------------
    def open_engine_versions(self) -> bool:
        """Settings V: the engine list is the Build page's own screen."""
        page = self._page_widget("engine")
        opener = getattr(page, "open_versions", None)
        if not callable(opener):
            return False
        try:
            opener()
            return True
        except Exception:  # noqa: BLE001 - a missing screen is one sentence
            return False

    def source_build_from_settings(self) -> bool:
        """Settings F: the Build page's source-folder question."""
        self.action_show_page("engine")
        page = self._page_widget("engine")
        action = getattr(page, "action_source_build", None)
        if not callable(action):
            return False
        try:
            action()
            return True
        except Exception:  # noqa: BLE001 - a build never starts by accident
            return False

    # --- help ------------------------------------------------------------
    def action_help(self) -> None:
        if self._modal_open():
            return
        module = importlib.import_module("hyperlab.components.dialog.help")
        screens = list(self.visible_pages())
        for extra in (*keymap.PUSHED_SCREENS, "editor", "build"):
            if extra not in screens:
                screens.append(extra)
        active = self.active_screen_key()
        if active and active not in screens:
            screens.append(active)
        tabs = [
            (self.page_number(page), keymap.SCREEN_TITLES.get(page, page.title()))
            for page in self.visible_pages()
        ]
        self.push_screen(module.HelpScreen(screens, tabs=tabs))


__all__ = ["PAGE_NAMES", "HyperLab"]
