"""The lab shell: the HyperLab app only.

Composition, mounting, key registration and delegation.  One owner per
concern lives under :mod:`hyperlab.shell`: chrome, navigation, lifecycle and
commands.  No panel is built here: a page is mounted, and the shell asks it
for status.  Every key comes from :mod:`hyperlab.keymap`.
"""

from __future__ import annotations

import atexit

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.timer import Timer
from textual.widgets import ContentSwitcher, Static

from . import brand, catalog
from .components import NoticeRing, RunBar, StatusChip, Toast
from .services import server as server_service
from .services.lane import ExecutionLane
from .shell.chrome import ChromeMixin
from .shell.commands import CommandsMixin
from .shell.lifecycle import LifecycleMixin
from .shell.navigation import PAGE_NAMES, NavigationMixin, _PAGE_ORDER, _SETTINGS
from .tokens import breakpoints, palette
from .tokens.theme import build_themes, refresh_seconds


class HyperLab(
    ChromeMixin,
    CommandsMixin,
    LifecycleMixin,
    NavigationMixin,
    App,
):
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
        Binding("s", "cursor_down_only", "Down", show=False),
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "down", "Down", show=False),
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
        Binding("exclamation_mark", "notices", "Notices", show=False),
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
        self._lab_paths_given = lab_paths is not None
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
        self._page_errors: dict[str, BaseException] = {}
        self.notices = NoticeRing()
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
        # Adoption runs on a worker at most once per window: it shells out to
        # netstat/tasklist/powershell, which must never run on the tick thread.
        self._adopt_busy = False
        self._adopt_at = 0.0
        self._stop_requested = False
        self._lane_state = None
        self.lane = ExecutionLane(on_change=self._lane_changed)
        self.selection_hint = ""
        # Which page of a long footer key map is shown; PgUp/PgDn roll it.
        self._footer_offset = 0
        self._footer_pairs_cache: object = None
        self._leave_engine_running = False
        # Always register: _stop_on_exit reads keep_running at close time, so a
        # setting turned on or off during the session is honoured either way.
        atexit.register(self._stop_on_exit)
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = self._theme_name

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Let an open page own Enter; the shell only owns it on the tab row.

        The app-level Enter binding exists for the tab row.  At page level the
        page's own Enter verb must win (edit, run, open), never a hidden page's
        action and never a menu.
        """
        if action == "nav_open" and str(getattr(self, "focus_level", "nav")) != "nav":
            return False
        return True

    def compose(self) -> ComposeResult:
        # The pages are mounted after the first frame (see :meth:`_mount_pages`).
        # Importing and composing six pages is what used to happen before the
        # boot card could appear, and that wait was the black screen.
        self._pages_ready = False
        with Vertical(id="root"):
            yield Static("", id="header-line")
            yield Static("", id="tab-bar")
            yield RunBar("", id="run-bar")
            yield Static("", id="header-rule")
            yield ContentSwitcher(id="page-host")
            yield Toast(id="toast-line")
            yield Static("", id="hint-row")
            yield Static("", id="hint-bar")
            with Vertical(id="tab-index"):
                for key, _glyph, name, _module, _cls, _optional in (*_PAGE_ORDER, _SETTINGS):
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
        self.call_after_refresh(self._apply_layout)
        self.call_after_refresh(self._apply_level, "nav")
        self._open_first_run()
        if self.splash_wanted:
            # Paint the boot card first; build the six pages behind it while
            # the card is on screen, so the wait is the animation itself.
            self.call_after_refresh(self._mount_pages)
        else:
            self._mount_pages()

    def _mount_pages(self) -> None:
        """Import and mount the pages after the first frame is on screen."""
        if getattr(self, "_pages_ready", False):
            return
        pages = self._pages()
        try:
            host = self.query_one("#page-host", ContentSwitcher)
        except Exception:  # noqa: BLE001 - the host may not exist yet
            return
        children = [cls(id=f"page-{key}", classes="page") for key, cls in pages.items()]
        self._page_count = len(children)
        try:
            host.mount_all(children)
        except Exception:  # noqa: BLE001 - a page import failure is already caught
            pass
        self._finish_mount()

    def _finish_mount(self) -> None:
        # Children mounted after ContentSwitcher's own on_mount arrive visible.
        # Hide them all first; _apply_page then shows exactly the current one.
        try:
            host = self.query_one("#page-host", ContentSwitcher)
        except Exception:  # noqa: BLE001 - no host means no pages to show
            return
        if len(host.children) < int(getattr(self, "_page_count", 0)):
            # The mount messages are still in flight; try again next frame.
            self.set_timer(0, self._finish_mount)
            return
        for child in host.children:
            child.display = False
        self._pages_ready = True
        self._apply_page(self.current_page if self.current_page in self._pages() else "engine")
        self._note_failed_pages()
        self._sync_nav_index()
        if self._refresh_timer is None:
            self._refresh_timer = self.set_interval(
                self.refresh_tick, self._refresh_visible, name="visible-refresh"
            )


__all__ = ["PAGE_NAMES", "HyperLab"]
