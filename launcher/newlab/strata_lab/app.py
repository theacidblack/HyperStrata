"""Shell only: rail, top bar, page host, keys.

No panel is built here. A page is mounted, and the shell asks it for status.
"""

from __future__ import annotations

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.timer import Timer
from textual.widgets import ContentSwitcher, Static

from . import brand, catalog
from .components import Dialog, NavItem, StatusChip
from .pages import EnginePage, HeatPage, LogsPage, ModelsPage, ServerPage, SettingsPage
from .tokens import breakpoints, motion, palette
from .tokens.theme import build_themes, refresh_seconds

PAGE_NAMES = ["Engine", "Models", "Server", "Heat", "Logs", "Settings"]
PAGE_CLASSES = {
    "engine": EnginePage,
    "models": ModelsPage,
    "server": ServerPage,
    "heat": HeatPage,
    "logs": LogsPage,
    "settings": SettingsPage,
}
NAV_ITEMS = [
    ("1", "engine", "\u25c6", "Engine"),
    ("2", "models", "\u25a4", "Models"),
    ("3", "server", "\u25c9", "Server"),
    ("4", "heat", "\u25b2", "Heat"),
    ("5", "logs", "\u2261", "Logs"),
    ("6", "settings", "\u229e", "Settings"),
]

KEY_HELP = (
    "1  Engine\n"
    "2  Models\n"
    "3  Server\n"
    "4  Heat\n"
    "5  Logs (r reloads)\n"
    "6  Settings\n"
    "t  cycle theme\n"
    "?  this help\n"
    "q  quit with a confirm"
)


class StrataLab(App):
    """The lab shell: a rail, a top bar and one page host."""

    CSS_PATH = "styles/base.tcss"
    TITLE = brand.TITLE
    BINDINGS = [
        Binding("1", "show_page('engine')", "Engine"),
        Binding("2", "show_page('models')", "Models"),
        Binding("3", "show_page('server')", "Server"),
        Binding("4", "show_page('heat')", "Heat"),
        Binding("5", "show_page('logs')", "Logs"),
        Binding("6", "show_page('settings')", "Settings"),
        Binding("q", "ask_quit", "Quit"),
        Binding("question_mark", "help", "Keys"),
        Binding("r", "reload_page", "Reload"),
        Binding("t", "cycle_theme", "Theme"),
    ]

    def __init__(self, lab_paths: catalog.LabPaths | None = None) -> None:
        super().__init__()
        self.lab_paths = lab_paths or catalog.paths()
        self.current_page = "engine"
        self._layout_timer: Timer | None = None
        self._refresh_timer: Timer | None = None
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME

    def compose(self) -> ComposeResult:
        with Vertical(id="root"):
            with Horizontal(id="topbar"):
                yield Static(brand.PRODUCT, id="product")
                yield StatusChip("STARTING", "neutral", id="build-chip")
            with Horizontal(id="body"):
                with Vertical(id="nav"):
                    for key, page, glyph, name in NAV_ITEMS:
                        yield NavItem(glyph, name, page, id=f"nav-{page}")
                    yield Static("1-6  pages\nt  theme\nq  quit", id="nav-hint")
                yield ContentSwitcher(
                    *[cls(id=f"page-{name}", classes="page") for name, cls in PAGE_CLASSES.items()],
                    id="page-host",
                    initial="page-engine",
                )
            yield Static(
                f"{brand.FAMILY} needs at least "
                f"{breakpoints.MIN_COLUMNS}x{breakpoints.MIN_ROWS}.",
                id="too-small",
            )

    def on_mount(self) -> None:
        self._apply_page("engine")
        self.call_after_refresh(self._apply_layout)
        self._refresh_timer = self.set_interval(
            refresh_seconds(), self._refresh_visible, name="visible-refresh"
        )

    # --- layout ---------------------------------------------------------
    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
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
        compact = breakpoints.width_class(columns).glyph_rail
        for item in self.query(NavItem):
            item.set_compact(compact)

    # --- pages ----------------------------------------------------------
    def _update_chip(self) -> None:
        try:
            page = self.query_one(f"#page-{self.current_page}")
        except Exception:  # noqa: BLE001 - the host may not be mounted yet
            return
        text = str(getattr(page, "status", "") or "READY")
        state = "neutral" if any(
            word in text for word in ("NO ", "IDLE", "PLACEHOLDER", "READ-ONLY", "TAIL")
        ) else "ok"
        chip = self.query("#build-chip")
        if not chip:
            return  # a screen without the top bar (a modal, or a size variant) has no chip to update
        chip.first(StatusChip).set_text(text, state)

    def _apply_page(self, page: str) -> None:
        if page not in PAGE_CLASSES:
            return
        self.current_page = page
        try:
            self.query_one("#page-host", ContentSwitcher).current = f"page-{page}"
            for item in self.query(NavItem):
                active = item.page == page
                item.set_class(active, "-active")
                if active:
                    item.focus()
        except Exception:  # noqa: BLE001
            pass
        try:
            widget = self.query_one(f"#page-{page}")
        except Exception:  # noqa: BLE001
            return
        reload = getattr(widget, "reload", None)
        if callable(reload):
            try:
                reload()
            except Exception:  # noqa: BLE001 - a missing file is not fatal
                pass
        self._update_chip()

    def _refresh_visible(self) -> None:
        if self.screen.has_class("-too-small"):
            return
        try:
            page = self.query_one(f"#page-{self.current_page}")
        except Exception:  # noqa: BLE001
            return
        reload = getattr(page, "reload", None)
        if callable(reload):
            try:
                reload()
            except Exception:  # noqa: BLE001
                pass
        self._update_chip()

    def action_show_page(self, page: str) -> None:
        self._apply_page(page)

    def on_nav_item_selected(self, message: NavItem.Selected) -> None:
        self._apply_page(message.page)

    def action_reload_page(self) -> None:
        self._refresh_visible()

    # --- theme -----------------------------------------------------------
    def action_cycle_theme(self) -> None:
        self.theme = palette.next_theme(self.theme)

    # --- dialogs ---------------------------------------------------------
    def action_ask_quit(self) -> None:
        self.push_screen(
            Dialog(
                f"Quit {brand.FAMILY}?",
                "The engine and server are not touched.",
                confirm="Quit",
                cancel="Cancel",
            ),
            self._quit_answer,
        )

    def _quit_answer(self, answer: bool | None) -> None:
        if answer:
            self.exit()

    def action_help(self) -> None:
        self.push_screen(Dialog("Keys", KEY_HELP, confirm="Close", cancel=""))
