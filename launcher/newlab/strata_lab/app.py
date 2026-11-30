"""Textual application shell for the new lab."""

from __future__ import annotations

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, ContentSwitcher, Static

from . import catalog
from .pages import EnginePage, HeatPage, LogsPage, ModelsPage, ServerPage, SettingsPage
from .theme import TEXTUAL_CSS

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


class NavItem(Static):
    """One clickable rail row. Keys remain the primary route."""

    can_focus = True
    BINDINGS = [Binding("enter", "select", "Open")]

    class Selected(Message):
        def __init__(self, page: str) -> None:
            self.page = page
            super().__init__()

    def __init__(self, label: str, page: str, **kwargs) -> None:
        super().__init__(label, **kwargs)
        self.page = page

    def on_click(self) -> None:
        self.post_message(self.Selected(self.page))

    def action_select(self) -> None:
        self.post_message(self.Selected(self.page))


class ConfirmQuit(ModalScreen[bool]):
    """Quit confirmation.  q opens it, y confirms, n or escape cancels."""

    BINDINGS = [
        Binding("y", "confirm", "yes"),
        Binding("n", "cancel", "no"),
        Binding("escape", "cancel", "cancel"),
    ]

    def compose(self) -> ComposeResult:
        with Container(classes="dialog"):
            yield Static("Quit the lab?", classes="title")
            yield Static("The engine and server are not touched.", classes="body")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Quit", id="quit-yes", variant="primary")
                yield Button("Cancel", id="quit-no")

    def action_confirm(self) -> None:
        self.dismiss(True)

    def action_cancel(self) -> None:
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "quit-yes")


class KeyHelp(ModalScreen[None]):
    """Key map for the whole app."""

    BINDINGS = [
        Binding("escape", "close", "close"),
        Binding("question_mark", "close", "close"),
    ]

    def compose(self) -> ComposeResult:
        with Container(classes="dialog"):
            yield Static("Keys", classes="title")
            yield Static(
                "1  Engine\n"
                "2  Models\n"
                "3  Server\n"
                "4  Heat\n"
                "5  Logs (r reloads)\n"
                "6  Settings\n"
                "?  this help\n"
                "q  quit with a confirm",
                classes="body",
            )

    def action_close(self) -> None:
        self.dismiss(None)


class StrataLab(App):
    """The lab shell: 20-column rail, top bar, one page host."""

    TITLE = "HyperStrata Lab"
    CSS = TEXTUAL_CSS
    BINDINGS = [
        Binding("1", "show_page('engine')", "Engine"),
        Binding("2", "show_page('models')", "Models"),
        Binding("3", "show_page('server')", "Server"),
        Binding("4", "show_page('heat')", "Heat"),
        Binding("5", "show_page('logs')", "Logs"),
        Binding("6", "show_page('settings')", "Settings"),
        Binding("q", "ask_quit", "Quit"),
        Binding("question_mark", "help", "Keys"),
        Binding("r", "refresh_logs", "Reload log"),
    ]

    def __init__(self, lab_paths: catalog.LabPaths | None = None) -> None:
        super().__init__()
        self.lab_paths = lab_paths or catalog.paths()
        self.current_page = "engine"

    def compose(self) -> ComposeResult:
        with Vertical(id="root"):
            with Horizontal(id="topbar"):
                yield Static("HYPERSTRATA", id="product")
                yield Static("NO BUILD", id="build-chip", classes="chip -off")
            with Horizontal(id="body"):
                with Vertical(id="nav"):
                    for key, page, glyph, name in NAV_ITEMS:
                        yield NavItem(
                            f"{glyph}  {name}",
                            page,
                            id=f"nav-{page}",
                            classes="nav-item",
                        )
                    yield Static("1-6  pages\n?  keys\nq  quit", id="nav-hint")
                yield ContentSwitcher(
                    *[cls(id=f"page-{name}", classes="page") for name, cls in PAGE_CLASSES.items()],
                    id="page-host",
                    initial="page-engine",
                )

    def on_mount(self) -> None:
        self._apply_page("engine")

    def _update_chip(self) -> None:
        build = catalog.load_build(self.lab_paths)
        chip = self.query_one("#build-chip", Static)
        chip.update(catalog.build_chip(build))
        chip.set_class(not build.exists, "-none")
        chip.set_class(build.exists, "-ok")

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

    def action_show_page(self, page: str) -> None:
        self._apply_page(page)

    def on_nav_item_selected(self, message: NavItem.Selected) -> None:
        self._apply_page(message.page)

    def action_ask_quit(self) -> None:
        self.push_screen(ConfirmQuit(), self._quit_answer)

    def _quit_answer(self, answer: bool | None) -> None:
        if answer:
            self.exit()

    def action_help(self) -> None:
        self.push_screen(KeyHelp())

    def action_refresh_logs(self) -> None:
        page = self.query_one("#page-logs", LogsPage)
        page.reload()
