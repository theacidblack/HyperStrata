"""Shell navigation: the page registry, the gearbox, second views and screens.

One owner for moving around the lab.  The page registry keeps a failed page in
the tab bar instead of dropping it: the tab opens a page that names the import
error, and the error is written to the crash log.
"""

from __future__ import annotations

import importlib
from typing import Any

from textual.await_complete import AwaitComplete
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import ContentSwitcher, Static

from .. import crashlog, keymap
from ..components.toast import one_line
from ..pages import EnginePage, LogsPage, ModelsPage, ServerPage, SettingsPage
from ..pages.onboarding import PageScreen
from ..pages.setup import SetupPage
from ..pages.task import TaskModel, TaskPage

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


class FailedPage(Vertical):
    """The page a tab opens when its module could not be imported.

    The tab is kept on purpose: a broken page is a failure to show, not a
    feature to remove.  The page names the error and the fix, and the shell
    writes the traceback to the crash log.
    """

    can_focus = True
    PAGE_KEY = ""
    PAGE_NAME = "Page"
    ERROR_TEXT = ""
    DEFAULT_CSS = """
    FailedPage {
        width: 1fr;
        height: 1fr;
        padding: $space-1 $space-2;
    }
    FailedPage .failed-title {
        text-style: bold;
        color: $error;
        height: 1;
    }
    FailedPage .failed-error {
        color: $on-surface;
        margin: $space-1 0;
    }
    FailedPage .failed-fix {
        color: $on-surface-variant;
    }
    """

    def compose(self):
        yield Static(f"{self.PAGE_NAME} failed to load", classes="failed-title")
        yield Static(self.ERROR_TEXT, classes="failed-error")
        yield Static(
            "Fix the import error and restart the lab, or read lab-error.log "
            "for the traceback. The other tabs still work.",
            classes="failed-fix",
        )

    @property
    def status(self) -> str:
        return "FAILED TO LOAD"

    def reload(self) -> None:
        return None

    def selection_hint(self) -> str:
        return f"{self.PAGE_NAME} failed to load: {self.ERROR_TEXT}"


def failed_page_class(key: str, name: str, error: BaseException) -> type:
    """A page class for one tab whose module did not import."""
    return type(
        f"FailedPage_{key}",
        (FailedPage,),
        {
            "PAGE_KEY": str(key),
            "PAGE_NAME": str(name),
            "ERROR_TEXT": one_line(error) or type(error).__name__,
        },
    )


class NavigationMixin:
    def _pages(self) -> dict[str, type]:
        if self._page_classes is None:
            found: dict[str, type] = {}
            for key, _glyph, _name, module, name, _optional in (
                *_PAGE_ORDER,
                *_HIDDEN_PAGES,
                _SETTINGS,
            ):
                cls = self._resolve_page(key, module, name)
                if cls is not None:
                    found[key] = cls
            self._page_classes = found
        return self._page_classes

    def _resolve_page(
        self, key: str, module: str | None, name: str | None
    ) -> type | None:
        """One page class; a broken import becomes a visible failed page.

        The tab is kept, the error is written to the crash log once, and the
        page it opens names what happened and the fix (V-CORE-04).
        """
        if key in _CORE_CLASSES:
            return _CORE_CLASSES[key]
        if not module or not name:
            return None
        try:
            loaded = importlib.import_module(module)
            return getattr(loaded, name)
        except Exception as error:  # noqa: BLE001 - one page never stops the lab
            self._page_errors[key] = error
            try:
                crashlog.write_crash_log(error, key, self.lab_paths)
            except Exception:  # noqa: BLE001 - a crash log never fails the lab
                pass
            return failed_page_class(key, _page_name(key), error)

    def _failed_pages(self) -> dict[str, BaseException]:
        """Pages whose import failed, keyed by tab; builds the registry."""
        self._pages()
        return dict(getattr(self, "_page_errors", {}) or {})

    def _note_failed_pages(self) -> None:
        """Keep a failed import in the notices ring, not only in the tab bar."""
        for key, error in self._failed_pages().items():
            recorder = getattr(self, "_record_notice", None)
            if callable(recorder):
                recorder(
                    f"{_page_name(key)} failed to load: {one_line(error)}",
                    "error",
                )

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
        """Every tab a digit opens, in bar order, Settings included.

        Logs has no painted tab (the Server page hosts its surface), but while
        run logs are on it is still reachable by its own digit, after Settings.
        Keeping it out of ``visible_pages`` leaves the bar and this list each
        telling the truth about their own thing.
        """
        pages = list(self.visible_pages())
        if self.run_logs and "logs" in self._pages() and "logs" not in pages:
            pages.append("logs")
        return pages

    def page_number(self, page: str) -> int:
        """The digit that opens ``page``, in bar order; 0 when it is hidden."""
        order = self._numbered_pages()
        return order.index(page) + 1 if page in order else 0

    def _page_widget(self, page: str | None = None):
        key = page if page is not None else self.shown_page_key()
        try:
            return self.query_one(f"#page-{key}")
        except Exception:  # noqa: BLE001 - not mounted yet
            return None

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

    def _engage_page(self, page: str) -> None:
        """Open a page at page level and hold it through the boot frame.

        A digit, Down or Enter opens the selected tab (design.md 2.3).  The
        boot sequence also paints the tab-row level once after the first
        refresh; without the hold that late call would undo an open pressed
        before it.  Any real step back to the tab row releases the hold first,
        so Esc still climbs one level at a time.
        """
        self._apply_level("page")
        self._engaged_page = page

    def _release_engage(self) -> None:
        """Let an explicit tab-row move win over a held engagement."""
        self._engaged_page = None

    def _apply_level(self, level: str | None = None) -> None:
        """Paint the level class, move focus and repaint the hint bar."""
        if level is not None:
            wanted = "page" if str(level) == "page" else "nav"
            if (
                wanted == "nav"
                and getattr(self, "_engaged_page", None) == self.current_page
            ):
                # A delayed tab-row paint (the boot frame) must not undo an
                # engagement.  Every real back/move key releases the hold.
                return
            self.focus_level = wanted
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
        # One pointer only: a page shown by a switch may take focus a frame
        # after we climbed back to the tab row.  Re-assert the level once the
        # frame settles, so nav never leaves a page holding the keys too.
        try:
            self.call_after_refresh(self._enforce_pointer)
        except Exception:  # noqa: BLE001 - no loop before the first frame
            pass
        self._sync_selection_hint()
        self._update_chrome()
        self._update_hint()

    def _enforce_pointer(self, tries: int = 3) -> None:
        """At the tab row nothing in a page keeps focus; one pointer only.

        A page shown by a switch may take focus a frame or two after we climb
        back, so this re-asserts for a few frames and then gives up.
        """
        if self.focus_level != "nav":
            return
        if self.focused is None:
            return
        try:
            self.screen.set_focus(None)
        except Exception:  # noqa: BLE001 - nothing to blur
            return
        if tries > 0:
            try:
                self.call_after_refresh(self._enforce_pointer, tries - 1)
            except Exception:  # noqa: BLE001 - no loop before the first frame
                pass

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
            self._release_engage()
            self._apply_level("nav")
            return
        self.selected_tab = key
        self._update_chrome()
        # Inside a page, a/d (and Tab) reach here when the page had no
        # sideways move of its own.  Show the tab it lands on at once, so the
        # owner is never stuck on one page with only the highlight moving.
        self._apply_page(key)
        if getattr(self, "_engaged_page", None) is not None:
            self._engaged_page = key

    def _open_selected(self, *, engage: bool, act: bool = False) -> None:
        page = self.selected_tab if self.selected_tab in self.visible_pages() else self.current_page
        if page == "logs" and not self.run_logs:
            self.notify("run logs are off; turn them on in Settings with L")
            return
        self._apply_page(page)
        if engage:
            self._engage_page(page)
            self._focus_first_row()
            if act:
                self._activate_page_enter()
        else:
            self._release_engage()
            self._apply_level("nav")

    def _activate_page_enter(self, *, force: bool = False) -> None:
        """Run the shown page's own Enter action while keeping focus on it."""
        page = self._page_widget()
        if page is None:
            return
        row = next(
            (item for item in keymap.screen_keys(self.shown_page_key())
             if item.key == "enter" and item.action),
            None,
        )
        if row is None:
            if force:
                self._open_page_actions()
            return
        if not getattr(row, "eager", False) and not force:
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
            # A digit opens a tab and engages it in one key (design.md 2.3),
            # so the page's own letters work at once.  Another digit still
            # switches tabs: digits are app keys no page may claim.  Esc
            # climbs back to the tab row.
            self._apply_page(key)
            self._engage_page(key)
            self._focus_first_row()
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
        self._engage_page(page)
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
        self._release_engage()
        self._apply_level("nav")

    def _cycle_tabs(self, delta: int) -> None:
        """Tab/Shift+Tab change the page (a page reached this way is 'nav').

        Tab is a priority binding, so it reaches the shell even under a pushed
        screen.  A load view is the one screen it may leave; any other pushed
        screen keeps the page it covers.
        """
        if not self._allow_page_switch():
            return
        self._release_engage()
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
        # On an open page Enter is that page's own verb, never a menu.
        self._activate_page_enter(force=True)

    def action_cursor_up(self) -> None:
        if self.focus_level == "nav":
            return  # the tab row owns the keys; the page takes nothing
        if self._page_at_first() or not self._hook("move_cursor", -1):
            self._release_engage()
            self._apply_level("nav")

    def action_down(self) -> None:
        # The Down arrow is the one key that enters a page from the tab row:
        # one list, top to bottom, no separate Enter first.
        if self.focus_level == "nav":
            self._open_selected(engage=True)
            return
        self._hook("move_cursor", 1)

    def action_cursor_down_only(self) -> None:
        # `s` moves inside a page only; it never leaves the tab row, so a
        # letter can never open a page by accident.
        if self.focus_level == "nav":
            return
        self._hook("move_cursor", 1)

    def action_cursor_down(self) -> None:
        if self.focus_level == "nav":
            return
        self._hook("move_cursor", 1)

    def action_page_up(self) -> None:
        if self.focus_level == "nav":
            self._roll_footer(-1)
            return
        self._hook("page_move", -1)

    def action_page_down(self) -> None:
        if self.focus_level == "nav":
            self._roll_footer(1)
            return
        self._hook("page_move", 1)

    def _roll_footer(self, delta: int) -> None:
        """PgUp/PgDn on the tab row roll the footer through a long key map.

        The rows are laid out whole (keymap.footer_view); this only moves which
        page of them is shown, so no key is ever trimmed to fit.
        """
        width = max(1, int(self.size.width or 80))
        _rows, (_page, pages) = keymap.footer_view(
            self.hint_pairs_now(width), width, max_rows=self._footer_rows(),
            offset=getattr(self, "_footer_offset", 0),
        )
        if pages <= 1:
            return
        rows_per_page = max(1, self._footer_rows())
        offset = int(getattr(self, "_footer_offset", 0)) + int(delta) * rows_per_page
        self._footer_offset = max(0, min(offset, (pages - 1) * rows_per_page))
        self._update_hint()

    def action_cursor_home(self) -> None:
        if self.focus_level == "nav":
            return
        self._hook("cursor_home")

    def action_cursor_end(self) -> None:
        if self.focus_level == "nav":
            return
        self._hook("cursor_end")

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
            self._release_engage()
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
        from ..services.process import Runner
        from ..services.venv_task import VenvTask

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

    def on_nav_item_selected(self, message) -> None:  # noqa: ANN001 - NavItem message
        self._apply_page(message.page)

