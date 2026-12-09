"""Shell commands: global actions, help, the notices ring and page actions.

One owner for the verbs the shell itself answers.  Every result still lands on
the toast; the notices ring keeps the last results so a missed message can be
read and copied.
"""

from __future__ import annotations

import importlib

from .. import crashlog, keymap
from ..components import MenuScreen
from ..components.notices import NoticesScreen
from ..tokens import palette


class CommandsMixin:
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

    def _key_help(self) -> str:
        """Tab numbers and the screen's own keys, as one plain block.

        The digits come from the real visible bar, Settings included, so the
        block can never name a tab number that does not open that tab.
        """
        lines = [
            f"{self.page_number(page)}  {keymap.SCREEN_TITLES.get(page, page.title())}"
            for page in self._numbered_pages()
        ]
        if "settings" in self.visible_pages():
            lines.append("0  Settings (same as its tab number)")
        for key, error in (getattr(self, "_page_errors", {}) or {}).items():
            lines.append(
                f"{self.page_number(key)}  {keymap.SCREEN_TITLES.get(key, key.title())}"
                f" FAILED TO LOAD: {' '.join(str(error).split())}"
            )
        lines.extend(
            [
                "?  this help",
                "!  notices: the last results, copyable",
                "x  stop or unload the running model; asks first",
                "esc / backspace  back one level",
                "q  quit with a confirm",
                "ctrl+c  copy the selection; with none, stop or quit",
            ]
        )
        return "\n".join(lines)

    def apply_theme(self, name: str, *, save: bool = True) -> str:
        """Set one registered preset, paint the chrome and remember it."""
        chosen = str(name) if str(name) in palette.THEME_ORDER else palette.DEFAULT_THEME
        self._theme_name = chosen
        self.theme = chosen
        # A theme change may reapply the stylesheet; keep the window canvas
        # transparent and ANSI-default after it, as it is at mount.
        self._clear_window_background()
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
                from ..pages.settings.store import SettingsStore

                store = SettingsStore(self.lab_paths)
            store.set_theme(name)
            store.save()
        except Exception:  # noqa: BLE001 - a theme never fails an action
            return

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

    def _record_notice(self, text: object, severity: str = "information") -> None:
        """Keep one result in the ring; failures also reach the run record.

        The runtime-record hook is optional: when the server has none, the
        ring is still the session history and nothing is written.
        """
        ring = getattr(self, "notices", None)
        if ring is None:
            return
        notice = ring.add(text, severity)
        if notice is None or notice.severity not in ("error", "warning"):
            return
        server = getattr(self, "server", None)
        for name in ("record_notice", "record_failure"):
            hook = getattr(server, name, None)
            if not callable(hook):
                continue
            try:
                hook(notice.text)
            except TypeError:
                try:
                    hook(text=notice.text, severity=notice.severity)
                except Exception:  # noqa: BLE001 - a record never fails an action
                    pass
            except Exception:  # noqa: BLE001 - a record never fails an action
                pass
            break

    def action_notices(self) -> None:
        """Show the notices ring; the toast stays for the last result only."""
        if self._modal_open():
            return
        ring = getattr(self, "notices", None)
        if ring is None:
            return
        self.push_screen(NoticesScreen(ring))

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

