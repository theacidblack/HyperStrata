"""Logs page: the file list and the one viewer, side by side.

The list reads every file's kind, model, size, date and the two peaks; the
viewer follows the end until scrolled.  Copy, export, clear and remove each
ask first where the legacy lab did, and a log that belongs to the running
model is never removed.

Two levels, as the old page: the list moves with ``w``/``s`` and opens on
Enter; the viewer scrolls with the same keys, the page keys and the wheel.
``h``/``l`` step the file in either level, and Backspace or Esc leaves the
viewer.  Delete always asks first.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.timer import Timer
from textual.widgets import Static

from hyperlab import catalog, keymap
from hyperlab.actions import ActionResult
from hyperlab.components import Dialog, PageHeader
from hyperlab.pages.base import LabPage
from hyperlab.tokens import breakpoints
from .export import FolderPrompt
from .panels.log_list.panel import LogListPanel
from .panels.log_stream.panel import LogStreamPanel
from .search import SearchPrompt
from .tail import FOLLOW_SECONDS, LogFollower, run_config_note


def export_name(path: Path, folder: Path) -> Path:
    """The destination path, with -2, -3 ... on a name clash."""
    dest = folder / path.name
    if not dest.exists():
        return dest
    stem, suffix = path.stem, path.suffix
    number = 2
    while (folder / f"{stem}-{number}{suffix}").exists():
        number += 1
    return folder / f"{stem}-{number}{suffix}"


class RunNoteStreamPanel(LogStreamPanel):
    """The viewer, with one run-config sentence under its header.

    A config copied from another PC still reads, but its absolute roots do
    not exist here.  The note says so once, above the lines; it never blocks
    the read and it is empty for a local run.
    """

    def __init__(self, follower: LogFollower, note: Callable[[], str]) -> None:
        super().__init__(follower)
        self._note = note

    def _head_text(self, view) -> str:  # noqa: ANN001 - a LogView
        head = super()._head_text(view)
        try:
            note = self._note()
        except Exception:  # noqa: BLE001 - a note never stops the viewer
            note = ""
        return f"{head}\n{note}" if note else head


class LogsPage(LabPage):
    PAGE_NAME = "Logs"
    DEFAULT_CSS = """
    LogsPage {
        overflow-y: auto;
        overflow-x: hidden;
    }
    LogsPage .report {
        height: 1fr;
        min-width: 0;
    }
    LogsPage LogListPanel,
    LogsPage LogStreamPanel {
        height: 1fr;
        min-width: 0;
        max-width: 100%;
        overflow-x: hidden;
    }
    """
    # Esc, Backspace and Del stay the shell's keys; the page handles them in
    # on_key so they can leave a viewer without leaving the page.  They are
    # named in the key map but not bound here.  W (wrap) is a page key in the
    # one key map, so it is bound there once, never twice.
    BINDINGS = [
        Binding(row.key, row.action, row.what, show=row.kind != "hidden")
        for row in keymap.screen_keys("logs")
        if row.key not in keymap.RESERVED_APP_KEYS
    ]

    def __init__(
        self,
        follower: LogFollower | None = None,
        *,
        clipboard: Callable[[str], None] | None = None,
        running_ids: Callable[[], set[str]] | None = None,
        failed_ids: Callable[[], set[str]] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        lab = catalog.paths()
        self.follower = follower or LogFollower(
            lab.logs_dir, extra_dirs=(catalog.run_logs_dir(lab),)
        )
        self.list_panel = LogListPanel(self.follower)
        self.list_panel.on_open = self._open_from_click
        self.panel = RunNoteStreamPanel(self.follower, self._run_note)
        self._clipboard = clipboard
        self._running_ids = running_ids
        self._failed_ids = failed_ids
        self.list_panel.failed_ids = self.failed_ids
        self.open_viewer = False
        self.show_masthead = True
        self._timer: Timer | None = None
        self._small: bool | None = None
        # A hosted copy (the Server page's Files view) runs no timer of its
        # own: the host owns the tick (V-SRV-28).
        self._hosted = False

    def compose(self) -> ComposeResult:
        from hyperlab.components.report import Report

        if getattr(self, "show_masthead", True):
            yield PageHeader("logs")
        with Report():
            yield self.list_panel
            yield self.panel

    @property
    def status(self) -> str:
        count = len(self.follower.files(refresh=False))
        return f"LOGS {count} FILES"

    # --- data ----------------------------------------------------------
    def running_ids(self) -> set[str]:
        if self._running_ids is not None:
            return set(self._running_ids())
        try:
            from hyperlab.services import server as server_service

            model_id = server_service.get_service().running_model_id()
        except Exception:  # noqa: BLE001 - no service is not a running model
            return set()
        return {model_id} if model_id else set()

    def failed_ids(self) -> set[str]:
        """The log id of a run that ended in failure, from the one service."""
        if self._failed_ids is not None:
            return set(self._failed_ids())
        try:
            from hyperlab.services import server as server_service

            snapshot = server_service.get_service().snapshot()
        except Exception:  # noqa: BLE001 - no service is no failed run
            return set()
        if str(getattr(snapshot, "state", "")) != "failed":
            return set()
        log_path = getattr(snapshot, "log_path", None)
        if log_path is None:
            return set()
        name = Path(log_path).name
        for suffix in (".engine.log", ".previous.log", ".log"):
            if name.endswith(suffix):
                return {name[: -len(suffix)]}
        return set()

    def _run_note(self) -> str:
        """One sentence when the opened log's run config came from another PC."""
        try:
            entry = self.follower.current_file()
            if entry is None:
                return ""
            lab = getattr(self.app, "lab_paths", None)
            return run_config_note(self.follower.logs_dir, entry.log_id, lab)
        except Exception:  # noqa: BLE001 - a note never stops the viewer
            return ""

    def _too_small(self) -> bool:
        """The terminal's size, not this widget's inner size.

        The page is smaller than the terminal because the shell owns the
        header, the run bar and the footer, so measuring the page hid the list
        at a supported 80x24.
        """
        try:
            size = self.app.size
        except Exception:  # noqa: BLE001 - no app while the page is built
            size = self.size
        try:
            if size.width and size.height:
                if not breakpoints.is_supported(size.width, size.height):
                    return True
        except Exception:  # noqa: BLE001 - before the first layout
            pass
        try:
            return bool(self.screen and self.screen.has_class("-too-small"))
        except Exception:  # noqa: BLE001 - a page built without a screen
            return False

    def reload(self) -> None:
        try:
            paths = getattr(self.app, "lab_paths", None)
            if paths is not None:
                self.follower.logs_dir = paths.logs_dir
        except Exception:  # noqa: BLE001 - no app while the page is built
            pass
        if self._too_small():
            # The shell paints one size notice over this page; leave it alone.
            self.panel.enabled = False
            try:
                self.list_panel.display = False
                self.panel.display = False
            except Exception:  # noqa: BLE001 - not mounted yet
                pass
            self._sync_timer()
            return
        self.panel.enabled = self.open_viewer
        try:
            self.list_panel.display = not self.open_viewer
            self.panel.display = self.open_viewer
            if self.open_viewer:
                self.panel.reload()
            else:
                self.list_panel.reload()
        except Exception:  # noqa: BLE001 - one bad read never stops the page
            pass
        try:
            setter = getattr(self.app, "set_selection_hint", None)
        except Exception:  # noqa: BLE001 - a page built without an app
            setter = None
        if callable(setter):
            try:
                setter(self.selection_hint())
            except Exception:  # noqa: BLE001 - a hint never stops a reload
                pass
        self._sync_timer()

    def _refocus(self) -> None:
        self.focus_if_visible()

    def open_file(self, path: Path | str) -> None:
        self.follower.select(Path(path))
        self.open_viewer = True
        self.follower.set_follow(True)
        self.reload()
        self._refocus()

    def show_run(self, path: Path | str) -> None:
        """Show the run list with this run selected; Enter opens its log."""
        self.follower.select(Path(path))
        self.follower.set_follow(True)
        self.open_viewer = False
        self.reload()
        self._refocus()

    def _open_from_click(self) -> None:
        self.action_open()

    def _paint_view(self) -> None:
        self.panel.enabled = True
        self.panel.poll(force=True)

    def has_items(self) -> bool:
        """True while a log file exists, so Enter has something to open."""
        try:
            return bool(self.follower.files())
        except Exception:  # noqa: BLE001 - no log folder is not an error
            return False

    def at_first_row(self) -> bool:
        if self.open_viewer:
            try:
                return int(self.panel.scroll_y or 0) <= 0
            except Exception:  # noqa: BLE001 - first frame
                return True
        try:
            return self.follower.current_index() <= 0
        except Exception:  # noqa: BLE001 - no files is the first row
            return True

    # --- cursor hooks and back (K03, K02) -------------------------------
    def move_cursor(self, delta: int) -> bool:
        if self.open_viewer:
            # Shell delta: +1 is down (toward the end), rows_back is up.
            self._paint_scroll(-int(delta))
            return True
        if not self.follower.files():
            return False
        self.step_file(int(delta))
        return True

    def page_move(self, direction: int) -> bool:
        rows = self.panel.page_rows() if self.open_viewer else self.list_panel._visible_rows()
        if self.open_viewer:
            self._paint_scroll(-int(direction) * rows)
            return True
        if not self.follower.files():
            return False
        self.step_file(int(direction) * rows)
        return True

    def _paint_scroll(self, delta: int) -> None:
        self.panel.scroll_rows(delta)

    def cursor_home(self) -> bool:
        if self.open_viewer:
            self.follower.scroll_to_top()
            self._paint_view()
            return True
        if not self.follower.files():
            return False
        self.follower.select_at(0)
        self.reload()
        return True

    def cursor_end(self) -> bool:
        if self.open_viewer:
            self.follower.scroll_to_end()
            self._paint_view()
            return True
        entries = self.follower.files()
        if not entries:
            return False
        self.follower.select_at(len(entries) - 1)
        self.reload()
        return True

    def selection_hint(self) -> str:
        """The open viewer's file; the list row already shows the rest.

        The list has model, kind, size and time in its own columns, so a row
        sentence would repeat them.  While reading a file the one line names
        it; the viewer's own status line already says whether the tail is
        paused, so this line never repeats that.
        """
        if not self.open_viewer:
            return ""
        try:
            entry = self.follower.current_file()
        except Exception:  # noqa: BLE001 - no log folder is not a crash
            entry = None
        if entry is None:
            return ""
        return f"reading {entry.name}"

    def back(self) -> bool:
        if self.open_viewer:
            self.open_viewer = False
            self.reload()
            self._refocus()
            return True
        return False

    def remove_selected(self) -> bool:
        """The shell's Delete: always asks, never unlinks by itself."""
        entry = self.follower.current_file()
        if entry is None:
            self.notify("there is nothing to remove")
            return False
        self.action_remove()
        return True

    def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        """Delete, Esc and Backspace keep working when the page has focus."""
        if event.key == "delete":
            event.stop()
            self.action_remove()
        elif event.key == "escape":
            if self.back():
                event.stop()
        elif event.key == "backspace":
            if self.back():
                event.stop()
                return
            # No viewer to leave: Backspace backs out one shell level.
            back = getattr(self.app, "action_backspace", None)
            if callable(back):
                event.stop()
                back()

    # --- visibility ----------------------------------------------------
    def on_mount(self) -> None:
        # A page reads the lab the app was given, not the process-wide default:
        # Settings can point the lab at another home without a restart.
        lab = getattr(self.app, "lab_paths", None)
        if lab is not None and Path(getattr(lab, "logs_dir", "")) != self.follower.logs_dir:
            self.follower = LogFollower(Path(lab.logs_dir))
            self.list_panel.follower = self.follower
            self.panel.follower = self.follower
        if self.is_page_visible():
            self._start_timer()
            self._refocus()

    def on_show(self, event: events.Show) -> None:
        self._start_timer()
        self._refocus()

    def on_hide(self, event: events.Hide) -> None:
        self._stop_timer()

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        """A shrink or a grow past 80x24 repaints at once; the shell skips
        page reloads while the window is too small, so the page answers it."""
        try:
            small = self._too_small()
            if small == self._small:
                return
            self._small = small
            self.reload()
        except Exception:  # noqa: BLE001 - the first resize may precede compose
            pass

    def _start_timer(self) -> None:
        self._sync_timer()

    def _sync_timer(self) -> None:
        """The 0.2 s timer exists only in the viewer, only while following.

        In the list view its tick did nothing, and a hosted copy has the
        Server page's tick instead (V-SRV-10, V-SRV-28).
        """
        wanted = (
            not self._hosted
            and self.is_page_visible()
            and self.open_viewer
            and self.follower.follow
        )
        if not wanted:
            self._stop_timer()
            return
        if self._timer is None:
            self._timer = self.set_interval(
                FOLLOW_SECONDS, self._tick, name="log-follow"
            )
        self._tick()

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _tick(self) -> None:
        if not self.is_page_visible() or not self.open_viewer:
            self._stop_timer()
            return
        if not self.follower.follow:
            self._stop_timer()
            return
        self.panel.poll()

    def refresh_from_cache(self) -> None:
        """The host's tick: repaint from the follower's caches, start no timer."""
        self._sync_timer()
        if self.open_viewer:
            self.panel.poll()
        else:
            self.list_panel.reload()

    # --- keys ----------------------------------------------------------
    def _announce(self, result: ActionResult | None) -> None:
        if result is None or not result.message:
            return
        try:
            self.notify(result.message)
        except Exception:  # noqa: BLE001 - a toast never fails an action
            pass

    def action_reload_log(self) -> None:
        self.reload()
        self._announce(ActionResult(True, "logs reloaded"))

    def action_open(self) -> None:
        if not self.open_viewer:
            if not self.follower.files():
                self._announce(ActionResult(False, "there is nothing to open"))
                return
            self.open_viewer = True
        self.follower.set_follow(True)
        self.reload()

    def action_close(self) -> None:
        self.back()

    def action_follow(self) -> None:
        self._announce(self.follow(None))

    def action_level(self) -> None:
        self._announce(self.cycle_level())

    def action_search(self) -> None:
        self.app.push_screen(SearchPrompt(self.follower.search), self._search_answer)

    def action_wrap(self) -> None:
        if not self.open_viewer:
            return
        on = self.panel.toggle_wrap()
        self._announce(
            ActionResult(True, "wrap on; long lines read in full" if on else "wrap off; long lines are cut")
        )

    def _search_answer(self, value: str | None) -> None:
        if value is not None:
            self._announce(self.search(value))

    def action_next_match(self) -> None:
        self._announce(self.step_match(1))

    def action_previous_match(self) -> None:
        self._announce(self.step_match(-1))

    def action_previous_file(self) -> None:
        self.step_file(-1)

    def action_next_file(self) -> None:
        self.step_file(1)

    def _run_job(self, progress: str, work) -> None:
        """Run one slow log job off the key thread and report its result.

        The toast names the job first, then the result; the UI thread only
        paints those two sentences (V-SRV-05).
        """
        self._announce(ActionResult(True, progress))

        def runner() -> None:
            try:
                result = work()
            except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
                result = ActionResult(False, f"the job failed: {exc}")
            try:
                self.app.call_from_thread(self._announce, result)
            except Exception:  # noqa: BLE001 - the page may be closing
                pass

        try:
            self.run_worker(
                runner, thread=True, name="log-job", group="log-job", exclusive=True
            )
        except Exception:  # noqa: BLE001 - no worker loop: do it once, visibly
            self._announce(work())

    def action_copy(self) -> None:
        entry = self.follower.current_file()
        if entry is None:
            self._announce(ActionResult(False, "nothing is selected"))
            return

        def work():
            text, error = self._read_entry(entry)
            if error:
                return ActionResult(False, error)
            # The clipboard write belongs to the UI thread; the file read does
            # not, so the worker hands the text back before it is applied.
            applied = self.app.call_from_thread(self._copy_delivered, entry, text)
            return applied or ActionResult(
                True, f"copied {entry.name} to the clipboard"
            )

        self._run_job(f"copying {entry.name} ...", work)

    def action_export(self) -> None:
        entry = self.follower.current_file()
        if entry is None:
            self.notify("nothing is selected")
            return
        self.app.push_screen(
            FolderPrompt(
                "Export the log",
                str(entry.path.parent),
                "Type a folder. A name clash gets -2, then -3.",
            ),
            lambda folder: self._export_answer(folder),
        )

    def _export_answer(self, folder: str | None) -> None:
        if folder:
            self._run_job(
                f"exporting to {folder} ...",
                lambda: self.export_selected(folder),
            )

    def action_clear(self) -> None:
        if not self.follower.files():
            self.notify("there is nothing to clear")
            return
        self.app.push_screen(
            Dialog(
                "Clear every log?",
                "Every file in the log folder is removed. Run configs are kept.",
                confirm="Clear",
                cancel="Keep",
            ),
            self._clear_answer,
        )

    def _clear_answer(self, answer: bool | None) -> None:
        if answer:
            self._announce(self.clear_logs())

    def action_remove(self) -> None:
        entry = self.follower.current_file()
        if entry is None:
            self.notify("there is nothing to remove")
            return
        self.app.push_screen(
            Dialog(
                f"Remove {entry.name}?",
                "The file is removed from the log folder. Nothing else changes.",
                confirm="Remove",
                cancel="Keep",
            ),
            lambda answer: self._remove_answer(answer),
        )

    def _remove_answer(self, answer: bool | None) -> None:
        if answer:
            self._announce(self.remove_now())

    # --- actions -------------------------------------------------------
    def follow(self, on: bool | None = None) -> ActionResult:
        if on is None:
            following = self.follower.toggle_follow()
            state = "on" if following else "off"
        elif isinstance(on, bool):
            self.follower.set_follow(on)
            state = "on" if on else "off"
        else:
            return ActionResult(False, "follow takes on, off, or nothing to toggle")
        self.reload()
        sentence = "follow on; the end is shown" if state == "on" else "follow off; scroll with w/s"
        return ActionResult(True, sentence)

    def cycle_level(self) -> ActionResult:
        level = self.follower.cycle_level()
        self.reload()
        return ActionResult(True, f"level {level}")

    def set_level(self, level: str) -> ActionResult:
        self.follower.set_level(level)
        self.reload()
        return ActionResult(True, f"level {self.follower.level}")

    def search(self, text: str) -> ActionResult:
        self.follower.set_search(text)
        self.reload()
        view = self.follower.load()
        if not self.follower.search:
            return ActionResult(True, "search cleared")
        if not view.matches:
            return ActionResult(False, f'no line matches "{self.follower.search}"')
        line = view.matches[view.match_index] if view.matches else 0
        word = "match" if view.match_count == 1 else "matches"
        return ActionResult(
            True,
            f'search "{self.follower.search}" ({view.match_count} {word}, line {line})',
        )

    def step_match(self, delta: int = 1) -> ActionResult:
        line = self.follower.next_match(delta)
        self.reload()
        if self.open_viewer:
            # The search text did not change; the window did, so repaint it.
            self.panel.poll(force=True)
        if line < 0:
            return ActionResult(False, "no line matches the search")
        return ActionResult(True, f"match at line {line}")

    def step_file(self, delta: int = 1) -> ActionResult:
        self.follower.step(delta)
        self.follower.set_follow(True)
        self.reload()
        name = self.follower.path.name if self.follower.path else "none"
        return ActionResult(True, f"file {name}")

    def _read_entry(self, entry) -> tuple[str, str]:
        """The whole file and no error, or an empty text and one sentence."""
        try:
            return entry.path.read_text(encoding="utf-8", errors="replace"), ""
        except OSError as exc:
            return "", f"the copy failed: {exc}"

    def _copy_delivered(self, entry, text: str) -> ActionResult | None:
        """Put a worker-read text on the clipboard from the UI thread."""
        try:
            if self._clipboard is not None:
                self._clipboard(text)
            else:
                self.app.copy_to_clipboard(text)
        except Exception as exc:  # noqa: BLE001 - a clipboard is not required
            return ActionResult(False, f"the copy failed: {exc}")
        return ActionResult(True, f"copied {entry.name} to the clipboard")

    def copy_selected(self) -> ActionResult:
        entry = self.follower.current_file()
        if entry is None:
            return ActionResult(False, "nothing is selected")
        text, error = self._read_entry(entry)
        if error:
            return ActionResult(False, error)
        return self._copy_delivered(entry, text) or ActionResult(
            True, f"copied {entry.name} to the clipboard"
        )

    def export_selected(self, folder: str) -> ActionResult:
        entry = self.follower.current_file()
        if entry is None:
            return ActionResult(False, "nothing is selected")
        target = Path(folder).expanduser()
        if not target.is_dir():
            return ActionResult(False, f"no folder at {folder}")
        dest = export_name(entry.path, target)
        try:
            shutil.copy2(entry.path, dest)
        except OSError as exc:
            return ActionResult(False, f"the export failed: {exc}")
        return ActionResult(True, f"exported to {dest}")

    def _refusal(self, entries) -> ActionResult | None:
        running = self.running_ids()
        for entry in entries:
            if entry.log_id in running:
                message = (
                    f"{entry.log_id} is running; stop it before removing its logs"
                )
                try:
                    self.notify(message)
                except Exception:  # noqa: BLE001 - a toast is not the result
                    pass
                return ActionResult(False, message)
        return None

    def clear_logs(self) -> ActionResult:
        entries = self.follower.files()
        refused = self._refusal(entries)
        if refused is not None:
            return refused
        removed = 0
        for entry in entries:
            try:
                entry.path.unlink()
                removed += 1
            except OSError:
                pass
        self.open_viewer = False
        self.follower.select()
        self.follower.set_follow(True)
        self.reload()
        return ActionResult(True, f"removed {removed} log files")

    def remove_now(self) -> ActionResult:
        """Unlink the selected file.  Only answered questions reach this."""
        entry = self.follower.current_file()
        if entry is None:
            return ActionResult(False, "nothing is selected")
        refused = self._refusal([entry])
        if refused is not None:
            return refused
        try:
            entry.path.unlink()
        except OSError as exc:
            return ActionResult(False, f"the remove failed: {exc}")
        self.open_viewer = False
        self.follower.select()
        self.follower.set_follow(True)
        self.reload()
        return ActionResult(True, f"removed {entry.name}")


__all__ = ["LogsPage", "RunNoteStreamPanel", "export_name"]
