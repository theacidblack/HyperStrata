"""Models page: list, folder scan, new, remove, select, open the editor."""

from __future__ import annotations

import threading
from pathlib import Path

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.timer import Timer
from textual.widgets import ContentSwitcher, DataTable, Static
from textual.worker import WorkerState

from hyperlab import keymap
from hyperlab.actions import ActionResult
from hyperlab.components import Dialog, PageHeader
from hyperlab.pages.base import LabPage
from hyperlab.services import models as service
from hyperlab.tokens import breakpoints, motion
from .panels.model_table.panel import ModelTablePanel
from .picker import GgufPickerScreen
from .presets import ContextScreen, PresetPickerScreen
from .screens import PromptScreen


def running_model_id(lab) -> str:
    """The id of the launcher the server is running now, or ''."""
    try:
        from hyperlab.services import server

        return server.get_service(lab).running_model_id()
    except Exception:  # noqa: BLE001 - a page must paint without a server
        return ""


def scan_summary(result) -> str:  # noqa: ANN001 - a service ScanResult
    """One plain line for a scan: what landed, and what did not and why.

    Every file the scan saw is accounted for once.  A refused file and a file
    that is already listed are counts, never a list of names, so a long folder
    still leaves one readable line.
    """
    folder = Path(str(result.folder or "")).name or str(result.folder or "the folder")
    if result.error:
        return result.error
    if getattr(result, "cancelled", False):
        return result.text
    if not result.folder:
        return result.status or "no folder"
    if not Path(result.folder).is_dir():
        return f"the folder is not there: {result.folder}"
    if result.found == 0:
        return (
            f"no model files in {folder}; press o to open Setup and try another folder"
        )
    duplicates = sum(1 for _name, why in result.skipped if why == "already listed")
    unreadable = int(result.unreadable or 0)
    refused = len(result.skipped) - duplicates - unreadable
    parts = [f"added {len(result.added)}"]
    if refused > 0:
        parts.append(f"{refused} refused")
    if unreadable > 0:
        parts.append(f"{unreadable} unreadable")
    if duplicates > 0:
        parts.append(f"{duplicates} already listed")
    reasons: list[str] = []
    for _name, why in result.skipped:
        if why and why != "already listed" and why not in reasons:
            reasons.append(why)
    line = f"scanned {result.found} file(s) in {folder}: " + ", ".join(parts)
    if reasons:
        line = f"{line} ({'; '.join(reasons[:2])})"
    return line


def running_model_pid(lab) -> int:
    """The running server's pid, or 0 when nothing is running."""
    try:
        from hyperlab.services import server

        snapshot = server.get_service(lab).snapshot()
        return int(snapshot.pid or 0)
    except Exception:  # noqa: BLE001 - a page must paint without a server
        return 0


class ModelsPage(LabPage):
    PAGE_NAME = "Models"
    BINDINGS = keymap.page_bindings("models")
    DEFAULT_CSS = """
    ModelsPage {
        overflow-y: auto;
        min-width: 0;
    }
    ModelsPage .report {
        height: auto;
        min-width: 0;
    }
    ModelsPage ModelTablePanel {
        height: auto;
    }
    ModelsPage #models-table {
        min-height: 0;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._resize_timer: Timer | None = None
        self._notes: list[str] = []
        self._empty_reason = ""
        self._last_size: tuple[int, int] | None = None
        self._scanning = False
        self._scan_cancel: threading.Event | None = None
        self._discovered: list | None = None
        self._discovered_key: tuple | None = None
        self._discovering = False
        self._service = None

    def compose(self) -> ComposeResult:
        from hyperlab.components.report import Report

        yield PageHeader("models")
        with Report():
            yield ModelTablePanel()

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        # A child growing or shrinking (the detail line wrapping) is not a
        # resize of the page.  Only a real change of the page's own size
        # rebuilds the table; otherwise every arrow key would reload the list,
        # drop the scroll and leave the cursor off screen.
        size = (int(event.size.width), int(event.size.height))
        if size == self._last_size:
            return
        self._last_size = size
        if self._resize_timer is not None:
            self._resize_timer.stop()
        self._resize_timer = self.set_timer(motion.RESIZE_DEBOUNCE_SECONDS, self.reload)

    def _fit_width(self) -> None:
        """The table fills the page width by itself; nothing to span now."""
        return

    @property
    def status(self) -> str:
        """The page's one word.  A file count belongs to the list, not here."""
        if self._scanning:
            return "MODELS SCANNING"
        return "MODELS"

    def reload(self) -> None:
        self._fit_width()
        loaded = service.load_rows(getattr(self.app, "lab_paths", None))
        if loaded.notes:
            self._notes = list(loaded.notes)
        elif not loaded.first_run:
            self._notes = []
        try:
            panel = self.query_one(ModelTablePanel)
        except Exception:  # noqa: BLE001 - not composed yet
            return
        panel.notes = list(self._notes)
        panel.empty_reason = self._empty_reason
        panel.reload(loaded)
        key = tuple(
            (str(row.get("id") or ""), str(row.get("gguf") or ""))
            for row in loaded.rows
        )
        if key != self._discovered_key:
            self._discovered_key = key
            self._discovered = None
        self._prefetch_discovered()

    def _prefetch_discovered(self) -> None:
        """Warm the picker list in a worker; the key never reads every header."""
        if self._discovering or self._discovered is not None:
            return
        self._discovering = True

        def job() -> list:
            try:
                return service.discovered_files(getattr(self.app, "lab_paths", None))
            except Exception:  # noqa: BLE001 - a missing folder is an empty list
                return []

        def done(files: list) -> None:
            try:
                self.app.call_from_thread(self._discovered_ready, files)
            except Exception:  # noqa: BLE001 - a bare test app has no thread bridge
                pass

        try:
            self.run_worker(
                lambda: done(job()),
                thread=True,
                name="models-discover",
                group="models-discover",
                exclusive=True,
                exit_on_error=False,
            )
        except Exception:  # noqa: BLE001 - before mount: the key reads inline
            self._discovering = False

    def _discovered_ready(self, files: list) -> None:
        self._discovered = list(files)
        self._discovering = False

    def _files_for_picker(self) -> list:
        """The cached file list, or one inline read when no worker ran yet."""
        if self._discovered is not None:
            return list(self._discovered)
        return service.discovered_files(getattr(self.app, "lab_paths", None))

    # --- cursor hooks (K03) ---------------------------------------------
    def _table(self) -> DataTable | None:
        try:
            return self.query_one("#models-table", DataTable)
        except Exception:  # noqa: BLE001 - not mounted yet
            return None

    def _select_index(self, index: int) -> bool:
        table = self._table()
        if table is None or table.row_count <= 0:
            return False
        index = max(0, min(int(index), table.row_count - 1))
        table.move_cursor(row=index)
        try:
            self.query_one(ModelTablePanel)._show_detail(index)
        except Exception:  # noqa: BLE001 - the detail is a nicety
            pass
        return True

    def selection_hint(self) -> str:
        """The detail panel already names the model, its state and its file.

        Nothing is repeated here, so the shell can use the row for the scroll
        position on a short window.
        """
        return ""

    def has_items(self) -> bool:
        """True when the table has a row the Enter key can act on."""
        try:
            return self.query_one(ModelTablePanel).current_row() is not None
        except Exception:  # noqa: BLE001 - not mounted yet
            return False

    def at_first_row(self) -> bool:
        table = self._table()
        return table is None or table.row_count <= 0 or table.cursor_row <= 0

    def move_cursor(self, delta: int) -> bool:
        table = self._table()
        if table is None or table.row_count <= 0:
            return False
        return self._select_index(table.cursor_row + int(delta))

    def page_move(self, direction: int) -> bool:
        table = self._table()
        if table is None:
            return False
        step = max(1, int(table.size.height or 10) - 2)
        return self.move_cursor(int(direction) * step)

    def cursor_home(self) -> bool:
        return self._select_index(0)

    def cursor_end(self) -> bool:
        table = self._table()
        if table is None:
            return False
        return self._select_index(table.row_count - 1)

    def remove_selected(self) -> bool:
        self.action_remove()
        return True

    # --- actions -------------------------------------------------------
    RUN_KEY = "r"

    def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        """R runs the selected model; the page owns the key, not a sub-menu."""
        if str(getattr(event, "key", "")) == self.RUN_KEY:
            event.stop()
            self.action_run()

    def action_run(self) -> None:
        self.run_selected()

    def run_selected(self) -> ActionResult:
        """Start the selected model with the one server service call."""
        panel = self._panel()
        row = panel.current_row() if panel is not None else None
        if row is None:
            message = "no model is selected"
            self.notify(message)
            return ActionResult(False, message)
        state = (panel.states.get(str(row.get("id") or "")) if panel else None) or (
            service.model_state(row)
        )
        if state.word != "ready":
            message = f"this model cannot start: {state.reason or state.word}"
            self.notify(message)
            return ActionResult(False, message)
        return self._start_model(row)

    def _server(self):
        if self._service is None:
            from hyperlab.services import server as server_service

            self._service = server_service.get_service(self._lab())
        return self._service

    def _start_model(self, row: dict) -> ActionResult:
        def call():
            try:
                return self._server().start(dict(row))
            except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
                return ActionResult(False, f"the start did not run: {exc}")

        try:
            self.run_worker(
                call,
                thread=True,
                name="models-run",
                group="launch",
                exclusive=True,
                exit_on_error=False,
            )
        except Exception:  # noqa: BLE001 - no loop, no worker: start here
            return self._started(call())
        return ActionResult(True, f"starting {row.get('name') or row.get('id')}")

    def on_worker_state_changed(self, event) -> None:  # noqa: ANN001 - Textual event
        if str(getattr(event.worker, "name", "")) != "models-run":
            return
        if event.state is WorkerState.SUCCESS and event.worker.result is not None:
            self._started(event.worker.result)
        elif event.state is WorkerState.ERROR:
            self._started(
                ActionResult(False, f"the start did not run: {event.worker.error}")
            )

    def _started(self, result: ActionResult) -> ActionResult:
        self.notify(str(result.message))
        self.reload()
        if result.ok:
            land = getattr(self.app, "land_on_page", None)
            if callable(land):
                try:
                    land("server")
                except Exception:  # noqa: BLE001 - the shell may be a stub
                    pass
        return result

    def action_scan(self) -> None:
        """O scans the known model folder in the lane; O again cancels.

        With no folder to scan there is nothing to walk, so Setup opens and
        the user adds one there.
        """
        if self._scanning:
            self.cancel_scan()
            return
        # O is the explicit maintenance step: a damaged list is repaired here,
        # never inside a read or a reload.
        note = self.repair_catalog()
        if note:
            self.notify(note)
        folders = self._known_folders()
        if folders:
            self.scan_in_background(folders[0])
            return
        from hyperlab.pages.onboarding import PageScreen
        from hyperlab.pages.setup import SetupPage

        page = SetupPage(getattr(self.app, "lab_paths", None), id="setup-page")
        self.app.push_screen(PageScreen(page, screen_key="setup"), self._setup_answer)

    def _known_folders(self) -> list[str]:
        """Model folders already in the loaded rows; no disk read here."""
        panel = self._panel()
        out: list[str] = []
        for row in panel.rows if panel is not None else []:
            gguf = str(row.get("gguf") or "")
            if not gguf:
                continue
            folder = str(Path(gguf).parent)
            if folder not in out:
                out.append(folder)
        return out

    def scan_in_background(self, path: str) -> str:
        """Walk one folder in the execution lane, with a progress line.

        The list and its keys keep working while the scan runs.  A second
        call to ``action_scan`` cancels between files.
        """
        folder = str(Path(path or "").expanduser().resolve())
        note = self.begin_scan(folder)
        cancel = threading.Event()
        self._scan_cancel = cancel
        lab = getattr(self.app, "lab_paths", None)

        def work():
            return service.scan_folder(lab, folder, cancel=cancel)

        def done(job) -> None:  # noqa: ANN001 - a lane JobResult
            try:
                self.app.call_from_thread(self._scan_done, job)
            except Exception:  # noqa: BLE001 - a bare test app has no thread bridge
                pass

        try:
            self.app.lane.submit("catalog scan", work, key="models-scan", on_done=done)
        except Exception:  # noqa: BLE001 - no lane (a bare page): run it here
            self._scan_done(work())
        return note

    def repair_catalog(self) -> str:
        """The explicit maintenance step; returns its notes, '' when clean."""
        from hyperlab.services import catalog_store

        try:
            state = catalog_store.repair_catalog(self._lab())
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            return f"the model list was not repaired: {exc}"
        return "; ".join(state.notes)

    def cancel_scan(self) -> None:
        if self._scan_cancel is not None:
            self._scan_cancel.set()
            panel = self._panel()
            if panel is not None:
                panel.set_scan_line("cancelling the scan; the list stays usable")

    def _scan_done(self, job) -> None:  # noqa: ANN001 - a ScanResult or JobResult
        result = getattr(job, "value", job)
        if hasattr(job, "ok") and not job.ok:
            message = str(getattr(job, "error", "") or "the scan did not run")
        else:
            message = scan_summary(result)
        self._scanning = False
        self._scan_cancel = None
        self.end_scan()
        self._empty_reason = "" if getattr(result, "added", None) else message
        panel = self._panel()
        if panel is not None:
            panel.scan_summary = message
        self.reload()
        self.notify(message)

    def _setup_answer(self, message: str | None) -> None:
        text = str(message or "").strip()
        if text:
            self.notify(text)
        self.reload()

    def scan(self, path: str) -> ActionResult:
        """Add every supported file in one folder; never drop one silently."""
        if self._scanning:
            message = "a scan is already running; the list stays usable"
            self.notify(message)
            return ActionResult(False, message)
        folder = str(Path(path or "").expanduser().resolve())
        self.begin_scan(folder)
        try:
            result = service.scan_folder(getattr(self.app, "lab_paths", None), folder)
        finally:
            self.end_scan()
        message = scan_summary(result)
        # The toast lives for a moment; a scan that added nothing keeps its
        # reason on screen so the user knows why nothing arrived.  A scan that
        # added some rows keeps the one-line counts under the list so the
        # refused and duplicate files do not vanish with the toast.
        self._empty_reason = "" if result.added else message
        panel = self._panel()
        if panel is not None:
            # The result stays under the list, not only in a toast: a scan that
            # added nothing must keep its reason and its next key on screen.
            panel.scan_summary = message
        self.reload()
        return ActionResult(bool(result.added), message, result)

    def begin_scan(self, folder: str) -> str:
        """Mark a scan in progress; the list and its keys keep working."""
        self._scanning = True
        name = Path(folder or "").name or folder or "the folder"
        note = f"scanning {name}; the list stays usable"
        panel = self._panel()
        if panel is not None:
            panel.set_scan_line(note)
        return note

    def end_scan(self) -> None:
        self._scanning = False
        panel = self._panel()
        if panel is not None:
            panel.set_scan_line("")

    def _panel(self) -> ModelTablePanel | None:
        try:
            return self.query_one(ModelTablePanel)
        except Exception:  # noqa: BLE001 - not composed yet
            return None

    def action_new(self) -> None:
        """N: pick one GGUF, and Enter creates the launcher with the defaults."""
        files = self._files_for_picker()
        if files:
            self.app.push_screen(GgufPickerScreen(files), self._new_answer)
            return
        # Nothing to offer: a blank row would ask for a typed path.  Send the
        # owner to the page that can add the folder instead.
        sentence = (
            "no GGUF file was found; add the folder that holds your model "
            "files on Setup"
        )
        open_setup = getattr(self.app, "open_setup", None)
        if callable(open_setup):
            open_setup()
        self.notify(sentence)

    def _new_answer(self, path: str | None) -> None:
        if path:
            result = self.create_from_file(path)
            self.notify(result.message)

    def create_from_file(self, path: str) -> ActionResult:
        """Create one complete launcher from a GGUF file, no form to fill.

        One catalog object is read here and handed to every step of the action
        (build the row, find a blank row, write it), so the file is read once.
        """
        lab = self._lab()
        loaded = service.load_rows(lab)
        row, reason = service.launcher_from_file(lab, path, loaded=loaded)
        if row is None:
            return ActionResult(False, reason)
        # The user picked this file on purpose: its own context limit is the
        # best default for the new launcher, bounded by the floor and the cap.
        header = service.header_for(path)
        if header.context:
            value = max(service.CTX_MIN, min(int(header.context), service.CTX_MAX))
            row["ctx"] = value
            from hyperlab.services import args as args_service

            args_service.set_model_arg_value(row, "--max-context", str(value))
        rows = loaded.rows
        blank = next(
            (
                item
                for item in rows
                if not str(item.get("gguf") or "")
                and str(item.get("name") or "") == "New model"
            ),
            None,
        )
        if blank is not None:
            row["id"] = str(blank.get("id") or row.get("id") or "")
        try:
            result = (
                service.add_row(lab, row, loaded=loaded)
                if blank is None
                else service.store_row(lab, row, loaded=loaded)
            )
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            self.reload()
            return ActionResult(False, str(exc))
        error = service.write_failed(result)
        self.reload()
        if error:
            return ActionResult(False, error)
        name = service.family_display(str(row.get("family") or ""))
        bits = [
            name or "model",
            f"{row.get('ctx')} ctx",
            f"KV {row.get('kv') or 'q4_0'}",
            f"batch {row.get('batch') or 1024}",
        ]
        if service.is_on(row, "vision"):
            bits.append("pictures on")
        bits.append(f"port {row.get('port') or 8080}")
        if row.get("preset"):
            bits.append(f"preset {row['preset']}")
        return ActionResult(
            True,
            f"created {row.get('name')}: " + ", ".join(bits),
            row,
        )

    def action_select(self) -> None:
        panel = self.query_one(ModelTablePanel)
        row = panel.current_row()
        if row is not None:
            self.select(str(row.get("id") or ""))

    def select(self, id: str) -> ActionResult:  # noqa: A002 - the contract names it id
        panel = self.query_one(ModelTablePanel)
        for index, row in enumerate(panel.rows):
            if str(row.get("id") or "") == id:
                panel.query_one("#models-table").move_cursor(row=index)
                panel._show_detail(index)
                return ActionResult(True, f"selected {row.get('name') or id}", row)
        return ActionResult(False, f"no model with id {id}")

    def action_remove(self) -> None:
        panel = self.query_one(ModelTablePanel)
        row = panel.current_row()
        if row is None:
            self.notify("no model is selected")
            return
        if self.is_running(row):
            pid = running_model_pid(self._lab())
            where = f" (pid {pid})" if pid else ""
            self.notify(f"stop {row.get('name')} first: it is running{where}")
            return
        vision_id = f"{str(row.get('id') or '')}-vision"
        pair = next(
            (item for item in panel.rows if str(item.get("id") or "") == vision_id),
            None,
        )
        body = "The model file stays on disk. The launcher row is removed."
        if pair is not None:
            body = (
                "The model file stays on disk. The launcher row and its "
                f"pictures launcher ({pair.get('name') or vision_id}) are removed."
            )
        self.app.push_screen(
            Dialog(
                f"Remove {row.get('name')}?",
                body,
                confirm="Remove",
                cancel="Keep",
            ),
            lambda answer: self._remove_answer(row, answer),
        )

    def _remove_answer(self, row: dict, answer: bool | None) -> None:
        if answer:
            result = self.remove(str(row.get("id") or ""))
            self.notify(result.message)

    def remove(self, id: str) -> ActionResult:  # noqa: A002 - the contract names it id
        lab = self._lab()
        loaded = service.load_rows(lab)
        row = service.find_row(lab, id, loaded=loaded)
        if self.is_running(row):
            pid = running_model_pid(lab)
            where = f" (pid {pid})" if pid else ""
            message = f"stop {row.get('name') if row else id} first: it is running{where}"
            self.notify(message)
            return ActionResult(False, message)
        removed, error = service.remove_row_result(lab, id, loaded=loaded)
        self.reload()
        if error:
            return ActionResult(False, error)
        return ActionResult(removed, "removed" if removed else f"no model with id {id}")

    # --- helpers -------------------------------------------------------
    def _lab(self):
        return getattr(self.app, "lab_paths", None)

    def _selected(self) -> dict | None:
        return self.query_one(ModelTablePanel).current_row()

    def _store(self, row: dict) -> tuple[bool, str]:
        """Write one row and name the folder when the write did not land."""
        from hyperlab.services import args as args_service

        args_service.sync_fields_to_args(row)
        try:
            result = service.store_row(self._lab(), row)
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            return False, str(exc)
        error = service.write_failed(result)
        if error:
            return False, error
        return True, ""

    def _store_or_notify(self, row: dict) -> bool:
        ok, error = self._store(row)
        if not ok:
            self.notify(error)
        return ok

    def is_running(self, row: dict | None) -> bool:
        if row is None:
            return False
        current = running_model_id(self._lab())
        return bool(current) and current == str(row.get("id") or "")

    # --- M06: copy a launcher ------------------------------------------
    def action_copy(self) -> None:
        row = self._selected()
        if row is None:
            self.notify("there is nothing to copy")
            return
        if self.is_running(row):
            self.notify(f"stop {row.get('name')} first: it is running")
            return
        self.app.push_screen(
            PromptScreen(
                "Copy name",
                f"{row.get('name') or 'Model'} copy",
                "The copy keeps every field and its flags. The file stays shared.",
            ),
            lambda name: self._copy_answer(row, name),
        )

    def _copy_answer(self, row: dict, name: str | None) -> None:
        if not name:
            return
        result = self.copy(row, name)
        self.notify(result.message)

    def copy(self, row: dict, name: str) -> ActionResult:
        """Copy one launcher under a new name; refuses while it runs."""
        if self.is_running(row):
            return ActionResult(False, "stop it first: the launcher is running")
        lab = self._lab()
        loaded = service.load_rows(lab)
        rows = loaded.rows
        taken = [str(item.get("id") or "") for item in rows]
        taken += [str(item.get("name") or "") for item in rows]
        copy = service.copy_row(row, name, taken)
        try:
            result = service.add_row(lab, copy, loaded=loaded)
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            self.reload()
            return ActionResult(False, str(exc))
        error = service.write_failed(result)
        self.reload()
        if error:
            return ActionResult(False, error)
        return ActionResult(True, f"copied to {copy['name']}", copy)

    # --- M08: GGUF picker ----------------------------------------------
    def action_pick_file(self) -> None:
        row = self._selected()
        if row is None:
            self.notify("no model is selected")
            return
        name = str(row.get("name") or row.get("id") or "this model")
        self.app.push_screen(
            GgufPickerScreen(
                self._files_for_picker(),
                title=f"Point {name} at a file",
                note=(
                    "Enter replaces this launcher's file and context. "
                    "The file on disk is not moved."
                ),
                verb="replaces",
            ),
            self._pick_answer,
        )

    def _pick_answer(self, path: str | None) -> None:
        if path:
            result = self.pick_file(path)
            self.notify(result.message)

    def pick_file(self, path: str) -> ActionResult:
        """Point the selected row at one GGUF file, family gate applied."""
        row = self._selected()
        if row is None:
            return ActionResult(False, "no model is selected")
        item = service.gguf_file(path, launcher=True)
        if item is None:
            return ActionResult(False, "that file is not there")
        if not item.ok:
            return ActionResult(False, item.reason)
        row["family"] = item.family
        ok, reason = service.set_field(row, "gguf", item.path)
        if not ok:
            return ActionResult(False, reason)
        header = service.header_for(item.path)
        if header.context:
            row["ctx"] = max(service.CTX_MIN, min(int(header.context), service.CTX_MAX))
        if not row.get("preset"):
            from hyperlab.services import presets as preset_service

            preset = preset_service.default_preset(self._lab(), item.family)
            if preset:
                preset_service.apply_preset(row, preset)
                if header.context:
                    row["ctx"] = max(
                        service.CTX_MIN, min(int(header.context), service.CTX_MAX)
                    )
        if not self._store_or_notify(row):
            self.reload()
            return ActionResult(False, "the file was not saved")
        self.reload()
        return ActionResult(True, f"picked {item.name}")

    # --- M10: pictures on or off ---------------------------------------
    def action_pictures(self) -> None:
        row = self._selected()
        if row is None:
            self.notify("no model is selected")
            return
        family = service.family_of_row(row)
        arch = str(row.get("arch") or "")
        if family is None or not family.vision or arch in service.NO_VISION_ARCHS:
            if family is not None and not family.vision:
                self.notify(f"pictures n/a: the {family.display} family runs text only")
            else:
                self.notify("pictures n/a: the clover_moe architecture runs text only")
            return
        turning_off = service.is_on(row, "vision")
        projector = ""
        if not turning_off:
            projector = service.find_projector(str(row.get("gguf") or ""))
            if not projector:
                self.notify("no picture projector (mmproj) is paired with this file")
                return
        word = "off" if turning_off else "on"
        self.app.push_screen(
            Dialog(
                f"Turn pictures {word} for {row.get('name')}?",
                "The launcher is saved when you confirm. The model file does not change.",
                confirm=f"Turn {word}",
                cancel="Keep",
            ),
            lambda answer: self._pictures_answer(row, turning_off, projector, answer),
        )

    def _pictures_answer(
        self, row: dict, turning_off: bool, projector: str, answer: bool | None
    ) -> None:
        if not answer:
            return
        result = self.set_pictures(row, turning_off, projector)
        self.notify(result.message)

    def set_pictures(
        self, row: dict, turning_off: bool, projector: str = ""
    ) -> ActionResult:
        """Apply one pictures answer that the question already confirmed."""
        if turning_off:
            ok, reason = service.use_projector(row, "")
            word = "off"
        else:
            ok, reason = service.use_projector(row, projector)
            word = "on"
        if not ok:
            return ActionResult(False, reason)
        if not self._store_or_notify(row):
            self.reload()
            return ActionResult(False, "the pictures setting was not saved")
        self.reload()
        return ActionResult(True, f"pictures {word} for {row.get('name')}")

    # --- M09: presets, next context, context picker --------------------
    def action_presets(self) -> None:
        row = self._selected()
        if row is None:
            self.notify("no model is selected")
            return
        self.app.push_screen(PresetPickerScreen(row, self._lab()), self._after_preset)

    def _after_preset(self, answer: bool | None) -> None:
        if answer:
            self.reload()

    def apply_preset(self, name: str) -> ActionResult:
        """Apply one family preset by name, after the confirm had said yes."""
        row = self._selected()
        if row is None:
            return ActionResult(False, "no model is selected")
        from hyperlab.services import presets as preset_service

        family = service.family_of_row(row)
        key = family.key if family else str(row.get("family") or "")
        preset = next(
            (
                item
                for item in preset_service.list_presets(self._lab(), key)
                if str(item.get("name") or "") == name
            ),
            None,
        )
        if preset is None:
            return ActionResult(False, f"no preset named {name}")
        preset_service.apply_preset(row, preset)
        if not self._store_or_notify(row):
            self.reload()
            return ActionResult(False, "the preset was not saved")
        self.reload()
        return ActionResult(True, f"preset {name} applied")

    def action_next_context(self) -> None:
        row = self._selected()
        if row is None:
            self.notify("no model is selected")
            return
        value = service.next_context(row.get("ctx"))
        self.app.push_screen(
            Dialog(
                f"Change the context of {row.get('name')} to {value}?",
                "The launcher is saved when you confirm. The change applies on the next start.",
                confirm="Change",
                cancel="Keep",
            ),
            lambda answer: self._next_context_answer(value, answer),
        )

    def _next_context_answer(self, value: int, answer: bool | None) -> None:
        if not answer:
            return
        result = self.set_context(value)
        if result.ok:
            self.notify(f"context {value} for the selected model; applies on the next start")

    def set_context(self, value: int) -> ActionResult:
        row = self._selected()
        if row is None:
            return ActionResult(False, "no model is selected")
        try:
            number = int(value)
        except (TypeError, ValueError):
            return ActionResult(False, "the context must be a whole number")
        if number < service.CTX_MIN:
            message = (
                f"context {number} refused: {service.CTX_MIN} is the floor; "
                "the engine does not run lower"
            )
            self.notify(message)
            return ActionResult(False, message)
        if number > service.CTX_MAX:
            message = f"context {number} refused: the most is {service.CTX_MAX}"
            self.notify(message)
            return ActionResult(False, message)
        from hyperlab.services import args as args_service

        args_service.set_model_arg_value(row, "--max-context", str(number))
        row["ctx"] = number
        if not self._store_or_notify(row):
            self.reload()
            return ActionResult(False, "the context was not saved")
        self.reload()
        return ActionResult(True, f"context {number}")

    def action_context(self) -> None:
        row = self._selected()
        if row is None:
            self.notify("no model is selected")
            return
        self.app.push_screen(ContextScreen(row), self._context_answer)

    def _context_answer(self, value: int | None) -> None:
        if value is None:
            return
        result = self.set_context(value)
        if result.ok:
            self.notify(f"context {value}; applies on the next start")

    # --- M11: auto launchers ------------------------------------------
    def action_auto_all(self) -> None:
        self._ask_auto("")

    def action_auto_one(self) -> None:
        row = self._selected()
        if row is None:
            self.notify("there is no model to make a launcher for")
            return
        gguf = str(row.get("gguf") or "")
        folder = str(Path(gguf).parent) if gguf else ""
        if not folder:
            self.notify("this row has no file, so it has no folder to complete")
            return
        self._ask_auto(folder)

    def _ask_auto(self, folder: str) -> None:
        rows, _skipped = service.auto_launchers(self._lab(), folder)
        if not rows:
            self.notify("no launcher is missing")
            return
        word = "launcher" if len(rows) == 1 else "launchers"
        self.app.push_screen(
            Dialog(
                f"Create {len(rows)} {word}?",
                "One per model file that has none. A row already in the list is never overwritten.",
                confirm="Create",
                cancel="Keep",
            ),
            lambda answer: self._auto_answer(folder, answer),
        )

    def _auto_answer(self, folder: str, answer: bool | None) -> None:
        if answer:
            result = self.add_auto(folder)
            self.notify(result.message)

    def add_auto(self, folder: str = "") -> ActionResult:
        """Add the missing launchers; existing rows are never overwritten."""
        lab = self._lab()
        made, skipped = service.auto_launchers(lab, folder)
        if not made:
            return ActionResult(False, "no launcher is missing")
        rows = service.load_rows(lab).rows
        try:
            result = service.save_rows(lab, rows + made)
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            self.reload()
            return ActionResult(False, str(exc))
        error = service.write_failed(result)
        self.reload()
        if error:
            return ActionResult(False, error)
        word = "launcher" if len(made) == 1 else "launchers"
        message = f"created {len(made)} {word}"
        if skipped:
            message = f"{message}; {len(skipped)} file(s) skipped"
        return ActionResult(True, message, made)

    def action_edit(self) -> None:
        panel = self.query_one(ModelTablePanel)
        row = panel.current_row()
        if row is None:
            self.notify("no model is selected")
            return
        self.open_editor(str(row.get("id") or ""))

    def open_editor(self, model_id: str) -> None:
        host = self.app.query_one("#page-host", ContentSwitcher)
        try:
            editor = host.query_one("#page-editor")
        except Exception:  # noqa: BLE001 - the editor mounts on first use
            from hyperlab.pages.editor.page import EditorPage

            self.run_worker(self._mount_editor(EditorPage(model_id, id="page-editor"), model_id))
            return
        load = getattr(editor, "load", None)
        if callable(load):
            load(model_id)
        host.current = "page-editor"

    async def _mount_editor(self, editor, model_id: str) -> None:
        host = self.app.query_one("#page-host", ContentSwitcher)
        await host.mount(editor)
        editor.load(model_id)
        host.current = "page-editor"
