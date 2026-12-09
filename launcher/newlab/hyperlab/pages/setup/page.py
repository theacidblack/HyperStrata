"""Setup page (X03): choose model folders, scan them and save the launchers.

The page draws the folder list and one row per GGUF file under it, with the
family name, the raw arch and a refusal sentence.  Save appends only the files
the engine runs and never replaces a row that is already in the catalog.

The page owns no process and reads headers only.
"""

from __future__ import annotations

from pathlib import Path

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static

from hyperlab import catalog
from hyperlab import keymap
from hyperlab.tokens import palette
from hyperlab.components import Dialog
from hyperlab.components.dialog.text_dialog import TextDialog
from hyperlab.pages.base import LabPage
from hyperlab.services import folder_picker
from . import scan as scan_service
from .panels.findings.panel import FindingsPanel
from .panels.folders.panel import FolderRow, FoldersPanel


class SetupPage(LabPage):
    PAGE_NAME = "Model folder"
    SCREEN_KEY = "setup"
    BINDINGS = keymap.page_bindings("setup")
    DEFAULT_CSS = """
    SetupPage .page-head .title {
        width: auto;
        margin-right: $space-2;
        text-style: bold;
    }
    SetupPage .page-head .subtitle {
        width: 1fr;
    }
    SetupPage #setup-steps {
        height: 1;
        padding-left: $space-2;
    }
    SetupPage FoldersPanel {
        height: 8;
    }
    SetupPage FindingsPanel {
        height: 1fr;
    }
    """
    def __init__(self, lab: catalog.LabPaths | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.lab = lab or catalog.paths()
        self.folders: list[str] = []
        self.findings: list[scan_service.Finding] = []
        self.mode = "folders"
        self.browse_path = ""
        self.last_message = ""
        # A browse listing is read once per path on a worker and painted from
        # this cache; a network folder never stalls the frame (V-MOD-22).
        self._browse_cache: dict[str, list[tuple[str, str]]] = {}
        self._browse_loading: set[str] = set()
        # Tests inject a picker; the shipped page asks the desktop.
        self._picker = None
        self.folders_panel = FoldersPanel(id="setup-folder-panel")
        self.findings_panel = FindingsPanel(id="setup-findings-panel")

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Model folder", classes="title")
            yield Static("", id="setup-note", classes="subtitle")
        yield Static("", id="setup-steps", markup=False)
        yield self.folders_panel
        yield self.findings_panel

    # --- state ---------------------------------------------------------
    def reload(self) -> None:
        self.folders = scan_service.list_folders(self.lab)
        if self.mode == "browse":
            items = self._browse_cache.get(self.browse_path)
            if items is None:
                items = []
                self._load_browse(self.browse_path)
            rows = [FolderRow(label, path) for label, path in items]
            self.folders_panel.set_mode("browse")
        else:
            rows = [FolderRow(folder, folder) for folder in self.folders]
            self.folders_panel.set_mode("folders")
        self.folders_panel.set_rows(rows)
        self.findings_panel.set_findings(self.findings)
        self._paint_note()

    def _paint_note(self) -> None:
        models_found = sum(
            1 for item in self.findings if item.ok and item.kind == "model"
        )
        refused = sum(
            1 for item in self.findings if not item.ok and item.kind == "model"
        )
        projectors = sum(1 for item in self.findings if item.kind == "projector")
        drafts = sum(1 for item in self.findings if item.kind == "draft")
        extras = []
        if projectors:
            extras.append(f"{projectors} mmproj")
        if drafts:
            extras.append(f"{drafts} draft head(s)")
        extra_text = ("; " + ", ".join(extras)) if extras else ""
        if self.last_message:
            text = self.last_message
        elif self.findings:
            text = (
                f"{len(self.findings)} file(s): {models_found} can run, "
                f"{refused} refused{extra_text}"
            )
        elif self.folders:
            text = f"{len(self.folders)} folder(s) saved; scan one to see its files"
        else:
            text = "add the folder that holds your model files"
        try:
            self.query_one("#setup-note", Static).update(text)
        except Exception:  # noqa: BLE001 - the page may not be mounted
            pass
        self._paint_steps()

    def active_step(self) -> int:
        """Which of the four steps the page is on right now."""
        if not self.folders:
            return 1
        if not self.findings:
            return 2
        try:
            pending = scan_service.new_count(self.lab, self.findings)
        except Exception:  # noqa: BLE001 - an unreadable catalog is step 3
            pending = 1
        return 3 if pending else 4

    def _paint_steps(self) -> None:
        """Folders, then scan, then findings, then save: one obvious path."""
        try:
            line = self.query_one("#setup-steps", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        try:
            theme = str(self.app.theme)
        except Exception:  # noqa: BLE001 - a bare page still paints
            theme = palette.DEFAULT_THEME
        active = self.active_step()
        out = Text(" ")
        steps = ((1, "folders"), (2, "scan"), (3, "findings"), (4, "save"))
        for index, (number, word) in enumerate(steps):
            if index:
                out.append("  >  ", style=palette.colour(theme, "dim"))
            here = number == active
            role = "accent" if here else "muted"
            style = palette.colour(theme, role)
            label = f"({number} {word})" if here else f"{number} {word}"
            out.append(label, style=f"bold {style}" if here else style)
        line.update(out)

    @property
    def status(self) -> str:
        supported = sum(
            1 for item in self.findings if item.ok and item.kind == "model"
        )
        return f"SETUP {supported} FOUND"

    # --- folders -------------------------------------------------------
    def add_folder(self, folder: str, scan_now: bool = False) -> bool:
        text = str(folder or "").strip()
        if not text:
            self.last_message = "type the folder that holds your model files"
            self._paint_note()
            return False
        path = Path(text).expanduser()
        if not path.is_dir():
            self.last_message = f"the folder is not there: {path}"
            self._paint_note()
            return False
        self.folders = scan_service.add_folder(self.lab, str(path))
        self.mode = "folders"
        self.last_message = f"added {path}"
        self.reload()
        if scan_now:
            self.scan_folder(str(path))
        return True

    def remove_folder(self, folder: str) -> bool:
        text = str(folder or "").strip()
        if not text:
            return False
        self.folders = scan_service.remove_folder(self.lab, text)
        self.last_message = f"removed from the list: {text}"
        self.reload()
        return True

    def selected_folder(self) -> str:
        row = self.folders_panel.selected()
        return row.path if row is not None else ""

    # --- scan and save -------------------------------------------------
    def scan_folder(self, folder: str) -> list[scan_service.Finding]:
        self.findings = scan_service.scan(self.lab, folder)
        self._scan_message(folder)
        self.findings_panel.set_findings(self.findings)
        return self.findings

    def _scan_message(self, folder: str) -> None:
        supported = sum(
            1 for item in self.findings if item.ok and item.kind == "model"
        )
        new = scan_service.new_count(self.lab, self.findings)
        name = Path(folder).name or str(folder)
        if not self.findings:
            self.last_message = (
                f"step 2 scan: no .gguf file in {name}; "
                "press a to add another folder"
            )
        elif new:
            self.last_message = (
                f"step 3 review {name}: {len(self.findings)} file(s), "
                f"{supported} can run, {new} new. press s to add them."
            )
        else:
            self.last_message = (
                f"step 4 saved: scanned {name}: {len(self.findings)} file(s), "
                f"{supported} can run, and every one is already in the list. "
                "press esc to go back."
            )
        self._paint_note()

    def scan_in_background(self, folder: str) -> None:
        """Read the headers off the UI thread and paint the result when done.

        A folder of large GGUFs takes seconds to read; doing it on the event
        loop froze the whole lab and the keys stopped answering.
        """
        name = Path(folder).name or str(folder)
        self.last_message = f"scanning {name} ..."
        self._paint_note()
        try:
            self.run_worker(
                lambda: self._scan_job(folder),
                thread=True,
                name="folder-scan",
                group="folder-scan",
                exclusive=True,
                exit_on_error=False,
            )
        except Exception:  # noqa: BLE001 - a page before mount scans inline
            self.scan_folder(folder)

    def _scan_job(self, folder: str) -> None:
        findings = scan_service.scan(self.lab, folder)
        try:
            self.app.call_from_thread(self.apply_scan, folder, findings)
        except Exception:  # noqa: BLE001 - a bare test app has no thread bridge
            pass

    def apply_scan(self, folder: str, findings: list[scan_service.Finding]) -> None:
        """A finished scan fills the findings; it never writes the catalog.

        Save is the only write, and its message says how many rows it will
        add, so the visible fourth step is never bypassed (V-MOD-16).
        """
        self.findings = findings
        self.findings_panel.set_findings(self.findings)
        self._scan_message(folder)

    def scan_selected(self) -> list[scan_service.Finding]:
        folder = self.selected_folder()
        if not folder:
            self.last_message = "there is no folder to scan"
            self._paint_note()
            return []
        return self.scan_folder(folder)

    def save(self) -> scan_service.SaveOutcome:
        outcome = scan_service.save(self.lab, self.findings)
        if not outcome.ok:
            self.last_message = outcome.reason or "nothing was saved"
        elif outcome.added:
            word = "launcher" if len(outcome.added) == 1 else "launchers"
            self.last_message = (
                f"step 4 saved: added {len(outcome.added)} {word}. press esc, "
                "then open the Launchers tab to start one."
            )
        elif outcome.skipped:
            self.last_message = (
                "nothing new was added; those files are already in the list or "
                "cannot run. press esc to go back."
            )
        else:
            self.last_message = (
                "there is nothing to add yet; press enter on a folder to scan it."
            )
        self._paint_note()
        return outcome

    # --- browse --------------------------------------------------------
    def _load_browse(self, path: str) -> None:
        """Read one folder listing off the UI thread, once per path."""
        if path in self._browse_loading:
            return
        self._browse_loading.add(path)

        def work():
            return path, scan_service.browse_items(path)

        try:
            if not self.is_mounted:
                raise RuntimeError("not mounted")
            self.run_worker(
                work,
                thread=True,
                name="browse",
                group="browse",
                exclusive=True,
                exit_on_error=False,
            )
        except Exception:  # noqa: BLE001 - a bare page reads it inline
            self._browse_loading.discard(path)
            self._browse_ready(path, scan_service.browse_items(path))

    def _browse_ready(self, path: str, items: list[tuple[str, str]]) -> None:
        self._browse_loading.discard(path)
        self._browse_cache[path] = list(items)
        if self.mode == "browse" and self.browse_path == path:
            self.reload()

    def on_worker_state_changed(self, event) -> None:  # noqa: ANN001 - Textual event
        from textual.worker import WorkerState

        if str(getattr(event.worker, "name", "")) != "browse":
            return
        if event.state is WorkerState.SUCCESS and event.worker.result is not None:
            path, items = event.worker.result
            self._browse_ready(path, items)
        else:
            self._browse_loading.clear()

    def start_browse(self, path: str = "") -> None:
        self.mode = "browse"
        self.browse_path = str(Path(path).expanduser()) if path else ""
        self.last_message = (
            f"browsing {self.browse_path}" if self.browse_path else "browsing this PC"
        )
        # The key that opens the browser reads its first listing once, so the
        # user can act on the rows at once.  Every later reload of another
        # path goes to the worker and paints from the cache (V-MOD-22).
        if self.browse_path not in self._browse_cache:
            self._browse_cache[self.browse_path] = scan_service.browse_items(
                self.browse_path
            )
        self.reload()

    def browse_enter(self) -> bool:
        row = self.folders_panel.selected()
        if row is None or not row.path:
            return False
        self.start_browse(row.path)
        return True

    def choose_browse(self) -> bool:
        """Enter in browse mode: choose the highlighted folder, ``..`` goes up."""
        row = self.folders_panel.selected()
        if row is None or not row.path:
            self.last_message = "there is no folder to choose"
            self._paint_note()
            return False
        if row.label == "..":
            self.start_browse(row.path)
            return True
        if not self.add_folder(row.path, scan_now=False):
            return False
        self.scan_in_background(row.path)
        return True

    # --- keys ----------------------------------------------------------
    def action_add_folder(self) -> None:
        self._ask("Model folder", "The folder that holds your .gguf files.")

    def action_type_folder(self) -> None:
        self._ask("Model folder", "Type the full path, then press Enter.")

    def action_browse(self) -> None:
        """B: the desktop folder dialog; the in-lab browser is the fallback.

        The dialog runs on a worker so the terminal keeps drawing while it is
        open.  A machine with no desktop chooser gets the in-terminal browser
        and one sentence saying so.
        """
        if not self._picker_available():
            self.start_browse(self.browse_path or "")
            self.last_message = (
                "no desktop folder dialog here; browsing inside the lab. "
                "press enter on a folder to choose it."
            )
            self._paint_note()
            return
        try:
            self.run_worker(
                self._worker_pick,
                thread=True,
                name="folder-picker",
                group="folder-picker",
                exclusive=True,
                exit_on_error=False,
            )
        except Exception:  # noqa: BLE001 - no worker before mount
            self._worker_pick()

    # --- the desktop picker -------------------------------------------
    def _picker_available(self) -> bool:
        if self._picker is not None:
            return True
        try:
            return bool(folder_picker.available())
        except Exception:  # noqa: BLE001 - no desktop is a fallback, not a crash
            return False

    def browse_for_folder(self) -> str | None:
        """Open the desktop picker and return the folder, or None."""
        picker = self._picker or folder_picker.pick_folder
        start = self.browse_path or self.selected_folder() or str(Path.home())
        try:
            return picker(start)
        except Exception:  # noqa: BLE001 - a broken dialog is a cancelled dialog
            return None

    def _worker_pick(self) -> None:
        path = self.browse_for_folder()
        if not path:
            return
        try:
            self.app.call_from_thread(self.picked_folder, path)
        except Exception:  # noqa: BLE001 - a bare test app has no thread bridge
            self.picked_folder(path)

    def picked_folder(self, path: str) -> None:
        """The dialog returned a folder: add it and scan it off the UI thread."""
        if not self.add_folder(path, scan_now=False):
            return
        self.scan_in_background(str(Path(path).expanduser()))

    def action_remove_folder(self) -> None:
        folder = self.selected_folder()
        if self.mode == "browse":
            self.last_message = "choose a folder before removing one from the list"
            self._paint_note()
            return
        if not folder:
            self.last_message = "there is no folder to remove"
            self._paint_note()
            return
        self.app.push_screen(
            Dialog(
                "Remove this folder from the list?",
                f"{folder}\nThe folder and its files stay on disk.",
                confirm="Remove",
                cancel="Cancel",
            ),
            self._remove_answer,
        )

    def _remove_answer(self, answer: bool | None) -> None:
        if answer:
            self.remove_folder(self.selected_folder())

    def remove_selected(self) -> bool:
        """Del removes the selected folder; x is the shell's unload key."""
        self.action_remove_folder()
        return True

    def action_save(self) -> None:
        self.save()

    def action_scan_selected(self) -> None:
        if self.mode == "browse":
            self.choose_browse()
            return
        folder = self.selected_folder()
        if not folder:
            self.last_message = "there is no folder to scan"
            self._paint_note()
            return
        self.scan_in_background(folder)

    def action_browse_in(self) -> None:
        self.browse_enter()

    def action_rescan(self) -> None:
        if self.mode == "browse":
            self.reload()
        else:
            self.scan_selected()

    def _ask(self, title: str, body: str) -> None:
        start = self.browse_path or self.selected_folder()
        self.app.push_screen(
            TextDialog(title, value=start, body=body, confirm="Add"),
            self._typed_folder,
        )

    def _typed_folder(self, answer: str | None) -> None:
        if answer:
            if self.add_folder(answer, scan_now=False):
                self.scan_in_background(str(Path(answer).expanduser()))

    # --- cursor hooks --------------------------------------------------
    def move_cursor(self, delta: int) -> bool:
        if self.mode == "browse":
            return self.folders_panel.move(delta)
        if self.findings:
            moved = self.findings_panel.move(delta)
            if moved:
                return True
        return self.folders_panel.move(delta)

    def page_move(self, direction: int) -> bool:
        return self.move_cursor(direction * 5)

    def cursor_home(self) -> bool:
        if self.mode == "browse":
            return self.folders_panel.home()
        self.findings_panel.cursor = 0
        return self.folders_panel.home()

    def cursor_end(self) -> bool:
        if self.mode == "browse":
            return self.folders_panel.end()
        if self.findings:
            self.findings_panel.cursor = len(self.findings) - 1
        return self.folders_panel.end()

    def back(self) -> bool:
        if self.mode == "browse":
            self.mode = "folders"
            self.browse_path = ""
            self.last_message = ""
            self.reload()
            return True
        return False
