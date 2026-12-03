"""Setup page (X03): choose model folders, scan them and save the launchers.

The page draws the folder list and one row per GGUF file under it, with the
family name, the raw arch and a refusal sentence.  Save appends only the files
the engine runs and never replaces a row that is already in the catalog.

The page owns no process and reads headers only.
"""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static

from hyperlab import catalog
from hyperlab import keymap
from hyperlab.components import Dialog
from hyperlab.components.dialog.text_dialog import TextDialog
from hyperlab.pages.base import LabPage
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
        self.folders_panel = FoldersPanel(id="setup-folder-panel")
        self.findings_panel = FindingsPanel(id="setup-findings-panel")

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Model folder", classes="title")
            yield Static("", id="setup-note", classes="subtitle")
        yield self.folders_panel
        yield self.findings_panel

    # --- state ---------------------------------------------------------
    def reload(self) -> None:
        self.folders = scan_service.list_folders(self.lab)
        if self.mode == "browse":
            rows = [
                FolderRow(label, path)
                for label, path in scan_service.browse_items(self.browse_path)
            ]
            self.folders_panel.set_mode("browse")
        else:
            rows = [FolderRow(folder, folder) for folder in self.folders]
            self.folders_panel.set_mode("folders")
        self.folders_panel.set_rows(rows)
        self.findings_panel.set_findings(self.findings)
        self._paint_note()

    def _paint_note(self) -> None:
        supported = sum(1 for item in self.findings if item.ok)
        refused = len(self.findings) - supported
        if self.last_message:
            text = self.last_message
        elif self.findings:
            text = (
                f"{len(self.folders)} folder(s), {supported} supported, "
                f"{refused} refused"
            )
        else:
            text = (
                f"{len(self.folders)} folder(s); enter a folder to scan it"
                if self.folders
                else "add the folder that holds your model files"
            )
        try:
            self.query_one("#setup-note", Static).update(text)
        except Exception:  # noqa: BLE001 - the page may not be mounted
            pass

    @property
    def status(self) -> str:
        supported = sum(1 for item in self.findings if item.ok)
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
        supported = sum(1 for item in self.findings if item.ok)
        new = scan_service.new_count(self.lab, self.findings)
        name = Path(folder).name or str(folder)
        if not self.findings:
            self.last_message = f"no .gguf file in {name}; press a to add another folder"
        elif new:
            self.last_message = (
                f"scanned {name}: {len(self.findings)} file(s), {supported} can run, "
                f"{new} new. press s to add them."
            )
        else:
            self.last_message = (
                f"scanned {name}: {len(self.findings)} file(s), {supported} can run, "
                "and every one is already in the list. press esc to go back."
            )
        self._paint_note()
        self.findings_panel.set_findings(self.findings)
        return self.findings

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
                f"added {len(outcome.added)} {word}. press esc, then open the "
                "Launchers tab to start one."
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
    def start_browse(self, path: str = "") -> None:
        self.mode = "browse"
        self.browse_path = str(Path(path).expanduser()) if path else ""
        self.last_message = (
            f"browsing {self.browse_path}" if self.browse_path else "browsing this PC"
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
        return self.add_folder(row.path, scan_now=True)

    # --- keys ----------------------------------------------------------
    def action_add_folder(self) -> None:
        self._ask("Model folder", "The folder that holds your .gguf files.")

    def action_type_folder(self) -> None:
        self._ask("Model folder", "Type the full path, then press Enter.")

    def action_browse(self) -> None:
        self.start_browse(self.browse_path or "")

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
        self.scan_selected()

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
            self.add_folder(answer, scan_now=True)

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
