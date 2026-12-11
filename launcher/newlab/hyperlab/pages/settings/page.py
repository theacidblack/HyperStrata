"""Settings: a small workspace of groups, a find box and real controls.

The page is one scroll with six labelled groups, a category strip and a find
line.  It changes no store field that did not exist before: every row still
reads and writes ``settings.json``, ``build.json`` or the path it names.

Groups, in reading order:

* Behaviour - refresh, theme, run logs, start card, keep running, command;
* Files - the seven lab paths;
* Performance - the CPU pin, the flag the run gets and the core map;
* Maintenance - restore defaults and reset data, both with a confirm.

The engine binary and the model library are not here.  Build and Models own
them, so this page shows each fact once.
"""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from hyperlab import catalog, keymap, plan, platform
from hyperlab.actions import ActionResult
from hyperlab.components import Dialog, PageHeader
from hyperlab.pages.base import LabPage
from hyperlab.services import build_config, bundle, cpu_topology, engines, zip_update
from hyperlab.services import lab_migrate
from hyperlab.services import release_check, repo_update, update
from hyperlab.services.server import get_service
from hyperlab.tokens import palette
from .editor import PathsEditor, SearchPrompt, SourcePrompt
from .install import EngineUpdater, UpdateResult
from .panels.cpu.panel import CpuPanel
from .panels.lab import ops
from .panels.lab.panel import LabPanel
from .panels.maintenance.panel import MaintenancePanel
from .panels.paths.panel import PathsPanel
from .report import KvRow, Section
from .store import PATH_KEYS, SettingsStore, clamp_tick
from .strip import CategoryStrip

#: ``key, label`` for the strip.  ``all`` is the first chip and the default.
#: The Engine and Model library groups are gone: Build and Models own those
#: facts, and Settings keeps only the values this page really sets.
CATEGORIES: tuple[tuple[str, str], ...] = (
    ("all", "All"),
    ("behaviour", "Behaviour"),
    ("files", "Files"),
    ("performance", "Performance"),
    ("maintenance", "Maintenance"),
    ("update", "Update"),
)


def _engine_widget_id(entry_id: object) -> str:
    """A Textual-safe widget suffix for a kept-engine id.

    Folder names carry version dots (``0.2.0-cu13``); widget ids must be
    ``[A-Za-z0-9_-]`` only, so dots and anything else become ``-``. The
    activate handler maps the sanitized suffix back to the real entry id.
    """
    safe = "".join(
        ch if ("a" <= ch <= "z" or "A" <= ch <= "Z" or "0" <= ch <= "9" or ch in "-_") else "-"
        for ch in str(entry_id)
    )
    return safe or "engine"


class UpdateChoiceDialog(Dialog):
    """The two update ways, with the first (source + rebuild) focused on open.

    ``Dialog`` marks its safe chip (Cancel) on mount.  Here A is the default
    because it needs no signed bundle and works today; Enter with no move takes
    it, and Cancel is still one arrow away.
    """

    def on_mount(self) -> None:
        super().on_mount()
        # Dialog.focus() lands after this handler returns, so refocus on the
        # next tick or the safe (Cancel) chip keeps the focus.
        self.call_later(self._focus_first_choice)

    def _focus_first_choice(self) -> None:
        try:
            self.query_one("#dialog-choice-0").focus()
        except Exception:  # noqa: BLE001 - a dialog without chips keeps its safe one
            pass


class UpdateSection(Section):
    """UPDATE group: the check button, the kept engines and a repository pull.

    Nothing here runs by itself.  The engine rows are a local read of the kept
    store, which never creates its root; the network is reached only when the
    page's actions are pressed.  An engine row that is not current is an
    action: Enter on it makes that build the one the lab launches.
    """

    def __init__(self, entries: list | None = None) -> None:
        super().__init__("Update", category="update")
        self._entries = list(entries or ())

    def compose(self) -> ComposeResult:
        yield from self.header()
        with Vertical(id="settings-engines"):
            rows = self.engine_rows()
            if rows:
                yield from rows
            else:
                yield Static("no kept engines yet", classes="note", markup=False)
        yield KvRow(
            "check update",
            "check for update",
            value_id="settings-update-check",
            kind="action",
            note="asks the public releases only when pressed",
        )
        yield KvRow(
            "download",
            "update engine",
            value_id="settings-update-download",
            kind="action",
            note="asks first: source + rebuild (about 1-2 min), or source + ready engine (no build)",
        )
        yield KvRow(
            "pull rebuild",
            "pull and rebuild",
            value_id="settings-update-pull",
            kind="action",
            note="source in place, then an incremental rebuild; refuses a dirty tree or no upstream",
        )
        yield Static("", id="settings-update-note", classes="note", markup=False)

    def engine_rows(self) -> list[KvRow]:
        """One row per kept engine, already newest first from the store."""
        rows: list[KvRow] = []
        for entry in self._entries:
            when = f"built {entry.built}" if entry.built else "build date unknown"
            note = when if entry.current else f"{when}; enter: use this engine"
            rows.append(
                KvRow(
                    str(entry.version),
                    f"{entry.lane} - {'current' if entry.current else 'kept'}",
                    value_id=f"settings-update-engine-{_engine_widget_id(entry.id)}",
                    kind="info" if entry.current else "action",
                    note=note,
                )
            )
        return rows

    def set_entries(self, entries: list | None) -> None:
        """Replace the list after a use or a reload, keeping the rows live."""
        self._entries = list(entries or ())
        try:
            holder = self.query_one("#settings-engines", Vertical)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        try:
            holder.remove_children()
            rows = self.engine_rows()
            if rows:
                holder.mount(*rows)
            else:
                holder.mount(Static("no kept engines yet", classes="note", markup=False))
        except Exception:  # noqa: BLE001 - a list that cannot paint is not a failure
            pass


class SettingsPage(LabPage):
    PAGE_NAME = "Settings"
    can_focus = True
    DEFAULT_CSS = """
    SettingsPage {
        overflow-y: hidden;
    }
    SettingsPage .settings-body {
        height: 1fr;
        width: 1fr;
        overflow-y: auto;
    }
    SettingsPage .settings-filter {
        height: 1;
        width: 1fr;
        padding-left: $space-2;
        color: $on-surface-variant;
    }
    SettingsPage .section-note {
        height: 1;
        margin-top: $space-1;
        padding-left: 20;
        color: $on-surface-variant;
    }
    SettingsPage .note {
        height: auto;
        padding-left: 20;
        color: $on-surface-variant;
    }
    /* Compact screens give the value the whole row: a two-column note beside
       a 30-cell value only made both halves hard to read.  The filter line
       still carries the save state. */
    Screen.-compact SettingsPage KvRow .hint {
        display: none;
    }
    """
    BINDINGS = keymap.page_bindings("settings")

    def __init__(
        self,
        store: SettingsStore | None = None,
        *,
        topology: cpu_topology.Topology | None = None,
        shim_bin: str | None = None,
        path_value: str | None = None,
        launcher: str | None = None,
        is_running=None,  # noqa: ANN001 - a callable in tests
        running_model=None,  # noqa: ANN001 - a callable returning (name, pid)
        update_fetch=None,  # noqa: ANN001 - a fake for release_check.check
        update_fetch_bytes=None,  # noqa: ANN001 - a fake for release_check.download
        repo_runner=None,  # noqa: ANN001 - a fake for repo_update git calls
        engine_store=None,  # noqa: ANN001 - a real or fake EngineStore
        running_version=None,  # noqa: ANN001 - a callable in tests
        build_action=None,  # noqa: ANN001 - the Build tab's own build entry
        host_probe=None,  # noqa: ANN001 - a fake plan.detect_host in tests
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.store = store or SettingsStore()
        self.running_check = is_running or (lambda: get_service().is_alive())
        self.running_model = running_model or self._service_model
        self.update_fetch = update_fetch
        self.update_fetch_bytes = update_fetch_bytes
        self.repo_runner = repo_runner
        self._engine_store = engine_store
        self._running_version = running_version
        self.build_action = build_action
        self.host_probe = host_probe
        self._pending_bundle = None
        self._update_busy = False
        self._download_busy = False
        self._last_check = None
        self.updater = EngineUpdater(self.store.paths(), is_running=self.running_check)
        self.lab_panel = LabPanel(self.store, path_value=path_value, bin_dir=shim_bin)
        self.pathyper_panel = PathsPanel(self.store)
        self.cpu_panel = CpuPanel(self.store, topology=topology or cpu_topology.read_topology())
        self.maintenance_panel = MaintenancePanel()
        self.update_section = UpdateSection(self.kept_engines())
        # One home per truth: the engine binary is Build's, the model library
        # is Models'.  Their panels are not built here, so their rows cannot
        # receive a key while nothing is mounted to show the change.
        self.panels = (
            self.lab_panel,
            self.pathyper_panel,
            self.cpu_panel,
            self.maintenance_panel,
            self.update_section,
        )
        self.shim_bin = shim_bin
        self.path_value = path_value
        self.launcher = launcher or self._default_launcher()
        self.category = "all"
        self.query_text = ""
        self.strip: CategoryStrip | None = None
        self.last_message = ""
        self.selected_row = ""
        self._probe_busy = False

    def _default_launcher(self) -> str:
        lab = self.store.paths()
        return str(platform.launcher_path(lab.dev_root))

    def compose(self) -> ComposeResult:
        yield PageHeader("settings")
        yield Static("", id="settings-note", classes="subtitle", markup=False)
        self.strip = CategoryStrip(CATEGORIES, self.category, id="settings-categories")
        yield self.strip
        yield Static("", id="settings-filter", classes="settings-filter", markup=False)
        with Vertical(classes="settings-body"):
            yield self.lab_panel
            yield self.pathyper_panel
            yield self.cpu_panel
            yield self.maintenance_panel
            yield self.update_section

    @property
    def status(self) -> str:
        """One legacy sentence for the shell status line, never the tab name."""
        # Settings reports only its own state; model folders belong to Models.
        sentence = (
            f"settings from {self.store.config_file.name}; "
            "model folders are on the Models tab"
        )
        return f"unsaved changes - {sentence}" if self.store.dirty else sentence

    def on_mount(self) -> None:
        # base.tcss gives every page one scroll context.  This page scrolls its
        # body instead, so the head stays put; the shell paints the scroll
        # state in its one status row.
        # Mount does no update work: the release check, the download, the pull
        # and the engine switch run only when a row or key asks for them.
        self.styles.overflow_y = "hidden"
        self.styles.overflow_x = "hidden"
        if self.strip is not None:
            self.strip.set_current(self.category)
        self.apply_filter()
        self.call_after_refresh(self._ensure_selection)
        self.call_after_refresh(self._sync_filter_line)

    def on_show(self, event) -> None:  # noqa: ANN001 - Textual event
        """A page that becomes visible gets a row under the cursor."""
        self.call_after_refresh(self._ensure_selection)

    def reload(self) -> None:
        super().reload()
        for panel in self.panels:
            try:
                panel.reload()
            except Exception:  # noqa: BLE001 - a panel that is not mounted yet
                continue
        try:
            self.update_section.set_entries(self.kept_engines())
        except Exception:  # noqa: BLE001 - a list that cannot paint is not a failure
            pass
        self.apply_filter()
        self._ensure_selection()
        try:
            self.query_one("#settings-note", Static).update(self.last_message)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    # --- categories and find -------------------------------------------
    def category_label(self, key: str | None = None) -> str:
        wanted = key or self.category
        return dict(CATEGORIES).get(wanted, "All")

    def set_category(self, key: str) -> None:
        """Show one group, or all of them.  The cursor moves to a shown row."""
        chosen = key if key in dict(CATEGORIES) else "all"
        self.category = chosen
        if self.strip is not None:
            self.strip.set_current(chosen)
        self.apply_filter()
        if not self.selected_row or not self.row_visible(self.selected_row):
            visible = self.rows()
            if visible:
                self.select_row(visible[0])
            else:
                self.selected_row = ""
        self._scroll_to_top()
        self._sync_filter_line()
        self.call_after_refresh(self._sync_shell_hint)

    def _sync_shell_hint(self) -> None:
        """Ask the shell to repaint its one status row after a filter change."""
        sync = getattr(self.app, "_sync_selection_hint", None)
        if callable(sync):
            try:
                sync()
            except Exception:  # noqa: BLE001 - a hint never stops a filter
                pass

    def cycle_category(self, delta: int) -> None:
        keys = [key for key, _label in CATEGORIES]
        try:
            index = keys.index(self.category)
        except ValueError:
            index = 0
        self.set_category(keys[(index + int(delta)) % len(keys)])

    def action_next_category(self) -> None:
        self.cycle_category(1)

    def action_previous_category(self) -> None:
        self.cycle_category(-1)

    def action_search(self) -> None:
        self._push_later(SearchPrompt(self.query_text), self._search_answer)

    def _search_answer(self, value: str | None) -> None:
        if value is None:
            return
        self.set_query(value)

    def set_query(self, value: str) -> None:
        self.query_text = str(value or "").strip()
        if self.query_text:
            self.category = "all"
            if self.strip is not None:
                self.strip.set_current("all")
        self.apply_filter()
        visible = self.rows()
        if visible:
            self.select_row(visible[0])
        else:
            self.selected_row = ""
        self._announce(
            ActionResult(
                True,
                (
                    f"{len(visible)} settings match"
                    if self.query_text
                    else "find cleared"
                ),
            )
        )
        self._sync_filter_line()
        self.call_after_refresh(self._sync_shell_hint)

    def row_visible(self, row_id: str) -> bool:
        return any(self.row_id(row) == row_id for row in self.rows())

    def apply_filter(self) -> None:
        """Hide the groups and rows that this category or find text excludes."""
        query = self.query_text.strip().lower()
        for panel in self.panels:
            in_category = self.category == "all" or panel.category == self.category
            shown = 0
            try:
                rows = list(panel.query(KvRow))
            except Exception:  # noqa: BLE001 - not mounted yet
                rows = []
            for row in rows:
                match = in_category and (not query or query in row.search_text())
                row.display = match
                if match:
                    shown += 1
            panel.display = in_category and (shown > 0 if query else True)
        if self.selected_row and not self.row_visible(self.selected_row):
            self.selected_row = ""

    def filter_line_text(self) -> str:
        """One compact line: the scope, the count and any unsaved change.

        Movement and the find key are in the footer, so this line does not
        repeat them.  The only key it names is the one that clears a find,
        which has no other visible home while the box is open.
        """
        query = self.query_text.strip()
        shown = len(self.rows())
        total = self._row_total()
        if query:
            if shown == 0:
                text = f'no setting matches "{query}" - esc clears'
            else:
                text = f'find "{query}" - {shown} of {total} settings - esc clears'
        elif self.category == "all":
            text = f"all settings - {total} rows in {len(CATEGORIES) - 1} groups"
        else:
            text = f"{self.category_label()}: {shown} settings"
        if self.store.dirty:
            text += " - unsaved changes"
        return text

    def _row_total(self) -> int:
        total = 0
        for panel in self.panels:
            try:
                total += len(list(panel.query(KvRow)))
            except Exception:  # noqa: BLE001 - not mounted yet
                continue
        return total

    def _sync_filter_line(self) -> None:
        try:
            line = self.query_one("#settings-filter", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        text = self.filter_line_text()
        line.update(text)
        line.display = bool(text)

    def _scroll_to_top(self) -> None:
        body = self.body_scroller()
        try:
            if body is not None:
                body.scroll_home(animate=False)
            else:
                self.scroll_home(animate=False)
        except Exception:  # noqa: BLE001 - before the first layout
            pass

    # --- scroll ---------------------------------------------------------
    def body_scroller(self) -> Vertical | None:
        """The one scroll context: the section stack, not the whole page.

        The head and the scroll line stay put; only the rows move.  That is
        what lets the page say how many rows are left at any size.
        """
        try:
            return self.query_one(".settings-body", Vertical)
        except Exception:  # noqa: BLE001 - not mounted yet
            return None

    def scroll_hint(self) -> str:
        """'3 rows below - w/s moves' while the rows do not all fit."""
        body = self.body_scroller()
        if body is None:
            return ""
        try:
            top = int(body.scroll_offset.y)
            height = int(body.size.height)
            total = int(body.virtual_size.height)
        except Exception:  # noqa: BLE001 - before the first layout
            return ""
        below = max(0, total - top - height)
        above = max(0, top)
        if below <= 0 and above <= 0:
            return ""
        parts = []
        if above:
            parts.append(f"{above} row{'s' if above != 1 else ''} above")
        if below:
            parts.append(f"{below} row{'s' if below != 1 else ''} below")
        return ", ".join(parts) + " - PgUp/PgDn"

    def _record(self, result: ActionResult) -> ActionResult:
        """Keep the sentence, repaint and put it on the one status line."""
        self.last_message = result.message
        try:
            self.reload()
        except Exception:  # noqa: BLE001 - an unmounted page has nothing to paint
            pass
        self._announce(result)
        return result

    # --- rows -----------------------------------------------------------
    def rows(self) -> list[KvRow]:
        out: list[KvRow] = []
        for panel in self.panels:
            try:
                if not panel.display:
                    continue
                out.extend(row for row in panel.query(KvRow) if row.display)
            except Exception:  # noqa: BLE001 - before the first mount
                continue
        return out

    def _ensure_selection(self) -> None:
        """A mounted settings page always has a row under the cursor."""
        if self.selected_row and self.row_visible(self.selected_row):
            return
        visible = self.rows()
        if visible:
            self.select_row(visible[0])
        else:
            self.selected_row = ""

    @staticmethod
    def row_id(row: KvRow) -> str:
        return str(getattr(row, "_value_id", "") or "")

    def select_row(self, row: KvRow) -> bool:
        row.select()
        self.selected_row = self.row_id(row)
        try:
            self.scroll_to_widget(row, animate=False)
        except Exception:  # noqa: BLE001 - before the first frame
            pass
        try:
            setter = getattr(self.app, "set_selection_hint", None)
        except Exception:  # noqa: BLE001 - a page built without an app
            setter = None
        if callable(setter):
            try:
                setter(self.selection_hint())
            except Exception:  # noqa: BLE001 - a hint never stops a move
                pass
        return True

    def activate_row(self, row_id: str) -> ActionResult | None:
        """Do what one row promises: its editor, picker, toggle or action."""
        if row_id.startswith("settings-cpu"):
            if row_id == "settings-cpu-mode":
                return self.cpu_mode()
            self.action_cpu_picker()
            return None
        if row_id.startswith("settings-path-"):
            self.action_edit_paths(row_id[len("settings-path-") :])
            return None
        if row_id == "settings-lab-paths":
            self.action_edit_paths("lab_home")
            return None
        if row_id == "settings-lab-tick":
            return self.action_tick()
        if row_id == "settings-lab-theme":
            self.action_theme_picker()
            return None
        if row_id == "settings-lab-command":
            self.action_hyperlab()
            return None
        if row_id == "settings-lab-logs":
            return self.toggle_run_logs()
        if row_id == "settings-lab-server-log":
            return self.toggle_server_log()
        if row_id == "settings-lab-engine-log":
            return self.toggle_engine_log()
        if row_id == "settings-lab-boot":
            return self.toggle_boot_animation()
        if row_id == "settings-lab-keep":
            return self.toggle_keep_running()
        if row_id == "settings-lab-defaults":
            self.action_restore_defaults()
            return None
        if row_id == "settings-update-check":
            self.action_check_update()
            return None
        if row_id == "settings-update-download":
            self.action_download_update()
            return None
        if row_id == "settings-update-pull":
            return self.pull_repo()
        if row_id.startswith("settings-update-engine-"):
            suffix = row_id[len("settings-update-engine-") :]
            entry_id = next(
                (str(entry.id) for entry in self._entries if _engine_widget_id(entry.id) == suffix),
                suffix,
            )
            return self.use_engine(entry_id)
        if row_id == "settings-reset-data":
            self.action_reset_lab()
            return None
        if row_id == "settings-migrate":
            self.action_migrate()
            return None
        return None

    def open_models(self) -> None:
        """Show the Models tab, where the folder list really lives."""
        opener = getattr(self.app, "action_show_page", None)
        if callable(opener):
            try:
                opener("models")
                return
            except Exception:  # noqa: BLE001 - a page without a shell
                pass
        self._announce(ActionResult(False, "the Models tab is not available"))

    def _announce(self, result: ActionResult) -> ActionResult:
        self.last_message = result.message
        try:
            show = getattr(self.app, "show_toast", None)
        except Exception:  # noqa: BLE001 - an unmounted page has no shell
            show = None
        if callable(show) and result.message:
            try:
                show(result.message, error=not result.ok)
            except Exception:  # noqa: BLE001 - a status line never fails an action
                pass
        return result

    def on_kv_row_selected(self, message: KvRow.Selected) -> None:
        self.selected_row = self.row_id(message.row)

    def on_kv_row_activated(self, message: KvRow.Activated) -> None:
        """A double click: act a frame later, never inside the click handler.

        A row's action may open a screen.  Opening it from the message that
        the click posted leaves the shell waiting on a screen change and the
        keys with nowhere to go; one frame later the row is stable.
        """
        self.selected_row = self.row_id(message.row)
        row_id = self.selected_row
        try:
            self.call_after_refresh(self.activate_row, row_id)
        except Exception:  # noqa: BLE001 - an unmounted page has no frame
            self.activate_row(row_id)

    def on_category_chip_chosen(self, message) -> None:  # noqa: ANN001 - strip message
        self.set_category(message.key)

    # --- cursor hooks (K03) ---------------------------------------------
    def move_cursor(self, delta: int) -> bool:
        rows = self.rows()
        if not rows:
            return self._scroll(int(delta) * 3)
        ids = [self.row_id(row) for row in rows]
        try:
            index = ids.index(self.selected_row)
        except ValueError:
            index = 0 if int(delta) >= 0 else len(rows) - 1
        index = max(0, min(len(rows) - 1, index + int(delta)))
        return self.select_row(rows[index])

    def page_move(self, direction: int) -> bool:
        step = max(3, int(self.size.height or 24) - 4)
        return self._scroll(int(direction) * step)

    def at_first_row(self) -> bool:
        """True only when the cursor sits on the first row."""
        rows = self.rows()
        return bool(rows) and bool(self.selected_row) and self.row_id(rows[0]) == self.selected_row

    def cursor_home(self) -> bool:
        rows = self.rows()
        if rows:
            return self.select_row(rows[0])
        return self._scroll_home()

    def cursor_end(self) -> bool:
        rows = self.rows()
        if rows:
            return self.select_row(rows[-1])
        return self._scroll_end()

    def selection_hint(self) -> str:
        """Every setting row already shows its value and its note.

        The shell uses the one row for the scroll position, which is the fact
        this page cannot show in a row.
        """
        return ""

    def has_items(self) -> bool:
        """True when a setting row is under the cursor."""
        return bool(self.rows())

    def _scroll(self, delta: int) -> bool:
        body = self.body_scroller()
        try:
            if body is not None:
                body.scroll_relative(y=int(delta), animate=False)
            else:
                self.scroll_relative(y=int(delta), animate=False)
        except Exception:  # noqa: BLE001 - not mounted yet
            return False
        return True

    def _scroll_home(self) -> bool:
        body = self.body_scroller()
        try:
            if body is not None:
                body.scroll_home(animate=False)
            else:
                self.scroll_home(animate=False)
            return True
        except Exception:  # noqa: BLE001 - a page without scroll accepts the key
            return False

    def _scroll_end(self) -> bool:
        body = self.body_scroller()
        try:
            if body is not None:
                body.scroll_end(animate=False)
            else:
                self.scroll_end(animate=False)
            return True
        except Exception:  # noqa: BLE001
            return False

    def back(self) -> bool:
        """Esc first clears a find; the next Esc leaves the page."""
        if self.query_text:
            self.query_text = ""
            self.apply_filter()
            visible = self.rows()
            if visible:
                self.select_row(visible[0])
            self._announce(ActionResult(True, "find cleared"))
            self._sync_filter_line()
            self.call_after_refresh(self._sync_shell_hint)
            return True
        return False

    # --- paths ---------------------------------------------------------
    def _push_later(self, screen, callback) -> None:  # noqa: ANN001 - Textual screen
        """Open a screen one frame later, never inside a key or row handler."""
        try:
            self.call_after_refresh(self.app.push_screen, screen, callback)
        except Exception:  # noqa: BLE001 - an unmounted page has no frame
            self.app.push_screen(screen, callback)

    def action_edit_paths(self, key: str = "lab_home") -> None:
        self._push_later(
            PathsEditor(
                self.store.values,
                validate=self._path_problem_key,
                focus_key=key,
            ),
            self._pathyper_answer,
        )

    def _pathyper_answer(self, values: dict[str, str] | None) -> None:
        if values is None:
            return
        self.edit_paths(values)

    def action_save(self) -> None:
        """Ctrl+S: always says whether the file was written, in one sentence."""
        self._record(self.save())

    def _path_problem_key(self, values: dict[str, str]) -> tuple[str, str]:
        """Refuse a path that cannot be a folder or a file before anything moves."""
        folders = ("lab_home", "logs_dir", "run_dir", "backup_dir")
        files = ("models_file", "build_file", "engine_file")
        for key in ("lab_home",) + PATH_KEYS:
            if key not in values:
                continue
            raw = str(values.get(key, "") or "").strip().strip('"').strip()
            if not raw:
                return key, f"{key} cannot be empty"
            path = Path(raw).expanduser()
            if not path.is_absolute():
                return key, f"{key} must be a full path, not {raw}"
            if key in folders and path.exists() and not path.is_dir():
                return key, f"{key} is a file, not a folder: {raw}"
            if key in files and path.exists() and path.is_dir():
                return key, f"{key} is a folder, not a file: {raw}"
        return "", ""

    def _path_problem(self, values: dict[str, str]) -> str:
        return self._path_problem_key(values)[1]

    def edit_paths(self, values: dict[str, str]) -> ActionResult:
        problem = self._path_problem(values)
        if problem:
            return self._announce(ActionResult(False, problem))
        reason = self.store.set_many(values)
        if reason:
            return self._announce(ActionResult(False, reason))
        result = self.save()
        if not result.ok:
            return result
        return self._record(
            ActionResult(
                True,
                "paths saved; existing folders, models and run files stay where they are; "
                "restart the server to use the new paths",
            )
        )

    def save(self) -> ActionResult:
        """Write the file and answer; the caller repaints once.

        This used to reload through ``_record`` and then the caller reloaded
        again for its own sentence: two repaints and two disk reads per key.
        """
        reason = self.store.save()
        if reason == "no change to save":
            return self._announce(
                ActionResult(True, f"nothing to save; {self.store.config_file.name} is current")
            )
        if reason:
            return self._announce(ActionResult(False, f"settings not saved: {reason}"))
        lab = self.store.paths()
        self.updater.lab = lab
        try:
            feed = getattr(self.app, "apply_lab_paths", None)
        except Exception:  # noqa: BLE001 - an unmounted page has no shell
            feed = None
        if callable(feed):
            try:
                feed(lab)
            except Exception:  # noqa: BLE001 - a page that cannot reload yet
                pass
        # The service is a live object that may not answer (or may be a
        # stand-in without this method).  A save never fails the key path for
        # that: the file is written, and the sentence says what stayed behind.
        try:
            applied = bool(get_service().update_paths(lab))
        except Exception:  # noqa: BLE001 - a service that cannot follow the save
            applied = False
        message = f"settings saved to {self.store.config_file.name}"
        if not applied:
            message += "; the running server keeps the old paths until it stops"
        return self._announce(ActionResult(True, message))

    # --- engine --------------------------------------------------------
    def action_probe_engine(self) -> None:
        """Ask the engine its version off the key path (no subprocess here)."""
        if self._probe_busy:
            self._announce(ActionResult(True, "the probe is already running"))
            return
        self._probe_busy = True
        self._announce(ActionResult(True, "probing the engine..."))
        try:
            self.run_worker(
                self._probe_off_thread,
                thread=True,
                exclusive=True,
                group="probe",
                name="engine-probe",
            )
        except Exception:  # noqa: BLE001 - a worker needs a running app
            self._probe_busy = False
            self.probe()

    def _probe_off_thread(self) -> None:
        try:
            probe = self.updater.probe(self.updater.lab.engine_file)
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            probe = None
            reason = str(exc)
        else:
            reason = ""
        try:
            self.app.call_from_thread(self._probe_done, probe, reason)
        except Exception:  # noqa: BLE001 - the app may be closing
            self._probe_busy = False

    def _probe_done(self, probe, reason: str = "") -> None:
        self._probe_busy = False
        if probe is None:
            self._announce(ActionResult(False, reason or "the probe failed"))
            return
        if not probe.ok:
            self._record(ActionResult(False, probe.reason or "the probe failed"))
            return
        self._record(ActionResult(True, probe.label or probe.version or "engine answered"))

    def probe(self) -> ActionResult:
        probe = self.updater.probe(self.updater.lab.engine_file)
        try:
            self.reload()
        except Exception:  # noqa: BLE001 - an unmounted page has nothing to paint
            pass
        if not probe.ok:
            return self._announce(ActionResult(False, probe.reason or "the probe failed"))
        return self._announce(ActionResult(True, probe.label or probe.version or "engine answered"))

    def action_update_engine(self) -> None:
        self._push_later(SourcePrompt(), self._source_answer)

    def _source_answer(self, value: str | None) -> None:
        if value:
            self.update_from(value)

    def update_from(self, path: str) -> ActionResult:
        result = self.updater.update(path)
        return self._engine_result(result)

    @staticmethod
    def _service_model() -> tuple[str, int | None]:
        try:
            snapshot = get_service().snapshot()
        except Exception:  # noqa: BLE001 - no service means no model to name
            return "", None
        return str(snapshot.model or ""), snapshot.pid

    def _running_refusal(self, verb: str) -> str:
        """One sentence naming the running model and pid, or an empty string."""
        try:
            running = bool(self.running_check())
        except Exception:  # noqa: BLE001 - a dead service is not a running model
            running = False
        if not running:
            return ""
        try:
            name, pid = self.running_model()
        except Exception:  # noqa: BLE001 - the model name is a convenience
            name, pid = "", None
        who = str(name or "a model")
        where = f" (pid {pid})" if pid else ""
        return f"{who} is running{where}; stop it before you {verb} an engine."

    def action_versions(self) -> None:
        """V: the engine list, the same screen the Build tab opens."""
        hook = getattr(self.app, "open_engine_versions", None)
        if callable(hook) and hook():
            return
        self._announce(ActionResult(False, "the engine list is not available"))

    def action_source_build(self) -> None:
        """F: build from a source folder, the Build tab's own question."""
        hook = getattr(self.app, "source_build_from_settings", None)
        if callable(hook) and hook():
            return
        self._announce(ActionResult(False, "the build question is not available"))

    def action_restore_engine(self) -> None:
        """Ask before the newest backup replaces the engine."""
        entries = self.backups()
        if not entries:
            self._announce(ActionResult(False, "there is no engine backup to restore"))
            return
        newest = entries[0]
        self._push_later(
            Dialog(
                f"Restore {newest.name}?",
                "It replaces the engine file with this backup. The present engine is not "
                "saved again, so choose a backup you trust. A model must be stopped first.",
                confirm="Restore",
                cancel="Keep",
            ),
            self._restore_answer,
        )

    def _restore_answer(self, answer: bool | None) -> None:
        if answer:
            self.restore(1)

    def action_restore_index(self, index: int) -> None:
        self.restore(index)

    def restore(self, index: int = 1) -> ActionResult:
        refusal = self._running_refusal("restore")
        if refusal:
            return self._record(ActionResult(False, refusal))
        return self._engine_result(self.updater.restore(index))

    def _engine_result(self, result: UpdateResult) -> ActionResult:
        return self._record(ActionResult(result.ok, result.message, data=result))

    def backups(self):
        return self.updater.backups()

    # --- update and rollback -------------------------------------------
    def kept_store(self) -> update.EngineStore:
        """The kept-engine store: the lab home, or the one a test injected."""
        if self._engine_store is not None:
            return self._engine_store
        return update.EngineStore(self.store.paths().lab_home)

    def kept_engines(self) -> list:
        """Every kept engine, newest first; a missing root reads as empty."""
        try:
            return self.kept_store().entries()
        except Exception:  # noqa: BLE001 - an unreadable list is an empty list
            return []

    def running_version(self) -> str:
        """The version of the engine the lab would launch, from its own data."""
        if self._running_version is not None:
            try:
                return str(self._running_version() or "")
            except Exception:  # noqa: BLE001 - a missing version is not a crash
                return ""
        try:
            return str(catalog.load_build(self.store.paths()).version or "")
        except Exception:  # noqa: BLE001 - a missing version is not a crash
            return ""

    def _app_running(self) -> bool:
        try:
            return bool(self.app is not None and self.app.is_running)
        except Exception:  # noqa: BLE001 - a page with no app asks no worker
            return False

    def _work_off_thread(self, name: str, work, done) -> bool:  # noqa: ANN001
        """Run one blocking call in a worker; False when no app can host it."""
        if not self._app_running():
            return False

        def run() -> None:
            try:
                value = work()
            except Exception as exc:  # noqa: BLE001 - the done callback names it
                value = exc
            try:
                self.app.call_from_thread(done, value)
            except Exception:  # noqa: BLE001 - the app may be closing
                pass

        try:
            self.run_worker(run, thread=True, exclusive=True, group=name, name=name)
        except Exception:  # noqa: BLE001 - a worker needs a running app
            return False
        return True

    def action_check_update(self) -> None:
        """The button: one release check, and nothing else."""
        self.check_update()

    def check_update(self) -> ActionResult | None:
        """Compare the newest release with the running version, once."""
        if self._update_busy:
            return self._announce(
                ActionResult(True, "the update check is already running")
            )
        self._update_busy = True
        self._announce(ActionResult(True, "checking the public releases..."))
        if not self._work_off_thread("update-check", self._run_check, self._check_done):
            self._check_done(self._run_check())
        return None

    def _run_check(self) -> release_check.CheckResult:
        try:
            return release_check.check(self.running_version(), self.update_fetch)
        except Exception as exc:  # noqa: BLE001 - one sentence, never a traceback
            return release_check.CheckResult(
                "unavailable", None, "", f"update check unavailable: {exc}"
            )

    def _check_done(self, result) -> None:  # noqa: ANN001 - a CheckResult
        self._update_busy = False
        self.finish_check(result)

    def finish_check(self, result) -> ActionResult:  # noqa: ANN001 - a CheckResult
        """Keep the answer and print its one line; newer also names the next step."""
        self._last_check = result
        message = str(result.message or "")
        if result.state == "newer":
            message += "; press update engine to choose source + rebuild or source + ready engine"
        return self._record(
            ActionResult(result.state != "unavailable", message, data=result)
        )

    def action_download_update(self) -> None:
        """Ask how to update: source + rebuild, or source + a ready engine."""
        self._open_update_choice()

    def update_choices(self) -> list[tuple[str, object]]:
        """The two named ways plus Cancel, in the order the dialog shows them."""
        return [
            ("source + rebuild (about 1-2 min)", "source"),
            ("source + ready engine (no build)", "bundle"),
            ("Cancel", None),
        ]

    def _open_update_choice(self) -> None:
        """The two named ways, with source + rebuild focused by default.

        A is first and focused because it needs no signed bundle and works
        today.  B is the release bundle this PC takes, installed without a
        build.  Cancel changes nothing.
        """
        screen = UpdateChoiceDialog(
            "Update the engine",
            "source + rebuild (about 1-2 min): pull the source in place, keep "
            "every preference, then an incremental build. "
            "source + ready engine (no build): fetch the release bundle for "
            "this PC and install its engine; nothing is compiled.",
            cancel="Cancel",
            choices=self.update_choices(),
        )
        self._push_later(screen, self._update_choice_answer)

    def _update_choice_answer(self, choice) -> None:  # noqa: ANN001 - a choice value
        if choice == "source":
            self.pull_repo()
            return
        if choice == "bundle":
            self.update_with_bundle()
            return
        self._record(ActionResult(True, "update cancelled; nothing was changed"))

    def _host(self):
        """This PC, from the injected probe or the real one."""
        if self.host_probe is not None:
            try:
                return self.host_probe()
            except Exception:  # noqa: BLE001 - a probe never stops an action
                return plan.Host()
        try:
            return plan.detect_host()
        except Exception:  # noqa: BLE001 - a probe never stops an action
            return plan.Host()

    def bundle_verdict(self):
        """The bundle family this PC takes, from the same resolver as a build."""
        host = self._host()
        return bundle.verdict(host.gpu_cc, plan._host_os(host))

    def update_with_bundle(self) -> ActionResult | None:
        """Choice B: fetch this PC's release bundle, install its engine, no build."""
        row = self.bundle_verdict()
        if not row.ok:
            return self._record(ActionResult(False, row.sentence))
        release = getattr(self._last_check, "release", None)
        if release is None or getattr(self._last_check, "state", "") != "newer":
            return self._record(
                ActionResult(
                    False,
                    f"this PC takes the {row.bundle} bundle; press check for "
                    "update first to fetch it",
                )
            )
        expected = "cu" + row.family
        if release.lane and release.lane != expected:
            return self._record(
                ActionResult(
                    False,
                    f"the release names {release.lane} but this PC takes the "
                    f"{row.bundle} bundle; nothing was downloaded",
                )
            )
        self._pending_bundle = row
        return self.download_update()

    def _install_bundle(self, archive: Path, row) -> ActionResult:  # noqa: ANN001
        """Unpack the ready engine from the bundle and install it; never build."""
        lab = self.store.paths()
        plan_row = zip_update.inspect(archive)
        if not plan_row.ok:
            return self._record(ActionResult(False, plan_row.reason))
        if plan_row.kind != "engine":
            return self._record(
                ActionResult(
                    False,
                    "the bundle holds source but no ready engine; use source + "
                    "rebuild",
                )
            )
        target, reason = zip_update.extract_engine(lab, archive, plan_row)
        if target is None:
            return self._record(ActionResult(False, reason))
        ok, message, _backup = engines.install_engine(lab, target)
        if ok:
            host = self._host()
            note = bundle.install_note(
                host.gpu_cc, plan._host_os(host), target.name
            )
            if note:
                message = f"{message}; {note}"
        return self._record(ActionResult(ok, message))

    def download_update(self) -> ActionResult | None:
        release = getattr(self._last_check, "release", None)
        if release is None:
            return self._announce(
                ActionResult(False, "press check for update first; there is no release to download")
            )
        if self._download_busy:
            return self._announce(
                ActionResult(True, "the download is already running")
            )
        self._download_busy = True
        self._announce(ActionResult(True, f"downloading {release.asset_name}..."))
        target = Path(self.store.paths().lab_home) / "updates"
        if not self._work_off_thread(
            "update-download",
            lambda: self._fetch_release(release, target),
            self._download_done,
        ):
            return self._download_done(self._fetch_release(release, target))
        return None

    def _fetch_release(self, release, target):  # noqa: ANN001 - a CheckResult release
        try:
            return release_check.download(release, target, self.update_fetch_bytes)
        except release_check.ReleaseError as exc:
            return exc
        except Exception as exc:  # noqa: BLE001 - one sentence, never a traceback
            return release_check.ReleaseError(f"the download failed: {exc}")

    def _download_done(self, value) -> ActionResult:  # noqa: ANN001
        self._download_busy = False
        if isinstance(value, Exception):
            return self._record(ActionResult(False, str(value)))
        saved = Path(value)
        pending = self._pending_bundle
        self._pending_bundle = None
        if pending is not None:
            return self._install_bundle(saved, pending)
        return self._record(
            ActionResult(
                True,
                f"downloaded {saved.name} to {saved.parent}; press update on the "
                "Build tab to install or import it",
            )
        )

    def action_use_engine(self, entry_id: str) -> ActionResult:
        return self.use_engine(entry_id)

    def use_engine(self, entry_id: str) -> ActionResult:
        """Point the lab at one kept engine and show the list again."""
        try:
            entry = self.kept_store().use(entry_id)
        except update.UpdateError as exc:
            return self._record(ActionResult(False, str(exc)))
        except Exception as exc:  # noqa: BLE001 - one sentence, never a traceback
            return self._record(
                ActionResult(False, f"the engine was not changed: {exc}")
            )
        return self._record(
            ActionResult(
                True,
                f"the lab will launch {entry.version} {entry.lane}; "
                "restart the server to use it",
            )
        )

    def action_pull_rebuild(self) -> ActionResult:
        return self.pull_repo()

    def pull_repo(self) -> ActionResult:
        """Fast-forward this clone, or say exactly why it cannot be pulled."""
        root = Path(self.store.paths().dev_root)
        state = repo_update.inspect_repo(root, self.repo_runner)
        if not state.is_repo:
            return self._record(ActionResult(False, state.reason))
        behind = (
            "upstream unknown" if state.behind is None else f"{state.behind} behind"
        )
        summary = (
            f"{state.branch or 'no branch'}, {behind}, "
            f"{'dirty' if state.dirty else 'clean'}"
        )
        try:
            result = repo_update.pull(root, self.repo_runner)
        except repo_update.RepoError as exc:
            return self._record(ActionResult(False, f"{summary}; {exc}"))
        except Exception as exc:  # noqa: BLE001 - one sentence, never a traceback
            return self._record(ActionResult(False, f"{summary}; the pull failed: {exc}"))
        rebuilt = self.start_build()
        tail = (
            "the incremental rebuild is running on the Build tab"
            if rebuilt
            else "open the Build tab and press Enter to rebuild the engine"
        )
        return self._record(
            ActionResult(True, f"{summary}; {result.message()}; {tail}")
        )

    def build_action_hook(self):
        """The Build tab's own build entry, so the lab has one build path."""
        action = self.build_action
        if action is None:
            try:
                page = self.app.query_one("#page-engine")
            except Exception:  # noqa: BLE001 - no shell, no Build page
                return None
            action = getattr(page, "action_build", None)
        return action if callable(action) else None

    def start_build(self) -> bool:
        """Chain a successful update into the one build path; True when it ran."""
        action = self.build_action_hook()
        if action is None:
            return False
        try:
            action()
        except Exception:  # noqa: BLE001 - a build that cannot start is reported
            return False
        return True

    # --- behaviour keys --------------------------------------------------
    def action_tick(self) -> ActionResult:
        return self.cycle_tick()

    def action_tick_up(self) -> ActionResult:
        return self.step_tick(1)

    def action_tick_down(self) -> ActionResult:
        return self.step_tick(-1)

    def step_tick(self, delta: int) -> ActionResult:
        current = self.store.values.tick
        nxt = max(1, min(5, current + int(delta)))
        return self.set_tick(nxt)

    def cycle_tick(self) -> ActionResult:
        current = self.store.values.tick
        nxt = 1 if current >= 5 else clamp_tick(current + 1)
        return self.set_tick(nxt)

    def set_tick(self, nxt: int) -> ActionResult:
        nxt = clamp_tick(nxt)
        self.store.set_tick(nxt)
        result = self.save()
        self._refresh_timer(nxt)
        if not result.ok:
            return result
        return self._record(ActionResult(True, f"refresh every {nxt} s"))

    def _refresh_timer(self, seconds: int) -> None:
        hook = getattr(self.app, "apply_refresh_tick", None)
        if callable(hook):
            hook(seconds)

    def action_run_logs(self) -> ActionResult:
        return self.toggle_run_logs()

    def action_toggle_run_logs(self) -> ActionResult:
        """Space and L share one toggle, so the row and the key agree."""
        return self.toggle_run_logs()

    def action_toggle_selected(self) -> ActionResult | None:
        """Space ticks the selected toggle row; never a different setting."""
        row_id = self.selected_row
        if row_id == "settings-lab-logs":
            return self.toggle_run_logs()
        if row_id == "settings-lab-server-log":
            return self.toggle_server_log()
        if row_id == "settings-lab-engine-log":
            return self.toggle_engine_log()
        if row_id == "settings-lab-boot":
            return self.toggle_boot_animation()
        if row_id == "settings-lab-keep":
            return self.toggle_keep_running()
        row = next((item for item in self.rows() if self.row_id(item) == row_id), None)
        if row is not None and row.kind in ("action", "choice", "danger"):
            return self.activate_row(row_id)
        self._announce(
            ActionResult(True, "space changes a toggle row; enter changes this one")
        )
        return None

    def toggle_run_logs(self) -> ActionResult:
        on = not self.store.values.run_logs
        self.store.set_run_logs(on)
        result = self.save()
        self._apply_run_logs(on)
        if not result.ok:
            return result
        state = "on: each run is kept under the log folder" if on else "off: no log file is kept"
        return self._record(ActionResult(True, f"run logs {state}"))

    def toggle_server_log(self) -> ActionResult:
        on = not self.store.values.server_log
        self.store.set_server_log(on)
        result = self.save()
        if not result.ok:
            return result
        state = (
            "on: the server writes logs/<run>.log under the lab home"
            if on
            else "off: no server log file is kept"
        )
        return self._record(ActionResult(True, f"server log {state}"))

    def toggle_engine_log(self) -> ActionResult:
        on = not self.store.values.engine_log
        self.store.set_engine_log(on)
        result = self.save()
        if not result.ok:
            return result
        state = (
            "on: the engine writes logs/<run>.engine.log under the lab home "
            "and the server writes its log too"
            if on
            else "off: no engine log file is kept"
        )
        return self._record(ActionResult(True, f"engine log {state}"))

    def action_boot_anim(self) -> ActionResult:
        return self.toggle_boot_animation()

    def toggle_boot_animation(self) -> ActionResult:
        """Enter on the boot row: the setting is saved for the next start."""
        on = not self.store.values.boot_anim
        self.store.set_boot_anim(on)
        result = self.save()
        if not result.ok:
            return result
        state = "on: the boot card runs at start" if on else "off: the lab opens at Build"
        return self._record(ActionResult(True, f"boot animation {state}"))

    def toggle_keep_running(self) -> ActionResult:
        """Enter on the keep-row: opt in to leaving the engine running."""
        on = not self.store.values.keep_running
        self.store.set_keep_running(on)
        result = self.save()
        if not result.ok:
            return result
        if hasattr(self.app, "keep_running"):
            self.app.keep_running = self.store.values.keep_running
        state = (
            "on: closing the lab leaves the engine running"
            if on
            else "off: closing the lab unloads the model and stops the server"
        )
        return self._record(ActionResult(True, f"keep running {state}"))

    # --- theme ----------------------------------------------------------
    def action_theme(self) -> ActionResult:
        """Y: the next preset, saved, so a restart shows the same one."""
        current = str(getattr(self.app, "theme", palette.DEFAULT_THEME))
        return self.set_theme(palette.next_theme(current))

    def action_theme_picker(self) -> None:
        """Enter on the theme row: the four presets, previewed live."""
        from .panels.lab.picker import ThemePicker

        current = str(getattr(self.app, "theme", palette.DEFAULT_THEME))
        self._push_later(ThemePicker(current), self._theme_answer)

    def _theme_answer(self, name: str | None) -> None:
        if not name:
            # The picker put the previous theme back and answered None.
            return
        self.set_theme(name)

    def set_theme(self, name: str) -> ActionResult:
        chosen = name if name in palette.THEME_ORDER else palette.DEFAULT_THEME
        self.store.set_theme(chosen)
        result = self.save()
        hook = getattr(self.app, "apply_theme", None)
        if callable(hook):
            try:
                hook(chosen, save=False)
            except Exception:  # noqa: BLE001 - a theme never fails an action
                pass
        if not result.ok:
            return result
        return self._record(
            ActionResult(True, f"theme {chosen} ({palette.ACCENT_NAMES.get(chosen, '')})")
        )

    # --- rows and keys --------------------------------------------------
    def action_enter(self) -> None:
        """The page has two levels, like every other page.

        At the tab row the shell has already put the cursor on the first row,
        so the row is focused and this binding receives Enter.  That first
        Enter only opens the page: without it, one key would jump straight
        into a row (the paths editor) from the tab row.  The next Enter
        changes the selected row.
        """
        if str(getattr(self.app, "current_page", "")) != "settings":
            return
        level = str(getattr(self.app, "focus_level", "page"))
        if level != "page":
            self.open_page()
            return
        if not self.selected_row:
            # Enter acts on a row and nothing else; an empty selection is a
            # hint, not a shortcut into the CPU picker (V-SET-03).
            self._announce(
                ActionResult(True, "no row is selected; move with w/s, then press Enter")
            )
            return
        if not self.row_visible(self.selected_row):
            visible = self.rows()
            if visible:
                self.selected_row = self.row_id(visible[0])
        self.activate_row(self.selected_row)

    def open_page(self) -> ActionResult:
        """Engage the page at the shell's page level; no row action runs."""
        self._announce(
            ActionResult(
                True,
                "settings open; w/s moves rows, enter changes the selected one, "
                "j/k changes group, / finds",
            )
        )
        setter = getattr(self.app, "set_level", None)
        if callable(setter):
            try:
                setter("page")
            except Exception:  # noqa: BLE001 - a page built without a shell
                pass
        if not self.selected_row:
            self.cursor_home()
        return ActionResult(True, self.last_message)

    def _apply_run_logs(self, on: bool) -> None:
        hook = getattr(self.app, "set_run_logs", None)
        if callable(hook):
            hook(on)

    def shim(self) -> ops.ShimState:
        return ops.shim_state(self.shim_bin, self.path_value)

    def action_hyperlab(self) -> None:
        if self.shim().installed:
            self._push_later(
                Dialog(
                    "Remove the hyperlab command?",
                    "It deletes the shim only. The lab folder and PATH stay as they were.",
                    confirm="Remove",
                    cancel="Keep",
                ),
                self._remove_shim_answer,
            )
            return
        self.install_hyperlab()

    def _remove_shim_answer(self, answer: bool | None) -> None:
        if answer:
            self.remove_hyperlab()

    def install_hyperlab(self) -> ActionResult:
        ok, message = ops.install_shim(self.launcher, self.shim_bin, self.path_value)
        return self._record(ActionResult(ok, message))

    def remove_hyperlab(self) -> ActionResult:
        ok, message = ops.remove_shim(self.shim_bin, self.path_value)
        return self._record(ActionResult(ok, message))

    # --- migrate -------------------------------------------------------
    def action_migrate(self) -> None:
        """Ask for an old lab folder; the import names every current file it replaces."""
        self._push_later(SourcePrompt(), self._migrate_answer)

    def _migrate_answer(self, value: str | None) -> None:
        if value:
            self.migrate_old(value)

    def migrate_old(self, path: str, confirm: bool = False) -> ActionResult:
        """Import an older lab's stores into the current lab paths."""
        lab = self.store.paths()
        old = lab_migrate.find_old_lab(path)
        if old is None:
            return self._record(
                ActionResult(
                    False,
                    f"nothing to migrate in {path}: no "
                    f"{lab_migrate.scanned_names()} found",
                )
            )
        plan = lab_migrate.plan_migration(old, lab)
        if not plan["copy"] and not plan["skip"]:
            return self._record(
                ActionResult(
                    False,
                    f"nothing to migrate in {old}: no "
                    f"{lab_migrate.scanned_names()} found",
                )
            )
        if not confirm:
            self._push_later(
                Dialog(
                    "Import an old lab?",
                    lab_migrate.summary(plan),
                    confirm="Import",
                    cancel="Keep",
                ),
                lambda answer: self.migrate_old(path, confirm=True) if answer else None,
            )
            return ActionResult(
                True,
                f"ready to import from {old}; confirm the list",
                data=plan,
            )
        ok, message = lab_migrate.apply_migration(plan, confirm=True)
        self.reload()
        return self._record(ActionResult(ok, message, data=plan))

    # --- reset ---------------------------------------------------------
    def reset_text(self) -> str:
        lab = self.store.paths()
        return (
            f"Reset the lab data? It copies {lab.runtime_models_file}, {lab.run_dir} and "
            f"{lab.logs_dir} to backup/reset-<stamp>/ first, then clears them. "
            "It does not delete model files or launchers. The engine, the build tree "
            "and settings stay."
        )

    def action_reset_lab(self) -> None:
        self._push_later(
            Dialog(
                "Reset lab data?",
                self.reset_text() + " Type reset to confirm.",
                confirm="Reset",
                cancel="Keep",
                word="reset",
            ),
            self._reset_answer,
        )

    def _reset_answer(self, answer: bool | None) -> None:
        if answer:
            self.reset_now()

    def reset_now(self, running: bool | None = None) -> ActionResult:
        if running is None:
            try:
                running = bool(self.running_check())
            except Exception:  # noqa: BLE001 - a dead service is not a running model
                running = False
        result = ops.reset_lab_data(self.store.paths(), running=running)
        self.reload()
        return self._record(ActionResult(result.ok, result.message, data=result))

    # --- restore defaults ----------------------------------------------
    def defaults_text(self) -> str:
        return (
            "Restore the shipped defaults? The lab copies settings.json and "
            "build.json to backup/defaults-<stamp>/ first, then resets the lab "
            "settings, the build choices and the theme. It does not delete model "
            "files or launchers; models, logs and engine backups stay. The lab "
            "stays open."
        )

    def action_restore_defaults(self) -> None:
        self._push_later(
            Dialog(
                "Restore the shipped defaults?",
                self.defaults_text(),
                confirm="Restore defaults",
                cancel="Keep",
            ),
            self._defaults_answer,
        )

    def _defaults_answer(self, answer: bool | None) -> None:
        if answer:
            self.restore_defaults()

    def restore_defaults(self) -> ActionResult:
        """Back up the settings files, then reset settings, build and theme."""
        lab = self.store.paths()
        backup = ops.backup_settings(lab)
        if not backup.ok:
            return self._announce(ActionResult(False, backup.message))
        self.store.restore_defaults()
        reason = self.store.save()
        if reason:
            return self._announce(ActionResult(False, reason))
        build_error = self._reset_build_settings(lab)
        self._apply_theme(palette.DEFAULT_THEME)
        self._apply_lab_paths(self.store.paths())
        message = "defaults restored; models, logs and engine backups stay"
        if backup.backup is not None:
            message += f"; the old files are in {backup.backup}"
        if build_error:
            return self._announce(ActionResult(False, build_error))
        return self._record(ActionResult(True, message))

    def _reset_build_settings(self, lab: catalog.LabPaths) -> str:
        """Delete the saved build choices, then write the detected defaults."""
        path = Path(lab.build_file)
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            return f"the build settings were not reset: {exc.strerror or exc}"
        cores = self.cpu_panel.topology.core_count
        saved = build_config.save(lab, build_config.defaults(cores))
        message = str(getattr(saved, "message", "") or "")
        return message

    def _apply_theme(self, name: str) -> None:
        try:
            hook = getattr(self.app, "apply_theme", None)
        except Exception:  # noqa: BLE001 - an unmounted page has no shell
            hook = None
        if callable(hook):
            try:
                hook(name, save=False)
            except Exception:  # noqa: BLE001 - a theme never fails an action
                pass

    def _apply_lab_paths(self, lab: catalog.LabPaths) -> None:
        try:
            hook = getattr(self.app, "apply_lab_paths", None)
        except Exception:  # noqa: BLE001 - an unmounted page has no shell
            hook = None
        if callable(hook):
            try:
                hook(lab)
            except Exception:  # noqa: BLE001 - a page that cannot reload yet
                pass

    # --- CPU -----------------------------------------------------------
    def action_cpu_mode(self) -> None:
        self.cpu_mode()

    def cpu_mode(self) -> ActionResult:
        mode = self.cpu_panel.cycle_mode()
        result = self.save()
        if not result.ok:
            return result
        return self._record(ActionResult(True, f"CPU mode {mode}"))

    def action_cpu_picker(self) -> None:
        try:
            self.call_after_refresh(self.cpu_panel.open_picker, self.app, self.set_cpu)
        except Exception:  # noqa: BLE001 - an unmounted page has no frame
            self.cpu_panel.open_picker(self.app, on_save=self.set_cpu)

    def set_cpu(self, mode: str, cores, threads) -> ActionResult:  # noqa: ANN001
        self.cpu_panel.save_selection(mode, cores, threads)
        result = self.save()
        if not result.ok:
            return result
        selection = self.cpu_panel.selection()
        return self._record(ActionResult(True, f"CPU saved: {selection.flag_text}"))
