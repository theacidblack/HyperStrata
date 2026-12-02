"""Settings page: paths, engine, lab keys, model folders and the CPU choice."""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from hyperlab import catalog, keymap, platform
from hyperlab.actions import ActionResult
from hyperlab.components import Dialog
from hyperlab.pages.base import LabPage
from hyperlab.services import build_config, cpu_topology
from hyperlab.services.server import get_service
from hyperlab.tokens import palette
from .editor import PathsEditor, SourcePrompt
from .install import EngineUpdater, UpdateResult
from .panels.cpu.panel import CpuPanel
from .panels.engine.panel import EnginePanel
from .panels.lab import ops
from .panels.lab.panel import LabPanel
from .panels.models.panel import ModelsPanel
from .report import KvRow
from .store import PATH_KEYS, SettingsStore, clamp_tick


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
    SettingsPage .section-note {
        height: 1;
        margin-top: $space-1;
        color: $on-surface-variant;
        text-style: bold;
    }
    SettingsPage .note {
        height: auto;
        color: $on-surface-variant;
    }
    SettingsPage .scroll-line {
        height: 1;
        padding-left: $space-2;
        color: $on-surface-variant;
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
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.store = store or SettingsStore()
        self.running_check = is_running or (lambda: get_service().is_alive())
        self.running_model = running_model or self._service_model
        self.updater = EngineUpdater(self.store.paths(), is_running=self.running_check)
        self.engine_panel = EnginePanel(
            self.updater, default_engine=self.store.defaults().engine_file
        )
        self.lab_panel = LabPanel(self.store, path_value=path_value, bin_dir=shim_bin)
        self.models_panel = ModelsPanel(self.store)
        self.cpu_panel = CpuPanel(self.store, topology=topology or cpu_topology.read_topology())
        self.shim_bin = shim_bin
        self.path_value = path_value
        self.launcher = launcher or self._default_launcher()
        self.last_message = ""
        self.selected_row = ""
        self._probe_busy = False

    def _default_launcher(self) -> str:
        lab = self.store.paths()
        name = "newlab.bat" if platform.is_windows() else "newlab.sh"
        return str(Path(lab.dev_root) / "launcher" / "newlab" / name)

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Settings", classes="title")
            yield Static("", id="settings-note", classes="subtitle")
        with Vertical(classes="settings-body"):
            yield self.engine_panel
            yield self.lab_panel
            yield self.models_panel
            yield self.cpu_panel
        yield Static("", id="settings-scroll", classes="scroll-line")

    @property
    def status(self) -> str:
        """One legacy sentence for the shell status line, never the tab name."""
        try:
            folders = len(self.models_panel.folders())
        except Exception:  # noqa: BLE001 - a status read never fails the shell
            folders = 0
        sentence = (
            f"settings from {self.store.config_file.name}, "
            f"{folders} folder{'s' if folders != 1 else ''}"
        )
        return f"unsaved changes - {sentence}" if self.store.dirty else sentence

    def on_mount(self) -> None:
        # base.tcss gives every page one scroll context.  This page scrolls its
        # body instead, so the head and the "rows below" line stay put; an
        # inline style beats the shared sheet without touching it.
        self.styles.overflow_y = "hidden"
        self.styles.overflow_x = "hidden"
        self._repaint_scroll()

    def reload(self) -> None:
        super().reload()
        for panel in (
            self.engine_panel,
            self.lab_panel,
            self.models_panel,
            self.cpu_panel,
        ):
            try:
                panel.reload()
            except Exception:  # noqa: BLE001 - a panel that is not mounted yet
                continue
        try:
            self.query_one("#settings-note", Static).update(self.last_message)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass
        self._paint_scroll()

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
        return ", ".join(parts) + " - w/s moves"

    def _paint_scroll(self) -> None:
        try:
            widget = self.query_one("#settings-scroll", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        text = self.scroll_hint()
        widget.update(text)
        widget.display = bool(text)

    def _repaint_scroll(self) -> None:
        """Paint after the next layout, when the scroll sizes are settled."""
        try:
            self.call_after_refresh(self._paint_scroll)
        except Exception:  # noqa: BLE001 - an unmounted page has no frame
            self._paint_scroll()

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual resize event
        self._repaint_scroll()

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
        try:
            return list(self.query(KvRow))
        except Exception:  # noqa: BLE001 - before the first mount
            return []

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
        self._repaint_scroll()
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
        """Do what one row promises: its editor, picker or toggle."""
        if row_id.startswith("settings-cpu"):
            self.action_cpu_picker()
            return None
        if row_id.startswith("settings-engine-path") or row_id in (
            "settings-engine-built",
            "settings-engine-size",
        ):
            self.action_edit_paths()
            return None
        if row_id == "settings-engine-kept":
            self.action_versions()
            return None
        if row_id == "settings-lab-tick":
            return self.action_tick()
        if row_id == "settings-lab-theme":
            self.action_theme_picker()
            return None
        if row_id == "settings-lab-paths":
            self.action_edit_paths()
            return None
        if row_id == "settings-lab-command":
            self.action_hyperlab()
            return None
        if row_id == "settings-lab-logs":
            return self.toggle_run_logs()
        if row_id == "settings-lab-boot":
            return self.toggle_boot_animation()
        if row_id == "settings-lab-keep":
            return self.toggle_keep_running()
        if row_id == "settings-lab-defaults":
            self.action_restore_defaults()
            return None
        if row_id.startswith("settings-models"):
            self._announce(ActionResult(True, "model folders are edited on the Models tab"))
            return None
        self.action_cpu_picker()
        return None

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
        body = self.body_scroller()
        try:
            if body is not None:
                body.scroll_home(animate=False)
            else:
                self.scroll_home(animate=False)
            return True
        except Exception:  # noqa: BLE001 - a page without scroll accepts the key
            return False

    def cursor_end(self) -> bool:
        rows = self.rows()
        if rows:
            return self.select_row(rows[-1])
        body = self.body_scroller()
        try:
            if body is not None:
                body.scroll_end(animate=False)
            else:
                self.scroll_end(animate=False)
            return True
        except Exception:  # noqa: BLE001
            return False

    def selection_hint(self) -> str:
        """The setting row under the cursor, with its current value."""
        if not self.selected_row:
            return ""
        for row in self.rows():
            if self.row_id(row) != self.selected_row:
                continue
            label = str(getattr(row, "label", "") or "").strip()
            value = ""
            try:
                value = str(row.query_one(".value", Static).render().plain).strip()
            except Exception:  # noqa: BLE001 - a row without a value widget
                value = ""
            return f"{label}: {value}" if label and value else (label or value)
        return ""

    def _scroll(self, delta: int) -> bool:
        body = self.body_scroller()
        try:
            if body is not None:
                body.scroll_relative(y=int(delta), animate=False)
            else:
                self.scroll_relative(y=int(delta), animate=False)
        except Exception:  # noqa: BLE001 - not mounted yet
            return False
        self._repaint_scroll()
        return True

    # --- paths ---------------------------------------------------------
    def _push_later(self, screen, callback) -> None:  # noqa: ANN001 - Textual screen
        """Open a screen one frame later, never inside a key or row handler."""
        try:
            self.call_after_refresh(self.app.push_screen, screen, callback)
        except Exception:  # noqa: BLE001 - an unmounted page has no frame
            self.app.push_screen(screen, callback)

    def action_edit_paths(self) -> None:
        self._push_later(PathsEditor(self.store.values), self._paths_answer)


    def _paths_answer(self, values: dict[str, str] | None) -> None:
        if values is None:
            return
        self.edit_paths(values)

    def action_save(self) -> None:
        """Ctrl+S: always says whether the file was written, in one sentence."""
        self._record(self.save())

    def _path_problem(self, values: dict[str, str]) -> str:
        """Refuse a path that cannot be a folder or a file before anything moves."""
        folders = ("lab_home", "logs_dir", "run_dir", "backup_dir")
        files = ("models_file", "build_file", "engine_file")
        for key in ("lab_home",) + PATH_KEYS:
            if key not in values:
                continue
            raw = str(values.get(key, "") or "").strip().strip('"').strip()
            if not raw:
                return f"{key} cannot be empty"
            path = Path(raw).expanduser()
            if not path.is_absolute():
                return f"{key} must be a full path, not {raw}"
            if key in folders and path.exists() and not path.is_dir():
                return f"{key} is a file, not a folder: {raw}"
            if key in files and path.exists() and path.is_dir():
                return f"{key} is a folder, not a file: {raw}"
        return ""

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
        reason = self.store.save()
        if reason == "no change to save":
            return self._record(
                ActionResult(True, f"nothing to save; {self.store.config_file.name} is current")
            )
        if reason:
            return self._record(ActionResult(False, f"settings not saved: {reason}"))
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
        return self._record(ActionResult(True, message))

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
        self.engine_panel.probe = probe
        if not probe.ok:
            self._record(ActionResult(False, probe.reason or "the probe failed"))
            return
        self._record(ActionResult(True, probe.label or probe.version or "engine answered"))

    def probe(self) -> ActionResult:
        probe = self.updater.probe(self.updater.lab.engine_file)
        self.engine_panel.probe = probe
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
        self.engine_panel.probe = None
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
        self.restore(1)

    def action_restore_index(self, index: int) -> None:
        self.restore(index)

    def restore(self, index: int = 1) -> ActionResult:
        refusal = self._running_refusal("restore")
        if refusal:
            self.engine_panel.message = refusal
            return self._record(ActionResult(False, refusal))
        return self._engine_result(self.updater.restore(index))

    def _engine_result(self, result: UpdateResult) -> ActionResult:
        self.engine_panel.message = result.message
        return self._record(ActionResult(result.ok, result.message, data=result))

    def backups(self):
        return self.updater.backups()

    # --- lab keys ------------------------------------------------------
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

    def toggle_run_logs(self) -> ActionResult:
        on = not self.store.values.run_logs
        self.store.set_run_logs(on)
        result = self.save()
        self._apply_run_logs(on)
        if not result.ok:
            return result
        state = "on: each run is kept under the log folder" if on else "off: no log file is kept"
        return self._record(ActionResult(True, f"run logs {state}"))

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
        level = str(getattr(self.app, "focus_level", "page"))
        if level != "page":
            self.open_page()
            return
        if not self.selected_row:
            self.action_cpu_picker()
            return
        self.activate_row(self.selected_row)

    def open_page(self) -> ActionResult:
        """Engage the page at the shell's page level; no row action runs."""
        self._announce(
            ActionResult(
                True,
                "settings open; w/s moves rows, enter changes the selected one",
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
