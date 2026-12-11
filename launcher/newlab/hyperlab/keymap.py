"""One key map for the lab: app keys, per-screen keys, hints and help.

This module is the single source.  A page takes its bindings from
:func:`page_bindings`; the hint bar and the help screen read the same rows, so
one edit here changes one place only (legacy ``lab/keys.ps1``).

The law, inherited from the PowerShell lab:

* ``w``/``s``, the up/down arrows, PgUp/PgDn and Home/End move inside the
  current screen.  A screen without a cursor accepts the key and does nothing.
  ``a``/``d`` are page movement keys, never a second way to change tabs.
* ``tab``/``shift+tab`` and the left/right arrows cycle the tabs while the keys
  are on the tab row.  A digit opens a tab and engages it, so no page may claim
  one; Esc climbs back to the tab row.
* ``esc`` backs out of a modal first, then leaves a screen.
* ``q``, ``ctrl+c``, ``x``, ``b`` and ``del`` belong to the shell.
* A page never binds an app key.  The two soft shadows that remain (``r``
  reload and ``t`` theme) are listed in :data:`SOFT_SHADOWS` and are scoped to
  the page while its focus is inside it.
"""

from __future__ import annotations

from dataclasses import dataclass

from textual.binding import Binding


@dataclass(frozen=True)
class KeyRow:
    """One page action, as a binding, a hint pair and a help row."""

    key: str
    label: str
    what: str
    action: str
    kind: str = "secondary"  # primary | secondary | destructive | hidden
    hint: bool = True
    # A list whose first visible row is the thing to open: Enter on the tab
    # row engages the page and runs this verb, so one key opens the item.
    eager: bool = False


# App keys.  A page binding must never equal one of these.
APP_DIGITS = tuple(str(number) for number in range(1, 10))
RESERVED_APP_KEYS = frozenset(
    {
        *APP_DIGITS,
        "0",
        "q",
        "question_mark",
        "ctrl+c",
        "tab",
        "shift+tab",
        "a",
        "d",
        "left",
        "right",
        "w",
        "s",
        "up",
        "down",
        "pageup",
        "pagedown",
        "home",
        "end",
        "escape",
        "backspace",
        "delete",
        "x",
        "b",
        "exclamation_mark",
    }
)

# Documented exceptions: an app key that a page also uses, and why.
SOFT_SHADOWS = {
    "engine": {
        "w": "cursor up while the page is engaged (shell cursor key)",
        "s": "cursor down while the page is engaged (shell cursor key)",
        "a": "sideways while the page is engaged (a shell movement key)",
        "d": "sideways while the page is engaged (a shell movement key)",
        "backspace": "leave a sub-level (shell back key)",
    },
    "models": {"t": "presets screen (the theme lives in Settings, not on T)"},
    "launchers": {
        "b": "open the selected run's task view (app b returns to the task)",
        "t": "apply a preset to the selected launcher (the theme lives in Settings)",
        "up": "move the launcher cursor up (shell cursor key)",
        "down": "move the launcher cursor down (shell cursor key)",
        "home": "first launcher (shell home key)",
        "end": "last launcher (shell end key)",
        "pageup": "page the launcher list up (shell page key)",
        "pagedown": "page the launcher list down (shell page key)",
    },
    "settings": {
        "enter": "change the selected row (app enter opens the page)",
        "space": "toggle the selected toggle row (space is page-only)",
        "slash": "find a setting (app / is free on this page)",
        "t": "refresh tick (the theme is picked on its own row)",
    },
    "setup": {
        "b": "browse a folder (app b is back to the task)",
    },
    "task": {
        "escape": "leave the task (app esc goes back one page)",
        "backspace": "leave the task (shell back key)",
    },
    "editor": {
        "w": "cursor up while the editor is engaged",
        "s": "cursor down while the editor is engaged",
        "up": "cursor up while the editor is engaged",
        "down": "cursor down while the editor is engaged",
        "delete": "remove this launcher (shell delete)",
        "escape": "save and back (shell back key)",
        "backspace": "save and back (shell back key)",
        "enter": "edit the row (app enter opens the view)",
    },
    "build": {"b": "start the build (app b is back to the task)"},
}

# The neutral level: the tab row owns the keys, the page takes none.
NAV_HINTS: tuple[tuple[str, str], ...] = (
    ("tab", "tabs"),
    ("enter", "open"),
    ("?", "keys"),
)

GLOBAL_ROWS: tuple[tuple[str, str], ...] = (
    ("w / s, up / down", "move inside this screen; never opens or deletes"),
    ("pgup / pgdn", "move or scroll by one page"),
    ("home / end", "first and last item, top and bottom"),
    ("left / right, tab / shift+tab", "previous and next tab on the tab row"),
    ("enter", "open, apply, run or save the selected thing"),
    ("space", "tick or toggle the selected thing"),
    ("esc / backspace", "back one level; closes a question or a screen"),
    ("del", "remove the selected row; always asks first"),
    ("x", "stop the running model; asks first"),
    ("!", "notices: the last results, with time and copyable text"),
    ("b", "back to the page that started the task"),
    ("q", "quit; offers stop-and-quit when a model runs"),
    ("ctrl+c", "copy the selected text; with nothing selected it stops or quits"),
    ("?", "keys"),
)

# Required pages, in the legacy bar order.  Settings is pinned last by the app.
CORE_SCREENS: tuple[str, ...] = (
    "engine",
    "models",
    "launchers",
    "server",
    "architecture",
)
OPTIONAL_SCREENS: tuple[str, ...] = ()
# Screens the shell pushes over a page: Setup, the one task screen and the two
# load views.  Their hints and help rows come from this same map.
PUSHED_SCREENS: tuple[str, ...] = ("setup", "task", "load", "unload")

SCREEN_TITLES = {
    "engine": "Build",
    "models": "Models",
    "launchers": "Launchers",
    "server": "Server",
    "architecture": "Architecture",
    "logs": "Logs",
    "settings": "Settings",
    "editor": "Model editor",
    "setup": "Setup",
    "build": "Build setup",
    "task": "Task",
    "load": "Loading",
    "unload": "Unloading",
    "onboarding": "First start",
}

# --- per-screen keys -------------------------------------------------------
SCREEN_KEYS: dict[str, tuple[KeyRow, ...]] = {
    # The Build page is cursor-driven (owner order 2026-12-01): the footer
    # shows only the movement keys, Enter, Backspace, Build and Start.  Every
    # letter key below is an accelerator, listed in the ? help, never the only
    # path to a value.
    "engine": (
        KeyRow("w", "w", "move", "row_up", kind="hidden", hint=False),
        KeyRow("s", "s", "move", "row_down", kind="hidden", hint=False),
        KeyRow("a", "a/d", "sideways", "side_left", kind="hidden"),
        KeyRow("d", "d", "sideways", "side_right", kind="hidden", hint=False),
        KeyRow("enter", "enter", "change", "change_row", "primary"),
        KeyRow("space", "space", "toggle", "toggle_row", kind="hidden", hint=False),
        KeyRow("backspace", "backspace", "back", "back_level", kind="hidden"),
        KeyRow("B", "B", "build", "build", "primary"),
        KeyRow("S", "S", "start", "start", "primary"),
        KeyRow("o", "o", "tuned", "tuned", kind="hidden", hint=False),
        KeyRow("t", "t", "target", "target", kind="hidden", hint=False),
        KeyRow("p", "p", "pick gpu", "pick_lanes", kind="hidden", hint=False),
        KeyRow("i", "i", "pick cpu", "pick_cpu", kind="hidden", hint=False),
        KeyRow("c", "c", "cuda", "cuda_arch", kind="hidden", hint=False),
        KeyRow("C", "C", "cuda arch", "cuda_arch", kind="hidden", hint=False),
        KeyRow("k", "k", "toolkit", "toolkit", kind="hidden", hint=False),
        KeyRow("K", "K", "toolkit", "toolkit", kind="hidden", hint=False),
        KeyRow("g", "g", "gen", "generator", kind="hidden", hint=False),
        KeyRow("j", "j", "jobs", "jobs", kind="hidden", hint=False),
        KeyRow("e", "e", "extra", "extra", kind="hidden", hint=False),
        KeyRow("f", "f", "folder", "folder", kind="hidden", hint=False),
        KeyRow("F", "F", "source", "source_build", kind="hidden", hint=False),
        KeyRow("h", "h", "build from folder", "build_folder", kind="hidden", hint=False),
        KeyRow("H", "H", "update from folder", "update_folder", kind="hidden", hint=False),
        KeyRow("v", "v", "pictures", "pictures", kind="hidden", hint=False),
        KeyRow("u", "u", "update", "update", kind="hidden", hint=False),
        KeyRow("l", "l", "versions", "versions", kind="hidden", hint=False),
        KeyRow("m", "m", "migrate", "migrate", kind="hidden", hint=False),
        KeyRow("r", "r", "restart", "restart", kind="hidden", hint=False),
    ),
    # The setup screen the Setup chip opens: the same build choices, with the
    # exact commands and the live log.  B is the old lab's build key there too.
    "build": (
        KeyRow("B", "B", "build", "build", "primary"),
        KeyRow("b", "b", "build", "build", kind="hidden"),
        KeyRow("o", "o", "tuned", "tuned"),
        KeyRow("n", "n", "new", "fresh"),
        KeyRow("z", "z", "clean (asks)", "clean", "destructive"),
        KeyRow("v", "v", "pictures", "vision"),
    ),
    "models": (
        KeyRow("enter", "enter", "edit", "edit", "primary"),
        KeyRow("e", "e", "edit", "edit"),
        KeyRow("o", "o", "folder", "scan"),
        KeyRow("n", "n", "new", "new"),
        KeyRow("y", "y", "copy", "copy"),
        KeyRow("p", "p", "file", "pick_file"),
        KeyRow("t", "t", "preset", "presets"),
        KeyRow("k", "k", "next ctx", "next_context"),
        KeyRow("c", "c", "context", "context"),
        KeyRow("g", "g", "all models", "auto_all"),
        KeyRow("l", "l", "one model", "auto_one"),
        KeyRow("v", "v", "pictures", "pictures"),
    ),
    # The model editor is a second view of the Models tab, not a tab of its
    # own.  Its keys live here so the shell can name and hint it truthfully.
    "editor": (
        KeyRow("enter", "enter", "edit", "edit", "primary"),
        KeyRow("ctrl+s", "ctrl+s", "save", "save", "primary"),
        KeyRow("escape", "esc", "save and back", "save_back"),
        KeyRow("backspace", "backspace", "back", "save_back", kind="hidden", hint=False),
        KeyRow("w", "w/s", "move", "cursor_up_local", kind="hidden", hint=False),
        KeyRow("s", "w/s", "move", "cursor_down_local", kind="hidden", hint=False),
        KeyRow("up", "up", "up", "cursor_up_local", kind="hidden", hint=False),
        KeyRow("down", "down", "down", "cursor_down_local", kind="hidden", hint=False),
        KeyRow("f", "f", "list", "toggle_focus"),
        KeyRow("u", "u", "unset", "clear_flag"),
        KeyRow("l", "l", "step up", "step(1)", kind="hidden", hint=False),
        KeyRow("h", "h", "step down", "step(-1)", kind="hidden", hint=False),
        KeyRow("minus", "-", "step down", "step(-1)", kind="hidden", hint=False),
        KeyRow("plus", "+", "step up", "step(1)", kind="hidden", hint=False),
        KeyRow("v", "v", "pictures", "pictures"),
        KeyRow("g", "g", "defaults", "standard"),
        KeyRow("t", "t", "presets", "presets"),
        KeyRow("c", "c", "copy", "copy"),
        KeyRow("S", "S", "save as new", "save_as"),
        KeyRow("R", "R", "run", "save_run"),
        KeyRow("r", "r", "run", "save_run", kind="hidden", hint=False),
        KeyRow("delete", "del", "remove", "remove", kind="destructive"),
    ),
    "launchers": (
        KeyRow("enter", "enter", "run", "run", "primary"),
        KeyRow("b", "b", "task view", "task_view"),
        KeyRow("o", "o", "refresh", "refresh"),
        KeyRow("e", "e", "edit", "edit"),
        KeyRow("c", "c", "context", "context"),
        KeyRow("t", "t", "preset", "presets"),
        KeyRow("y", "y", "copy", "copy"),
        KeyRow("R", "R", "rename", "rename"),
        KeyRow("n", "n", "new", "new"),
        KeyRow("ctrl+r", "ctrl+r", "restore", "restore"),
        KeyRow("delete", "del", "remove", "remove", kind="destructive"),
    ),
    "server": (
        KeyRow("enter", "enter", "open this run in Logs", "open_run_log", "primary"),
        KeyRow("f", "f", "follow", "follow_feed"),
        KeyRow("H", "H", "health", "check_health"),
        KeyRow("o", "o", "endpoint", "open_endpoint"),
        KeyRow("l", "l", "logs", "open_logs"),
        KeyRow("v", "v", "records", "toggle_view"),
        KeyRow("R", "R", "restart", "restart"),
        KeyRow("r", "r", "refresh", "refresh"),
        KeyRow("S", "S", "start", "start", "primary"),
        KeyRow("W", "W", "wrap", "wrap"),
    ),
    "architecture": (
        # The shell's cursor keys scroll the report; h/l move the model list.
        KeyRow("w", "w/s", "scroll report", "cursor_up", kind="hidden"),
        KeyRow("h", "h", "previous model", "previous_model"),
        KeyRow("l", "l", "next model", "next_model"),
    ),
    "setup": (
        KeyRow("enter", "enter", "scan", "scan_selected", "primary"),
        KeyRow("i", "i", "add folder", "add_folder"),
        KeyRow("t", "t", "type path", "type_folder"),
        KeyRow("m", "m", "type path", "type_folder"),
        KeyRow("b", "b", "browse", "browse"),
        KeyRow("l", "l", "open folder", "browse_in"),
        KeyRow("ctrl+s", "ctrl+s", "save", "save"),
        KeyRow("s", "s", "save", "save"),
        KeyRow("delete", "del", "remove folder", "remove_folder", "destructive"),
        KeyRow("r", "r", "rescan", "rescan"),
    ),
    "task": (
        KeyRow("c", "c", "cancel (asks)", "cancel", "destructive"),
        KeyRow("R", "R", "restart stage", "restart"),
        KeyRow("escape", "esc", "leave (keeps running)", "leave_ask"),
        KeyRow("backspace", "backspace", "leave (keeps running)", "leave_ask"),
    ),
    "load": (),
    "unload": (),
    "logs": (
        KeyRow("enter", "enter", "open", "open", "primary", eager=True),
        KeyRow("escape", "esc", "back", "close"),
        KeyRow("backspace", "backspace", "back", "close", kind="hidden"),
        KeyRow("f", "f", "follow", "follow"),
        KeyRow("slash", "/", "search", "search"),
        KeyRow("v", "v", "level", "level"),
        KeyRow("n", "n", "next", "next_match"),
        KeyRow("p", "p", "previous", "previous_match"),
        KeyRow("h", "h", "prev file", "previous_file"),
        KeyRow("l", "l", "next file", "next_file"),
        KeyRow("r", "r", "reload", "reload_log"),
        KeyRow("y", "y", "copy", "copy"),
        KeyRow("e", "e", "export", "export"),
        KeyRow("delete", "del", "remove", "remove", kind="destructive"),
        KeyRow("c", "c", "clear (asks)", "clear", "destructive"),
        KeyRow("W", "W", "wrap", "wrap"),
    ),
    "settings": (
        KeyRow("enter", "enter", "change", "enter", "primary"),
        KeyRow("j", "j", "next group", "next_category"),
        KeyRow("k", "k", "prev group", "previous_category"),
        KeyRow("slash", "/", "find", "search"),
        KeyRow("e", "e", "edit paths", "edit_paths"),
        KeyRow("ctrl+s", "ctrl+s", "save", "save"),
        KeyRow("space", "space", "toggle", "toggle_selected"),
        KeyRow("plus", "+", "tick up", "tick_up"),
        KeyRow("minus", "-", "tick down", "tick_down"),
        KeyRow("u", "u", "update", "update_engine"),
        KeyRow("v", "v", "versions", "versions"),
        KeyRow("i", "i", "probe", "probe_engine"),
        KeyRow("t", "t", "tick", "tick"),
        KeyRow("l", "l", "logs", "run_logs"),
        KeyRow("y", "y", "theme", "theme"),
        KeyRow("p", "p", "command", "hyperlab"),
        KeyRow("r", "r", "reset", "reset_lab", "destructive"),
        KeyRow("m", "m", "mode", "cpu_mode"),
        KeyRow("c", "c", "cores", "cpu_picker"),
        KeyRow("f", "f", "build", "source_build"),
        KeyRow("B", "B", "restore", "restore_engine"),
        KeyRow("z", "z", "defaults", "restore_defaults"),
    ),
}


def screen_keys(screen: str) -> tuple[KeyRow, ...]:
    return SCREEN_KEYS.get(screen, ())


def page_bindings(screen: str) -> list[Binding]:
    """The bindings one page declares.  Never an app key."""
    return [
        Binding(
            row.key,
            row.action,
            row.what,
            show=row.kind != "hidden",
        )
        for row in screen_keys(screen)
        if row.action
    ]


def screen_hints(screen: str) -> list[tuple[str, str]]:
    return [(row.label, row.what) for row in screen_keys(screen) if row.hint]


# The footer is one legend on every page (owner order 2026-12-01): only the
# movement and global keys.  Every letter accelerator lives in the ? help.
FOOTER_PAIRS: tuple[tuple[str, str], ...] = (
    ("w/s", "move"),
    ("a/d", "sideways"),
    ("enter", "open"),
    ("backspace", "back"),
    ("?", "keys"),
)

#: The editor footer in the owner's order.  It is built from the page's own
#: key table, so a key that is renamed or rebound cannot leave a stale hint
#: behind, and a hint can never name a key the page does not bind.
_EDITOR_FOOTER_ORDER = (
    "enter", "w", "u", "f", "t", "g", "c", "S", "ctrl+s", "R", "v", "delete",
    "escape",
)


def _editor_footer() -> tuple[tuple[str, str], ...]:
    rows = {str(row.key): row for row in SCREEN_KEYS["editor"]}
    return tuple(
        (rows[key].label, rows[key].what) for key in _EDITOR_FOOTER_ORDER if key in rows
    )


EDITOR_FOOTER_PAIRS: tuple[tuple[str, str], ...] = _editor_footer()


def fit_pairs(
    pairs: list[tuple[str, str]] | tuple[tuple[str, str], ...], width: int = 0
) -> list[tuple[str, str]]:
    """Keep whole pairs from the start while they fit the width."""
    from rich.cells import cell_len

    items = list(pairs)
    if width <= 0:
        return items

    def line(chosen: list[tuple[str, str]]) -> str:
        return "   ".join(f"{key} {what}" for key, what in chosen)

    kept: list[tuple[str, str]] = []
    for pair in items:
        trial = kept + [pair]
        if cell_len(line(trial)) <= width:
            kept = trial
        else:
            break
    return kept or items[:1]


TAB_SCREEN = "tab-row"

# The tab row's keys are the ones that really work there: Tab and the arrows
# move, a digit opens, Enter opens.  ``a``/``d`` are page movement only.
TAB_PAIRS: tuple[tuple[str, str], ...] = (
    ("tab/left/right", "tabs"),
    ("1-9", "tab"),
    ("enter", "open"),
    ("?", "keys"),
)


def tab_pairs() -> list[tuple[str, str]]:
    """The tab row's own keys, used while the shell is at the nav level."""
    return list(TAB_PAIRS)


# Keys the footer never repeats as a page verb: movement and the base legend
# already own them.
_FOOTER_BASE_KEYS = frozenset(
    {"w", "s", "a", "d", "up", "down", "left", "right", "enter", "space",
     "escape", "backspace", "home", "end", "pageup", "pagedown"}
)

#: Screens with no row cursor: movement keys are not offered by their footer.
_NO_MOVE_SCREENS = frozenset({"task", "load", "unload"})


#: Screens whose own letter keys shadow a shell key on purpose.  Their
#: documented shadow is the page's real verb, so the footer names it.
_SHADOW_VERB_SCREENS = frozenset({"setup", "task"})


def _page_verb_rows(
    screen: str,
) -> dict[str, list[tuple[str, str]]]:
    """The page's own hinted verbs, grouped primary / secondary / destructive.

    A verb that only repeats Enter, or one that shadows a shell key, is left to
    the ``?`` list; the two documented soft shadows (Setup and Task) keep their
    real page verb.  Movement and back belong to the shell frame, not here.
    """
    rows = screen_keys(screen)
    enter_what = next((row.what for row in rows if row.key == "enter"), "")
    allow_shadow = screen in _SHADOW_VERB_SCREENS
    groups: dict[str, list[tuple[str, str]]] = {
        "primary": [],
        "secondary": [],
        "destructive": [],
    }
    seen_keys: set[str] = set()
    seen_what: set[str] = set()
    for row in rows:
        key = str(row.key)
        if not row.hint or not row.action:
            continue
        if key in ("enter", "escape", "backspace"):
            continue
        if row.action.startswith("cursor_") or row.action in (
            "row_up", "row_down", "side_left", "side_right",
        ):
            continue
        shadowed = key in _FOOTER_BASE_KEYS or key in RESERVED_APP_KEYS
        if shadowed and not allow_shadow and row.kind != "destructive":
            # A destructive key still has to be visible before it asks; the
            # page binding answers it ahead of the shell's move/delete key.
            continue
        if enter_what and row.what == enter_what:
            continue
        if row.what in seen_what or key in seen_keys:
            continue
        seen_keys.add(key)
        seen_what.add(row.what)
        kind = row.kind if row.kind in groups else "secondary"
        groups[kind].append((row.label, row.what))
    return groups


def page_verbs(screen: str, limit: int = 2) -> list[tuple[str, str]]:
    """The page's letter verbs in priority order; ``limit`` of 0 means all.

    Primary verbs come first, then secondary, then destructive.  A verb
    already named by Enter, or one that shadows a shell key, is not a footer
    verb; the ``?`` help still lists it in full.
    """
    groups = _page_verb_rows(screen)
    verbs = [*groups["primary"], *groups["secondary"], *groups["destructive"]]
    return verbs[: int(limit)] if int(limit) > 0 else verbs


def _no_key_pairs(screen: str) -> list[tuple[str, str]]:
    """Back and the key list: the only two keys an empty frame owns."""
    esc = next((row for row in screen_keys(screen) if row.key == "escape"), None)
    if esc is None:
        esc = next((row for row in screen_keys(screen) if row.key == "backspace"), None)
    return [("esc", esc.what if esc is not None else "back"), ("?", "keys")]


def hint_pairs(
    screen: str, width: int = 0, *, has_items: bool = True
) -> list[tuple[str, str]]:
    """The page's own footer map: every significant key, in priority order.

    Owner order 2026-12-06: the footer names the page's whole working set, not
    two tokens.  Movement comes first, then primary verbs, Enter, secondary
    verbs and destructive verbs, and finally back and ``?``.  Duplicates are
    dropped.  The shell wraps the list and adds ``+N in ?`` when the height
    cannot hold every pair; nothing is silently lost because ``?`` lists it
    all.  ``width`` is kept so a caller may fit the list.

    A page with nothing to act on keeps the verbs that still work and drops
    Enter, which needs a row.  A frame with no keys owns only back and ``?``.
    """
    if screen == TAB_SCREEN:
        return tab_pairs()
    if screen == "editor":
        return [*EDITOR_FOOTER_PAIRS, ("?", "keys")]
    rows = screen_keys(screen)
    if screen in ("load", "unload") or not rows:
        return [("esc", "back"), ("?", "keys")]
    groups = _page_verb_rows(screen)
    pairs: list[tuple[str, str]] = []
    if screen not in _NO_MOVE_SCREENS:
        move = next((row for row in rows if row.key in ("w", "up")), None)
        pairs.append(("w/s", move.what if move is not None else "move"))
    pairs.extend(groups["primary"])
    enter = next((row for row in rows if row.key == "enter"), None)
    if has_items and enter is not None:
        pairs.append(("enter", enter.what))
    pairs.extend(groups["secondary"])
    pairs.extend(groups["destructive"])
    pairs.extend(_no_key_pairs(screen))
    return pairs


def wrap_pairs(
    pairs: list[tuple[str, str]] | tuple[tuple[str, str], ...],
    width: int = 0,
    max_rows: int = 3,
) -> list[list[tuple[str, str]]]:
    """Pack whole pairs into rows that fit ``width``; never split a pair.

    With ``max_rows`` > 0 the list is capped to that many rows, starting at the
    first.  Use :func:`footer_view` when the rows should roll: this function
    never mutates a row to jam a marker in, so a key and its word always stay
    together.
    """
    rows, _page = footer_view(pairs, width, max_rows)
    return rows


def footer_view(
    pairs: list[tuple[str, str]] | tuple[tuple[str, str], ...],
    width: int = 0,
    max_rows: int = 3,
    offset: int = 0,
) -> tuple[list[list[tuple[str, str]]], tuple[int, int]]:
    """One page of whole footer rows, and the ``(page, pages)`` it came from.

    Every pair is laid out first; the footer then shows ``max_rows`` of those
    rows at a time.  ``offset`` (any row index) picks the page, so PgUp/PgDn can
    roll through a long key map instead of the last row being trimmed to fit a
    ``+N in ?`` marker.  ``(page, pages)`` lets the shell show ``2/3``.
    """
    from rich.cells import cell_len

    items = list(pairs)
    if not items:
        return [], (0, 1)
    if width <= 0:
        rows: list[list[tuple[str, str]]] = [items]
    else:
        rows = [[]]
        used = 0
        for pair in items:
            cost = cell_len(pair[0]) + 1 + cell_len(pair[1])
            extra = 3 if rows[-1] else 0
            if rows[-1] and used + extra + cost > width:
                # Wrap, never drop: a narrow window gets more rows, not fewer.
                rows.append([pair])
                used = cost
                continue
            rows[-1].append(pair)
            used += extra + cost
    if max_rows <= 0 or len(rows) <= max_rows:
        return rows, (0, 1)
    pages = (len(rows) + max_rows - 1) // max_rows
    page = (max(0, int(offset)) // max_rows) % pages
    start = page * max_rows
    return rows[start:start + max_rows], (page, pages)


def hint(screen: str, width: int = 0) -> str:
    """Every pair for one screen on one plain line (the shell wraps it)."""
    pairs = hint_pairs(screen)
    return "   ".join(f"{key} {what}" for key, what in pairs)


def _dedupe_rows(rows: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """One row per key family: no ``d`` after ``a/d`` and no ``K`` after ``k``.

    A label may name a pair (``a/d``, ``w/s``); a later row whose own key is
    already inside such a label is the same instruction and is dropped.  A
    shifted twin with the same words (``k``/``K`` toolkit) collapses too.
    """
    kept: list[tuple[str, str]] = []
    covered: set[str] = set()
    seen: set[tuple[str, str]] = set()
    for label, what in rows:
        # A shifted key is a different key: S (start) is not s (save).  Only
        # the same words on a shifted twin collapse (k and K toolkit).
        key = str(label)
        twin = (key.lower(), str(what).lower())
        if twin in seen:
            continue
        if key not in ("", "keys") and key in covered:
            continue
        seen.add(twin)
        kept.append((label, what))
        for token in str(label).replace("/", " ").split():
            covered.add(token)
    return kept


def help_sections(
    screens: list[str],
    first: str | None = None,
    tabs: list[tuple[int, str]] | None = None,
) -> list[tuple[str, list[tuple[str, str]]]]:
    """The help body: the open page first, then the global law and the rest.

    ``first`` is the screen the reader is looking at (the app's active screen
    key).  Its section leads the list, because that is the question the reader
    opened ``?`` to ask; the global law follows it.  ``tabs`` is the real bar
    list as ``(number, name)`` so the digit rows can never drift from it.
    """
    order = list(screens)
    if first and first in order:
        order.remove(first)
        order.insert(0, first)

    pages: list[tuple[str, list[tuple[str, str]]]] = []
    for screen in order:
        # Every key that works is listed here, including the ones the hint bar
        # has no room for (control law 6).  A key is written once.
        rows = _dedupe_rows([(row.label, row.what) for row in screen_keys(screen)])
        title = SCREEN_TITLES.get(screen, screen.title())
        if not rows:
            rows = [("keys", "on this screen; ? closes this list")]
        pages.append((title.upper(), rows))

    global_rows = list(GLOBAL_ROWS)
    if tabs:
        digits = [(str(number), name) for number, name in tabs]
        if any(name == "Settings" for _number, name in tabs):
            digits.append(("0", "Settings (alias for its tab number)"))
        global_rows = [*digits, *global_rows]
    global_section = [("GLOBAL", global_rows)]
    if first and first in screens and pages:
        return [pages[0], *global_section, *pages[1:]]
    return [*global_section, *pages]


def _wrap_words(text: str, width: int) -> list[str]:
    """Greedy word wrap that never splits a word or a row."""
    from rich.cells import cell_len

    words = text.split()
    if not words:
        return [""]
    if width <= 0:
        return [text]
    parts = [words[0]]
    for word in words[1:]:
        if cell_len(parts[-1]) + 1 + cell_len(word) <= width:
            parts[-1] = f"{parts[-1]} {word}"
        else:
            parts.append(word)
    return parts


HELP_KEY_COLUMN = 20


def help_lines(
    screens: list[str],
    width: int = 0,
    first: str | None = None,
    tabs: list[tuple[int, str]] | None = None,
) -> list[str]:
    """The help body as rows.

    With ``width`` the description wraps under its own column, so a long row
    grows taller instead of pushing the key column sideways or running off the
    box.  Without it every row stays on one line (the historical shape).
    """
    from rich.cells import cell_len

    lines: list[str] = []
    for title, rows in help_sections(screens, first, tabs):
        if lines:
            lines.append("")
        lines.append(title)
        for key, what in rows:
            key_width = cell_len(key)
            if width <= 0:
                lines.append(f"  {key:<{HELP_KEY_COLUMN}} {what}")
                continue
            if key_width < HELP_KEY_COLUMN:
                head = f"  {key:<{HELP_KEY_COLUMN}} "
            else:
                head = f"  {key} "
            indent = " " * cell_len(head)
            room = width - cell_len(head)
            if room < 8:
                # A very narrow box: the key keeps its own row, the words wrap
                # under the two-space margin rather than under the key.
                lines.append(f"  {key}")
                head = ""
                indent = "  "
                room = max(8, width - 2)
            parts = _wrap_words(what, room)
            lines.append(head + parts[0])
            for part in parts[1:]:
                lines.append(indent + part)
    return lines


__all__ = [
    "APP_DIGITS",
    "CORE_SCREENS",
    "GLOBAL_ROWS",
    "KeyRow",
    "OPTIONAL_SCREENS",
    "PUSHED_SCREENS",
    "RESERVED_APP_KEYS",
    "SCREEN_KEYS",
    "SCREEN_TITLES",
    "SOFT_SHADOWS",
    "TAB_PAIRS",
    "TAB_SCREEN",
    "help_lines",
    "help_sections",
    "hint",
    "hint_pairs",
    "page_bindings",
    "page_verbs",
    "screen_hints",
    "screen_keys",
    "tab_pairs",
]
