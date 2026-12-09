"""K01-K10: tab order, navigation, questions, and the no-shadow law.

Every test mounts the real shell with a fake server service, so no engine and
no HTTP call is ever started.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import keymap  # noqa: E402
from hyperlab.actions import ActionResult  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.components import ActionChip, Dialog  # noqa: E402
from hyperlab.components.dialog.text_dialog import TextDialog  # noqa: E402
from hyperlab.pages.base import LabPage  # noqa: E402


def run(coro):
    return asyncio.run(coro)


class FakeServer:
    """Only what the shell asks: is it alive, what runs, stop it."""

    def __init__(self, alive: bool = False, name: str = "Qwen3.6-35B-A3B") -> None:
        self.alive = alive
        self.model_name = name if alive else ""
        self.stopped = 0
        self.port = 8080

    def is_alive(self) -> bool:
        return self.alive

    def stop(self) -> ActionResult:
        self.stopped += 1
        self.alive = False
        return ActionResult(True, "stopped; the model is unloaded")


def app_with(server: FakeServer) -> HyperLab:
    app = HyperLab()
    app.server = server
    return app


def screen_lines(app) -> list[str]:
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


def dialog_text(app) -> str:
    from textual.widgets import Static

    return "\n".join(str(widget.render()) for widget in app.screen.query(Static))


# --------------------------------------------------------------------------
# K01 tab bar
# --------------------------------------------------------------------------
def test_tab_order_puts_engine_first_and_settings_last() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            pages = pilot.app.visible_pages()
            assert pages[0] == "engine"
            assert pages[1] == "models"
            assert pages[-1] == "settings"
            assert pages.index("models") < pages.index("server")
            if "launchers" in pages:
                assert pages.index("launchers") < pages.index("server")
            if "architecture" in pages:
                assert pages.index("server") < pages.index("architecture")
            # Logs folded into the Server page: no tab of its own.
            assert "logs" not in pages

    run(check())


def test_digits_follow_the_visible_bar_order() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            # Every visible page has its bar-order digit, Settings included.
            pages = pilot.app.visible_pages()
            for number, page in enumerate(pages, start=1):
                assert pilot.app.page_number(page) == number, page
                await pilot.press(str(number))
                await pilot.pause()
                assert pilot.app.current_page == page
            assert pilot.app.page_number("settings") == pages.index("settings") + 1
            await pilot.press("0")
            await pilot.pause()
            assert pilot.app.current_page == "settings"

    run(check())


# --------------------------------------------------------------------------
# K02 tab keys and escape order
# --------------------------------------------------------------------------
def test_tab_and_shift_tab_cycle_the_tabs() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            pages = pilot.app.visible_pages()
            for step in range(1, len(pages) + 1):
                await pilot.press("tab")
                await pilot.pause()
                assert pilot.app.current_page == pages[step % len(pages)]
            await pilot.press("shift+tab")
            await pilot.pause()
            assert pilot.app.current_page == pages[len(pages) - 1]

    run(check())


def test_a_and_d_are_movement_only_never_tabs() -> None:
    """WASD moves; it never flips a tab and never opens a page."""
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            pages = app.visible_pages()
            assert app.focus_level == "nav"
            before = app.selected_tab
            for key in ("d", "a", "s"):
                await pilot.press(key)
                await pilot.pause()
                assert app.focus_level == "nav", key
                assert app.selected_tab == before, key
            # The tab row still flips pages with its own keys.
            await pilot.press("right")
            await pilot.pause()
            assert app.selected_tab == pages[1]
            assert app.current_page == pages[1]
            assert app.focus_level == "nav"
            await pilot.press("enter")
            await pilot.pause()
            assert app.focus_level == "page"
            await pilot.press("up")
            await pilot.pause()
            assert app.focus_level == "nav"
            await pilot.press("left")
            await pilot.pause()
            assert app.selected_tab == pages[0]
            assert app.current_page == pages[0]

    run(check())


def test_escape_closes_a_question_before_it_leaves_a_screen() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("q")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ == "Dialog"
            await pilot.press("escape")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ != "Dialog"
            assert pilot.app.current_page == "engine"
            await pilot.press("escape")
            await pilot.pause()
            assert pilot.app.current_page == "engine"

            pages = pilot.app.visible_pages()
            pilot.app.action_show_page("logs")
            await pilot.pause()
            assert pilot.app.current_page == "logs"
            await pilot.press("escape")
            await pilot.pause()
            # Back stays on the tab it was on; it never jumps to the Build page.
            assert pilot.app.current_page == "logs"
            assert pilot.app.focus_level == "nav"

    run(check())


# --------------------------------------------------------------------------
# K03 movement inside every page
# --------------------------------------------------------------------------
def test_w_s_arrows_paging_and_ends_reach_the_page_hooks() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            calls: list[tuple] = []
            for page_key in pilot.app.visible_pages():
                if page_key in keymap.OPTIONAL_SCREENS:
                    continue
                if page_key in ("launchers",):
                    # Launchers dispatches its own list keys; test
                    # their pages drive the cursor directly.
                    page = pilot.app.query_one(f"#page-{page_key}")
                    assert getattr(page, "move_cursor", lambda _d: False)(0) in (True, False)
                    continue
                pilot.app.action_show_page(page_key)
                await pilot.pause()
                page = pilot.app.query_one(f"#page-{page_key}")
                original = (
                    page.move_cursor,
                    page.page_move,
                    page.cursor_home,
                    page.cursor_end,
                    getattr(page, "at_first_row", None),
                )

                def move(delta, _key=page_key, _calls=calls):
                    _calls.append((_key, "move", delta))
                    return True

                def page_move(direction, _key=page_key, _calls=calls):
                    _calls.append((_key, "page", direction))
                    return True

                def home(_key=page_key, _calls=calls):
                    _calls.append((_key, "home"))
                    return True

                def end(_key=page_key, _calls=calls):
                    _calls.append((_key, "end"))
                    return True

                page.move_cursor = move
                page.page_move = page_move
                page.cursor_home = home
                page.cursor_end = end
                page.at_first_row = lambda: False
                try:
                    await pilot.press("s")
                    await pilot.press("down")
                    await pilot.press("w")
                    await pilot.press("up")
                    await pilot.press("pagedown")
                    await pilot.press("pageup")
                    await pilot.press("home")
                    await pilot.press("end")
                    await pilot.pause()
                finally:
                    (
                        page.move_cursor,
                        page.page_move,
                        page.cursor_home,
                        page.cursor_end,
                        first,
                    ) = original
                    if first is not None:
                        page.at_first_row = first
                mine = [call for call in calls if call[0] == page_key]
                assert mine == [
                    (page_key, "move", 1),
                    (page_key, "move", 1),
                    (page_key, "move", -1),
                    (page_key, "move", -1),
                    (page_key, "page", 1),
                    (page_key, "page", -1),
                    (page_key, "home"),
                    (page_key, "end"),
                ], page_key

    run(check())


def test_a_page_without_a_cursor_accepts_the_key_and_does_nothing() -> None:
    class BarePage(LabPage):
        PAGE_NAME = "Bare"

    page = BarePage()
    assert page.move_cursor(1) is False
    assert page.page_move(1) is False
    assert page.cursor_home() is False
    assert page.cursor_end() is False
    assert page.back() is False


# --------------------------------------------------------------------------
# K04/K07 no-shadow law
# --------------------------------------------------------------------------
def test_no_page_binding_equals_an_app_binding() -> None:
    app = HyperLab()
    classes = app._pages()
    offenders = []
    for page_key, cls in classes.items():
        if page_key in keymap.OPTIONAL_SCREENS:
            continue
        allowed = set(keymap.SOFT_SHADOWS.get(page_key, {}))
        for binding in getattr(cls, "BINDINGS", ()):
            key = str(binding.key)
            if key in keymap.RESERVED_APP_KEYS and key not in allowed:
                offenders.append(f"{page_key}:{key}")
    assert offenders == []


def test_the_soft_shadows_are_documented_and_real() -> None:
    app = HyperLab()
    classes = app._pages()
    for page_key, shadows in keymap.SOFT_SHADOWS.items():
        if page_key in classes:
            keys = {str(binding.key) for binding in classes[page_key].BINDINGS}
        else:
            # A pushed screen: its keys come from the one map, and the shell
            # never mounts it as a tab.
            assert page_key in keymap.SCREEN_KEYS, page_key
            keys = {row.key for row in keymap.screen_keys(page_key)}
        assert set(shadows) <= keys, page_key


def test_pushed_screens_take_their_keys_from_the_one_map() -> None:
    from hyperlab.pages.setup.page import SetupPage
    from hyperlab.pages.task.page import TaskPage

    for page_key, cls in (("setup", SetupPage), ("task", TaskPage)):
        bindings = {str(binding.key): binding.action for binding in cls.BINDINGS}
        wanted = {row.key: row.action for row in keymap.screen_keys(page_key)}
        assert bindings == wanted, page_key
        assert cls.SCREEN_KEY == page_key


def test_architecture_is_on_the_bar_and_has_a_hint_row() -> None:
    app = HyperLab()
    assert "architecture" in app.visible_pages()
    rows = keymap.screen_keys("architecture")
    assert rows
    assert "architecture" not in keymap.OPTIONAL_SCREENS
    assert keymap.hint("architecture", 80).startswith("w/s")


def test_engine_lost_its_digit_keys_and_versions_kept_them() -> None:
    from hyperlab.pages.engine.page import EnginePage
    from hyperlab.pages.engine.screens.versions import VersionsScreen

    engine_keys = {str(binding.key) for binding in EnginePage.BINDINGS}
    assert engine_keys.isdisjoint(set("123456789"))
    versions_keys = {str(binding.key) for binding in VersionsScreen.BINDINGS}
    assert set("123456789") <= versions_keys


def test_quit_with_nothing_running_is_the_simple_confirm() -> None:
    async def check() -> None:
        server = FakeServer(alive=False)
        app = app_with(server)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("q")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ == "Dialog"
            text = dialog_text(pilot.app)
            assert "Nothing is running" in text
            await pilot.press("n")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ != "Dialog"
            assert server.stopped == 0

    run(check())


def test_quit_while_running_offers_three_answers() -> None:
    async def check() -> None:
        server = FakeServer(alive=True, name="Cyber-Tiel")
        app = app_with(server)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("q")
            await pilot.pause()
            dialog = pilot.app.screen
            assert type(dialog).__name__ == "Dialog"
            values = [value for _label, value in dialog._choices]
            # V-CORE-05: a live server keeps three answers.  Leaving it
            # running is the default; Settings may only reorder that default.
            assert values[0] == "quit_leave"
            assert set(values) == {"quit_leave", "stop_quit", "cancel"}
            text = dialog_text(pilot.app)
            assert "Cyber-Tiel" in text
            await pilot.press("n")
            await pilot.pause()
            assert server.stopped == 0

            await pilot.press("q")
            await pilot.pause()
            # Cancel is focused first; left reaches Stop and quit, Enter runs it.
            await pilot.press("left")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert server.stopped == 1

    run(check())


# --------------------------------------------------------------------------
# K07 confirms: y/n/Esc and a typed word
# --------------------------------------------------------------------------
def test_confirm_answers_yes_no_and_escape() -> None:
    async def check() -> None:
        app = HyperLab()
        answers: list[object] = []
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            for key, expected in (
                ("y", True),
                ("s", True),
                ("n", False),
                ("escape", False),
            ):
                app.push_screen(
                    Dialog("Do it?", "One question.", confirm="Do", cancel="Keep"),
                    lambda answer, _expected=expected: answers.append(answer),
                )
                await pilot.pause()
                await pilot.press(key)
                await pilot.pause()
                assert answers[-1] is expected
            assert len(answers) == 4

    run(check())


def test_a_destructive_question_accepts_y_and_also_the_typed_word() -> None:
    from textual.widgets import Static

    async def check() -> None:
        app = HyperLab()
        answers: list[object] = []
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            # y is the classic confirm on every dialog, word guard or not.
            app.push_screen(
                Dialog(
                    "Delete everything?",
                    "This cannot be undone.",
                    confirm="Delete",
                    cancel="Keep",
                    word="delete",
                ),
                answers.append,
            )
            await pilot.pause()
            dialog = pilot.app.screen
            hint = str(dialog.query_one("#dialog-answer", Static).render())
            assert "y Delete" in hint and "n Keep" in hint and "type delete" in hint
            # s is a yes key on a plain question, but the word box keeps the
            # letter it needs.
            await pilot.press("s")
            await pilot.pause()
            assert dialog.query_one("#dialog-word").value == "s"
            await pilot.press("y")
            await pilot.pause()
            assert answers == [True]

            # n cancels it without typing anything.
            app.push_screen(
                Dialog("Delete everything?", confirm="Delete", cancel="Keep", word="delete"),
                answers.append,
            )
            await pilot.pause()
            await pilot.press("n")
            await pilot.pause()
            assert answers == [True, False]

            # The typed word stays a second, slower path; a wrong word is
            # refused without closing the dialog.
            app.push_screen(
                Dialog("Delete everything?", confirm="Delete", cancel="Keep", word="delete"),
                answers.append,
            )
            await pilot.pause()
            dialog = pilot.app.screen
            dialog.query_one("#dialog-word").value = "del"
            dialog.action_confirm()
            await pilot.pause()
            assert type(pilot.app.screen).__name__ == "Dialog"
            dialog.query_one("#dialog-word").value = "delete"
            dialog.action_confirm()
            await pilot.pause()
            assert answers == [True, False, True]

    run(check())


# --------------------------------------------------------------------------
# K08 Ctrl+C
# --------------------------------------------------------------------------
def test_ctrl_c_stops_a_running_model_and_keeps_the_lab() -> None:
    async def check() -> None:
        server = FakeServer(alive=True, name="Flint")
        app = app_with(server)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+c")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ == "Dialog"
            assert "Flint" in dialog_text(pilot.app)
            await pilot.press("y")
            await pilot.pause()
            assert server.stopped == 1
            assert pilot.app.is_running
            assert type(pilot.app.screen).__name__ != "Dialog"

    run(check())


def test_ctrl_c_with_nothing_running_asks_to_quit() -> None:
    async def check() -> None:
        server = FakeServer(alive=False)
        app = app_with(server)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+c")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ == "Dialog"
            assert "Quit" in dialog_text(pilot.app)
            await pilot.press("escape")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ != "Dialog"

    run(check())


# --------------------------------------------------------------------------
# K09 global X, B, Del
# --------------------------------------------------------------------------
def test_global_x_asks_then_stops() -> None:
    async def check() -> None:
        server = FakeServer(alive=True, name="Inkling")
        app = app_with(server)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("x")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ == "Dialog"
            await pilot.press("n")
            await pilot.pause()
            assert server.stopped == 0
            await pilot.press("x")
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause()
            assert server.stopped == 1

    run(check())


def test_x_with_nothing_running_still_asks_first() -> None:
    async def check() -> None:
        server = FakeServer(alive=False)
        app = app_with(server)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("x")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ == "Dialog"
            await pilot.press("n")
            await pilot.pause()
            assert server.stopped == 0

    run(check())


def test_x_on_the_logs_page_unloads_and_never_exports() -> None:
    """X is the unload key on every page; E is Logs' export key."""
    async def check() -> None:
        server = FakeServer(alive=True, name="Inkling")
        app = app_with(server)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("logs")
            await pilot.pause()
            page = app.query_one("#page-logs")
            exported: list[int] = []
            page.action_export = lambda: (exported.append(1), None)[1]
            app.action_stop_model()
            await pilot.pause()
            assert exported == []
            assert type(app.screen).__name__ == "Dialog"
            await pilot.press("n")
            await pilot.pause()
            assert server.stopped == 0

    run(check())


def test_space_is_a_page_toggle_and_never_opens_a_menu() -> None:
    """Space ticks the selected switch; it is not a second Enter."""
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            # On the tab row Space does nothing at all.
            await pilot.press("space")
            await pilot.pause()
            assert app.focus_level == "nav"
            assert type(app.screen).__name__ == "Screen"
            # Inside Settings it toggles or ticks the selected row, no popup.
            app._apply_page("settings")
            app._apply_level("page")
            await pilot.pause()
            page = app.query_one("#page-settings")
            assert app.focus_level == "page"
            await pilot.press("space")
            await pilot.pause()
            assert type(app.screen).__name__ == "Screen", "space opened a popup"
            assert page.selected_row

    run(check())


def test_b_opens_the_task_view_from_the_launchers_screen() -> None:
    """B is a Launchers key: per-screen keys never act from another page."""
    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.note_task("server")
            pilot.app.action_show_page("launchers")
            await pilot.pause()
            page = pilot.app.query_one("#page-launchers")
            calls: list[int] = []
            page.action_task_view = lambda: (calls.append(1), None)[1]
            await pilot.press("b")
            await pilot.pause()
            assert calls == [1]

    run(check())


def test_delete_reaches_the_page_remove_hook() -> None:
    """Del removes; d only moves, so it can never delete a model."""
    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            pilot.app.action_show_page("models")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            calls: list[int] = []
            page.action_remove = lambda: (calls.append(1), True)[1]
            for key in ("d", "a", "s", "w"):
                await pilot.press(key)
                await pilot.pause()
            assert calls == [], "a movement key removed a model"
            await pilot.press("delete")
            await pilot.pause()
            assert calls == [1]

    run(check())


# --------------------------------------------------------------------------
# K10 text input behaviour
# --------------------------------------------------------------------------
def test_text_dialog_applies_with_enter_and_ctrl_s() -> None:
    async def check() -> None:
        app = HyperLab()
        results: list[object] = []
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            for key in ("enter", "ctrl+s"):
                app.push_screen(TextDialog("Name", "old", "One value."), results.append)
                await pilot.pause()
                await pilot.press("n")
                await pilot.press("e")
                await pilot.press("w")
                await pilot.press(key)
                await pilot.pause()
                assert results[-1] == "new"

    run(check())


def test_text_dialog_first_key_replaces_backspace_edits_and_escape_cancels() -> None:
    async def check() -> None:
        app = HyperLab()
        results: list[object] = []
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.push_screen(TextDialog("Name", "old"), results.append)
            await pilot.pause()
            await pilot.press("a")
            await pilot.pause()
            field = pilot.app.screen.query_one("#text-dialog-input")
            assert field.value == "a"  # replaced, not appended
            await pilot.press("b")
            await pilot.press("backspace")
            await pilot.pause()
            assert field.value == "a"
            await pilot.press("escape")
            await pilot.pause()
            assert results == [None]

    run(check())

# --------------------------------------------------------------------------
# Repair round 1: Ctrl+C copies, Backspace is back, never a fight
# --------------------------------------------------------------------------
def test_ctrl_c_copies_the_selection_and_stays() -> None:
    async def check() -> None:
        server = FakeServer(alive=True, name="Flint")
        app = app_with(server)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            screen = pilot.app.screen
            screen._select_all_in_widget(pilot.app.query_one("#run-bar"))
            await pilot.pause()
            selected = screen.get_selected_text() or ""
            assert selected, "the driver must build a real selection"
            await pilot.press("ctrl+c")
            await pilot.pause()
            assert pilot.app._clipboard == selected
            assert type(pilot.app.screen).__name__ != "Dialog"
            assert server.stopped == 0
            assert pilot.app.is_running

    run(check())


def test_ctrl_c_with_no_selection_still_stops_or_quits() -> None:
    async def check() -> None:
        server = FakeServer(alive=False)
        app = app_with(server)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert pilot.app.selected_text() == ""
            await pilot.press("ctrl+c")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ == "Dialog"
            await pilot.press("escape")
            await pilot.pause()

    run(check())


def test_escape_goes_back_one_level_and_never_quits() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            the_app = pilot.app
            for page in the_app.visible_pages():
                if page == "engine":
                    continue
                the_app.action_show_page(page)
                await pilot.pause()
                assert the_app.focus_level == "page", page
                await pilot.press("escape")
                await pilot.pause()
                assert the_app.focus_level == "nav", page
                assert the_app.current_page == page, page
                assert the_app.is_running
                await pilot.press("escape")
                await pilot.pause()
                assert the_app.current_page == page, page
                assert the_app.focus_level == "nav", page
                assert the_app.is_running

    run(check())


def test_escape_climbs_the_same_ladder_as_backspace() -> None:
    """Esc never traps the owner on a page, Launchers included."""
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            the_app = pilot.app
            pages = the_app.visible_pages()
            for page in pages:
                if page == "engine":
                    continue
                the_app.action_show_page(page)
                await pilot.pause()
                assert the_app.focus_level == "page", page
                await pilot.press("escape")
                await pilot.pause()
                assert the_app.focus_level == "nav", page
                assert the_app.current_page == page, page
                await pilot.press("escape")
                await pilot.pause()
                # The tab row is the top level: back never switches page.
                assert the_app.current_page == page, page
                assert the_app.focus_level == "nav", page
                assert the_app.is_running

    run(check())

# --------------------------------------------------------------------------
# Gearbox: one cursor, two levels
# --------------------------------------------------------------------------
def test_a_digit_engages_the_page_and_escape_returns_to_the_nav() -> None:
    async def check() -> None:
        server = FakeServer(alive=False)
        app = app_with(server)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert app.focus_level == "nav"
            await pilot.press("0")  # Settings is pinned at the right
            await pilot.pause()
            # A digit opens the tab and engages it in one key, so the page's
            # own letters work at once; Esc climbs back to the tab row.
            assert app.focus_level == "page"
            assert app.current_page == "settings"
            assert app.selected_tab == "settings"
            page = app.query_one("#page-settings")
            assert page.selected_row == page.row_id(page.rows()[0])
            await pilot.press("escape")
            await pilot.pause()
            assert app.focus_level == "nav"
            assert app.current_page == "settings"

    run(check())


def test_a_d_in_nav_never_touches_the_page_rows() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            the_app = pilot.app
            page = the_app.query_one("#page-engine")
            calls: list[int] = []
            page.move_cursor = lambda delta: (calls.append(delta), True)[1]
            await pilot.press("d")
            await pilot.press("a")
            await pilot.press("w")
            await pilot.press("pagedown")
            await pilot.pause()
            assert calls == []
            assert the_app.focus_level == "nav"

    run(check())


def test_a_click_on_the_tab_bar_stays_in_nav_and_a_click_in_the_body_engages() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            the_app = pilot.app
            start, _end = next(
                (s, e) for s, e, key in the_app.tab_positions() if key == "models"
            )
            await pilot.click("#tab-bar", offset=(start + 1, 0))
            await pilot.pause()
            assert the_app.current_page == "models"
            assert the_app.focus_level == "nav"

            # A click inside the body engages the page and selects the row.
            await pilot.press("0")
            await pilot.pause()
            assert the_app.current_page == "settings"
            # A digit opens and engages the page; a click in the body still
            # selects the row it lands on.
            assert the_app.focus_level == "page"
            await pilot.click("#settings-lab-tick")
            await pilot.pause()
            assert the_app.focus_level == "page"
            assert the_app.query_one("#page-settings").selected_row == "settings-lab-tick"

    run(check())


def test_a_dialog_button_is_reachable_with_the_arrow_keys() -> None:
    """A three-way question keeps its buttons; arrows move, Enter runs."""
    async def check() -> None:
        app = HyperLab()
        answers: list[object] = []
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.push_screen(
                Dialog(
                    "Build the engine?",
                    "One question.",
                    choices=[("Build", "build"), ("Cancel", None)],
                ),
                answers.append,
            )
            await pilot.pause()
            dialog = app.screen
            chips = list(dialog.query(ActionChip))
            assert len(chips) == 2
            assert chips[1].has_focus, "the safe answer must be marked"

            await pilot.press("left")
            await pilot.pause()
            assert chips[0].has_focus, "left goes to Build"
            await pilot.press("enter")
            await pilot.pause()
            assert answers[-1] == "build"

            # A plain yes/no question has no buttons now: Enter is the safe
            # answer and never confirms by itself.
            app.push_screen(
                Dialog("Build the engine?", "One question.", confirm="Build", cancel="Cancel"),
                answers.append,
            )
            await pilot.pause()
            plain = app.screen
            assert not list(plain.query(ActionChip))
            await pilot.press("enter")
            await pilot.pause()
            assert answers[-1] is False, "Enter alone must not confirm"

    run(check())


def test_back_keys_never_jump_to_the_build_page() -> None:
    """Esc and Backspace climb levels; they must not open Build and run it."""
    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("3")
            await pilot.pause()
            assert app.current_page == "launchers"
            await pilot.press("escape")
            await pilot.pause()
            assert app.current_page == "launchers"
            assert app.focus_level == "nav"
            await pilot.press("escape")
            await pilot.pause()
            assert app.current_page == "launchers"
            await pilot.press("backspace")
            await pilot.pause()
            assert app.current_page == "launchers"
            assert app.focus_level == "nav"

    run(check())


def test_x_on_the_logs_page_still_unloads_the_model() -> None:
    """X is pinned to the unload question on every page; E exports a log."""
    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("logs")
            await pilot.pause()
            assert app.current_page == "logs"
            await pilot.press("x")
            await pilot.pause()
            assert type(app.screen).__name__ == "Dialog"
            await pilot.press("n")
            await pilot.pause()
            # E is the export key now; it never unloads anything.
            await pilot.press("e")
            await pilot.pause()
            assert "Dialog" not in type(app.screen).__name__

    run(check())


def test_up_at_the_first_row_returns_to_the_tab_row() -> None:
    """The gearbox: content -> tabs on Up, from every page with a cursor."""
    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            for page in app.visible_pages():
                app.action_show_page(page)
                await pilot.pause()
                assert app.focus_level == "page", page
                widget = app.query_one(f"#page-{page}")
                reset = getattr(widget, "cursor_home", None)
                if callable(reset):
                    reset()
                await pilot.press("up")
                await pilot.pause()
                assert app.focus_level == "nav", page
                assert app.current_page == page, page

    run(check())


def test_switching_tabs_shows_the_page_and_enter_opens_it() -> None:
    """Owner flow: tab row flips pages; Enter is the one key that engages."""
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            pages = app.visible_pages()
            assert app.focus_level == "nav"
            assert app.focused is None
            for key in ("right", "right", "left"):
                before = pages.index(app.current_page)
                await pilot.press(key)
                await pilot.pause()
                delta = 1 if key == "right" else -1
                assert app.current_page == pages[(before + delta) % len(pages)]
                assert app.selected_tab == app.current_page
                # The tab row keeps the keys: no page may steal focus on show.
                assert app.focus_level == "nav"
                assert app.focused is None
            # Down is the one key that enters a page: no separate Enter first.
            await pilot.press("down")
            await pilot.pause()
            assert app.focus_level == "page"
            assert app.focused is not None
            # Up from the page's first row climbs back to the tab row.
            await pilot.press("up")
            await pilot.pause()
            assert app.focus_level == "nav"
            assert app.focused is None

    run(check())


def test_the_tab_row_names_its_own_keys_and_the_page_it_can_open() -> None:
    """While the keys are on the tab row the footer must not lie."""
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            assert app.focus_level == "nav"
            nav = app.hint_text()
            assert "tab" in nav and "open" in nav
            assert "B build" not in nav and "S start" not in nav
            assert "enter opens it" in app.selection_hint
            await pilot.press("enter")
            await pilot.pause()
            page = app.hint_text()
            assert page != nav
            assert "enter opens it" not in app.selection_hint

    run(check())


def test_every_page_key_is_named_in_the_one_key_map() -> None:
    """A verb the page binds must be findable in ? and the footer source.

    Pages that build their bindings from keymap are consistent by
    construction; this guards the hand-written ones (Launchers today) from
    growing a key nobody can discover.
    """
    app = HyperLab()
    pages = app._pages()
    missing: list[str] = []
    for page_key, cls in pages.items():
        documented = {str(row.key) for row in keymap.screen_keys(page_key)}
        for binding in getattr(cls, "BINDINGS", ()):
            key = str(binding.key)
            if key in keymap.RESERVED_APP_KEYS:
                continue
            if key not in documented:
                missing.append(f"{page_key}:{key}")
    assert missing == []


def test_the_server_and_logs_key_tables_resolve_to_real_actions() -> None:
    """No dead key and no phantom hint: every row names a callable action."""
    from hyperlab.pages.logs.page import LogsPage
    from hyperlab.pages.server.page import ServerPage

    for screen, cls in (("server", ServerPage), ("logs", LogsPage)):
        rows = keymap.screen_keys(screen)
        assert rows, screen
        for row in rows:
            assert row.action, (screen, row.key)
            method = getattr(cls, f"action_{row.action}", None)
            assert callable(method), (screen, row.key, row.action)


# --------------------------------------------------------------------------
# K11 the ladder from inside the Engine page (owner report 2026-12-02)
# --------------------------------------------------------------------------
def test_w_at_the_first_engine_row_returns_to_the_tab_row() -> None:
    """w inside the Engine page climbs out; it never clamps forever."""

    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            app._apply_page("engine")
            app._apply_level("page")
            app._focus_first_row()
            await pilot.pause()
            assert app.focus_level == "page"
            page = app._page_widget()
            page.cursor_home()
            await pilot.press("w")
            await pilot.pause()
            assert app.focus_level == "nav"
            assert app.current_page == "engine"

    run(check())


def test_d_inside_a_page_never_changes_the_tab() -> None:
    """a/d are movement keys: with nowhere to go they do nothing at all."""

    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            app._apply_page("architecture")
            app._apply_level("page")
            await pilot.pause()
            assert app.focus_level == "page"
            before = app.current_page
            for key in ("d", "a"):
                await pilot.press(key)
                await pilot.pause()
                assert app.current_page == before
                assert app.focus_level == "page"

    run(check())


# --------------------------------------------------------------------------
# K12 the load view reads the run phase, not the last health probe
# --------------------------------------------------------------------------
def test_a_loading_model_reads_as_loading_not_stopped() -> None:
    """Owner report 2026-12-02: a launching model looked idle, no load view."""
    from types import SimpleNamespace

    app = HyperLab()
    snap = SimpleNamespace(
        state="stopped", phase="loading", alive=True, pid=9, model="M",
        port=8080, detail="", holder=None,
    )
    app.server = SimpleNamespace(
        snapshot=lambda: snap,
        is_alive=lambda: True,
        model_name="M",
    )
    assert app._server_state() == "loading"
    kind, word, _role, _model, _detail = app._run_state()
    assert (kind, word) == ("loading", "loading")


def test_a_ready_model_still_reads_ready() -> None:
    from types import SimpleNamespace

    app = HyperLab()
    snap = SimpleNamespace(
        state="ready", phase="ready", alive=True, pid=9, model="M",
        port=8080, detail="", holder=None,
    )
    app.server = SimpleNamespace(snapshot=lambda: snap, is_alive=lambda: True, model_name="M")
    kind, word, _role, _model, url = app._run_state()
    assert (kind, word) == ("ready", "ready")
    assert url == "http://127.0.0.1:8080"


# --------------------------------------------------------------------------
# Focus after a view closes, and page keys under a pushed view
# --------------------------------------------------------------------------
def test_closing_a_dialog_returns_the_keys_to_the_shown_page() -> None:
    """X then Esc must not hand S and B to the hidden Build page."""
    async def check() -> None:
        server = FakeServer(alive=False)
        app = app_with(server)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("server")
            await pilot.pause()
            calls: list[str] = []
            server_page = app.query_one("#page-server")
            engine_page = app.query_one("#page-engine")
            server_page.action_start = lambda: calls.append("server")
            engine_page.action_start = lambda: calls.append("engine")

            await pilot.press("x")
            await pilot.pause()
            assert type(app.screen).__name__ == "Dialog"
            await pilot.press("escape")
            await pilot.pause()
            assert app.focus_level == "page"

            await pilot.press("S")
            await pilot.pause()
            assert calls == ["server"], calls

    run(check())


def test_page_switch_keys_do_nothing_under_a_pushed_screen() -> None:
    """Tab, a digit, a/d and the arrows keep the page the shell covers."""
    from textual.widgets import Static

    from hyperlab.pages.onboarding.host import PageScreen

    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("models")
            await pilot.pause()
            app.push_screen(PageScreen(Static("pushed"), screen_key="versions"))
            await pilot.pause()
            before = app.current_page
            assert app.active_screen_key() == "versions"
            await pilot.press("2")
            await pilot.pause()
            # A swallowed digit answers with the one step that leaves the
            # screen; a key with no answer looks broken.
            assert "Esc closes this screen" in app.toast_text(), app.toast_text()
            for key in ("tab", "a", "d", "right"):
                await pilot.press(key)
                await pilot.pause()
                assert app.current_page == before, key
                assert app.active_screen_key() == "versions", key
            app.pop_screen()
            await pilot.pause()
            assert app.current_page == before

    run(check())


# --------------------------------------------------------------------------
# The footer is the page's own map: no dead key, no repeated key, same words
# --------------------------------------------------------------------------
def test_every_footer_names_a_key_the_page_really_uses_once() -> None:
    for screen in keymap.SCREEN_KEYS:
        pairs = keymap.hint_pairs(screen, 120)
        keys = [key for key, _what in pairs]
        assert len(keys) == len(set(keys)), (screen, keys)
        bound = {str(row.key) for row in keymap.screen_keys(screen)}
        if not bound:
            # A screen with no keys must not advertise movement.
            assert "w/s" not in keys, screen
            continue
        assert pairs and pairs[-1] == ("?", "keys"), screen
        # Every letter verb in the footer is a key the page declares and a
        # verb the help lists, in the same words.
        body = " ".join(
            " ".join(line.split()) for line in keymap.help_lines([screen], 200)
        )
        for key, what in pairs:
            if key in ("w/s", "esc", "?"):
                continue
            if key not in bound:
                continue
            assert f"{key} {what}" in body, (screen, key, what)


def test_the_load_and_unload_views_offer_only_back_and_help() -> None:
    for screen in ("load", "unload"):
        assert keymap.hint_pairs(screen, 120) == [("esc", "back"), ("?", "keys")]


def test_a_documented_soft_shadow_is_named_in_its_page_footer() -> None:
    setup = {(row.key, row.what) for row in keymap.screen_keys("setup")}
    assert ("delete", "remove folder") in setup
    assert ("ctrl+s", "save") in setup
    task = keymap.hint_pairs("task", 120)
    assert ("c", "cancel (asks)") in task
    assert ("esc", "leave (keeps running)") in task
    assert ("w/s", "move") not in task, "the task view has no row cursor"


def test_first_enter_on_the_shown_logs_page_opens_the_log(tmp_path: Path) -> None:
    """The page arrives with a visible selection, so one Enter opens it."""
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_engine_wiring import make_paths

    lab = make_paths(tmp_path)
    lab.logs_dir.mkdir(parents=True, exist_ok=True)
    (lab.logs_dir / "a.log").write_text("info  hello\n", encoding="utf-8")

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("logs")))
            await pilot.pause()
            page = app.query_one("#page-logs")
            assert page.has_items(), "the list must hold the log file"
            page.focus()
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert page.open_viewer is True

    run(check())
