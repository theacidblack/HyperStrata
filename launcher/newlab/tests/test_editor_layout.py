"""The editor's one full-width list and the arch matrix that fills it.

Fails on revert: one list, three columns, one context line, no summary or help
line, the fixed group order, every flag drawn once, the reasons on refused
rows, the picture rule, and the footer keys that must really exist.
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

import pytest
from rich.text import Text
from textual.coordinate import Coordinate
from textual.widgets import DataTable

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog, keymap, platform  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.editor import layout  # noqa: E402
from hyperlab.pages.editor.panels.flag_list.panel import FlagListPanel  # noqa: E402
from hyperlab.services import flags as flag_service  # noqa: E402
from hyperlab.services import models  # noqa: E402
from hyperlab.services import runconfig  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402


def make_lab(tmp: Path) -> catalog.LabPaths:
    home = tmp / "lab"
    dev = tmp / "dev"
    home.mkdir(parents=True, exist_ok=True)
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=tmp / "repo-models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=dev / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "docs" / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
    )


def seed(tmp: Path, family: str = "qwen35moe", **kwargs) -> tuple[catalog.LabPaths, dict]:
    lab = make_lab(tmp)
    write_gguf(tmp / "models" / f"{family}.gguf", family, **kwargs)
    models.scan_folder(lab, str(tmp / "models"))
    return lab, models.load_rows(lab).rows[0]


async def open_editor(pilot, lab) -> object:  # noqa: ANN001 - a Textual pilot
    page = pilot.app.query_one("#page-models")
    row = models.load_rows(lab).rows[0]
    page.open_editor(str(row["id"]))
    for _ in range(100):
        try:
            editor = pilot.app.query_one("#page-editor")
            host = pilot.app.query_one("#page-host")
            if host.current == "page-editor" and list(editor.query(FlagListPanel)):
                return page
        except Exception:  # noqa: BLE001 - the editor mounts on first use
            pass
        await pilot.pause(0.02)
    return page


def editor_panel(pilot):  # noqa: ANN001 - a Textual pilot
    return pilot.app.query_one("#page-editor").query_one(FlagListPanel)


def assert_on_screen(app, columns: int, rows: int) -> None:  # noqa: ANN001
    for widget in app.screen.walk_children():
        if not widget.display:
            continue
        region = widget.region
        if region.width == 0 and region.height == 0:
            continue
        assert region.x >= 0 and region.y >= 0, f"{widget} starts outside the screen"
        assert region.right <= columns, f"{widget} leaves the right edge"
        assert region.bottom <= rows, f"{widget} leaves the bottom edge"


# --------------------------------------------------------------------------
# One list, three columns, one context line
# --------------------------------------------------------------------------
@pytest.mark.parametrize("size", [(80, 24), (120, 36), (160, 48)])
def test_the_editor_draws_one_full_width_list(tmp_path: Path, size) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=size) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            panels = list(editor.query(FlagListPanel))
            assert len(panels) == 1, "the page mounts exactly one list"
            table = editor.query_one("#editor-flags", DataTable)
            assert table.region.width > 0
            assert table.region.width >= (size[0] - 8)
            # The value column carries the row's state; it stays at 80 too.
            assert len(table.columns) == 3
            assert str(table.get_row_at(1)[1]).strip(), "the VALUE column is empty"
            assert_on_screen(pilot.app, *size)

    asyncio.run(check())


def test_the_editor_has_no_summary_or_separate_help_line(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path, nextn=1)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            assert not editor.query("#editor-summary")
            assert not editor.query("#editor-help")
            panel = editor.query_one(FlagListPanel)
            assert panel.title == "Model editor"
            state_widget = editor.query_one("#editor-state")
            assert state_widget.display is True
            state = str(state_widget.render())
            assert "\n" not in state, "the context is one line"
            assert _row_name(lab) in state

    asyncio.run(check())


def test_the_editor_says_how_many_rows_are_below_at_80x24(tmp_path: Path) -> None:
    """The list is far taller than the window and draws no scrollbar."""
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(80, 24)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            # The page no longer hides the shell's window; the table has no
            # scrollbar of its own to take its place.
            assert getattr(editor, "hides_scroll_hint", False) is False
            pilot.app._sync_selection_hint()
            hint = pilot.app.query_one("#hint-row")
            assert hint.display is True
            assert "below" in str(hint.render())

    asyncio.run(check())


def _row_name(lab) -> str:  # noqa: ANN001
    return str(models.load_rows(lab).rows[0].get("name") or "")


def test_the_list_has_the_three_required_columns(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            table = pilot.app.query_one("#editor-flags", DataTable)
            labels = [
                str(column.label.plain).replace(" ", "")
                for column in table.columns.values()
            ]
            assert labels == ["FLAG", "VALUE", "WHATITDOES"]

    asyncio.run(check())


def test_every_visible_row_has_a_description(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            assert panel.rows, "the list has rows"
            for item in panel.rows:
                assert str(item.description).strip(), f"{item.key} has no sentence"
            assert len(panel.keys) - panel.keys.count(None) == len(panel.rows)

    asyncio.run(check())


def test_groups_follow_the_reading_order_and_have_one_spacer(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            seen: list[str] = []
            for item in panel.rows:
                if not seen or seen[-1] != item.group:
                    seen.append(item.group)
            assert seen == [group for group in layout.LIST_GROUP_ORDER if group in seen]
            assert seen == list(layout.BASIC_GROUPS) + ["ADVANCED"]
            assert "EXPERIMENTAL" not in seen
            # Exactly one spacer between two drawn groups, never after the last.
            group_starts = [
                index
                for index, kind in enumerate(panel.kinds)
                if kind == "header"
            ]
            assert len(group_starts) == len(seen)
            for group, index in list(zip(seen, group_starts))[1:]:
                assert panel.kinds[index - 1] == "spacer"
            assert panel.kinds[-1] == "row"
            # One ADVANCED word, not a divider and a header one line apart.
            assert "divider" not in panel.kinds
            table = pilot.app.query_one("#editor-flags", DataTable)
            labels = [
                str(table.get_row_at(index)[0])
                for index in group_starts
            ]
            assert labels.count("ADVANCED") == 1
            assert not any("----------" in label for label in labels)
            # The purpose sentence lives in the wide column, whole.  A head
            # that puts it in VALUE is cut at 120 ("what the model reads and h").
            for group, index in zip(seen, group_starts):
                assert str(table.get_row_at(index)[2]) == layout.GROUP_PURPOSE[group]
            # A capability note is drawn under the rows it explains and is
            # not selectable.
            note_rows = [
                index for index, kind in enumerate(panel.kinds) if kind == "note"
            ]
            assert note_rows, "the DRAFTER note is computed and never drawn"
            assert any(
                "draft file" in str(table.get_row_at(index)[2])
                for index in note_rows
            )
            for index in note_rows:
                assert panel.keys[index] is None

    asyncio.run(check())


def test_first_cursor_row_is_in_model(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            item = panel.current_entry()
            assert item is not None
            assert item.group == "MODEL"
            assert panel.kinds[pilot.app.query_one("#editor-flags", DataTable).cursor_row] == "row"

    asyncio.run(check())


def test_cursor_skips_headers_spacers_and_the_divider(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            table = pilot.app.query_one("#editor-flags", DataTable)
            assert panel.select_key("mmproj")
            model_row = table.cursor_row
            assert panel.move_cursor(1)
            assert table.cursor_row == model_row + 3, "the spacer and header are skipped"
            item = panel.current_entry()
            assert item is not None and item.group == "CONTEXT"

    asyncio.run(check())


def test_arrow_keys_never_rest_on_a_header_spacer_or_note(tmp_path: Path) -> None:
    """Down and Up must skip the group head, the spacer and the note row.

    The table's own cursor keys land on every line; a blank line under the
    cursor has no value, no sentence and no action, so the panel redirects it
    to the next real row in the direction of travel.
    """
    lab, _row = seed(tmp_path, "qwen35moe", nextn=1)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            table = pilot.app.query_one("#editor-flags", DataTable)
            table.focus()
            for _ in range(14):
                await pilot.press("down")
                await pilot.pause()
                index = table.cursor_row
                assert panel.kinds[index] == "row", (index, panel.kinds[index])
                assert panel.keys[index], f"blank row {index} holds the cursor"
                assert panel.current_entry() is not None
            for _ in range(14):
                await pilot.press("up")
                await pilot.pause()
                index = table.cursor_row
                assert panel.kinds[index] == "row", (index, panel.kinds[index])
                assert panel.keys[index], f"blank row {index} holds the cursor"
            await pilot.press("end")
            await pilot.pause()
            assert panel.kinds[table.cursor_row] == "row"
            await pilot.press("home")
            await pilot.pause()
            assert panel.kinds[table.cursor_row] == "row"

    asyncio.run(check())


def test_candidate_picker_fits_80_columns(tmp_path: Path) -> None:
    """The draft and projector list must fit the supported minimum."""
    from hyperlab.pages.editor.picker import CandidateScreen
    from hyperlab.services.models import Candidate

    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(80, 24)) as pilot:
            screen = CandidateScreen(
                "draft",
                [
                    Candidate(
                        path=str(tmp_path / "draft.gguf"),
                        label="draft.gguf",
                        where="same folder",
                        score=1,
                    )
                ],
            )
            pilot.app.push_screen(screen)
            await pilot.pause()
            table = screen.query_one("#picker-table", DataTable)
            assert table.virtual_size.width <= table.size.width
            for widget in pilot.app.screen.walk_children():
                if not widget.display:
                    continue
                if widget.region.width == 0 and widget.region.height == 0:
                    continue
                assert widget.region.right <= 80, f"{widget} leaves the right edge"
                assert widget.region.bottom <= 24, f"{widget} leaves the bottom edge"

    asyncio.run(check())


def test_description_column_is_the_widest_at_120_columns(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            table = pilot.app.query_one("#editor-flags", DataTable)
            widths = [column.width for column in table.columns.values()]
            assert len(widths) == 3
            flag, value, what = widths
            assert what >= 34
            assert what > value
            assert flag < what
            assert 20 <= flag <= 26

    asyncio.run(check())


def test_the_editor_keeps_its_last_rows_for_flags(tmp_path: Path) -> None:
    """No spare sentence row and no scroll row: every saved row is a flag."""
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            panel = editor.query_one(FlagListPanel)
            assert panel.select_key("ctx")
            await pilot.pause()
            item = panel.current_entry()
            assert item is not None
            # The row itself carries the sentence whole; nothing repeats it.
            table = editor.query_one("#editor-flags", DataTable)
            row = table.cursor_row
            what = len(table.columns) - 1
            cell = table.get_cell_at(Coordinate(row, what))
            assert isinstance(cell, Text)
            assert cell.plain == item.description
            theme = getattr(pilot.app, "theme", palette.DEFAULT_THEME)
            assert cell.style == palette.colour(theme, "muted"), (
                "the sentence is grey, under the label"
            )
            # The page's own line stays hidden, so the table owns every row.
            assert not editor.query_one("#editor-status").display

            # A cut path still reaches the one line the shell does keep.
            assert panel.select_key("gguf")
            await pilot.pause()
            hint = editor.selection_hint()
            assert hint.startswith("model file: ")
            assert str(models.load_rows(lab).rows[0]["gguf"]) in hint
            pilot.app._sync_selection_hint()
            assert pilot.app.query_one("#hint-row").display

    asyncio.run(check())


OWNER_EDITOR_FOOTER = [
    ("enter", "edit"),
    ("w/s", "move"),
    ("u", "unset"),
    ("f", "list"),
    ("t", "presets"),
    ("g", "defaults"),
    ("c", "copy"),
    ("S", "save as new"),
    ("ctrl+s", "save"),
    ("R", "run"),
    ("v", "pictures"),
    ("del", "remove"),
    ("esc", "save and back"),
    ("?", "keys"),
]


def test_footer_is_built_from_the_key_table() -> None:
    """The footer is not a second list: it must equal what the key table says.

    A hinted key with no footer row, a footer row with no hinted key, or a
    renamed verb all fail here, so the two cannot drift apart.
    """
    rows = keymap.screen_keys("editor")
    table = {(row.label, row.what) for row in rows}
    hinted = {(row.label, row.what) for row in rows if row.hint}
    footer = set(keymap.EDITOR_FOOTER_PAIRS)
    assert footer <= table, f"footer names keys the page does not bind: {footer - table}"
    assert hinted <= footer, f"hinted keys missing from the footer: {hinted - footer}"
    # The one key the shell owns on every page keeps the same word everywhere.
    assert keymap.hint_pairs("editor")[-1] == ("?", "keys")


def test_footer_names_every_editor_key_once(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            pairs = pilot.app.hint_pairs_now()
            assert pairs == [*keymap.EDITOR_FOOTER_PAIRS, ("?", "keys")]
            assert pairs == OWNER_EDITOR_FOOTER
            text = pilot.app.hint_text()
            for key, _what in pairs:
                found = re.findall(rf"(?<!\S){re.escape(str(key))}(?!\S)", text)
                assert len(found) == 1, f"{key} is advertised {len(found)} times"
            assert not re.search(r"(?<!\S)s save", text)

    asyncio.run(check())


# --------------------------------------------------------------------------
# Every registry flag is drawn exactly once, with a reason when refused
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "family", [("qwen35moe", {"nextn": 1}), ("flint", {}), ("inkling2", {})]
)
def test_every_flag_is_drawn_once_for_each_family(tmp_path: Path, family) -> None:
    name, kwargs = family
    lab, row = seed(tmp_path, name, **kwargs)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            expected = {
                flag.name
                for flag in flag_service.visible_flags(flag_service.arch_for_row(row))
            }
            # The Settings CPU pin is a real engine flag, so the editor shows
            # it; a slot alias is drawn beside --batch; a draft file that the
            # file's own MTP block already owns is not drawn at all.
            expected.add("--cpu-cores")
            if layout.has_mtp_block(row) and models.is_on(row, "draft"):
                expected.discard("--draft-model")
            assert panel.drawn_flag_names() == expected
            keys = [key for key in panel.keys if key]
            assert len(keys) == len(set(keys)), "a row appears twice"
            for item in panel.rows:
                if item.kind == "flag" and not item.ok:
                    assert item.reason, f"{item.key} is refused with no reason"

    asyncio.run(check())


def test_flint_draft_flags_are_drawn_with_the_registry_reason(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path, "flint")
    wanted = {"--draft", "--draft-model", "--draft-vocab", "--batch-mtp"}

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            found = {item.key: item for item in panel.rows if item.key in wanted}
            assert set(found) == wanted
            for item in found.values():
                assert item.group in ("DRAFT", "MTP", "ADVANCED")
                assert item.reason, f"{item.key} has no reason"

    asyncio.run(check())


def test_flint_has_no_arch_group_and_qwen_does(tmp_path: Path) -> None:
    flint_lab, _flint = seed(tmp_path / "flint", "flint")
    qwen_lab, _qwen = seed(tmp_path / "qwen", "qwen35moe", nextn=1)

    async def check() -> None:
        for lab, wanted in ((flint_lab, False), (qwen_lab, True)):
            async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
                await pilot.press("2")
                await pilot.pause()
                await open_editor(pilot, lab)
                await pilot.pause()
                await pilot.pause()
                panel = editor_panel(pilot)
                arch_rows = [item for item in panel.rows if item.group == "ARCH"]
                assert bool(arch_rows) is wanted
                if wanted:
                    assert {item.key for item in arch_rows} == {
                        "preserve_thinking",
                        "--cache-bias",
                        "HYPER_SSM_A_SIGN",
                    }

    asyncio.run(check())


def test_inkling_batch_and_slots_are_refused_in_advanced(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path, "inkling2")

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            for name in ("--batch", "--slots"):
                item = next(entry for entry in panel.rows if entry.key == name)
                assert item.group == "ADVANCED"
                assert "refuses" in item.reason
                assert not item.ok

    asyncio.run(check())


# --------------------------------------------------------------------------
# The arch x field matrix
# --------------------------------------------------------------------------
def test_qwen_takes_mtp_preserve_thinking_and_both_draft_paths(tmp_path: Path) -> None:
    _lab, row = seed(tmp_path, nextn=1)
    row["draft"] = False
    left = {item.key: item for item in layout.left_rows(row)}
    assert "draft" in left
    assert "preserve_thinking" in left
    assert "vision" in left
    assert "draft_model" in left, "MTP off exposes the separate draft file"
    assert layout.draft_file_allowed(row)
    row["draft"] = True
    assert layout.draft_file_allowed(row), "the selector lists a file even when draft is off"
    assert "draft_model" in {item.key for item in layout.left_rows(row)}


def test_flint_hides_draft_and_pictures_with_one_line_each(tmp_path: Path) -> None:
    _lab, row = seed(tmp_path, "flint")
    left = {item.key for item in layout.left_rows(row)}
    assert "draft" in left and "window" in left
    assert "mtp" in left and "ngram" in left
    assert "preserve_thinking" not in left
    assert "vision" not in left and "mmproj" not in left
    notes = layout.left_notes(row, _lab)
    assert notes["DRAFT"] == "no draft head: Flint has none"
    assert notes["MTP"] == "no MTP block: Flint has none"
    assert notes["MODEL"] == "Flint runs text only"


def test_inkling_drafts_from_a_file_only(tmp_path: Path) -> None:
    _lab, row = seed(tmp_path, "inkling2")
    left = {item.key for item in layout.left_rows(row)}
    assert "draft" in left, "the draft head switch stays"
    assert "draft_model" in left, "the file drafter is the only draft path"
    assert "preserve_thinking" not in left
    notes = layout.left_notes(row, _lab)
    assert notes["DRAFT"] == "no draft file chosen; the draft head stays off"
    assert notes["MTP"] == "no MTP block: Inkling 2 has none"


def test_a_flag_missing_from_the_engine_is_shown_unavailable(
    tmp_path: Path, monkeypatch
) -> None:
    lab, row = seed(tmp_path)
    lab.engine_file.parent.mkdir(parents=True, exist_ok=True)
    lab.engine_file.write_bytes(b"fake engine")
    monkeypatch.setattr(
        runconfig, "probe_engine_options", lambda engine: frozenset({"--kv", "--threads"})
    )

    right = layout.right_rows(row, lab)
    entry = next(item for item in right if item.flag.name == "--prompt-cache")
    assert entry.ok is False
    assert entry.reason == (
        "--prompt-cache is not in this engine build; the lab leaves it out"
    )
    assert any(item.flag.name == "--prompt-cache" for item in right), "never dropped"


def test_engine_missing_flag_renders_with_its_reason(
    tmp_path: Path, monkeypatch
) -> None:
    lab, _row = seed(tmp_path)
    lab.engine_file.parent.mkdir(parents=True, exist_ok=True)
    lab.engine_file.write_bytes(b"fake engine")
    monkeypatch.setattr(
        runconfig, "probe_engine_options", lambda engine: frozenset({"--kv"})
    )

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            item = next(entry for entry in panel.rows if entry.key == "--prompt-cache")
            assert not item.ok
            assert "not in this engine build" in item.reason
            assert "not in this engine build" in item.description or item.reason

    asyncio.run(check())


# --------------------------------------------------------------------------
# Pictures: a separate CPU process, never --mmproj in the engine help
# --------------------------------------------------------------------------
def _vision_lab(tmp: Path, exe: bool) -> tuple[catalog.LabPaths, dict]:
    lab = make_lab(tmp)
    write_gguf(tmp / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    mmproj = write_gguf(tmp / "models" / "mmproj-Q8_0.gguf", "clip")
    models.scan_folder(lab, str(tmp / "models"))
    row = models.load_rows(lab).rows[0]
    row["vision"] = True
    row["mmproj"] = str(mmproj)
    models.save_rows(lab, [row])
    row = models.load_rows(lab).rows[0]
    if exe:
        vision = lab.dev_root / "build" / f"hyper-vision{platform.binary_suffix()}"
        vision.parent.mkdir(parents=True, exist_ok=True)
        vision.write_bytes(b"fake vision")
    return lab, row


def test_pictures_on_when_the_vision_binary_and_projector_are_there(
    tmp_path: Path, monkeypatch
) -> None:
    lab, row = _vision_lab(tmp_path, exe=True)
    # The engine's help is irrelevant to pictures: it must not even be asked.
    monkeypatch.setattr(
        runconfig,
        "probe_engine_options",
        lambda engine: pytest.fail("pictures must not probe the engine"),
    )
    state = layout.vision_state(row, lab)
    assert state.available is True
    assert state.value == "on"
    assert state.note == ""
    left = {item.key: item for item in layout.left_rows(row, lab)}
    assert left["vision"].ok is True
    assert left["vision"].value == "on"


def test_pictures_off_with_one_sentence_when_the_vision_binary_is_missing(
    tmp_path: Path, monkeypatch
) -> None:
    lab, row = _vision_lab(tmp_path, exe=False)
    monkeypatch.setattr(
        runconfig,
        "probe_engine_options",
        lambda engine: pytest.fail("pictures must not probe the engine"),
    )
    expected = (
        f"pictures need hyper-vision{platform.binary_suffix()}, which is not built"
    )
    state = layout.vision_state(row, lab)
    assert state.available is False
    assert state.value == "off"
    assert state.note == expected
    left = {item.key: item for item in layout.left_rows(row, lab)}
    assert left["vision"].ok is False
    assert left["vision"].value == "off"
    assert layout.left_notes(row, lab)["MODEL"] == expected


def test_pictures_row_renders_off_with_its_sentence(tmp_path: Path, monkeypatch) -> None:
    lab, _row = _vision_lab(tmp_path, exe=False)
    monkeypatch.setattr(
        runconfig, "probe_engine_options", lambda engine: frozenset({"--kv"})
    )

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            vision = next(item for item in panel.rows if item.key == "vision")
            assert vision.value == "off"
            assert vision.ok is False
            assert "hyper-vision" in vision.reason

    asyncio.run(check())


def test_a_shortened_value_keeps_the_full_text_on_the_row(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(80, 24)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            item = next(entry for entry in panel.rows if entry.key == "gguf")
            assert str(item.value) == str(models.load_rows(lab).rows[0]["gguf"])
            assert panel.select_key("gguf")

    asyncio.run(check())


def test_a_cut_value_is_shown_whole_on_the_one_line_below_the_list(
    tmp_path: Path,
) -> None:
    """At 80 columns a path cannot fit its cell; the page shows it whole."""
    lab, row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(80, 24)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            panel = editor_panel(pilot)
            assert panel.select_key("gguf")
            await pilot.pause()
            editor._update_status()
            status = editor.query_one("#editor-status")
            assert status.display is True
            assert str(row["gguf"]) in str(status.render())
            assert panel.select_key("name")
            await pilot.pause()
            editor._update_status()
            assert editor.query_one("#editor-status").display is False

    asyncio.run(check())


# --------------------------------------------------------------------------
# Labels, values and rows the owner reads
# --------------------------------------------------------------------------
@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
def test_no_label_is_cut_in_the_middle_of_a_word(tmp_path: Path, size) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=size) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            table = pilot.app.query_one("#editor-flags", DataTable)
            for index, item in enumerate(panel._entries):
                if item is None:
                    continue
                cell = str(table.get_row_at(index)[0])
                assert cell == item.label, (item.key, cell, item.label)
                assert "..." not in cell and "\u2026" not in cell, item.label

    asyncio.run(check())


def test_the_model_row_shows_the_file_name_and_keeps_the_whole_path(
    tmp_path: Path,
) -> None:
    lab, row = seed(tmp_path, "flint")

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            item = next(entry for entry in panel.rows if entry.key == "gguf")
            assert str(item.value) == str(row["gguf"]), "the full path is kept"
            assert item.shown == Path(str(row["gguf"])).name, "the cell shows the file"

    asyncio.run(check())


def test_values_read_as_meanings_not_engine_words() -> None:
    assert layout.value_text("0", "--batch") == "one at a time"
    assert layout.value_text("-", "--slots") == "not set; --batch decides"
    assert layout.value_text("-1", "ram_experts") == "auto (the most used)"
    assert layout.value_text("auto", "threads") == "auto (every core)"
    assert layout.value_text("-", "vram_reserve") == "auto (the card)"
    assert layout.value_text("-", "mmproj") == "none"
    assert layout.value_text("-", "draft_model") == "none"
    assert layout.value_text("0", "min_p") == "off"
    assert layout.value_text("0", "--conversation-cache-mib") == "off"
    assert layout.value_text("8", "--batch") == "8"


def test_answers_at_once_and_prompt_batch_are_not_one_knob(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            by_key = {item.key: item for item in panel.rows}
            assert by_key["--batch"].label == "answers at once"
            assert by_key["--batch"].shown == "one at a time"
            assert by_key["--slots"].label == "answers alias"
            assert "--batch" in by_key["--slots"].description
            assert by_key["batch"].label == "prompt batch"
            assert "prompt tokens" in by_key["batch"].description.lower()

    asyncio.run(check())


def test_qwen_with_mtp_on_still_draws_the_draft_file_row(tmp_path: Path) -> None:
    lab, row = seed(tmp_path, "qwen35moe", nextn=1)
    assert models.is_on(row, "mtp")

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            panel = editor_panel(pilot)
            keys = {item.key for item in panel.rows}
            assert "--draft-model" in keys or "draft_model" in keys

    asyncio.run(check())


def test_flint_and_inkling_still_name_the_refused_draft_flags(tmp_path: Path) -> None:
    for family in ("flint", "inkling2"):
        lab, _row = seed(tmp_path / family, family)

        async def check(lab=lab) -> None:  # noqa: ANN001 - default binds the lab
            async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
                await pilot.press("2")
                await pilot.pause()
                await open_editor(pilot, lab)
                await pilot.pause()
                await pilot.pause()
                panel = editor_panel(pilot)
                row = next(entry for entry in panel.rows if entry.key == "--draft-vocab")
                assert row.ok is False and row.reason
                assert "Not available" in row.description or row.reason

        asyncio.run(check())


def test_each_arch_has_its_own_family_rows(tmp_path: Path) -> None:
    """The data layer names one owner per family row, before any UI mounts."""
    _q, qwen = seed(tmp_path / "q", nextn=1)
    _i, inkling = seed(tmp_path / "i", "inkling2")
    _f, flint = seed(tmp_path / "f", "flint")
    assert layout.family_flag_tokens(qwen) == (
        "preserve_thinking",
        "--cache-bias",
        "HYPER_SSM_A_SIGN",
    )
    assert layout.family_flag_tokens(inkling) == ("--attn-requant", "--loop-bf16")
    assert layout.family_flag_tokens(flint) == ()


def test_each_arch_draws_only_its_own_family_rows(tmp_path: Path) -> None:
    """Qwen and Inkling each own the ARCH group; no arch sees another's flag."""
    qwen_lab, _qwen = seed(tmp_path / "qwen")
    ink_lab, _ink = seed(tmp_path / "inkling", "inkling2")
    flint_lab, _flint = seed(tmp_path / "flint", "flint")

    async def check() -> None:
        seen: dict[str, set[str]] = {}
        for name, lab in (("qwen", qwen_lab), ("inkling2", ink_lab), ("flint", flint_lab)):
            async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
                await pilot.press("2")
                await pilot.pause()
                await open_editor(pilot, lab)
                await pilot.pause()
                await pilot.pause()
                panel = editor_panel(pilot)
                seen[name] = {item.key for item in panel.rows if item.group == "ARCH"}
                # Family rows never leak into the unplaced tail.
                assert not [item for item in panel.rows if item.group == "EXPERIMENTAL"]
        assert seen["qwen"] == {
            "preserve_thinking",
            "--cache-bias",
            "HYPER_SSM_A_SIGN",
        }
        assert seen["inkling2"] == {"--attn-requant", "--loop-bf16"}
        assert seen["flint"] == set(), "Flint has no flag of its own"
        assert not seen["qwen"] & seen["inkling2"]
        assert not seen["qwen"] & seen["flint"] and not seen["inkling2"] & seen["flint"]

    asyncio.run(check())


def test_the_cpu_cores_flag_is_offered_and_names_settings(tmp_path: Path) -> None:
    lab, row = seed(tmp_path)
    # The pin is one key now: a custom launcher with no mask of its own follows
    # the Settings mask, so that mask is what the read-only row must name.
    row["pin"] = {"kind": "custom", "logical": []}
    lab.settings_file.write_text(
        '{"pin": {"kind": "custom", "logical": [2, 3, 4, 5, 6, 7]}}', encoding="utf-8"
    )
    right = layout.right_rows(row, lab)
    cores = next(item for item in right if item.flag.name == "--cpu-cores")
    assert cores.value == "2,3,4,5,6,7"
    assert "Settings" in cores.reason
    assert cores.ok is False


def test_the_shell_back_saves_a_dirty_editor(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            editor._apply("ctx", "196608")
            await pilot.pause()
            assert editor._dirty()
            # The shell's back key must not drop the value: it uses the same
            # save-and-back verb the footer names.
            assert pilot.app._leave_second_view() is True
            await pilot.pause()
            saved = models.find_row(lab, str(editor.model_row["id"]))
            assert saved is not None and str(saved["ctx"]) == "196608"
            assert pilot.app.query_one("#page-host").current == "page-models"

    asyncio.run(check())


# --------------------------------------------------------------------------
# Keys: every declared binding resolves, every needed verb has a key
# --------------------------------------------------------------------------
def test_editor_bindings_and_footer_keys_are_alive(tmp_path: Path) -> None:
    lab, _row = seed(tmp_path)
    page = __import__(
        "hyperlab.pages.editor.page", fromlist=["EditorPage"]
    ).EditorPage
    rows = keymap.screen_keys("editor")
    for row in rows:
        action = str(row.action).split("(", 1)[0]
        assert callable(getattr(page, f"action_{action}", None)), (
            f"{row.key} points at a missing action_{action}"
        )
    needed = {
        "edit",
        "save",
        "save_back",
        "cursor_up_local",
        "cursor_down_local",
        "clear_flag",
        "toggle_focus",
        "presets",
        "standard",
        "copy",
        "save_as",
        "pictures",
        "save_run",
        "remove",
    }
    declared = {str(row.action).split("(", 1)[0] for row in rows}
    assert needed <= declared
    assert not any(
        str(row.key) == "s" and str(row.action).split("(", 1)[0] == "save"
        for row in rows
    ), "s is Down on this page, never save"
    keys = {str(row.key) for row in rows}
    assert {"R", "S", "g", "t", "c", "v", "delete", "ctrl+s", "escape"} <= keys
    assert "rename" not in declared
