"""Header reader, scan, catalog, editor and pickers against temp GGUF stubs."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from textual.widgets import DataTable

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab import platform  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.models.panels.model_table.panel import ModelTablePanel  # noqa: E402
from hyperlab.pages.editor.panels.flag_list.panel import FlagListPanel  # noqa: E402
from hyperlab.services import gguf, models, runconfig  # noqa: E402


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


def write_models(lab: catalog.LabPaths, rows: list[dict]) -> None:
    lab.runtime_models_file.parent.mkdir(parents=True, exist_ok=True)
    lab.runtime_models_file.write_text(json.dumps({"models": rows}), encoding="utf-8")


def row_for(lab, gguf_path: Path, **overrides) -> dict:
    header = gguf.read_header(gguf_path)
    row = models.row_from_header(header)
    row.update(overrides)
    return row


# --------------------------------------------------------------------------
# 1. GGUF header, metadata only
# --------------------------------------------------------------------------
def test_header_reads_metadata_without_weights(tmp_path: Path) -> None:
    path = write_gguf(
        tmp_path / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        "qwen35moe",
        name="Qwen 3.6 test",
        quant=15,
        context=131072,
        nextn=1,
        vocab=48,
    )
    header = gguf.read_header(path)
    assert header.readable
    assert header.arch == "qwen35moe"
    assert header.name == "Qwen 3.6 test"
    assert header.quant == "Q4_K_M"
    assert header.context == 131072
    assert header.nextn == 1
    assert header.vocab == 48
    assert path.stat().st_size < 4096


def test_header_refuses_a_text_file_and_a_missing_file(tmp_path: Path) -> None:
    text = tmp_path / "not-a-model.gguf"
    text.write_text("hello", encoding="utf-8")
    assert not gguf.read_header(text).readable
    assert "GGUF" in gguf.read_header(text).reason
    missing = gguf.read_header(tmp_path / "gone.gguf")
    assert not missing.readable and missing.reason


# --------------------------------------------------------------------------
# 2. Folder scan, states, add and remove
# --------------------------------------------------------------------------
def test_scan_adds_supported_families_only_and_persists(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    models_dir = tmp_path / "models"
    write_gguf(models_dir / "a" / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "qwen35moe", nextn=1)
    write_gguf(models_dir / "b" / "Flint-40B-A2.5B-UD-Q4_K_XL.gguf", "flint", quant=14)
    write_gguf(models_dir / "c" / "Inkling-2-Mini-UD-Q4_K_M.gguf", "inkling2")
    write_gguf(models_dir / "c" / "Inkling-2-Mini-24L.gguf", "inkling2_loop")
    write_gguf(models_dir / "d" / "Other-7B.gguf", "llama")
    write_gguf(models_dir / "a" / "mmproj-Q8_0.gguf", "clip")
    write_gguf(models_dir / "a" / "Qwen3.6-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "qwen35moe")

    result = models.scan_folder(lab, str(models_dir))

    names = sorted(Path(row["gguf"]).name for row in result.added)
    # Owner rule 2026-12-07: every variant of a family runs, so the 24-layer
    # loop file is accepted beside the 48-slot Inkling file.
    assert names == [
        "Flint-40B-A2.5B-UD-Q4_K_XL.gguf",
        "Inkling-2-Mini-24L.gguf",
        "Inkling-2-Mini-UD-Q4_K_M.gguf",
        "Qwen3.6-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
    ]
    assert result.unreadable == 0
    assert not (tmp_path / "repo-models.json").exists()
    saved = json.loads(lab.runtime_models_file.read_text(encoding="utf-8"))
    assert len(saved["models"]) == 5
    qwen = next(
        row
        for row in saved["models"]
        if row["family"] == "qwen36" and "-of-" not in Path(row["gguf"]).name
    )
    assert qwen["quant"] == "Q4_K_M" and qwen["nextn"] == 1
    assert qwen["mmproj"].endswith("mmproj-Q8_0.gguf")
    assert models.model_state(qwen).word == "ready"

    # A second scan adds nothing.
    again = models.scan_folder(lab, str(models_dir))
    assert again.added == []


def test_states_ready_missing_no_file_not_ready(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    good = write_gguf(tmp_path / "Qwen.gguf", "qwen35moe")
    loop = write_gguf(tmp_path / "Loop.gguf", "inkling2_loop")
    rows = [
        row_for(lab, good),
        {"id": "gone", "name": "gone", "gguf": str(tmp_path / "gone.gguf")},
        {"id": "blank", "name": "blank", "gguf": ""},
        {
            "id": "loop",
            "name": "Loop",
            "gguf": str(loop),
            "family": "inkling2",
            "arch": "inkling2_loop",
        },
    ]
    write_models(lab, rows)
    loaded = models.load_rows(lab).rows
    # Owner rule 2026-12-07: the 24-layer loop file is the same Inkling 2
    # family in its loop layout and runs; readiness has no variant gate.
    assert [models.model_state(row).word for row in loaded] == [
        "ready",
        "missing",
        "no file",
        "ready",
    ]
    assert models.model_state(loaded[3]).reason == ""


def test_new_blank_add_and_remove(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "Qwen.gguf", "qwen35moe")
    models.scan_folder(lab, str(tmp_path))
    blank = models.new_row(lab, "flint")
    models.add_row(lab, blank)
    assert len(models.load_rows(lab).rows) == 2
    # The catalog write functions reach the same file, never the repo copy.
    assert catalog.save_models(models.load_rows(lab).rows, lab=lab) == lab.runtime_models_file
    listed, status = catalog.load_models(lab)
    assert len(listed) == 2 and lab.runtime_models_file.name in status
    assert catalog.new_model("inkling2", lab=lab)["family"] == "inkling2"
    assert catalog.remove_model(blank["id"], lab=lab)
    assert len(models.load_rows(lab).rows) == 1
    assert not models.remove_row(lab, "no-such-id")


# --------------------------------------------------------------------------
# 3. Editor rows, n/a reasons, validation and round-trip
# --------------------------------------------------------------------------
def test_editor_field_order_and_groups(tmp_path: Path) -> None:
    row = models.new_row(None, "qwen36")
    rows = models.editor_rows(row)
    assert [item.key for item in rows] == [spec.key for spec in models.EDITOR_FIELDS]
    assert [item.group for item in rows if item.group] == [
        "MODEL",
        "CONTEXT",
        "MTP",
        "DRAFT HEAD",
        "SAMPLING",
    ]
    assert rows[0].label == "name"
    assert any(item.key == "mmproj" for item in rows)
    assert any(item.key == "port" for item in rows)


def test_per_arch_na_rows_carry_a_reason(tmp_path: Path) -> None:
    flint = write_gguf(tmp_path / "Flint.gguf", "flint")
    flint_row = row_for(None, flint)
    assert models.field_availability(flint_row, "vision") == (
        False,
        "the Flint family runs text only",
    )
    assert models.field_availability(flint_row, "draft")[0] is False
    assert "no draft" in models.field_availability(flint_row, "draft")[1]

    qwen = write_gguf(tmp_path / "Qwen-MTP.gguf", "qwen35moe", nextn=1)
    qwen_row = row_for(None, qwen)
    assert models.field_availability(qwen_row, "draft_model")[0] is False
    assert "own MTP block" in models.field_availability(qwen_row, "draft_model")[1]
    assert models.field_availability(qwen_row, "draft")[0] is True

    ink = write_gguf(tmp_path / "Inkling.gguf", "inkling2")
    ink_row = row_for(None, ink)
    assert ink_row["kv"] == "q4_0"
    ok, why = models.set_field(ink_row, "kv", "q8_0")
    assert not ok and "q4_0" in why
    ink_row["kv"] = "q8_0"
    assert models.field_availability(ink_row, "draft_model")[0] is False
    assert "q4_0" in models.field_availability(ink_row, "draft_model")[1]


def test_editor_save_round_trip_to_catalog_and_run_config(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    path = write_gguf(tmp_path / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path))
    row = models.load_rows(lab).rows[0]
    assert models.set_field(row, "ctx", "131072")[0]
    assert models.set_field(row, "threads", "6")[0]
    assert models.set_field(row, "batch", "1024")[0]
    assert models.set_field(row, "temp", "0.6")[0]
    assert models.set_field(row, "top_p", "0.95")[0]
    assert models.set_field(row, "top_k", "20")[0]
    assert models.set_field(row, "name", "Qwen test")[0]
    result = models.save_editor(lab, row)
    assert result.ok, result.errors
    assert result.models_path == lab.runtime_models_file
    assert result.run_path and result.run_path.parent == lab.run_dir
    saved = json.loads(lab.runtime_models_file.read_text(encoding="utf-8"))["models"][0]
    assert saved["name"] == "Qwen test"
    assert saved["saved"]
    cfg = json.loads(result.run_path.read_text(encoding="utf-8"))
    args = cfg["args"]
    assert args[args.index("--model") + 1] == str(path)
    assert args[args.index("--max-context") + 1] == "131072"
    assert args[args.index("--kv") + 1] == "q4_0"
    assert args[args.index("--threads") + 1] == "6"
    assert args[args.index("--prompt-batch") + 1] == "1024"
    assert "--no-draft" not in args
    assert cfg["sampling"]["temperature"] == pytest.approx(0.6)
    assert cfg["arch"] == "qwen35moe"


def test_editor_validation_refuses_bad_values(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "Qwen.gguf", "qwen35moe")
    models.scan_folder(lab, str(tmp_path))
    row = models.load_rows(lab).rows[0]
    assert models.set_field(row, "ctx", "999999")[0] is False
    assert models.set_field(row, "threads", "0")[0] is False
    assert models.set_field(row, "kv", "int8")[0] is False
    # Owner order: 131072 is the floor; a lower value is refused with a sentence.
    ok, reason = models.set_field(row, "ctx", "4096")
    assert ok is False and str(models.CTX_MIN) in reason
    assert models.set_field(row, "ctx", "131072")[0]
    assert models.validate_row(row) == []
    row["port"] = 80
    assert any("port" in error for error in models.validate_row(row))
    row["ctx"] = 512
    assert any("context" in error for error in models.validate_row(row))


# --------------------------------------------------------------------------
# 4. Draft and projector pickers
# --------------------------------------------------------------------------
def test_draft_candidates_follow_the_legacy_gate(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "tree" / "inkling"
    model = write_gguf(folder / "Inkling-2-Mini-UD-Q4_K_M.gguf", "inkling2", vocab=64, pad=8192)
    good = write_gguf(
        folder / "Inkling-2-Mini-dflash-Q4_0.gguf", "inkling2-dflash", vocab=64
    )
    family = write_gguf(folder / "Flint-draft-Q4_K_M.gguf", "flint", vocab=64)
    vocab = write_gguf(
        folder / "Inkling-2-Mini-draft-BAD.gguf", "inkling2-dflash", vocab=99
    )
    write_gguf(folder / "Inkling-2-Mini-UD-Q6_K.gguf", "inkling2", vocab=64)
    plain = write_gguf(folder / "Inkling-2-Mini-small.gguf", "inkling2", vocab=64)

    row = row_for(lab, model)
    models.save_rows(lab, [row])
    found = {Path(item.path).name: item for item in models.draft_candidates(lab, row)}

    assert set(found) == {good.name, family.name, vocab.name}
    assert found[good.name].ok
    assert "Flint" in found[family.name].reason or "flint" in found[family.name].reason
    assert "vocabulary" in found[vocab.name].reason
    assert plain.name not in found  # no name marker
    assert models.find_draft(lab, row) == str(good)


def test_draft_picker_refuses_own_mtp_and_marks_in_use(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "tree" / "inkling"
    model = write_gguf(folder / "Inkling-2-Mini-UD-Q4_K_M.gguf", "inkling2", vocab=64, pad=8192)
    good = write_gguf(folder / "Inkling-2-Mini-dflash-Q4_0.gguf", "inkling2-dflash", vocab=64)
    row = row_for(lab, model)
    ok, why = models.use_draft(row, str(good))
    assert ok, why
    assert row["draft_model"] == str(good)
    listed = models.draft_candidates(lab, row)
    assert any(item.in_use and item.path == str(good) for item in listed)

    qwen = write_gguf(folder / "Qwen-MTP.gguf", "qwen35moe", nextn=1)
    qwen_row = row_for(lab, qwen)
    assert models.draft_candidates(lab, qwen_row) == []


def test_projector_candidates_nearest_first_and_star(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    root = tmp_path / "models"
    model = write_gguf(root / "Qwen3.6" / "Qwen-Q4.gguf", "qwen35moe")
    same = write_gguf(root / "Qwen3.6" / "mmproj-Q8_0.gguf", "clip")
    write_gguf(root / "shared" / "mmproj-F16.gguf", "clip")
    row = row_for(lab, model)
    assert row["mmproj"] == str(same)
    ok, why = models.use_projector(row, str(same))
    assert ok, why
    found = models.projector_candidates(lab, row)
    assert found[0].path == str(same)
    assert found[0].in_use
    assert {item.where for item in found} >= {"same folder", "in a nearby folder"}

    flint = row_for(lab, write_gguf(root / "Flint.gguf", "flint"))
    assert models.projector_candidates(lab, flint) == []
    assert models.use_projector(flint, str(same)) == (False, "this family runs text only")


# --------------------------------------------------------------------------
# 5. Writes stay inside the lab folder
# --------------------------------------------------------------------------
def test_writes_stay_inside_the_lab_folder(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    outside = tmp_path / "models"
    write_gguf(outside / "Qwen.gguf", "qwen35moe")
    before = {path for path in tmp_path.rglob("*") if path.is_file()}
    models.scan_folder(lab, str(outside))
    row = models.load_rows(lab).rows[0]
    assert models.save_editor(lab, row).ok
    after = {path for path in tmp_path.rglob("*") if path.is_file()}
    created = {path for path in after - before}
    assert created
    for path in created:
        assert lab.lab_home in path.parents, f"{path} was written outside the lab folder"


# --------------------------------------------------------------------------
# 7. Copy a launcher, GGUF picker, presets, context, auto launchers
# --------------------------------------------------------------------------
def test_copy_row_keeps_fields_and_args_and_unique_name(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    path = write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))
    row = models.load_rows(lab).rows[0]
    row["args"] = dict(row.get("args") or {})
    row["args"]["--max-context"] = "196608"
    copy = models.copy_row(row, row["name"], [row["name"]])
    assert copy["id"] != row["id"]
    assert copy["name"] == f"{row['name']} 2"
    assert copy["title"] == copy["name"]
    assert copy["gguf"] == str(path)
    assert copy["ctx"] == row["ctx"]
    assert copy["args"] == row["args"]
    assert copy["args"] is not row["args"]
    third = models.copy_row(row, copy["name"], [row["name"], copy["name"]])
    assert third["name"] == f"{copy['name']} 2"
    first = models.copy_row(row, row["name"], [row["id"], row["name"]])
    second = models.copy_row(
        row, row["name"], [row["id"], row["name"], first["id"], first["name"]]
    )
    assert first["id"] != second["id"]


def test_copy_refuses_while_the_launcher_runs(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))
    row = models.load_rows(lab).rows[0]

    from hyperlab.pages.models import page as models_page

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            monkeypatch.setattr(models_page, "running_model_id", lambda _lab: row["id"])
            refused = page.copy(row, "copy while running")
            assert refused.ok is False
            assert "running" in refused.message
            assert len(models.load_rows(lab).rows) == 1

            monkeypatch.setattr(models_page, "running_model_id", lambda _lab: "")
            done = page.copy(row, "Qwen alt")
            assert done.ok and done.data["name"] == "Qwen alt"
            assert len(models.load_rows(lab).rows) == 2
            assert done.data["args"] == row["args"]

    asyncio.run(check())


def test_gguf_picker_filters_and_refuses_a_refused_arch(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "pool"
    write_gguf(folder / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    write_gguf(folder / "Flint-Q4.gguf", "flint")
    loop = write_gguf(folder / "Inkling-2-Mini-24L.gguf", "inkling2_loop")
    write_gguf(folder / "Other-7B.gguf", "llama")
    (lab.lab_home / "folders.txt").write_text(str(folder), encoding="utf-8")
    models.scan_folder(lab, str(folder / ".."))

    files = models.discovered_files(lab)
    names = {item.name for item in files}
    assert {"Qwen-Q4.gguf", "Flint-Q4.gguf", "Inkling-2-Mini-24L.gguf", "Other-7B.gguf"} <= names
    loop_file = next(item for item in files if item.name == "Inkling-2-Mini-24L.gguf")
    # Owner rule 2026-12-07: both Inkling layouts are accepted launchers.
    assert loop_file.ok and loop_file.reason == ""
    other = next(item for item in files if item.name == "Other-7B.gguf")
    assert not other.ok and "four families" in other.reason
    assert next(item for item in files if item.name == "Flint-Q4.gguf").family == "flint"

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            page.action_pick_file()
            await pilot.pause()
            screen = pilot.app.screen
            assert screen.__class__.__name__ == "GgufPickerScreen"
            assert len(screen.files) == len(files)
            for widget in screen.walk_children():
                if not widget.display:
                    continue
                region = widget.region
                if region.width == 0 and region.height == 0:
                    continue
                assert region.right <= 120, f"{widget} leaves the right edge"
                assert region.bottom <= 36, f"{widget} leaves the bottom edge"
            await pilot.press("f")
            await pilot.pause()
            assert screen.filter_key == "qwen36"
            assert all(item.family == "qwen36" for item in screen.shown)
            # A file outside the four families cannot be added.
            screen.shown = [other]
            screen.action_use()
            await pilot.pause()
            assert pilot.app.screen is screen
            # A typed path runs the same gate.
            screen._typed_answer(other.path)
            await pilot.pause()
            assert pilot.app.screen is screen
            screen._typed_answer(str(folder / "Flint-Q4.gguf"))
            await pilot.pause()
            assert pilot.app.screen is not screen
            rows = models.load_rows(lab).rows
            assert any(
                str(row.get("gguf")) == str(folder / "Flint-Q4.gguf")
                and row.get("family") == "flint"
                for row in rows
            )

    asyncio.run(check())


def test_presets_list_apply_context_and_cycle(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))
    assert models.next_context(131072) == 163840
    assert models.next_context(262144) == 131072
    assert models.next_context(100000) == 131072
    assert models.context_label(163840) == "160K"
    assert min(models.CONTEXT_VALUES) >= 131072

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            applied = page.apply_preset("Qwen3.6 131k")
            assert applied.ok, applied.message
            row = models.load_rows(lab).rows[0]
            assert row["preset"] == "Qwen3.6 131k"
            assert str(row["ctx"]) == "131072"
            assert row["args"]["--max-context"] == "131072"

            page.set_context(196608)
            row = models.load_rows(lab).rows[0]
            assert str(row["ctx"]) == "196608"
            assert row["args"]["--max-context"] == "196608"

            page.action_presets()
            await pilot.pause()
            screen = pilot.app.screen
            assert screen.__class__.__name__ == "PresetPickerScreen"
            assert len(screen.presets) >= 1
            assert "VALUES" in str(screen.query_one("#preset-values").render())

    asyncio.run(check())


def test_auto_launchers_count_and_no_overwrite(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "pool"
    write_gguf(folder / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    write_gguf(folder / "Inkling-24L.gguf", "inkling2_loop")
    models.scan_folder(lab, str(folder))
    # A second file arrives after the catalog was built; only it is missing.
    write_gguf(folder / "Flint-Q4.gguf", "flint")
    (lab.lab_home / "folders.txt").write_text(str(folder), encoding="utf-8")
    before = {row["gguf"]: dict(row) for row in models.load_rows(lab).rows}
    # Owner rule 2026-12-07: the Qwen file and the 24-layer Inkling file both
    # became launchers in the first scan.
    assert len(before) == 2
    # Pick the row by identity, never by list position: three rows can be in
    # the catalog, and the one this test means is the Qwen file.
    qwen_before = next(
        row for row in before.values() if str(row["gguf"]).endswith("Qwen-Q4.gguf")
    )
    name_before = qwen_before["name"]
    args_before = dict(qwen_before.get("args") or {})

    made, skipped = models.auto_launchers(lab)
    assert [Path(row["gguf"]).name for row in made] == ["Flint-Q4.gguf"]
    # Owner rule 2026-12-07: the 24-layer loop file is a launcher, not a skip.
    assert not any("24-layer" in reason for reason in skipped)
    assert made[0].get("args"), "the args layer fills the new launcher"

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            result = page.add_auto()
            assert result.ok and "1 launcher" in result.message
            rows = models.load_rows(lab).rows
            assert len(rows) == 3
            kept = next(row for row in rows if str(row.get("gguf")).endswith("Qwen-Q4.gguf"))
            assert kept["name"] == name_before
            assert dict(kept.get("args") or {}) == args_before
            again = page.add_auto()
            assert again.ok is False
            assert len(models.load_rows(lab).rows) == 3

    asyncio.run(check())


# --------------------------------------------------------------------------
# 8. Editor: flag pane, KV note, middle ellipsis
# --------------------------------------------------------------------------
def test_editor_flag_row_clears_applies_and_shows_its_sentence(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            row = models.load_rows(lab).rows[0]
            page.open_editor(str(row["id"]))
            await wait_editor(pilot)
            editor = pilot.app.query_one("#page-editor")
            panel = editor.query_one(FlagListPanel)
            assert len(panel.rows) > 5
            kinds = {item.kind for item in panel.rows}
            assert kinds <= {"field", "flag"}

            assert panel.select_key("--temperature")
            item = panel.current_entry()
            assert item is not None and item.description
            assert "temperature" in item.description.lower()

            editor._apply("temp", "0.9")
            assert editor.model_row["temp"] in (0.9, "0.9")
            assert editor.model_row["args"]["--temperature"] == "0.9"

            assert panel.select_key("--skip-weight")
            editor._apply_flag(panel.selected_flag(), "0.2")
            assert editor.model_row["args"]["--skip-weight"] == "0.2"
            assert panel.select_key("--skip-weight")
            editor.action_clear_flag()
            assert editor.model_row["args"].get("--skip-weight") in ("", None)

            assert panel.select_key("--kv")
            kv = panel.current_entry()
            assert kv is not None and "KV cache" in kv.description

    asyncio.run(check())


def test_editor_labels_and_pathyper_shorten_in_the_middle(tmp_path: Path) -> None:
    long = "Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_M-Extra-Long-Name-For-the-Middle.gguf"
    short = catalog.shorten_middle(long, 24)
    assert len(short) <= 24 and "\u2026" in short
    assert short.startswith(long[:4]) and short.endswith(long[-4:])

    lab = make_lab(tmp_path)
    path = write_gguf(tmp_path / "models" / long, "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))
    row = models.load_rows(lab).rows[0]
    assert row["gguf"] == str(path)

    async def check_size(columns: int, rows: int) -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(columns, rows)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            page.open_editor(str(row["id"]))
            await wait_editor(pilot)
            for widget in pilot.app.screen.walk_children():
                if not widget.display:
                    continue
                region = widget.region
                if region.width == 0 and region.height == 0:
                    continue
                assert region.right <= columns, f"{widget} leaves the right edge"
                assert region.bottom <= rows, f"{widget} leaves the bottom edge"
            for strip in pilot.app.screen._compositor.render_strips():
                assert len(strip.text.rstrip()) <= columns
            table = pilot.app.query_one("#editor-flags", DataTable)
            assert table.virtual_size.width <= table.size.width

    async def check() -> None:
        await check_size(120, 36)
        await check_size(80, 24)

    asyncio.run(check())

def test_models_page_lists_rows_and_opens_the_editor(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen3.6-Q4.gguf", "qwen35moe", nextn=1)
    write_gguf(tmp_path / "models" / "Flint-Q4.gguf", "flint")
    models.scan_folder(lab, str(tmp_path / "models"))

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            table = pilot.app.query_one("#models-table", DataTable)
            assert table.row_count == 2
            page = pilot.app.query_one("#page-models")
            created = page.create_from_file(
                str(tmp_path / "models" / "Qwen3.6-Q4.gguf")
            )
            assert created.ok, created.message
            await pilot.pause()
            assert table.row_count == 3
            first = pilot.app.query_one("#page-models").query_one(ModelTablePanel).rows[0]
            page.open_editor(str(first.get("id")))
            await wait_editor(pilot)
            assert pilot.app.query_one("#page-host").current == "page-editor"
            assert pilot.app.query_one("#page-editor") is not None
            assert pilot.app.query_one("#editor-flags", DataTable).row_count > 0

    asyncio.run(check())


# --------------------------------------------------------------------------
# 10. Owner order 2026-12-01: one pick creates a complete launcher
# --------------------------------------------------------------------------
def test_one_pick_creates_a_complete_launcher_with_the_defaults(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    model = write_gguf(
        folder / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "qwen35moe", nextn=1, context=196608
    )
    write_gguf(folder / "mmproj-Q8_0.gguf", "clip")

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            result = page.create_from_file(str(model))
            assert result.ok, result.message
            await pilot.pause()

            rows = models.load_rows(lab).rows
            assert len(rows) == 1
            row = rows[0]
            assert row["family"] == "qwen36" and row["arch"] == "qwen35moe"
            assert str(row["ctx"]) == "196608"
            assert row["kv"] == "q4_0"
            assert int(row["batch"]) == 1024
            assert int(row["port"]) == 8080
            assert row["preset"]
            assert row["vision"] is True and row["mmproj"].endswith("mmproj-Q8_0.gguf")
            assert row["args"]["--max-context"] == "196608"
            assert "created" in result.message and "196608 ctx" in result.message

    asyncio.run(check())


def test_a_file_context_below_the_floor_still_creates_at_131072(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    model = write_gguf(tmp_path / "Small.gguf", "flint", context=32768)
    row, reason = models.launcher_from_file(lab, str(model))
    assert row is not None, reason
    assert int(row["ctx"]) == models.CTX_MIN
    assert row["kv"] == "q4_0"


def test_n_opens_the_picker_to_create_one(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(folder))

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            page.action_new()
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "GgufPickerScreen"

    asyncio.run(check())


def test_a_failed_save_keeps_the_editor_and_the_typed_value(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))
    row = models.load_rows(lab).rows[0]
    from hyperlab.services.catalog_store import WriteFailure

    def refused(_lab, _row):
        return WriteFailure(
            Path(_lab.runtime_models_file),
            "the model list could not be saved in the lab folder: access denied.",
        )

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            page.open_editor(str(row["id"]))
            await wait_editor(pilot)
            editor = pilot.app.query_one("#page-editor")
            monkeypatch.setattr(models, "store_row", refused)
            editor._apply("temp", "0.7")
            await pilot.pause()
            assert pilot.app.query_one("#page-host").current == "page-editor"
            assert float(editor.model_row["temp"]) == pytest.approx(0.7)
            assert "not saved" in str(editor.query_one("#editor-status").render())

    asyncio.run(check())
async def wait_editor(pilot):  # noqa: ANN001 - a Textual pilot
    for _ in range(100):
        try:
            editor = pilot.app.query_one("#page-editor")
            host = pilot.app.query_one("#page-host")
            if host.current == "page-editor" and list(editor.query(FlagListPanel)):
                return editor
        except Exception:  # noqa: BLE001 - the editor mounts on first use
            pass
        await pilot.pause(0.02)
    return pilot.app.query_one("#page-editor")


async def open_editor(pilot, lab) -> object:  # noqa: ANN001 - a Textual pilot
    page = pilot.app.query_one("#page-models")
    row = models.load_rows(lab).rows[0]
    page.open_editor(str(row["id"]))
    await wait_editor(pilot)
    return page


def test_editor_enter_and_w_s_move_the_rows_and_enter_edits(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            table = editor.query_one("#editor-flags", DataTable)
            assert table.cursor_type == "row"

            panel = editor.query_one(FlagListPanel)
            assert panel.select_key("ctx")
            await pilot.pause()
            start = table.cursor_row
            await pilot.press("s")
            await pilot.pause()
            assert table.cursor_row > start
            await pilot.press("w")
            await pilot.pause()
            assert table.cursor_row == start

            # Enter on a field row opens its editor.
            panel.select_key("name")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "PromptScreen"
            await pilot.press("escape")
            await pilot.pause()

            # An edit leaves the cursor on the row that was edited.
            assert panel.select_key("temp")
            await pilot.pause()
            index = table.cursor_row
            editor.action_step(1)
            await pilot.pause()
            await pilot.pause()
            assert table.cursor_row == index
            assert table.cursor_type == "row"

    asyncio.run(check())


def test_an_editor_reload_diffs_the_rows_and_keeps_the_cursor(tmp_path: Path) -> None:
    """V-MOD-23: the same layout is updated in place, never cleared."""
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            table = editor.query_one("#editor-flags", DataTable)
            panel = editor.query_one(FlagListPanel)
            assert panel.select_key("ctx")
            await pilot.pause()
            # Settle the layout first: the first show after mount may still
            # discover a row the editor has just loaded, and a real layout
            # change is allowed to rebuild.  The invariant under test is the
            # next reload, when nothing about the layout changed.
            panel.show(panel.row)
            await pilot.pause()
            index = table.cursor_row

            def no_clear(*_args, **_kwargs):
                raise AssertionError("the flag table was cleared on a same-layout reload")

            table.clear = no_clear
            panel.show(panel.row)
            await pilot.pause()
            assert table.cursor_row == index

    asyncio.run(check())


def test_home_and_end_in_the_editor_move_the_editor_not_the_models_table(
    tmp_path: Path,
) -> None:
    """The hidden Models table must never take a key from the editor."""
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            table = editor.query_one("#editor-flags", DataTable)
            hidden = pilot.app.query_one("#models-table", DataTable)
            hidden_before = hidden.cursor_row

            await pilot.press("end")
            await pilot.pause()
            panel = editor.query_one(FlagListPanel)
            last_real = max(i for i, key in enumerate(panel.keys) if key)
            assert table.cursor_row == last_real
            assert hidden.cursor_row == hidden_before

            await pilot.press("home")
            await pilot.pause()
            first_real = next(i for i, key in enumerate(panel.keys) if key)
            assert table.cursor_row == first_real
            assert hidden.cursor_row == hidden_before
            # The footer and the hint row now belong to the editor view.
            assert pilot.app.active_screen_key() == "editor"
            assert editor.model_row is not None
            assert panel.current_entry() is not None
            # A short value is already whole in its cell, so the page repeats
            # nothing; a cut path is the fact only the status row can hold.
            assert editor.selection_hint() == ""
            assert panel.select_key("gguf")
            await pilot.pause()
            assert editor.selection_hint()
            assert pilot.app.selection_hint

    asyncio.run(check())


def test_standard_reset_keeps_family_args_preset_and_port(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    path = write_gguf(tmp_path / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    row = row_for(lab, path)
    row["port"] = 8099
    row["preset"] = "Qwen3.6 131k"
    row["temp"] = 0.9
    row["ctx"] = "196608"
    row["window"] = 4
    row["stage_ahead"] = "512"
    row.setdefault("args", {})["--stage-ahead"] = "512"
    row["args"]["--cpu-share"] = "0.5"
    row["cpu_share"] = "0.5"
    models.save_rows(lab, [row])

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            await pilot.press("g")
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause()

            saved = models.find_row(lab, row["id"])
            assert saved is not None
            assert saved["family"] == "qwen36"
            assert saved["preset"] == "Qwen3.6 131k"
            assert int(saved["port"]) == 8099
            assert str(saved["ctx"]) == "131072"
            assert int(saved["window"]) == 8
            assert float(saved["temp"]) == pytest.approx(0.6)
            assert saved["args"].get("--stage-ahead") == "512"
            assert saved["args"].get("--cpu-share") == "0.5"

    asyncio.run(check())


def test_a_picked_draft_file_survives_save_and_reaches_the_run_config(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "tree" / "inkling"
    model = write_gguf(folder / "Inkling-2-Mini-UD-Q4_K_M.gguf", "inkling2", vocab=64, pad=8192)
    draft = write_gguf(folder / "Inkling-2-Mini-dflash-Q4_0.gguf", "inkling2-dflash", vocab=64)
    row = row_for(lab, model)
    models.save_rows(lab, [row])
    row = models.find_row(lab, row["id"])
    ok, reason = models.use_draft(row, str(draft))
    assert ok, reason

    result = models.save_editor(lab, row)
    assert result.ok, result.errors
    saved = models.find_row(lab, row["id"])
    assert saved["draft_model"] == str(draft)
    cfg = json.loads(result.run_path.read_text(encoding="utf-8"))
    args = cfg["args"]
    assert args[args.index("--draft-model") + 1] == str(draft)


# --------------------------------------------------------------------------
# 11. Repair round 2: probe the engine and never send an unknown flag
# --------------------------------------------------------------------------
def _vision_lab(tmp: Path) -> tuple[catalog.LabPaths, dict]:
    lab = make_lab(tmp)
    write_gguf(tmp / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    mmproj = write_gguf(tmp / "models" / "mmproj-Q8_0.gguf", "clip")
    models.scan_folder(lab, str(tmp / "models"))
    row = models.load_rows(lab).rows[0]
    row["vision"] = True
    row["mmproj"] = str(mmproj)
    models.save_rows(lab, [row])
    row = models.load_rows(lab).rows[0]
    lab.engine_file.parent.mkdir(parents=True, exist_ok=True)
    lab.engine_file.write_bytes(b"fake engine")
    vision = lab.dev_root / "build" / platform.vision_name()
    vision.parent.mkdir(parents=True, exist_ok=True)
    vision.write_bytes(b"fake vision")
    return lab, row


def _fake_help(monkeypatch, text: str) -> list[list[str]]:
    calls: list[list[str]] = []

    class Done:
        def __init__(self) -> None:
            self.stdout = text
            self.stderr = ""

    def fake(cmd, **kwargs):  # noqa: ANN001 - subprocess stand-in
        calls.append(list(cmd))
        return Done()

    runconfig._PROBE_CACHE.clear()
    monkeypatch.setattr(runconfig.subprocess, "run", fake)
    return calls


def test_probe_is_cached_by_path_size_and_mtime(tmp_path: Path, monkeypatch) -> None:
    calls = _fake_help(monkeypatch, "usage: hyper --model --max-context --mmproj X")
    engine = tmp_path / "hyper.exe"
    engine.write_bytes(b"x")
    first = runconfig.probe_engine_options(engine)
    assert first is not None and "--mmproj" in first
    assert runconfig.probe_engine_options(engine) == first
    assert len(calls) == 1
    engine.write_bytes(b"xx")
    runconfig.probe_engine_options(engine)
    assert len(calls) == 2


def test_probe_collects_env_names_without_touching_the_flags(
    tmp_path: Path, monkeypatch
) -> None:
    _fake_help(
        monkeypatch,
        "usage: hyper --model, --max-context; --kv: HYPER_NEW_ARM, HYPER_OTHER_X.",
    )
    engine = tmp_path / "hyper.exe"
    engine.write_bytes(b"x")

    options = runconfig.probe_engine_options(engine)

    assert options is not None
    # The collected env names, trailing punctuation stripped.
    assert "HYPER_NEW_ARM" in options
    assert "HYPER_OTHER_X" in options
    # The flag collection itself is unchanged.
    assert {name for name in options if name.startswith("--")} == {
        "--model",
        "--max-context",
        "--kv",
    }


def test_probed_env_names_flow_only_with_a_registry_row(
    tmp_path: Path, monkeypatch
) -> None:
    from hyperlab.services import args as args_service

    lab = make_lab(tmp_path)
    lab.engine_file.parent.mkdir(parents=True, exist_ok=True)
    lab.engine_file.write_bytes(b"fake engine")
    _fake_help(
        monkeypatch,
        "usage: hyper --model --max-context --kv --threads "
        "HYPER_POLICY_STATS HYPER_NEW_ARM HYPER_SSM_A_SIGN",
    )
    row = {
        "id": "row-qwen4exp",
        "name": "Row qwen4exp",
        "family": "qwen4",
        "arch": "qwen4exp",
        "gguf": "qwen4exp.gguf",
    }
    args_service.initialize(row)
    mapping = args_service.convert_args_to_map(row) or {}
    # Registered switch, not row_set: only the probe widening writes it.
    mapping["HYPER_POLICY_STATS"] = "on"
    # Probed but with no registry row: collected only, never written.
    mapping["HYPER_NEW_ARM"] = "on"
    # Registered row_set row of another arch (qwen35moe): arch gate drops it.
    mapping["HYPER_SSM_A_SIGN"] = "flipped"
    args_service.set_model_args(row, mapping)

    cfg = runconfig.build_run_config(row, lab)

    env = cfg["env"]
    assert env["HYPER_POLICY_STATS"] == "1"
    assert "HYPER_NEW_ARM" not in env
    assert "HYPER_SSM_A_SIGN" not in env
    # Env rows never reach the engine command line; flags keep their set.
    assert "--max-context" in cfg["args"]
    assert not [token for token in cfg["args"] if token.startswith("HYPER_")]


def test_run_config_never_puts_mmproj_in_the_engine_argv(
    tmp_path: Path, monkeypatch
) -> None:
    lab, row = _vision_lab(tmp_path)
    # Pictures are a separate CPU process started by the server, as in the old
    # lab: the engine's own help still lists neither --mmproj nor --window.
    _fake_help(monkeypatch, "usage: hyper --model --max-context --kv --prompt-batch")
    notes: list[str] = []
    cfg = runconfig.build_run_config(row, lab, notes=notes)

    assert cfg["vision"]["mmproj"] == row["mmproj"]
    assert "--mmproj" not in cfg["args"]
    assert "--window" not in cfg["args"]
    assert "--max-context" in cfg["args"]
    assert not any("--mmproj" in line for line in notes)
    assert any("--window" in line for line in notes)
    assert cfg["engine_notes"] == notes
    assert cfg["engine_probed"] is True


def test_run_config_puts_mmproj_in_the_engine_when_it_lists_it(
    tmp_path: Path, monkeypatch
) -> None:
    lab, row = _vision_lab(tmp_path)
    _fake_help(monkeypatch, "usage: hyper --model --max-context --kv --mmproj X --window")
    cfg = runconfig.build_run_config(row, lab)

    # One engine, one process: the projector travels as a flag.
    assert "--mmproj" in cfg["args"]
    assert cfg["args"][cfg["args"].index("--mmproj") + 1] == row["mmproj"]
    assert "vision" not in cfg
    assert cfg.get("vision_in_engine") is True


def test_the_run_config_carries_the_settings_tick(tmp_path: Path) -> None:
    """The Settings tick must reach the server, or the setting does nothing."""
    lab, row = _vision_lab(tmp_path)
    lab.settings_file.write_text(json.dumps({"tick": 3}), encoding="utf-8")
    assert runconfig.build_run_config(row, lab)["tick"] == 3
    # Out of range is clamped, never passed on as typed.
    lab.settings_file.write_text(json.dumps({"tick": 99}), encoding="utf-8")
    assert runconfig.build_run_config(row, lab)["tick"] == 5
    lab.settings_file.write_text(json.dumps({"tick": 0}), encoding="utf-8")
    assert runconfig.build_run_config(row, lab)["tick"] == 1


def test_a_probe_timeout_still_builds_a_launch(tmp_path: Path, monkeypatch) -> None:
    lab, row = _vision_lab(tmp_path)
    runconfig._PROBE_CACHE.clear()

    def boom(cmd, **kwargs):  # noqa: ANN001 - subprocess stand-in
        raise runconfig.subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(runconfig.subprocess, "run", boom)
    notes: list[str] = []
    cfg = runconfig.build_run_config(row, lab, notes=notes)

    assert cfg["args"][0] == "--model"
    assert "--max-context" in cfg["args"]
    assert cfg["vision"]["mmproj"] == row["mmproj"]
    assert "--mmproj" not in cfg["args"]
    assert not any("--mmproj" in line for line in notes)


def test_save_editor_says_which_flag_was_dropped(
    tmp_path: Path, monkeypatch
) -> None:
    lab, row = _vision_lab(tmp_path)
    _fake_help(monkeypatch, "usage: hyper --model --max-context --kv --prompt-batch")
    result = models.save_editor(lab, row)

    assert result.ok, result.errors
    assert "--mmproj" not in result.message
    cfg = json.loads(result.run_path.read_text(encoding="utf-8"))
    assert cfg["vision"]["mmproj"] == row["mmproj"]
    assert "--mmproj" not in cfg["args"]
    assert cfg["engine_notes"]


def test_editor_names_the_model_and_shows_dirty_and_refusals(tmp_path: Path) -> None:
    """The one context line names the model; a change is visibly unsaved; a bad
    number names the allowed range instead of only a toast."""
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Flint-Q4.gguf", "flint")
    models.scan_folder(lab, str(tmp_path / "models"))

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")

            state = str(editor.query_one("#editor-state").render())
            assert "Flint-Q4" in state, "the model being edited is not named"
            assert "UNSAVED" not in state
            assert not editor.query("#editor-summary")

            # A valid change is kept in the catalog but is not a full save yet.
            editor._apply("ctx", "196608")
            await pilot.pause()
            state = str(editor.query_one("#editor-state").render())
            assert "UNSAVED" in state
            # The state row is on screen, not in a head the shell hides.
            assert editor.query_one("#editor-state").display is True
            assert editor.query_one("#editor-state").region.height == 1

            # A bad number refuses in place and names the whole allowed range.
            editor._apply("ctx", "999999")
            await pilot.pause()
            help_text = str(editor.query_one("#editor-status").render())
            assert "not saved" in help_text
            assert "131072 to 262144" in help_text

            assert editor.action_save().ok
            await pilot.pause()
            state = str(editor.query_one("#editor-state").render())
            assert "unsaved" not in state

    asyncio.run(check())


def test_save_as_new_creates_a_second_row_and_loads_it(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))
    row = models.load_rows(lab).rows[0]
    old_id = str(row["id"])
    old_gguf = str(row["gguf"])
    old_ctx = str(row["ctx"])

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")

            await pilot.press("S")
            await pilot.pause()
            screen = pilot.app.screen
            assert screen.__class__.__name__ == "PromptScreen"
            input_widget = screen.query_one("#prompt-input")
            assert str(input_widget.value).startswith(row["name"])
            input_widget.value = "Qwen 262k"
            screen.action_accept()
            await pilot.pause()
            await pilot.pause()

            rows = models.load_rows(lab).rows
            assert len(rows) == 2
            made = next(item for item in rows if item["name"] == "Qwen 262k")
            assert made["id"] != old_id
            assert str(made["gguf"]) == old_gguf
            assert str(made["ctx"]) == old_ctx
            assert editor.model_id == made["id"]
            assert editor.model_row["name"] == "Qwen 262k"

            # Cancelling creates nothing.
            await pilot.press("S")
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            assert len(models.load_rows(lab).rows) == 2

    asyncio.run(check())


def test_R_saves_the_dirty_row_before_it_asks_to_run(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))
    row = models.load_rows(lab).rows[0]

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            await open_editor(pilot, lab)
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            editor._apply("ctx", "196608")
            assert str(editor.model_row["ctx"]) == "196608"

            await pilot.press("R")
            await pilot.pause()
            saved = models.find_row(lab, row["id"])
            assert saved is not None
            assert str(saved["ctx"]) == "196608"
            assert saved.get("saved")
            assert pilot.app.screen.__class__.__name__ == "Dialog"
            await pilot.press("escape")
            await pilot.pause()

    asyncio.run(check())


def test_copy_of_a_row_keeps_the_file_and_context_and_gets_a_new_id(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp_path / "models"))
    row = models.load_rows(lab).rows[0]

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            result = page.copy(row, "Qwen variant")
            assert result.ok, result.message
            copy = result.data
            assert copy["id"] != row["id"]
            assert copy["gguf"] == row["gguf"]
            assert str(copy["ctx"]) == str(row["ctx"])

    asyncio.run(check())

# --------------------------------------------------------------------------
# Phase 4: one prompt, one flag map, one model facade
# --------------------------------------------------------------------------
def test_the_three_prompt_imports_are_one_component() -> None:
    from hyperlab.components.dialog.prompt import PromptScreen
    from hyperlab.pages.editor.prompt import PromptScreen as editor_prompt
    from hyperlab.pages.models.screens import PromptScreen as models_prompt

    assert editor_prompt is PromptScreen
    assert models_prompt is PromptScreen


def test_the_flag_to_field_map_has_one_owner() -> None:
    from hyperlab.pages.editor.panels.flag_list.panel import FIELD_FOR_FLAG
    from hyperlab.services import flags

    assert FIELD_FOR_FLAG is flags.FLAG_FIELD_MAP
    assert flags.FLAG_FIELD_MAP["--max-context"] == "ctx"
    # Two fields share the phase-swap flag; the first one stays canonical.
    assert flags.FLAG_FIELD_MAP["--phase-swap"] == "phase_prefill"


def test_the_model_service_is_a_facade_over_focused_modules() -> None:
    from hyperlab.services import model_families, model_rows, model_scan

    assert models.FAMILIES is model_families.FAMILIES
    assert models.load_rows is model_rows.load_rows
    assert models.discovered_files is model_scan.discovered_files
