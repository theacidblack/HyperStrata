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
from strata_lab import catalog  # noqa: E402
from strata_lab.app import StrataLab  # noqa: E402
from strata_lab.pages.models.panels.model_table.panel import ModelTablePanel  # noqa: E402
from strata_lab.services import gguf, models  # noqa: E402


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
    assert names == [
        "Flint-40B-A2.5B-UD-Q4_K_XL.gguf",
        "Inkling-2-Mini-UD-Q4_K_M.gguf",
        "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
    ]
    assert result.unreadable == 0
    assert not (tmp_path / "repo-models.json").exists()
    saved = json.loads(lab.runtime_models_file.read_text(encoding="utf-8"))
    assert len(saved["models"]) == 3
    qwen = next(row for row in saved["models"] if row["family"] == "qwen36")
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
    assert [models.model_state(row).word for row in loaded] == [
        "ready",
        "missing",
        "no file",
        "not ready",
    ]
    assert "24-layer" in models.model_state(loaded[3]).reason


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
    row["ctx"] = 4096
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
# 6. The Models page reads the scan and opens the editor
# --------------------------------------------------------------------------
def test_models_page_lists_rows_and_opens_the_editor(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_gguf(tmp_path / "models" / "Qwen3.6-Q4.gguf", "qwen35moe", nextn=1)
    write_gguf(tmp_path / "models" / "Flint-Q4.gguf", "flint")
    models.scan_folder(lab, str(tmp_path / "models"))

    async def check() -> None:
        async with StrataLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            table = pilot.app.query_one("#models-table", DataTable)
            assert table.row_count == 2
            page = pilot.app.query_one("#page-models")
            page.action_new()
            await pilot.pause()
            assert table.row_count == 3
            first = pilot.app.query_one("#page-models").query_one(ModelTablePanel).rows[0]
            page.open_editor(str(first.get("id")))
            await pilot.pause()
            await pilot.pause()
            assert pilot.app.query_one("#page-host").current == "page-editor"
            assert pilot.app.query_one("#page-editor") is not None
            assert pilot.app.query_one("#editor-fields", DataTable).row_count > 0

    asyncio.run(check())
