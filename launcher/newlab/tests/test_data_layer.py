"""The data layer: arch table, flags, args, presets, discovery, catalog,
run config, gates and engines.  Temp folders only; no engine is started."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab.services import (  # noqa: E402
    archs,
    args,
    catalog_store,
    discovery,
    engines,
    flags,
    gates,
    presets,
    runconfig,
)

SHIPPED_PRESETS = NEWLAB_DIR.parent / "presets.json"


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
        packs_dir=home / "packs",
        presets_file=SHIPPED_PRESETS,
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


# --------------------------------------------------------------------------
# C07: arch table
# --------------------------------------------------------------------------
def test_arch_table_has_three_families_and_helpers() -> None:
    assert [row.family for row in archs.arch_table()] == ["qwen36", "flint", "inkling2", "qwen4"]
    assert archs.family_for_arch("clover_moe") == "qwen36"
    assert archs.family_for_arch("nope") == ""
    assert archs.arch_flag_name("tiel36") == "qwen35moe"
    assert archs.arch_flag_name("inkling2") == "inkling2"
    assert archs.kv_formats("flint") == ("q4_0", "q8_0", "fp16")
    assert archs.kv_formats("inkling2") == ("q4_0", "q8_0", "fp16")
    assert archs.test_vision("qwen35moe") is True
    assert archs.test_vision("clover_moe") is False
    assert archs.test_vision("flint") is False
    assert archs.draft_kinds("qwen36") == ("mtp", "file")
    assert archs.draft_kinds("flint") == ()
    assert archs.draft_kinds("inkling2") == ("file",)
    assert archs.is_refused("inkling2_loop") is False
    assert archs.family_for_arch("inkling2_loop") == "inkling2"
    assert archs.is_refused("llama") and "not one of the supported families" in archs.refused_note("llama")
    assert archs.is_refused("qwen35moe") is False
    assert archs.guess_family("Cyber-Tiel-Q4.gguf") == "tiel36"
    assert archs.guess_family("Qwen3.6-35B.gguf") == "qwen36"
    assert archs.guess_family("Inkling-2-Mini.gguf") == "inkling2"
    assert archs.flag_archs("inkling2", "--loop-bf16") == ("inkling2",)
    assert archs.arch_row("inkling2").loop_from == 6
    assert archs.arch_row("inkling2").loop_to == 18
    assert archs.arch_row("inkling2").loop_runs == 3
    assert archs.blurb("tiel36").startswith(": Cyber-Tiel")


# --------------------------------------------------------------------------
# C06: flag and env registry
# --------------------------------------------------------------------------
def test_flag_registry_and_extra_round_trip() -> None:
    names = {row.name for row in flags.flag_registry()}
    assert {"--max-context", "--kv", "--phase-swap", "--draft", "--mtp", "--ngram"} <= names
    assert "--no-draft" not in names and "--lookup" not in names
    assert {row.name for row in flags.all_rows() if row.env} >= {"HYPER_GDN_MMA"}
    assert flags.flag("--kv").field == "kv"
    assert flags.flag_for_field("phase_decode").name == flags.PHASE_SWAP
    assert flags.flag("--window").editor_kind == "field"
    assert flags.flag("--stage-mib").editor_kind == "step"
    assert flags.flag("--images").editor_kind == "text"
    assert flags.PHASE_SWAP_FIELDS == ("phase_prefill", "phase_decode")
    assert flags.SWITCH_TWINS["--kv-rotate"] == "kv_rotate"

    extra = flags.set_extra_flag("", "--skip-weight", "0.1", False)
    assert flags.extra_flag(extra, "--skip-weight", "number") == (True, "0.1")
    assert flags.set_extra_flag(extra, "--skip-weight", "", True) == ""
    assert flags.set_extra_flag("--foo 1 --bar", "--bar", "", True) == "--foo 1"


def test_flag_value_reads_args_and_kv_twin() -> None:
    row = {"arch": "qwen35moe", "family": "qwen36"}
    args.initialize(row)
    assert flags.flag_value(row, flags.flag("--max-context")) == "131072"
    assert flags.flag_value(row, flags.flag("--kv")) == "q4_0"
    ok, why = flags.set_flag_value(row, flags.flag("--kv"), "q8_0")
    assert ok, why
    assert args.get_model_arg_value(row, "--kv") == "q8_0"
    assert flags.set_flag_value(row, flags.flag("--kv"), "int8")[0] is False
    assert flags.step_flag(row, flags.flag("--window"), -1)
    assert int(args.get_model_arg_value(row, "--window")) >= 1


# --------------------------------------------------------------------------
# C05: args map, templates, caps and MTP
# --------------------------------------------------------------------------
def test_new_model_flags_is_per_arch() -> None:
    qwen = args.new_model_flags("qwen35moe")
    flint = args.new_model_flags("flint")
    inkling = args.new_model_flags("inkling2")
    assert qwen["--cache-bias"] == "0"
    assert "--cache-bias" not in flint
    assert qwen["--window"] == "8"
    assert flint["--window"] == "8"  # engine effective default (engine.cpp load rule)
    assert inkling["--attn-requant"] == "q5_0"
    assert inkling["--loop-bf16"] == "on"
    assert inkling["--ngram"] == "on"
    assert inkling["--ngram-match"] == "3"  # engine effective default
    assert "--attn-requant" in inkling and "--attn-requant" not in qwen
    assert qwen["--draft"] == "off" and qwen["--mtp"] == "on"
    assert flint["--draft"] == "off" and flint["--mtp"] == "off"
    assert flint["--ngram"] == "on" and qwen["--ngram"] == "on"


def test_args_round_trip_repair_and_normalize() -> None:
    row = {
        "id": "qwen",
        "arch": "qwen35moe",
        "family": "qwen36",
        "ctx": "65536",
        "kv": "q8_0",
        "threads": 6,
        "batch": 1024,
        "temp": 0.7,
        "extra": "--layer-split 2 --unknown-token 5",
        "draft": True,
    }
    assert args.initialize(row) is True
    mapping = args.convert_args_to_map(row)
    assert mapping["--max-context"] == "65536"
    assert mapping["--kv"] == "q8_0"
    assert mapping["--threads"] == "6"
    assert mapping["--temperature"] == "0.7"
    assert mapping["--layer-split"] == "2"
    assert row["extra"] == "--unknown-token 5"
    assert args.initialize(row) is False

    del mapping["--top-p"]
    args.set_model_args(row, mapping)
    assert args.repair(row) is True
    assert args.convert_args_to_map(row)["--top-p"] == ""

    mapping = args.convert_args_to_map(row)
    mapping["--slots"] = "4"
    mapping["--batch"] = "1024"
    mapping["--skip-weight"] = "0.05"
    mapping["--tail-skip"] = "2"
    args.set_model_args(row, mapping)
    assert args.normalize(row) is True
    mapping = args.convert_args_to_map(row)
    assert mapping["--batch"] == ""
    assert mapping["--tail-skip"] == ""
    argv = args.model_engine_args(row)
    assert "--batch" not in argv and "--slots" in argv
    assert "--tail-skip" not in argv and "--skip-weight" in argv


def test_apply_caps_follows_the_file(tmp_path: Path) -> None:
    no_mtp = write_gguf(tmp_path / "Qwen.gguf", "qwen35moe", nextn=0)
    row = {"arch": "qwen35moe", "family": "qwen36", "gguf": str(no_mtp)}
    mapping = args.new_model_flags("qwen35moe")
    mapping["--draft-vocab"] = "131072"
    assert args.apply_caps(row, mapping) is True
    assert mapping["--draft"] == "off"
    assert mapping["--mtp"] == "off"
    assert mapping["--draft-vocab"] == ""

    with_mtp = write_gguf(tmp_path / "Qwen-MTP.gguf", "qwen35moe", nextn=1)
    row = {"arch": "qwen35moe", "family": "qwen36", "gguf": str(with_mtp)}
    mapping = {"--mtp": "on", "--draft": "on", "--draft-vocab": ""}
    assert args.apply_caps(row, mapping) is True
    assert mapping["--mtp"] == "on"
    assert mapping["--draft"] == "off"
    assert mapping["--draft-vocab"] == "131072"

    # The file decides the default, not the owner's switch: an explicit off survives a save.
    row = {"arch": "qwen35moe", "family": "qwen36", "gguf": str(with_mtp)}
    mapping = {"--mtp": "off", "--draft": "off", "--draft-vocab": "131072"}
    assert args.apply_caps(row, mapping) is True
    assert mapping["--mtp"] == "off"
    assert mapping["--draft-vocab"] == ""
    assert row["mtp"] is False

    vision = write_gguf(tmp_path / "Clover.gguf", "clover_moe", nextn=0)
    row = {"arch": "clover_moe", "family": "qwen36", "gguf": str(vision), "vision": True}
    mapping = {"--mtp": "on"}
    assert args.apply_caps(row, mapping) is True
    assert row["vision"] is False


def test_mtp_setting_rules(tmp_path: Path) -> None:
    no_mtp = write_gguf(tmp_path / "Qwen.gguf", "qwen35moe", nextn=0)
    row = {"arch": "qwen35moe", "family": "qwen36", "gguf": str(no_mtp), "args": {}}
    args.initialize(row)
    args.set_model_arg_value(row, "--mtp", "on")
    assert "no MTP block" in args.mtp_setting(row)
    args.set_model_arg_value(row, "--mtp", "off")
    assert args.mtp_setting(row) == ""

    mtp = write_gguf(tmp_path / "Qwen-MTP.gguf", "qwen35moe", nextn=1)
    row = {"arch": "qwen35moe", "family": "qwen36", "gguf": str(mtp), "args": {}}
    args.initialize(row)
    args.set_model_arg_value(row, "--mtp", "on")
    assert args.mtp_setting(row) == ""
    args.set_model_arg_value(row, "--draft", "on")
    args.set_model_arg_value(row, "--mtp", "on")
    args.set_model_arg_value(row, "--batch-mtp", "on")
    args.set_model_arg_value(row, "--batch", "0")
    assert "batch of 1 or more" in args.mtp_setting(row)
    args.set_model_arg_value(row, "--batch", "4")
    assert args.mtp_setting(row) == ""
    args.set_model_arg_value(row, "--window", "0")
    assert "window must be 1" in args.mtp_setting(row)


# --------------------------------------------------------------------------
# C08: presets
# --------------------------------------------------------------------------
def test_presets_shipped_and_user_merge(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    qwen = presets.list_presets(lab, "qwen36")
    assert qwen and qwen[0]["name"] == "Qwen3.6 131k"
    assert presets.list_presets(lab, "tiel36")[0]["family"] == "qwen36"
    assert presets.list_presets(lab, "flint")[0]["fields"]["window"] == 8  # engine effective default
    assert presets.list_presets(lab, "") == []
    assert presets.default_preset(lab, "inkling2")["family"] == "inkling2"
    assert presets.arch_template(lab, "qwen35moe")["family"] == "qwen36"

    row = {"id": "q", "arch": "qwen35moe", "family": "qwen36"}
    presets.apply_preset(row, presets.default_preset(lab, "qwen36"))
    assert row["ctx"] == 131072
    assert row["kv_rotate"] is True
    assert row["preset"] == "Qwen3.6 131k"
    assert args.get_model_arg_value(row, "--max-context") == "131072"
    assert args.get_model_arg_value(row, "--kv-rotate") == "on"

    fields = presets.preset_fields_from_model(row)
    fields["ctx"] = 65536
    assert presets.save_user_preset(lab, "qwen36", "Mine", fields)
    listed = presets.list_presets(lab, "qwen36")
    assert [item["name"] for item in listed][-1] == "Mine"
    saved = json.loads((lab.lab_home / "presets.json").read_text(encoding="utf-8"))
    assert saved[0]["note"] == "saved from a launcher"
    assert presets.save_user_preset(lab, "qwen36", "", fields) is False


# --------------------------------------------------------------------------
# C10/C11: discovery
# --------------------------------------------------------------------------
def test_find_ggufs_is_recursive(tmp_path: Path) -> None:
    write_gguf(tmp_path / "a.gguf", "flint")
    write_gguf(tmp_path / "sub" / "deep" / "b.gguf", "inkling2")
    (tmp_path / "sub" / "note.txt").write_text("x", encoding="utf-8")
    found = discovery.find_ggufs(tmp_path)
    assert [path.name for path in found] == ["a.gguf", "b.gguf"]
    assert discovery.find_ggufs(tmp_path / "missing") == []


def test_mmproj_candidates_same_folder_first(tmp_path: Path) -> None:
    model = write_gguf(tmp_path / "models" / "Qwen.gguf", "qwen35moe")
    same = write_gguf(tmp_path / "models" / "mmproj-F16.gguf", "clip")
    write_gguf(tmp_path / "models" / "sub" / "mmproj-Q8.gguf", "clip")
    candidates = discovery.mmproj_candidates({"gguf": str(model), "arch": "qwen35moe"})
    assert candidates[0].path == str(same)
    assert candidates[0].where == "same folder"
    assert discovery.find_mmproj(str(model)) == str(same)
    assert discovery.mmproj_candidates({"gguf": str(model), "arch": "flint"}) == []


def test_draft_candidates_apply_every_gate(tmp_path: Path) -> None:
    # One private folder: the candidate scope also looks in nearby folders, and
    # a sibling test folder named "...plain..." would otherwise match this check.
    folder = tmp_path / "models"
    model = write_gguf(folder / "Qwen.gguf", "qwen35moe", nextn=0, pad=40000)
    good = write_gguf(folder / "Qwen-draft-Q4_0.gguf", "qwen35moe", nextn=0)
    write_gguf(folder / "Qwen-plain.gguf", "qwen35moe", nextn=0)
    write_gguf(folder / "other-draft.gguf", "qwen35moe", nextn=0, vocab=99)
    row = {"arch": "qwen35moe", "family": "qwen36", "gguf": str(model), "kv": "q4_0"}
    found = discovery.draft_candidates(row)
    paths = {item.path for item in found}
    assert str(good) in paths
    assert str(model) not in paths
    assert all("plain" not in item for item in paths)
    wrong_vocab = next(item for item in found if item.path.endswith("other-draft.gguf"))
    assert wrong_vocab.ok is False and "vocabulary" in wrong_vocab.reason
    # a catalog file is never a draft candidate
    hidden = discovery.draft_candidates(row, catalog_paths=[str(good)])
    assert str(good) not in {item.path for item in hidden}
    # a family without a separate draft has no candidates
    flint = write_gguf(tmp_path / "Flint.gguf", "flint", nextn=0)
    assert discovery.draft_candidates({"arch": "flint", "gguf": str(flint)}) == []
    # a model with its own MTP block has none either
    mtp = write_gguf(tmp_path / "Qwen-MTP.gguf", "qwen35moe", nextn=1, pad=40000)
    assert discovery.draft_candidates({"arch": "qwen35moe", "gguf": str(mtp)}) == []
    # dflash belongs to Inkling only
    dflash = write_gguf(tmp_path / "Qwen-dflash.gguf", "dflash")
    assert "Inkling 2" in discovery.draft_problem(row, str(dflash))


def test_gguf_header_has_the_data_layer_fields(tmp_path: Path) -> None:
    path = write_gguf(tmp_path / "Q.gguf", "qwen35moe", name="Qwen test", nextn=2, vocab=48)
    header = discovery.header_for(path)
    assert header.readable and header.arch == "qwen35moe"
    assert header.name == "Qwen test"
    assert header.quant == "Q4_K_M"
    assert header.context == 131072
    assert header.nextn == 2
    assert header.vocab == 48
    assert header.layers == 24
    assert header.experts == 64
    assert header.model_bytes == path.stat().st_size


# --------------------------------------------------------------------------
# C01-C04: catalog store
# --------------------------------------------------------------------------
def test_atomic_write_round_trip_keeps_bak(tmp_path: Path) -> None:
    path = tmp_path / "models.json"
    catalog_store.atomic_write(path, "one")
    catalog_store.atomic_write(path, "two")
    assert path.read_text(encoding="utf-8") == "two"
    assert Path(str(path) + ".bak").read_text(encoding="utf-8") == "one"
    assert not Path(str(path) + ".tmp").exists()


def test_unique_model_id_is_stable_and_suffixed() -> None:
    first = catalog_store.unique_model_id("qwen36", r"C:\Models\Qwen.gguf")
    assert first == catalog_store.unique_model_id("qwen36", r"c:\models\qwen.GGUF")
    assert len(first.rsplit("-", 1)[-1]) == 8
    second = catalog_store.unique_model_id("qwen36", r"C:\Models\Qwen.gguf", taken=[first])
    assert second == first + "-2"
    third = catalog_store.unique_model_id("qwen36", r"C:\Models\Qwen.gguf", taken=[first, second])
    assert third == first + "-3"


def test_merge_catalog_by_id_user_wins() -> None:
    defaults = [{"id": "a", "ctx": 1, "name": "shipped"}, {"id": "b", "ctx": 2}]
    user = [{"id": "b", "name": "mine"}, {"id": "c", "ctx": 3}]
    merged = catalog_store.merge_catalog(defaults, user)
    assert [row["id"] for row in merged] == ["a", "b", "c"]
    assert merged[1]["ctx"] == 2 and merged[1]["name"] == "mine"


def test_load_quarantines_damage_and_opens_bak(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    lab.runtime_models_file.write_text("{not json", encoding="utf-8")
    backup = {"models": [{"id": "keep-me", "gguf": "x.gguf", "arch": "flint"}]}
    Path(str(lab.runtime_models_file) + ".bak").write_text(json.dumps(backup), encoding="utf-8")
    # A plain read never writes: the damaged file stays and the bak opens.
    state = catalog_store.load_catalog(lab)
    assert [row["id"] for row in state.rows] == ["keep-me"]
    assert state.notes and "damaged" in state.notes[0]
    assert state.needs_repair is True
    assert lab.runtime_models_file.exists()
    assert not list(lab.lab_home.glob("models.json.bad-*"))
    # The explicit maintenance step quarantines it and saves the good copy.
    repaired = catalog_store.repair_catalog(lab)
    assert [row["id"] for row in repaired.rows] == ["keep-me"]
    assert list(lab.lab_home.glob("models.json.bad-*"))
    assert json.loads(lab.runtime_models_file.read_text(encoding="utf-8"))["models"][0]["id"] == "keep-me"


def test_save_refuses_an_unreadable_catalog(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    lab.runtime_models_file.write_text("{not json", encoding="utf-8")
    with pytest.raises(catalog_store.CatalogUnreadable):
        catalog_store.save_catalog(lab, [{"id": "a"}])
    assert lab.runtime_models_file.read_text(encoding="utf-8") == "{not json"


def test_catalog_merge_drops_seed_ids_without_a_file(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    lab.models_file.write_text(
        json.dumps({"models": [{"id": "seed", "gguf": "", "arch": "flint"}]}),
        encoding="utf-8",
    )
    lab.runtime_models_file.write_text(
        json.dumps({"models": [{"id": "seed", "gguf": "x.gguf", "arch": "flint"}]}),
        encoding="utf-8",
    )
    state = catalog_store.load_catalog(lab)
    assert [row["id"] for row in state.rows] == ["seed"]
    lab.runtime_models_file.write_text(json.dumps({"models": []}), encoding="utf-8")
    assert catalog_store.load_catalog(lab).rows == []


# --------------------------------------------------------------------------
# C12/C14: run config and log rotate
# --------------------------------------------------------------------------
def test_run_config_fields_and_phase_pair(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    model = write_gguf(tmp_path / "Qwen.gguf", "qwen35moe", nextn=1, pad=40000)
    row = {
        "id": "qwen-test",
        "name": "Qwen",
        "title": "Qwen test",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": str(model),
        "ctx": 131072,
        "threads": 6,
        "batch": 1024,
        "temp": 0.6,
        "port": 8080,
        "phase_prefill": 0,
        "phase_decode": 0,
    }
    args.initialize(row)
    row["phase_prefill"] = 512
    row["phase_decode"] = 256
    args.sync_fields_to_args(row)
    path = runconfig.write_run_config(lab, row, preset="Qwen3.6 131k")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    assert path == lab.run_dir / "qwen-test.json"
    assert cfg["launcher_id"] == "qwen-test"
    assert cfg["model_name"] == "Qwen"
    assert cfg["display_name"] == "Qwen test"
    assert cfg["port"] == 8080 and cfg["open_browser"] is False
    assert cfg["tokenizer"] == str(lab.packs_dir / "qwen-test" / "tokenizer")
    assert cfg["log"] == str(lab.logs_dir / "qwen-test.engine.log")
    assert cfg["cwd"] == str(lab.dev_root)
    assert cfg["arch"] == "qwen35moe"
    assert cfg["env"] == {"HYPER_GDN_MMA": "1"}
    assert cfg["preset"] == "Qwen3.6 131k"
    assert cfg["sampling"]["temperature"] == pytest.approx(0.6)
    argv = cfg["args"]
    assert argv[0] == "--model" and argv[1] == str(model)
    assert argv[argv.index("--threads") + 1] == "6"
    assert argv[argv.index("--phase-swap") + 1] == "512,256"
    assert argv[argv.index("--expert-profile") + 1] == str(
        lab.packs_dir / "qwen-test" / "expert-profile.txt"
    )
    assert argv[argv.index("--mtp") + 1] == "on"
    assert argv[argv.index("--draft") + 1] == "off"
    assert "--no-draft" not in argv and "--lookup" not in argv


def test_rotate_run_log_keeps_the_previous_one(tmp_path: Path) -> None:
    log = tmp_path / "qwen.log"
    log.write_text("run", encoding="utf-8")
    previous = runconfig.rotate_run_log(log)
    assert previous == tmp_path / "qwen.previous.log"
    assert previous.read_text(encoding="utf-8") == "run"
    assert not log.exists()
    assert runconfig.rotate_run_log(tmp_path / "missing.log") is None


# --------------------------------------------------------------------------
# C09/C13: packs and gate notes
# --------------------------------------------------------------------------
def test_pack_pathyper_and_gate_note(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    row = {"id": "Qwen 35B/A3B", "gguf": "x.gguf", "arch": "qwen35moe"}
    assert gates.pack_key(row) == "Qwen_35B_A3B"
    assert gates.packs_root(lab) == lab.packs_dir
    assert gates.expert_profile_path(lab, row) == (
        lab.packs_dir / "Qwen_35B_A3B" / "expert-profile.txt"
    )
    assert gates.pack_key({}) == "model"

    row = {"id": "qwen", "arch": "qwen35moe", "family": "qwen36"}
    args.initialize(row)
    args.set_model_arg_value(row, "--no-graphs", "on")
    catalog_store.save_catalog(lab, [row])
    lab.run_dir.mkdir(parents=True, exist_ok=True)
    note = lab.run_dir / "qwen.json.gate.json"
    note.write_text(json.dumps({"launcher_id": "qwen", "removed": ["--no-graphs"]}), encoding="utf-8")
    result = gates.apply_gate_results(lab)
    assert result.count == 1
    assert not note.exists()
    saved = catalog_store.load_catalog(lab).rows[0]
    assert args.get_model_arg_value(saved, "--no-graphs") == "off"

    orphan = lab.run_dir / "gone.gate.json"
    orphan.write_text(json.dumps({"launcher_id": "gone", "removed": ["--kv"]}), encoding="utf-8")
    result = gates.apply_gate_results(lab)
    assert result.count == 0
    assert result.orphans and not orphan.exists()


# --------------------------------------------------------------------------
# C15: engine registry
# --------------------------------------------------------------------------
def test_engines_keep_is_clamped(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    assert engines.get_keep(lab) == 5
    engines.save_state(lab, 99, [])
    assert engines.load_state(lab).keep == 20
    assert engines.set_keep(lab, 0) == 1
    assert engines.set_keep(lab, 7) == 7
    assert "engines.json" in engines.load_state(lab).status


def test_engines_backup_restore_and_active(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    lab.engine_file.parent.mkdir(parents=True)
    lab.engine_file.write_bytes(b"engine-one")
    backup = engines.backup_engine(lab, stamp="2026-01-01-0000")
    assert backup is not None and backup.is_file()
    assert backup.parent == lab.backup_dir
    assert backup.read_bytes() == b"engine-one"
    assert any(row.get("file") == str(backup) for row in engines.list_engines(lab))
    assert engines.active(lab) is not None

    lab.engine_file.write_bytes(b"engine-two")
    restored = engines.restore_engine(lab, backup)
    assert restored == lab.engine_file
    assert lab.engine_file.read_bytes() == b"engine-one"
    row = engines.active(lab)
    assert row is not None and row.get("file", "").lower() == str(lab.engine_file).lower()
    assert engines.set_active(lab, "nope") is None

    engines.set_keep(lab, 1)
    old = engines.backup_engine(lab, stamp="2026-01-02-0000")
    assert old is not None
    removed = engines.prune(lab)
    assert len(removed) <= 1
    remaining = [item for item in lab.backup_dir.glob("hyper-*.exe")]
    assert len(remaining) <= 1


def test_probe_version_is_cached_by_path_size_and_mtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exe = tmp_path / "hyper.exe"
    exe.write_bytes(b"fake")
    calls = {"n": 0}

    def fake_run(*_args, **_kwargs):
        calls["n"] += 1
        return SimpleNamespace(stdout=b"hyper 0.2.0\ncuda arch 86;89\n", stderr=b"")

    monkeypatch.setattr(engines.subprocess, "run", fake_run)
    first = engines.probe_version(exe)
    second = engines.probe_version(exe)
    assert first.version == "0.2.0" and first.arch == ("86", "89")
    assert second.cached is True
    assert calls["n"] == 1

    def dead_run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired("hyper", 2)

    monkeypatch.setattr(engines.subprocess, "run", dead_run)
    exe.write_bytes(b"fake-two")
    assert engines.probe_version(exe).version == ""


@pytest.mark.real_lab_home
def test_run_logs_live_in_the_repo_unless_lab_home_is_set(
    monkeypatch, tmp_path: Path
) -> None:
    """The default log folder is dev/logs, ignored by git; LAB_HOME keeps its own."""
    monkeypatch.delenv("LAB_HOME", raising=False)
    lab = catalog.paths()
    assert lab.logs_dir == lab.dev_root / "logs"
    assert not str(lab.logs_dir).startswith(str(lab.lab_home))

    home = tmp_path / "home"
    monkeypatch.setenv("LAB_HOME", str(home))
    lab = catalog.paths()
    assert lab.logs_dir == home / "logs"

def test_no_test_writes_the_owners_lab_folder() -> None:
    """2026-12-02: a mounting test saved an empty catalog over 8 real models.

    conftest points LAB_HOME at a temporary folder for every test.  A test that
    needs the real default paths opts out with the ``real_lab_home`` marker.
    """
    import tempfile

    home = os.environ.get("LAB_HOME", "")
    assert home, "the suite must isolate LAB_HOME"
    assert Path(home).is_relative_to(Path(tempfile.gettempdir())), home
    assert catalog.paths().lab_home == Path(home)

def test_an_unreadable_catalog_is_left_alone_and_never_overwritten(
    tmp_path: Path, monkeypatch
) -> None:
    """A read error is not damage. 2026-12-02: the repair moved a good list.

    The repair path moved the file aside on any unreadable state, then saved an
    empty list.  A refused read reproduces that here.
    """
    from hyperlab.services import catalog_store

    home = tmp_path / "lab"
    home.mkdir()
    target = home / "models.json"
    target.write_text('{"models": [{"id": "keep"}]}', encoding="utf-8")
    real_read = Path.read_text

    def refuse(self, *args, **kwargs):
        if self == target:
            raise PermissionError(13, "the file is in use")
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refuse)

    lab = catalog.LabPaths(
        dev_root=tmp_path,
        lab_home=home,
        models_file=home / "models.repo.json",
        runtime_models_file=target,
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=tmp_path / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=tmp_path / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
    )
    state = catalog_store.load_catalog(lab)
    assert state.rows == []
    assert state.load_failed is True
    assert any("could not be read" in note for note in state.notes), state.notes
    monkeypatch.undo()
    assert target.is_file(), "the unreadable path must not be moved"
    assert "keep" in target.read_text(encoding="utf-8")
    assert not list(home.glob("models.json.bad-*")), "nothing was quarantined"
