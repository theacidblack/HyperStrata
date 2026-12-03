"""The expert cache policy and staging size reach the run config.

The engine takes ``--expert-policy classic|adaptive`` and
``--expert-stage-mib N``.  Dropping either field from the arch table, the args
maps, the flag registry or the flag docs must fail this test.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import archs, args, flag_docs, flags, runconfig  # noqa: E402

ARCHES = ("qwen35moe", "flint", "inkling2")


def make_lab(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        dev_root=tmp_path / "dev",
        run_dir=tmp_path / "run",
        logs_dir=tmp_path / "logs",
        packs_dir=tmp_path / "packs",
        settings_file=tmp_path / "settings.json",
        engine_file=tmp_path / "build" / "hyper.exe",
    )


def test_the_arch_table_carries_the_two_cache_fields() -> None:
    assert archs.ArchRow.__dataclass_fields__["expert_policy"].default == "adaptive"
    assert archs.ArchRow.__dataclass_fields__["expert_stage_mib"].default == 0
    for arch in ARCHES:
        row = archs.arch_row(arch)
        assert row is not None
        assert row.expert_policy == "adaptive", arch
        assert row.expert_stage_mib == 0, arch


def test_the_args_maps_carry_both_field_pairs() -> None:
    assert args.ARG_FIELD_PAIRS["--expert-policy"] == "expert_policy"
    assert args.ARG_FIELD_PAIRS["--expert-stage-mib"] == "expert_stage_mib"
    assert args._TEMPLATE_FIELDS["expert_policy"] == "--expert-policy"
    assert args._TEMPLATE_FIELDS["expert_stage_mib"] == "--expert-stage-mib"
    for arch in ARCHES:
        mapping = args.new_model_flags(arch)
        assert mapping["--expert-policy"] == "adaptive", arch
        assert mapping["--expert-stage-mib"] == "", arch


def test_the_run_config_carries_policy_and_only_a_positive_stage(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    row = {
        "id": "expert-test",
        "name": "Expert test",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": "expert.gguf",
    }
    args.initialize(row)

    cfg = runconfig.build_run_config(row, lab)
    argv = cfg["args"]
    assert argv[argv.index("--expert-policy") + 1] == "adaptive"
    assert "--expert-stage-mib" not in argv

    args.set_model_arg_value(row, "--expert-stage-mib", "512")
    mapping = args.convert_args_to_map(row)
    assert mapping["--expert-policy"] == "adaptive"
    assert mapping["--expert-stage-mib"] == "512"
    cfg = runconfig.build_run_config(row, lab)
    argv = cfg["args"]
    assert argv[argv.index("--expert-stage-mib") + 1] == "512"

    args.set_model_arg_value(row, "--expert-stage-mib", "0")
    cfg = runconfig.build_run_config(row, lab)
    assert "--expert-stage-mib" not in cfg["args"]


def test_the_registry_and_docs_carry_both_rows() -> None:
    for name, default in (("--expert-policy", "adaptive"), ("--expert-stage-mib", "0")):
        flag_row = flags.flag(name)
        assert flag_row is not None, name
        assert flag_row.group == "TUNING", name
        assert flag_row.default == default, name
        assert flags.FIELD_FLAG_MAP[flag_row.field] == name, name
        assert flag_docs.is_documented(name, flag_row.field), name
    policy = flags.flag("--expert-policy")
    assert flags.flag_values("qwen35moe", policy) == ("classic", "adaptive")


def test_a_new_run_config_defaults_to_adaptive_for_all_three_arches(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    families = {
        "qwen35moe": "qwen36",
        "flint": "flint",
        "inkling2": "inkling2",
    }
    for arch, family in families.items():
        row = {
            "id": f"expert-{arch}",
            "name": f"Expert {arch}",
            "family": family,
            "arch": arch,
            "gguf": f"{arch}.gguf",
        }
        args.initialize(row)
        argv = runconfig.build_run_config(row, lab)["args"]
        assert argv[argv.index("--expert-policy") + 1] == "adaptive", arch


def test_classic_is_still_selectable_in_a_run_config(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    row = {
        "id": "expert-classic",
        "name": "Expert classic",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": "classic.gguf",
    }
    args.initialize(row)
    ok, why = flags.set_flag_value(row, flags.flag("--expert-policy"), "classic")
    assert ok, why
    argv = runconfig.build_run_config(row, lab)["args"]
    assert argv[argv.index("--expert-policy") + 1] == "classic"


def test_the_editor_puts_both_rows_in_the_experts_group() -> None:
    from hyperlab.pages.editor import layout

    experts = layout.GROUP_ITEMS["EXPERTS"]
    advanced = layout.GROUP_ITEMS["ADVANCED"]
    for token in ("--expert-policy", "--expert-stage-mib"):
        assert token in experts, token
        assert token not in advanced, token


def test_a_negative_stage_budget_is_refused() -> None:
    row = {"id": "neg", "name": "Neg", "family": "qwen36", "arch": "qwen35moe", "gguf": "n.gguf"}
    args.initialize(row)
    ok, why = flags.set_flag_value(row, flags.flag("--expert-stage-mib"), "-64")
    assert not ok
    assert "0" in why
    ok, _ = flags.set_flag_value(row, flags.flag("--expert-stage-mib"), "256")
    assert ok

