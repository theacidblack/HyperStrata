"""The expert cache policy, staging size and admission rule reach the run config.

The engine takes ``--expert-policy classic|adaptive``,
``--expert-stage-mib N`` and ``--expert-admit v1|v2``.  Dropping either field
from the arch table, the args maps, the flag registry or the flag docs must
fail this test.  Qwen4 ships the adaptive policy with admission v2; the other
three families keep the engine's classic policy and its v1 admission.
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


def test_the_shipped_qwen4_preset_carries_adaptive() -> None:
    from hyperlab.services import presets

    rows, _ = presets.read_presets(Path(__file__).resolve().parents[2] / "presets.json")
    qwen4 = [row for row in rows if row.get("family") == "qwen4"]
    assert qwen4, "the shipped preset list has a Qwen4 row"
    assert qwen4[0].get("fields", {}).get("expert_policy") == "adaptive"


def test_the_arch_table_carries_the_two_cache_fields() -> None:
    assert archs.ArchRow.__dataclass_fields__["expert_policy"].default == "classic"
    assert archs.ArchRow.__dataclass_fields__["expert_stage_mib"].default == 0
    for arch in ARCHES:
        row = archs.arch_row(arch)
        assert row is not None
        assert row.expert_policy == "classic", arch
        assert row.expert_stage_mib == 0, arch


def test_the_args_maps_carry_both_field_pairs() -> None:
    assert args.ARG_FIELD_PAIRS["--expert-policy"] == "expert_policy"
    assert args.ARG_FIELD_PAIRS["--expert-stage-mib"] == "expert_stage_mib"
    assert args._TEMPLATE_FIELDS["expert_policy"] == "--expert-policy"
    assert args._TEMPLATE_FIELDS["expert_stage_mib"] == "--expert-stage-mib"
    for arch in ARCHES:
        mapping = args.new_model_flags(arch)
        assert mapping["--expert-policy"] == "classic", arch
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
    assert argv[argv.index("--expert-policy") + 1] == "classic"
    assert "--expert-stage-mib" not in argv

    args.set_model_arg_value(row, "--expert-stage-mib", "512")
    mapping = args.convert_args_to_map(row)
    assert mapping["--expert-policy"] == "classic"
    assert mapping["--expert-stage-mib"] == "512"
    cfg = runconfig.build_run_config(row, lab)
    argv = cfg["args"]
    assert argv[argv.index("--expert-stage-mib") + 1] == "512"

    args.set_model_arg_value(row, "--expert-stage-mib", "0")
    cfg = runconfig.build_run_config(row, lab)
    assert "--expert-stage-mib" not in cfg["args"]


def test_the_registry_and_docs_carry_both_rows() -> None:
    for name, default in (("--expert-policy", "classic"), ("--expert-stage-mib", "0")):
        flag_row = flags.flag(name)
        assert flag_row is not None, name
        assert flag_row.group == "TUNING", name
        assert flag_row.default == default, name
        assert flags.FIELD_FLAG_MAP[flag_row.field] == name, name
        assert flag_docs.is_documented(name, flag_row.field), name
    policy = flags.flag("--expert-policy")
    assert flags.flag_values("qwen35moe", policy) == ("classic", "adaptive")


def test_a_new_run_config_defaults_to_classic_for_all_three_arches(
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
        assert argv[argv.index("--expert-policy") + 1] == "classic", arch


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


def test_the_editor_puts_all_three_rows_in_the_experts_group() -> None:
    from hyperlab.pages.editor import layout

    experts = layout.GROUP_ITEMS["EXPERTS"]
    advanced = layout.GROUP_ITEMS["ADVANCED"]
    for token in ("--expert-policy", "--expert-stage-mib", "--expert-admit"):
        assert token in experts, token
        assert token not in advanced, token
        assert layout.flag_group(token) == "EXPERTS", token
    assert layout.flag_label("--expert-admit") == "expert admit"


def test_a_negative_stage_budget_is_refused() -> None:
    row = {"id": "neg", "name": "Neg", "family": "qwen36", "arch": "qwen35moe", "gguf": "n.gguf"}
    args.initialize(row)
    ok, why = flags.set_flag_value(row, flags.flag("--expert-stage-mib"), "-64")
    assert not ok
    assert "0" in why
    ok, _ = flags.set_flag_value(row, flags.flag("--expert-stage-mib"), "256")
    assert ok


# --------------------------------------------------------------------------
# --expert-admit: Qwen4 ships v2, the other three keep the engine's v1.
# --------------------------------------------------------------------------
def test_the_shipped_qwen4_preset_carries_admit_v2() -> None:
    from hyperlab.services import presets

    rows, _ = presets.read_presets(Path(__file__).resolve().parents[2] / "presets.json")
    qwen4 = [row for row in rows if row.get("family") == "qwen4"]
    assert qwen4, "the shipped preset list has a Qwen4 row"
    assert qwen4[0].get("fields", {}).get("expert_admit") == "v2"
    for row in rows:
        if row.get("family") == "qwen4":
            continue
        assert row.get("fields", {}).get("expert_admit", "") == "", row.get("family")


def test_the_arch_table_carries_admit_only_for_qwen4() -> None:
    assert archs.ArchRow.__dataclass_fields__["expert_admit"].default == ""
    qwen4 = archs.arch_row("qwen4exp")
    assert qwen4 is not None
    assert qwen4.expert_admit == "v2"
    for arch in ARCHES:
        row = archs.arch_row(arch)
        assert row is not None
        assert row.expert_admit == "", arch


def test_the_args_maps_carry_the_admit_pair() -> None:
    assert args.ARG_FIELD_PAIRS["--expert-admit"] == "expert_admit"
    assert args._TEMPLATE_FIELDS["expert_admit"] == "--expert-admit"


def test_new_model_flags_ships_admit_v2_for_qwen4_only() -> None:
    mapping = args.new_model_flags("qwen4exp", template={})
    assert mapping["--expert-admit"] == "v2"
    for arch in ARCHES:
        mapping = args.new_model_flags(arch, template={})
        assert mapping["--expert-admit"] == "", arch


def test_the_registry_and_docs_carry_the_admit_row() -> None:
    flag_row = flags.flag("--expert-admit")
    assert flag_row is not None
    assert flag_row.group == "TUNING"
    assert flag_row.kind == "text"
    assert flag_row.default == ""
    assert flag_row.field == "expert_admit"
    assert flags.FIELD_FLAG_MAP["expert_admit"] == "--expert-admit"
    assert flag_docs.is_documented("--expert-admit", "expert_admit")
    assert "placement only" in flag_row.help
    assert flags.flag_values("qwen4exp", flag_row) == ("v1", "v2")


def test_the_admission_flag_takes_only_v1_or_v2() -> None:
    row = {"id": "admit", "name": "Admit", "family": "qwen4", "arch": "qwen4exp", "gguf": "a.gguf"}
    args.initialize(row)
    ok, why = flags.set_flag_value(row, flags.flag("--expert-admit"), "v3")
    assert not ok
    assert "v1" in why and "v2" in why
    ok, why = flags.set_flag_value(row, flags.flag("--expert-admit"), "v1")
    assert ok, why
    assert args.convert_args_to_map(row)["--expert-admit"] == "v1"
    ok, why = flags.set_flag_value(row, flags.flag("--expert-admit"), "v2")
    assert ok, why
    assert args.convert_args_to_map(row)["--expert-admit"] == "v2"



def test_the_cache_envs_are_opt_in_and_registry_driven(tmp_path: Path) -> None:
    """No arch writes the cache generation or heat cadence unless its row sets it.

    The engine's compiled default is v1, and it writes the heat map only at
    unload; the launcher must not override either with an unconditional literal.
    A row choice reaches the run config through the registry row instead.
    """
    lab = make_lab(tmp_path)
    rows = {
        "qwen4exp": ("qwen4", "qwen4"),
        "qwen35moe": ("qwen36", "qwen36"),
        "flint": ("flint", "flint"),
        "inkling2": ("inkling2", "inkling2"),
    }
    for arch, (family, flag_family) in rows.items():
        row = {
            "id": f"cache-{arch}",
            "name": f"Cache {arch}",
            "family": flag_family,
            "arch": arch,
            "gguf": f"{arch}.gguf",
        }
        args.initialize(row)
        cfg = runconfig.build_run_config(row, lab)
        env = cfg.get("env") or {}
        assert "HYPER_EXPERT_CACHE" not in env, (arch, env)
        assert "HYPER_HEATMAP_EVERY" not in env, (arch, env)
        if arch == "qwen4exp":
            assert "128" == cfg["args"][cfg["args"].index("--expert-stage-mib") + 1]
        else:
            assert "--expert-stage-mib" not in cfg["args"], arch

    # An explicit choice is written by its registry row, not by a literal.
    row = {
        "id": "cache-choice",
        "name": "Cache choice",
        "family": "qwen4",
        "arch": "qwen4exp",
        "gguf": "qwen4exp.gguf",
    }
    args.initialize(row)
    ok, why = flags.set_flag_value(row, flags.flag("HYPER_EXPERT_CACHE"), "v2")
    assert ok, why
    ok, why = flags.set_flag_value(row, flags.flag("HYPER_HEATMAP_EVERY"), "4096")
    assert ok, why
    env = runconfig.build_run_config(row, lab)["env"]
    assert env["HYPER_EXPERT_CACHE"] == "v2"
    assert env["HYPER_HEATMAP_EVERY"] == "4096"

    # Both rows are editable, default to the engine's own value, and document it.
    for name, default in (("HYPER_EXPERT_CACHE", "unset"), ("HYPER_HEATMAP_EVERY", "0")):
        flag_row = flags.flag(name)
        assert flag_row is not None, name
        assert flag_row.env is True and flag_row.row_set is True, name
        assert flag_row.default == default, name
        assert flag_docs.is_documented(name), name
