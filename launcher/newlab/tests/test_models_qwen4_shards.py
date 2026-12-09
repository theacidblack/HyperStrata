"""Shard-aware sizes and the Qwen4 (ready) row.

A split GGUF is one model, so the Models list, the fit check and the memory
note count every shard.  A sibling with a different ``-of-`` total or a
different prefix is another model and is never summed.
"""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab.services import archs, models, presets, server  # noqa: E402

SHIPPED_PRESETS = Path(__file__).resolve().parents[2] / "presets.json"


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


def test_size_bytes_sums_both_shards(tmp_path: Path) -> None:
    first = write_gguf(tmp_path / "Model-00001-of-00002.gguf", "qwen35moe", pad=100)
    second = write_gguf(tmp_path / "Model-00002-of-00002.gguf", "qwen35moe", pad=250)
    total = first.stat().st_size + second.stat().st_size

    assert models.size_bytes({"gguf": str(first)}) == total
    assert models.size_bytes({"gguf": str(second)}) == total
    assert server.model_need_gib({"gguf": str(first)}) == total / (1024 ** 3)


def test_size_bytes_single_file_is_unchanged(tmp_path: Path) -> None:
    path = write_gguf(tmp_path / "Qwen-35B.gguf", "qwen35moe", pad=42)

    assert models.size_bytes({"gguf": str(path)}) == path.stat().st_size


def test_size_bytes_ignores_another_of_group(tmp_path: Path) -> None:
    first = write_gguf(tmp_path / "Model-00001-of-00002.gguf", "qwen35moe", pad=10)
    second = write_gguf(tmp_path / "Model-00002-of-00002.gguf", "qwen35moe", pad=20)
    write_gguf(tmp_path / "Model-00001-of-00003.gguf", "qwen35moe", pad=5000)
    write_gguf(tmp_path / "Model-extra-00001-of-00002.gguf", "qwen35moe", pad=7000)
    total = first.stat().st_size + second.stat().st_size

    assert models.size_bytes({"gguf": str(first)}) == total


def test_qwen4_row_is_ready_and_scannable(tmp_path: Path) -> None:
    family = models.family_for_arch("qwen4exp")
    assert family is not None and family.key == "qwen4"
    assert models.family_for_key("qwen4").display == "Qwen4"
    assert archs.family_for_arch("qwen4exp") == "qwen4"
    assert "qwen4exp" in archs.scan_names()
    assert not archs.is_refused("qwen4exp")

    path = write_gguf(tmp_path / "Qwen4-35B-A3B-Q4_K_M.gguf", "qwen4exp")
    state = models.model_state({"gguf": str(path), "arch": "qwen4exp"})
    assert state.word == "ready"

    lab = make_lab(tmp_path)
    result = models.scan_folder(lab, str(tmp_path), add=True)
    assert len(result.added) == 1
    assert result.added[0]["family"] == "qwen4"
    assert result.added[0]["arch"] == "qwen4exp"


def test_qwen4_launcher_preset_mirrors_qwen36_and_turns_mtp_on(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    preset = presets.default_preset(lab, "qwen4")
    assert preset is not None and preset["family"] == "qwen4"
    fields = preset["fields"]
    assert fields["ctx"] == 131072
    assert fields["kv"] == "q4_0"
    assert fields["batch"] == 1024
    assert fields["tail_skip"] == 2
    assert fields["mtp"] is True
    assert str(fields["mtp_guesses"]) == "auto"
    assert fields["window"] == 8
    # The repeat lookup fills the eight-row window, as the Qwen3.6 canon does; the PLE table is a
    # model weight and is not this switch.
    assert fields["ngram"] is True
    assert str(fields["ngram_guesses"]) == "auto"

    path = write_gguf(
        tmp_path / "Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf", "qwen4exp", nextn=1
    )
    row = models.launcher_row(lab, models.header_for(str(path)))
    mapping = row["args"]
    assert mapping["--max-context"] == "131072"
    assert mapping["--kv"] == "q4_0"
    assert mapping["--prompt-batch"] == "1024"
    assert mapping["--expert-policy"] == "adaptive"
    assert mapping["--tail-skip"] == "2"
    assert mapping["--mtp"] == "on"
    assert mapping["--mtp-guesses"] == "auto"
    assert mapping["--window"] == "8"
    assert mapping["--ngram"] == "on"
    assert mapping["--ngram-guesses"] == "auto"

    # The three shipped presets that were already there keep their values.
    for family_key, window, match in (
        ("qwen36", 8, 2),
        ("flint", 1, 0),
        ("inkling2", 1, 2),
    ):
        other = presets.default_preset(lab, family_key)["fields"]
        assert other["ctx"] == 131072
        assert other["kv"] == "q4_0"
        assert other["batch"] == 1024
        assert other["window"] == window
        assert other["ngram_match"] == match


def test_qwen4_model_row_sums_both_shards(tmp_path: Path) -> None:
    first = write_gguf(
        tmp_path / "Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf", "qwen4exp", pad=100
    )
    second = write_gguf(
        tmp_path / "Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf", "qwen4exp", pad=250
    )
    total = first.stat().st_size + second.stat().st_size
    lab = make_lab(tmp_path)

    row = models.launcher_row(lab, models.header_for(str(first)))
    assert row["family"] == "qwen4"
    assert row["arch"] == "qwen4exp"
    assert models.size_bytes(row) == total
    assert models.size_text(row) == f"{total / (1024 ** 3):.1f} GB"
    assert models.model_state(row).word == "ready"

