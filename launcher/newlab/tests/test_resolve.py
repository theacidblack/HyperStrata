"""X07: launch preflight order, every refusal and the unknown-flag gate."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab.services import resolve  # noqa: E402
from hyperlab.services.server import PortHolder  # noqa: E402


def make_lab(tmp: Path) -> catalog.LabPaths:
    dev = tmp / "dev"
    home = tmp / "lab"
    for path in (dev, home, home / "logs", home / "run", home / "packs"):
        path.mkdir(parents=True, exist_ok=True)
    (dev / "tools").mkdir(parents=True, exist_ok=True)
    (dev / "tools" / "strata_tokenizer.py").write_text("print('x')", encoding="utf-8")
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
        presets_file=tmp / "presets.json",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


def model(gguf: Path, **overrides) -> dict:
    row = {
        "id": "qwen-test",
        "name": "Qwen test",
        "title": "Qwen test",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": str(gguf),
        "port": 8099,
        "ctx": 131072,
        "kv": "q4_0",
        "threads": "6",
        "batch": "1024",
        "draft": False,
        "extra": "",
    }
    row.update(overrides)
    return row


def ready_pack(lab: catalog.LabPaths, row: dict) -> Path:
    folder = resolve.tokenizer_dir(lab, row)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("vocab.json", "token_type.json", "tokenizer.json", "merges.txt"):
        (folder / name).write_text("{}", encoding="utf-8")
    return folder


def writer(lab: catalog.LabPaths, row: dict) -> Path:
    return Path(lab.run_dir) / "qwen-test.json"


def never_build(gguf, pack, key):  # noqa: ANN001
    raise AssertionError("a ready pack must not be built")


def test_all_seven_stages_pass_in_order(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    gguf = write_gguf(tmp_path / "models" / "Qwen3.6.gguf", "qwen35moe")
    row = model(gguf)
    ready_pack(lab, row)
    result = resolve.resolve_launch(
        lab,
        row,
        probe=lambda port: False,
        holder=lambda port: None,
        builder=never_build,
        writer=writer,
    )
    assert result.ok
    assert [stage.key for stage in result.stages] == list(resolve.STAGE_KEYS)
    assert all(stage.ok for stage in result.stages)
    assert result.run_config == lab.run_dir / "qwen-test.json"


def test_a_busy_port_names_the_holder_and_stops(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    gguf = write_gguf(tmp_path / "models" / "Qwen3.6.gguf", "qwen35moe")
    row = model(gguf)
    result = resolve.resolve_launch(
        lab,
        row,
        probe=lambda port: True,
        holder=lambda port: PortHolder(port, "chrome.exe", 1234),
        builder=never_build,
        writer=writer,
    )
    assert not result.ok
    port = result.stages[0]
    assert port.key == "port" and not port.ok
    assert "chrome.exe" in port.reason and "pid 1234" in port.reason
    assert result.stop == port.reason


def test_missing_model_file_skips_the_rest(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    row = model(tmp_path / "gone.gguf")
    result = resolve.resolve_launch(lab, row, writer=writer)
    stages = {stage.key: stage for stage in result.stages}
    assert not stages["model"].ok
    assert "not there" in stages["model"].reason
    assert not stages["header"].ok and "not checked" in stages["header"].reason
    assert not stages["tokenizer"].ok


def test_unreadable_header_is_a_reason(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"not a gguf")
    row = model(junk)
    result = resolve.resolve_launch(lab, row, writer=writer)
    header = [stage for stage in result.stages if stage.key == "header"][0]
    assert not header.ok
    assert "GGUF" in header.reason


def test_an_unknown_architecture_is_refused_with_its_name(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    llama = write_gguf(tmp_path / "llama.gguf", "llama")
    row = model(llama)
    result = resolve.resolve_launch(lab, row, writer=writer)
    family = [stage for stage in result.stages if stage.key == "family"][0]
    assert not family.ok
    assert "llama" in family.reason
    assert "not one of the three families" in family.reason


def test_the_loop_file_is_refused_with_the_family_note(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    loop = write_gguf(tmp_path / "Inkling-2-Mini-loop.gguf", "inkling2_loop")
    row = model(loop, family="inkling2", arch="inkling2_loop")
    result = resolve.resolve_launch(lab, row, writer=writer)
    family = [stage for stage in result.stages if stage.key == "family"][0]
    assert not family.ok
    assert "24-layer" in family.reason


def test_a_missing_pack_is_built_through_the_injected_builder(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    gguf = write_gguf(tmp_path / "models" / "Qwen3.6.gguf", "qwen35moe")
    row = model(gguf)
    built: list[tuple] = []

    def builder(gguf_path, pack, key):  # noqa: ANN001
        built.append((gguf_path, pack, key))
        return resolve.TokenizerBuild(True, ("built",), "the tokenizer pack was built")

    result = resolve.resolve_launch(
        lab, row, probe=lambda port: False, builder=builder, writer=writer
    )
    tokenizer = [stage for stage in result.stages if stage.key == "tokenizer"][0]
    assert tokenizer.ok and tokenizer.reason == "the tokenizer pack was built"
    assert built and built[0][0] == gguf


def test_a_failed_builder_stops_the_run_config(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    gguf = write_gguf(tmp_path / "models" / "Qwen3.6.gguf", "qwen35moe")
    row = model(gguf)

    def builder(gguf_path, pack, key):  # noqa: ANN001
        return resolve.TokenizerBuild(False, ("line one", "the tool died"), "the tool died")

    result = resolve.resolve_launch(
        lab, row, probe=lambda port: False, builder=builder, writer=writer
    )
    tokenizer = [stage for stage in result.stages if stage.key == "tokenizer"][0]
    runconfig = [stage for stage in result.stages if stage.key == "runconfig"][0]
    assert not tokenizer.ok
    assert "the tool died" in tokenizer.reason
    assert not runconfig.ok and "not checked" in runconfig.reason


def test_an_unwritable_run_config_is_refused(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    gguf = write_gguf(tmp_path / "models" / "Qwen3.6.gguf", "qwen35moe")
    row = model(gguf)
    ready_pack(lab, row)

    def fail(lab_paths, model_row):  # noqa: ANN001
        raise OSError("read-only folder")

    result = resolve.resolve_launch(
        lab, row, probe=lambda port: False, builder=never_build, writer=fail
    )
    runconfig = [stage for stage in result.stages if stage.key == "runconfig"][0]
    assert not runconfig.ok
    assert "read-only folder" in runconfig.reason


def test_unknown_flags_in_extra_are_refused() -> None:
    good = model(Path("x.gguf"), extra="--max-context 131072 --kv q4_0")
    bad = model(Path("x.gguf"), extra="--max-context 131072 --bogus-flag 1")
    assert resolve.unknown_flags(good["extra"]) == []
    assert resolve.unknown_flags(bad["extra"]) == ["--bogus-flag"]
    stage = resolve._flags_stage(bad)
    assert not stage.ok
    assert "--bogus-flag" in stage.reason
    assert "remove them from extra" in stage.reason


def test_a_missing_launcher_is_seven_refusals_not_a_crash() -> None:
    result = resolve.resolve_launch(None, None)
    assert not result.ok
    assert [stage.key for stage in result.stages] == list(resolve.STAGE_KEYS)
    assert result.stop == "no launcher is selected"
