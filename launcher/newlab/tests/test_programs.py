"""X12: one probe per external program, cached, with no version call by default."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab.services.programs import PROGRAM_KEYS, Programs  # noqa: E402


def make_lab(tmp: Path) -> catalog.LabPaths:
    dev = tmp / "dev"
    home = tmp / "lab"
    for path in (dev, home, home / "logs", home / "run", home / "packs"):
        path.mkdir(parents=True, exist_ok=True)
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


def test_twelve_rows_and_no_version_call_during_probe_all(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    def refuse(argv):  # noqa: ANN001
        raise AssertionError("probe_all must not run a version command")

    service = Programs(
        lab,
        which=lambda name: None,
        exists=lambda path: False,
        version_runner=refuse,
        env={},
    )
    rows = service.probe_all()
    assert [row.key for row in rows] == list(PROGRAM_KEYS)
    assert len(rows) == 12
    assert all(not row.ok for row in rows)
    for row in rows:
        assert row.reason
        assert "not found" in row.reason


def test_a_found_program_has_a_path_and_a_cheap_version(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    found = {"cmake": "C:/tools/cmake.exe", "ninja": "C:/tools/ninja.exe"}
    calls: list[list[str]] = []

    def version(argv):  # noqa: ANN001
        calls.append(argv)
        return "cmake version 3.30.1" if argv[0].endswith("cmake.exe") else "1.11.1"

    service = Programs(
        lab,
        which=lambda name: found.get(name),
        exists=lambda path: True,
        version_runner=version,
        env={},
    )
    row = service.probe("cmake", with_version=True)
    assert row.ok and row.path == "C:/tools/cmake.exe"
    assert row.version == "cmake version 3.30.1"
    assert calls == [["C:/tools/cmake.exe", "--version"]]
    ninja = service.probe("ninja", with_version=True)
    assert ninja.version == "1.11.1"


def test_the_tree_files_and_the_engine_are_found_by_path(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    tool = lab.dev_root / "tools" / "strata_tokenizer.py"
    tool.parent.mkdir(parents=True, exist_ok=True)
    tool.write_text("print('x')", encoding="utf-8")
    server = lab.dev_root / "serve" / "server.py"
    server.parent.mkdir(parents=True, exist_ok=True)
    server.write_text("print('x')", encoding="utf-8")
    engine = lab.engine_file
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_bytes(b"engine")
    known = {str(tool), str(server), str(engine)}
    service = Programs(
        lab,
        which=lambda name: None,
        exists=lambda path: str(Path(path)) in known,
        version_runner=lambda argv: "",
        env={},
    )
    assert service.probe("strata_tokenizer").path == str(tool)
    assert service.probe("server").path == str(server)
    assert service.probe("hyper").path == str(engine)
    vision = service.probe("hyper_vision")
    assert not vision.ok and "pictures" in vision.reason


def test_a_probe_is_cached_until_the_ttl(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    clock = {"now": 100.0}
    calls = {"which": 0}

    def which(name):  # noqa: ANN001
        calls["which"] += 1
        return "cmake" if name == "cmake" else None

    service = Programs(
        lab,
        which=which,
        exists=lambda path: True,
        version_runner=lambda argv: "",
        clock=lambda: clock["now"],
        ttl=10.0,
        env={},
    )
    service.probe("cmake")
    service.probe("cmake")
    assert calls["which"] == 1
    clock["now"] = 111.0
    service.probe("cmake")
    assert calls["which"] == 2


def test_an_unknown_key_is_a_sentence_not_a_crash(tmp_path: Path) -> None:
    service = Programs(make_lab(tmp_path), which=lambda name: None, exists=lambda path: False)
    row = service.probe("nope")
    assert not row.ok
    assert "unknown program" in row.reason
