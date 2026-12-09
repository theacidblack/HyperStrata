"""The launch preflight (X07), in the order the archived lab used.

One call returns an ordered list of stage results, each with a one-sentence
reason, so the task screen can draw the run before any process starts.  The
stages are:

``port``       the port is free, or a foreign holder is named
``model``      the model file exists
``header``     the GGUF header is readable
``family``     the file's architecture is one of the three families
``tokenizer``  the pack is present and fresh, or it was built here
``runconfig``  the run config folder is writable and the file was written
``flags``      every flag in ``extra`` is one the engine knows

Nothing here starts the engine or the server.  The tokenizer build and the run
config write are injectable; a test passes fakes, the server path later passes
its own stage runner.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from .. import catalog
from . import discovery, models, runconfig, server
from . import flags as flag_service

STAGE_KEYS: tuple[str, ...] = (
    "port",
    "model",
    "header",
    "family",
    "tokenizer",
    "runconfig",
    "flags",
)

# Flags the engine takes that are not launcher fields, so a run config or a
# test invocation does not trip the gate.
_BASE_FLAGS = frozenset(
    {
        "--help",
        "--version",
        "--serve",
        "--warm",
        "--log",
        "--model",
        "--config",
        "--port",
        "--tokens",
        "--list-gpu-arch",
        "--print-system-info",
    }
)

KNOWN_FLAGS: frozenset[str] = frozenset(
    {row.name for row in flag_service.FLAG_REGISTRY}
    | set(flag_service.BOOLEAN_FLAGS)
    | set(_BASE_FLAGS)
)


@dataclass(frozen=True)
class StageResult:
    key: str
    label: str
    ok: bool
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class Resolution:
    stages: tuple[StageResult, ...]
    ok: bool
    stop: str = ""
    tokenizer: Path | None = None
    run_config: Path | None = None

    @property
    def failed(self) -> tuple[StageResult, ...]:
        return tuple(stage for stage in self.stages if not stage.ok)


@dataclass(frozen=True)
class TokenizerBuild:
    ok: bool
    lines: tuple[str, ...] = ()
    reason: str = ""


TokenizerBuilder = Callable[[Path, Path, str], TokenizerBuild]
ConfigWriter = Callable[[Any, dict[str, Any]], Path]
PortProbe = Callable[[int], bool]
HolderLookup = Callable[[int], Any]


# --------------------------------------------------------------------------
# Tokenizer pack paths, the same key the server uses
# --------------------------------------------------------------------------
def pack_key(model: dict[str, Any]) -> str:
    raw = str(model.get("id") or "")
    if not raw:
        raw = Path(str(model.get("gguf") or "")).stem
    if not raw:
        raw = str(model.get("family") or "")
    import re

    key = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
    return key or "model"


def pack_dir(lab: catalog.LabPaths, model: dict[str, Any]) -> Path:
    return Path(lab.packs_dir) / pack_key(model)


def tokenizer_dir(lab: catalog.LabPaths, model: dict[str, Any]) -> Path:
    return pack_dir(lab, model) / "tokenizer"


def pack_ready(lab: catalog.LabPaths, model: dict[str, Any]) -> bool:
    folder = tokenizer_dir(lab, model)
    if not folder.is_dir():
        return False
    names = {item.name.lower() for item in folder.iterdir()}
    needed = {"vocab.json", "token_type.json", "tokenizer.json"}
    if not needed <= names:
        return False
    return "merges.txt" in names or "merges.json" in names


def pack_stale(lab: catalog.LabPaths, model: dict[str, Any]) -> bool:
    vocab = tokenizer_dir(lab, model) / "vocab.json"
    gguf = Path(str(model.get("gguf") or ""))
    try:
        if not vocab.is_file():
            return True
        if not gguf.is_file():
            return False
        return vocab.stat().st_mtime < gguf.stat().st_mtime
    except OSError:
        return False


def build_tokenizer_pack(lab: catalog.LabPaths, gguf: Path, pack: Path) -> TokenizerBuild:
    """Build one pack with the tree's own tool.  A failure is a sentence."""
    tool = Path(lab.dev_root) / "tools" / "hyper_tokenizer.py"
    if not tool.is_file():
        return TokenizerBuild(False, reason=f"the tokenizer tool is missing: {tool}")
    argv = [
        sys.executable,
        "-u",
        str(tool),
        "--gguf",
        str(gguf),
        "--out",
        str(pack),
    ]
    try:
        result = subprocess.run(
            argv,
            cwd=str(lab.dev_root),
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - a failed tool is a stage result
        return TokenizerBuild(False, reason=f"the tokenizer did not run: {exc}")
    lines = tuple(
        line.strip()
        for line in ((result.stdout or "") + (result.stderr or "")).splitlines()
        if line.strip()
    )
    if result.returncode != 0:
        last = lines[-1] if lines else f"exit code {result.returncode}"
        return TokenizerBuild(False, lines, f"the tokenizer failed: {last}")
    return TokenizerBuild(True, lines, "the tokenizer pack was built")


# --------------------------------------------------------------------------
# The preflight
# --------------------------------------------------------------------------
def _sentence(text: str) -> str:
    text = " ".join(str(text or "").split())
    return text.rstrip(".")


def _first_error(lines: Iterable[str]) -> str:
    for line in reversed(list(lines)):
        if line.strip():
            return line.strip()
    return ""


def _flag_base(token: str) -> str:
    return token.split("=", 1)[0]


def unknown_flags(extra: str) -> list[str]:
    """Every flag in ``extra`` the engine does not know, in first-seen order."""
    text = str(extra or "").strip()
    if not text:
        return []
    try:
        tokens = shlex.split(text, posix=False)
    except ValueError:
        tokens = text.split()
    bad: list[str] = []
    for token in tokens:
        if not token.startswith("--"):
            continue
        base = _flag_base(token)
        if base not in KNOWN_FLAGS and base not in bad:
            bad.append(base)
    return bad


def _port_stage(
    model: dict[str, Any],
    probe: PortProbe,
    holder: HolderLookup,
) -> StageResult:
    try:
        port = int(model.get("port") or 8080)
    except (TypeError, ValueError):
        return StageResult("port", "port", False, "the port is not a number")
    try:
        busy = bool(probe(port))
    except Exception as exc:  # noqa: BLE001 - a probe failure is a result
        return StageResult("port", "port", False, f"the port could not be checked: {exc}")
    if not busy:
        return StageResult("port", "port", True, f"port {port} is free", str(port))
    try:
        held = holder(port)
    except Exception:  # noqa: BLE001
        held = None
    sentence = ""
    if held is not None and hasattr(held, "sentence"):
        sentence = str(held.sentence())
    if not sentence:
        sentence = f"port {port} is held by another program; the lab will not stop it"
    return StageResult("port", "port", False, _sentence(sentence))


def _model_stage(model: dict[str, Any]) -> tuple[StageResult, Path | None]:
    raw = str(model.get("gguf") or "").strip()
    if not raw:
        return StageResult("model", "model file", False, "the launcher has no model file"), None
    path = Path(raw)
    if not path.is_file():
        return (
            StageResult("model", "model file", False, f"the model file is not there: {path}"),
            None,
        )
    return StageResult("model", "model file", True, "the model file is there", str(path)), path


def _header_stage(path: Path | None) -> tuple[StageResult, Any]:
    if path is None:
        return (
            StageResult("header", "GGUF header", False, "not checked: there is no model file"),
            None,
        )
    header = discovery.header_for(str(path))
    if not header.readable:
        reason = header.reason or "the file has no readable GGUF header"
        return StageResult("header", "GGUF header", False, _sentence(reason)), header
    return (
        StageResult(
            "header",
            "GGUF header",
            True,
            f"the header is readable: {header.arch or 'no architecture'}",
            header.arch,
        ),
        header,
    )


def _family_stage(header: Any) -> StageResult:
    if header is None or not getattr(header, "readable", False):
        return StageResult(
            "family", "family", False, "not checked: the header is not readable"
        )
    arch = str(getattr(header, "arch", "") or "")
    state = models.model_state({"gguf": getattr(header, "path", ""), "arch": arch}, header)
    if state.word != "ready":
        reason = state.reason or f"the {arch or 'unknown'} architecture is not supported"
        return StageResult("family", "family", False, _sentence(reason))
    display = models.family_display(arch)
    return StageResult(
        "family", "family", True, f"the {display or arch} family accepts this file", arch
    )


def _tokenizer_stage(
    lab: catalog.LabPaths,
    model: dict[str, Any],
    path: Path | None,
    family_ok: bool,
    builder: TokenizerBuilder,
) -> StageResult:
    if not family_ok or path is None:
        return StageResult(
            "tokenizer", "tokenizer", False, "not checked: the model was refused"
        )
    try:
        if pack_ready(lab, model) and not pack_stale(lab, model):
            return StageResult(
                "tokenizer",
                "tokenizer",
                True,
                "the tokenizer pack is ready",
                str(tokenizer_dir(lab, model)),
            )
    except OSError as exc:
        return StageResult(
            "tokenizer", "tokenizer", False, f"the tokenizer pack cannot be read: {exc}"
        )
    pack = pack_dir(lab, model)
    try:
        built = builder(path, pack, pack_key(model))
    except Exception as exc:  # noqa: BLE001 - a builder failure is a result
        return StageResult(
            "tokenizer", "tokenizer", False, f"the tokenizer build did not run: {exc}"
        )
    if not built.ok:
        return StageResult(
            "tokenizer",
            "tokenizer",
            False,
            _sentence(built.reason or "the tokenizer build failed"),
            _first_error(built.lines),
        )
    return StageResult(
        "tokenizer",
        "tokenizer",
        True,
        "the tokenizer pack was built",
        str(tokenizer_dir(lab, model)),
    )


def _runconfig_stage(
    lab: catalog.LabPaths,
    model: dict[str, Any],
    tokenizer: StageResult,
    writer: ConfigWriter,
) -> StageResult:
    if not tokenizer.ok:
        return StageResult(
            "runconfig", "run config", False, "not checked: the model was refused"
        )
    run_dir = Path(lab.run_dir)
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        probe = run_dir / ".write-test"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return StageResult(
            "runconfig", "run config", False, f"the run folder is not writable: {exc}"
        )
    try:
        path = writer(lab, model)
    except Exception as exc:  # noqa: BLE001 - a failed write is a result
        return StageResult(
            "runconfig", "run config", False, f"the run config was not written: {exc}"
        )
    if not isinstance(path, Path):
        path = Path(str(path))
    # A config copied from another PC still parses, but its absolute roots do
    # not exist here.  Name that now, before the engine is started with it.
    foreign = runconfig.foreign_root_sentence(
        runconfig.load_run_config(path), lab
    )
    if foreign:
        return StageResult(
            "runconfig", "run config", False, _sentence(foreign), str(path)
        )
    return StageResult(
        "runconfig",
        "run config",
        True,
        f"the run config is writable: {path.name}",
        str(path),
    )


def _flags_stage(model: dict[str, Any]) -> StageResult:
    bad = unknown_flags(str(model.get("extra") or ""))
    if not bad:
        extra = str(model.get("extra") or "").strip()
        reason = "no extra flags" if not extra else "every extra flag is one the engine knows"
        return StageResult("flags", "extra flags", True, reason)
    names = ", ".join(bad)
    one = "flag" if len(bad) == 1 else "flags"
    return StageResult(
        "flags",
        "extra flags",
        False,
        f"this engine does not take the {one} {names}: remove them from extra",
        names,
    )


def resolve_launch(
    lab: catalog.LabPaths | None = None,
    model: dict[str, Any] | None = None,
    *,
    probe: PortProbe | None = None,
    holder: HolderLookup | None = None,
    builder: TokenizerBuilder | None = None,
    writer: ConfigWriter | None = None,
) -> Resolution:
    """Run the seven stages in the legacy order and return every result."""
    lab = lab or catalog.paths()
    if not isinstance(model, dict):
        return Resolution(
            (
                StageResult("port", "port", False, "no launcher is selected"),
                StageResult("model", "model file", False, "no launcher is selected"),
                StageResult("header", "GGUF header", False, "no launcher is selected"),
                StageResult("family", "family", False, "no launcher is selected"),
                StageResult("tokenizer", "tokenizer", False, "no launcher is selected"),
                StageResult("runconfig", "run config", False, "no launcher is selected"),
                StageResult("flags", "extra flags", False, "no launcher is selected"),
            ),
            False,
            "no launcher is selected",
        )
    probe = probe or server.port_is_open
    holder = holder or server.port_holder
    builder = builder or build_tokenizer_pack
    writer = writer or models.write_run_config

    stages: list[StageResult] = []
    port = _port_stage(model, probe, holder)
    stages.append(port)

    model_stage, path = _model_stage(model)
    stages.append(model_stage)

    header_stage, header = _header_stage(path)
    stages.append(header_stage)

    family = _family_stage(header)
    stages.append(family)

    tokenizer = _tokenizer_stage(lab, model, path, family.ok, builder)
    stages.append(tokenizer)

    runconfig = _runconfig_stage(lab, model, tokenizer, writer)
    stages.append(runconfig)

    flags = _flags_stage(model)
    stages.append(flags)

    failed = [stage for stage in stages if not stage.ok]
    stop = _sentence(failed[0].reason) if failed else ""
    return Resolution(
        tuple(stages),
        not failed,
        stop,
        Path(tokenizer.detail) if tokenizer.ok and tokenizer.detail else None,
        Path(runconfig.detail) if runconfig.ok and runconfig.detail else None,
    )


__all__ = [
    "KNOWN_FLAGS",
    "Resolution",
    "STAGE_KEYS",
    "StageResult",
    "TokenizerBuild",
    "build_tokenizer_pack",
    "pack_dir",
    "pack_key",
    "pack_ready",
    "pack_stale",
    "resolve_launch",
    "tokenizer_dir",
    "unknown_flags",
]
