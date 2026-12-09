#!/usr/bin/env python3
"""check_boundary.py - keep the shipped path and the legacy tree apart.

The shipped engine is `hyper` (src/hyper, serve, launcher).  The tree also holds the older
`hyper` engine and its parts.  Those stay in the tree but nothing that ships may use them.

The check has three parts:

1. Legacy modules.  Live files and the CMake target chain of `hyper` must not use
   hyper_prefill, src/prefill, src/program, hyper_engine, src/qwen35, hyper_qwen35 or
   tools/hip.  third_party/records/llama.cpp/glue/ggml_cuda_host.cu is the one allowed exception: the live
   hyper_mmq library compiles it for ggml-cuda's host symbols.

2. Unported architectures.  The engine runs four architectures only: qwen35moe (alias
   clover_moe, tiel36), flint, inkling2 and qwen4exp.  Strings for any other architecture are
   reported.  A hit in shipping code is a violation.  A hit in a test, a fixture or a comment is
   a warning.

3. Isolation.  Each architecture is its own unit.  Its name appears only in its own engine
   files, its one registry row per layer, its tests and the presets.  A name in any other
   shared file is a violation.

4. Size.  Every source file over 600 lines is listed with its line count and whether it is
   on the live path.  A live file over 600 lines needs a reason in docs/ARCHITECTURE.md.

Exit 0 when no live-path violation is found, 1 otherwise.  Standard library only.

    python tools/check_boundary.py
    python tools/check_boundary.py --root /path/to/dev
"""
from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from pathlib import Path

LIVE_DIRS = ("src/hyper", "serve", "launcher")
SIZE_ROOTS = ("src", "include", "serve", "launcher", "tools", "tests")
SIZE_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".py", ".ps1"}
SKIP_DIRS = {"__pycache__", ".pytest_cache", "fixtures", "web", "build", "build-hyper",
             "build-sm61", "build-vision", "third_party", "packs", "data", "ref", "deps"}
SCAN_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".py", ".ps1", ".json"}
SIZE_LIMIT = 600

# (label, pattern).  A label is a legacy module; a match is a boundary break.
LEGACY_MODULES = (
    ("hyper_prefill", re.compile(r"\bhyper_prefill\b")),
    ("src/prefill", re.compile(r"src[\\/]prefill\b")),
    ("src/program", re.compile(r"src[\\/]program\b")),
    ("hyper_engine", re.compile(r"\bhyper_engine\b")),
    ("src/qwen35", re.compile(r"src[\\/]qwen35\b")),
    ("hyper_qwen35", re.compile(r"\bhyper_qwen35\b")),
    ("tools/hip", re.compile(r"tools[\\/]hip\b")),
)
# the one src/prefill file the live path compiles, through hyper_mmq
LEGACY_FILES_ALLOWED = {"third_party/records/llama.cpp/glue/ggml_cuda_host.cu"}
LEGACY_TARGETS = {"hyper_prefill", "hyper_engine", "hyper_qwen35", "hyper_mmq", "hyper_kq"}
# a CMake target definition or link line for these is not a shipped-path break
LIVE_CMAKE_ROOT = "hyper"

# An architecture name, not a function or a comment: gemma4, glm5-next, deepseek4,
# lfm2moe, qwen4exp, kolibri1.  A lower-case identifier that only starts with one of these
# (glm_call_name, gemma_model_turn) is a parser helper, not a claim of support.
# The bare words glm, gemma and lfm2 are also tool-call format names (Flint writes GLM's
# calls), so they stay warnings; a versioned name is an architecture and is checked hard.
UNPORTED_ARCH_STRONG = re.compile(
    r"\b(gemma[0-9]+|glm[0-9]+(?:-[a-z0-9]+)?|deepseek[0-9]*(?:[-_][a-z0-9]+)?"
    r"|lfm2(?:moe|\.?[0-9]+)|kolibri[0-9]*)\b")
UNPORTED_ARCH_WEAK = re.compile(r"\b(gemma|glm|lfm2)\b")
COMMENT_PREFIXES = ("//", "#", "/*", "*", "--", "<!--", ";", '"""', "'''")

# ---- isolation ----------------------------------------------------------------
# The four canonical families, and the arch name the engine uses for each.
FAMILIES = ("qwen36", "flint", "inkling2", "qwen4")
CANONICAL_ARCH = {"qwen36": "qwen35moe", "flint": "flint", "inkling2": "inkling2", "qwen4": "qwen4exp"}
ARCH_WORDS = ("qwen35moe", "clover_moe", "tiel36", "flint", "inkling2_loop", "inkling2", "qwen4exp")
ARCH_RE = re.compile(r"\b(" + "|".join(sorted(ARCH_WORDS, key=len, reverse=True)) + r")\b", re.I)
ISOLATION_DIRS = ("src/hyper", "serve", "launcher/lab")
ISOLATION_SUFFIXES = {".py", ".cpp", ".hpp", ".h", ".cu", ".cuh", ".ps1", ".json"}
# The arch string -> the container directory that owns it.  A name under its own container is its
# unit; the same name anywhere else is shared code naming an arch, which is the violation.
ARCH_HOME = {
    "qwen35moe": "qwen35",
    "clover_moe": "qwen35",
    "tiel36": "qwen35",
    "flint": "flint",
    "inkling2": "inkling2",
    "inkling2_loop": "inkling2",
    "qwen4exp": "qwen4",
}
# The engine's one registry is one row per unit, in each container's engine.cpp.
ENGINE_REGISTRIES = tuple("src/hyper/arch/%s/engine.cpp" % a
                          for a in ("qwen35", "flint", "inkling2", "qwen4"))
# A whole file that may name every architecture: the shell dispatcher and the layering tables.
ISOLATION_UNITS = {
    "src/hyper/shell/dispatch.hpp",
    "src/hyper/shell/main.cpp",
    "src/hyper/shell/entries.hpp",
    "serve/archs.py",
    "launcher/legacy/lab/archs.ps1",
    "launcher/presets.json",
}
REGISTRIES = ENGINE_REGISTRIES + (
    "src/hyper/shell/dispatch.hpp",
    "serve/archs.py",
    "launcher/legacy/lab/archs.ps1",
    "launcher/newlab/hyperlab/services/models.py",
    "launcher/newlab/hyperlab/services/archs.py",
)


def in_own_unit(rel: str, name: str) -> bool:
    """True when `name` sits in the container directory that owns that arch string."""
    home = ARCH_HOME.get(name.lower())
    if not home:
        return False
    return (rel.startswith("src/hyper/arch/%s/" % home)
            or rel.startswith("src/hyper/shell/gen/%s/" % home))


def norm(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def is_comment(line: str, col: int = 0) -> bool:
    """True when the text at `col` sits after a comment marker, or the line is one."""
    if line.lstrip().startswith(COMMENT_PREFIXES):
        return True
    for marker in ("//", "#", '"""', "'''"):
        at = line.find(marker)
        if 0 <= at < col:
            return True
    return False


def is_test_file(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    lower = name.lower()
    return (lower.startswith("test_") or "_test." in lower or "-test" in lower
            or lower.startswith("show-") or rel.startswith("tests/"))


def cmake_graph(text: str) -> dict[str, dict[str, list[str]]]:
    """target -> {"sources": [...], "links": [...]} for one CMakeLists.txt."""
    body = re.sub(r"#[^\n]*", "", text)
    command = re.compile(
        r"\b(add_executable|add_library|target_sources|target_link_libraries)\s*\(", re.I)
    graph: dict[str, dict[str, list[str]]] = {}
    i = 0
    while True:
        m = command.search(body, i)
        if not m:
            break
        depth, j = 1, m.end()
        while j < len(body) and depth:
            if body[j] == "(":
                depth += 1
            elif body[j] == ")":
                depth -= 1
            j += 1
        words = body[m.end():j - 1].split()
        i = j
        if not words:
            continue
        kind, target = m.group(1).lower(), words[0]
        rest = words[1:]
        entry = graph.setdefault(target, {"sources": [], "links": []})
        if kind in ("add_executable", "add_library"):
            words = [w for w in rest if w.upper() not in
                     ("STATIC", "SHARED", "MODULE", "OBJECT", "INTERFACE", "EXCLUDE_FROM_ALL", "WIN32")]
            entry["sources"].extend(words)
        elif kind == "target_sources":
            entry["sources"].extend(w for w in rest
                                    if w.upper() not in ("PUBLIC", "PRIVATE", "INTERFACE"))
        else:
            entry["links"].extend(w for w in rest
                                  if w.upper() not in ("PUBLIC", "PRIVATE", "INTERFACE"))
    return graph


def live_cmake(root: Path) -> tuple[set[str], list[str]]:
    """Sources and link targets in the CMake dependency chain of `hyper`."""
    cmake = root / "CMakeLists.txt"
    if not cmake.exists():
        return set(), []
    graph = cmake_graph(cmake.read_text(encoding="utf-8", errors="replace"))
    sources: set[str] = set()
    links: list[str] = []
    todo, seen = [LIVE_CMAKE_ROOT], set()
    while todo:
        target = todo.pop()
        if target in seen or target not in graph:
            continue
        seen.add(target)
        for src in graph[target]["sources"]:
            if not src.startswith("$"):
                sources.add(src.replace("\\", "/"))
        for link in graph[target]["links"]:
            if link.startswith("$"):
                continue
            links.append(link)
            if link in graph:
                todo.append(link)
    return sources, links


def source_files(base: Path) -> list[Path]:
    out = []
    for path in base.rglob("*"):
        if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(base).parts):
            continue
        out.append(path)
    return sorted(out)


def header_closure(root: Path, seeds: list[str]) -> set[str]:
    """Headers a live source includes, directly or through another header."""
    incdir = root / "include"
    todo = [root / s for s in seeds]
    seen: set[Path] = set()
    while todo:
        path = todo.pop()
        if path in seen or not path.is_file() or path.suffix not in SIZE_SUFFIXES:
            continue
        seen.add(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r'^\s*#\s*include\s+"([^"]+)"', text, re.M):
            name = m.group(1)
            for cand in (path.parent / name, incdir / name, root / name):
                if cand.is_file():
                    todo.append(cand)
                    break
    return {norm(p, root) for p in seen}


def _blank_span(lines: list[str], start: tuple[int, int], end: tuple[int, int]) -> None:
    """Blank a token's text in place, keeping the line count."""
    sr, sc = start
    er, ec = end
    if sr == er:
        line = lines[sr - 1]
        lines[sr - 1] = line[:sc] + " " * (ec - sc) + line[ec:]
        return
    lines[sr - 1] = lines[sr - 1][:sc]
    for i in range(sr, er - 1):
        lines[i] = " " * len(lines[i])
    lines[er - 1] = " " * ec + lines[er - 1][ec:]


def strip_py_comments(text: str) -> list[str]:
    """Python source with comments and multi-word strings (docstrings) blanked."""
    lines = text.splitlines()
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return [re.sub(r"#.*$", "", line) for line in lines]
    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            _blank_span(lines, tok.start, tok.end)
        elif tok.type == tokenize.STRING and (" " in tok.string or "\n" in tok.string):
            _blank_span(lines, tok.start, tok.end)   # a sentence is prose, not a literal
    return lines


def _strip_state_machine(text: str, line_marker: str | None, block: tuple[str, str] | None) -> list[str]:
    """C-like comments removed, strings kept, line numbers preserved."""
    out: list[str] = []
    buf: list[str] = []
    i, n = 0, len(text)
    state, quote = "code", ""
    while i < n:
        c = text[i]
        if state == "block":
            if block and text.startswith(block[1], i):
                state, i = "code", i + len(block[1])
                continue
            if c == "\n":
                out.append("".join(buf))
                buf = []
            i += 1
            continue
        if state == "quote":
            buf.append(c)
            if c == "\\" and i + 1 < n:
                buf.append(text[i + 1])
                i += 2
                continue
            if c == quote:
                state = "code"
            elif c == "\n":           # an unterminated line string ends here
                state = "code"
                out.append("".join(buf))
                buf = []
                i += 1
                continue
            i += 1
            continue
        if block and text.startswith(block[0], i):
            state, i = "block", i + len(block[0])
            continue
        if line_marker and text.startswith(line_marker, i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if c in "\"'":
            state, quote = "quote", c
            buf.append(c)
            i += 1
            continue
        if c == "\n":
            out.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(c)
        i += 1
    out.append("".join(buf))
    return out


def strip_ps_comments(text: str) -> list[str]:
    return _strip_state_machine(text, "#", ("<#", "#>"))


def code_lines(rel: str, text: str) -> list[str]:
    if rel.endswith(".py"):
        return strip_py_comments(text)
    if rel.endswith(".ps1"):
        return strip_ps_comments(text)
    if rel.endswith(".json"):
        return text.splitlines()
    return _strip_state_machine(text, "//", ("/*", "*/"))


def engine_allowed_ranges(text: str) -> list[tuple[int, int]]:
    """The family table and the factory switch: engine.cpp's one registration point."""
    lines = text.splitlines()
    ranges: list[tuple[int, int]] = []
    for marker in ("constexpr FamilyDesc kFamilies[]", "constexpr ArchName kArchNames[]"):
        for i, line in enumerate(lines):
            if marker not in line:
                continue
            j = i
            while j < len(lines) and "};" not in lines[j]:
                j += 1
            ranges.append((i + 1, j + 1))
            break
    for i, line in enumerate(lines):
        if "const auto make =" in line and "unique_ptr<Engine>" in line:
            j = i
            while j < len(lines) and lines[j].strip() != "};":
                j += 1
            ranges.append((i + 1, j + 1))
            break
    return ranges


def _quoted(value: str) -> list[str]:
    return re.findall(r'"([^"]+)"', value)


def parse_archyper_py(path: Path) -> tuple[dict, tuple, str | None]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError as err:
        return {}, (), f"cannot parse: {err}"
    values: dict = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                continue
    aliases, families = values.get("ALIASES"), values.get("FAMILIES")
    if not isinstance(aliases, dict):
        return {}, (), "no ALIASES table"
    if not isinstance(families, (tuple, list)):
        return aliases, (), "no FAMILIES tuple"
    return aliases, tuple(families), None


def parse_lab_archs(path: Path) -> tuple[list, list, list, list, str | None]:
    text = path.read_text(encoding="utf-8", errors="replace")
    families = re.findall(r'\bFamily\s*=\s*"([^"]+)"', text)
    archs = [a for block in re.findall(r"Archs\s*=\s*@\(([^)]*)\)", text) for a in _quoted(block)]
    presets = re.findall(r'PresetFamily\s*=\s*"([^"]+)"', text)
    aliases = [a for block in re.findall(r"PresetAliases\s*=\s*@\(([^)]*)\)", text) for a in _quoted(block)]
    if len(families) != 4:
        return families, archs, presets, aliases, f"{len(families)} Family rows, expected 4"
    return families, archs, presets, aliases, None


def parse_engine_table(text: str) -> tuple[list, list, str | None]:
    desc = re.search(r"constexpr FamilyDesc kFamilies\[\]\s*=\s*\{(.*?)\n\};", text, re.S)
    names = re.search(r"constexpr ArchName kArchNames\[\]\s*=\s*\{(.*?)\n\};", text, re.S)
    if not desc or not names:
        return [], [], "no kFamilies or kArchNames table"
    desc_archs = re.findall(r'\{"([^"]+)"', desc.group(1))
    pairs = re.findall(r'\{"([^"]+)",\s*Family::(\w+)\}', names.group(1))
    return desc_archs, pairs, None


def isolation_check(root: Path) -> list[str]:
    """Every arch name outside its own unit, and the registries vs each other."""
    out: list[str] = []

    for rel in REGISTRIES:
        if not (root / rel).is_file():
            out.append(f"  {rel}: registry file is missing")

    # one registry per layer must name the same four families and the same arch names.  The
    # engine layer is four rows, one per container, so read them all and aggregate.
    aliases, serve_fams, err = parse_archyper_py(root / "serve" / "archs.py")
    if err:
        out.append(f"  serve/archs.py:1: {err}")
    lab_fams, lab_archs, lab_presets, lab_aliases, lab_err = parse_lab_archs(
        root / "launcher" / "legacy" / "lab" / "archs.ps1")
    if lab_err:
        out.append(f"  launcher/legacy/lab/archs.ps1:1: {lab_err}")
    engine_texts: dict[str, str] = {}
    engine_archs: list[str] = []
    engine_pairs: list = []
    for rel in ENGINE_REGISTRIES:
        path = root / rel
        text = (path.read_text(encoding="utf-8", errors="replace") if path.is_file() else "")
        engine_texts[rel] = text
        archs, pairs, engine_err = parse_engine_table(text)
        if engine_err:
            out.append(f"  {rel}:1: {engine_err}")
        engine_archs.extend(archs)
        engine_pairs.extend(pairs)
    if len(engine_archs) != len(FAMILIES):
        out.append(f"  src/hyper/arch/*/engine.cpp:1: kFamilies names {engine_archs}, "
                   f"expected {len(FAMILIES)} family rows")

    if serve_fams and set(serve_fams) != set(FAMILIES):
        out.append(f"  serve/archs.py:1: FAMILIES is {sorted(serve_fams)}, expected {list(FAMILIES)}")
    if lab_fams and set(lab_fams) != set(FAMILIES):
        out.append(f"  launcher/legacy/lab/archs.ps1:1: Family rows are {sorted(lab_fams)}, expected {list(FAMILIES)}")
    if lab_presets and set(lab_presets) != set(FAMILIES):
        out.append(f"  launcher/legacy/lab/archs.ps1:1: PresetFamily rows are {sorted(lab_presets)}, "
                   f"expected {list(FAMILIES)}")
    if engine_archs and set(engine_archs) != {CANONICAL_ARCH[f] for f in FAMILIES}:
        out.append(f"  src/hyper/arch/*/engine.cpp:1: kFamilies names {sorted(engine_archs)}, "
                   f"expected {sorted(CANONICAL_ARCH[f] for f in FAMILIES)}")
    if aliases and lab_archs and set(aliases) != (set(lab_archs) | set(lab_aliases)):
        out.append("  serve/archs.py:1: ALIASES and launcher/legacy/lab/archs.ps1 name different arch sets: "
                   f"serve {sorted(aliases)}, lab {sorted(set(lab_archs) | set(lab_aliases))}")
    if lab_archs and engine_pairs and set(a for a, _ in engine_pairs) != set(lab_archs):
        out.append("  src/hyper/arch/*/engine.cpp:1: kArchNames and launcher/legacy/lab/archs.ps1 Archs differ: "
                   f"engine {sorted(a for a, _ in engine_pairs)}, lab {sorted(lab_archs)}")
    if aliases and set(aliases.values()) != set(FAMILIES):
        out.append(f"  serve/archs.py:1: ALIASES maps to {sorted(set(aliases.values()))}, "
                   f"expected {list(FAMILIES)}")

    # every occurrence in a shared file is a violation
    allowed_engine = {rel: engine_allowed_ranges(text) for rel, text in engine_texts.items()}
    for rel_root in ISOLATION_DIRS:
        base = root / rel_root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in ISOLATION_SUFFIXES:
                continue
            rel = norm(path, root)
            if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
                continue
            if rel in ISOLATION_UNITS or is_test_file(rel):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for n, line in enumerate(code_lines(rel, text), 1):
                if rel in ENGINE_REGISTRIES:
                    if line.lstrip().startswith("#include"):
                        continue
                    if any(lo <= n <= hi for lo, hi in allowed_engine[rel]):
                        continue
                names: list[str] = []
                for m in ARCH_RE.finditer(line):
                    name = m.group(0)
                    if in_own_unit(rel, name):
                        continue
                    if name.lower() not in {x.lower() for x in names}:
                        names.append(name)
                if names:
                    joined = ", ".join(repr(name) for name in names)
                    out.append(f"  {rel}:{n}: {joined} outside its own unit")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the shipped/legacy boundary of the tree.")
    ap.add_argument("--root", default=".", help="repository root that holds src/, serve/, CMakeLists.txt")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    if not (root / "src" / "hyper").is_dir():
        print(f"check_boundary: {root} does not look like the repository root", file=sys.stderr)
        return 2
    try:   # a Windows console may not hold every character in a source line
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    violations: list[str] = []
    warnings: list[str] = []

    def report(rel: str, line_no: int, line: str, what: str, col: int = 0) -> None:
        kind = "VIOLATION" if not (is_comment(line, col) or is_test_file(rel)) else "warning"
        text = f"  {rel}:{line_no}: {what}: {line.strip()[:120]}"
        (warnings if kind == "warning" else violations).append(text)

    # --- 1. the CMake chain of hyper ---------------------------------------
    cmake_sources, cmake_links = live_cmake(root)
    for src in sorted(cmake_sources):
        for label, pattern in LEGACY_MODULES:
            if pattern.search(src) and src not in LEGACY_FILES_ALLOWED:
                violations.append(f"  CMakeLists.txt: hyper target chain source '{src}' ({label})")
    for link in sorted(set(cmake_links)):
        if link in LEGACY_TARGETS:
            violations.append(f"  CMakeLists.txt: hyper target chain links legacy target '{link}'")

    # --- 1a. live files -----------------------------------------------------
    # A live file is one in a shipped area, one of the hyper target's own sources, or a header
    # reached from those sources.  The rest of include/ belongs to the legacy engine.
    scanned: set[Path] = set()
    for rel_root in LIVE_DIRS:
        base = root / rel_root
        if base.is_dir():
            scanned.update(source_files(base))
    for src in cmake_sources:
        path = root / src
        if path.is_file() and path.suffix in SCAN_SUFFIXES:
            scanned.add(path)
    live_headers = header_closure(root, list(cmake_sources))
    for rel in live_headers:
        path = root / rel
        if path.suffix in SCAN_SUFFIXES:
            scanned.add(path)

    for path in sorted(scanned):
        rel = norm(path, root)
        for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            hits: dict[str, int] = {}
            for label, pattern in LEGACY_MODULES:
                if pattern.search(line):
                    if rel in LEGACY_FILES_ALLOWED:
                        continue
                    hits.setdefault(f"legacy module {label}", pattern.search(line).start())
            for m in UNPORTED_ARCH_STRONG.finditer(line):
                hits.setdefault(f"unported arch {m.group(0)!r}", m.start())
            for what, col in hits.items():
                report(rel, n, line, what, col)
            for m in UNPORTED_ARCH_WEAK.finditer(line):
                if f"unported arch {m.group(0)!r}" not in hits:
                    warnings.append(f"  {rel}:{n}: bare name {m.group(0)!r} (arch or tool-call "
                                    f"format): {line.strip()[:120]}")

    live_path = set(LIVE_DIRS) | live_headers | cmake_sources

    def on_live_path(rel: str) -> bool:
        if any(rel == d or rel.startswith(d + "/") for d in live_path):
            return True
        return rel in {"CMakeLists.txt", "tools/check_boundary.py"}

    # --- 2. file size -------------------------------------------------------
    sizes: list[tuple[int, bool, str]] = []
    for rel_root in SIZE_ROOTS:
        base = root / rel_root
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix not in SIZE_SUFFIXES:
                continue
            rel_parts = path.relative_to(root).parts
            if any(part in SKIP_DIRS for part in rel_parts):
                continue
            count = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
            if count > SIZE_LIMIT:
                rel = norm(path, root)
                sizes.append((count, on_live_path(rel), rel))
    sizes.sort(reverse=True)

    # --- 3. isolation -------------------------------------------------------
    isolation = isolation_check(root)

    # --- print --------------------------------------------------------------
    print(f"boundary check: {root}")
    print(f"live path: {', '.join(sorted(LIVE_DIRS))}; CMake chain of '{LIVE_CMAKE_ROOT}' "
          f"({len(cmake_sources)} sources, {len(set(cmake_links))} link targets)")
    print()
    if violations:
        print(f"[VIOLATION] {len(violations)} finding(s) on the live path")
        for line in violations:
            print(line)
    else:
        print("[VIOLATION] none")
    print()
    if warnings:
        print(f"[WARNING] {len(warnings)} finding(s) off the live path (comment, test or fixture)")
        for line in warnings:
            print(line)
    else:
        print("[WARNING] none")
    print()
    if isolation:
        print(f"[ISOLATION] {len(isolation)} finding(s): an arch name outside its own unit, "
              f"or the registries disagree")
        for line in isolation:
            print(line)
    else:
        print("[ISOLATION] none")
    print()
    print(f"[SIZE] source files over {SIZE_LIMIT} lines: {len(sizes)}")
    for count, live, rel in sizes:
        print(f"  {count:6}  {'live' if live else 'legacy':6}  {rel}")
    print()
    failed = bool(violations or isolation)
    print(f"summary: {len(violations)} violation(s), {len(warnings)} warning(s), "
          f"{len(isolation)} isolation finding(s), {len(sizes)} large file(s) -> "
          f"{'FAIL' if failed else 'OK'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
