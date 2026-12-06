"""tests/prod/gitignore_covers_test.py - the files that must never be committed stay ignored.

The action plan names the artifacts a build, a model download or an editor leaves behind.  Each
one must match a rule in `.gitignore`.  This test reads the file and applies the rules itself, so
it needs no git command, no network and no card.  A rule deleted by accident fails here.

The negation rules that keep the two data fixtures tracked are tested too, because a broad
`*.bin` or `*.gguf` without them would silently drop a shipped fixture.
"""
from __future__ import annotations

import fnmatch
import sys
from pathlib import Path

DEV = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DEV / "tests" / "lib"))
from suite import Suite  # noqa: E402

# rule text -> why it is required
REQUIRED = {
    "*.so": "a Linux shared library",
    "*.a": "a Linux static library",
    "*.dylib": "a macOS library",
    "/hyper": "a copied Linux engine binary at the root",
    "*.part": "a partial download",
    "*.tar.gz": "a source archive",
    "*.tar.xz": "a source archive",
    ".env": "a file that may hold a secret",
    ".env.*": "a per-user env file",
    "*.pem": "a key",
    "*.key": "a key",
    ".DS_Store": "macOS folder metadata",
    "Thumbs.db": "Windows folder metadata",
    "desktop.ini": "Windows folder metadata",
    "*.bak": "an editor backup",
    "*.tmp": "a temporary file",
    "*.swp": "a Vim swap file",
    "*.pt": "a model checkpoint",
    "*.pth": "a model checkpoint",
    "/scratch/": "local scratch",
    "/local/": "local output",
    "/tmp/": "local temporary output",
    "*.warm-start": "a warm-start file outside the strata-* name",
    "*.warm-start-*.bin": "a split warm-start file",
}

MUST_BE_IGNORED = (
    "libengine.so",
    "libengine.a",
    "libengine.dylib",
    "hyper",
    "download.part",
    "source.tar.gz",
    "source.tar.xz",
    ".env",
    ".env.local",
    "server.pem",
    "server.key",
    ".DS_Store",
    "Thumbs.db",
    "desktop.ini",
    "notes.bak",
    "write.tmp",
    "autosave.swp",
    "checkpoint.pt",
    "weights.pth",
    "scratch/run.log",
    "local/out.txt",
    "tmp/probe.bin",
    "model.warm-start",
    "model.warm-start-2.bin",
)

MUST_BE_TRACKED = (
    "README.md",
    "src/hyper/engine.cpp",
    "launcher/newlab.bat",
    "docs/ENGINE.md",
    "requirements.txt",
    "data/draft_vocab.bin",
    "data/expert-profile.bin",
    "data/experimental-speed-projection/tiny.gguf",
)


def rules(text: str) -> list[tuple[str, bool]]:
    """Each rule as (pattern, negated).  Comments and blank lines are dropped."""
    out: list[tuple[str, bool]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:]
        out.append((line, negated))
    return out


def _matches(pattern: str, path: str) -> bool:
    """One gitignore rule against a repo-relative POSIX path (enough for this file)."""
    directory = pattern.endswith("/")
    pattern = pattern.rstrip("/")
    if not pattern:
        return False
    anchored = "/" in pattern
    pattern = pattern.lstrip("/")
    parts = path.split("/")
    if directory:
        # A directory rule matches the path when any ancestor is that directory, or the path itself.
        for depth in range(1, len(parts) + 1):
            candidate = "/".join(parts[:depth])
            if anchored:
                if fnmatch.fnmatchcase(candidate, pattern):
                    return True
            elif fnmatch.fnmatchcase(parts[depth - 1], pattern):
                return True
        return False
    if anchored:
        return fnmatch.fnmatchcase(path, pattern)
    return any(fnmatch.fnmatchcase(part, pattern) for part in parts)


def ignored(path: str, parsed: list[tuple[str, bool]]) -> bool:
    """Last matching rule wins, as git does."""
    state = False
    for pattern, negated in parsed:
        if _matches(pattern, path):
            state = not negated
    return state


def main() -> int:
    s = Suite("gitignore_covers")
    path = DEV / ".gitignore"
    s.check(path.is_file(), ".gitignore exists")
    text = path.read_text(encoding="utf-8")
    parsed = rules(text)

    for rule, why in REQUIRED.items():
        s.has(text, rule, f"{rule} is present ({why})")

    for artifact in MUST_BE_IGNORED:
        s.check(ignored(artifact, parsed), f"{artifact} is ignored")
    for shipped in MUST_BE_TRACKED:
        s.check(not ignored(shipped, parsed), f"{shipped} is not ignored")

    # The ledger of shipped fixtures stays small and named.
    s.has(text, "!data/draft_vocab*.bin", "the draft vocabulary fixture stays tracked")
    s.has(text, "!data/expert-profile*.bin", "the expert profile fixture stays tracked")
    s.has(text, "!data/experimental-speed-projection/*.gguf", "the tiny model fixture stays tracked")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
