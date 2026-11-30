"""tests/lib/suite.py - the ten-line harness the Python tests share.

Same contract as tests/lib/check.hpp: print why it failed, exit non-zero, finish fast, never touch a
model or a card.  Standard library only, so any Python 3.10+ on the build machine can run it.
"""
from __future__ import annotations


class Suite:
    def __init__(self, name: str) -> None:
        self.name = name
        self.checks = 0
        self.failures = 0

    def check(self, got: bool, what: str) -> None:
        self.checks += 1
        if got:
            return
        self.failures += 1
        print(f"FAIL {what}", flush=True)

    def eq(self, got, want, what: str) -> None:
        self.checks += 1
        if got == want:
            return
        self.failures += 1
        print(f"FAIL {what}: got {got!r}, want {want!r}", flush=True)

    def has(self, text: str, part: str, what: str) -> None:
        self.check(part in text, f"{what}: missing {part!r}")

    def lacks(self, text: str, part: str, what: str) -> None:
        self.check(part not in text, f"{what}: unexpected {part!r}")

    def report(self) -> int:
        if self.failures == 0:
            print(f"{self.name}: {self.checks} checks")
            return 0
        print(f"{self.name}: {self.failures} of {self.checks} checks failed")
        return 1
