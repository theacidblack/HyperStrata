"""A probe that records the thread that makes a file read, subprocess or socket call.

A UI test wants one fact: this function, on the UI thread, did no blocking IO.
The probe patches the calls at their module seam while it is active and keeps
one event per call: the kind, a short target and the thread's name.  A worker's
calls are recorded too, so a test can prove the work happened somewhere else.

    with ThreadProbe() as probe:
        page.reload()
    assert probe.ui_events() == []

The probe records reads only for files: an open in a read mode, a stat and a
read.  Writes are not the UI-thread budget this checks.
"""

from __future__ import annotations

import builtins
import io
import os
import socket
import subprocess
import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    """One recorded call."""

    kind: str  # file-read | subprocess | socket
    target: str
    thread: str


def _is_read_mode(mode: object) -> bool:
    text = str(mode or "r")
    return not any(char in text for char in "wax")


class ThreadProbe:
    """Patch IO seams and record the thread of every call made while active."""

    def __init__(self, ui_thread: str | None = None) -> None:
        self.ui_thread = ui_thread or threading.main_thread().name
        self.events: list[Event] = []
        self._restore: list[tuple[object, str, object, bool]] = []

    # -- recording -------------------------------------------------------
    def _record(self, kind: str, target: str) -> None:
        self.events.append(Event(kind, target, threading.current_thread().name))

    def ui_events(self, kind: str | None = None) -> list[Event]:
        """The events made on the UI thread, optionally of one kind."""
        return [
            event
            for event in self.events
            if event.thread == self.ui_thread and (kind is None or event.kind == kind)
        ]

    def events_on(self, thread: str, kind: str | None = None) -> list[Event]:
        """The events made on one named thread, optionally of one kind."""
        return [
            event
            for event in self.events
            if event.thread == thread and (kind is None or event.kind == kind)
        ]

    # -- patching --------------------------------------------------------
    def _patch(self, owner: object, name: str, wrapper_factory) -> None:
        original = getattr(owner, name)
        had_own = name in getattr(owner, "__dict__", {})
        self._restore.append((owner, name, original, had_own))
        setattr(owner, name, wrapper_factory(original))

    def _open_wrapper(self, original):
        def opened(file, mode="r", *args, **kwargs):
            if _is_read_mode(mode):
                self._record("file-read", f"open {file!s} mode={mode}")
            return original(file, mode, *args, **kwargs)

        return opened

    def _stat_wrapper(self, original):
        def stat(path, *args, **kwargs):
            self._record("file-read", f"stat {path!s}")
            return original(path, *args, **kwargs)

        return stat

    def _popen_wrapper(self, original):
        def popen(*args, **kwargs):
            argv = args[0] if args else kwargs.get("args")
            self._record("subprocess", f"popen {argv!r}")
            return original(*args, **kwargs)

        return popen

    def _connect_wrapper(self, original):
        def connect(self_socket, address, *args, **kwargs):
            self._record("socket", f"connect {address!r}")
            return original(self_socket, address, *args, **kwargs)

        return connect

    def __enter__(self) -> "ThreadProbe":
        self._patch(builtins, "open", self._open_wrapper)
        self._patch(io, "open", self._open_wrapper)
        self._patch(os, "stat", self._stat_wrapper)
        self._patch(subprocess, "Popen", self._popen_wrapper)
        self._patch(socket.socket, "connect", self._connect_wrapper)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        while self._restore:
            owner, name, original, had_own = self._restore.pop()
            if had_own:
                setattr(owner, name, original)
            else:
                delattr(owner, name)


__all__ = ["Event", "ThreadProbe"]
