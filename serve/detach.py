"""Start the server in the background, outside the launcher's process tree.

A server started from a terminal shares that terminal's console and, on Windows,
often its job object.  Closing the terminal - or the shell that started it - then
ends the server, and the server's own kill-on-close job ends the engine with it.
This module relaunches the same command line as a detached child and returns its
pid, so the session survives the terminal for the whole day.
"""
from __future__ import annotations

import os
import subprocess

from .winjob import launcher_env, python_executable

_CHILD_ENV = "HYPER_DETACHED_CHILD"

# Windows creation flags.  DETACHED_PROCESS: no console to inherit or lose.
# CREATE_NEW_PROCESS_GROUP: its own Ctrl+C group.  CREATE_BREAKAWAY_FROM_JOB:
# leave the launcher's job, when that job allows breakaway; without it a job with
# kill-on-close still ends the child with the shell.
_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def log_path(port: int, given: str | None, config: str | None = None) -> str:
    """Where the detached server writes.

    The given file wins.  With a run config, the default is the log the lab
    itself reads for that run (``<lab home>/logs/<run stem>.log``, the run config
    living in ``<lab home>/run``), so a server started outside the lab still
    shows its log when the lab is opened.  Else the current directory.
    """
    if given:
        return os.path.abspath(given)
    if config:
        cfg = os.path.abspath(config)
        logs = os.path.join(os.path.dirname(os.path.dirname(cfg)), "logs")
        if os.path.isdir(logs):
            return os.path.join(logs, os.path.splitext(os.path.basename(cfg))[0] + ".log")
    return os.path.abspath(f"server-detached-{port}.log")


def child_argv(argv: list[str]) -> list[str]:
    """The same command line (script included) without --detach: the child must not detach again."""
    return [x for x in argv if x != "--detach"]


def detach_self(port: int, argv: list[str], log: str | None = None, config: str | None = None) -> int:
    """Relaunch this server detached, print its pid, and return 0 for the parent to exit."""
    path = log_path(port, log, config)
    cmd = [python_executable()] + child_argv(argv)
    env = launcher_env(dict(os.environ))
    env[_CHILD_ENV] = "1"                       # the child sees the marker and serves in place
    with open(path, "ab", buffering=0) as out:
        if os.name == "nt":
            flags = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP
            try:
                proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                        creationflags=flags | _CREATE_BREAKAWAY_FROM_JOB)
            except OSError:
                # The parent's job does not allow breakaway: still leave the console,
                # which is enough when the launcher is a plain terminal, not a job.
                proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                        creationflags=flags)
        else:
            proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                    start_new_session=True)
    print(f"[hyper] detached: pid {proc.pid}, port {port}, log {path}", flush=True)
    return 0
