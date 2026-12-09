"""Tests for the serve-side OS portability batch (2026-12-01).

Each test fails when its change is reverted.  No sleep, no card, no port 8080.
"""
from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import console as console_mod
from serve import engine_gate
from serve import images as images_api
from serve import models
from serve import proc
from serve import runconfig
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[2]


class _Reached(Exception):
    """raised by a patched serve(): main() got as far as the bind."""


def _run_main(argv):
    """Run main() with no real port or signal handler; -> (return code or None, seen dict, stdout, stderr)."""
    import serve.server as S
    seen = {}

    def fake_serve(svc, host=None, port=None):
        seen["host"], seen["port"] = host, port
        raise _Reached

    out, err = io.StringIO(), io.StringIO()
    handlers = []

    def record_signal(signum, handler):
        handlers.append((signum, handler))

    with mock.patch.object(S, "serve", fake_serve), \
            mock.patch.object(S.signal, "signal", record_signal), \
            mock.patch.object(sys, "argv", argv), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = S.main()
        except _Reached:
            code = None
    seen["handlers"] = handlers
    return code, seen, out.getvalue(), err.getvalue()


class CpuAffinity(unittest.TestCase):
    def test_windows_without_sched_getaffinity_says_linux_only(self):
        """Revert: dropping the hasattr guard prints the AttributeError text, not "Linux only"."""
        import serve.cpu_affinity as ca
        had = hasattr(ca.os, "sched_getaffinity")
        saved = getattr(ca.os, "sched_getaffinity", None)
        err = io.StringIO()
        try:
            if had:
                delattr(ca.os, "sched_getaffinity")
            with mock.patch.object(sys, "argv", ["cpu_affinity.py", "2"]), \
                    contextlib.redirect_stderr(err):
                code = ca.main()
        finally:
            if had:
                ca.os.sched_getaffinity = saved
        self.assertEqual(code, 1)
        self.assertIn("CPU affinity: Linux only", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())


class _FakeProc:
    def __init__(self, ready="READY 4096 stop\n", alive=True):
        self.pid = 4242
        self.stdin = io.StringIO()
        self.stdout = io.StringIO(ready)
        self.returncode = 0
        self.alive = alive

    def poll(self):
        return None if self.alive else self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.alive = False


class EngineAffinity(unittest.TestCase):
    def test_pin_cpus_gets_the_computed_set_and_a_mismatch_is_reported(self):
        """Revert: the old preexec_fn path never calls pin_cpus, so the engine's set is not read back."""
        import serve.engine_service as es
        calls = []
        started = _FakeProc()

        def fake_popen(what, args, **kw):
            return started

        def fake_pin(proc_, cpus):
            calls.append((proc_, list(cpus)))
            return [0]                                  # the OS reports fewer cores than asked

        out = io.StringIO()
        with mock.patch.object(es, "popen", fake_popen), \
                mock.patch.object(es, "pin_cpus", fake_pin), \
                mock.patch.object(es, "spawn_child", lambda fn: fn()), \
                mock.patch.object(es, "contain", lambda p: False), \
                mock.patch.object(es, "note_engine", lambda pid: None), \
                contextlib.redirect_stdout(out):
            engine = es.HyperEngine("hyper", ["--max-context", "4096"], cpus=[0, 2])
        self.assertEqual(calls, [(started, [0, 2])])
        self.assertIn("but runs on 0", out.getvalue())
        self.assertIn("continuing without the pin", out.getvalue())
        self.assertEqual(engine.max_context, 4096)


class ChildKeys(unittest.TestCase):
    def test_a_venv_launcher_is_skipped_for_python_children(self):
        """Revert: starting the launcher lets its child open a console window, since CREATE_NO_WINDOW is not inherited."""
        from serve import winjob
        exe, base = r"C:\lab\venv\Scripts\python.exe", r"C:\Python312\python.exe"
        self.assertEqual(winjob.python_split(exe, base, windows=True), (base, exe))
        self.assertEqual(winjob.python_split(exe, base, windows=False), (exe, ""))
        self.assertEqual(winjob.python_split(exe, exe, windows=True), (exe, ""))

    def test_launcher_env_marks_the_venv_the_launcher_would_have(self):
        from serve import winjob
        exe, base = r"C:\lab\venv\Scripts\python.exe", r"C:\Python312\python.exe"
        with mock.patch.object(winjob, "python_split", return_value=(base, exe)):
            env = winjob.launcher_env({"A": "b"})
        self.assertEqual(env["__PYVENV_LAUNCHER__"], exe)
        with mock.patch.object(winjob, "python_split", return_value=(base, "")):
            self.assertNotIn("__PYVENV_LAUNCHER__", winjob.launcher_env({"A": "b"}))

    def test_windows_children_get_no_console_window(self):
        """Revert: without CREATE_NO_WINDOW the detached server's engine opens an empty console window."""
        from serve import winjob
        if os.name != "nt":
            self.skipTest("Windows only: elsewhere child_keys opens a session")
        flags = winjob.child_keys().get("creationflags", 0)
        self.assertTrue(flags & 0x08000000)  # CREATE_NO_WINDOW

    def test_the_vision_encoder_spawn_carries_child_keys(self):
        """Revert: without **child_keys() the encoder does not open its own session on POSIX."""
        import serve.server as server
        v = server.Vision.__new__(server.Vision)
        v.spawn = (["hyper-vision", "--mmproj", "m.gguf"], None, None)
        v.threads, v.on_cpu, v.elastic = 6, True, False
        v.dir = Path(tempfile.mkdtemp(prefix="hyper-vision-test-"))
        marker = object()
        seen = {}

        def started(what, args, **kw):
            seen["kw"] = kw
            return _FakeProc()

        try:
            v._readline = lambda timeout, what: "READY\n"
            with mock.patch.object(server, "child_keys", lambda: {"start_new_session": True,
                                                                  "preexec_fn": marker}), \
                    mock.patch.object(server, "encoder_cpus", lambda n, busy=None: []), \
                    mock.patch.object(server, "below_normal_priority", lambda p: False), \
                    mock.patch.object(server, "popen", started), \
                    mock.patch.object(server, "contain", lambda p: False), \
                    contextlib.redirect_stdout(io.StringIO()):
                v._start()
        finally:
            import shutil
            shutil.rmtree(v.dir, ignore_errors=True)
        self.assertIs(seen["kw"].get("start_new_session"), True)
        self.assertIs(seen["kw"].get("preexec_fn"), marker)

    def test_sd_cli_spawn_carries_child_keys(self):
        """Revert: without **child_keys() sd-cli outlives the server on POSIX."""
        marker = object()
        seen = {}
        with tempfile.TemporaryDirectory() as d:
            gen = images_api.ImageGen({"exe": "sd-cli", "diffusion_model": "d", "vae": "v", "llm": "l",
                                       "out_dir": str(Path(d) / "out")})

            def started(cmd, **kw):
                seen["kw"] = kw
                return _FakeProc(ready="", alive=False)

            try:
                with mock.patch.object(images_api, "child_keys",
                                       lambda: {"start_new_session": True, "preexec_fn": marker}), \
                        mock.patch.object(images_api.subprocess, "Popen", started):
                    with self.assertRaises(images_api.ImageJobFailed):
                        gen.run({"prompt": "x", "width": 256, "height": 256, "n": 1, "steps": 1, "seed": 1})
            finally:
                import shutil
                shutil.rmtree(gen.dir, ignore_errors=True)
        self.assertIs(seen["kw"].get("start_new_session"), True)
        self.assertIs(seen["kw"].get("preexec_fn"), marker)


class Signals(unittest.TestCase):
    def test_sighup_is_installed_with_the_sigterm_handler(self):
        """Revert: only SIGTERM is installed, so a closed terminal leaves the engine running."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cfg.json"
            p.write_text(json.dumps({}), encoding="utf-8")
            with mock.patch.object(signal, "SIGHUP", 1, create=True):
                code, seen, _, _ = _run_main(["server.py", "--engine", "mock", "--port", "0", "--config", str(p)])
        self.assertIsNone(code)
        handlers = dict(seen["handlers"])
        self.assertIn(signal.SIGTERM, handlers)
        self.assertIn(1, handlers)
        self.assertIs(handlers[1], handlers[signal.SIGTERM])


class Shutdown(unittest.TestCase):
    def test_second_ctrl_c_closes_vision_and_the_mcp_hub_after_the_engine(self):
        """Revert: the second Ctrl+C branch killed the engine and left the encoder and MCP servers running."""
        import serve.cache_drop as cache_drop
        events = []

        class Engine:
            proc = SimpleNamespace(kill=lambda: events.append("kill"))

            def close(self):
                events.append("engine")
                raise KeyboardInterrupt

        class Vision:
            def shutdown(self):
                events.append("vision")

        class Hub:
            def close(self):                            # which handler is closing it: the interrupt, or the loop
                events.append(("hub", sys.exc_info()[0]))

        svc = SimpleNamespace(engine=Engine(), vision=Vision())
        with mock.patch.object(cache_drop, "drop_after_exit", lambda engine: 0):
            import serve.server as server
            server.shutdown(svc, None, Hub())
        self.assertEqual(events[:3], ["engine", "kill", "vision"])
        closed_while_interrupted = [item[1] for item in events if isinstance(item, tuple) and item[0] == "hub"]
        self.assertIn(KeyboardInterrupt, closed_while_interrupted)


class PortRace(unittest.TestCase):
    def test_losing_the_race_after_the_probe_prints_the_friendly_sentence(self):
        """Revert: the second bind's OSError escapes main() as a traceback."""
        import serve.server as S
        calls = {"n": 0}

        class RacyServer:
            def __init__(self, address, handler):
                calls["n"] += 1
                if calls["n"] > 1:                      # the probe passed; another start took the port
                    raise OSError(errno.EADDRINUSE, "address already in use")

            def server_close(self):
                pass

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cfg.json"
            p.write_text(json.dumps({}), encoding="utf-8")
            err = io.StringIO()
            with mock.patch.object(S, "Server", RacyServer), \
                    mock.patch.object(S.signal, "signal", lambda s, h: None), \
                    mock.patch.object(sys, "argv", ["server.py", "--engine", "mock", "--port", "8096",
                                                    "--config", str(p)]), \
                    contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as exit_:
                    S.main()
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("already in use", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())
        self.assertEqual(calls["n"], 2)


class ConfigBusy(unittest.TestCase):
    def test_engine_gate_save_config_returns_false_and_names_the_file(self):
        """Revert: save_config returned None, and the caller could not tell the file was left alone."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "hyper-m.json"
            p.write_text("{}", encoding="utf-8")
            out = io.StringIO()
            with mock.patch.object(engine_gate.os, "replace",
                                   side_effect=PermissionError(errno.EACCES, "held open")), \
                    contextlib.redirect_stdout(out):
                ok = engine_gate.save_config(str(p), {"fit_max_tokens": True})
            self.assertIs(ok, False)
            self.assertIn(str(p), out.getvalue())
            self.assertIn("was not written", out.getvalue())
            self.assertEqual(list(Path(d).glob("*.tmp")), [])

    def test_runconfig_save_raises_config_busy(self):
        """Revert: the raw OSError made the server answer 500 instead of 409."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "hyper-m.json"
            p.write_text("{}", encoding="utf-8")
            with mock.patch.object(runconfig.os, "replace",
                                   side_effect=PermissionError(errno.EACCES, "held open")):
                with self.assertRaises(runconfig.ConfigBusy) as caught:
                    runconfig.save(p, {"fit_max_tokens": True})
            self.assertIn("open in another program", str(caught.exception))
            self.assertFalse((Path(d) / "hyper-m.json.tmp").exists())

    def test_http_answers_409_when_the_config_is_held(self):
        """Revert: the OSError branch answers 500."""
        import urllib.error
        import urllib.request
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "hyper-m.json"
            p.write_text(json.dumps({}), encoding="utf-8")
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, "ok", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
            svc.config_path = str(p)
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                with mock.patch.object(runconfig, "save",
                                       side_effect=runconfig.ConfigBusy("the config file is open in another program")):
                    req = urllib.request.Request(base + "/config", method="POST",
                                                 headers={"Content-Type": "application/json"},
                                                 data=json.dumps({"set": {"fit_max_tokens": True}}).encode())
                    try:
                        with urllib.request.urlopen(req, timeout=10) as r:
                            status, body = r.status, json.loads(r.read())
                    except urllib.error.HTTPError as e:
                        with e:
                            status, body = e.code, json.loads(e.read())
            finally:
                httpd.shutdown()
                httpd.server_close()
        self.assertEqual(status, 409)
        self.assertIn("open in another program", body["error"]["message"])


class ConsoleInstall(unittest.TestCase):
    def test_stdout_is_reconfigured_to_utf8_with_replace_before_wrapping(self):
        """Revert: a redirected stdout (plain mode) returns before reconfigure, so a non-ASCII line can be dropped."""
        class FakeOut:
            def __init__(self):
                self.calls = []

            def reconfigure(self, **kw):
                self.calls.append(kw)

        fake = FakeOut()
        with mock.patch.object(console_mod.sys, "stdout", fake), \
                mock.patch.object(console_mod.console, "rich", return_value=False):
            console_mod.install()
            left = console_mod.sys.stdout
        self.assertEqual(fake.calls, [{"encoding": "utf-8", "errors": "replace"}])
        self.assertIs(left, fake)
        self.assertNotIsInstance(left, console_mod.UnifiedOut)


class BuildJsonAndModelIdentity(unittest.TestCase):
    def test_build_json_is_read_as_utf8(self):
        """Revert: on a cp1252 host the version reads as mojibake (or None)."""
        import serve.engine_service as es
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "BUILD.json").write_bytes('{"version": "v-\u00e9"}'.encode("utf-8"))
            engine = es.HyperEngine(str(Path(d) / "hyper.exe"), [], lazy=True)
        self.assertEqual(engine.info["version"], "v-\u00e9")

    def test_two_configs_differing_only_in_case_stay_two_on_a_case_sensitive_fs(self):
        """Revert: lowercasing the config name matches the other case's file on Linux."""
        entries = [{"id": "upper", "config": "/models/Hyper-A.json"},
                   {"id": "lower", "config": "/models/hyper-a.json"}]
        with mock.patch.object(models.os.path, "normcase", lambda p: p):
            self.assertEqual(models.find(entries, "hyper-a.json")["id"], "lower")
            self.assertEqual(models.find(entries, "Hyper-A.json")["id"], "upper")

    def test_current_compares_the_config_with_normcase_realpath(self):
        """Revert: a realpath that returns the disk's own case marks no config current (Windows is case-insensitive)."""
        import serve.server as server
        entries = [{"id": "lower", "config": "/models/hyper-a.json", "status": "available", "problem": None}]
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.config_path = "/models/hyper-a.json"

        def disk_case(path):
            return "/models/Hyper-A.json" if str(path).lower().endswith("hyper-a.json") else str(path)

        with mock.patch.object(server.registry, "discover", return_value=[dict(e) for e in entries]), \
                mock.patch.object(os.path, "realpath", side_effect=disk_case), \
                mock.patch.object(os.path, "normcase", str.lower):
            got = svc.models()
        self.assertEqual([e["id"] for e in got if e["current"]], ["lower"])


class PinningCapability(unittest.TestCase):
    def test_a_host_without_cpu_selection_is_named_once(self):
        """Revert: pin_cpus swallowed the refusal, or said it on every call."""
        saved = proc._PIN_NOTE_SHOWN
        proc._PIN_NOTE_SHOWN = False
        err = io.StringIO()
        try:
            with mock.patch.object(proc, "pinning_available", lambda: False), \
                    contextlib.redirect_stderr(err):
                self.assertEqual(proc.pin_cpus(SimpleNamespace(pid=1), [0]), [])
                self.assertEqual(proc.pin_cpus(SimpleNamespace(pid=1), [0]), [])
        finally:
            proc._PIN_NOTE_SHOWN = saved
        self.assertEqual(err.getvalue().count("pinning is not available here"), 1)

    def test_pinning_capability_is_read_from_this_host(self):
        self.assertEqual(proc.pinning_available(),
                         proc.is_windows() or hasattr(os, "sched_setaffinity"))
        self.assertEqual(proc.pinning_note() == "", proc.pinning_available())


class KeepAwakeCapability(unittest.TestCase):
    def test_the_reason_is_named_only_off_windows(self):
        from serve import keepawake
        with mock.patch.object(keepawake.sys, "platform", "linux"):
            self.assertFalse(keepawake.available())
            self.assertIn("not available here", keepawake.unavailable_reason())
        with mock.patch.object(keepawake.sys, "platform", "win32"):
            self.assertTrue(keepawake.available())
            self.assertEqual(keepawake.unavailable_reason(), "")


class ProcMessages(unittest.TestCase):
    def test_eacces_says_chmod_and_enoexec_says_wrong_binary(self):
        """Revert: POSIX raises the bare OSError with the OS's errno only."""
        cases = ((errno.EACCES, "chmod +x"), (errno.ENOEXEC, "wrong binary format for this system"))
        for code, words in cases:
            with self.subTest(errno=code), \
                    mock.patch.object(proc.os, "name", "posix"), \
                    mock.patch.object(proc.subprocess, "Popen",
                                      side_effect=OSError(code, os.strerror(code))):
                with self.assertRaises(OSError) as caught:
                    proc.popen("the engine", ["/x/hyper"])
            self.assertIn(words, str(caught.exception))


class LiteralHost(unittest.TestCase):
    def test_a_name_resolves_once_and_the_literal_is_bound(self):
        """Revert: the name is bound as given, so a dual-stack client can reach the wrong address."""
        import serve.server as S
        with mock.patch.object(S, "resolve_host_addresses", return_value=["::1", "127.0.0.1"]) as resolve:
            self.assertEqual(S.literal_host("localhost"), "127.0.0.1")
            resolve.assert_called_once_with("localhost", None)
        with mock.patch.object(S, "resolve_host_addresses", return_value=["127.0.0.1"]) as resolve:
            self.assertEqual(S.literal_host("127.0.0.1"), "127.0.0.1")
            resolve.assert_not_called()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cfg.json"
            p.write_text(json.dumps({"host": "localhost"}), encoding="utf-8")
            with mock.patch.object(S, "resolve_host_addresses", return_value=["127.0.0.1"]) as resolve:
                code, seen, _, _ = _run_main(["server.py", "--engine", "mock", "--port", "0",
                                             "--config", str(p)])
            self.assertIsNone(code)
            self.assertEqual(seen["host"], "127.0.0.1")
            resolve.assert_called_once_with("localhost", None)


class RunConfigLock(unittest.TestCase):
    def test_a_second_start_is_refused_while_the_first_holds_the_lock(self):
        """Revert: without lock_run_config two starts pass the probe and race for the port."""
        import serve.server as S
        with tempfile.TemporaryDirectory() as d:
            cfg = str(Path(d) / "hyper-m.json")
            first = S.lock_run_config(cfg)
            self.assertIsNotNone(first)
            self.assertTrue(Path(cfg + ".lock").exists())
            try:
                with self.assertRaises(OSError):
                    S.lock_run_config(cfg)
            finally:
                first.close()
            second = S.lock_run_config(cfg)
            self.assertIsNotNone(second)
            second.close()


if __name__ == "__main__":
    unittest.main()
