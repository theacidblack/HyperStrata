"""The server's half of ``dev/docs/RUN-CONTRACT.md``.

The contract is the one description of what the Lab writes and the server
reads.  This test reads the document and checks the server's side against it
with ``serve/config.py`` and the engine's request-line parser.  It never imports
the Lab.

    python -m pytest serve/test_run_contract.py
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from serve import config
from serve.engine_service import ENGINE_REQUEST

DOC = Path(__file__).resolve().parents[3] / "docs" / "RUN-CONTRACT.md"


def _doc() -> str:
    return DOC.read_text(encoding="utf-8")


def _block_after(heading: str) -> dict:
    """The first ```json block after one heading, as a value."""
    text = _doc()
    start = text.index(heading)
    fence = text.index("```json", start) + len("```json")
    end = text.index("```", fence)
    return json.loads(text[fence:end])


class RunConfigContract(unittest.TestCase):
    def setUp(self) -> None:
        self.sample = _block_after("### Run config example")

    def _read(self, value: dict) -> dict:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            return config.run_config(path)

    def test_the_documented_config_is_read_at_the_start(self) -> None:
        cfg = self._read(self.sample)
        self.assertEqual(cfg["schema"], 1)
        self.assertEqual(config.engine_args(cfg), cfg["args"])
        self.assertEqual(config.sampling_defaults_from_config(cfg)["temperature"], 0.7)
        settings = config.model_settings(cfg)
        self.assertEqual(settings["tick"], 1)
        self.assertEqual(settings["model_arch"], "qwen4exp")

    def test_an_unknown_key_survives_a_read(self) -> None:
        cfg = self._read(dict(self.sample, future_key={"kept": True}))
        self.assertEqual(cfg["future_key"], {"kept": True})

    def test_args_and_exe_are_required_where_the_server_uses_them(self) -> None:
        without_args = {k: v for k, v in self.sample.items() if k != "args"}
        with self.assertRaises(KeyError):
            config.engine_args(self._read(without_args))
        without_exe = {k: v for k, v in self.sample.items() if k != "exe"}
        with self.assertRaises(KeyError):
            config.engine_exe(self._read(without_exe))

    def test_a_bad_sampling_value_is_refused(self) -> None:
        bad = dict(self.sample, sampling={"temperature": "hot"})
        with self.assertRaises(SystemExit):
            config.sampling_defaults_from_config(bad)

    def test_the_documented_request_summary_is_parsed(self) -> None:
        line = _block_after("### Log line examples")["request_summary"]
        match = ENGINE_REQUEST.search(line)
        self.assertIsNotNone(match, line)
        self.assertEqual(match["prompt"], "24567")
        self.assertEqual(match["reused"], "12288")
        self.assertEqual(match["gen"], "512")
        self.assertEqual(match["drafts_accepted"], "100")
        self.assertEqual(match["drafts_offered"], "128")


if __name__ == "__main__":
    unittest.main()
