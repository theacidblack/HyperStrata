"""The startup gate reads the engine's own sentence and removes one flag."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from serve import engine_gate as gate


class RemovalFromError(unittest.TestCase):
    def test_unknown_option_is_taken(self):
        flag, why = gate.removal_from_error("hyper: unknown option --fused-attn")
        self.assertEqual(flag, "--fused-attn")
        self.assertIn("unknown option", why)

    def test_unknown_model_option_is_never_removed(self):
        flag, _ = gate.removal_from_error("hyper: unknown option --model")
        self.assertIsNone(flag)

    def test_arch_only_flag(self):
        flag, why = gate.removal_from_error(
            "hyper: --attn-requant applies to Inkling 2 only; Flint does not read it")
        self.assertEqual(flag, "--attn-requant")
        self.assertIn("only", why)

    def test_flag_in_parentheses(self):
        flag, _ = gate.removal_from_error(
            "hyper: unsupported model: Inkling 2 runs on one card "
            "(--layer-split is not supported for it yet)")
        self.assertEqual(flag, "--layer-split")

    def test_kv_value_is_not_removed(self):
        flag, _ = gate.removal_from_error(
            "hyper: --kv int8 and --kv int8k are not supported by this engine; use q4_0 or q8_0")
        self.assertIsNone(flag)                             # a value problem: --kv stays

    def test_a_value_error_removes_nothing(self):
        for line in ("hyper: --window is not a multiple of 32",
                     "hyper: --window 100 is outside 1..8",
                     "hyper: --window must be 1 or more",
                     "hyper: --window takes 2 values",
                     "hyper: --window needs a number",
                     "hyper: --window is invalid for this model"):
            with self.subTest(line=line):
                self.assertEqual(gate.removal_from_error(line), (None, ""))

    def test_vision_is_never_removed(self):
        for line in ("hyper: unknown option --vision", "hyper: --vision is not supported for this arch"):
            with self.subTest(line=line):
                self.assertIsNone(gate.removal_from_error(line)[0])

    def test_the_protected_flags_stay_even_when_refused(self):
        for flag in ("--max-context", "--threads", "--batch", "--kv", "--cpu-cores", "--cpu-threads",
                     "--prompt-batch", "--expert-profile", "--model", "--serve", "--vision"):
            with self.subTest(flag=flag):
                self.assertIsNone(gate.removal_from_error(f"hyper: unknown option {flag}")[0])
                self.assertIsNone(gate.removal_from_error(f"hyper: {flag} is not supported for this arch")[0])

    def test_a_model_error_names_no_flag(self):
        flag, _ = gate.removal_from_error("hyper: unsupported model: bad expert_used_count")
        self.assertIsNone(flag)

    def test_draft_advice_is_not_a_flag_to_remove(self):
        flag, _ = gate.removal_from_error(
            "hyper: the block that guesses ahead is not one this engine runs; "
            "--no-draft loads the model without it")
        self.assertIsNone(flag)

    def test_launcher_lines_are_not_read(self):
        flag, _ = gate.removal_from_error("[hyper] 2026-11-27 engine started: hyper --serve --model x")
        self.assertIsNone(flag)

    def test_a_batch_rejection_keeps_the_batch(self):
        flag, _ = gate.removal_from_error("hyper: --batch 1024 is outside 1..8")
        self.assertIsNone(flag)

    def test_an_unknown_batch_is_kept(self):
        flag, _ = gate.removal_from_error("hyper: unknown option --batch")
        self.assertIsNone(flag)

    def test_an_unknown_context_is_kept(self):
        flag, _ = gate.removal_from_error("hyper: unknown option --max-context")
        self.assertIsNone(flag)

    def test_an_unknown_batch_mtp_is_kept(self):
        flag, _ = gate.removal_from_error("hyper: unknown option --batch-mtp")
        self.assertIsNone(flag)


class RemoveFlag(unittest.TestCase):
    def test_value_goes_with_the_flag(self):
        cfg = {"args": ["--model", "m.gguf", "--window", "8", "--lookup", "3"]}
        self.assertTrue(gate.remove_flag(cfg, "--window"))
        self.assertEqual(cfg["args"], ["--model", "m.gguf", "--lookup", "3"])

    def test_negative_value_goes_too(self):
        cfg = {"args": ["--ram-experts-mib", "-1", "--kv", "q4_0"]}
        self.assertTrue(gate.remove_flag(cfg, "--ram-experts-mib"))
        self.assertEqual(cfg["args"], ["--kv", "q4_0"])

    def test_switch_keeps_the_next_flag(self):
        cfg = {"args": ["--no-draft", "--window", "1"]}
        self.assertTrue(gate.remove_flag(cfg, "--no-draft"))
        self.assertEqual(cfg["args"], ["--window", "1"])

    def test_inline_value(self):
        cfg = {"args": ["--kv=q8_0", "--window", "1"]}
        self.assertTrue(gate.remove_flag(cfg, "--kv"))
        self.assertEqual(cfg["args"], ["--window", "1"])

    def test_layer_split_key_is_cleared(self):
        cfg = {"args": ["--layer-split", "auto"], "layer_split": "auto"}
        self.assertTrue(gate.remove_flag(cfg, "--layer-split"))
        self.assertNotIn("layer_split", cfg)

    def test_absent_flag_is_no_change(self):
        cfg = {"args": ["--window", "1"]}
        self.assertFalse(gate.remove_flag(cfg, "--kv"))

    def test_layer_split_key_goes_without_the_arg(self):
        cfg = {"args": ["--model", "m.gguf"], "layer_split": "auto"}
        self.assertTrue(gate.remove_flag(cfg, "--layer-split"))
        self.assertNotIn("layer_split", cfg)

    def test_parallel_key_goes_with_the_batch(self):
        cfg = {"args": ["--model", "m.gguf"], "parallel": 4}
        self.assertTrue(gate.remove_flag(cfg, "--batch"))
        self.assertNotIn("parallel", cfg)

    def test_parallel_key_goes_with_the_flag_qwen4_knows(self):
        # the server sends --parallel to qwen4 (config.parallel_flag): an older build that names it unknown is
        # removed, and the config key goes with it, so it is not sent again on the next start
        for flag in ("--parallel", "--concurrency"):
            with self.subTest(flag=flag):
                cfg = {"args": ["--model", "m.gguf", flag, "4"], "parallel": 4}
                self.assertTrue(gate.remove_flag(cfg, flag))
                self.assertNotIn(flag, cfg["args"])
                self.assertNotIn("parallel", cfg)

    def test_vram_elastic_keys_go_together(self):
        cfg = {"args": [], "vram_elastic": True, "vram_segment_mib": 512}
        self.assertTrue(gate.remove_flag(cfg, "--vram-elastic"))
        self.assertNotIn("vram_elastic", cfg)
        self.assertNotIn("vram_segment_mib", cfg)


class ConfigAndNote(unittest.TestCase):
    def test_config_is_saved_and_backed_up(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "run.json"
            p.write_text('{"args": ["--window", "8"]}', encoding="utf-8")
            cfg = {"args": ["--window", "1"]}
            gate.save_config(str(p), cfg)
            self.assertEqual(json.loads(p.read_text())["args"], ["--window", "1"])
            self.assertTrue((Path(str(p) + ".gate.bak")).exists())

    def test_note_names_the_flag_and_launcher(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "run.json"
            p.write_text("{}", encoding="utf-8")
            gate.write_gate_result({"launcher_id": "abc"}, str(p), ["--kv"], "hyper: ...")
            data = json.loads(Path(str(p) + ".gate.json").read_text())
            self.assertEqual(data["launcher_id"], "abc")
            self.assertEqual(data["removed"], ["--kv"])


if __name__ == "__main__":
    unittest.main()
