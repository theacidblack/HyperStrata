"""The model answers for its own chat template: the GGUF wins over a pack cache."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.native_template import gguf_chat_template
import serve.server as S


class FromSource(unittest.TestCase):
    def test_renders_without_a_file(self):
        t = ChatTemplate.from_source("{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}")
        self.assertEqual(t.render([{"role": "user", "content": "hi"}]), "user:hi\n")

    def test_caps_are_detected_from_the_source(self):
        t = ChatTemplate.from_source("{{ messages[0].content }}")
        self.assertIn("supports_tools", t.caps)


class ModelPath(unittest.TestCase):
    def test_a_top_level_model_key_wins(self):
        self.assertEqual(S.model_path_of({"model": "m.gguf"}), "m.gguf")

    def test_a_lab_config_keeps_the_path_in_args(self):
        self.assertEqual(S.model_path_of({"args": ["--max-context", "4096", "--model", "m.gguf"]}), "m.gguf")

    def test_the_joined_form_is_read(self):
        self.assertEqual(S.model_path_of({"args": ["--model=m.gguf"]}), "m.gguf")

    def test_nothing_named_is_none(self):
        self.assertIsNone(S.model_path_of({}))
        self.assertIsNone(S.model_path_of({"args": ["--max-context", "4096"]}))


class ModelFirst(unittest.TestCase):
    def test_the_gguf_template_wins_over_a_stale_pack(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d)
            (pack / "chat_template.jinja").write_text("STALE", encoding="utf-8")
            with mock.patch.object(S, "gguf_chat_template", return_value="NATIVE {{ messages[0].content }}") as read:
                t = S.load_chat_template({"model": "some.gguf"}, pack)
        self.assertEqual(t.render([{"role": "user", "content": "x"}]), "NATIVE x")
        read.assert_called_once_with("some.gguf")

    def test_a_lab_config_reads_the_template_from_its_args_model(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(S, "gguf_chat_template", return_value="NATIVE") as read:
            S.load_chat_template({"args": ["--model", "lab.gguf"]}, Path(d))
        read.assert_called_once_with("lab.gguf")

    def test_the_pack_is_used_when_the_model_has_no_template(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d)
            (pack / "chat_template.jinja").write_text("PACK {{ messages[0].content }}", encoding="utf-8")
            with mock.patch.object(S, "gguf_chat_template", return_value=None):
                t = S.load_chat_template({"model": "some.gguf"}, pack)
        self.assertEqual(t.render([{"role": "user", "content": "x"}]), "PACK x")

    def test_a_flint_pack_without_a_template_is_refused(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(S, "gguf_chat_template", return_value=None):
            pack = Path(d)
            with self.assertRaises(ValueError) as e:
                S.load_chat_template({"arch": "flint", "model": "some.gguf"}, pack)
        self.assertIn("flint", str(e.exception))
        self.assertIn("chat_template.jinja", str(e.exception))
        self.assertIn(str(pack), str(e.exception))

    def test_an_inkling_pack_without_a_template_is_refused(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(S, "gguf_chat_template", return_value=None):
            pack = Path(d)
            with self.assertRaises(ValueError) as e:
                S.load_chat_template({"arch": "inkling2", "model": "some.gguf"}, pack)
        self.assertIn("inkling2", str(e.exception))
        self.assertIn("chat_template.jinja", str(e.exception))
        self.assertIn(str(pack), str(e.exception))

    def test_the_bundled_template_serves_only_qwen(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(S, "gguf_chat_template", return_value=None):
            t = S.load_chat_template({"arch": "qwen35moe"}, Path(d))
        self.assertEqual(t.source, (S.ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8"))


class FromGguf(unittest.TestCase):
    def test_a_missing_path_is_none(self):
        self.assertIsNone(gguf_chat_template(None))
        self.assertIsNone(gguf_chat_template(""))
        self.assertIsNone(gguf_chat_template("no-such-file.gguf"))


class StalePack(unittest.TestCase):
    def test_a_pack_older_than_its_model_is_stale(self):
        with tempfile.TemporaryDirectory() as d:
            pack, model = Path(d) / "tokenizer", Path(d) / "m.gguf"
            pack.mkdir()
            (pack / "vocab.json").write_text("{}", encoding="utf-8")
            model.write_text("x", encoding="utf-8")
            import os
            os.utime(pack / "vocab.json", (1000, 1000))
            os.utime(model, (2000, 2000))
            self.assertTrue(S.tokenizer_pack_stale({"model": str(model)}, pack))

    def test_a_rebuilt_pack_is_fresh(self):
        with tempfile.TemporaryDirectory() as d:
            pack, model = Path(d) / "tokenizer", Path(d) / "m.gguf"
            pack.mkdir()
            (pack / "vocab.json").write_text("{}", encoding="utf-8")
            model.write_text("x", encoding="utf-8")
            import os
            os.utime(model, (1000, 1000))
            os.utime(pack / "vocab.json", (2000, 2000))
            self.assertFalse(S.tokenizer_pack_stale({"model": str(model)}, pack))

    def test_no_model_path_is_not_checked(self):
        self.assertFalse(S.tokenizer_pack_stale({}, Path("whatever")))


if __name__ == "__main__":
    unittest.main()
