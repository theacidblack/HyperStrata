"""serve/test_family_name.py - the API's model name per model family: the config's "model_name" wins; without one,
the family's name (qwen36 -> qwen3.6-35b-a3b, flint -> flint-40b-a2.5b, inkling2 -> inkling-2-mini), and qwen36's for
a config that names neither.

    python -m unittest serve.test_family_name
"""
from __future__ import annotations

import unittest

from serve.server import FAMILY_MODEL_NAMES, default_model_name


class FamilyName(unittest.TestCase):
    def test_config_name_wins(self):
        self.assertEqual(default_model_name({"model_name": "my-qwen3.6-q2_0", "arch": "qwen35moe"}),
                         "my-qwen3.6-q2_0")

    def test_per_family(self):
        self.assertEqual(default_model_name({"arch": "qwen35moe"}), "qwen3.6-35b-a3b")
        self.assertEqual(default_model_name({"arch": "clover_moe"}), "qwen3.6-35b-a3b")
        self.assertEqual(default_model_name({"arch": "tiel36"}), "qwen3.6-35b-a3b")
        self.assertEqual(default_model_name({"arch": "flint"}), "flint-40b-a2.5b")
        self.assertEqual(default_model_name({"arch": "inkling2"}), "inkling-2-mini")
        self.assertEqual(default_model_name({"arch": "inkling2_loop"}), "inkling-2-mini")

    def test_old_configs(self):
        self.assertEqual(default_model_name({}), "qwen3.6-35b-a3b")
        self.assertEqual(default_model_name({"arch": "something-else"}), "qwen3.6-35b-a3b")
        self.assertEqual(set(FAMILY_MODEL_NAMES), {"qwen36", "flint", "inkling2"})
        self.assertEqual(FAMILY_MODEL_NAMES["qwen36"], "qwen3.6-35b-a3b")


if __name__ == "__main__":
    unittest.main()
