"""The lab entry named in a runtime message follows the host."""
from __future__ import annotations

import os
import unittest

from serve.lab_entry import lab_entry


class LabEntryTest(unittest.TestCase):
    def test_it_names_the_entry_for_this_host(self) -> None:
        expected = "hyper_lab.bat" if os.name == "nt" else "hyper_lab.sh"
        self.assertEqual(lab_entry(), expected)

    def test_a_runtime_hint_uses_the_same_entry(self) -> None:
        from serve.engine_service import DRAFT_HEAD_HINT

        self.assertIn(f"({lab_entry()})", DRAFT_HEAD_HINT)
        self.assertNotIn("hyper_lab.bat" if os.name != "nt" else "hyper_lab.sh", DRAFT_HEAD_HINT)


if __name__ == "__main__":
    unittest.main()
