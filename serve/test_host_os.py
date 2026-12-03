"""Server host choices: entry name, page-cache facility, loader path variable."""
from __future__ import annotations

import unittest
from unittest import mock

from serve import cache_drop, config, lab_entry


class LabEntryHostTest(unittest.TestCase):
    def test_macos_names_the_command_file(self) -> None:
        with mock.patch.object(lab_entry.os, "name", "posix"), mock.patch.object(
            lab_entry.sys, "platform", "darwin"
        ):
            self.assertEqual(lab_entry.lab_entry(), "hyper_lab.command")
            self.assertTrue(lab_entry.is_macos())

    def test_linux_names_the_shell_file(self) -> None:
        with mock.patch.object(lab_entry.os, "name", "posix"), mock.patch.object(
            lab_entry.sys, "platform", "linux"
        ):
            self.assertEqual(lab_entry.lab_entry(), "hyper_lab.sh")
            self.assertFalse(lab_entry.is_macos())


class CacheDropHostTest(unittest.TestCase):
    def test_macos_is_not_offered_the_linux_facility(self) -> None:
        env = {"STRATA_DROP_CACHE_ON_EXIT": "1"}
        with mock.patch.object(cache_drop.os, "posix_fadvise", None, create=True):
            self.assertFalse(cache_drop.enabled(env))

    def test_linux_with_the_call_is_offered_it(self) -> None:
        env = {"STRATA_DROP_CACHE_ON_EXIT": "1"}
        with mock.patch.object(cache_drop.os, "name", "posix"), mock.patch.object(
            cache_drop.os, "posix_fadvise", lambda *a: None, create=True
        ):
            self.assertTrue(cache_drop.enabled(env))


class LibraryPathHostTest(unittest.TestCase):
    def test_each_host_gets_its_loader_variable(self) -> None:
        with mock.patch.object(config.os, "name", "nt"):
            self.assertEqual(config.library_path_var(), "PATH")
        with mock.patch.object(config.os, "name", "posix"), mock.patch.object(
            config.sys, "platform", "linux"
        ):
            self.assertEqual(config.library_path_var(), "LD_LIBRARY_PATH")
        with mock.patch.object(config.os, "name", "posix"), mock.patch.object(
            config.sys, "platform", "darwin"
        ):
            self.assertEqual(config.library_path_var(), "DYLD_LIBRARY_PATH")


if __name__ == "__main__":
    unittest.main()
