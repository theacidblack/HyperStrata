from __future__ import annotations

import os

from hyperlab.services.log_store import BoundedLogWriter, prune_log_folder


def test_bounded_writer_rotates_and_keeps_the_latest_bytes(tmp_path):
    path = tmp_path / "run.log"
    writer = BoundedLogWriter(path, max_bytes=8, backups=1)
    writer.write(b"abcdef")
    writer.write(b"ghij")
    writer.close()

    assert path.read_bytes() == b"ghij"
    assert (tmp_path / "run.log.1").read_bytes() == b"abcdef"


def test_prune_log_folder_respects_budget_and_protects_current(tmp_path):
    current = tmp_path / "current.log"
    current.write_bytes(b"x" * 20)
    old = tmp_path / "old.log"
    old.write_bytes(b"x" * 40)
    older = tmp_path / "older.engine.log"
    older.write_bytes(b"x" * 40)
    now = 10_000.0
    for item in (current, old, older):
        os.utime(item, (now - 3600, now - 3600))

    removed = prune_log_folder(
        tmp_path,
        current=(current,),
        keep_files=1,
        max_total_bytes=60,
        min_age_s=1,
        now=now,
    )

    assert current.exists()
    assert removed
    assert sum(item.stat().st_size for item in tmp_path.iterdir()) <= 60
