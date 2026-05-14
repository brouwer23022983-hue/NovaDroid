from __future__ import annotations

from pathlib import Path

from nova_core.log_rotation import rotate_file_if_needed


def test_rotate_file_if_needed_moves_current_file_to_first_backup(tmp_path: Path) -> None:
    path = tmp_path / "runtime.log"
    path.write_text("oude regels\n", encoding="utf-8")

    rotated = rotate_file_if_needed(path, max_bytes=4, backups=2)

    assert rotated is True
    assert not path.exists()
    assert (tmp_path / "runtime.log.1").read_text(encoding="utf-8") == "oude regels\n"


def test_rotate_file_if_needed_shifts_existing_backups(tmp_path: Path) -> None:
    path = tmp_path / "runtime.log"
    path.write_text("nieuw\n", encoding="utf-8")
    (tmp_path / "runtime.log.1").write_text("vorig\n", encoding="utf-8")

    rotate_file_if_needed(path, max_bytes=1, backups=2)

    assert (tmp_path / "runtime.log.1").read_text(encoding="utf-8") == "nieuw\n"
    assert (tmp_path / "runtime.log.2").read_text(encoding="utf-8") == "vorig\n"
