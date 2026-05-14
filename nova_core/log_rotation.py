from __future__ import annotations

from pathlib import Path


def rotate_file_if_needed(
    path: str | Path,
    *,
    max_bytes: int,
    backups: int,
) -> bool:
    target = Path(path)
    if max_bytes <= 0 or backups <= 0:
        return False
    if not target.exists() or target.stat().st_size < max_bytes:
        return False

    for index in range(backups, 0, -1):
        backup = _backup_path(target, index)
        if index == backups:
            backup.unlink(missing_ok=True)
            continue

        next_backup = _backup_path(target, index + 1)
        if backup.exists():
            backup.replace(next_backup)

    target.replace(_backup_path(target, 1))
    return True


def _backup_path(path: Path, index: int) -> Path:
    return path.with_name(f"{path.name}.{index}")
