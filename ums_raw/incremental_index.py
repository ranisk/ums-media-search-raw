from __future__ import annotations

from pathlib import Path

from ums_raw.build_index import index_path


def incremental_index(path: str | Path, force: bool = False) -> dict:
    return index_path(path, force=force)
