from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterator

from engine.db.connection import connect, resolve_db_path


class BaseRepository:
    def __init__(self, db_path: str | Path | None = None):
        # Kept unresolved on purpose. Repositories are module-level singletons, so
        # resolving here would freeze the database location at import time and
        # ignore any later VISIONFORGE_DB_PATH / workspace change (which is exactly
        # what made the cache service point at the wrong file).
        self._db_path = db_path

    @property
    def db_path(self) -> Path:
        return resolve_db_path(self._db_path)

    @contextlib.contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        # sqlite3's own context manager only commits/rolls back; it never closes.
        conn = connect(self._db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def row_to_dict(row: sqlite3.Row | None) -> Dict[str, Any] | None:
        if row is None:
            return None
        return {key: row[key] for key in row.keys()}
