from __future__ import annotations

from engine.db.connection import connect, get_db_path, resolve_db_path


def bootstrap_database():
    from engine.db.bootstrap import bootstrap_database as _bootstrap_database

    return _bootstrap_database()


__all__ = [
    "bootstrap_database",
    "connect",
    "get_db_path",
    "resolve_db_path",
]
