"""Rewrite `json_documents.path` keys to be relative to the workspace root.

Earlier versions keyed every manifest by its absolute filesystem path, which tied
the database to one machine and one workspace location. Moving the workspace --
or setting VISIONFORGE_WORKSPACE to a new directory -- orphaned every document.

This is a Python migration rather than SQL because the workspace root is only
known at runtime.

Idempotent: rows already stored with a relative key do not match the prefix and
are left alone.
"""

import sqlite3


def apply(conn: sqlite3.Connection) -> None:
    from engine.io import paths

    workspace_root = paths.get_workspace_root().resolve().as_posix()
    prefix = workspace_root.rstrip("/") + "/"

    # An exact prefix compare, not LIKE: LIKE ignores ASCII case and treats `_` / `%`
    # in the workspace path as wildcards, so it could match (and mangle) keys that
    # belong to a different directory.
    rows = conn.execute(
        "SELECT path FROM json_documents WHERE substr(path, 1, ?) = ? ORDER BY path",
        (len(prefix), prefix),
    ).fetchall()

    for row in rows:
        absolute_key = row["path"]
        relative_key = absolute_key[len(prefix):]
        if not relative_key:
            continue
        # OR REPLACE covers the case where a relative key already exists for the
        # same document: the absolute row holds the authoritative payload.
        conn.execute(
            "UPDATE OR REPLACE json_documents SET path = ? WHERE path = ?",
            (relative_key, absolute_key),
        )
