"""Store the dataset fields added alongside class merging and labeled imports.

The relational tables from 0004 only knew the original blob shape. Newer datasets
also carry:

- `datasets.next_class_id`: high-water mark, so ids of merged-away classes are
  never reissued to a new class (old annotations would silently change meaning).
- `dataset_classes.merged_from_json`: the classes folded into this one, used to
  remap labels/boxes that still reference the old ids.
- `dataset_sources.metadata_json`: per-source extras such as `labeled_dataset`.

Then copies those fields out of any `dataset.json` blob still in `json_documents`
(0005 backfilled images and classes but had no column for them). Only fills
values that are still NULL, so re-running is a no-op.
"""

from __future__ import annotations

import json
import logging
import sqlite3

logger = logging.getLogger("VisionForge.DBMigrator")


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def apply(conn: sqlite3.Connection) -> None:
    for table, column in (
        ("datasets", "next_class_id INTEGER"),
        ("dataset_classes", "merged_from_json TEXT"),
        ("dataset_sources", "metadata_json TEXT"),
    ):
        if column.split()[0] not in _columns(conn, table):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")

    has_documents = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'json_documents'"
    ).fetchone()
    if not has_documents:
        return

    project_ids = {row[0] for row in conn.execute("SELECT project_id FROM datasets")}
    updated = 0
    for key, payload in conn.execute(
        "SELECT path, payload_json FROM json_documents WHERE path LIKE '%dataset.json'"
    ).fetchall():
        parts = key.replace("\\", "/").split("/")
        if len(parts) < 3 or parts[-1] != "dataset.json" or parts[-3] != "projects":
            continue
        project_id = parts[-2]
        if project_id not in project_ids:
            continue
        try:
            dataset = json.loads(payload)
        except (TypeError, ValueError):
            continue
        if not isinstance(dataset, dict):
            continue

        changed = False
        next_class_id = dataset.get("next_class_id")
        if isinstance(next_class_id, int):
            cursor = conn.execute(
                "UPDATE datasets SET next_class_id = ? WHERE project_id = ? AND next_class_id IS NULL",
                (next_class_id, project_id),
            )
            changed |= cursor.rowcount > 0

        for cls in dataset.get("classes") or []:
            if not isinstance(cls, dict) or not cls.get("merged_from") or not isinstance(cls.get("id"), int):
                continue
            cursor = conn.execute(
                "UPDATE dataset_classes SET merged_from_json = ? "
                "WHERE project_id = ? AND class_id = ? AND merged_from_json IS NULL",
                (json.dumps(cls["merged_from"], ensure_ascii=False), project_id, cls["id"]),
            )
            changed |= cursor.rowcount > 0

        # Sources have no stable key; match by position only when the lists line up.
        blob_sources = [source for source in dataset.get("sources") or [] if isinstance(source, dict)]
        rows = conn.execute(
            "SELECT id, source_type, source_path FROM dataset_sources WHERE project_id = ? ORDER BY id",
            (project_id,),
        ).fetchall()
        if len(rows) == len(blob_sources):
            for (row_id, source_type, source_path), source in zip(rows, blob_sources, strict=True):
                if (source.get("type") or "", source.get("path") or "") != (source_type, source_path):
                    continue
                extra = {k: v for k, v in source.items() if k not in {"type", "path", "added_at"}}
                if not extra:
                    continue
                cursor = conn.execute(
                    "UPDATE dataset_sources SET metadata_json = ? WHERE id = ? AND metadata_json IS NULL",
                    (json.dumps(extra, ensure_ascii=False), row_id),
                )
                changed |= cursor.rowcount > 0

        updated += changed

    if updated:
        logger.info("Copied class-merge/source metadata for %d dataset(s) from JSON blobs.", updated)
