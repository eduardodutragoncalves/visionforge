"""Backfill the relational dataset tables from the stored JSON blobs.

Reads every `projects/<id>/dataset.json` document out of `json_documents` and
expands it into datasets / dataset_classes / dataset_sources / dataset_images /
dataset_image_labels / dataset_image_boxes.

The source blobs are deliberately left in place: they are the rollback path if a
problem surfaces after deploy. A later migration can drop them once the relational
tables have proven themselves.

Idempotent: projects already present in `datasets` are skipped, so re-running is a
no-op rather than a duplicate import.

Deliberately does not use DatasetRepository -- migrations run inside a transaction
on a connection supplied by the runner, and must not depend on application code
that will keep changing underneath them.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from datetime import datetime

logger = logging.getLogger("VisionForge.DBMigrator")

_DATASET_KEY_RE = re.compile(r"^projects/([^/]+)/dataset\.json$")


def apply(conn: sqlite3.Connection) -> None:
    now = datetime.utcnow().isoformat()

    already_imported = {
        row["project_id"] for row in conn.execute("SELECT project_id FROM datasets")
    }

    rows = conn.execute(
        "SELECT path, payload_json FROM json_documents WHERE path LIKE 'projects/%/dataset.json'"
    ).fetchall()

    imported = 0
    skipped = 0
    for row in rows:
        match = _DATASET_KEY_RE.match(row["path"])
        if not match:
            continue
        project_id = match.group(1)
        if project_id in already_imported:
            continue

        try:
            dataset = json.loads(row["payload_json"])
        except (TypeError, ValueError):
            logger.warning("Skipping unreadable dataset blob for project %s", project_id)
            continue
        if not isinstance(dataset, dict):
            continue

        # One SAVEPOINT per project: a blob this migration cannot make sense of skips
        # that project (its JSON stays in place for `_adopt_legacy_blob` and manual
        # recovery) instead of aborting the whole migration -- which would make
        # `bootstrap_database()` fail, and the engine refuse to start, on every boot.
        conn.execute("SAVEPOINT backfill_project")
        try:
            _import_dataset(conn, project_id, dataset, now)
        except Exception:
            conn.execute("ROLLBACK TO SAVEPOINT backfill_project")
            conn.execute("RELEASE SAVEPOINT backfill_project")
            logger.exception(
                "Could not backfill dataset for project %s; left as JSON for later adoption.",
                project_id,
            )
            skipped += 1
            continue
        conn.execute("RELEASE SAVEPOINT backfill_project")

        imported += 1

    if imported or skipped:
        logger.info(
            "Backfilled %d dataset(s) into relational tables (%d skipped).", imported, skipped
        )


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _clean_box(box):
    """Return a (class_id, x, y, w, h) tuple, or None for an incomplete box."""
    if not isinstance(box, dict):
        return None
    class_id = _as_int(box.get("class_id"))
    if class_id is None:
        return None
    try:
        coords = tuple(float(box[key]) for key in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        return None
    return (class_id, *coords)


def _import_dataset(conn: sqlite3.Connection, project_id: str, dataset: dict, now: str) -> None:
    """Expand one dataset blob into the relational tables.

    Legacy blobs were never constrained the way the new tables are, so values that
    would violate a key or fail a conversion are dropped here rather than raised:
    duplicate class / image ids keep their first occurrence (what the old UI
    displayed), and null labels or boxes missing a coordinate are skipped.
    """
    raw_images = dataset.get("images") or []
    raw_classes = dataset.get("classes") or []
    sources = dataset.get("sources") or []

    classes = []
    seen_class_ids = set()
    for cls in raw_classes:
        if not isinstance(cls, dict):
            continue
        class_id = _as_int(cls.get("id"))
        if class_id is None or class_id in seen_class_ids:
            continue
        seen_class_ids.add(class_id)
        classes.append((class_id, cls))

    images = []
    seen_image_ids = set()
    for image in raw_images:
        if not isinstance(image, dict) or not image.get("id"):
            continue
        image_id = str(image["id"])
        if image_id in seen_image_ids:
            continue
        seen_image_ids.add(image_id)
        images.append((image_id, image))

    dropped_images = len(raw_images) - len(images)
    dropped_classes = len(raw_classes) - len(classes)
    if dropped_images or dropped_classes:
        logger.warning(
            "Project %s: dropped %d malformed/duplicate image(s) and %d class(es) during backfill",
            project_id,
            dropped_images,
            dropped_classes,
        )

    conn.execute(
        """
        INSERT INTO datasets
            (project_id, dataset_id, root_path, task, format, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            project_id,
            dataset.get("id") or f"dataset_{project_id}",
            dataset.get("root_path") or "",
            dataset.get("task") or "classification",
            dataset.get("format") or "yolo",
            dataset.get("created_at") or now,
            dataset.get("updated_at") or now,
        ),
    )

    conn.executemany(
        "INSERT INTO dataset_classes (project_id, class_id, name, color, class_index) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (project_id, class_id, cls.get("name") or "", cls.get("color"), index)
            for index, (class_id, cls) in enumerate(classes)
        ],
    )

    conn.executemany(
        "INSERT INTO dataset_sources (project_id, source_type, source_path, added_at) "
        "VALUES (?, ?, ?, ?)",
        [
            (project_id, source.get("type") or "", source.get("path") or "", source.get("added_at"))
            for source in sources
            if isinstance(source, dict)
        ],
    )

    conn.executemany(
        """
        INSERT INTO dataset_images
            (project_id, image_id, image_index, path, split, detection_done,
             is_augmented, augmentation_source_id, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                project_id,
                image_id,
                index,
                image.get("path") or "",
                image.get("split") or "unassigned",
                1 if image.get("detection_done") else 0,
                1 if image.get("is_augmented") else 0,
                image.get("augmentation_source_id"),
                now,
                now,
            )
            for index, (image_id, image) in enumerate(images)
        ],
    )

    conn.executemany(
        "INSERT OR IGNORE INTO dataset_image_labels (project_id, image_id, class_id) VALUES (?, ?, ?)",
        [
            (project_id, image_id, class_id)
            for image_id, image in images
            for class_id in (_as_int(label) for label in (image.get("labels") or []))
            if class_id is not None
        ],
    )

    box_rows = []
    for image_id, image in images:
        clean = [b for b in (_clean_box(box) for box in (image.get("boxes") or [])) if b is not None]
        for box_index, (class_id, x, y, w, h) in enumerate(clean):
            box_rows.append((project_id, image_id, box_index, class_id, x, y, w, h))
    conn.executemany(
        """
        INSERT INTO dataset_image_boxes
            (project_id, image_id, box_index, class_id, x, y, w, h)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        box_rows,
    )

    logger.info(
        "Migrated dataset for project %s (%d images, %d classes)",
        project_id,
        len(images),
        len(classes),
    )
