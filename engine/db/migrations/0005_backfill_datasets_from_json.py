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

        images = dataset.get("images") or []
        classes = dataset.get("classes") or []
        sources = dataset.get("sources") or []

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
                (project_id, int(cls["id"]), cls.get("name") or "", cls.get("color"), index)
                for index, cls in enumerate(classes)
                if isinstance(cls, dict) and cls.get("id") is not None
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
                    image["id"],
                    index,
                    image.get("path") or "",
                    image.get("split") or "unassigned",
                    1 if image.get("detection_done") else 0,
                    1 if image.get("is_augmented") else 0,
                    image.get("augmentation_source_id"),
                    now,
                    now,
                )
                for index, image in enumerate(images)
                if isinstance(image, dict) and image.get("id")
            ],
        )

        conn.executemany(
            "INSERT OR IGNORE INTO dataset_image_labels (project_id, image_id, class_id) VALUES (?, ?, ?)",
            [
                (project_id, image["id"], int(class_id))
                for image in images
                if isinstance(image, dict) and image.get("id")
                for class_id in (image.get("labels") or [])
            ],
        )

        conn.executemany(
            """
            INSERT INTO dataset_image_boxes
                (project_id, image_id, box_index, class_id, x, y, w, h)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    project_id,
                    image["id"],
                    box_index,
                    int(box["class_id"]),
                    float(box["x"]),
                    float(box["y"]),
                    float(box["w"]),
                    float(box["h"]),
                )
                for image in images
                if isinstance(image, dict) and image.get("id")
                for box_index, box in enumerate(image.get("boxes") or [])
                if isinstance(box, dict)
            ],
        )

        imported += 1
        logger.info(
            "Migrated dataset for project %s (%d images, %d classes)",
            project_id,
            len(images),
            len(classes),
        )

    if imported:
        logger.info("Backfilled %d dataset(s) into relational tables.", imported)
