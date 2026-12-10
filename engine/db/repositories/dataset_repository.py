"""Relational storage for dataset manifests.

Replaces the single-JSON-blob representation, where every read parsed the whole
dataset and every write re-validated and re-serialized it. On a real 10.8k-image
project that cost ~455 ms per label click and ~19.6 s to resolve the paths behind
a 500-thumbnail grid.

The dict shapes returned here are byte-compatible with the old blob format --
`dataset_service` and the API contract are unchanged on purpose.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import datetime
from typing import Any, Dict, Iterable, Iterator, List, Optional

from engine.db.connection import transaction
from engine.db.repositories.base import BaseRepository

DEFAULT_TASK = "classification"
DEFAULT_FORMAT = "yolo"


def _now() -> str:
    return datetime.utcnow().isoformat()


def _class_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    entry = {"id": int(row["class_id"]), "name": row["name"]}
    if row["color"] is not None:
        # Absent rather than null, as in the blob format: the schema types it as a string.
        entry["color"] = row["color"]
    if row["merged_from_json"]:
        entry["merged_from"] = json.loads(row["merged_from_json"])
    return entry


def _source_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    # Extra keys (e.g. `labeled_dataset`) live in metadata_json; the core columns win.
    source = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
    source.update({"type": row["source_type"], "path": row["source_path"], "added_at": row["added_at"]})
    return source


_SOURCE_CORE_KEYS = {"type", "path", "added_at"}


def _source_metadata_json(source: Dict[str, Any]) -> Optional[str]:
    extra = {key: value for key, value in source.items() if key not in _SOURCE_CORE_KEYS}
    return json.dumps(extra, ensure_ascii=False) if extra else None


def _image_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["image_id"],
        "path": row["path"],
        "split": row["split"],
        "labels": [],
        "boxes": [],
        "detection_done": bool(row["detection_done"]),
        "is_augmented": bool(row["is_augmented"]),
        "augmentation_source_id": row["augmentation_source_id"],
    }


class DatasetRepository(BaseRepository):
    # --- existence / meta ---------------------------------------------------

    def exists(self, project_id: str) -> bool:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM datasets WHERE project_id = ?", (project_id,)
            ).fetchone()
        return row is not None

    def get_meta(self, project_id: str) -> Optional[Dict[str, Any]]:
        """Dataset header (task, format, timestamps) without touching images."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM datasets WHERE project_id = ?", (project_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["dataset_id"],
            "project_id": project_id,
            "root_path": row["root_path"],
            "task": row["task"],
            "format": row["format"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _attach_labels_and_boxes(
        self,
        conn: sqlite3.Connection,
        project_id: str,
        images_by_id: Dict[str, Dict[str, Any]],
        image_ids: Optional[Iterable[str]] = None,
    ) -> None:
        """Fill in labels/boxes for the given images with two batched queries."""
        if not images_by_id:
            return

        if image_ids is None:
            label_rows = conn.execute(
                "SELECT image_id, class_id FROM dataset_image_labels "
                "WHERE project_id = ? ORDER BY image_id, class_id",
                (project_id,),
            )
            box_rows = conn.execute(
                "SELECT image_id, class_id, x, y, w, h FROM dataset_image_boxes "
                "WHERE project_id = ? ORDER BY image_id, box_index",
                (project_id,),
            )
        else:
            ids = list(image_ids)
            placeholders = ",".join("?" * len(ids))
            label_rows = conn.execute(
                f"SELECT image_id, class_id FROM dataset_image_labels "
                f"WHERE project_id = ? AND image_id IN ({placeholders}) "
                f"ORDER BY image_id, class_id",
                (project_id, *ids),
            )
            box_rows = conn.execute(
                f"SELECT image_id, class_id, x, y, w, h FROM dataset_image_boxes "
                f"WHERE project_id = ? AND image_id IN ({placeholders}) "
                f"ORDER BY image_id, box_index",
                (project_id, *ids),
            )

        for row in label_rows:
            image = images_by_id.get(row["image_id"])
            if image is not None:
                image["labels"].append(int(row["class_id"]))

        for row in box_rows:
            image = images_by_id.get(row["image_id"])
            if image is not None:
                image["boxes"].append({
                    "class_id": int(row["class_id"]),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "w": float(row["w"]),
                    "h": float(row["h"]),
                })

    # --- whole-dataset access ----------------------------------------------

    def load(self, project_id: str) -> Optional[Dict[str, Any]]:
        """Return the full dataset in the legacy blob shape, or None if absent."""
        with self.connection() as conn:
            meta = conn.execute(
                "SELECT * FROM datasets WHERE project_id = ?", (project_id,)
            ).fetchone()
            if meta is None:
                return None

            classes = self._fetch_classes(conn, project_id)
            sources = [
                _source_row_to_dict(row)
                for row in conn.execute(
                    "SELECT source_type, source_path, added_at, metadata_json FROM dataset_sources "
                    "WHERE project_id = ? ORDER BY id",
                    (project_id,),
                )
            ]

            images: List[Dict[str, Any]] = []
            images_by_id: Dict[str, Dict[str, Any]] = {}
            for row in conn.execute(
                "SELECT * FROM dataset_images WHERE project_id = ? ORDER BY image_index, image_id",
                (project_id,),
            ):
                image = _image_row_to_dict(row)
                images.append(image)
                images_by_id[image["id"]] = image

            self._attach_labels_and_boxes(conn, project_id, images_by_id)

        dataset = {
            "id": meta["dataset_id"],
            "project_id": project_id,
            "root_path": meta["root_path"],
            "task": meta["task"],
            "format": meta["format"],
            "created_at": meta["created_at"],
            "updated_at": meta["updated_at"],
            "sources": sources,
            "classes": classes,
            "images": images,
        }
        if meta["next_class_id"] is not None:
            dataset["next_class_id"] = int(meta["next_class_id"])
        return dataset

    @staticmethod
    def _fetch_classes(conn: sqlite3.Connection, project_id: str) -> List[Dict[str, Any]]:
        return [
            _class_row_to_dict(row)
            for row in conn.execute(
                "SELECT class_id, name, color, merged_from_json FROM dataset_classes "
                "WHERE project_id = ? ORDER BY class_index, class_id",
                (project_id,),
            )
        ]

    def get_classes(self, project_id: str) -> List[Dict[str, Any]]:
        """Class list alone -- for hot paths that must not load every image."""
        with self.connection() as conn:
            return self._fetch_classes(conn, project_id)

    @contextlib.contextmanager
    def _write_connection(self, conn: Optional[sqlite3.Connection]) -> Iterator[sqlite3.Connection]:
        if conn is not None:
            # Caller owns the connection and its transaction (atomic multi-store writes).
            with transaction(conn):
                yield conn
            return
        with self.connection() as own, transaction(own):
            yield own

    def replace(
        self, project_id: str, dataset: Dict[str, Any], conn: Optional[sqlite3.Connection] = None
    ) -> None:
        """Persist a complete dataset, replacing whatever was stored before.

        Used by bulk operations (ingestion, augmentation, class edits) where the
        service still works on the dataset as a whole. Single-image edits go
        through the targeted methods below instead.
        """
        now = _now()
        images = dataset.get("images") or []
        classes = dataset.get("classes") or []
        sources = dataset.get("sources") or []

        next_class_id = dataset.get("next_class_id")

        with self._write_connection(conn) as conn:
            conn.execute(
                """
                INSERT INTO datasets
                    (project_id, dataset_id, root_path, task, format, created_at, updated_at,
                     next_class_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    dataset_id = excluded.dataset_id,
                    root_path = excluded.root_path,
                    task = excluded.task,
                    format = excluded.format,
                    updated_at = excluded.updated_at,
                    next_class_id = excluded.next_class_id
                """,
                (
                    project_id,
                    dataset.get("id") or f"dataset_{project_id}",
                    dataset.get("root_path") or "",
                    dataset.get("task") or DEFAULT_TASK,
                    dataset.get("format") or DEFAULT_FORMAT,
                    dataset.get("created_at") or now,
                    dataset.get("updated_at") or now,
                    int(next_class_id) if next_class_id is not None else None,
                ),
            )

            # Children are rewritten wholesale; ON DELETE CASCADE clears labels
            # and boxes along with their images.
            conn.execute("DELETE FROM dataset_images WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM dataset_classes WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM dataset_sources WHERE project_id = ?", (project_id,))

            conn.executemany(
                "INSERT INTO dataset_classes "
                "(project_id, class_id, name, color, class_index, merged_from_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        project_id,
                        int(cls["id"]),
                        cls.get("name") or "",
                        cls.get("color"),
                        index,
                        json.dumps(cls["merged_from"], ensure_ascii=False) if cls.get("merged_from") else None,
                    )
                    for index, cls in enumerate(classes)
                    if cls.get("id") is not None
                ],
            )
            conn.executemany(
                "INSERT INTO dataset_sources "
                "(project_id, source_type, source_path, added_at, metadata_json) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        project_id,
                        source.get("type") or "",
                        source.get("path") or "",
                        source.get("added_at"),
                        _source_metadata_json(source),
                    )
                    for source in sources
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
                ],
            )
            conn.executemany(
                "INSERT OR IGNORE INTO dataset_image_labels (project_id, image_id, class_id) VALUES (?, ?, ?)",
                [
                    (project_id, image["id"], int(class_id))
                    for image in images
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
                    for box_index, box in enumerate(image.get("boxes") or [])
                ],
            )

    def delete(self, project_id: str) -> None:
        with self.connection() as conn, transaction(conn):
            conn.execute("DELETE FROM datasets WHERE project_id = ?", (project_id,))
            # Children hang off `datasets` via ON DELETE CASCADE, but images are
            # keyed independently, so clear them explicitly too.
            conn.execute("DELETE FROM dataset_images WHERE project_id = ?", (project_id,))

    # --- targeted reads (the hot paths) ------------------------------------

    def list_images(self, project_id: str, limit: int = 200, offset: int = 0) -> List[Dict[str, Any]]:
        """Page through images using real SQL LIMIT/OFFSET."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM dataset_images WHERE project_id = ? "
                "ORDER BY image_index, image_id LIMIT ? OFFSET ?",
                (project_id, max(0, int(limit)), max(0, int(offset))),
            ).fetchall()

            images = [_image_row_to_dict(row) for row in rows]
            images_by_id = {image["id"]: image for image in images}
            if images_by_id:
                self._attach_labels_and_boxes(conn, project_id, images_by_id, images_by_id.keys())
        return images

    def get_image(self, project_id: str, image_id: str) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM dataset_images WHERE project_id = ? AND image_id = ?",
                (project_id, image_id),
            ).fetchone()
            if row is None:
                return None
            image = _image_row_to_dict(row)
            self._attach_labels_and_boxes(conn, project_id, {image_id: image}, [image_id])
        return image

    def get_image_path(self, project_id: str, image_id: str) -> Optional[str]:
        """One indexed lookup -- this is what the thumbnail grid hammers."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT path FROM dataset_images WHERE project_id = ? AND image_id = ?",
                (project_id, image_id),
            ).fetchone()
        return row["path"] if row else None

    def count_images(self, project_id: str) -> int:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS total FROM dataset_images WHERE project_id = ?",
                (project_id,),
            ).fetchone()
        return int(row["total"])

    def stats(self, project_id: str, task: str) -> Dict[str, Any]:
        """Counts for the project overview, computed in SQL instead of in Python."""
        with self.connection() as conn:
            images_total = conn.execute(
                "SELECT COUNT(*) AS c FROM dataset_images WHERE project_id = ?", (project_id,)
            ).fetchone()["c"]
            classes_total = conn.execute(
                "SELECT COUNT(*) AS c FROM dataset_classes WHERE project_id = ?", (project_id,)
            ).fetchone()["c"]
            sources_total = conn.execute(
                "SELECT COUNT(*) AS c FROM dataset_sources WHERE project_id = ?", (project_id,)
            ).fetchone()["c"]

            # The image that represents the project on its card: the first original
            # one, falling back to an augmented copy only if nothing else exists.
            cover = conn.execute(
                "SELECT image_id FROM dataset_images WHERE project_id = ? "
                "ORDER BY is_augmented, image_index, image_id LIMIT 1",
                (project_id,),
            ).fetchone()

            if task == "detection":
                labels_total = conn.execute(
                    "SELECT COUNT(*) AS c FROM dataset_image_boxes WHERE project_id = ?", (project_id,)
                ).fetchone()["c"]
                labeled_images = conn.execute(
                    "SELECT COUNT(DISTINCT image_id) AS c FROM dataset_image_boxes WHERE project_id = ?",
                    (project_id,),
                ).fetchone()["c"]
            else:
                labels_total = conn.execute(
                    "SELECT COUNT(*) AS c FROM dataset_image_labels WHERE project_id = ?", (project_id,)
                ).fetchone()["c"]
                labeled_images = conn.execute(
                    "SELECT COUNT(DISTINCT image_id) AS c FROM dataset_image_labels WHERE project_id = ?",
                    (project_id,),
                ).fetchone()["c"]

        return {
            "cover_image_id": cover["image_id"] if cover else None,
            "images_total": int(images_total),
            "labeled_images": int(labeled_images),
            "labels_total": int(labels_total),
            "classes_total": int(classes_total),
            "sources_total": int(sources_total),
        }

    # --- targeted writes (the hot paths) -----------------------------------

    def _touch(self, conn: sqlite3.Connection, project_id: str) -> None:
        conn.execute("UPDATE datasets SET updated_at = ? WHERE project_id = ?", (_now(), project_id))

    def set_image_labels(self, project_id: str, image_id: str, labels: List[int]) -> Optional[Dict[str, Any]]:
        """Replace one image's labels. Touches only that image's rows."""
        normalized = sorted({int(label) for label in labels})
        with self.connection() as conn, transaction(conn):
            exists = conn.execute(
                "SELECT 1 FROM dataset_images WHERE project_id = ? AND image_id = ?",
                (project_id, image_id),
            ).fetchone()
            if exists is None:
                return None
            conn.execute(
                "DELETE FROM dataset_image_labels WHERE project_id = ? AND image_id = ?",
                (project_id, image_id),
            )
            conn.executemany(
                "INSERT INTO dataset_image_labels (project_id, image_id, class_id) VALUES (?, ?, ?)",
                [(project_id, image_id, class_id) for class_id in normalized],
            )
            self._touch(conn, project_id)
        return self.get_image(project_id, image_id)

    def set_images_labels(self, project_id: str, image_ids: List[str], labels: List[int]) -> int:
        normalized = sorted({int(label) for label in labels})
        with self.connection() as conn, transaction(conn):
            placeholders = ",".join("?" * len(image_ids)) if image_ids else None
            if not placeholders:
                return 0
            known = [
                row["image_id"]
                for row in conn.execute(
                    f"SELECT image_id FROM dataset_images "
                    f"WHERE project_id = ? AND image_id IN ({placeholders})",
                    (project_id, *image_ids),
                )
            ]
            if not known:
                return 0
            known_placeholders = ",".join("?" * len(known))
            conn.execute(
                f"DELETE FROM dataset_image_labels "
                f"WHERE project_id = ? AND image_id IN ({known_placeholders})",
                (project_id, *known),
            )
            conn.executemany(
                "INSERT INTO dataset_image_labels (project_id, image_id, class_id) VALUES (?, ?, ?)",
                [(project_id, image_id, class_id) for image_id in known for class_id in normalized],
            )
            self._touch(conn, project_id)
        return len(known)

    def set_image_boxes(
        self,
        project_id: str,
        image_id: str,
        boxes: List[Dict[str, Any]],
        *,
        detection_done: Optional[bool] = None,
        conn: Optional[sqlite3.Connection] = None,
    ) -> Optional[Dict[str, Any]]:
        """Replace one image's boxes (and optionally its review flag).

        Pass `conn` to join a caller's transaction, e.g. to commit a reviewed image
        together with the suggestion manifest it consumed.
        """
        with self._write_connection(conn) as conn:
            previous = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM dataset_image_boxes AS boxes "
                "WHERE boxes.project_id = images.project_id AND boxes.image_id = images.image_id) AS has_boxes "
                "FROM dataset_images AS images WHERE images.project_id = ? AND images.image_id = ?",
                (project_id, image_id),
            ).fetchone()
            if previous is None:
                return None
            conn.execute(
                "DELETE FROM dataset_image_boxes WHERE project_id = ? AND image_id = ?",
                (project_id, image_id),
            )
            conn.executemany(
                "INSERT INTO dataset_image_boxes "
                "(project_id, image_id, box_index, class_id, x, y, w, h) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        project_id,
                        image_id,
                        index,
                        int(box["class_id"]),
                        float(box["x"]),
                        float(box["y"]),
                        float(box["w"]),
                        float(box["h"]),
                    )
                    for index, box in enumerate(boxes)
                ],
            )
            if detection_done is None and bool(previous["has_boxes"]) != bool(boxes):
                detection_done = False
            if detection_done is not None:
                conn.execute(
                    "UPDATE dataset_images SET detection_done = ?, updated_at = ? "
                    "WHERE project_id = ? AND image_id = ?",
                    (1 if detection_done else 0, _now(), project_id, image_id),
                )
            self._touch(conn, project_id)
            row = conn.execute(
                "SELECT * FROM dataset_images WHERE project_id = ? AND image_id = ?",
                (project_id, image_id),
            ).fetchone()
            image = _image_row_to_dict(row)
            self._attach_labels_and_boxes(conn, project_id, {image_id: image}, [image_id])
        return image

    def set_image_detection_done(
        self, project_id: str, image_id: str, detection_done: bool
    ) -> Optional[Dict[str, Any]]:
        with self.connection() as conn, transaction(conn):
            cursor = conn.execute(
                "UPDATE dataset_images SET detection_done = ?, updated_at = ? "
                "WHERE project_id = ? AND image_id = ?",
                (1 if detection_done else 0, _now(), project_id, image_id),
            )
            if cursor.rowcount == 0:
                return None
            self._touch(conn, project_id)
        return self.get_image(project_id, image_id)

    def get_images(self, project_id: str, image_ids: List[str]) -> List[Dict[str, Any]]:
        """Fetch several images by id in one round trip."""
        if not image_ids:
            return []
        placeholders = ",".join("?" * len(image_ids))
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM dataset_images WHERE project_id = ? AND image_id IN ({placeholders}) "
                f"ORDER BY image_index, image_id",
                (project_id, *image_ids),
            ).fetchall()
            images = [_image_row_to_dict(row) for row in rows]
            images_by_id = {image["id"]: image for image in images}
            if images_by_id:
                self._attach_labels_and_boxes(conn, project_id, images_by_id, images_by_id.keys())
        return images

    def delete_images(self, project_id: str, image_ids: List[str]) -> List[Dict[str, Any]]:
        """Remove images (labels and boxes cascade) and return what was removed."""
        removed = self.get_images(project_id, image_ids)
        if not removed:
            return []

        placeholders = ",".join("?" * len(removed))
        with self.connection() as conn, transaction(conn):
            conn.execute(
                f"DELETE FROM dataset_images WHERE project_id = ? AND image_id IN ({placeholders})",
                (project_id, *[image["id"] for image in removed]),
            )
            self._touch(conn, project_id)
        return removed


dataset_repository = DatasetRepository()
