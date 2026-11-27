"""Benchmark for dataset read/write hot paths.

Not part of the pytest suite -- run it directly to compare storage strategies:

    python -m engine.tests.bench_dataset                # synthetic, 10k images
    python -m engine.tests.bench_dataset --images 20000

To measure a real project instead of a synthetic one, point it at a copy of a
real database (never the live one):

    cp workspace/visionforge.db /tmp/bench.db
    VISIONFORGE_WORKSPACE=$PWD/workspace VISIONFORGE_DB_PATH=/tmp/bench.db \\
        python -m engine.tests.bench_dataset --project-id 57c95cf7

Measured on a real 10853-image project, before and after the move from a single
JSON blob to relational tables:

                                     blob        relational   speedup
    get_dataset()                     38.9 ms      29.8 ms       1.3x
    list_images(limit=200)            36.6 ms       1.4 ms        26x
    get_image_path()  (one image)     40.5 ms       0.6 ms        68x
    update_image_labels()  (1 click) 455.0 ms       2.6 ms       175x
    500x get_image_path()             19.6 s        0.3 s         65x

Under the blob every one of those was O(total images): the whole dataset was
parsed, and on write re-validated against the JSON schema and re-serialized.
`get_dataset()` is the one operation that is still inherently O(n) -- it returns
every image by design -- which is why it barely moves.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _bench(label: str, fn, repeats: int = 5) -> float:
    fn()  # warm up
    started = time.perf_counter()
    for _ in range(repeats):
        fn()
    elapsed_ms = (time.perf_counter() - started) / repeats * 1000
    print(f"  {label:44} {elapsed_ms:9.1f} ms")
    return elapsed_ms


def _seed_synthetic_project(project_id: str, image_count: int) -> None:
    from engine.io import manifests, paths

    images = [
        {
            "id": f"img{index:07d}",
            "path": f"/synthetic/images/img{index:07d}.jpg",
            "split": "unassigned",
            "labels": [index % 5],
            "boxes": [],
            "detection_done": False,
            "is_augmented": False,
            "augmentation_source_id": None,
        }
        for index in range(image_count)
    ]
    manifests.save_manifest(
        paths.get_dataset_manifest_path(project_id),
        {
            "id": f"dataset_{project_id}",
            "project_id": project_id,
            "root_path": "",
            "task": "classification",
            "format": "yolo",
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
            "sources": [],
            "classes": [{"id": index, "name": f"class_{index}"} for index in range(5)],
            "images": images,
        },
        "dataset",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=10000, help="synthetic dataset size")
    parser.add_argument("--project-id", default=None, help="benchmark an existing project instead")
    parser.add_argument("--thumbnails", type=int, default=500, help="thumbnail grid size to simulate")
    args = parser.parse_args()

    if args.project_id is None:
        workspace = Path(tempfile.mkdtemp(prefix="vf-bench-"))
        os.environ["VISIONFORGE_WORKSPACE"] = str(workspace)
        os.environ["VISIONFORGE_DB_PATH"] = str(workspace / "visionforge.db")
        os.environ["VISIONFORGE_LOG_PATH"] = str(workspace / "engine.log")

    from engine.db import bootstrap_database

    bootstrap_database()

    from engine.services.dataset_service import dataset_service

    project_id = args.project_id
    if project_id is None:
        project_id = "bench"
        _seed_synthetic_project(project_id, args.images)

    images = dataset_service.get_dataset(project_id)["images"]
    if not images:
        print(f"Project {project_id} has no images; nothing to measure.")
        return 1

    print(f"\ndataset: {len(images)} images (project {project_id})\n")

    image_id = images[0]["id"]
    original_labels = list(images[0].get("labels") or [])

    _bench("get_dataset()", lambda: dataset_service.get_dataset(project_id))
    _bench("list_images(limit=200)", lambda: dataset_service.list_images(project_id, limit=200))
    _bench("get_image_path()  (one image)", lambda: dataset_service.get_image_path(project_id, image_id))
    _bench(
        "update_image_labels()  (one click)",
        lambda: dataset_service.update_image_labels(project_id, image_id, original_labels or [0]),
        repeats=3,
    )

    grid = min(args.thumbnails, len(images))
    started = time.perf_counter()
    for image in images[:grid]:
        dataset_service.get_image_path(project_id, image["id"])
    print(f"\n  {f'{grid}x get_image_path()  (thumbnail grid)':44} {time.perf_counter() - started:9.1f} s\n")

    # Leave the project as we found it.
    dataset_service.update_image_labels(project_id, image_id, original_labels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
