-- Recreate the dataset table group without the foreign key to `projects`.
--
-- Migration 0001 declared `datasets.project_id REFERENCES projects(id)`, but the
-- projects table is never populated: projects live as manifests. With
-- PRAGMA foreign_keys=ON that constraint rejects every insert into `datasets`,
-- which is part of why this schema was never actually used.
--
-- Dropping and recreating is safe here: all of these tables are empty, having
-- never been written to. The FK can be reintroduced when projects themselves
-- move into the database.

DROP TABLE IF EXISTS dataset_image_boxes;

DROP TABLE IF EXISTS dataset_image_labels;

DROP TABLE IF EXISTS dataset_images;

DROP TABLE IF EXISTS dataset_classes;

DROP TABLE IF EXISTS dataset_sources;

DROP TABLE IF EXISTS datasets;

CREATE TABLE datasets (
    project_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    root_path TEXT NOT NULL DEFAULT '',
    task TEXT NOT NULL DEFAULT 'classification',
    format TEXT NOT NULL DEFAULT 'yolo',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE dataset_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_path TEXT NOT NULL,
    added_at TEXT,
    FOREIGN KEY (project_id) REFERENCES datasets(project_id) ON DELETE CASCADE
);

CREATE INDEX idx_dataset_sources_project ON dataset_sources(project_id);

CREATE TABLE dataset_classes (
    project_id TEXT NOT NULL,
    class_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    color TEXT,
    class_index INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (project_id, class_id),
    FOREIGN KEY (project_id) REFERENCES datasets(project_id) ON DELETE CASCADE
);

CREATE INDEX idx_dataset_classes_project_order ON dataset_classes(project_id, class_index);

CREATE TABLE dataset_images (
    project_id TEXT NOT NULL,
    image_id TEXT NOT NULL,
    image_index INTEGER NOT NULL DEFAULT 0,
    path TEXT NOT NULL,
    split TEXT NOT NULL DEFAULT 'unassigned',
    detection_done INTEGER NOT NULL DEFAULT 0,
    is_augmented INTEGER NOT NULL DEFAULT 0,
    augmentation_source_id TEXT,
    created_at TEXT,
    updated_at TEXT,
    PRIMARY KEY (project_id, image_id),
    FOREIGN KEY (project_id) REFERENCES datasets(project_id) ON DELETE CASCADE
);

-- `image_index` preserves the order images had in the JSON array, which the UI
-- relies on for stable pagination.
CREATE INDEX idx_dataset_images_project_order ON dataset_images(project_id, image_index);

CREATE INDEX idx_dataset_images_project_split ON dataset_images(project_id, split);

CREATE INDEX idx_dataset_images_project_augmented ON dataset_images(project_id, is_augmented);

CREATE TABLE dataset_image_labels (
    project_id TEXT NOT NULL,
    image_id TEXT NOT NULL,
    class_id INTEGER NOT NULL,
    PRIMARY KEY (project_id, image_id, class_id),
    FOREIGN KEY (project_id, image_id) REFERENCES dataset_images(project_id, image_id) ON DELETE CASCADE
);

CREATE INDEX idx_dataset_labels_project_class ON dataset_image_labels(project_id, class_id);

CREATE TABLE dataset_image_boxes (
    project_id TEXT NOT NULL,
    image_id TEXT NOT NULL,
    box_index INTEGER NOT NULL,
    class_id INTEGER NOT NULL,
    x REAL NOT NULL,
    y REAL NOT NULL,
    w REAL NOT NULL,
    h REAL NOT NULL,
    PRIMARY KEY (project_id, image_id, box_index),
    FOREIGN KEY (project_id, image_id) REFERENCES dataset_images(project_id, image_id) ON DELETE CASCADE
);

CREATE INDEX idx_dataset_boxes_project_image ON dataset_image_boxes(project_id, image_id, box_index);
