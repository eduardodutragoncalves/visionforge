"""Tests for the migration runner and the data migrations it applies."""

import pytest

from engine.db import connect
from engine.db.migrator import apply_pending_migrations, discover_migrations
from engine.io import manifests, paths


def test_all_migrations_are_discovered_in_version_order():
    migrations = discover_migrations()
    versions = [migration.version for migration in migrations]
    assert versions == sorted(versions)
    assert len(versions) == len(set(versions)), "versions must be unique"


def test_discovery_includes_both_sql_and_python_migrations():
    suffixes = {migration.path.suffix for migration in discover_migrations()}
    assert ".sql" in suffixes
    assert ".py" in suffixes


def test_bootstrap_is_idempotent(isolated_workspace):
    """A second bootstrap applies nothing and leaves the schema intact."""
    from engine.db import bootstrap_database

    result = bootstrap_database()
    assert result.applied == []


def test_migrations_record_themselves(isolated_workspace):
    with connect() as conn:
        rows = conn.execute("SELECT version, name FROM schema_migrations ORDER BY version").fetchall()

    recorded = {int(row["version"]) for row in rows}
    expected = {migration.version for migration in discover_migrations()}
    assert recorded == expected


def test_a_failing_python_migration_rolls_back(isolated_workspace, tmp_path):
    """Migration bodies are transactional: a raising `apply` leaves no trace."""
    migrations_dir = tmp_path / "broken_migrations"
    migrations_dir.mkdir()
    # A version far above the real ones, so the checksum guard for already-applied
    # migrations does not fire before the behavior under test.
    (migrations_dir / "9001_explode.py").write_text(
        "def apply(conn):\n"
        "    conn.execute('CREATE TABLE canary (id INTEGER)')\n"
        "    raise RuntimeError('boom')\n"
    )

    with connect() as conn:
        with pytest.raises(RuntimeError, match="boom"):
            apply_pending_migrations(conn, migrations_dir=migrations_dir)

        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert "canary" not in tables


def test_python_migration_without_apply_is_rejected(isolated_workspace, tmp_path):
    migrations_dir = tmp_path / "no_apply"
    migrations_dir.mkdir()
    (migrations_dir / "9001_nothing.py").write_text("VALUE = 1\n")

    with connect() as conn:
        with pytest.raises(ValueError, match="must define `apply"):
            apply_pending_migrations(conn, migrations_dir=migrations_dir)


# --- 0003: absolute -> relative document keys -------------------------------

def test_0003_rewrites_absolute_keys_to_relative(isolated_workspace):
    """A database written by the old absolute-key code stays readable after migrating."""
    target = paths.get_dataset_manifest_path("p1")
    payload = {"id": "dataset_p1", "images": [{"id": "img1", "labels": [3]}]}

    # Simulate a pre-migration row: same document, keyed by absolute path.
    absolute_key = target.resolve().as_posix()
    with connect() as conn:
        conn.execute(
            "INSERT INTO json_documents (path, payload_json, schema_name, updated_at) "
            "VALUES (?, ?, NULL, '2026-01-01T00:00:00')",
            (absolute_key, '{"id": "dataset_p1", "images": [{"id": "img1", "labels": [3]}]}'),
        )
        conn.commit()
        # Re-run just the key migration against this legacy row.
        migration = next(m for m in discover_migrations() if m.version == 3)
        from engine.db.migrator import _run_migration_body

        _run_migration_body(conn, migration)
        conn.commit()

        remaining = [row["path"] for row in conn.execute("SELECT path FROM json_documents").fetchall()]

    assert absolute_key not in remaining
    assert "projects/p1/dataset.json" in remaining
    assert manifests.load_manifest(target) == payload


def test_0003_leaves_relative_keys_untouched(isolated_workspace):
    target = paths.get_dataset_manifest_path("p2")
    manifests.save_manifest(target, {"id": "dataset_p2"})

    with connect() as conn:
        migration = next(m for m in discover_migrations() if m.version == 3)
        from engine.db.migrator import _run_migration_body

        _run_migration_body(conn, migration)
        conn.commit()

    assert manifests.load_manifest(target) == {"id": "dataset_p2"}


def test_documents_are_keyed_relative_to_the_workspace(isolated_workspace):
    """The whole point of 0003: keys must not embed the workspace location."""
    manifests.save_manifest(paths.get_project_dir("p1") / "project.json", {"id": "p1"})

    with connect() as conn:
        keys = [row["path"] for row in conn.execute("SELECT path FROM json_documents").fetchall()]

    assert keys == ["projects/p1/project.json"]
    assert str(isolated_workspace) not in keys[0]
