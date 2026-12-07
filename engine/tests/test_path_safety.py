"""Ids from URL path parameters must never escape their parent directory.

Regression: `paths.get_run_dir(pid, "..")` resolved to the project directory, so
`DELETE /projects/{pid}/runs/%2E%2E` rmtree'd the entire project (dataset images,
variants, models) and then answered 500. `%2E%2E` is used because HTTP clients
normalize a literal `..` segment away before sending, but the server decodes the
percent-encoded form back to `..`.
"""

import pytest

from engine.io import paths


@pytest.mark.parametrize("bad_id", ["", ".", "..", "a/b", "..\\x", "nul\x00byte"])
@pytest.mark.parametrize(
    "helper",
    [
        lambda value: paths.get_project_dir(value),
        lambda value: paths.get_run_dir("proj1234", value),
        lambda value: paths.get_variant_dir("proj1234", value),
    ],
    ids=["project", "run", "variant"],
)
def test_path_helpers_reject_ids_that_are_not_a_single_segment(helper, bad_id):
    with pytest.raises(paths.InvalidPathSegmentError):
        helper(bad_id)


@pytest.mark.parametrize("good_id", ["ab12cd34", "run_1a2b3c4d", "var_20260101_120000", "deploy-1.2"])
def test_path_helpers_accept_real_id_shapes(good_id):
    assert paths.get_run_dir("proj1234", good_id).name == good_id
    assert paths.get_variant_dir("proj1234", good_id).name == good_id
    assert paths.get_project_dir(good_id).name == good_id


def test_invalid_path_segment_is_a_value_error():
    """Existing `except ValueError` handlers keep mapping it to a 400."""
    assert issubclass(paths.InvalidPathSegmentError, ValueError)


def test_deleting_run_dot_dot_does_not_delete_the_project(client, project, isolated_workspace):
    project_dir = paths.get_project_dir(project["id"])
    canary = project_dir / "dataset" / "images" / "keep.jpg"
    canary.parent.mkdir(parents=True, exist_ok=True)
    canary.write_bytes(b"not really a jpeg")

    response = client.delete(f"/projects/{project['id']}/runs/%2E%2E")

    assert response.status_code == 400, response.text
    assert canary.exists(), "the project directory was wiped"
    assert client.get(f"/projects/{project['id']}").status_code == 200


def test_get_run_with_traversal_id_is_a_client_error(client, project):
    response = client.get(f"/projects/{project['id']}/runs/%2E%2E")
    assert response.status_code == 400
