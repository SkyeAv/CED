from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from safetensors.numpy import save_file

from ced.acquisition.base import sha256_file
from ced.model.clinical_representations import (
    load_background_representation,
    load_text_representation,
    project_representation,
)


def test_projection_is_deterministic_normalized_and_label_independent() -> None:
    values = np.asarray([[3.0, 0.0], [1.0, 2.0]], dtype=np.float32)
    first = project_representation(values, 8, 17)
    second = project_representation(values, 8, 17)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (2, 8)
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-6)
    with pytest.raises(ValueError, match="nonzero"):
        project_representation(np.zeros((1, 2), dtype=np.float32), 8, 17)


def test_text_representation_checksums_and_entity_alignment(tmp_path: Path) -> None:
    vectors = np.asarray([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    save_file({"vectors": vectors}, str(tmp_path / "vectors.safetensors"))
    index = {
        "protocol": "clinical_candidate_text_representation_v1",
        "model": "pinned-test-model",
        "revision": "a" * 40,
        "dimension": 2,
        "rows": 2,
        "entries": [{"entity_id": "HP:A", "row": 0}, {"entity_id": "HP:B", "row": 1}],
        "vectors_path": "vectors.safetensors",
        "vectors_sha256": sha256_file(tmp_path / "vectors.safetensors"),
    }
    path = tmp_path / "index.json"
    path.write_text(json.dumps(index))
    result = load_text_representation(path, ["HP:B", "HP:A"], width=2)
    np.testing.assert_allclose(result.require(["HP:A"])[0], [1.0, 0.0])
    np.testing.assert_allclose(result.require(["HP:B"])[0], [0.0, 1.0])
    with pytest.raises(ValueError, match="missing 1"):
        load_text_representation(path, ["HP:missing"], width=2)
    zero = load_text_representation(path, ["HP:missing", "HP:A"], width=2, missing_policy="zero")
    np.testing.assert_array_equal(zero.values["HP:missing"], np.zeros(2, dtype=np.float32))
    assert zero.metadata["missing_policy"] == "zero"
    (tmp_path / "vectors.safetensors").write_bytes((tmp_path / "vectors.safetensors").read_bytes() + b"bad")
    with pytest.raises(ValueError, match="checksum"):
        load_text_representation(path, ["HP:A"], width=2)


def test_background_representation_reads_only_requested_scope_and_ids(tmp_path: Path) -> None:
    table = pa.table(
        {
            "entity_id": pa.array(["HP:A", "HP:A", "HP:B", "HP:B"], pa.string()),
            "entity_index": pa.array([0, 0, 1, 1], pa.int64()),
            "message_scope": pa.array(["all", "train", "all", "train"], pa.string()),
            "dimension": pa.array([2, 2, 2, 2], pa.int32()),
            "z_node": pa.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 0.0]], pa.list_(pa.float32())),
        }
    )
    path = tmp_path / "node-embeddings.parquet"
    pq.write_table(table, path)
    result = load_background_representation(path, ["HP:A", "HP:B"], scope="all", width=2)
    np.testing.assert_allclose(result.require(["HP:A"])[0], [1.0, 0.0])
    np.testing.assert_allclose(result.require(["HP:B"])[0], [0.0, 1.0])
    assert result.sha256 == sha256_file(path)
    training = load_background_representation(path, ["HP:B"], scope="train", width=2)
    np.testing.assert_allclose(training.require(["HP:B"])[0], [1.0, 0.0])
    with pytest.raises(ValueError, match="returned 0 of 1"):
        load_background_representation(path, ["HP:C"], scope="train", width=2)
    zero = load_background_representation(path, ["HP:B", "HP:C"], scope="train", width=2, missing_policy="zero")
    np.testing.assert_allclose(zero.require(["HP:B"])[0], [1.0, 0.0])
    np.testing.assert_array_equal(zero.require(["HP:C"])[0], np.zeros(2, dtype=np.float32))
    assert zero.metadata["missing_policy"] == "zero"
    assert zero.metadata["missing_count"] == "1"
    assert len(zero.metadata["missing_sha256"]) == 64
    empty = load_background_representation(path, ["HP:C"], scope="train", width=2, missing_policy="zero")
    np.testing.assert_array_equal(empty.require(["HP:C"])[0], np.zeros(2, dtype=np.float32))
    assert empty.source_dimension == 2
    complete = load_background_representation(path, ["HP:B"], scope="train", width=2, missing_policy="zero")
    assert complete.metadata["missing_policy"] == "zero"

    duplicate_path = tmp_path / "duplicate-embeddings.parquet"
    pq.write_table(pa.concat_tables([table, table.slice(2, 2)]), duplicate_path)
    with pytest.raises(ValueError, match="returned 2 of 1"):
        load_background_representation(duplicate_path, ["HP:B"], scope="train", width=2, missing_policy="error")
    with pytest.raises(ValueError, match="duplicate requested"):
        load_background_representation(duplicate_path, ["HP:B"], scope="train", width=2, missing_policy="zero")

    empty_scope_path = tmp_path / "empty-scope-embeddings.parquet"
    pq.write_table(table.slice(0, 1), empty_scope_path)
    with pytest.raises(ValueError, match="scope has no rows"):
        load_background_representation(empty_scope_path, ["HP:C"], scope="train", width=2, missing_policy="zero")
