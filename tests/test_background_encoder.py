"""Whole-cohort clinical exclusions must cover supervision, messages, and node degrees."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.model.clinical_background import (
    ClinicalExclusion,
    build_clinical_exclusion,
    canonical_statement_ids,
    statement_exclusion_hash,
)
from ced.model.clinical_groups import build_clinical_group_index, family_group_hash
from ced.model.inference import _messages
from ced.model.schemas import ClinicalGroupManifest, DatasetManifest
from ced.model.tensors import write_tensor
from ced.model.training import _filter_statement_exclusions, config_hash, train_batches


def test_exclusion_ids_are_canonical_and_hashed() -> None:
    assert canonical_statement_ids([3, 1, 3, 0]) == (0, 1, 3)
    assert statement_exclusion_hash([3, 1, 3]) == statement_exclusion_hash([1, 3])
    with pytest.raises(ValueError, match="nonnegative"):
        canonical_statement_ids([-1])


def test_clinical_exclusion_uses_group_index_and_binds_checksums(
    tmp_path: Path, synthetic_dataset: Callable[..., int]
) -> None:
    root = tmp_path / "dataset"
    synthetic_dataset(root, batches=1, nodes_per_batch=2)
    topology = pq.read_table(root / "topology.parquet").to_pylist()
    clinical_hash = family_group_hash("CED:Family_Clinical")
    for row in topology:
        row["group_id"] = clinical_hash if row["index"] == 1 else f"background-{row['index']}"
    import pyarrow as pa

    pq.write_table(pa.Table.from_pylist(topology), root / "topology.parquet")
    manifest = DatasetManifest.model_validate_json((root / "manifest.json").read_text())
    manifest.clinical_groups = [
        ClinicalGroupManifest(id="CED:Family_Clinical", kind="family", split="validation", statements=1)
    ]
    atomic_write_json(root / "manifest.json", manifest.model_dump(mode="json"))
    derived = tmp_path / "derived"
    build_clinical_group_index(root, derived)

    exclusion = build_clinical_exclusion(root, derived)
    assert exclusion.statement_ids == (1,)
    assert exclusion.clinical_groups == 1
    assert exclusion.statement_count == 1
    path = derived / "clinical-exclusion.json"
    exclusion.write(path)
    loaded = ClinicalExclusion.read(path, root)
    assert loaded == exclusion
    assert loaded.exclusion_sha256 == statement_exclusion_hash([1])

    document = json.loads(path.read_text())
    document["statement_ids"] = [0]
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="ids or checksum changed"):
        ClinicalExclusion.read(path)


def test_filter_removes_clinical_supervision_and_messages() -> None:
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]])
    relation_id = torch.tensor([0, 1, 1])
    edge_type_id = torch.tensor([0, 1, 1])
    statement_id = torch.tensor([0, 1, 1])
    positive = torch.tensor([0, 1])
    filtered = _filter_statement_exclusions(
        edge_index, relation_id, edge_type_id, statement_id, positive, torch.tensor([0])
    )
    assert filtered[0].tolist() == [[1, 2], [2, 3]]
    assert filtered[1].tolist() == [1, 1]
    assert filtered[2].tolist() == [1, 1]
    assert filtered[3].tolist() == [1, 1]
    assert filtered[4].tolist() == [1]
    assert filtered[5].tolist() == [False, True]


def test_inference_messages_exclude_clinical_statements_in_both_scopes() -> None:
    arrays = {
        "head": np.array([0, 0, 1], dtype=np.int64),
        "tail": np.array([1, 2, 2], dtype=np.int64),
        "relation_id": np.zeros(3, dtype=np.int64),
        "split": np.array([0, 1, 2], dtype=np.int8),
        "edge_type_id": np.zeros(3, dtype=np.int64),
        "type_set_id": np.zeros(3, dtype=np.int64),
    }
    _edges, statements, _relations, _types, count = _messages(arrays, "all", [1])
    assert count == 1
    assert statements.tolist() == [0, 2, 0, 2]
    assert arrays["split"].tolist() == [0, 1, 2]

    arrays["split"] = np.array([0, 0, 2], dtype=np.int8)
    _edges, statements, _relations, _types, _count = _messages(arrays, "train", [1])
    assert statements.tolist() == [0, 0]
    with pytest.raises(ValueError, match="exceeds dataset tensors"):
        _messages(arrays, "train", [3])


def _two_statement_training_batch(root: Path) -> None:
    document = json.loads((root / "manifest.json").read_text())
    graph = document["batches"][0]["graph"]

    def replace(container: dict[str, object], name: str, values: np.ndarray) -> None:
        reference = container[name]
        assert isinstance(reference, dict)
        path = root / str(reference["path"])
        write_tensor(path, values)
        reference.update(dtype=str(values.dtype), shape=list(values.shape), sha256=sha256_file(path))

    replace(graph, "statement_id", np.array([0, 1], dtype=np.int64))
    replace(graph, "positive_statement_id", np.array([0, 1], dtype=np.int64))
    negative = graph["negative"]
    assert isinstance(negative, dict)
    replace(negative, "subject", np.zeros((2, 2), dtype=np.int64))
    replace(negative, "object", np.ones((2, 2), dtype=np.int64))
    replace(negative, "valid", np.array([[True, False], [True, False]]))
    atomic_write_json(root / "manifest.json", document)


def test_training_exclusion_changes_identity_and_resumes(tmp_path: Path, synthetic_dataset: Callable[..., int]) -> None:
    root = tmp_path / "dataset"
    synthetic_dataset(root, batches=1, nodes_per_batch=2)
    _two_statement_training_batch(root)
    checkpoint = tmp_path / "run" / "checkpoint.pt"
    metrics = train_batches(
        root, epochs=1, seed=7, checkpoint_path=checkpoint, device="cpu", excluded_statement_ids=[0]
    )
    assert metrics["batches"] == 1
    assert metrics["excluded_batches"] == 0
    assert metrics["excluded_statement_ids"] == 1
    assert metrics["statement_exclusion_sha256"] == statement_exclusion_hash([0])
    assert sha256_file(checkpoint) == (checkpoint.parent / "checkpoint.sha256").read_text().split()[0]

    resumed = train_batches(
        root, epochs=2, seed=7, checkpoint_path=checkpoint, device="cpu", excluded_statement_ids=[0]
    )
    assert resumed["batches"] == 2
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["metrics"]["statement_exclusion_sha256"] == statement_exclusion_hash([0])
    with pytest.raises(ValueError, match="checkpoint configuration"):
        train_batches(root, epochs=2, seed=7, checkpoint_path=checkpoint, device="cpu", excluded_statement_ids=[1])


def test_fully_excluded_training_fails_instead_of_saving_an_empty_model(
    tmp_path: Path, synthetic_dataset: Callable[..., int]
) -> None:
    root = tmp_path / "dataset"
    synthetic_dataset(root, batches=1, nodes_per_batch=2)
    _two_statement_training_batch(root)
    with pytest.raises(ValueError, match="no background training batches"):
        train_batches(root, epochs=1, seed=7, device="cpu", excluded_statement_ids=[0, 1])


def test_nonfinite_training_loss_is_rejected(
    tmp_path: Path, synthetic_dataset: Callable[..., int], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "dataset"
    synthetic_dataset(root, batches=1, nodes_per_batch=2)
    _two_statement_training_batch(root)
    monkeypatch.setattr("ced.model.training.train_step", lambda *args, **kwargs: float("nan"))
    with pytest.raises(ValueError, match="non-finite training loss"):
        train_batches(root, epochs=1, seed=7, device="cpu", excluded_statement_ids=[0])


def test_config_hash_preserves_default_and_separates_opt_in_variants() -> None:
    document = {"dataset_id": "d", "features": {}, "publications": {"feature_key": "pub"}}
    arguments = {"learning_rate": 0.001, "seed": 7, "auxiliary_weight": 0.1}
    default = config_hash(document, **arguments)
    assert config_hash(document, **arguments, include_publications=True) == default
    assert config_hash(document, **arguments, statement_exclusion_sha256=statement_exclusion_hash([0])) != default
    assert config_hash(document, **arguments, include_publications=False) != default
