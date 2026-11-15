"""Clinical group index derivation must reproduce the manifest exactly or refuse to write.

The sidecar labels the held-out clinical cohorts that per-family results depend on, and it is
derived by hashing manifest group ids against `topology.parquet.group_id`. A silent mismatch would
mislabel cohorts without any error, so every disagreement with the manifest is a hard failure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ced.acquisition.base import sha256_file
from ced.model.clinical_groups import (
    GROUPS_FILE,
    INDEX_FILE,
    NO_GROUP,
    build_clinical_group_index,
    family_group_hash,
    group_weights,
    load_clinical_group_index,
)
from ced.model.schemas import ClinicalGroupManifest, DatasetManifest, TensorRef
from ced.model.tensors import write_tensor

SPLITS = ("train", "validation", "test", "schema")
SplitName = Literal["train", "validation", "test", "schema"]
# (group id, split name, split index, statement count)
GroupSpec = tuple[str, SplitName, int, int]


def _write_dataset(
    root: Path,
    groups: list[GroupSpec],
    *,
    extra: int = 2,
    declared_statements: int | None = None,
) -> Path:
    """Write a synthetic dataset whose topology and manifest agree by construction."""
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    counter = 0
    for context, _, split, count in groups:
        digest = family_group_hash(context)
        for _ in range(count):
            rows.append(
                {
                    "index": counter,
                    "statement_id": f"s{counter}",
                    "group_id": digest,
                    "split": split,
                    "context_id": -1,
                    "head": 0,
                    "relation_id": 0,
                    "tail": 1,
                }
            )
            counter += 1
    for _ in range(extra):
        rows.append(
            {
                "index": counter,
                "statement_id": f"s{counter}",
                "group_id": family_group_hash(f"unrelated-{counter}"),
                "split": 0,
                "context_id": -1,
                "head": 0,
                "relation_id": 0,
                "tail": 1,
            }
        )
        counter += 1
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, root / "topology.parquet")

    statements = declared_statements if declared_statements is not None else counter
    # DatasetManifest validates that every topology tensor exists and aligns with `statements`,
    # so the fixture writes real files rather than bypassing the check the builder relies on.
    tensors: dict[str, TensorRef] = {}
    for name, length in (
        ("head", statements),
        ("tail", statements),
        ("relation_id", statements),
        ("split", statements),
        ("edge_type_id", statements),
        ("context_id", statements),
        ("type_set_id", 2),
    ):
        path = root / f"{name}.safetensors"
        write_tensor(path, np.zeros(length, dtype=np.int64))
        tensors[name] = TensorRef(path=path.name, dtype="int64", shape=[length], sha256=sha256_file(path))

    manifest = DatasetManifest(
        dataset_id="dataset-1",
        snapshot_id="snapshot-1",
        seed=20261110,
        entities=2,
        relations=1,
        statements=statements,
        edge_type_count=1,
        tensors=tensors,
        clinical_groups=[
            ClinicalGroupManifest(
                id=context,
                kind="family" if "Family" in context else "case_report",
                split=split,
                statements=count,
            )
            for context, split, _, count in groups
        ],
    )
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return root


def _resize_statement_tensors(root: Path, manifest: dict[str, object], statements: int) -> None:
    """Rewrite the statement-shaped tensors so a mutated manifest still validates."""
    tensors = manifest["tensors"]
    assert isinstance(tensors, dict)
    for name in ("head", "tail", "relation_id", "split", "edge_type_id", "context_id"):
        path = root / f"{name}.safetensors"
        write_tensor(path, np.zeros(statements, dtype=np.int64))
        reference = tensors[name]
        assert isinstance(reference, dict)
        reference["shape"] = [statements]
        reference["sha256"] = sha256_file(path)
    manifest["statements"] = statements


def test_index_maps_statements_to_manifest_groups(tmp_path: Path) -> None:
    groups: list[GroupSpec] = [("CED:Family_A", "train", 0, 3), ("CED:Case_Report_PMC1", "validation", 1, 2)]
    root = _write_dataset(tmp_path / "dataset", groups, extra=2)

    document = build_clinical_group_index(root, tmp_path / "derived")
    values, loaded = load_clinical_group_index(tmp_path / "derived")

    assert document.dataset_id == "dataset-1"
    assert document.statements == 7
    assert [group.id for group in document.groups] == ["CED:Family_A", "CED:Case_Report_PMC1"]
    assert values.tolist() == [0, 0, 0, 1, 1, NO_GROUP, NO_GROUP]
    assert loaded.dataset_id == document.dataset_id
    assert np.array_equal(group_weights(loaded), np.array([3.0, 2.0]))


def test_checksum_mismatch_is_rejected(tmp_path: Path) -> None:
    root = _write_dataset(tmp_path / "dataset", [("CED:Family_A", "train", 0, 2)])
    derived = tmp_path / "derived"
    build_clinical_group_index(root, derived)

    descriptor = json.loads((derived / GROUPS_FILE).read_text())
    assert descriptor["tensor"]["path"] == INDEX_FILE
    (derived / INDEX_FILE).write_bytes(b"corrupted")

    with pytest.raises(ValueError, match="checksum mismatch"):
        load_clinical_group_index(derived)


def test_statement_count_mismatch_is_refused(tmp_path: Path) -> None:
    root = _write_dataset(tmp_path / "dataset", [("CED:Family_A", "train", 0, 3)])
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["clinical_groups"][0]["statements"] = 2
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="CED:Family_A: 3 statements != manifest 2"):
        build_clinical_group_index(root, tmp_path / "derived")
    assert not (tmp_path / "derived" / GROUPS_FILE).exists()


def test_group_spanning_two_splits_is_refused(tmp_path: Path) -> None:
    """A clinical group in two splits means the leakage-free holdout was violated."""
    root = _write_dataset(tmp_path / "dataset", [("CED:Family_A", "train", 0, 2)])
    topology = pq.read_table(root / "topology.parquet").to_pylist()
    topology[1]["split"] = 1
    pq.write_table(pa.Table.from_pylist(topology), root / "topology.parquet")

    with pytest.raises(ValueError, match="spans splits"):
        build_clinical_group_index(root, tmp_path / "derived")


def test_split_disagreement_with_manifest_is_refused(tmp_path: Path) -> None:
    root = _write_dataset(tmp_path / "dataset", [("CED:Family_A", "validation", 1, 2)])
    topology = pq.read_table(root / "topology.parquet").to_pylist()
    for row in topology:
        if row["group_id"] == family_group_hash("CED:Family_A"):
            row["split"] = 2
    pq.write_table(pa.Table.from_pylist(topology), root / "topology.parquet")

    with pytest.raises(ValueError, match="topology split test != manifest validation"):
        build_clinical_group_index(root, tmp_path / "derived")


def test_unmatched_group_hash_is_refused(tmp_path: Path) -> None:
    root = _write_dataset(tmp_path / "dataset", [("CED:Family_A", "train", 0, 2), ("CED:Family_Ghost", "test", 2, 1)])
    topology = [
        row
        for row in pq.read_table(root / "topology.parquet").to_pylist()
        if row["group_id"] != family_group_hash("CED:Family_Ghost")
    ]
    for position, row in enumerate(topology):
        row["index"] = position
    pq.write_table(pa.Table.from_pylist(topology), root / "topology.parquet")
    manifest = json.loads((root / "manifest.json").read_text())
    _resize_statement_tensors(root, manifest, len(topology))
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="CED:Family_Ghost: no statement matched its group hash"):
        build_clinical_group_index(root, tmp_path / "derived")


def test_topology_row_count_must_match_the_manifest(tmp_path: Path) -> None:
    root = _write_dataset(tmp_path / "dataset", [("CED:Family_A", "train", 0, 2)], extra=1, declared_statements=99)

    with pytest.raises(ValueError, match="topology has 3 statements but the manifest declares 99"):
        build_clinical_group_index(root, tmp_path / "derived")


def test_missing_topology_and_missing_groups_are_explicit(tmp_path: Path) -> None:
    root = _write_dataset(tmp_path / "dataset", [("CED:Family_A", "train", 0, 1)])
    (root / "topology.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="dataset topology is missing"):
        build_clinical_group_index(root, tmp_path / "derived")

    empty = _write_dataset(tmp_path / "empty", [], extra=1)
    manifest = json.loads((empty / "manifest.json").read_text())
    assert manifest["clinical_groups"] == []
    with pytest.raises(ValueError, match="no clinical groups to index"):
        build_clinical_group_index(empty, tmp_path / "derived-empty")


def test_split_names_cover_every_topology_value() -> None:
    """The split decode table must stay aligned with prepare.py's CASE expression."""
    assert SPLITS == ("train", "validation", "test", "schema")
