"""Whole-cohort clinical statement exclusions for background graph encoding."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.model.clinical_groups import GROUPS_FILE, load_clinical_group_index


def canonical_statement_ids(statement_ids: Sequence[int]) -> tuple[int, ...]:
    values = tuple(sorted({int(value) for value in statement_ids}))
    if any(value < 0 for value in values):
        raise ValueError("excluded statement ids must be nonnegative")
    return values


def statement_exclusion_hash(statement_ids: Sequence[int]) -> str:
    values = canonical_statement_ids(statement_ids)
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


@dataclass(frozen=True)
class ClinicalExclusion:
    dataset_id: str
    snapshot_id: str
    clinical_groups: int
    topology_sha256: str
    group_index_sha256: str
    statement_ids: tuple[int, ...]

    @property
    def statement_count(self) -> int:
        return len(self.statement_ids)

    @property
    def exclusion_sha256(self) -> str:
        return statement_exclusion_hash(self.statement_ids)

    def artifact(self) -> dict[str, Any]:
        return {
            "protocol": "whole_cohort_clinical_exclusion",
            "dataset_id": self.dataset_id,
            "snapshot_id": self.snapshot_id,
            "clinical_groups": self.clinical_groups,
            "clinical_statements": self.statement_count,
            "topology_sha256": self.topology_sha256,
            "group_index_sha256": self.group_index_sha256,
            "statement_exclusion_sha256": self.exclusion_sha256,
            "statement_ids": list(self.statement_ids),
        }

    def write(self, path: Path) -> None:
        atomic_write_json(path, self.artifact())

    @classmethod
    def read(cls, path: Path, dataset_root: Path | None = None) -> ClinicalExclusion:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("protocol") != "whole_cohort_clinical_exclusion":
            raise ValueError("invalid clinical exclusion protocol")
        exclusion = cls(
            dataset_id=document["dataset_id"],
            snapshot_id=document["snapshot_id"],
            clinical_groups=int(document["clinical_groups"]),
            topology_sha256=document["topology_sha256"],
            group_index_sha256=document["group_index_sha256"],
            statement_ids=canonical_statement_ids(document["statement_ids"]),
        )
        if exclusion.clinical_groups < 1 or not exclusion.statement_ids:
            raise ValueError("clinical exclusion must contain at least one group and statement")
        if (
            exclusion.statement_count != document["clinical_statements"]
            or exclusion.exclusion_sha256 != document["statement_exclusion_sha256"]
        ):
            raise ValueError("clinical exclusion statement ids or checksum changed")
        if dataset_root is not None:
            manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
            if manifest["dataset_id"] != exclusion.dataset_id or manifest["snapshot_id"] != exclusion.snapshot_id:
                raise ValueError("clinical exclusion belongs to a different dataset")
            if len(manifest.get("clinical_groups", [])) != exclusion.clinical_groups:
                raise ValueError("clinical exclusion group count differs from the dataset")
            if sha256_file(dataset_root / "topology.parquet") != exclusion.topology_sha256:
                raise ValueError("clinical exclusion topology checksum changed")
        return exclusion


def build_clinical_exclusion(dataset_root: Path, derived_root: Path) -> ClinicalExclusion:
    """Select tensor positions by all known clinical group hashes, never by statement content."""
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    index, groups = load_clinical_group_index(derived_root)
    if groups.dataset_id != manifest["dataset_id"] or len(index) != int(manifest["statements"]):
        raise ValueError("clinical group index belongs to a different dataset")
    statement_ids = canonical_statement_ids(np.flatnonzero(index >= 0).tolist())
    expected_statements = sum(group.statements for group in groups.groups)
    if len(statement_ids) != expected_statements:
        raise ValueError("clinical exclusion count differs from the group index")
    if statement_ids and not np.array_equal(
        np.unique(index[np.asarray(statement_ids, dtype=np.int64)]), np.arange(len(groups.groups), dtype=index.dtype)
    ):
        raise ValueError("clinical exclusion does not cover every registered group")
    if statement_ids and (statement_ids[-1] >= int(manifest["statements"])):
        raise ValueError("clinical exclusion statement position exceeds dataset tensors")
    return ClinicalExclusion(
        dataset_id=manifest["dataset_id"],
        snapshot_id=manifest["snapshot_id"],
        clinical_groups=len(groups.groups),
        topology_sha256=sha256_file(dataset_root / "topology.parquet"),
        group_index_sha256=sha256_file(derived_root / GROUPS_FILE),
        statement_ids=statement_ids,
    )


__all__ = [
    "ClinicalExclusion",
    "build_clinical_exclusion",
    "canonical_statement_ids",
    "statement_exclusion_hash",
]
