"""Validation and reporting for the cached clinical rebuild."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from ced.acquisition.base import sha256_file
from ced.model.schemas import DatasetManifest, TextReuse


class RebuildEncodeReport(TextReuse):
    protocol: Literal["rebuild_encode_v1"] = "rebuild_encode_v1"
    status: Literal["passed", "blocked"]
    snapshot_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    snapshot_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_group_statements_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    encoder_key: str = Field(min_length=1)
    text_records: int | None = Field(default=None, ge=0)
    downloads: Literal[0] = 0
    gpu: Literal["wenceslaus_p100"] = "wenceslaus_p100"
    gpu_used: bool
    clinical_groups: int
    families: int
    case_reports: int
    clinical_group_statements: dict[str, int]
    phenotype_normalizations_applied: Literal[0] = 0
    failure_reason: str | None = None

    @model_validator(mode="after")
    def completion(self) -> RebuildEncodeReport:
        if (self.clinical_groups, self.families, self.case_reports) != (62, 24, 38):
            raise ValueError("the rebuilt dataset must contain 24 families and 38 case reports")
        if self.clinical_groups != len(self.clinical_group_statements):
            raise ValueError("clinical group statement counts are incomplete")
        if self.status == "passed":
            if self.texts_missing or self.failure_reason is not None:
                raise ValueError("a passed rebuild cannot have missing texts or a failure reason")
            # This protocol is explicitly pinned to P100 encoding; a generic CPU report needs another protocol.
            if self.gpu_used != (self.texts_encoded_new > 0):
                raise ValueError("GPU use must be true exactly when new texts were encoded")
            if self.text_records is None:
                raise ValueError("a passed rebuild must report its text-record count")
        elif not self.failure_reason or self.texts_missing == 0 or self.gpu_used:
            raise ValueError("a blocked rebuild requires missing texts, a reason, and no GPU use")
        return self


def create_rebuild_report(
    *,
    snapshot_manifest: Path,
    dataset_manifest: Path,
    expected_group_statements: Mapping[str, int],
    reuse: TextReuse,
    encoder_key: str,
    text_records: int | None,
    status: Literal["passed", "blocked"],
    gpu_used: bool,
    failure_reason: str | None = None,
) -> RebuildEncodeReport:
    """Reconcile a prepared dataset with independent CED-source group counts."""
    snapshot_document = json.loads(snapshot_manifest.read_text(encoding="utf-8"))
    snapshot_id = snapshot_manifest.parent.name
    if snapshot_document.get("snapshot_hash") != snapshot_id:
        raise ValueError("snapshot manifest identity does not match its content-addressed path")
    dataset = DatasetManifest.model_validate_json(dataset_manifest.read_text(encoding="utf-8"))
    if dataset.dataset_id != dataset_manifest.parent.name or dataset.snapshot_id != snapshot_id:
        raise ValueError("dataset manifest lineage does not match the rebuilt snapshot")
    if dataset.unresolved_family_contexts:
        raise ValueError("rebuilt dataset contains unresolved clinical contexts")
    actual: dict[str, int] = defaultdict(int)
    kinds: dict[str, str] = {}
    for group in dataset.clinical_groups:
        actual[group.id] += group.statements
        if group.id in kinds and kinds[group.id] != group.kind:
            raise ValueError(f"conflicting clinical group kind: {group.id}")
        kinds[group.id] = group.kind
    expected = dict(sorted(expected_group_statements.items()))
    if dict(sorted(actual.items())) != expected:
        raise ValueError("prepared clinical group statement counts do not match the CED source snapshot")
    source_digest = hashlib.sha256(json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    families = sum(kind == "family" for kind in kinds.values())
    case_reports = sum(kind == "case_report" for kind in kinds.values())
    return RebuildEncodeReport(
        status=status,
        snapshot_id=snapshot_id,
        dataset_id=dataset.dataset_id,
        snapshot_manifest_sha256=sha256_file(snapshot_manifest),
        dataset_manifest_sha256=sha256_file(dataset_manifest),
        source_group_statements_sha256=source_digest,
        encoder_key=encoder_key,
        text_records=text_records,
        gpu_used=gpu_used,
        clinical_groups=len(actual),
        families=families,
        case_reports=case_reports,
        clinical_group_statements=dict(sorted(actual.items())),
        failure_reason=failure_reason,
        **reuse.model_dump(),
    )
