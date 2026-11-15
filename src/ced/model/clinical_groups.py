"""Per-statement clinical group membership, derived without touching dataset identity.

Why this module exists: candidate selection ranks on clinical exact Hits@10 and the final report
needs per-clinical-group Hits@10/MRR/support, but the prepared dataset persists no
``family_context`` string. What it does persist is ``topology.parquet.group_id``, which
``ced.model.prepare`` sets to ``sha256('family' || chr(0) || family_context)`` for clinical
statements. The manifest lists every clinical group id in plaintext, so hashing those ids
reproduces the mapping exactly. Verified on the production dataset: 58 of 58 groups matched, with
zero split or statement-count mismatches against the manifest.

``context_id`` cannot serve instead. ``prepare`` assigns it through
``LEFT JOIN entities f ON s.qualifier_context = f.id AND f.id <> s.subject AND f.id <> s.object``,
and that exclusion resolves only 35 of 58 groups over 960 statements, silently dropping most
``CED:Case_Report_*`` groups whose context entity is the statement's own subject or object.

The sidecar lives outside the checksummed dataset directory, so neither ``validate_checksums`` nor
the dataset identity hash changes, and rebuilding it never invalidates encoded features. The
builder re-verifies every group's statement count and split against the manifest, because a stale
or mis-ordered sidecar would silently mislabel the held-out clinical cohorts that the paper's
per-family results depend on.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import duckdb
import numpy as np

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.models import ConfigBase
from ced.model.schemas import ClinicalGroupManifest, DatasetManifest, TensorRef
from ced.model.tensors import read_tensor, write_tensor_compressed

INDEX_FILE = "clinical-group-index.safetensors.zst"
GROUPS_FILE = "clinical-groups.json"
NO_GROUP = -1
# prepare.py hashes clinical statements under this domain separator.
FAMILY_DOMAIN = "family"
_SPLIT_NAMES = ("train", "validation", "test", "schema")


class ClinicalGroupIndexDocument(ConfigBase):
    """Sidecar descriptor: which dataset it describes, its groups, and the tensor holding them."""

    dataset_id: str
    statements: int
    groups: list[ClinicalGroupManifest]
    tensor: TensorRef


def family_group_hash(context_id: str) -> str:
    """Reproduce prepare.py's clinical ``group_id`` for one family context."""
    return hashlib.sha256(f"{FAMILY_DOMAIN}\x00{context_id}".encode()).hexdigest()


def _manifest(dataset_root: Path) -> DatasetManifest:
    return DatasetManifest.model_validate_json((dataset_root / "manifest.json").read_text())


def _mapping_clause(groups: list[ClinicalGroupManifest]) -> tuple[str, list[object]]:
    """Build a SQL VALUES join from group hash to group position, keeping the mapping in the query.

    Materializing 6.2M hash strings in Python would cost hundreds of megabytes for a join that
    DuckDB can do in one pass over 58 values.
    """
    rows = ", ".join(f"(?, {index})" for index in range(len(groups)))
    parameters: list[object] = [family_group_hash(group.id) for group in groups]
    return f"(VALUES {rows}) AS mapping(group_id, group_index)", parameters


def build_clinical_group_index(dataset_root: Path, derived: Path) -> ClinicalGroupIndexDocument:
    """Derive and verify the per-statement clinical group index for one prepared dataset."""
    manifest = _manifest(dataset_root)
    groups = list(manifest.clinical_groups)
    if not groups:
        raise ValueError(f"dataset {manifest.dataset_id} has no clinical groups to index")
    topology = dataset_root / "topology.parquet"
    if not topology.is_file():
        raise FileNotFoundError(f"dataset topology is missing: {topology}")

    mapping, parameters = _mapping_clause(groups)
    connection = duckdb.connect()
    try:
        totals = connection.execute(
            f"""
            SELECT count(*), count(*) FILTER (WHERE mapping.group_index IS NOT NULL)
            FROM read_parquet('{topology}') AS topology
            LEFT JOIN {mapping} ON topology.group_id = mapping.group_id
            """,
            parameters,
        ).fetchone()
        per_group = connection.execute(
            f"""
            SELECT mapping.group_index, topology.split, count(*) AS statements
            FROM read_parquet('{topology}') AS topology
            JOIN {mapping} ON topology.group_id = mapping.group_id
            GROUP BY mapping.group_index, topology.split
            ORDER BY mapping.group_index, topology.split
            """,
            parameters,
        ).fetchall()
        index_rows = connection.execute(
            f"""
            SELECT coalesce(mapping.group_index, {NO_GROUP}) AS group_index
            FROM read_parquet('{topology}') AS topology
            LEFT JOIN {mapping} ON topology.group_id = mapping.group_id
            ORDER BY topology.index
            """,
            parameters,
        ).fetchnumpy()
    finally:
        connection.close()

    assert totals is not None
    statements = int(totals[0])
    if statements != manifest.statements:
        raise ValueError(f"topology has {statements} statements but the manifest declares {manifest.statements}")

    # Every group must appear exactly once, in its declared split, with its declared count. A
    # group split across two splits would mean the leakage-free holdout was violated.
    observed: dict[int, list[tuple[int, int]]] = {}
    for group_index, split, count in per_group:
        observed.setdefault(int(group_index), []).append((int(split), int(count)))
    problems: list[str] = []
    for position, group in enumerate(groups):
        entries = observed.get(position, [])
        if not entries:
            problems.append(f"{group.id}: no statement matched its group hash")
            continue
        if len(entries) > 1:
            problems.append(f"{group.id}: spans splits {sorted(_SPLIT_NAMES[s] for s, _ in entries)}")
            continue
        split, count = entries[0]
        if _SPLIT_NAMES[split] != group.split:
            problems.append(f"{group.id}: topology split {_SPLIT_NAMES[split]} != manifest {group.split}")
        if count != group.statements:
            problems.append(f"{group.id}: {count} statements != manifest {group.statements}")
    if problems:
        raise ValueError("clinical group index disagrees with the manifest: " + "; ".join(problems))

    values = np.asarray(index_rows["group_index"], dtype=np.int64)
    if values.shape[0] != statements:
        raise ValueError(f"index has {values.shape[0]} rows for {statements} statements")
    if values.max(initial=NO_GROUP) >= len(groups):
        raise ValueError("index references a clinical group outside the manifest")

    derived.mkdir(parents=True, exist_ok=True)
    tensor_path = derived / INDEX_FILE
    write_tensor_compressed(tensor_path, values)
    document = ClinicalGroupIndexDocument(
        dataset_id=manifest.dataset_id,
        statements=statements,
        groups=groups,
        tensor=TensorRef(
            path=INDEX_FILE,
            dtype="int64",
            shape=[statements],
            sha256=sha256_file(tensor_path),
        ),
    )
    atomic_write_json(derived / GROUPS_FILE, document.model_dump(mode="json"))
    return document


def load_clinical_group_index(derived: Path) -> tuple[np.ndarray, ClinicalGroupIndexDocument]:
    """Load a derived index, rejecting a sidecar that does not match its own descriptor."""
    document = ClinicalGroupIndexDocument.model_validate_json((derived / GROUPS_FILE).read_text())
    path = derived / document.tensor.path
    if sha256_file(path) != document.tensor.sha256:
        raise ValueError(f"clinical group index checksum mismatch: {path}")
    values = read_tensor(
        path,
        column=document.tensor.column,
        dtype=document.tensor.dtype,
        shape=document.tensor.shape,
    )
    if values.shape[0] != document.statements:
        raise ValueError(f"clinical group index has {values.shape[0]} rows, descriptor says {document.statements}")
    return values, document


def group_weights(document: ClinicalGroupIndexDocument) -> np.ndarray:
    """Family-size weights in manifest order, for weighting a mean over clinical groups.

    Weighting by reported statements keeps a few large pedigrees from dominating a mean over
    groups, which is the sensitivity analysis DELIVERABLES.md section 3 requires. Callers select
    the groups they score; this returns the size of every group the descriptor declares.
    """
    return np.array([group.statements for group in document.groups], dtype=np.float64)
