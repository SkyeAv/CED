"""Checksum-bound external entity representations for small clinical CV pilots."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pyarrow as pa
from safetensors.numpy import load_file

from ced.acquisition.base import sha256_file
from ced.config.models import duckdb_threads


@dataclass(frozen=True)
class RepresentationVectors:
    name: str
    sha256: str
    source_dimension: int
    dimension: int
    values: Mapping[str, np.ndarray]
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_dimension < 1 or self.dimension < 1 or not self.values:
            raise ValueError("representation dimensions and values must be nonempty")
        for identifier, vector in self.values.items():
            if not identifier or vector.shape != (self.dimension,) or not bool(np.isfinite(vector).all()):
                raise ValueError(f"invalid representation vector for {identifier}")

    def require(self, identifiers: Sequence[str]) -> np.ndarray:
        missing = sorted(set(identifiers) - set(self.values))
        if missing:
            raise ValueError(f"{self.name} representation is missing {len(missing)} entities: {missing[:3]}")
        return np.stack([self.values[identifier] for identifier in identifiers]).astype(np.float32, copy=False)


@dataclass(frozen=True)
class ClinicalRepresentations:
    background: RepresentationVectors | None = None
    text: RepresentationVectors | None = None

    @property
    def sha256(self) -> dict[str, str]:
        return {
            name: values.sha256
            for name, values in (("background", self.background), ("text", self.text))
            if values is not None
        }

    @property
    def metadata(self) -> dict[str, dict[str, str]]:
        return {
            name: dict(values.metadata)
            for name, values in (("background", self.background), ("text", self.text))
            if values is not None
        }


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not bool(np.isfinite(norms).all()) or bool((norms <= 0).any()):
        raise ValueError("representation vectors must be finite and nonzero")
    return (vectors / norms).astype(np.float32, copy=False)


def project_representation(vectors: np.ndarray, width: int, seed: int) -> np.ndarray:
    """Normalize and apply a fixed Johnson-Lindenstrauss pilot projection, never fitted on labels."""
    if vectors.ndim != 2 or vectors.shape[0] < 1 or vectors.shape[1] < 1 or width < 1:
        raise ValueError("representation projection expects a nonempty matrix and positive width")
    if not bool(np.isfinite(vectors).all()):
        raise ValueError("representation projection inputs must be finite")
    normalized = _normalize(vectors.astype(np.float32, copy=False))
    if vectors.shape[1] == width:
        return normalized
    generator = np.random.default_rng(seed)
    # Achlioptas projection: sparse, deterministic, and independent of every clinical target.
    projection = generator.choice(
        np.asarray([-1.0, 0.0, 1.0], dtype=np.float32),
        size=(vectors.shape[1], width),
        p=(1 / 6, 2 / 3, 1 / 6),
    )
    projection *= np.float32(np.sqrt(3.0 / width))
    return _normalize(normalized @ projection)


def _selected_vectors(
    name: str,
    identifiers: Sequence[str],
    rows: Mapping[str, np.ndarray],
    *,
    width: int,
    seed: int,
    source_dimension: int,
    sha256: str,
    metadata: Mapping[str, str],
    missing_policy: Literal["error", "zero"] = "error",
) -> RepresentationVectors:
    if len(set(identifiers)) != len(identifiers) or not identifiers:
        raise ValueError("requested representation identifiers must be nonempty and unique")
    if missing_policy not in {"error", "zero"}:
        raise ValueError("representation missing policy must be error or zero")
    missing = sorted(set(identifiers) - set(rows))
    if missing and missing_policy == "error":
        raise ValueError(f"{name} representation is missing {len(missing)} requested entities: {missing[:3]}")
    if missing:
        metadata = dict(metadata) | {
            "missing_policy": "zero",
            "missing_count": str(len(missing)),
            "missing_sha256": hashlib.sha256("\n".join(missing).encode()).hexdigest(),
        }
    present = [identifier for identifier in identifiers if identifier in rows]
    matrix = (
        np.stack([rows[identifier] for identifier in present]).astype(np.float32, copy=False)
        if present
        else np.empty((0, source_dimension), dtype=np.float32)
    )
    projected = project_representation(matrix, width, seed) if present else np.empty((0, width), dtype=np.float32)
    projected_rows = dict(zip(present, projected, strict=True))
    return RepresentationVectors(
        name,
        sha256,
        source_dimension,
        width,
        {
            identifier: (
                projected_rows[identifier] if identifier in projected_rows else np.zeros(width, dtype=np.float32)
            )
            for identifier in identifiers
        },
        metadata,
    )


def load_text_representation(
    index_path: Path,
    identifiers: Sequence[str],
    *,
    width: int = 32,
    seed: int = 20261120,
    missing_policy: Literal["error", "zero"] = "error",
) -> RepresentationVectors:
    """Load the candidate-only pinned text store with an explicit missing-node policy."""
    document = json.loads(index_path.read_text(encoding="utf-8"))
    if document.get("protocol") != "clinical_candidate_text_representation_v1":
        raise ValueError("unsupported clinical text representation protocol")
    vectors_path = index_path.parent / str(document["vectors_path"])
    if sha256_file(vectors_path) != document["vectors_sha256"]:
        raise ValueError("clinical text representation tensor checksum does not match")
    entries = document["entries"]
    rows_expected = list(range(len(entries)))
    if [int(entry["row"]) for entry in entries] != rows_expected or document["rows"] != len(entries):
        raise ValueError("clinical text representation rows are not contiguous")
    matrix = load_file(str(vectors_path))["vectors"]
    dimension = int(document["dimension"])
    if matrix.shape != (len(entries), dimension):
        raise ValueError("clinical text representation tensor shape does not match its index")
    rows = {str(entry["entity_id"]): matrix[int(entry["row"])] for entry in entries}
    if len(rows) != len(entries):
        raise ValueError("clinical text representation entity identifiers are duplicated")
    return _selected_vectors(
        "text",
        identifiers,
        rows,
        width=width,
        seed=seed,
        source_dimension=dimension,
        sha256=sha256_file(index_path),
        metadata={
            "scope": "snapshot_node_names_and_categories",
            "model": str(document["model"]),
            "revision": str(document["revision"]),
        },
        missing_policy=missing_policy,
    )


def load_background_representation(
    parquet_path: Path,
    identifiers: Sequence[str],
    *,
    scope: str = "all",
    width: int = 32,
    seed: int = 20261120,
    missing_policy: Literal["error", "zero"] = "error",
) -> RepresentationVectors:
    """Select required rows and rehash the artifact to detect same-path replacement on every load."""
    if scope not in {"all", "train"}:
        raise ValueError("background representation scope must be all or train")
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("requested background identifiers must be nonempty and unique")
    if missing_policy not in {"error", "zero"}:
        raise ValueError("background missing policy must be error or zero")
    connection = duckdb.connect(config={"threads": str(duckdb_threads())})
    try:
        connection.register("requested_entities", pa.table({"entity_id": pa.array(identifiers, pa.string())}))
        table = connection.execute(
            """SELECT n.entity_id,n.z_node,n.dimension FROM read_parquet(?) n
               JOIN requested_entities r USING (entity_id)
               WHERE n.message_scope=? ORDER BY n.entity_id""",
            [str(parquet_path), scope],
        ).to_arrow_table()
        if table.num_rows == 0 and missing_policy == "zero":
            dimension_rows = connection.execute(
                "SELECT DISTINCT dimension FROM read_parquet(?) WHERE message_scope=?", [str(parquet_path), scope]
            ).fetchall()
            if not dimension_rows:
                raise ValueError(f"background representation scope has no rows: {scope}")
            dimensions = {int(row[0]) for row in dimension_rows}
        else:
            dimensions = {int(value) for value in table["dimension"].to_pylist()}
    finally:
        connection.close()
    if table.num_rows != len(identifiers) and missing_policy == "error":
        raise ValueError(f"background representation returned {table.num_rows} of {len(identifiers)} entities")
    if table.num_rows > len(identifiers):
        raise ValueError("background representation contains duplicate requested entities")
    if len(dimensions) != 1:
        raise ValueError("background representation dimensions are inconsistent")
    dimension = dimensions.pop()
    rows = {
        str(identifier): np.asarray(vector, dtype=np.float32)
        for identifier, vector in zip(table["entity_id"].to_pylist(), table["z_node"].to_pylist(), strict=True)
    }
    return _selected_vectors(
        "background",
        identifiers,
        rows,
        width=width,
        seed=seed,
        source_dimension=dimension,
        sha256=sha256_file(parquet_path),
        metadata={"scope": scope, "source": "us016_background_z_node", "missing_policy": missing_policy},
        missing_policy=missing_policy,
    )


__all__ = [
    "ClinicalRepresentations",
    "RepresentationVectors",
    "load_background_representation",
    "load_text_representation",
    "project_representation",
]
