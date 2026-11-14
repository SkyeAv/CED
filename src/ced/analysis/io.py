from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.analysis.schemas import FIGURE_DEPENDENCIES, SCHEMAS, TABLE_PATHS
from ced.config.models import ConfigBase
from ced.kg.audit import validate_checksums

ANALYSIS_SCHEMA_VERSION = 1
DATASET_REPO_ID = "SkyeAv/ced"


class ArtifactDescriptor(ConfigBase):
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(ge=0)
    rows: int | None = Field(default=None, ge=0)
    table: str | None = None


class AnalysisManifest(ConfigBase):
    schema_version: int = ANALYSIS_SCHEMA_VERSION
    analysis_id: str
    created_utc: str
    scope: list[str] = Field(default_factory=lambda: ["A", "B"])
    configuration: dict[str, Any]
    runs: list[dict[str, Any]]
    artifacts: dict[str, ArtifactDescriptor]
    figure_dependencies: dict[str, list[str]] = FIGURE_DEPENDENCIES


def write_table(root: Path, name: str, rows: list[dict[str, Any]] | pa.Table, path: Path | None = None) -> Path:
    """Atomically write one registered Arrow table with portable deterministic metadata."""
    if name not in SCHEMAS:
        raise KeyError(f"unregistered analysis table: {name}")
    schema = SCHEMAS[name]
    table = pa.Table.from_pylist(rows, schema=schema) if isinstance(rows, list) else rows
    if not table.schema.equals(schema):
        try:
            table = table.select(schema.names).cast(schema)
        except (pa.ArrowInvalid, pa.ArrowTypeError) as error:
            raise ValueError(f"{name} does not match its declared parquet schema: {error}") from error
    metadata = dict(table.schema.metadata or {})
    metadata[b"ced:schema_version"] = str(ANALYSIS_SCHEMA_VERSION).encode()
    metadata[b"ced:table"] = name.encode()
    table = table.replace_schema_metadata(metadata)
    destination = path or root / TABLE_PATHS[name]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp-{os.getpid()}")
    pq.write_table(table, temporary, compression="zstd", version="2.6", write_statistics=True)
    temporary.replace(destination)
    return destination


def read_table(root: Path, name: str) -> pa.Table:
    path = root / TABLE_PATHS[name]
    table = pq.read_table(path)
    expected = SCHEMAS[name]
    # Writer metadata is informative; field names/types are the compatibility contract.
    if table.schema.names != expected.names or any(
        not table.schema.field(field.name).equals(field) for field in expected
    ):
        raise ValueError(f"analysis table schema mismatch: {path}")
    return table


def schema_document(analysis_id: str) -> dict[str, Any]:
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "tables": {
            name: {
                "path": TABLE_PATHS.get(name),
                "arrow": [
                    {"name": field.name, "type": str(field.type), "nullable": field.nullable} for field in SCHEMAS[name]
                ],
            }
            for name in sorted(SCHEMAS)
        },
        "hf_dataset": {
            "repo_id": DATASET_REPO_ID,
            "layout": f"analysis/{analysis_id}",
            "configs": hf_configs(analysis_id),
        },
    }


def hf_configs(analysis_id: str) -> list[dict[str, Any]]:
    configs = []
    for name, path in sorted(TABLE_PATHS.items()):
        split = path.split("/", 1)[0]
        configs.append(
            {
                "config_name": f"analysis-{analysis_id}-{name.replace('_', '-')}",
                "data_files": [{"split": split, "path": f"analysis/{analysis_id}/{path}"}],
            }
        )
    configs.extend(
        [
            {
                "config_name": f"analysis-{analysis_id}-scores",
                "data_files": [{"split": "scores", "path": f"analysis/{analysis_id}/runs/*/scores.parquet"}],
            },
            {
                "config_name": f"analysis-{analysis_id}-calibration-scores",
                "data_files": [
                    {"split": "calibration-scores", "path": f"analysis/{analysis_id}/runs/*/calibration-scores.parquet"}
                ],
            },
            {
                "config_name": f"analysis-{analysis_id}-node-embeddings",
                "data_files": [
                    {"split": "embeddings", "path": f"analysis/{analysis_id}/runs/*/node-embeddings.parquet"}
                ],
            },
        ]
    )
    return configs


def write_schema_document(root: Path) -> None:
    atomic_write_json(root / "schemas.json", schema_document(root.name.removesuffix(".partial")))


def artifact_descriptors(root: Path) -> dict[str, ArtifactDescriptor]:
    table_names = {path: name for name, path in TABLE_PATHS.items()}
    artifacts: dict[str, ArtifactDescriptor] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "manifest.json" or ".tmp-" in path.name:
            continue
        relative = str(path.relative_to(root))
        rows = pq.read_metadata(path).num_rows if path.suffix == ".parquet" else None
        artifacts[relative] = ArtifactDescriptor(
            path=relative,
            sha256=sha256_file(path),
            size=path.stat().st_size,
            rows=rows,
            table=table_names.get(relative),
        )
    return artifacts


def finalize_manifest(
    root: Path,
    configuration: dict[str, Any],
    runs: list[dict[str, Any]],
    *,
    created_utc: str | None = None,
) -> AnalysisManifest:
    write_schema_document(root)
    created = created_utc or datetime.now(tz=UTC).isoformat()
    manifest = AnalysisManifest(
        analysis_id=root.name.removesuffix(".partial"),
        created_utc=created,
        configuration=configuration,
        runs=runs,
        artifacts=artifact_descriptors(root),
    )
    atomic_write_json(root / "manifest.json", manifest.model_dump(mode="json"))
    return manifest


def update_manifest_artifacts(root: Path) -> AnalysisManifest:
    path = root / "manifest.json"
    manifest = AnalysisManifest.model_validate(json.loads(path.read_text()))
    manifest.artifacts = artifact_descriptors(root)
    atomic_write_json(path, manifest.model_dump(mode="json"))
    return manifest


def validate_analysis(root: Path, *, tables_only: bool = False) -> AnalysisManifest:
    manifest = AnalysisManifest.model_validate(json.loads((root / "manifest.json").read_text()))
    selected = {
        path: descriptor.sha256
        for path, descriptor in manifest.artifacts.items()
        if not tables_only or descriptor.table is not None or path == "schemas.json"
    }
    validate_checksums(root, selected)
    return manifest
