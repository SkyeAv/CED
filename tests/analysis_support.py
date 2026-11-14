from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import save_file

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.analysis.schemas import INFERENCE_STATS_SCHEMA
from ced.config.models import AnalysisSettings, RuntimeConfig, SplitSettings
from ced.kg.writer import ATTRIBUTE_SCHEMA, NODE_SCHEMA, STATEMENT_SCHEMA
from ced.model.inference import NODE_EMBEDDING_SCHEMA, REQUEST_SCHEMA, RESULT_SCHEMA
from ced.model.prepare import prepare_dataset


def settings() -> AnalysisSettings:
    return AnalysisSettings(
        ced_entity_id="MONDO:CED",
        expected_families=4,
        minimum_model_seeds=2,
        cluster_ks=[2],
        cluster_initializations=2,
        cluster_max_iterations=30,
        bootstrap_resamples=1,
        datamap_neighbors=2,
        top_candidates=2,
        calibration_min_positives=1,
        calibration_min_negatives=1,
        calibration_min_families=1,
        calibration_bins=5,
    )


def canonical_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes: list[dict[str, Any]] = []
    statements: list[dict[str, Any]] = []

    def node(identifier: str, category: str, name: str | None = None) -> None:
        nodes.append(
            {
                "id": identifier,
                "names": [name or identifier],
                "categories": [category],
                "in_taxon": None,
                "provided_by": "infores:test",
                "original_label": name or identifier,
                "attributes_json": "{}",
                "sources_json": "[]",
                "source_id": "ced",
            }
        )

    def statement(
        identifier: str,
        subject: str,
        predicate: str,
        object_id: str,
        *,
        attributes: dict[str, Any] | None = None,
        qualifiers: dict[str, Any] | None = None,
        source: str = "ced",
    ) -> None:
        statements.append(
            {
                "id": identifier,
                "subject": subject,
                "predicate": predicate,
                "object": object_id,
                "qualifiers_json": json.dumps(qualifiers or {}, sort_keys=True),
                "publications": ["PMID:2564495"] if source == "ced" else [],
                "evidence_count": 1,
                "relation_role": "actual",
                "sources_json": "[]",
                "attributes_json": json.dumps(attributes or {}, sort_keys=True),
                "source_id": source,
                "taxon": None,
            }
        )

    for number in range(1, 5):
        node(f"CED:Family_{number}", "biolink:PopulationOfIndividualOrganisms")
    node("MONDO:CED", "biolink:Disease", "Camurati-Engelmann disease")
    node("HP:P0", "biolink:PhenotypicFeature", "Bone pain")
    node("HP:P1", "biolink:PhenotypicFeature", "Fatigue")
    node("MONDO:OTHER", "biolink:Disease", "Other indication")
    for number in range(1, 5):
        node(f"CED:Variant_{number}", "biolink:NucleotideSequenceVariant")
        statement(
            f"mutation-{number}",
            f"CED:Family_{number}",
            "ced:has_mutation",
            f"CED:Variant_{number}",
            attributes={"study_size": number * 4, "ced_source_config": "./src/ced/graphs/tables/families/test.yaml"},
        )
    fractions = {1: 0.0, 2: 0.25, 3: 0.5, 4: 1.0}
    for number, fraction in fractions.items():
        statement(
            f"phenotype-p0-{number}",
            f"CED:Family_{number}",
            "biolink:has_phenotype",
            "HP:P0",
            attributes={
                "study_size": number * 4,
                "number_of_cases": round(number * 4 * fraction),
                "effect_size": fraction,
                "effect_type": "odds_ratio",
                "ced_source_config": "./src/ced/graphs/tables/families/test.yaml",
            },
        )
    for number in (1, 2):
        statement(
            f"phenotype-p1-{number}",
            f"CED:Family_{number}",
            "biolink:has_phenotype",
            "HP:P1",
            attributes={
                "study_size": number * 4,
                "effect_size": 0.5,
                "effect_type": "odds_ratio",
                "ced_source_config": "./src/ced/graphs/tables/families/test.yaml",
            },
        )
    for number in range(5):
        node(f"CHEBI:D{number}", "biolink:SmallMolecule", f"Drug {number}")
    for number in range(3):
        node(f"CED:Surgery_{number}", "biolink:Procedure", f"Procedure {number}")
    statement("treatment-global", "CHEBI:D0", "biolink:applied_to_treat", "MONDO:CED")
    statement(
        "treatment-family-1",
        "CHEBI:D1",
        "biolink:applied_to_treat",
        "MONDO:CED",
        qualifiers={"biolink:population_context_qualifier": "CED:Family_1"},
        attributes={"study_size": 4, "ced_source_config": "./src/ced/graphs/tables/families/test.yaml"},
    )
    statement(
        "treatment-family-2",
        "CHEBI:D2",
        "biolink:applied_to_treat",
        "MONDO:CED",
        qualifiers={"biolink:population_context_qualifier": "CED:Family_2"},
    )
    statement(
        "treatment-family-3",
        "CHEBI:D3",
        "biolink:treats",
        "MONDO:CED",
        qualifiers={"biolink:population_context_qualifier": "CED:Family_3"},
    )
    statement(
        "treatment-family-4",
        "CHEBI:D4",
        "biolink:treats",
        "MONDO:CED",
        qualifiers={"biolink:population_context_qualifier": "CED:Family_4"},
    )
    statement(
        "procedure-family-1",
        "CED:Surgery_0",
        "biolink:applied_to_treat",
        "MONDO:CED",
        qualifiers={"biolink:population_context_qualifier": "CED:Family_1"},
    )
    statement(
        "approval-d2",
        "CHEBI:D2",
        "biolink:approved_for",
        "MONDO:OTHER",
        attributes={"jurisdiction": "FDA"},
        source="drug-approvals",
    )
    statement("contra-d3", "CHEBI:D3", "biolink:contraindicated_in", "MONDO:CED")
    return nodes, statements


def write_snapshot(root: Path) -> None:
    nodes, statements = canonical_records()
    for table, records, schema in (
        ("nodes", nodes, NODE_SCHEMA),
        ("statements", statements, STATEMENT_SCHEMA),
        ("attributes", [], ATTRIBUTE_SCHEMA),
    ):
        destination = root / table / "part-00000.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(records, schema=schema), destination)
    counts = {
        "nodes": len(nodes),
        "statements": len(statements),
        "attributes": 0,
        "node_identities": 0,
        "predicates": 0,
        "ontology_terms": 0,
        "conflicts": 0,
    }
    checksums = {str(path.relative_to(root)): sha256_file(path) for path in sorted(root.rglob("*.parquet"))}
    atomic_write_json(root / "checksums.json", checksums)
    atomic_write_json(
        root / "manifest.json",
        {
            "schema_version": 1,
            "snapshot_hash": "analysis-snapshot",
            "created_utc": "2026-01-01T00:00:00+00:00",
            "code_version": "0.1.0",
            "sources": [
                {
                    "source_id": "ced",
                    "revision": "test",
                    "license_name": "CC0",
                    "provided_by": "infores:test",
                    "artifacts": {},
                }
            ],
            "counts": counts,
            "parameters": {},
        },
    )


def prepared_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[RuntimeConfig, Path]:
    runtime = RuntimeConfig(
        remote_project=tmp_path,
        artifact_root=tmp_path / "artifacts",
        cpu_workers=4,
        memory_limit="4GB",
        disk_reserve_gb=0,
        split=SplitSettings(seed=17, train=0.5, validation=0.25, test=0.25, negatives=2),
        analysis=settings(),
    )
    monkeypatch.setattr("ced.model.prepare.require_cpu_worker", lambda runtime: None)
    snapshot = runtime.artifact_path("snapshots", "analysis-snapshot")
    write_snapshot(snapshot)
    dataset = prepare_dataset(runtime, "analysis-snapshot")
    # Force a small held-out evaluation fixture without changing production split code.
    topology_path = dataset / "topology.parquet"
    topology = pq.read_table(topology_path).to_pylist()
    split_by_id = {
        "treatment-global": 0,
        "treatment-family-1": 1,
        "treatment-family-2": 2,
        "treatment-family-3": 1,
        "treatment-family-4": 2,
        "procedure-family-1": 0,
    }
    for row in topology:
        if row["statement_id"] in split_by_id:
            row["split"] = split_by_id[row["statement_id"]]
    pq.write_table(pa.Table.from_pylist(topology, schema=pq.read_schema(topology_path)), topology_path)
    document = json.loads((dataset / "manifest.json").read_text())
    document["checksums"]["topology.parquet"] = sha256_file(topology_path)
    atomic_write_json(dataset / "manifest.json", document)
    return runtime, dataset


def make_run(runtime: RuntimeConfig, dataset: Path, run_id: str, *, view: str = "full") -> Path:
    run = runtime.artifact_path("runs", run_id)
    run.mkdir(parents=True)
    atomic_write_json(
        run / "run-config.json",
        {
            "run_id": run_id,
            "mode": "train",
            "dataset": dataset.name,
            "modal": {"gpu": "L40S", "timeout_seconds": 1},
        },
    )
    (run / "checkpoint.pt").write_bytes(f"checkpoint:{run_id}".encode())
    return run


def score_requests(requests: pa.Table, run_id: str) -> pa.Table:
    rows = []
    offset = sum(run_id.encode()) % 7 * 0.001
    for row in requests.to_pylist():
        context = row["context_index"]
        base = float(row["subject_index"]) + 0.5 * float(row["relation_id"])
        raw = base + (float(context + 1) * 0.01 * float(row["subject_index"]) if context >= 0 else 0.0) + offset
        rows.append(
            {
                "run_id": run_id,
                **{name: row[name] for name in REQUEST_SCHEMA.names},
                "raw_score": raw,
                "global_raw_score": base + offset,
                "training_raw_score": raw - 0.25,
                "context_delta": raw - base - offset,
            }
        )
    return pa.Table.from_pylist(rows, schema=RESULT_SCHEMA)


def fake_inference(
    runtime: RuntimeConfig, run_id: str, analysis_root: Path, *, score: bool = True, **kwargs: Any
) -> Path:
    dataset = runtime.artifact_path(
        "datasets", json.loads((runtime.artifact_path("runs", run_id) / "run-config.json").read_text())["dataset"]
    )
    entities = pq.read_table(dataset / "entities.parquet", columns=["id", "idx"])
    output = analysis_root / "runs" / run_id
    output.mkdir(parents=True, exist_ok=True)
    request_name = "scoring-requests.parquet" if score else "empty-requests.parquet"
    calibration_name = "calibration-requests.parquet" if score else "empty-calibration-requests.parquet"
    requests = pq.read_table(analysis_root / f"inputs/{request_name}")
    calibration = pq.read_table(analysis_root / f"inputs/{calibration_name}")
    scores = score_requests(requests, run_id)
    calibration_scores = score_requests(calibration, run_id)
    pq.write_table(scores, output / "scores.parquet")
    pq.write_table(calibration_scores, output / "calibration-scores.parquet")
    embeddings = []
    matrices = {}
    for scope in ("all", "train"):
        vectors = []
        for row in entities.to_pylist():
            index = row["idx"]
            vector = [
                float(index),
                math.sin(index),
                math.cos(index),
                float(index % 3) + (0.01 if scope == "train" else 0.0),
            ]
            vectors.append(vector)
            embeddings.append(
                {
                    "run_id": run_id,
                    "entity_id": row["id"],
                    "entity_index": index,
                    "message_scope": scope,
                    "dimension": 4,
                    "z_node": vector,
                }
            )
        matrices[f"z_node_{scope}"] = torch.tensor(vectors, dtype=torch.float32)
    pq.write_table(pa.Table.from_pylist(embeddings, schema=NODE_EMBEDDING_SCHEMA), output / "node-embeddings.parquet")
    save_file(matrices, str(output / "z_node.safetensors"))
    stats = {
        "schema_version": 1,
        "mode": "inference",
        "run_id": run_id,
        "dataset_id": dataset.name,
        "snapshot_id": "analysis-snapshot",
        "checkpoint_sha256": sha256_file(runtime.artifact_path("runs", run_id, "checkpoint.pt")),
        "checkpoint_config_hash": "0" * 64,
        "request_sha256": sha256_file(analysis_root / f"inputs/{request_name}"),
        "calibration_request_sha256": sha256_file(analysis_root / f"inputs/{calibration_name}"),
        "device": "cpu",
        "torch_version": torch.__version__,
        "python_version": "3.13",
        "entities": entities.num_rows,
        "statements": 1,
        "dimension": 4,
        "score_rows": scores.num_rows,
        "calibration_rows": calibration_scores.num_rows,
        "batch_size": 100,
        "encode_seconds": 0.1,
        "score_seconds": 0.2,
        "remote_wall_seconds": 0.3,
        "local_wall_seconds": 0.4,
        "local_download_seconds": 0.1,
        "downloaded_bytes": 100,
        "cuda_peak_bytes": 0,
    }
    atomic_write_json(output / "inference-stats.json", stats)
    return output


__all__ = [
    "INFERENCE_STATS_SCHEMA",
    "REQUEST_SCHEMA",
    "RESULT_SCHEMA",
    "canonical_records",
    "fake_inference",
    "make_run",
    "prepared_dataset",
    "score_requests",
    "settings",
    "write_snapshot",
]
