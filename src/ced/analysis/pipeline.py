from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.analysis.calibration import apply_ranking_calibration, calibrate
from ced.analysis.clustering import EmbeddingView, cluster_views, umap_coordinates
from ced.analysis.families import FamilyInputs, load_family_inputs
from ced.analysis.io import finalize_manifest, read_table, validate_analysis, write_table
from ced.analysis.scorecards import personalization_metrics, scorecard_rows, write_scorecards
from ced.analysis.treatments import (
    TreatmentInputs,
    aggregate_rankings,
    build_treatment_inputs,
    candidate_request_batches,
    write_rankings,
)
from ced.config.models import AnalysisSettings, RuntimeConfig
from ced.model.inference import REQUEST_SCHEMA, write_empty_requests, write_request_batches
from ced.model.schemas import DatasetManifest


@dataclass(frozen=True)
class RunBinding:
    run_id: str
    role: str
    root: Path
    dataset_root: Path
    document: dict[str, Any]
    checkpoint_sha256: str


def _binding(runtime: RuntimeConfig, run_id: str, role: str) -> RunBinding:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("run ID must be 1-128 safe alphanumeric, dot, underscore, or hyphen characters")
    root = runtime.artifact_path("runs", run_id)
    run_config = json.loads((root / "run-config.json").read_text())
    if run_config.get("mode") != "train" or run_config.get("run_id") != run_id:
        raise ValueError(f"invalid training run identity: {run_id}")
    dataset_root = runtime.artifact_path("datasets", run_config["dataset"])
    document = json.loads((dataset_root / "manifest.json").read_text())
    manifest = DatasetManifest.model_validate(document)
    expected_view = "full" if role == "full" else "treatment_free"
    if manifest.view != expected_view:
        raise ValueError(f"{run_id} requires a {expected_view} prepared dataset")
    if role == "full":
        dense = document.get("features", {}).get("dense")
        if dense is None or dense.get("provider") == "random":
            raise ValueError("paper analysis forbids missing or random-only dense semantic features")
        if (
            runtime.analysis.require_semantic_features
            and document.get("semantic") is None
            and document.get("statement_attributes") is None
        ):
            raise ValueError("paper analysis requires semantic or statement-attribute feature coverage")
    if manifest.unresolved_family_contexts:
        raise ValueError(f"{run_id} has unresolved family qualifiers")
    checkpoint = root / "checkpoint.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"run checkpoint is missing: {checkpoint}")
    return RunBinding(run_id, role, root, dataset_root, document, sha256_file(checkpoint))


def _bindings(runtime: RuntimeConfig, runs: list[str], treatment_free_runs: list[str]) -> list[RunBinding]:
    if len(runs) < runtime.analysis.minimum_model_seeds:
        raise ValueError(f"deliverable A requires at least {runtime.analysis.minimum_model_seeds} full-model seeds")
    if treatment_free_runs and len(treatment_free_runs) < runtime.analysis.minimum_model_seeds:
        raise ValueError("treatment-free comparison requires the same minimum number of model seeds")
    bindings = [_binding(runtime, run, "full") for run in sorted(runs)] + [
        _binding(runtime, run, "treatment_free") for run in sorted(treatment_free_runs)
    ]
    if len({binding.run_id for binding in bindings}) != len(bindings):
        raise ValueError("run IDs must be unique")
    for role in ("full", "treatment_free"):
        selected = [binding for binding in bindings if binding.role == role]
        if selected and len({binding.checkpoint_sha256 for binding in selected}) != len(selected):
            raise ValueError(f"{role} model seeds must reference distinct checkpoints")
        if selected and len({binding.document["dataset_id"] for binding in selected}) != 1:
            raise ValueError(f"{role} model seeds must share one immutable prepared dataset")
    full = [binding for binding in bindings if binding.role == "full"]
    snapshots = {binding.document["snapshot_id"] for binding in bindings}
    if not full or len(snapshots) != 1:
        raise ValueError("full and treatment-free runs must derive from one canonical snapshot")
    return bindings


def _configuration(settings: AnalysisSettings, bindings: list[RunBinding]) -> dict[str, Any]:
    return {
        "scope": ["A", "B"],
        "settings": settings.model_dump(mode="json"),
        "runs": [
            {
                "run_id": binding.run_id,
                "role": binding.role,
                "dataset_id": binding.document["dataset_id"],
                "snapshot_id": binding.document["snapshot_id"],
                "checkpoint_sha256": binding.checkpoint_sha256,
            }
            for binding in bindings
        ],
        "cluster_selection": "0.5*mean_ARI + 0.3*scaled_silhouette + 0.2*parsimony; full_graph,n only",
        "proportion_uncertainty": "Wilson interval; family members are correlated and are not independent Bernoulli draws",
        "gpu_clustering": "not used: 24-family weighted fits are CPU-bound by launch overhead; cuML KMeans supports weights but is not beneficial",
    }


def _analysis_id(configuration: dict[str, Any]) -> str:
    digest = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:20]
    return f"ab-{digest}"


def _validate_analysis_id(analysis_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", analysis_id):
        raise ValueError("analysis ID must be 1-128 safe alphanumeric, dot, underscore, or hyphen characters")


def _load_treatment_inputs(runtime: RuntimeConfig, binding: RunBinding, settings: AnalysisSettings) -> TreatmentInputs:
    snapshot = runtime.artifact_path("snapshots", binding.document["snapshot_id"])
    entities = pq.read_table(binding.dataset_root / "entities.parquet")
    relations = pq.read_table(binding.dataset_root / "relations.parquet")
    topology = pq.read_table(binding.dataset_root / "topology.parquet", columns=["statement_id", "group_id", "split"])
    drug = ", ".join(f"'{value}'" for value in settings.drug_categories)
    procedures = ", ".join(f"'{value}'" for value in settings.procedure_categories)
    approvals = ", ".join(f"'{value}'" for value in settings.approval_predicates)
    treatments = ", ".join(f"'{value}'" for value in ("biolink:applied_to_treat", "biolink:treats"))
    ced = settings.ced_entity_id.replace("'", "''")
    connection = duckdb.connect()
    try:
        statements = connection.execute(
            f"""WITH candidate_nodes AS (
                SELECT id FROM read_parquet('{binding.dataset_root}/entities.parquet')
                WHERE list_has_any(categories, [{drug}]) OR list_has_any(categories, [{procedures}]))
            SELECT s.* FROM read_parquet('{snapshot}/statements/*.parquet') s
            WHERE (s.object = '{ced}' AND s.predicate IN ({treatments}))
               OR (s.subject IN (SELECT id FROM candidate_nodes)
                   AND (s.predicate IN ({approvals}) OR s.predicate ILIKE '%contraindicated_in'))"""
        ).fetch_arrow_table()
    finally:
        connection.close()
    return build_treatment_inputs(
        statements,
        entities,
        relations,
        topology,
        settings,
        negative_count=runtime.split.negatives,
        split_seed=runtime.split.seed,
    )


def _write_inputs(root: Path, family: FamilyInputs, treatment: TreatmentInputs) -> None:
    write_table(root, "family_profiles", family.profiles)
    write_table(root, "family_features", family.features)
    write_table(root, "candidates", treatment.candidates)
    write_table(root, "observed_associations", treatment.observed)
    write_table(root, "exclusions", treatment.exclusions)
    write_request_batches(root / "inputs/scoring-requests.parquet", candidate_request_batches(treatment.request_plan))
    write_table(
        root,
        "scoring_requests",
        pa.Table.from_pylist(treatment.calibration_requests, schema=REQUEST_SCHEMA),
        root / "inputs/calibration-requests.parquet",
    )
    write_empty_requests(root / "inputs/empty-requests.parquet", "candidate")
    write_empty_requests(root / "inputs/empty-calibration-requests.parquet", "calibration")


def _available_embeddings(run_root: Path, entity_ids: list[str], scope: str = "all") -> dict[str, list[float]]:
    connection = duckdb.connect()
    try:
        connection.register("requested_ids", pa.Table.from_pylist([{"entity_id": value} for value in entity_ids]))
        rows = (
            connection.execute(
                """SELECT e.entity_id, e.z_node FROM requested_ids r
            JOIN read_parquet(?) e ON r.entity_id = e.entity_id AND e.message_scope = ?""",
                [str(run_root / "node-embeddings.parquet"), scope],
            )
            .fetch_arrow_table()
            .to_pylist()
        )
    finally:
        connection.close()
    return {row["entity_id"]: row["z_node"] for row in rows}


def _embedding_matrix(run_root: Path, entity_ids: list[str], scope: str = "all") -> np.ndarray:
    rows = _available_embeddings(run_root, entity_ids, scope)
    if set(rows) != set(entity_ids) or len(rows) != len(entity_ids):
        raise ValueError("node embedding export is missing requested entities or has stale IDs")
    matrix = np.array([rows[entity_id] for entity_id in entity_ids], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < 1 or not np.isfinite(matrix).all():
        raise ValueError("invalid exported z_node matrix")
    return matrix


def _embedding_views(root: Path, bindings: list[RunBinding], family: FamilyInputs) -> list[EmbeddingView]:
    views = [
        EmbeddingView("raw_clinical", "raw", family.matrix),
        EmbeddingView("raw_clinical_no_genotype", "raw", family.matrix_without_genotype),
    ]
    for binding in bindings:
        matrix = _embedding_matrix(root / "runs" / binding.run_id, family.family_ids)
        views.append(
            EmbeddingView("full_graph" if binding.role == "full" else "treatment_free", binding.run_id, matrix)
        )
    return views


def _datamap(
    root: Path,
    bindings: list[RunBinding],
    family: FamilyInputs,
    treatment: TreatmentInputs,
    assignments: list[dict[str, Any]],
    selected_run: str,
    settings: AnalysisSettings,
) -> None:
    # Selected k is recovered from the marked frequency table, never from a figure-only choice.
    frequencies = read_table(root, "family_assignment_frequency").to_pylist()
    selected_k = frequencies[0]["k"] if frequencies else None
    primary = {
        row["family_id"]: row["cluster_id"]
        for row in assignments
        if row["view"] == "full_graph"
        and row["weighting"] == settings.primary_weighting
        and row["k"] == selected_k
        and row["run_id"] == selected_run
        and row["resample_kind"] == "primary"
    }
    feature_names = {row["feature_id"]: row["feature_name"] for row in family.features}
    neighbor_ids = sorted(
        {row["feature_id"] for row in family.features}
        | {row["subject"] for row in treatment.observed}
        | {settings.ced_entity_id}
    )
    entity_metadata = {
        row["entity_id"]: row
        for row in [{"entity_id": family_id, "entity_name": family_id} for family_id in family.family_ids]
    }
    for entity_id in neighbor_ids:
        entity_metadata[entity_id] = {
            "entity_id": entity_id,
            "entity_name": feature_names.get(entity_id, entity_id),
        }
    all_ids = family.family_ids + [value for value in neighbor_ids if value not in set(family.family_ids)]
    # Missing neighbors were pruned from the prepared graph and are deliberately
    # excluded by the recorded selection rule rather than assigned fabricated coordinates.
    embeddings = _available_embeddings(root / "runs" / selected_run, all_ids)
    available = [entity_id for entity_id in all_ids if entity_id in embeddings]
    matrices = [np.array(embeddings[entity_id], dtype=np.float64) for entity_id in available]
    metadata = [
        {
            **entity_metadata[entity_id],
            "entity_kind": "family" if entity_id in primary else "CED_neighborhood",
            "selection_rule": "family_or_direct_CED_statement_neighbor_present_in_prepared_graph",
        }
        for entity_id in available
    ]
    coordinates = umap_coordinates(
        np.stack(matrices),
        metadata,
        view="full_graph",
        run_id=selected_run,
        seed=settings.seed,
        neighbors=settings.datamap_neighbors,
        cluster_ids=primary,
    )
    for view, matrix in (
        ("raw_clinical", family.matrix),
        ("raw_clinical_no_genotype", family.matrix_without_genotype),
    ):
        coordinates.extend(
            umap_coordinates(
                matrix,
                [
                    {
                        "entity_id": family_id,
                        "entity_name": family_id,
                        "entity_kind": "family",
                        "selection_rule": "all_type1_families_raw_clinical_view",
                    }
                    for family_id in family.family_ids
                ],
                view=view,
                run_id="raw",
                seed=settings.seed,
                neighbors=settings.datamap_neighbors,
            )
        )
    write_table(root, "datamap_coordinates", coordinates)


def _stats_rows(root: Path, bindings: list[RunBinding]) -> list[dict[str, Any]]:
    rows = []
    fields = (
        "dataset_id",
        "checkpoint_sha256",
        "checkpoint_config_hash",
        "device",
        "entities",
        "statements",
        "dimension",
        "score_rows",
        "calibration_rows",
        "encode_seconds",
        "score_seconds",
        "remote_wall_seconds",
        "local_wall_seconds",
        "downloaded_bytes",
        "cuda_peak_bytes",
    )
    for binding in bindings:
        stats = json.loads((root / "runs" / binding.run_id / "inference-stats.json").read_text())
        rows.append({"run_id": binding.run_id, **{field: stats[field] for field in fields}})
    return rows


def analyze(
    runtime: RuntimeConfig,
    runs: list[str],
    *,
    treatment_free_runs: list[str] | None = None,
    analysis_id: str | None = None,
    assume_yes: bool = False,
) -> Path:
    """Build immutable A/B artifacts, reusing completed analysis and per-seed inference."""
    from ced.analysis.figures import generate_figures
    from ced.preflight import require_cpu_worker

    require_cpu_worker(runtime)
    treatment_free_runs = treatment_free_runs or []
    bindings = _bindings(runtime, runs, treatment_free_runs)
    configuration = _configuration(runtime.analysis, bindings)
    selected_id = analysis_id or _analysis_id(configuration)
    _validate_analysis_id(selected_id)
    final = runtime.artifact_path("reports", selected_id)
    if final.is_dir():
        validate_analysis(final)
        return final
    root = final.with_name(f"{final.name}.partial")
    root.mkdir(parents=True, exist_ok=True)
    spill = root.parent / f"{root.name}.spill"
    if spill.exists():
        shutil.rmtree(spill)
    recorded = root / "analysis-configuration.json"
    if recorded.exists() and json.loads(recorded.read_text()) != configuration:
        raise ValueError("partial analysis configuration differs; choose a new analysis ID")
    atomic_write_json(recorded, configuration)
    primary = next(binding for binding in bindings if binding.role == "full")
    family = load_family_inputs(
        runtime,
        primary.dataset_root,
        runtime.analysis,
        model_counts=(len(runs), len(treatment_free_runs)),
    )
    treatment = _load_treatment_inputs(runtime, primary, runtime.analysis)
    _write_inputs(root, family, treatment)
    for binding in bindings:
        if runtime.analysis.inference_backend == "local":
            from ced.local_inference import inference_local

            inference_local(
                runtime,
                binding.run_id,
                root,
                batch_size=runtime.analysis.score_batch_size,
                score=binding.role == "full",
                text_store=runtime.analysis.inference_text_store,
            )
        else:
            from ced.modal_app import inference_remote

            inference_remote(
                runtime,
                binding.run_id,
                root,
                assume_yes=assume_yes,
                batch_size=runtime.analysis.score_batch_size,
                score=binding.role == "full",
                text_store=runtime.analysis.inference_text_store,
            )
    outputs = cluster_views(
        _embedding_views(root, bindings, family),
        np.array([row["n_family"] for row in family.profiles]),
        runtime.analysis,
    )
    write_table(root, "cluster_assignments", outputs.assignments)
    write_table(root, "cluster_stability", outputs.stability)
    write_table(root, "co_assignment", outputs.co_assignment)
    write_table(root, "family_assignment_frequency", outputs.frequencies)
    selected_families = {
        row["family_id"]: ("representative" if row["representative"] else "boundary")
        for row in outputs.frequencies
        if row["representative"] or row["boundary"]
    }
    write_table(
        root,
        "family_evidence",
        [
            {**row, "role": selected_families[row["family_id"]]}
            for row in family.evidence
            if row["family_id"] in selected_families
        ],
    )
    _datamap(root, bindings, family, treatment, outputs.assignments, primary.run_id, runtime.analysis)
    scores = {
        binding.run_id: root / "runs" / binding.run_id / "scores.parquet"
        for binding in bindings
        if binding.role == "full"
    }
    calibration_scores = {
        binding.run_id: pq.read_table(root / "runs" / binding.run_id / "calibration-scores.parquet")
        for binding in bindings
        if binding.role == "full"
    }
    calibrated = calibrate(calibration_scores, runtime.analysis)
    rankings = apply_ranking_calibration(
        aggregate_rankings(
            scores,
            treatment.candidates,
            treatment.observed,
            treatment.exclusions,
            runtime.analysis,
            memory_limit=runtime.memory_limit,
            threads=runtime.cpu_workers,
            temp_directory=spill,
        ),
        calibrated.fits,
    )
    write_rankings(root, rankings)
    write_table(root, "calibration_predictions", calibrated.predictions)
    write_table(root, "calibration_metrics", calibrated.metrics)
    write_table(root, "calibration_bins", calibrated.bins)
    write_table(
        root,
        "personalization_metrics",
        personalization_metrics(
            rankings.global_rankings,
            rankings.family_rankings,
            model_seeds=len(runs),
            top_k=runtime.analysis.top_candidates,
        ),
    )
    write_scorecards(
        root,
        scorecard_rows(rankings.family_rankings, top_k=runtime.analysis.top_candidates),
        family.family_ids,
    )
    write_table(root, "inference_stats", _stats_rows(root, bindings))
    del rankings
    generate_figures(root)
    run_metadata = [dict(row) for row in configuration["runs"]]
    finalize_manifest(root, configuration, run_metadata)
    root.rename(final)
    validate_analysis(final, tables_only=True)
    return final


def regenerate_figures(runtime: RuntimeConfig, analysis_id: str) -> Path:
    """Regenerate PNG/PDF figures from parquet only; never load checkpoints or rerun analysis."""
    from ced.analysis.figures import generate_figures
    from ced.analysis.io import update_manifest_artifacts
    from ced.preflight import require_cpu_worker

    require_cpu_worker(runtime)
    _validate_analysis_id(analysis_id)
    root = runtime.artifact_path("reports", analysis_id)
    validate_analysis(root)
    generate_figures(root)
    update_manifest_artifacts(root)
    return root
