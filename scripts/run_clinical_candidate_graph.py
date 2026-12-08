"""Run the preregistered external candidate-graph comparison without opening the final test."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.loader import read_yaml
from ced.kg.records import canonical_json
from ced.model.clinical_background import ClinicalExclusion
from ced.model.clinical_baselines import clinical_group_sizes, paired_difference_ci, summarize_grouped_cv
from ced.model.clinical_candidate_graph import candidate_graph, graph_profile_scores
from ced.model.clinical_profile import (
    TARGET_KINDS,
    TargetKind,
    evaluate_masked_profiles,
    load_candidate_objects,
    load_frozen_clinical_statements,
)
from ced.model.clinical_split import load_frozen_manifest


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def key(row: Mapping[str, Any]) -> tuple[int, str, str, str]:
    return row["fold"], row["group_id"], row["kind"], row["object"]


def observations(folds: Sequence[Mapping[str, Any]], kind: TargetKind) -> list[dict[str, Any]]:
    rows = sorted((dict(row) for result in folds for row in result["predictions"] if row["kind"] == kind), key=key)
    if len({key(row) for row in rows}) != len(rows):
        raise ValueError(f"duplicate CV targets for {kind}")
    return rows


def register(path: Path, document: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document | {"registered_at": datetime.now(UTC).isoformat()}, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def paired(
    control: Sequence[Mapping[str, Any]],
    challenger: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    iterations: int,
    confidence: float,
) -> dict[str, Any]:
    if [key(row) for row in challenger] != [key(row) for row in control]:
        raise ValueError("paired graph target identity differs")
    ranks = [(int(before["rank"]), int(after["rank"])) for before, after in zip(control, challenger, strict=True)]
    clusters = [str(row["group_id"]) for row in challenger]
    result = {}
    for metric in ("hits@10", "mrr"):
        differences = [
            (float(after <= 10) - float(before <= 10)) if metric == "hits@10" else (1 / after - 1 / before)
            for before, after in ranks
        ]
        metric_confidence = confidence if metric == "hits@10" else 0.95
        digest = hashlib.sha256(f"{seed}\0{metric}\0{metric_confidence}".encode()).digest()
        interval = paired_difference_ci(
            differences,
            clusters,
            iterations=iterations,
            seed=int.from_bytes(digest[:8]),
            confidence=metric_confidence,
        )
        result[metric] = interval | {"confidence": metric_confidence}
    return {
        "metrics": result,
        "better_ranks": sum(after < before for before, after in ranks),
        "worse_ranks": sum(after > before for before, after in ranks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("src/ced/config/clinical-candidate-graph-v2.yaml"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    config_path = args.config if args.config.is_absolute() else repo / args.config
    production = args.production.resolve(strict=True)
    artifacts = args.artifacts.resolve(strict=True)
    config = read_yaml(config_path)
    paths = {
        "control_selection": production / "clinical-selection-v2.json",
        "control_evidence": production / "clinical-neural-grid-v2-oof.json",
        "transfer_report": production / "clinical-transfer-v1.json",
        "split_manifest": production / "clinical-split-v2-manifest.json",
        "clinical_exclusion": production / "us016-clinical-exclusion.json",
        "superseded_registration": production / "us021-candidate-graph-v1-registration.json",
    }
    for name, path in paths.items():
        if sha256_file(path) != config[f"{name}_sha256"]:
            raise ValueError(f"preregistered {name} checksum differs")
    original = read_json(paths["control_selection"])
    transfer = read_json(paths["transfer_report"])
    manifest = load_frozen_manifest(paths["split_manifest"])
    folds = tuple(config["folds"])
    if (
        original["test_consulted"] is not False
        or original["test_statement_rows_read"] != 0
        or original["split_id"] != manifest.split_id
        or original["oof_evidence_sha256"] != config["control_evidence_sha256"]
        or transfer["test_consulted"] is not False
        or transfer["test_statement_rows_read"] != 0
        or transfer["split_id"] != manifest.split_id
        or any(item["status"] != "retained_frozen_control" for item in transfer["selection"].values())
        or folds != tuple(range(manifest.cv_folds))
    ):
        raise ValueError("candidate-graph inputs do not match the frozen non-test protocol")
    methods = {kind: cast(str, original["selection"][kind]["method"]) for kind in TARGET_KINDS}
    if methods != dict.fromkeys(TARGET_KINDS, "frequency") | {"treatment": "cooccurrence"}:
        raise ValueError("unexpected frozen methods")
    evidence = read_json(paths["control_evidence"])
    if evidence["test_consulted"] is not False or evidence["split_id"] != manifest.split_id:
        raise ValueError("control evidence is not bound to non-test CV")
    baseline_folds = evidence["baseline_fold_results"]["1.0"]
    dataset = artifacts / "datasets" / manifest.dataset_id
    snapshot = artifacts / "snapshots" / manifest.snapshot_id
    exclusion = ClinicalExclusion.read(paths["clinical_exclusion"], dataset)
    if exclusion.dataset_id != manifest.dataset_id or exclusion.snapshot_id != manifest.snapshot_id:
        raise ValueError("clinical exclusion differs from the frozen split")
    rows = load_frozen_clinical_statements(
        dataset,
        snapshot,
        artifacts / "derived" / "clinical-groups" / manifest.dataset_id,
        paths["split_manifest"],
        production / "clinical-split-v2-start-sentinel.json",
        splits=("cv", "train_only"),
    )
    if len(rows) != original["non_test_statement_rows"] or any(row.split not in {"cv", "train_only"} for row in rows):
        raise ValueError("non-test row scope differs from the frozen selection")
    candidates = load_candidate_objects(
        snapshot, expected_snapshot_id=manifest.snapshot_id, expected_manifest_sha256=manifest.snapshot_manifest_sha256
    )
    identifiers = sorted({value for values in candidates.values() for value in values})
    groups = clinical_group_sizes(rows)
    version = str(config["artifact_version"])
    if not version.startswith("v") or not version.removeprefix("v").isdigit():
        raise ValueError("candidate-graph artifact version must be v followed by digits")
    registration = production / f"{config['preregistration_id']}-registration.json"
    graph_path = production / f"clinical-candidate-graph-{version}.json"
    oof_path = production / f"clinical-candidate-graph-{version}-oof.json"
    output = production / f"clinical-candidate-graph-report-{version}.json"
    for path in (registration, graph_path, oof_path, output):
        if path.exists():
            raise FileExistsError(f"candidate-graph output already exists: {path}")
    register(
        registration,
        {
            "protocol": "clinical_candidate_graph_preregistration_v2",
            "config": config,
            "config_sha256": sha256_file(config_path),
            "script_sha256": sha256_file(Path(__file__)),
            "implementation_sha256": {
                str(path): sha256_file(repo / path)
                for path in (
                    Path("src/ced/kg/records.py"),
                    Path("src/ced/model/clinical_candidate_graph.py"),
                    Path("src/ced/model/clinical_transfer.py"),
                    Path("src/ced/model/clinical_profile.py"),
                    Path("src/ced/model/clinical_baselines.py"),
                    Path("src/ced/model/clinical_background.py"),
                    Path("src/ced/model/clinical_split.py"),
                    Path("src/ced/model/topology.py"),
                )
            },
            "split_id": manifest.split_id,
            "dataset_id": manifest.dataset_id,
            "snapshot_id": manifest.snapshot_id,
            "exclusion_sha256": exclusion.exclusion_sha256,
            "candidates_sha256": hashlib.sha256(canonical_json(candidates).encode()).hexdigest(),
            "candidate_counts": {kind: len(values) for kind, values in candidates.items()},
            "test_consulted": False,
        },
    )
    print("US021_REGISTERED", registration, sha256_file(registration), flush=True)
    graph = candidate_graph(
        snapshot / "statements/*.parquet",
        dataset / "topology.parquet",
        exclusion,
        identifiers,
        denied_sources=config["denied_sources"],
        denied_endpoints=config["denied_endpoints"],
        denied_resources=config["denied_resources"],
    )
    graph.write(graph_path)
    if graph.read(graph_path, expected_identifiers=identifiers) != graph:
        raise ValueError("candidate graph did not round-trip")
    print("US021_GRAPH", graph.digest, graph.stats, graph.copy_audit, flush=True)
    controls: list[dict[str, Any]] = []
    challengers: dict[str, list[dict[str, Any]]] = {"graph_unpruned": [], "graph_pruned": []}
    measurements: dict[str, dict[str, Any]] = {}
    for fold in folds:
        options: dict[str, Any] = {
            "split": "cv",
            "fold": fold,
            "model_by_kind": methods,
            "frequency_weight": 1.0,
            "train_splits": ("train", "train_only", "cv"),
            "group_sizes": groups,
        }
        control = evaluate_masked_profiles(rows, candidates, **options)
        for kind in TARGET_KINDS:
            reference = baseline_folds[methods[kind]][fold]
            if reference["fold"] != fold or observations([control], kind) != observations([reference], kind):
                raise ValueError(f"frozen control predictions differ for {kind}/fold {fold}")
            if control["metrics"].get(kind) != reference["metrics"].get(kind):
                raise ValueError(f"frozen control metrics differ for {kind}/fold {fold}")
        controls.append(control)
        measurements[str(fold)] = {}
        for name, minimum_support in (("graph_unpruned", None), ("graph_pruned", int(config["min_support"]))):
            scores, measured = graph_profile_scores(
                rows,
                candidates,
                graph.features,
                fold=fold,
                min_support=minimum_support,
                affinity_floor=float(config["affinity_floor"]),
                count_cap=int(config["count_cap"]),
            )
            challengers[name].append(evaluate_masked_profiles(rows, candidates, tie_break_scores=scores, **options))
            measurements[str(fold)][name] = measured
        print("US021_FOLD_COMPLETE", fold, len(control["predictions"]), flush=True)
    summary = summarize_grouped_cv(
        {"frequency": baseline_folds["frequency"], "frozen_control": controls, **challengers},
        group_sizes=groups,
        split_id=manifest.split_id,
        bootstrap_iterations=int(config["bootstrap_iterations"]),
        bootstrap_seed=int(config["bootstrap_seed"]),
    )
    adjusted_confidence = 1 - float(config["alpha"]) / (len(TARGET_KINDS) * len(challengers))
    comparisons: dict[str, dict[str, Any]] = {}
    for kind in TARGET_KINDS:
        control_rows = observations(controls, kind)
        unpruned = observations(challengers["graph_unpruned"], kind)
        pruned = observations(challengers["graph_pruned"], kind)
        comparisons[kind] = {
            "unpruned_vs_frozen": paired(
                control_rows,
                unpruned,
                seed=int(config["bootstrap_seed"]),
                iterations=int(config["bootstrap_iterations"]),
                confidence=adjusted_confidence,
            ),
            "pruned_vs_frozen": paired(
                control_rows,
                pruned,
                seed=int(config["bootstrap_seed"]) + 1,
                iterations=int(config["bootstrap_iterations"]),
                confidence=adjusted_confidence,
            ),
            "pruned_vs_unpruned": paired(
                unpruned,
                pruned,
                seed=int(config["bootstrap_seed"]) + 2,
                iterations=int(config["bootstrap_iterations"]),
                confidence=adjusted_confidence,
            ),
        }
    selection = {}
    for kind in TARGET_KINDS:
        if kind not in summary["methods"]:
            selection[kind] = {"status": "unsupported", "method": methods[kind], "tie_breaker": None}
            continue
        comparison = comparisons[kind]
        qualified = {}
        for name, prefix in (("graph_unpruned", "unpruned"), ("graph_pruned", "pruned")):
            against_control = comparison[f"{prefix}_vs_frozen"]["metrics"]
            eligible = against_control["hits@10"]["ci"]["lower"] > 0 and against_control["mrr"]["difference"] >= -float(
                config["mrr_tolerance"]
            )
            if name == "graph_pruned":
                against_unpruned = comparison["pruned_vs_unpruned"]["metrics"]
                eligible = (
                    eligible
                    and against_unpruned["hits@10"]["difference"] >= 0
                    and against_unpruned["mrr"]["difference"] >= -float(config["mrr_tolerance"])
                )
            qualified[name] = eligible
        best = (
            "graph_pruned" if qualified["graph_pruned"] else "graph_unpruned" if qualified["graph_unpruned"] else None
        )
        selection[kind] = {
            "status": "adopted_cv_challenger" if best else "retained_frozen_control",
            "method": methods[kind],
            "tie_breaker": best,
            "qualified": qualified,
        }
    atomic_write_json(
        oof_path,
        {
            "protocol": "clinical_candidate_graph_oof_v2",
            "split_id": manifest.split_id,
            "test_consulted": False,
            "frozen_control": controls,
            **challengers,
        },
    )
    atomic_write_json(
        output,
        summary
        | {
            "protocol": "clinical_candidate_graph_cv_v2",
            "supersedes": "us021-candidate-graph-v1",
            "preregistration_id": config["preregistration_id"],
            "registration_sha256": sha256_file(registration),
            "graph_sha256": graph.digest,
            "graph_artifact_sha256": sha256_file(graph_path),
            "oof_sha256": sha256_file(oof_path),
            "control_reproduced": True,
            "test_consulted": False,
            "test_statement_rows_loaded_for_scoring": 0,
            "exclusion_scan_scope": "all clinical groups used only to deny copies; no test labels or targets scored",
            "denied_sources": config["denied_sources"],
            "denied_resources": config["denied_resources"],
            "denied_endpoints": config["denied_endpoints"],
            "candidate_counts": {kind: len(values) for kind, values in candidates.items()},
            "graph_stats": graph.stats,
            "copy_audit": graph.artifact()["copy_audit"],
            "feature_measurements": measurements,
            "hits10_adoption_ci_confidence": adjusted_confidence,
            "comparisons": comparisons,
            "selection": selection,
            "no_win_outcome": all(item["status"] == "retained_frozen_control" for item in selection.values()),
        },
    )
    print("US021_GRAPH_OK", sha256_file(output), selection, flush=True)


if __name__ == "__main__":
    main()
