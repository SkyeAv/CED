"""Reproduce frozen CV, then consume the explicitly approved one-shot masked-profile test."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from ced.acquisition.base import sha256_file
from ced.config.loader import read_yaml
from ced.kg.records import canonical_json
from ced.model.clinical_baselines import clinical_group_sizes
from ced.model.clinical_final import (
    build_final_report,
    evaluate_frozen_final,
    guarded_test_read,
    load_final_sentinel,
    reproduce_frozen_cv,
    write_json_once,
)
from ced.model.clinical_profile import TARGET_KINDS, TargetKind, load_candidate_objects, load_frozen_clinical_statements
from ced.model.clinical_split import load_frozen_manifest, load_start_sentinel


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("src/ced/config/clinical-final-v2.yaml"))
    parser.add_argument("--approve-one-shot", action="store_true")
    args = parser.parse_args()
    if not args.approve_one_shot:
        raise ValueError("US-019 requires explicit --approve-one-shot after user approval")
    repo = Path(__file__).resolve().parents[1]
    config_path = args.config if args.config.is_absolute() else repo / args.config
    config = read_yaml(config_path)
    production = args.production.resolve(strict=True)
    artifacts = args.artifacts.resolve(strict=True)
    cv_path = production / "clinical-final-cv-reproduction-v2.json"
    freeze_path = production / "clinical-final-freeze-v2.json"
    sentinel_path = production / "clinical-final-v2-start-sentinel.json"
    report_path = production / "clinical-final-report-v2.json"
    completion_path = production / "clinical-final-report-v2-completion.json"
    if any(path.exists() for path in (cv_path, freeze_path, sentinel_path, report_path, completion_path)):
        raise FileExistsError("one-shot final run has already started or completed; refusing all further evaluation")
    paths = {
        "selection": production / "clinical-selection-v2.json",
        "control_evidence": production / "clinical-neural-grid-v2-oof.json",
        "split_manifest": production / "clinical-split-v2-manifest.json",
        "pruning_report": production / "clinical-pruning-report.json",
        "transfer_report": production / "clinical-transfer-v1.json",
        "candidate_graph_report": production / "clinical-candidate-graph-report-v2.json",
    }
    input_artifacts = {}
    for name, path in paths.items():
        digest = sha256_file(path)
        if digest != config[f"{name}_sha256"]:
            raise ValueError(f"frozen {name} checksum differs")
        input_artifacts[name] = digest
    selection = read_json(paths["selection"])
    evidence = read_json(paths["control_evidence"])
    pruning = read_json(paths["pruning_report"])
    transfer = read_json(paths["transfer_report"])
    graph = read_json(paths["candidate_graph_report"])
    manifest = load_frozen_manifest(paths["split_manifest"])
    split_sentinel_path = production / "clinical-split-v2-start-sentinel.json"
    load_start_sentinel(split_sentinel_path, manifest)
    methods: dict[TargetKind, str] = {kind: cast(str, selection["selection"][kind]["method"]) for kind in TARGET_KINDS}
    if methods != dict.fromkeys(TARGET_KINDS, "frequency") | {"treatment": "cooccurrence"}:
        raise ValueError("final methods differ from the frozen US-017 selection")
    if (
        selection["test_consulted"] is not False
        or selection["test_statement_rows_read"] != 0
        or selection["split_id"] != manifest.split_id
        or selection["oof_evidence_sha256"] != input_artifacts["control_evidence"]
        or evidence["test_consulted"] is not False
        or evidence["split_id"] != manifest.split_id
        or pruning["test_consulted"] is not False
        or pruning["test_statement_rows_read"] != 0
        or pruning["no_win_outcome"] is not True
        or pruning["frozen_selection_sha256"] != input_artifacts["selection"]
        or any(item["adopted"] or item["view"] is not None for item in pruning["adoption"].values())
        or transfer["test_consulted"] is not False
        or transfer["test_statement_rows_read"] != 0
        or transfer["split_id"] != manifest.split_id
        or any(item["status"] != "retained_frozen_control" for item in transfer["selection"].values())
        or graph["test_consulted"] is not False
        or graph["test_statement_rows_loaded_for_scoring"] != 0
        or graph["split_id"] != manifest.split_id
        or graph["no_win_outcome"] is not True
        or any(item["status"] != "retained_frozen_control" for item in graph["selection"].values())
    ):
        raise ValueError("final inputs do not prove the unchanged non-test selection and input views")
    input_views = {
        "pruning": {
            "adopted": False,
            "view": None,
            "method": "unpruned_frozen",
            "evidence_sha256": input_artifacts["pruning_report"],
        },
        "text_transfer": {
            "adopted": False,
            "tie_breaker": None,
            "evidence_sha256": input_artifacts["transfer_report"],
        },
        "candidate_graph": {
            "adopted": False,
            "tie_breaker": None,
            "evidence_sha256": input_artifacts["candidate_graph_report"],
        },
    }
    dataset = artifacts / "datasets" / manifest.dataset_id
    snapshot = artifacts / "snapshots" / manifest.snapshot_id
    derived = artifacts / "derived" / "clinical-groups" / manifest.dataset_id
    non_test = load_frozen_clinical_statements(
        dataset, snapshot, derived, paths["split_manifest"], split_sentinel_path, splits=("cv", "train_only")
    )
    if len(non_test) != config["non_test_statement_rows"] or any(row.split == "test" for row in non_test):
        raise ValueError("non-test statement scope differs from the frozen selection")
    candidates = load_candidate_objects(
        snapshot, expected_snapshot_id=manifest.snapshot_id, expected_manifest_sha256=manifest.snapshot_manifest_sha256
    )
    group_sizes = clinical_group_sizes(non_test)
    controls = reproduce_frozen_cv(
        non_test,
        candidates,
        methods=methods,
        baseline_folds=evidence["baseline_fold_results"]["1.0"],
        folds=config["folds"],
        group_sizes=group_sizes,
        regularization=float(config["regularization"]),
    )
    target_count = sum(len(result["predictions"]) for result in controls)
    if target_count != config["cv_target_count"]:
        raise ValueError(f"frozen CV target count differs: {target_count}")
    write_json_once(
        cv_path,
        {
            "protocol": "clinical_final_cv_reproduction_v2",
            "selection_sha256": input_artifacts["selection"],
            "split_manifest_sha256": input_artifacts["split_manifest"],
            "split_id": manifest.split_id,
            "methods": methods,
            "test_consulted": False,
            "test_statement_rows_read": 0,
            "target_count": target_count,
            "metrics_and_predictions_reproduced": True,
            "fold_results": controls,
        },
    )
    cv_sha256 = sha256_file(cv_path)
    print("US019_CV_REPRODUCED", target_count, cv_sha256, flush=True)
    implementation_paths = (
        Path("scripts/run_clinical_final_report.py"),
        Path("src/ced/config/clinical-final-v2.yaml"),
        Path("src/ced/model/clinical_final.py"),
        Path("src/ced/model/clinical_profile.py"),
        Path("src/ced/model/clinical_baselines.py"),
        Path("src/ced/model/clinical_fraction.py"),
        Path("src/ced/model/clinical_split.py"),
    )
    freeze = {
        "protocol": "clinical_final_freeze_v2",
        "approved_scope": config["approval_scope"],
        "selection_sha256": input_artifacts["selection"],
        "split_manifest_sha256": input_artifacts["split_manifest"],
        "cv_reproduction_sha256": cv_sha256,
        "split_id": manifest.split_id,
        "dataset_id": manifest.dataset_id,
        "snapshot_id": manifest.snapshot_id,
        "methods": methods,
        "input_views": input_views,
        "input_artifacts": input_artifacts,
        "candidate_sha256": hashlib.sha256(canonical_json(candidates).encode()).hexdigest(),
        "candidate_counts": {kind: len(values) for kind, values in candidates.items()},
        "config": config,
        "config_sha256": sha256_file(config_path),
        "implementation_sha256": {str(path): sha256_file(repo / path) for path in implementation_paths},
        "test_consulted": False,
        "test_statement_rows_read": 0,
    }
    write_json_once(freeze_path, freeze)
    freeze_sha256 = sha256_file(freeze_path)
    print("US019_FROZEN", freeze_sha256, methods, flush=True)
    test_rows = guarded_test_read(
        sentinel_path,
        selection_sha256=input_artifacts["selection"],
        split_manifest_sha256=input_artifacts["split_manifest"],
        cv_reproduction_sha256=cv_sha256,
        freeze_sha256=freeze_sha256,
        read=lambda: load_frozen_clinical_statements(
            dataset, snapshot, derived, paths["split_manifest"], split_sentinel_path, splits=("test",)
        ),
    )
    expected_groups = set(manifest.test_groups)
    evaluated_groups = {row.group_id for row in test_rows}
    if evaluated_groups != expected_groups or evaluated_groups & set(manifest.burned_groups):
        raise ValueError("test rows differ from the allowed frozen non-burned groups; report aborted")
    all_rows = [*non_test, *test_rows]
    all_group_sizes = clinical_group_sizes(all_rows)
    selected, baseline, fraction = evaluate_frozen_final(
        all_rows,
        candidates,
        methods=methods,
        group_sizes=all_group_sizes,
        regularization=float(config["regularization"]),
        fraction_neighbors=int(config["fraction_neighbors"]),
    )
    sentinel = load_final_sentinel(sentinel_path)
    report_artifacts = input_artifacts | {
        "cv_reproduction": cv_sha256,
        "freeze": freeze_sha256,
        "final_test_sentinel": sha256_file(sentinel_path),
    }
    report = build_final_report(
        manifest=manifest,
        methods=methods,
        selected=selected,
        baseline=baseline,
        fraction=fraction,
        group_sizes=all_group_sizes,
        test_statement_rows_read=len(test_rows),
        group_statement_counts=dict(Counter(row.group_id for row in test_rows)),
        sentinel=sentinel,
        input_artifacts=report_artifacts,
        input_views=input_views,
        bootstrap_iterations=int(config["bootstrap_iterations"]),
        bootstrap_seed=int(config["bootstrap_seed"]),
        confidence=float(config["confidence"]),
    )
    write_json_once(report_path, report)
    report_sha256 = sha256_file(report_path)
    write_json_once(
        completion_path,
        {
            "protocol": "clinical_final_completion_v2",
            "completed_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "report_sha256": report_sha256,
            "sentinel_sha256": sha256_file(sentinel_path),
            "split_id": manifest.split_id,
            "test_groups_evaluated": len(expected_groups),
            "burned_groups_evaluated": 0,
        },
    )
    print("US019_FINAL_OK", report_sha256, flush=True)
    for kind in TARGET_KINDS:
        values = report["per_kind"][kind]
        print(
            "US019_KIND",
            kind,
            values["method"],
            {metric: values["metrics"][metric]["value"] for metric in ("hits@1", "hits@3", "hits@10", "mrr")},
            "paired_hits10",
            values["paired_vs_frequency"]["hits@10"],
            flush=True,
        )
    print("US019_FRACTION", report["fraction_target"]["status"], report["fraction_target"]["metrics"], flush=True)


if __name__ == "__main__":
    main()
