"""Run the preregistered clinical text-transfer challenger, without opening the final test."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.loader import read_yaml
from ced.kg.records import canonical_json
from ced.model.clinical_baselines import clinical_group_sizes, paired_difference_ci, summarize_grouped_cv
from ced.model.clinical_profile import (
    TARGET_KINDS,
    evaluate_masked_profiles,
    load_candidate_objects,
    load_frozen_clinical_statements,
)
from ced.model.clinical_representations import load_text_representation
from ced.model.clinical_split import load_frozen_manifest
from ced.model.clinical_transfer import profile_transfer_scores


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def key(row: dict[str, Any]) -> tuple[int, str, str, str]:
    return row["fold"], row["group_id"], row["kind"], row["object"]


def observations(folds: Sequence[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    rows = sorted((row for result in folds for row in result["predictions"] if row["kind"] == kind), key=key)
    if len({key(row) for row in rows}) != len(rows):
        raise ValueError(f"duplicate CV targets for {kind}")
    return rows


def register(path: Path, document: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document | {"registered_at": datetime.now(UTC).isoformat()}, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("src/ced/config/clinical-transfer-v1.yaml"))
    args = parser.parse_args()
    production = args.production.resolve(strict=True)
    artifacts = args.artifacts.resolve(strict=True)
    config = read_yaml(args.config)
    paths = {
        "control_selection": production / "clinical-selection-v2.json",
        "control_evidence": production / "clinical-neural-grid-v2-oof.json",
        "pruning_report": production / "clinical-pruning-report.json",
        "split_manifest": production / "clinical-split-v2-manifest.json",
        "text_index": production / "us017-candidate-text-sapbert/index.json",
    }
    for name, path in paths.items():
        if sha256_file(path) != config[f"{name}_sha256"]:
            raise ValueError(f"preregistered {name} checksum differs")
    original = read_json(paths["control_selection"])
    pruned = read_json(paths["pruning_report"])
    manifest = load_frozen_manifest(paths["split_manifest"])
    folds = tuple(config["folds"])
    text = read_json(paths["text_index"])
    if (
        original["test_consulted"] is not False
        or original["test_statement_rows_read"] != 0
        or original["split_id"] != manifest.split_id
        or original["oof_evidence_sha256"] != config["control_evidence_sha256"]
        or not pruned["no_win_outcome"]
        or pruned["frozen_selection_sha256"] != config["control_selection_sha256"]
        or folds != tuple(range(manifest.cv_folds))
        or text["test_consulted"] is not False
        or text["test_statement_rows_read"] != 0
        or text["snapshot_manifest_sha256"] != manifest.snapshot_manifest_sha256
    ):
        raise ValueError("clinical transfer inputs do not match the frozen non-test protocol")
    methods = {kind: cast(str, original["selection"][kind]["method"]) for kind in TARGET_KINDS}
    if methods != dict.fromkeys(TARGET_KINDS, "frequency") | {"treatment": "cooccurrence"}:
        raise ValueError("unexpected frozen US-017 methods")
    evidence = read_json(paths["control_evidence"])
    if evidence["test_consulted"] is not False or evidence["split_id"] != manifest.split_id:
        raise ValueError("control evidence is not bound to non-test CV")
    baseline_folds = evidence["baseline_fold_results"]["1.0"]
    dataset = artifacts / "datasets" / manifest.dataset_id
    snapshot = artifacts / "snapshots" / manifest.snapshot_id
    rows = load_frozen_clinical_statements(
        dataset,
        snapshot,
        artifacts / "derived" / "clinical-groups" / manifest.dataset_id,
        paths["split_manifest"],
        production / "clinical-split-v2-start-sentinel.json",
        splits=("cv", "train_only"),
    )
    if len(rows) != original["non_test_statement_rows"] or any(row.split not in {"cv", "train_only"} for row in rows):
        raise ValueError("non-test row scope differs from US-017")
    # The benchmark catalog is fixed. This query projects distinct target endpoints only, not
    # clinical group assignments or statement evidence; no candidate is removed or promoted.
    candidates = load_candidate_objects(
        snapshot, expected_snapshot_id=manifest.snapshot_id, expected_manifest_sha256=manifest.snapshot_manifest_sha256
    )
    identifiers = sorted({value for values in candidates.values() for value in values})
    widths = tuple(config["text_widths"])
    representations = {
        f"text_{width}": load_text_representation(
            paths["text_index"], identifiers, width=width, seed=config["projection_seed"]
        )
        for width in widths
    }
    groups = clinical_group_sizes(rows)
    registration = production / f"{config['preregistration_id']}-registration.json"
    output = production / "clinical-transfer-v1.json"
    oof_path = production / "clinical-transfer-v1-oof.json"
    if output.exists() or oof_path.exists():
        raise FileExistsError("clinical transfer output already exists")
    register(
        registration,
        {
            "protocol": "clinical_transfer_preregistration_v1",
            "config": config,
            "config_sha256": sha256_file(args.config),
            "script_sha256": sha256_file(Path(__file__)),
            "implementation_sha256": {
                name: sha256_file(Path("src/ced/model") / name)
                for name in (
                    "clinical_profile.py",
                    "clinical_transfer.py",
                    "clinical_baselines.py",
                    "clinical_representations.py",
                )
            },
            "split_id": manifest.split_id,
            "candidates_sha256": hashlib.sha256(canonical_json(candidates).encode()).hexdigest(),
            "candidate_counts": {kind: len(values) for kind, values in candidates.items()},
            "test_consulted": False,
        },
    )
    print("US020_REGISTERED", registration, sha256_file(registration), flush=True)
    controls = []
    challengers: dict[str, list[dict[str, Any]]] = {name: [] for name in representations}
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
        for name, rep in representations.items():
            ties = profile_transfer_scores(
                rows, candidates, rep.values, fold=fold, affinity_floor=config["affinity_floor"]
            )
            challengers[name].append(evaluate_masked_profiles(rows, candidates, tie_break_scores=ties, **options))
        print("US020_FOLD_COMPLETE", fold, len(control["predictions"]), flush=True)
    summary = summarize_grouped_cv(
        {"frequency": baseline_folds["frequency"], "frozen_control": controls, **challengers},
        group_sizes=groups,
        split_id=manifest.split_id,
        bootstrap_iterations=config["bootstrap_iterations"],
        bootstrap_seed=config["bootstrap_seed"],
    )
    adjusted_confidence = 1 - config["alpha"] / (len(TARGET_KINDS) * len(challengers))
    comparisons: dict[str, dict[str, Any]] = {name: {} for name in challengers}
    selection = {}
    for kind_index, kind in enumerate(TARGET_KINDS):
        control_rows = observations(controls, kind)
        if kind not in summary["methods"]:
            selection[kind] = {"status": "unsupported", "method": methods[kind]}
            continue
        for name_index, (name, results) in enumerate(challengers.items()):
            other = observations(results, kind)
            if [key(row) for row in other] != [key(row) for row in control_rows]:
                raise ValueError(f"{name}/{kind} target identity differs")
            pairs = [(a["rank"], b["rank"]) for a, b in zip(control_rows, other, strict=True)]
            clusters = [row["group_id"] for row in other]
            paired = {}
            for metric_index, (metric, values) in enumerate(
                {
                    "hits@10": [float(b <= 10) - float(a <= 10) for a, b in pairs],
                    "mrr": [1 / b - 1 / a for a, b in pairs],
                }.items()
            ):
                ci = paired_difference_ci(
                    values,
                    clusters,
                    iterations=config["bootstrap_iterations"],
                    seed=config["bootstrap_seed"] + 100 * kind_index + 10 * name_index + metric_index,
                    confidence=adjusted_confidence if metric == "hits@10" else 0.95,
                )
                paired[metric] = {
                    "difference": ci["difference"],
                    "ci": ci["ci"],
                    "ci_excludes_zero": ci["ci_excludes_zero"],
                }
            comparisons[name][kind] = {
                "paired_vs_frozen": paired,
                "better_ranks": sum(b < a for a, b in pairs),
                "worse_ranks": sum(b > a for a, b in pairs),
                "tie_block_sizes": dict(sorted(Counter(row.get("tie_block_size", 0) for row in other).items())),
            }
        qualified = [
            name
            for name in challengers
            if comparisons[name][kind]["paired_vs_frozen"]["hits@10"]["ci"]["lower"] > 0
            and comparisons[name][kind]["paired_vs_frozen"]["mrr"]["difference"] >= -config["mrr_tolerance"]
        ]
        best = min(
            qualified,
            key=lambda name: (
                -summary["methods"][kind][name]["hits@10"],
                -summary["methods"][kind][name]["mrr"],
                representations[name].dimension,
            ),
            default=None,
        )
        selection[kind] = {
            "status": "adopted_cv_challenger" if best else "retained_frozen_control",
            "method": methods[kind],
            "tie_breaker": best,
        }
    atomic_write_json(
        oof_path, {"split_id": manifest.split_id, "test_consulted": False, "frozen_control": controls, **challengers}
    )
    atomic_write_json(
        output,
        summary
        | {
            "protocol": "clinical_text_transfer_cv_v1",
            "preregistration_id": config["preregistration_id"],
            "registration_sha256": sha256_file(registration),
            "oof_sha256": sha256_file(oof_path),
            "control_reproduced": True,
            "test_statement_rows_read": 0,
            "comparisons": comparisons,
            "hits10_adoption_ci_confidence": adjusted_confidence,
            "selection": selection,
        },
    )
    print("US020_TRANSFER_OK", sha256_file(output), selection, flush=True)


if __name__ == "__main__":
    main()
