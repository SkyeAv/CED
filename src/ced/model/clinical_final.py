"""One-shot guarded final-test reporting for the frozen masked-profile methods."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from ced.config.models import ConfigBase
from ced.model.clinical_baselines import METRICS, NEAR_CEILING_HITS10, cluster_bootstrap_ci, paired_difference_ci
from ced.model.clinical_fraction import build_fraction_targets, evaluate_masked_fractions
from ced.model.clinical_profile import TARGET_KINDS, ClinicalStatement, TargetKind, evaluate_masked_profiles
from ced.model.clinical_split import ClinicalSplitManifest


class FinalTestSentinel(ConfigBase):
    """Bind the sole final-test start to frozen selection, split, CV, and implementation evidence."""

    protocol: Literal["clinical_final_test_start_sentinel_v2"] = "clinical_final_test_start_sentinel_v2"
    started_at_utc: datetime
    selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cv_reproduction_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    freeze_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _utc(self) -> FinalTestSentinel:
        if self.started_at_utc.utcoffset() != timedelta(0):
            raise ValueError("final-test sentinel must be timezone-aware UTC")
        return self


def write_json_once(path: Path, value: object) -> None:
    """Create an immutable run artifact atomically enough to reject concurrent second starts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def guarded_test_read(
    sentinel_path: Path,
    *,
    selection_sha256: str,
    split_manifest_sha256: str,
    cv_reproduction_sha256: str,
    freeze_sha256: str,
    read: Callable[[], Sequence[ClinicalStatement]],
    now: Callable[[], datetime] | None = None,
) -> list[ClinicalStatement]:
    """Write the one-shot sentinel before invoking the only permitted test-row loader."""
    sentinel = FinalTestSentinel(
        started_at_utc=(now or (lambda: datetime.now(UTC)))().replace(microsecond=0),
        selection_sha256=selection_sha256,
        split_manifest_sha256=split_manifest_sha256,
        cv_reproduction_sha256=cv_reproduction_sha256,
        freeze_sha256=freeze_sha256,
    )
    if sentinel_path.exists():
        raise FileExistsError(f"one-shot final test was already started; refusing another evaluation: {sentinel_path}")
    write_json_once(sentinel_path, sentinel.model_dump(mode="json"))
    return list(read())


def load_final_sentinel(path: Path) -> FinalTestSentinel:
    return FinalTestSentinel.model_validate_json(path.read_text(encoding="utf-8"))


def reproduce_frozen_cv(
    statements: Sequence[ClinicalStatement],
    candidates: Mapping[TargetKind, Sequence[str]],
    *,
    methods: Mapping[TargetKind, str],
    baseline_folds: Mapping[str, Sequence[Mapping[str, Any]]],
    folds: Sequence[int],
    group_sizes: Mapping[str, int],
    regularization: float,
) -> list[dict[str, Any]]:
    """Recompute mixed frozen-method folds and require exact per-kind metrics and observations."""
    if set(methods) != set(TARGET_KINDS):
        raise ValueError("CV reproduction requires all four frozen methods")
    controls = []
    for fold in folds:
        result = evaluate_masked_profiles(
            statements,
            candidates,
            split="cv",
            fold=fold,
            model_by_kind=methods,
            regularization=regularization,
            frequency_weight=1.0,
            group_sizes=group_sizes,
            train_splits=("train", "train_only", "cv"),
        )
        for kind in TARGET_KINDS:
            matches = [item for item in baseline_folds[methods[kind]] if item["fold"] == fold]
            if len(matches) != 1:
                raise ValueError(f"frozen CV fold evidence is missing or duplicated for {kind}/fold {fold}")
            reference = matches[0]
            if result["metrics"].get(kind) != reference["metrics"].get(kind):
                raise ValueError(f"frozen CV metrics differ for {kind}/fold {fold}")
            actual = sorted(
                (row for row in result["predictions"] if row["kind"] == kind),
                key=lambda row: (row["group_id"], row["object"]),
            )
            expected = sorted(
                (row for row in reference["predictions"] if row["kind"] == kind),
                key=lambda row: (row["group_id"], row["object"]),
            )
            if actual != expected:
                raise ValueError(f"frozen CV predictions differ for {kind}/fold {fold}")
        controls.append(result)
    return controls


def evaluate_frozen_final(
    statements: Sequence[ClinicalStatement],
    candidates: Mapping[TargetKind, Sequence[str]],
    *,
    methods: Mapping[TargetKind, str],
    group_sizes: Mapping[str, int],
    regularization: float,
    fraction_neighbors: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Run selected and frequency ranking plus fraction regression on one in-memory test load."""
    common = {
        "split": "test",
        "regularization": regularization,
        "frequency_weight": 1.0,
        "group_sizes": group_sizes,
        "train_splits": ("train", "train_only", "cv"),
    }
    selected = evaluate_masked_profiles(statements, candidates, model_by_kind=methods, **common)
    baseline = evaluate_masked_profiles(
        statements, candidates, model_by_kind=dict.fromkeys(TARGET_KINDS, "frequency"), **common
    )
    test_rows = [statement for statement in statements if statement.split == "test"]
    fraction = (
        evaluate_masked_fractions(
            statements,
            split="test",
            neighbors=fraction_neighbors,
            train_splits=("train", "train_only", "cv"),
        )
        if build_fraction_targets(test_rows)
        else None
    )
    return selected, baseline, fraction


def _key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return str(row["group_id"]), str(row["kind"]), str(row["object"])


def _metric_values(rows: Sequence[Mapping[str, Any]], metric: str, rank_field: str = "rank") -> list[float]:
    if any(int(row[rank_field]) < 1 for row in rows):
        raise ValueError("final-test ranks must be one-based")
    if metric == "mrr":
        return [1.0 / int(row[rank_field]) for row in rows]
    return [float(int(row[rank_field]) <= int(metric.removeprefix("hits@"))) for row in rows]


def _point(rows: Sequence[Mapping[str, Any]], rank_field: str = "rank") -> dict[str, float | int]:
    if not rows:
        raise ValueError("final-test metric support must be nonempty")
    return {"support": len(rows)} | {
        metric: float(np.mean(_metric_values(rows, metric, rank_field))) for metric in METRICS
    }


def _metric_with_ci(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    rank_field: str = "rank",
    iterations: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    values = _metric_values(rows, metric, rank_field)
    return {
        "value": float(np.mean(values)),
        "ci": cluster_bootstrap_ci(
            values,
            [str(row["group_id"]) for row in rows],
            iterations=iterations,
            seed=seed,
            confidence=confidence,
        ),
        "confidence": confidence,
    }


def _paired_metrics(
    selected_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
    *,
    kind: TargetKind,
    iterations: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    result = {}
    for metric in METRICS:
        selected_values = _metric_values(selected_rows, metric)
        baseline_values = _metric_values(baseline_rows, metric)
        differences = [after - before for after, before in zip(selected_values, baseline_values, strict=True)]
        digest = hashlib.sha256(f"{seed}\0{kind}\0{metric}".encode()).digest()
        paired = paired_difference_ci(
            differences,
            [str(row["group_id"]) for row in selected_rows],
            iterations=iterations,
            seed=int.from_bytes(digest[:8]),
            confidence=confidence,
        )
        result[metric] = paired | {"confidence": confidence}
    return result


def _support_slices(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        status: (
            _point([row for row in rows if bool(row["seen_in_reference"]) == seen])
            if any(bool(row["seen_in_reference"]) == seen for row in rows)
            else None
        )
        for status, seen in (("seen", True), ("unseen", False))
    }


def _fraction_summary(
    result: Mapping[str, Any] | None,
    *,
    iterations: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    if result is None:
        return {"status": "unsupported_no_test_fraction_targets", "metrics": None, "predictions": []}
    predictions = list(result["predictions"])
    errors = [float(row["absolute_error"]) for row in predictions]
    baseline_errors = [float(row["baseline_absolute_error"]) for row in predictions]
    clusters = [str(row["group_id"]) for row in predictions]
    differences = [baseline - model for model, baseline in zip(errors, baseline_errors, strict=True)]
    return {
        "status": "evaluated",
        "protocol": result["protocol"],
        "neighbors": result["neighbors"],
        "metrics": result["metrics"]
        | {
            "mae_ci": cluster_bootstrap_ci(errors, clusters, iterations=iterations, seed=seed, confidence=confidence),
            "train_mean_baseline_mae_ci": cluster_bootstrap_ci(
                baseline_errors, clusters, iterations=iterations, seed=seed + 1, confidence=confidence
            ),
            "paired_baseline_minus_model_absolute_error": {
                "difference": float(np.mean(differences)),
                "ci": cluster_bootstrap_ci(
                    differences, clusters, iterations=iterations, seed=seed + 2, confidence=confidence
                ),
                "confidence": confidence,
            },
        },
        "predictions": predictions,
        "interpretation": "positive paired differences favor the profile regressor over the train-mean baseline",
    }


def build_final_report(
    *,
    manifest: ClinicalSplitManifest,
    methods: Mapping[TargetKind, str],
    selected: Mapping[str, Any],
    baseline: Mapping[str, Any],
    fraction: Mapping[str, Any] | None,
    group_sizes: Mapping[str, int],
    test_statement_rows_read: int,
    group_statement_counts: Mapping[str, int],
    sentinel: FinalTestSentinel,
    input_artifacts: Mapping[str, str],
    input_views: Mapping[str, Any],
    bootstrap_iterations: int,
    bootstrap_seed: int,
    confidence: float,
) -> dict[str, Any]:
    """Validate one aligned test result and build per-kind inferential and error reports."""
    if selected.get("split") != "test" or baseline.get("split") != "test":
        raise ValueError("final report inputs must be test evaluations")
    if set(selected["metrics"]) != set(TARGET_KINDS) or set(baseline["metrics"]) != set(TARGET_KINDS):
        raise ValueError("final report requires all four supported target kinds")
    if set(methods) != set(TARGET_KINDS):
        raise ValueError("final report requires one frozen method per target kind")
    allowed = set(manifest.test_groups)
    burned = set(manifest.burned_groups)
    selected_rows = list(selected["predictions"])
    baseline_rows = list(baseline["predictions"])
    evaluated_groups = {str(row["group_id"]) for row in selected_rows}
    if evaluated_groups != allowed or evaluated_groups & burned:
        raise ValueError("evaluated groups differ from the allowed non-burned frozen test population")
    if set(group_statement_counts) != allowed or any(group_statement_counts[group] < 1 for group in allowed):
        raise ValueError("test statement counts do not cover exactly the allowed test groups")
    if test_statement_rows_read != sum(group_statement_counts.values()):
        raise ValueError("test statement count differs from group provenance")
    if not allowed <= set(group_sizes) or any(group_sizes[group] <= 0 for group in allowed):
        raise ValueError("test family sizes are missing or invalid")
    selected_sorted = sorted(selected_rows, key=_key)
    baseline_sorted = sorted(baseline_rows, key=_key)
    if [_key(row) for row in selected_sorted] != [_key(row) for row in baseline_sorted]:
        raise ValueError("selected and frequency test target identities differ")
    if len({_key(row) for row in selected_sorted}) != len(selected_sorted):
        raise ValueError("duplicate final-test targets")
    per_kind: dict[str, Any] = {}
    for kind in TARGET_KINDS:
        chosen = [row for row in selected_sorted if row["kind"] == kind]
        reference = [row for row in baseline_sorted if row["kind"] == kind]
        if not chosen or len(chosen) != len(reference):
            raise ValueError(f"missing paired final-test support for {kind}")
        for after, before in zip(chosen, reference, strict=True):
            if after["frequency_rank"] != before["rank"] or after["seen_in_reference"] != before["seen_in_reference"]:
                raise ValueError(f"frequency pairing differs for {kind}")
            if after["method"] != methods[kind]:
                raise ValueError(f"selected method differs for {kind}")
        selected_metrics = selected["metrics"][kind]
        baseline_metrics = baseline["metrics"][kind]
        if selected_metrics["metric_status"] != "supported" or baseline_metrics["metric_status"] != "supported":
            raise ValueError(f"final-test kind is not supported: {kind}")
        paired = _paired_metrics(
            chosen,
            reference,
            kind=kind,
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
            confidence=confidence,
        )
        point = _point(chosen)
        baseline_point = _point(reference)
        above = [metric for metric in METRICS if paired[metric]["above_frequency"]]
        below = [metric for metric in METRICS if paired[metric]["below_frequency"]]
        near_ceiling = (
            kind == "mutation" or max(float(point["hits@10"]), float(baseline_point["hits@10"])) >= NEAR_CEILING_HITS10
        )
        groups = {
            group: {
                "selected": selected_metrics["groups"][group],
                "frequency": baseline_metrics["groups"][group],
                "family_size": group_sizes[group],
                "group_kind": next(entry.kind for entry in manifest.groups if entry.group == group),
            }
            for group in sorted({str(row["group_id"]) for row in chosen})
        }
        per_kind[kind] = {
            "method": methods[kind],
            "support": len(chosen),
            "candidate_count": selected_metrics["candidates"],
            "effective_hits_k": selected_metrics["effective_hits_k"],
            "candidate_coverage": selected_metrics["candidate_coverage"],
            "reference_support": selected_metrics["reference_support"],
            "metrics": {
                metric: _metric_with_ci(
                    chosen,
                    metric,
                    iterations=bootstrap_iterations,
                    seed=bootstrap_seed + index,
                    confidence=confidence,
                )
                for index, metric in enumerate(METRICS)
            },
            "frequency_baseline": {
                metric: _metric_with_ci(
                    reference,
                    metric,
                    iterations=bootstrap_iterations,
                    seed=bootstrap_seed + 10 + index,
                    confidence=confidence,
                )
                for index, metric in enumerate(METRICS)
            },
            "paired_vs_frequency": paired,
            "above_frequency_claims": above,
            "below_frequency_outcomes": {metric: paired[metric] for metric in below},
            "seen_unseen": _support_slices(chosen),
            "frequency_seen_unseen": _support_slices(reference),
            "group_mean": selected_metrics["group_mean"],
            "family_size_weighted": selected_metrics["family_weighted_mean"],
            "per_group": groups,
            "error_analysis": {
                "better_ranks": sum(
                    int(after["rank"]) < int(before["rank"]) for after, before in zip(chosen, reference, strict=True)
                ),
                "worse_ranks": sum(
                    int(after["rank"]) > int(before["rank"]) for after, before in zip(chosen, reference, strict=True)
                ),
                "unchanged_ranks": sum(
                    int(after["rank"]) == int(before["rank"]) for after, before in zip(chosen, reference, strict=True)
                ),
                "empty_profile_support": sum(bool(row["empty_profile"]) for row in chosen),
                "near_ceiling": near_ceiling,
                "interpretation": (
                    "near-ceiling: emphasize Hits@1 and MRR; subgroup analyses are exploratory"
                    if near_ceiling
                    else "per-kind paired differences and confidence intervals govern interpretation"
                ),
            },
        }
    provenance = []
    target_counts: dict[str, dict[str, int]] = {group: dict.fromkeys(TARGET_KINDS, 0) for group in allowed}
    for row in selected_rows:
        target_counts[str(row["group_id"])][str(row["kind"])] += 1
    for entry in sorted(manifest.groups, key=lambda item: item.group):
        if entry.group not in allowed:
            continue
        provenance.append(
            {
                "group": entry.group,
                "group_kind": entry.kind,
                "split": entry.split,
                "provenance": "new_case_report"
                if entry.group in manifest.new_case_reports
                else "prior_train_reference",
                "burned": False,
                "statement_rows": group_statement_counts[entry.group],
                "family_size": group_sizes[entry.group],
                "target_counts": target_counts[entry.group],
            }
        )
    return {
        "protocol": "masked_profile_v2",
        "one_shot": True,
        "split_id": manifest.split_id,
        "final_test_protocol": manifest.final_test_protocol,
        "background_graph_protocol": manifest.background_graph_protocol,
        "selection_sha256": sentinel.selection_sha256,
        "split_manifest_sha256": sentinel.split_manifest_sha256,
        "cv_reproduction_sha256": sentinel.cv_reproduction_sha256,
        "freeze_sha256": sentinel.freeze_sha256,
        "input_artifacts": dict(input_artifacts),
        "input_views": dict(input_views),
        "adopted_pruning_view_configuration": input_views.get("pruning"),
        "methods": dict(methods),
        "test_statement_rows_read": test_statement_rows_read,
        "test_groups_evaluated": len(allowed),
        "burned_groups_evaluated": 0,
        "test_group_provenance": provenance,
        "sealed_baseline_artifact_read": False,
        "sealed_baseline_artifact_read_for_tuning": False,
        "sealed_baseline_report_reused": False,
        "per_kind": per_kind,
        "predictions": selected_sorted,
        "fraction_target": _fraction_summary(
            fraction, iterations=bootstrap_iterations, seed=bootstrap_seed + 100, confidence=confidence
        ),
        "reporting_limits": [
            "no artificial pooled headline; target kinds have distinct semantics and support",
            "below-frequency outcomes are measured gaps, not successes",
            "seen/unseen and per-group subgroup summaries are exploratory",
            "association ranks are not clinical-benefit probabilities",
            "the sealed baseline is prior evidence only and was not read",
        ],
        "confidence_scope": (
            f"per-kind {confidence:.0%} group-cluster percentile intervals; no cross-kind pooled inferential claim"
        ),
    }


__all__ = [
    "FinalTestSentinel",
    "build_final_report",
    "evaluate_frozen_final",
    "guarded_test_read",
    "load_final_sentinel",
    "reproduce_frozen_cv",
    "write_json_once",
]
