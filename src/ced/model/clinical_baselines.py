"""Grouped-CV clinical baselines with cluster bootstrap and paired frequency comparisons."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ced.model.clinical_census import statement_study_size
from ced.model.clinical_profile import (
    TARGET_KINDS,
    ClinicalStatement,
    TargetKind,
    evaluate_masked_profiles,
)

BASELINE_METHODS = ("frequency", "cooccurrence", "nearest", "kernel")
METRICS = ("hits@1", "hits@3", "hits@10", "mrr")
NEAR_CEILING_HITS10 = 0.9


def clinical_group_sizes(statements: Sequence[ClinicalStatement]) -> dict[str, int]:
    """Use reported study denominators as family sizes; never substitute target counts."""
    groups = {statement.group_id for statement in statements}
    sizes: dict[str, int] = {}
    for statement in statements:
        attributes = json.loads(statement.attributes_json or "{}")
        if not isinstance(attributes, dict):
            raise ValueError(f"attributes_json must contain an object for {statement.statement_id}")
        size = statement_study_size(attributes, statement.statement_id)
        if size is None:
            continue
        if not float(size).is_integer() or size <= 0:
            raise ValueError(f"clinical group size must be a positive integer for {statement.group_id}")
        sizes[statement.group_id] = max(sizes.get(statement.group_id, 0), int(size))
    missing = groups - set(sizes)
    if missing:
        raise ValueError(f"missing reported clinical group sizes: {sorted(missing)}")
    return {group: sizes[group] for group in sorted(groups)}


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    *,
    iterations: int = 2000,
    seed: int = 20261120,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Percentile interval for a pooled mean with whole-group resampling."""
    if iterations < 1:
        raise ValueError("bootstrap iterations must be positive")
    if not 0 < confidence < 1:
        raise ValueError("bootstrap confidence must be between zero and one")
    if not values or len(values) != len(clusters):
        raise ValueError("bootstrap values and clusters must be nonempty and aligned")
    array = np.asarray(values, dtype=np.float64)
    if not bool(np.isfinite(array).all()):
        raise ValueError("bootstrap values must be finite")
    names = sorted(set(clusters))
    if not names or any(not cluster for cluster in clusters):
        raise ValueError("bootstrap clusters must be nonempty")
    positions = {cluster: index for index, cluster in enumerate(names)}
    indices = np.asarray([positions[cluster] for cluster in clusters], dtype=np.int64)
    sums = np.bincount(indices, weights=array, minlength=len(names))
    counts = np.bincount(indices, minlength=len(names)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(iterations, len(names)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    tail = round(50 * (1 - confidence), 12)
    lower, upper = np.percentile(estimates, [tail, 100 - tail])
    return {"lower": float(lower), "upper": float(upper)}


def paired_difference_ci(
    differences: Sequence[float],
    clusters: Sequence[str],
    *,
    iterations: int = 2000,
    seed: int = 20261120,
    confidence: float = 0.95,
) -> dict[str, object]:
    """Paired mean difference and directional claims from its cluster CI."""
    if not differences:
        raise ValueError("paired differences must be nonempty")
    difference = float(np.mean(np.asarray(differences, dtype=np.float64)))
    interval = cluster_bootstrap_ci(differences, clusters, iterations=iterations, seed=seed, confidence=confidence)
    lower, upper = interval["lower"], interval["upper"]
    return {
        "difference": difference,
        "ci": interval,
        "ci_excludes_zero": lower > 0 or upper < 0,
        "above_frequency": lower > 0,
        "below_frequency": upper < 0,
    }


def _metric(rank: int, metric: str) -> float:
    if rank < 1:
        raise ValueError("ranks must be one-based")
    return 1.0 / rank if metric == "mrr" else float(rank <= int(metric.removeprefix("hits@")))


def _values(ranks: Sequence[int], metric: str) -> list[float]:
    return [_metric(rank, metric) for rank in ranks]


def _point_metrics(observations: Sequence[Mapping[str, Any]], rank_field: str = "rank") -> dict[str, object]:
    ranks = [int(observation[rank_field]) for observation in observations]
    if not ranks:
        raise ValueError("cannot summarize empty target observations")
    return {"support": len(ranks), **{metric: float(np.mean(_values(ranks, metric))) for metric in METRICS}}


def _weighted_metrics(
    observations: Sequence[Mapping[str, Any]],
    group_sizes: Mapping[str, int],
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for observation in observations:
        grouped[str(observation["group_id"])].append(int(observation["rank"]))
    missing = set(grouped) - set(group_sizes)
    if missing:
        raise ValueError(f"missing clinical group sizes: {sorted(missing)}")
    if any(group_sizes[group] <= 0 for group in grouped):
        raise ValueError("clinical group sizes must be positive")
    group_mean: dict[str, float] = {}
    family_weighted: dict[str, float] = {}
    for metric in METRICS:
        means = {group: float(np.mean(_values(ranks, metric))) for group, ranks in grouped.items()}
        group_mean[metric] = float(np.mean(list(means.values())))
        family_weighted[metric] = float(
            sum(means[group] * group_sizes[group] for group in grouped) / sum(group_sizes[group] for group in grouped)
        )
    return {"group_mean": group_mean, "family_size_weighted": family_weighted}


def _observation_key(observation: Mapping[str, Any]) -> tuple[str, str, str, int]:
    return (
        str(observation["group_id"]),
        str(observation["kind"]),
        str(observation["object"]),
        int(observation["fold"]),
    )


def _validate_observations(
    fold_results: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[TargetKind, list[dict[str, Any]]]:
    methods = tuple(fold_results)
    if not methods or "frequency" not in methods:
        raise ValueError("grouped CV summaries require a frequency reference")
    by_method: dict[str, list[dict[str, Any]]] = {}
    for method in methods:
        results = fold_results.get(method)
        if results is None:
            raise ValueError(f"missing baseline results for {method}")
        observations = [dict(prediction) for result in results for prediction in result["predictions"]]
        keys = [_observation_key(observation) for observation in observations]
        if len(set(keys)) != len(keys):
            raise ValueError(f"duplicate out-of-fold targets for {method}")
        by_method[method] = sorted(observations, key=_observation_key)
    reference = by_method["frequency"]
    reference_keys = [_observation_key(observation) for observation in reference]
    for method, observations in by_method.items():
        if [_observation_key(observation) for observation in observations] != reference_keys:
            raise ValueError(f"out-of-fold target identity differs for {method}")
        for observation, baseline in zip(observations, reference, strict=True):
            if observation["frequency_rank"] != baseline["rank"]:
                raise ValueError(f"frequency floor differs for {method}")
            if observation["seen_in_reference"] != baseline["seen_in_reference"]:
                raise ValueError(f"seen/unseen status differs for {method}")
    grouped: dict[TargetKind, list[dict[str, Any]]] = {kind: [] for kind in TARGET_KINDS}
    for observation in reference:
        kind = observation["kind"]
        if kind not in grouped:
            raise ValueError(f"unknown target kind: {kind}")
        grouped[kind].append(observation)
    return grouped


def _method_observations(results: Sequence[Mapping[str, Any]], kind: TargetKind) -> list[dict[str, Any]]:
    observations = [
        dict(prediction) for result in results for prediction in result["predictions"] if prediction["kind"] == kind
    ]
    return sorted(observations, key=_observation_key)


def _fold_summaries(
    results: Sequence[Mapping[str, Any]], kind: TargetKind
) -> tuple[dict[str, dict[str, object]], int, str]:
    folds: dict[str, dict[str, object]] = {}
    candidate_counts: set[int] = set()
    statuses: set[str] = set()
    for result in results:
        if result.get("split") != "cv" or result.get("fold") is None:
            raise ValueError("baseline summaries require grouped CV fold results")
        metrics = result["metrics"].get(kind)
        if metrics is None:
            status = "unsupported_no_fold_positives"
            statuses.add(status)
            folds[str(result["fold"])] = {
                "support": 0,
                "hits@10": None,
                "mrr": None,
                "reference_support": 0,
                "seen_support": 0,
                "unseen_support": 0,
                "status": status,
            }
            continue
        candidate_counts.add(int(metrics["candidates"]))
        statuses.add(str(metrics["metric_status"]))
        folds[str(result["fold"])] = {
            "support": metrics["support"],
            "hits@10": metrics["hits@10"],
            "mrr": metrics["mrr"],
            "reference_support": metrics["reference_support"],
            "seen_support": metrics["seen"]["support"] if metrics["seen"] else 0,
            "unseen_support": metrics["unseen"]["support"] if metrics["unseen"] else 0,
            "status": metrics["metric_status"],
        }
    if len(candidate_counts) > 1:
        raise ValueError(f"candidate universe changed across folds for {kind}")
    candidates = candidate_counts.pop() if candidate_counts else 0
    if statuses == {"supported"}:
        status = "supported"
    elif len(statuses) == 1:
        status = next(iter(statuses))
    else:
        status = "partially_unsupported"
    return folds, candidates, status


def summarize_grouped_cv(
    fold_results: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    group_sizes: Mapping[str, int],
    split_id: str | None = None,
    bootstrap_iterations: int = 2000,
    bootstrap_seed: int = 20261120,
) -> dict[str, Any]:
    """Aggregate any aligned method set against its identical frequency observations."""
    method_names = tuple(fold_results)
    grouped = _validate_observations(fold_results)
    methods: dict[str, Any] = {}
    frequency_floor: dict[str, Any] = {}
    near_ceiling: dict[str, Any] = {}
    unsupported: dict[str, object] = {}
    for kind in TARGET_KINDS:
        reference = grouped[kind]
        reference_folds, reference_candidates, reference_status = _fold_summaries(fold_results["frequency"], kind)
        if not reference:
            unsupported[kind] = {
                "status": "unsupported_no_fold_positives",
                "pooled": False,
                "per_fold": reference_folds,
            }
            continue
        supported_folds = {fold for fold, values in reference_folds.items() if values["status"] == "supported"}
        if reference_status.startswith("unsupported_") or not supported_folds:
            unsupported[kind] = {
                "status": reference_status,
                "pooled": False,
                "candidate_count": reference_candidates,
                "per_fold": reference_folds,
            }
            continue
        reference = [observation for observation in reference if str(observation["fold"]) in supported_folds]
        if reference_status == "partially_unsupported":
            unsupported[kind] = {
                "status": reference_status,
                "pooled": "supported_folds_only",
                "per_fold": reference_folds,
            }
        kind_methods: dict[str, Any] = {}
        for method_index, method in enumerate(method_names):
            observations = [
                observation
                for observation in _method_observations(fold_results[method], kind)
                if str(observation["fold"]) in supported_folds
            ]
            folds, candidates, status = _fold_summaries(fold_results[method], kind)
            if candidates != reference_candidates or status != reference_status:
                raise ValueError(f"fold support status differs for {method}/{kind}")
            clusters = [str(observation["group_id"]) for observation in observations]
            intervals = {
                metric: cluster_bootstrap_ci(
                    _values([int(observation["rank"]) for observation in observations], metric),
                    clusters,
                    iterations=bootstrap_iterations,
                    seed=bootstrap_seed + method_index * 1000 + TARGET_KINDS.index(kind) * 100 + METRICS.index(metric),
                )
                for metric in METRICS
            }
            paired = {}
            for metric_index, metric in enumerate(METRICS):
                if method == "frequency":
                    paired[metric] = {
                        "difference": 0.0,
                        "ci": {"lower": 0.0, "upper": 0.0},
                        "ci_excludes_zero": False,
                        "above_frequency": False,
                        "below_frequency": False,
                    }
                    continue
                differences = [
                    _metric(int(observation["rank"]), metric) - _metric(int(baseline["rank"]), metric)
                    for observation, baseline in zip(observations, reference, strict=True)
                ]
                paired[metric] = paired_difference_ci(
                    differences,
                    clusters,
                    iterations=bootstrap_iterations,
                    seed=bootstrap_seed + method_index * 1000 + TARGET_KINDS.index(kind) * 100 + metric_index,
                )
            # Seen/unseen strata are descriptive point estimates, not additional selection claims.
            seen = [observation for observation in observations if observation["seen_in_reference"]]
            unseen = [observation for observation in observations if not observation["seen_in_reference"]]
            kind_methods[method] = {
                "status": status,
                **_point_metrics(observations),
                "ci": intervals,
                "candidate_count": candidates,
                "effective_hits_k": min(10, candidates),
                **_weighted_metrics(observations, group_sizes),
                "paired_vs_frequency": paired,
                "seen": _point_metrics(seen) if seen else None,
                "unseen": _point_metrics(unseen) if unseen else None,
                "per_fold": folds,
            }
        methods[kind] = kind_methods
        floor = kind_methods["frequency"]
        frequency_floor[kind] = floor
        near_ceiling[kind] = {
            "frequency_hits@10_at_least_0.9": bool(floor["hits@10"] >= NEAR_CEILING_HITS10),
            "interpretation": "use MRR and Hits@1 for gains when near ceiling",
        }
    return {
        "protocol": "masked_profile_v2",
        "selection_mode": "grouped_kfold_cv",
        "split_id": split_id,
        "test_consulted": False,
        "stats": {
            "bootstrap_ci": True,
            "bootstrap_unit": "clinical_group",
            "bootstrap_iterations": bootstrap_iterations,
            "bootstrap_seed": bootstrap_seed,
            "paired_vs_frequency": True,
            "primary_metric": "hits@10",
            "secondary_metric": "mrr",
            "above_frequency_rule": "paired cluster bootstrap CI lower bound > 0",
        },
        "methods": methods,
        "frequency_floor": frequency_floor,
        "near_ceiling": near_ceiling,
        "unsupported": unsupported,
    }


def summarize_baseline_cv(
    fold_results: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    group_sizes: Mapping[str, int],
    split_id: str | None = None,
    bootstrap_iterations: int = 2000,
    bootstrap_seed: int = 20261120,
) -> dict[str, Any]:
    """Preserve the original four-baseline contract over the generic summarizer."""
    if set(fold_results) != set(BASELINE_METHODS):
        raise ValueError("exactly frequency, cooccurrence, nearest, and kernel results are required")
    ordered = {method: fold_results[method] for method in BASELINE_METHODS}
    return summarize_grouped_cv(
        ordered,
        group_sizes=group_sizes,
        split_id=split_id,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_seed=bootstrap_seed,
    )


def evaluate_baseline_cv(
    statements: Sequence[ClinicalStatement],
    candidates: Mapping[TargetKind, Sequence[str]],
    *,
    folds: Sequence[int],
    group_sizes: Mapping[str, int],
    split_id: str | None = None,
    regularization: float = 1.0,
    bootstrap_iterations: int = 2000,
    bootstrap_seed: int = 20261120,
) -> dict[str, Any]:
    """Run four preregistered baseline families through the generic evaluator."""
    if any(statement.split == "test" for statement in statements):
        raise ValueError("baseline CV forbids final-test statements")
    if not folds or len(set(folds)) != len(folds) or any(fold < 0 for fold in folds):
        raise ValueError("baseline folds must be unique nonnegative integers")
    fold_results: dict[str, list[dict[str, Any]]] = {method: [] for method in BASELINE_METHODS}
    for method in BASELINE_METHODS:
        for fold in folds:
            result = evaluate_masked_profiles(
                statements,
                candidates,
                split="cv",
                fold=fold,
                model_by_kind=dict.fromkeys(TARGET_KINDS, method),
                regularization=regularization,
                frequency_weight=1.0 if method == "cooccurrence" else 0.0,
                group_sizes=group_sizes,
                train_splits=("train", "train_only", "cv"),
            )
            fold_results[method].append(result)
    summary = summarize_baseline_cv(
        fold_results,
        group_sizes=group_sizes,
        split_id=split_id,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_seed=bootstrap_seed,
    )
    return {**summary, "fold_results": fold_results}


__all__ = [
    "BASELINE_METHODS",
    "METRICS",
    "NEAR_CEILING_HITS10",
    "clinical_group_sizes",
    "cluster_bootstrap_ci",
    "evaluate_baseline_cv",
    "paired_difference_ci",
    "summarize_baseline_cv",
    "summarize_grouped_cv",
]
