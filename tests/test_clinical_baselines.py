from __future__ import annotations

import copy
import json

import pytest

from ced.model.clinical_baselines import (
    BASELINE_METHODS,
    clinical_group_sizes,
    cluster_bootstrap_ci,
    evaluate_baseline_cv,
    paired_difference_ci,
    summarize_baseline_cv,
)
from ced.model.clinical_profile import ClinicalStatement, TargetKind


def row(
    group: str,
    split: str,
    object_id: str,
    identifier: str,
    *,
    fold: int | None = None,
    study_size: float | None = None,
    nested_study_size: float | None = None,
) -> ClinicalStatement:
    attributes: dict[str, object] = {}
    if study_size is not None:
        attributes["study_size"] = study_size
    if nested_study_size is not None:
        attributes["has_supporting_studies"] = {"PMCID:PMC1": {"study_size": nested_study_size}}
    return ClinicalStatement(
        group,
        split,
        group,
        "biolink:has_phenotype",
        object_id,
        identifier,
        json.dumps(attributes),
        "{}",
        fold,
    )


def fixture() -> tuple[list[ClinicalStatement], dict[TargetKind, tuple[str, ...]], dict[str, int]]:
    rows = [
        row("CED:Family_1", "cv", "HP:A", "a", fold=0),
        row("CED:Family_2", "cv", "HP:B", "b", fold=1),
        row("CED:Family_3", "train_only", "HP:C", "c"),
        row("CED:Family_4", "train_only", "HP:A", "a-reference"),
    ]
    candidates: dict[TargetKind, tuple[str, ...]] = {
        "phenotype": ("HP:A", "HP:B", "HP:C", *(f"HP:Unused:{index}" for index in range(9)))
    }
    return rows, candidates, {"CED:Family_1": 10, "CED:Family_2": 20, "CED:Family_3": 5, "CED:Family_4": 5}


def test_cluster_bootstrap_is_deterministic_and_paired_ci_controls_claims() -> None:
    values = [0.0, 1.0] * 12
    clusters = [f"CED:Family_{index}" for index in range(len(values))]
    first = cluster_bootstrap_ci(values, clusters, iterations=200, seed=7)
    assert first == cluster_bootstrap_ci(values, clusters, iterations=200, seed=7)
    assert 0 <= first["lower"] <= first["upper"] <= 1
    positive = paired_difference_ci([1.0] * 20, clusters[:20], iterations=200, seed=7)
    assert positive["above_frequency"] is True
    assert positive["ci_excludes_zero"] is True
    mixed = paired_difference_ci([1.0, -1.0] * 10, clusters[:20], iterations=200, seed=7)
    assert mixed["ci_excludes_zero"] is False
    assert mixed["above_frequency"] is False
    negative = paired_difference_ci([-1.0] * 20, clusters[:20], iterations=200, seed=7)
    assert negative["below_frequency"] is True
    assert negative["above_frequency"] is False


def test_bootstrap_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="iterations"):
        cluster_bootstrap_ci([1.0], ["a"], iterations=0)
    with pytest.raises(ValueError, match="nonempty and aligned"):
        cluster_bootstrap_ci([], [])
    with pytest.raises(ValueError, match="nonempty and aligned"):
        cluster_bootstrap_ci([1.0], [])
    with pytest.raises(ValueError, match="finite"):
        cluster_bootstrap_ci([float("nan")], ["a"])
    with pytest.raises(ValueError, match="clusters"):
        cluster_bootstrap_ci([1.0], [""])
    with pytest.raises(ValueError, match="nonempty"):
        paired_difference_ci([], [])


def test_four_baselines_share_oof_targets_and_report_frequency_floor() -> None:
    rows, candidates, sizes = fixture()
    result = evaluate_baseline_cv(
        rows,
        candidates,
        folds=(0, 1),
        group_sizes=sizes,
        split_id="split-fixture",
        bootstrap_iterations=40,
        bootstrap_seed=11,
    )
    assert result["protocol"] == "masked_profile_v2"
    assert result["selection_mode"] == "grouped_kfold_cv"
    assert result["split_id"] == "split-fixture"
    assert result["test_consulted"] is False
    assert set(result["methods"]) == {"phenotype"}
    assert set(result["methods"]["phenotype"]) == set(BASELINE_METHODS)
    assert set(result["unsupported"]) == {"mutation", "treatment", "location"}
    assert all(value["pooled"] is False for value in result["unsupported"].values())
    assert result["stats"]["bootstrap_ci"] is True
    assert result["stats"]["paired_vs_frequency"] is True
    assert result["frequency_floor"]["phenotype"]["support"] == 2
    for method in BASELINE_METHODS:
        metrics = result["methods"]["phenotype"][method]
        assert metrics["support"] == 2
        assert metrics["candidate_count"] == 12
        assert metrics["effective_hits_k"] == 10
        assert metrics["seen"]["support"] == 1
        assert metrics["unseen"]["support"] == 1
        assert metrics["per_fold"]["0"]["support"] == 1
        assert metrics["per_fold"]["1"]["support"] == 1
        assert metrics["per_fold"]["0"]["seen_support"] == 1
        assert metrics["per_fold"]["1"]["unseen_support"] == 1
        assert set(metrics["ci"]) == {"hits@1", "hits@3", "hits@10", "mrr"}
        if method == "frequency":
            assert metrics["paired_vs_frequency"]["hits@10"]["above_frequency"] is False
            assert metrics["paired_vs_frequency"]["hits@10"]["difference"] == 0
        assert len(result["fold_results"][method]) == 2
    nearest = result["methods"]["phenotype"]["nearest"]
    observations = [prediction for fold in result["fold_results"]["nearest"] for prediction in fold["predictions"]]
    means = {
        group: sum(prediction["rank"] <= 1 for prediction in observations if prediction["group_id"] == group)
        for group in ("CED:Family_1", "CED:Family_2")
    }
    expected = (means["CED:Family_1"] * 10 + means["CED:Family_2"] * 20) / 30
    assert nearest["family_size_weighted"]["hits@1"] == pytest.approx(expected)
    assert nearest["group_mean"]["hits@1"] == pytest.approx((means["CED:Family_1"] + means["CED:Family_2"]) / 2)


def test_summary_rejects_misaligned_or_duplicate_evidence() -> None:
    rows, candidates, sizes = fixture()
    result = evaluate_baseline_cv(rows, candidates, folds=(0, 1), group_sizes=sizes, bootstrap_iterations=10)
    fold_results = result["fold_results"]
    missing = dict(fold_results)
    del missing["kernel"]
    with pytest.raises(ValueError, match="exactly frequency"):
        summarize_baseline_cv(missing, group_sizes=sizes, bootstrap_iterations=10)
    changed = copy.deepcopy(fold_results)
    changed["nearest"][0]["predictions"][0]["object"] = "HP:Changed"
    with pytest.raises(ValueError, match="target identity differs"):
        summarize_baseline_cv(changed, group_sizes=sizes, bootstrap_iterations=10)
    changed = copy.deepcopy(fold_results)
    changed["nearest"][0]["predictions"][0]["frequency_rank"] = 99
    with pytest.raises(ValueError, match="frequency floor differs"):
        summarize_baseline_cv(changed, group_sizes=sizes, bootstrap_iterations=10)
    changed = copy.deepcopy(fold_results)
    changed["frequency"][0]["predictions"].append(changed["frequency"][0]["predictions"][0])
    with pytest.raises(ValueError, match="duplicate out-of-fold targets"):
        summarize_baseline_cv(changed, group_sizes=sizes, bootstrap_iterations=10)


def test_baseline_cv_forbids_test_and_missing_group_sizes() -> None:
    rows, candidates, sizes = fixture()
    with pytest.raises(ValueError, match="forbids final-test"):
        evaluate_baseline_cv(
            [row("CED:Family_9", "test", "HP:Secret", "secret"), *rows],
            candidates,
            folds=(0, 1),
            group_sizes=sizes,
            bootstrap_iterations=10,
        )
    with pytest.raises(ValueError, match="missing clinical group sizes"):
        evaluate_baseline_cv(
            rows,
            candidates,
            folds=(0, 1),
            group_sizes={"CED:Family_1": 10},
            bootstrap_iterations=10,
        )
    with pytest.raises(ValueError, match="unique nonnegative"):
        evaluate_baseline_cv(rows, candidates, folds=(0, 0), group_sizes=sizes, bootstrap_iterations=10)


def test_small_candidate_universe_is_unsupported_and_not_pooled() -> None:
    rows, candidates, sizes = fixture()
    candidates["phenotype"] = candidates["phenotype"][:3]
    result = evaluate_baseline_cv(rows, candidates, folds=(0, 1), group_sizes=sizes, bootstrap_iterations=10)
    assert result["methods"] == {}
    assert result["frequency_floor"] == {}
    phenotype = result["unsupported"]["phenotype"]
    assert phenotype["status"] == "unsupported_small_candidate_universe"
    assert phenotype["pooled"] is False
    assert all(values["status"] == "unsupported_small_candidate_universe" for values in phenotype["per_fold"].values())


def test_missing_kind_fold_is_partial_and_only_supported_fold_is_pooled() -> None:
    rows, candidates, sizes = fixture()
    rows[0] = ClinicalStatement(**{**rows[0].__dict__, "predicate": "ced:has_mutation", "object": "VAR:A"})
    candidates["mutation"] = ("VAR:A", *(f"VAR:Unused:{index}" for index in range(11)))
    result = evaluate_baseline_cv(rows, candidates, folds=(0, 1), group_sizes=sizes, bootstrap_iterations=10)
    assert set(result["methods"]) == {"phenotype"}
    metrics = result["methods"]["phenotype"]["frequency"]
    assert metrics["status"] == "partially_unsupported"
    assert metrics["support"] == 1
    assert metrics["per_fold"]["0"]["support"] == 0
    assert metrics["per_fold"]["0"]["hits@10"] is None
    assert metrics["per_fold"]["0"]["mrr"] is None
    assert metrics["per_fold"]["0"]["status"] == "unsupported_no_fold_positives"
    assert result["unsupported"]["phenotype"]["pooled"] == "supported_folds_only"
    assert result["unsupported"]["mutation"]["pooled"] is False


def test_clinical_group_sizes_use_reported_denominators_and_fail_closed() -> None:
    rows = [
        row("CED:Family_1", "cv", "HP:A", "a", fold=0, study_size=8),
        row("CED:Family_1", "cv", "HP:B", "b", fold=0, nested_study_size=8),
        row("CED:Case_Report_PMC1", "cv", "HP:C", "c", fold=0, study_size=1),
    ]
    assert clinical_group_sizes(rows) == {"CED:Case_Report_PMC1": 1, "CED:Family_1": 8}
    with pytest.raises(ValueError, match="missing reported clinical group sizes"):
        clinical_group_sizes([row("CED:Family_1", "cv", "HP:A", "a", fold=0)])
    with pytest.raises(ValueError, match="positive integer"):
        clinical_group_sizes([row("CED:Family_1", "cv", "HP:A", "a", fold=0, study_size=2.5)])
    with pytest.raises(ValueError, match="conflicting study_size evidence"):
        clinical_group_sizes([row("CED:Family_1", "cv", "HP:A", "a", fold=0, study_size=8, nested_study_size=9)])
