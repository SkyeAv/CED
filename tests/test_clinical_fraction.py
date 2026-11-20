from __future__ import annotations

import json

import pytest

from ced.model.clinical_fraction import (
    MaskedFractionRegressor,
    build_fraction_targets,
    evaluate_masked_fractions,
)
from ced.model.clinical_profile import ClinicalStatement, build_targets, profile_features


def row(
    group: str,
    split: str,
    object_id: str,
    identifier: str,
    *,
    effect_size: object = None,
    study_size: object = None,
    nested_study_size: object = None,
    effect_type: str = "fraction",
    section: str | None = None,
    fold: int | None = None,
) -> ClinicalStatement:
    attributes: dict[str, object] = {"effect_type": effect_type}
    if effect_size is not None:
        attributes["effect_size"] = effect_size
    if study_size is not None:
        attributes["study_size"] = study_size
    if nested_study_size is not None:
        attributes["has_supporting_studies"] = {"PMCID:PMC1": {"study_size": nested_study_size}}
    if section is not None:
        attributes["ced_source_config"] = "test.yaml"
        attributes["ced_section_index"] = section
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


def test_fraction_targets_are_positive_family_units_with_derived_counts() -> None:
    rows = [
        row("CED:Family_1", "train", "HP:A", "a", effect_size=0.25, study_size=8),
        row("CED:Family_1", "train", "HP:A", "a-duplicate", effect_size=0.25, nested_study_size=8),
        row("CED:Family_1", "train", "HP:Zero", "zero", effect_size=0, study_size=8),
        row("CED:Family_1", "train", "HP:Odds", "odds", effect_size=2.0, study_size=8, effect_type="odds_ratio"),
        row("CED:Family_1", "train", "HP:Missing", "missing", effect_size=0.25),
        row("CED:Case_Report_PMC1", "train", "HP:Case", "case", effect_size=0.5, study_size=2),
    ]
    targets = build_fraction_targets(rows)
    assert len(targets) == 1
    target = targets[0]
    assert target.value == 0.25
    assert target.study_size == 8
    assert target.affected_count == 2
    assert target.effect_type == "fraction"
    assert target.derived is True
    assert target.statement_ids == ("a", "a-duplicate")
    assert all(value.object != "HP:Zero" for value in build_targets(rows))
    features = profile_features(rows, target.group_id, target.profile_target)
    assert "absent|out|biolink:has_phenotype|HP:Zero" in features
    assert not any("HP:A" in feature for feature in features)


def test_census_compatible_quantities_become_derived_fraction_targets() -> None:
    rows = [
        row(
            "CED:Family_1",
            "train",
            "HP:Compatible",
            "compatible",
            effect_size=0.25,
            study_size=8,
            effect_type="odds_ratio",
        ),
        row(
            "CED:Family_1",
            "train",
            "HP:Untyped",
            "untyped",
            effect_size=0.5,
            study_size=8,
            effect_type="",
        ),
        row(
            "CED:Family_1",
            "train",
            "HP:Incompatible",
            "incompatible",
            effect_size=2.0,
            study_size=8,
            effect_type="odds_ratio",
        ),
    ]
    targets = build_fraction_targets(rows)
    assert [(target.object, target.value, target.effect_type) for target in targets] == [
        ("HP:Compatible", 0.25, "odds_ratio"),
        ("HP:Untyped", 0.5, ""),
    ]
    assert all(target.derived for target in targets)


def test_fraction_quantity_identity_includes_curated_section() -> None:
    rows = [
        row("CED:Family_1", "train", "HP:A", "one", effect_size=0.25, study_size=8, section="1"),
        row("CED:Family_1", "train", "HP:A", "two", effect_size=0.75, study_size=8, section="2"),
        row("CED:Family_1", "train", "HP:A", "three", effect_size=0.25, study_size=8, section="3"),
        row(
            "CED:Family_1",
            "train",
            "HP:A",
            "two-duplicate",
            effect_size=0.75,
            study_size=8,
            section="2",
        ),
    ]
    targets = build_fraction_targets(rows)
    assert [(target.source_section, target.value) for target in targets] == [("1", 0.25), ("2", 0.75)]
    assert targets[0].statement_ids == ("one", "three")
    assert targets[0].lineage == (("test.yaml", "1"), ("test.yaml", "3"))
    assert targets[1].statement_ids == ("two", "two-duplicate")


def test_fraction_conflicts_and_invalid_numbers_fail_closed() -> None:
    rows = [
        row("CED:Family_1", "train", "HP:A", "a", effect_size=0.25, study_size=8),
        row("CED:Family_1", "train", "HP:A", "b", effect_size=0.5, study_size=8),
    ]
    with pytest.raises(ValueError, match="conflicting fraction targets"):
        build_fraction_targets(rows)
    with pytest.raises(ValueError, match="nonnumeric or negative effect_size"):
        build_fraction_targets([row("CED:Family_1", "train", "HP:A", "bad", effect_size="0.5", study_size=8)])
    with pytest.raises(ValueError, match="outside"):
        build_fraction_targets([row("CED:Family_1", "train", "HP:A", "bad", effect_size=1.5, study_size=8)])
    with pytest.raises(ValueError, match="study_size must be positive"):
        build_fraction_targets([row("CED:Family_1", "train", "HP:A", "bad", effect_size=0.5, study_size=0)])
    with pytest.raises(ValueError, match="conflicting study_size evidence"):
        build_fraction_targets(
            [
                row(
                    "CED:Family_1",
                    "train",
                    "HP:A",
                    "conflict-denominator",
                    effect_size=0.5,
                    study_size=8,
                    nested_study_size=9,
                )
            ]
        )
    with pytest.raises(ValueError, match="conflicting fraction targets"):
        build_fraction_targets(
            [
                row("CED:Family_1", "train", "HP:A", "fraction", effect_size=0.5, study_size=8),
                row(
                    "CED:Family_1",
                    "train",
                    "HP:A",
                    "prevalence",
                    effect_size=0.5,
                    study_size=8,
                    effect_type="prevalence",
                ),
            ]
        )


def test_masked_fraction_prediction_and_train_mean_baseline() -> None:
    rows = [
        row("CED:Family_1", "train", "HP:A", "train-a", effect_size=0.25, study_size=8),
        row("CED:Family_1", "train", "HP:Shared", "train-shared"),
        row("CED:Family_2", "train", "HP:B", "train-b", effect_size=0.75, study_size=8),
        row("CED:Family_2", "train", "HP:Other", "train-other"),
        row("CED:Family_3", "validation", "HP:A", "eval-a", effect_size=0.5, study_size=8),
        row("CED:Family_3", "validation", "HP:Shared", "eval-shared"),
        row("CED:Family_3", "validation", "HP:Zero", "eval-zero", effect_size=0, study_size=8),
    ]
    result = evaluate_masked_fractions(rows, split="validation")
    prediction = result["predictions"][0]
    assert prediction["prediction"] == pytest.approx(0.25)
    assert prediction["train_mean_baseline"] == pytest.approx(0.5)
    assert prediction["derived"] is True
    assert result["metrics"]["support"] == 1
    assert result["metrics"]["train_support"] == 2
    assert result["metrics"]["mae"] == pytest.approx(0.25)
    assert result["metrics"]["train_mean_baseline_mae"] == 0
    target = build_fraction_targets([row for row in rows if row.split == "validation"])[0]
    features = profile_features(rows, target.group_id, target.profile_target)
    assert not any("HP:A" in feature for feature in features)
    assert "absent|out|biolink:has_phenotype|HP:Zero" in features


def test_cv_fraction_mean_excludes_evaluated_fold_and_empty_profiles_fall_back() -> None:
    rows = [
        row("CED:Family_1", "cv", "HP:A", "fold-0", effect_size=0.2, study_size=10, fold=0),
        row("CED:Family_2", "cv", "HP:B", "fold-1", effect_size=0.8, study_size=10, fold=1),
        row("CED:Family_3", "train_only", "HP:C", "reference", effect_size=0.4, study_size=10),
    ]
    result = evaluate_masked_fractions(rows, split="cv", fold=1)
    prediction = result["predictions"][0]
    assert prediction["train_mean_baseline"] == pytest.approx(0.3)
    assert prediction["prediction"] == pytest.approx(0.3)
    assert prediction["empty_profile"] is True
    assert prediction["train_mean_fallback"] is True
    assert result["metrics"]["train_support"] == 2
    assert result["metrics"]["mae"] == pytest.approx(0.5)
    assert result["metrics"]["train_mean_baseline_mae"] == pytest.approx(0.5)
    assert result["metrics"]["empty_profile_support"] == 1


def test_fraction_regressor_guards_and_duplicate_invariance() -> None:
    with pytest.raises(ValueError, match="neighbors must be positive"):
        MaskedFractionRegressor(0)
    target = build_fraction_targets([row("CED:Family_1", "train", "HP:A", "a", effect_size=0.5, study_size=4)])[0]
    with pytest.raises(ValueError, match="not fitted"):
        MaskedFractionRegressor().predict([], target)
    with pytest.raises(ValueError, match="at least one train fraction target"):
        MaskedFractionRegressor().fit([])
    rows = [
        row("CED:Family_1", "train", "HP:A", "a", effect_size=0.2, study_size=10),
        row("CED:Family_2", "validation", "HP:A", "b", effect_size=0.4, study_size=10),
    ]
    baseline = evaluate_masked_fractions(rows, split="validation")
    duplicated = [
        ClinicalStatement(**{**statement.__dict__, "statement_id": f"{statement.statement_id}-{copy}"})
        for statement in rows
        for copy in range(3)
    ]
    repeated = evaluate_masked_fractions(duplicated, split="validation")
    assert repeated["metrics"] == baseline["metrics"]
    assert [
        {key: value for key, value in prediction.items() if key != "statement_ids"}
        for prediction in repeated["predictions"]
    ] == [
        {key: value for key, value in prediction.items() if key != "statement_ids"}
        for prediction in baseline["predictions"]
    ]
    with pytest.raises(ValueError, match="no masked affected-fraction targets"):
        evaluate_masked_fractions([rows[0]], split="validation")
