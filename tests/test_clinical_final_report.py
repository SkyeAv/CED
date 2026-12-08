from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from ced.model.clinical_baselines import METRICS, clinical_group_sizes
from ced.model.clinical_final import (
    FinalTestSentinel,
    build_final_report,
    evaluate_frozen_final,
    guarded_test_read,
    load_final_sentinel,
    reproduce_frozen_cv,
)
from ced.model.clinical_profile import TARGET_KINDS, ClinicalStatement, TargetKind, evaluate_masked_profiles
from ced.model.clinical_split import (
    BURNED_GROUPS,
    NEW_CASE_REPORTS,
    SEALED_TEST_GROUPS,
    ClinicalSplitManifest,
    GroupAssignment,
    KindSupport,
)


def _manifest() -> ClinicalSplitManifest:
    test = ["CED:Family_2", "CED:Case_Report_PMC9450549"]
    cv_families = ["CED:Family_1", "CED:Family_3", "CED:Family_4"]
    cv_cases = list(NEW_CASE_REPORTS[:3])
    groups = [
        GroupAssignment(group=group, kind="family" if "Family" in group else "case_report", split="test")
        for group in test
    ]
    groups += [
        GroupAssignment(
            group=group,
            kind="family" if "Family" in group else "case_report",
            split="cv",
            fold=index % 3,
        )
        for index, group in enumerate([*cv_families, *cv_cases])
    ]
    groups += [
        GroupAssignment(group=group, kind="family" if "Family" in group else "case_report", split="train_only")
        for group in SEALED_TEST_GROUPS
    ]
    manifest = ClinicalSplitManifest(
        split_id="0" * 64,
        snapshot_id="1" * 64,
        snapshot_manifest_sha256="2" * 64,
        dataset_id="3" * 64,
        dataset_manifest_sha256="4" * 64,
        clinical_census_sha256="5" * 64,
        topology_config_sha256="6" * 64,
        clinical_groups=len(groups),
        assignment_rule="synthetic frozen test",
        burned_groups=list(BURNED_GROUPS),
        new_case_reports=list(NEW_CASE_REPORTS),
        cv_folds=3,
        groups=groups,
        kind_support={
            kind: KindSupport(test=2, train=8, folds=[2, 2, 2], train_folds=[6, 6, 6]) for kind in TARGET_KINDS
        },
        canonical_sha256="0" * 64,
    )
    canonical = hashlib.sha256(manifest.canonical_payload().encode()).hexdigest()
    return manifest.model_copy(update={"split_id": canonical, "canonical_sha256": canonical})


def _row(
    group: str,
    split: str,
    kind: str,
    value: str,
    statement_id: str,
    *,
    fold: int | None = None,
    effect_size: float | None = None,
) -> ClinicalStatement:
    predicates = {
        "phenotype": "biolink:has_phenotype",
        "mutation": "biolink:has_sequence_variant",
        "location": "biolink:location_of",
        "treatment": "biolink:applied_to_treat",
    }
    attributes: dict[str, Any] = {"study_size": 8}
    if effect_size is not None:
        attributes |= {"effect_size": effect_size, "effect_type": "prevalence"}
    return ClinicalStatement(
        group,
        split,
        value if kind == "treatment" else group,
        predicates[kind],
        "MONDO:0007542" if kind == "treatment" else value,
        statement_id,
        json.dumps(attributes, sort_keys=True),
        json.dumps({"population_context_qualifier": [group]}) if kind == "treatment" else "{}",
        fold,
    )


def _group_rows(
    group: str, split: str, suffix: str, fold: int | None = None, *, effect: bool = False
) -> list[ClinicalStatement]:
    return [
        _row(
            group,
            split,
            "phenotype",
            f"HP:{suffix}",
            f"{split}-{suffix}-p",
            fold=fold,
            effect_size=(0.5 if split == "test" else 0.25 if suffix == "A" else 0.75) if effect else None,
        ),
        _row(group, split, "mutation", f"VAR:{suffix}", f"{split}-{suffix}-m", fold=fold),
        _row(group, split, "location", f"GEO:{suffix}", f"{split}-{suffix}-l", fold=fold),
        _row(group, split, "treatment", f"DRUG:{suffix}", f"{split}-{suffix}-t", fold=fold),
        _row(group, split, "phenotype", "HP:Shared", f"{split}-{suffix}-ps", fold=fold),
        _row(group, split, "treatment", "DRUG:Shared", f"{split}-{suffix}-ts", fold=fold),
    ]


def _statements() -> list[ClinicalStatement]:
    rows = []
    for index, entry in enumerate(_manifest().groups):
        if entry.split == "test":
            suffix = "X" if entry.group == "CED:Family_2" else "Y"
            rows.extend(_group_rows(entry.group, "test", suffix, effect=entry.group == "CED:Family_2"))
        else:
            suffix = "A" if index % 2 else "B"
            rows.extend(_group_rows(entry.group, entry.split, suffix, entry.fold, effect=True))
    return rows


def _candidates() -> dict[TargetKind, tuple[str, ...]]:
    prefixes: dict[TargetKind, str] = {"phenotype": "HP", "mutation": "VAR", "location": "GEO", "treatment": "DRUG"}
    return {
        kind: tuple(
            sorted(
                {f"{prefix}:{value}" for value in ("A", "B", "X", "Y", "Shared")}
                | {f"{prefix}:C{index}" for index in range(8)}
            )
        )
        for kind, prefix in prefixes.items()
    }


def _methods() -> dict[TargetKind, str]:
    methods: dict[TargetKind, str] = dict.fromkeys(TARGET_KINDS, "frequency")
    methods["treatment"] = "cooccurrence"
    return methods


def _sentinel() -> FinalTestSentinel:
    return FinalTestSentinel(
        started_at_utc=datetime(2026, 12, 8, tzinfo=UTC),
        selection_sha256="a" * 64,
        split_manifest_sha256="b" * 64,
        cv_reproduction_sha256="c" * 64,
        freeze_sha256="d" * 64,
    )


def test_one_shot_sentinel_precedes_read_and_second_configuration_fails(tmp_path: Path) -> None:
    """The only test loader must observe an existing sentinel, and every later attempt must fail closed."""
    path = tmp_path / "final-sentinel.json"
    events: list[str] = []
    row = _row("CED:Family_2", "test", "phenotype", "HP:X", "test-x")

    def read() -> list[ClinicalStatement]:
        assert load_final_sentinel(path).selection_sha256 == "a" * 64
        events.append("read")
        return [row]

    rows = guarded_test_read(
        path,
        selection_sha256="a" * 64,
        split_manifest_sha256="b" * 64,
        cv_reproduction_sha256="c" * 64,
        freeze_sha256="d" * 64,
        read=read,
        now=lambda: datetime(2026, 12, 8, tzinfo=UTC),
    )
    assert rows == [row]
    assert events == ["read"]

    def forbidden_read() -> list[ClinicalStatement]:
        events.append("forbidden")
        return []

    with pytest.raises(FileExistsError, match="already started"):
        guarded_test_read(
            path,
            selection_sha256="e" * 64,
            split_manifest_sha256="b" * 64,
            cv_reproduction_sha256="c" * 64,
            freeze_sha256="d" * 64,
            read=forbidden_read,
        )
    assert events == ["read"]


def test_exact_frozen_cv_reproduction_and_tamper_detection() -> None:
    """Mixed final methods must reproduce each frozen per-kind fold result and reject changed observations."""
    rows = _statements()
    candidates = _candidates()
    methods = _methods()
    group_sizes = clinical_group_sizes(rows)
    baseline_folds = {}
    for method in set(methods.values()):
        baseline_folds[method] = [
            evaluate_masked_profiles(
                rows,
                candidates,
                split="cv",
                fold=fold,
                model_by_kind=dict.fromkeys(TARGET_KINDS, method),
                regularization=1.0,
                frequency_weight=1.0 if method == "cooccurrence" else 0.0,
                group_sizes=group_sizes,
                train_splits=("train", "train_only", "cv"),
            )
            for fold in range(3)
        ]
    controls = reproduce_frozen_cv(
        rows,
        candidates,
        methods=methods,
        baseline_folds=baseline_folds,
        folds=(0, 1, 2),
        group_sizes=group_sizes,
        regularization=1.0,
    )
    assert len(controls) == 3
    reordered = {method: list(reversed(folds)) for method, folds in baseline_folds.items()}
    assert (
        len(
            reproduce_frozen_cv(
                rows,
                candidates,
                methods=methods,
                baseline_folds=reordered,
                folds=(0, 1, 2),
                group_sizes=group_sizes,
                regularization=1.0,
            )
        )
        == 3
    )
    tampered = copy.deepcopy(baseline_folds)
    tampered["frequency"][0]["predictions"][0]["rank"] += 1
    with pytest.raises(ValueError, match="frozen CV"):
        reproduce_frozen_cv(
            rows,
            candidates,
            methods=methods,
            baseline_folds=tampered,
            folds=(0, 1, 2),
            group_sizes=group_sizes,
            regularization=1.0,
        )
    metric_tampered = copy.deepcopy(baseline_folds)
    metric_tampered["frequency"][0]["metrics"]["phenotype"]["hits@10"] += 0.01
    with pytest.raises(ValueError, match="frozen CV metrics"):
        reproduce_frozen_cv(
            rows,
            candidates,
            methods=methods,
            baseline_folds=metric_tampered,
            folds=(0, 1, 2),
            group_sizes=group_sizes,
            regularization=1.0,
        )


@pytest.fixture(scope="module")
def final_kwargs() -> dict[str, Any]:
    rows = _statements()
    methods = _methods()
    selected, baseline, fraction = evaluate_frozen_final(
        rows,
        _candidates(),
        methods=methods,
        group_sizes=clinical_group_sizes(rows),
        regularization=1.0,
        fraction_neighbors=1,
    )
    test_rows = [row for row in rows if row.split == "test"]
    return {
        "manifest": _manifest(),
        "methods": methods,
        "selected": selected,
        "baseline": baseline,
        "fraction": fraction,
        "group_sizes": clinical_group_sizes(rows),
        "test_statement_rows_read": len(test_rows),
        "group_statement_counts": dict(Counter(row.group_id for row in test_rows)),
        "sentinel": _sentinel(),
        "input_artifacts": {"selection": "a" * 64},
        "input_views": {"pruning": {"adopted": False, "view": None}},
        "bootstrap_iterations": 200,
        "bootstrap_seed": 20261208,
        "confidence": 0.95,
    }


def test_final_report_schema_statistics_provenance_and_fraction(final_kwargs: dict[str, Any]) -> None:
    """The report must retain per-kind uncertainty and error analysis without a pooled headline."""
    report = build_final_report(**cast(Any, final_kwargs))
    assert report["protocol"] == "masked_profile_v2"
    assert report["one_shot"] is True
    assert report["burned_groups_evaluated"] == 0
    assert report["test_groups_evaluated"] == 2
    assert report["sealed_baseline_artifact_read_for_tuning"] is False
    assert set(report["per_kind"]) == set(TARGET_KINDS)
    assert len(report["test_group_provenance"]) == 2
    assert {row["provenance"] for row in report["test_group_provenance"]} == {
        "prior_train_reference",
        "new_case_report",
    }
    assert all(row["family_size"] == 8 for row in report["test_group_provenance"])
    for kind, values in report["per_kind"].items():
        assert values["candidate_count"] >= values["effective_hits_k"]
        assert values["support"] > 0
        assert set(values["metrics"]) == set(METRICS)
        for metric in METRICS:
            assert 0 <= values["metrics"][metric]["ci"]["lower"] <= values["metrics"][metric]["ci"]["upper"] <= 1
            paired = values["paired_vs_frequency"][metric]
            assert (metric in values["above_frequency_claims"]) == paired["above_frequency"]
        assert values["family_size_weighted"]
        assert values["per_group"]
        assert values["error_analysis"]["near_ceiling"] == (kind == "mutation")
    fraction = report["fraction_target"]
    assert fraction["status"] == "evaluated"
    assert fraction["metrics"]["support"] == 1
    assert 0 <= fraction["metrics"]["mae"] <= 1
    assert 0 <= fraction["metrics"]["train_mean_baseline_mae"] <= 1
    assert "train_mean_baseline_mae_ci" in fraction["metrics"]
    unsupported = build_final_report(**cast(Any, final_kwargs | {"fraction": None}))
    assert unsupported["fraction_target"]["status"] == "unsupported_no_test_fraction_targets"


def test_final_report_rejects_burned_groups_and_pair_drift(final_kwargs: dict[str, Any]) -> None:
    """Burned-group or frequency-pair drift must invalidate the report instead of producing a claim."""
    burned = copy.deepcopy(final_kwargs)
    burned["selected"]["predictions"][0]["group_id"] = "CED:Family_24"
    with pytest.raises(ValueError, match="allowed non-burned"):
        build_final_report(**cast(Any, burned))
    drifted = copy.deepcopy(final_kwargs)
    drifted["baseline"]["predictions"][0]["rank"] += 1
    with pytest.raises(ValueError, match="frequency pairing"):
        build_final_report(**cast(Any, drifted))


def test_final_driver_has_no_sealed_artifact_path() -> None:
    """The one-shot implementation must not open or hash the historical sealed report."""
    paths = (
        Path("scripts/run_clinical_final_report.py"),
        Path("src/ced/model/clinical_final.py"),
        Path("src/ced/model/clinical_profile.py"),
        Path("src/ced/model/clinical_baselines.py"),
        Path("src/ced/model/clinical_fraction.py"),
        Path("src/ced/model/clinical_split.py"),
    )
    for path in paths:
        assert "clinical-profile-test.json" not in path.read_text(encoding="utf-8")
