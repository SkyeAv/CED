"""Clinical split registry: burned groups, stratified final test, grouped CV folds."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ced.model.clinical_census import (
    ClinicalCensusReport,
    GroupPredicateCensus,
    KindClass,
    PredicateCensus,
    TargetKind,
)
from ced.model.clinical_split import (
    BURNED_GROUPS,
    MAX_TEST_GROUPS,
    MIN_CV_FOLDS,
    NEW_CASE_REPORTS,
    SEALED_TEST_GROUPS,
    ClinicalSplitManifest,
    GroupKind,
    StartSentinel,
    _assign_folds,
    _select_test_groups,
    build_split_manifest,
    clinical_group_kind,
    load_frozen_manifest,
    load_start_sentinel,
    read_test_groups_guarded,
    write_frozen_manifest,
    write_start_sentinel,
)

FAMILIES = [
    "CED:Family_5",
    "CED:Family_6",
    "CED:Family_15",
    "CED:Family_17",
    "CED:Family_24",
    "CED:Family_1",
    "CED:Family_2",
    "CED:Family_3",
]
REPORTS = [
    "CED:Case_Report_PMC11978542",
    "CED:Case_Report_PMC5902284",
    "CED:Case_Report_PMC8984528",
    "CED:Case_Report_PMC2719210",
    "CED:Case_Report_PMC5334020",
    "CED:Case_Report_PMC5549422",
    "CED:Case_Report_PMC7208356",
    "CED:Case_Report_PMC8076616",
    *NEW_CASE_REPORTS,
]
POPULATION = FAMILIES + REPORTS
DATASET_ID = "d" * 64
DATASET_MANIFEST_SHA256 = "e" * 64
CLINICAL_CENSUS_SHA256 = "c" * 64
TOPOLOGY_CONFIG_SHA256 = "f" * 64


def _census_entry(
    predicate: str,
    kind_class: KindClass,
    target_kind: TargetKind | None,
    rankable: bool,
    statements: dict[str, int],
) -> PredicateCensus:
    return PredicateCensus(
        canonical_predicate=predicate,
        kind_class=kind_class,
        target_kind=target_kind,
        rankable=rankable,
        curated_lines=0,
        snapshot_statements=0,
        clinical_statements=sum(statements.values()),
        target_units=sum(statements.values()),
        candidate_universe_size=10,
        family_groups=0,
        case_report_groups=0,
        groups_without_statement=0,
        observed_zero_statements=0,
        supported_quantity_statements=0,
        derived_quantity_statements=0,
        unsupported_quantity_statements=0,
        missing_quantity_statements=0,
        supported_quantity_records=0,
        derived_quantity_records=0,
        missing_identity_lineage_statements=0,
        groups={
            group: GroupPredicateCensus(
                statements=count,
                distinct_objects=count,
                positive_objects=count,
                observed_zero_statements=0,
                quantities=[],
            )
            for group, count in statements.items()
        },
        objects={},
    )


def build_census() -> ClinicalCensusReport:
    return ClinicalCensusReport(
        generated_at=datetime(2026, 11, 20, tzinfo=UTC),
        snapshot_id="b" * 64,
        snapshot_manifest_sha256="a" * 64,
        clinical_groups=len(POPULATION),
        clinical_statements=999,
        group_target_kinds=["location", "mutation", "phenotype", "treatment"],
        target_units_by_kind={"location": 19, "mutation": 16, "phenotype": 60, "treatment": 12},
        unknown_predicates=[],
        predicates={
            "biolink:has_phenotype": _census_entry(
                "biolink:has_phenotype", "group_target", "phenotype", True, dict.fromkeys(POPULATION, 3)
            ),
            "ced:has_mutation": _census_entry(
                "ced:has_mutation", "group_target", "mutation", True, dict.fromkeys(FAMILIES, 2)
            ),
            "biolink:applied_to_treat": _census_entry(
                "biolink:applied_to_treat", "group_target", "treatment", True, dict.fromkeys(REPORTS, 1)
            ),
            "biolink:location_of": _census_entry(
                "biolink:location_of", "group_target", "location", True, dict.fromkeys(POPULATION, 1)
            ),
            "biolink:affects": _census_entry("biolink:affects", "context", None, False, dict.fromkeys(POPULATION, 1)),
        },
    )


def build_manifest(
    census: ClinicalCensusReport | None = None,
    *,
    dataset_id: str = DATASET_ID,
    clinical_census_sha256: str = CLINICAL_CENSUS_SHA256,
    topology_config_sha256: str = TOPOLOGY_CONFIG_SHA256,
) -> ClinicalSplitManifest:
    return build_split_manifest(
        census or build_census(),
        dataset_id=dataset_id,
        dataset_manifest_sha256=DATASET_MANIFEST_SHA256,
        clinical_census_sha256=clinical_census_sha256,
        topology_config_sha256=topology_config_sha256,
    )


def test_deterministic_build_and_identity_binding() -> None:
    first = build_manifest()
    assert first == build_manifest()
    assert first.split_id == first.canonical_sha256
    assert build_manifest(dataset_id="1" * 64).split_id != first.split_id
    assert build_manifest(clinical_census_sha256="3" * 64).split_id != first.split_id
    assert build_manifest(topology_config_sha256="2" * 64).split_id != first.split_id


def test_burned_groups_never_enter_final_test() -> None:
    manifest = build_manifest()
    assert manifest.burned_groups == list(BURNED_GROUPS)
    assert len(manifest.burned_groups) == 13
    assert not set(manifest.test_groups) & set(BURNED_GROUPS)
    assert set(manifest.new_case_reports) == set(NEW_CASE_REPORTS)
    assert not set(manifest.new_case_reports) & set(BURNED_GROUPS)
    reference_only = {entry.group for entry in manifest.groups if entry.split == "train_only"}
    assert reference_only == set(SEALED_TEST_GROUPS)
    assert not reference_only & {entry.group for entry in manifest.groups if entry.split == "cv"}


def test_test_selection_stratified_and_bounded() -> None:
    manifest = build_manifest()
    assert 1 <= len(manifest.test_groups) <= MAX_TEST_GROUPS
    test_kinds = {clinical_group_kind(group) for group in manifest.test_groups}
    cv_kinds = {clinical_group_kind(entry.group) for entry in manifest.groups if entry.split == "cv"}
    assert test_kinds == cv_kinds == {"family", "case_report"}


def test_cv_folds_disjoint_cover_non_test_and_rankable_support() -> None:
    manifest = build_manifest()
    assert manifest.cv_folds >= MIN_CV_FOLDS
    cv = [entry for entry in manifest.groups if entry.split == "cv"]
    test = set(manifest.test_groups)
    train_only = {entry.group for entry in manifest.groups if entry.split == "train_only"}
    assert {entry.fold for entry in cv} == set(range(manifest.cv_folds))
    assert len({entry.group for entry in cv} | test | train_only) == len(manifest.groups)
    assert not test & {entry.group for entry in cv}
    assert not train_only & {entry.group for entry in cv}
    assert set(manifest.kind_support) == {"location", "mutation", "phenotype", "treatment"}
    for support in manifest.kind_support.values():
        assert support.test > 0
        assert support.train > 0
        assert len(support.folds) == len(support.train_folds) == manifest.cv_folds
        assert all(fold > 0 for fold in support.folds)
        assert all(fold > 0 for fold in support.train_folds)
        assert all(
            evaluation + training == support.train
            for evaluation, training in zip(support.folds, support.train_folds, strict=True)
        )


def test_observed_zero_rows_do_not_count_as_positive_support() -> None:
    baseline = build_manifest()
    census = build_census()
    group_census = census.predicates["biolink:has_phenotype"].groups["CED:Family_1"]
    group_census.positive_objects = 0
    group_census.observed_zero_statements = group_census.statements
    changed = build_manifest(census)
    before = baseline.kind_support["phenotype"]
    after = changed.kind_support["phenotype"]
    assert before.test + before.train - after.test - after.train == 3


def test_cold_group_and_masked_profile_are_explicit_distinct_protocols() -> None:
    manifest = build_manifest()
    assert manifest.final_test_protocol == "masked_profile"
    assert manifest.model_selection_protocol == "masked_profile"
    assert manifest.background_graph_protocol == "cold_group"
    assert manifest.final_test_protocol != manifest.background_graph_protocol
    assert {entry.split for entry in manifest.groups} == {"test", "cv", "train_only"}


def test_start_sentinel_ordering_before_test_read(tmp_path: Path) -> None:
    manifest = build_manifest()
    manifest_path = tmp_path / "clinical-split-v2-manifest.json"
    sentinel_path = tmp_path / "start-sentinel.json"
    events: list[str] = []
    with pytest.raises(ValueError, match="sentinel missing"):
        read_test_groups_guarded(sentinel_path, manifest, lambda groups: events.append("read"))
    frozen = write_frozen_manifest(
        manifest_path,
        sentinel_path,
        manifest,
        now=lambda: datetime(2026, 11, 20, tzinfo=UTC),
    )
    read_test_groups_guarded(sentinel_path, frozen, lambda groups: events.append("read"))
    assert events == ["read"]
    assert frozen.start_sentinel is not None
    assert frozen.start_sentinel.started_at_utc == datetime(2026, 11, 20, tzinfo=UTC)
    assert load_start_sentinel(sentinel_path, frozen) == frozen.start_sentinel
    before = manifest_path.read_bytes()
    assert write_frozen_manifest(manifest_path, sentinel_path, manifest) == frozen
    assert manifest_path.read_bytes() == before
    changed = manifest.model_copy(update={"split_id": "b" * 64, "canonical_sha256": "b" * 64})
    with pytest.raises(ValueError, match="different frozen split"):
        write_start_sentinel(sentinel_path, changed)
    mismatched = json.loads(sentinel_path.read_text(encoding="utf-8"))
    mismatched["started_at_utc"] = "2026-11-21T00:00:00Z"
    mismatched_path = tmp_path / "mismatched-sentinel.json"
    mismatched_path.write_text(json.dumps(mismatched), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        load_start_sentinel(mismatched_path, frozen)
    sentinel_path.unlink()
    with pytest.raises(ValueError, match="sentinel missing"):
        write_frozen_manifest(manifest_path, sentinel_path, manifest)
    assert not sentinel_path.exists()


def test_frozen_manifest_immutable_changes_require_new_split_id(tmp_path: Path) -> None:
    path = tmp_path / "clinical-split-v2-manifest.json"
    frozen = write_frozen_manifest(path, tmp_path / "sentinel.json", build_manifest())
    assert load_frozen_manifest(path) == frozen
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["assignment_rule"] += " tampered"
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="new split id"):
        load_frozen_manifest(tampered)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["split_id"] = "b" * 64
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="split id and canonical manifest hash differ"):
        load_frozen_manifest(tampered)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["start_sentinel"] = None
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="no embedded start sentinel"):
        load_frozen_manifest(tampered)
    changed_census = build_census()
    changed_census.predicates["biolink:has_phenotype"].groups[FAMILIES[0]].positive_objects = 4
    assert build_manifest(changed_census).split_id != frozen.split_id


def test_test_selection_preserves_cumulative_train_support() -> None:
    families = [f"CED:Family_{index}" for index in range(1, 6)]
    reports = ["CED:Case_Report_PMC1", "CED:Case_Report_PMC2"]
    groups = families + reports
    kinds: dict[str, GroupKind] = {group: clinical_group_kind(group) for group in groups}
    supports = {
        "phenotype": {group: (2 if group in families[:4] else 0) for group in groups},
        "location": dict.fromkeys(groups, 1),
    }
    selected = _select_test_groups(groups, supports, kinds)
    remaining = set(groups) - set(selected)
    assert sum(supports["phenotype"][group] for group in remaining) > 0
    assert sum(supports["phenotype"][group] for group in selected) == 6


def test_manifest_and_population_invariants_fail_closed() -> None:
    manifest = build_manifest()
    payload = manifest.model_dump(mode="json")
    payload["groups"].append(payload["groups"][0])
    with pytest.raises(ValueError, match="incomplete or duplicated"):
        ClinicalSplitManifest.model_validate(payload)
    census = build_census()
    census.clinical_groups += 1
    with pytest.raises(ValueError, match=r"declares.*predicates cover"):
        build_manifest(census)


def test_infeasible_support_fails_explicitly() -> None:
    census = build_census()
    census.predicates["ced:has_mutation"] = _census_entry(
        "ced:has_mutation", "group_target", "mutation", True, dict.fromkeys(FAMILIES[:2], 2)
    )
    census.predicates["ced:has_mutation"].groups = {
        group: group_census
        for group, group_census in census.predicates["ced:has_mutation"].groups.items()
        if group in set(BURNED_GROUPS)
    }
    with pytest.raises(ValueError, match="feasibility failed"):
        build_manifest(census)


def test_fold_assignment_rejects_empty_complementary_training_support() -> None:
    groups = ["CED:Family_1", "CED:Family_2", "CED:Family_3"]
    supports = {"phenotype": dict.fromkeys(groups, 1)}
    kinds: dict[str, GroupKind] = dict.fromkeys(groups, "family")
    arguments = {
        "supports": supports,
        "salt": "salt",
        "kinds": kinds,
        "train_totals": {"phenotype": 3},
    }
    assert _assign_folds(groups, folds=1, **arguments) is None
    assert _assign_folds(groups, folds=3, **arguments) is not None


def test_group_ids_and_sentinel_timezones_are_validated() -> None:
    with pytest.raises(ValueError, match="invalid clinical group ID"):
        clinical_group_kind("not-a-clinical-group")
    with pytest.raises(ValueError, match="timezone-aware UTC"):
        StartSentinel(started_at_utc=datetime(2026, 11, 20), manifest_sha256="a" * 64)


def test_static_firewall_no_old_test_or_old_split_reads() -> None:
    source = (Path(__file__).parents[1] / "src/ced/model/clinical_split.py").read_text(encoding="utf-8")
    assert "clinical-profile-test.json" not in source
    assert "clinical_profile" not in source
    assert ".ced/production" not in source
