from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ced.kg.adapters.tablassert import PreparedSection
from ced.model.clinical_census import (
    EXPECTED_CURATED_LINES,
    PHENOTYPE,
    TREATMENT,
    assert_expected_curated_counts,
    build_clinical_census,
    curated_tables_digest,
    fraction_compatible,
    raw_curated_predicate_counts,
)

SNAPSHOT = "c" * 64
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _section(
    predicate: str,
    *,
    table: str | None = None,
    section_index: str = "0",
    subject: str = "subject",
    object_id: str = "object",
    population: str | None = None,
    study_size: float | None = None,
    number_of_cases: float | None = None,
) -> PreparedSection:
    annotations = [SimpleNamespace(annotation="ced_predicate", encoding=predicate, method="value")]
    if table is not None:
        annotations.extend(
            [
                SimpleNamespace(annotation="ced_source_config", encoding=table, method="value"),
                SimpleNamespace(annotation="ced_section_index", encoding=section_index, method="value"),
            ]
        )
    for name, value in (("study_size", study_size), ("number_of_cases", number_of_cases)):
        if value is not None:
            annotations.append(SimpleNamespace(annotation=name, encoding=value, method="value"))
    qualifiers = (
        [SimpleNamespace(qualifier="population_context_qualifier", encoding=population, method="value")]
        if population is not None
        else []
    )
    statement = SimpleNamespace(
        subject=SimpleNamespace(encoding=subject, method="value"),
        object=SimpleNamespace(encoding=object_id, method="value"),
        qualifiers=qualifiers,
    )
    return cast(
        PreparedSection,
        SimpleNamespace(tcode=SimpleNamespace(annotations=annotations, statement=statement)),
    )


def _row(
    statement_id: str,
    subject: str,
    predicate: str,
    object_id: str,
    *,
    group: str | None = None,
    attributes: dict[str, object] | None = None,
) -> dict[str, str]:
    qualifiers = {"population_context_qualifier": [group]} if group is not None else {}
    return {
        "id": statement_id,
        "source_id": "ced",
        "subject": subject,
        "predicate": predicate,
        "object": object_id,
        "qualifiers_json": json.dumps(qualifiers),
        "attributes_json": json.dumps(attributes or {}),
    }


def _write_snapshot(root: Path, rows: list[dict[str, str]] | None = None) -> Path:
    snapshot = root / SNAPSHOT
    snapshot.mkdir()
    (snapshot / "manifest.json").write_text(json.dumps({"snapshot_hash": SNAPSHOT}), encoding="utf-8")
    if rows is None:
        rows = [
            _row("p0", "CED:Family_1", PHENOTYPE, "HP:0000001", attributes={"effect_size": 0, "study_size": 10}),
            _row(
                "p1",
                "CED:Family_1",
                PHENOTYPE,
                "HP:0000002",
                attributes={"effect_size": 0.25, "study_size": 8, "effect_type": "fraction"},
            ),
            _row(
                "p2",
                "CED:Family_1",
                PHENOTYPE,
                "HP:0000003",
                attributes={"effect_size": 2, "study_size": 10, "effect_type": "odds_ratio"},
            ),
            _row(
                "t0",
                "Drug:1",
                TREATMENT,
                "CED:Disease",
                group="CED:Family_1",
                attributes={"number_of_cases": 1, "study_size": 3},
            ),
            _row(
                "t1",
                "Drug:1",
                TREATMENT,
                "CED:Disease",
                group="CED:Family_1",
                attributes={"number_of_cases": 1, "study_size": 3},
            ),
            _row("t2", "Drug:1", TREATMENT, "CED:Disease", group="CED:Case_Report_PMC1"),
            _row("m0", "CED:Family_1", "ced:has_mutation", "VAR:1"),
            _row("m1", "CED:Family_1", "biolink:has_sequence_variant", "VAR:1"),
            _row("m2", "CED:Family_1", "biolink:has_missense_variant", "VAR:1"),
            _row("l0", "CED:Family_1", "biolink:location_of", "Country:Belgium"),
            _row("x0", "Drug:2", "biolink:treats", "CED:Disease", group="CED:Family_1"),
            _row("a0", "CED:Disease", "biolink:affects", "CED:Case_Report_PMC1"),
            _row("e0", "VAR:1", "biolink:located_in", "Exon:1"),
            _row("b0", "CED:Disease", "biolink:associated_with", "Gene:1"),
            _row("u0", "CED:Family_1", "ced:mystery", "X:1"),
        ]
    statements = snapshot / "statements"
    statements.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), statements / "data.parquet")
    return snapshot


def _sections() -> list[PreparedSection]:
    predicates = [
        PHENOTYPE,
        PHENOTYPE,
        PHENOTYPE,
        TREATMENT,
        TREATMENT,
        TREATMENT,
        "ced:has_mutation",
        "biolink:has_sequence_variant",
        "biolink:has_missense_variant",
        "biolink:location_of",
        "biolink:treats",
        "biolink:affects",
        "biolink:located_in",
        "biolink:associated_with",
        "ced:mystery",
        "ced:curated_only_unknown",
    ]
    return [_section(predicate) for predicate in predicates]


def test_census_is_duplicate_aware_and_preserves_predicate_semantics(tmp_path: Path) -> None:
    report = build_clinical_census(_write_snapshot(tmp_path), _sections(), generated_at=NOW)
    assert report.protocol == "census_v2"
    assert report.clinical_groups == 2
    assert len(report.group_target_kinds) == 4
    assert set(report.unknown_predicates) == {"mystery", "curated_only_unknown"}
    assert report.predicates["mystery"].kind_class == "unclassified"
    assert not report.predicates["mystery"].rankable

    treatment = report.predicates["applied_to_treat"]
    assert treatment.clinical_statements == 3
    assert treatment.target_units == 2
    assert treatment.groups["CED:Family_1"].statements == 2
    assert treatment.groups["CED:Family_1"].distinct_objects == 1
    assert treatment.objects["Drug:1"].groups == 2
    assert treatment.objects["Drug:1"].prevalence == 1
    assert treatment.candidate_universe_size == 1
    treats = report.predicates["treats"]
    assert treats.kind_class == "census_only"
    assert treats.target_kind is None
    assert treats.target_units == 0
    assert set(treats.objects) == {"Drug:2"}
    assert treats.candidate_universe_size == 1

    assert report.target_units_by_kind["mutation"] == 1
    assert report.predicates["has_mutation"].target_units == 1
    assert report.predicates["has_sequence_variant"].target_units == 1
    assert set(report.predicates["has_mutation"].alternate_predicates) == {
        "biolink:has_missense_variant",
        "biolink:has_sequence_variant",
    }
    assert report.predicates["located_in"].kind_class == "object_feature"
    assert not report.predicates["located_in"].rankable
    assert report.predicates["affects"].kind_class == "context"
    assert report.predicates["associated_with"].clinical_statements == 0


def test_absence_and_quantity_provenance_are_not_collapsed(tmp_path: Path) -> None:
    report = build_clinical_census(_write_snapshot(tmp_path), _sections(), generated_at=NOW)
    phenotype = report.predicates["has_phenotype"]
    group = phenotype.groups["CED:Family_1"]
    assert group.statements == 3
    assert group.distinct_objects == 3
    assert group.positive_objects == 2
    assert group.observed_zero_statements == 1
    assert phenotype.target_units == 2
    assert phenotype.objects["HP:0000001"].positive_groups == 0
    assert phenotype.objects["HP:0000001"].absence_groups == 1
    assert phenotype.objects["HP:0000001"].prevalence == 0
    quantities = {quantity.statement_ids[0]: quantity for quantity in group.quantities}
    assert quantities["p0"].derived
    assert quantities["p0"].value == 0
    assert quantities["p0"].basis == "observed_zero_effect_size"
    assert quantities["p1"].derived
    assert quantities["p1"].value == 2
    assert "p2" not in quantities
    assert phenotype.unsupported_quantity_statements == 1
    assert phenotype.supported_quantity_records == 2
    assert phenotype.missing_identity_lineage_statements == 3
    treatment = report.predicates["applied_to_treat"]
    direct = treatment.groups["CED:Family_1"].quantities
    assert len(direct) == 2
    assert all(quantity.basis == "number_of_cases" and not quantity.derived for quantity in direct)


def test_expected_scan_counts_and_determinism(tmp_path: Path) -> None:
    table = tmp_path / "table.yaml"
    table.write_text(
        "template:\n  statement:\n    predicate: has_phenotype\n"
        "sections:\n  - statement: {}\n  - statement:\n      predicate: treats\n",
        encoding="utf-8",
    )
    raw = raw_curated_predicate_counts([table], lambda predicate: f"biolink:{predicate}")
    assert raw == Counter({PHENOTYPE: 1, "biolink:treats": 1})
    assert EXPECTED_CURATED_LINES[PHENOTYPE] == 1015
    assert EXPECTED_CURATED_LINES[TREATMENT] == 141
    assert EXPECTED_CURATED_LINES["ced:has_mutation"] == 123
    assert EXPECTED_CURATED_LINES["biolink:location_of"] == 62
    assert EXPECTED_CURATED_LINES["biolink:affects"] == 62
    assert sum(EXPECTED_CURATED_LINES.values()) == 1457
    assert_expected_curated_counts(Counter(EXPECTED_CURATED_LINES))
    with_unknown = Counter(EXPECTED_CURATED_LINES) + Counter({"ced:new_predicate": 1})
    assert_expected_curated_counts(with_unknown)
    with pytest.raises(ValueError, match="registered predicate"):
        assert_expected_curated_counts(with_unknown, require_known=True)
    wrong = Counter(EXPECTED_CURATED_LINES)
    wrong[PHENOTYPE] = 0
    with pytest.raises(ValueError, match="curated predicate counts changed"):
        assert_expected_curated_counts(wrong)
    snapshot = _write_snapshot(tmp_path)
    first = build_clinical_census(snapshot, _sections(), generated_at=NOW)
    second = build_clinical_census(snapshot, _sections(), generated_at=NOW)
    assert first == second


def test_identity_ambiguity_and_fraction_like_odds_ratios_are_explicit(tmp_path: Path) -> None:
    lineage: dict[str, object] = {
        "ced_source_config": "tables/pain.yaml",
        "ced_section_index": "0",
        "original_object": "pain in extremities",
        "effect_size": 0.33,
        "study_size": 6,
        "effect_type": "odds_ratio",
    }
    rows = [
        _row("a", "CED:Family_1", PHENOTYPE, "HP:0009763", attributes=lineage),
        _row(
            "b",
            "CED:Family_1",
            PHENOTYPE,
            "NCIT:C143723",
            attributes=lineage | {"original_object": " Pain   in Extremities "},
        ),
    ]
    report = build_clinical_census(_write_snapshot(tmp_path, rows), [_section(PHENOTYPE)], generated_at=NOW)
    phenotype = report.predicates["has_phenotype"]
    assert phenotype.source_sections_with_multiple_targets == 1
    assert [item.model_dump() for item in phenotype.identity_ambiguities] == [
        {
            "source_label": "pain in extremities",
            "canonical_ids": ["HP:0009763", "NCIT:C143723"],
            "sections": 1,
            "statements": 2,
        }
    ]
    assert phenotype.fraction_compatible_odds_ratio_statements == 2
    assert phenotype.supported_quantity_statements == 0
    assert fraction_compatible(0.33, 6)
    assert fraction_compatible(0.044, 45)
    assert fraction_compatible(0.66, 3)
    assert not fraction_compatible(0.45, 4)
    assert not fraction_compatible(1.2, 6)


def test_section_quantity_is_one_observation_across_canonical_mappings(tmp_path: Path) -> None:
    """One curated denominator must not be duplicated when fullmap emits two phenotype IDs."""
    table = "tables/pain.yaml"
    lineage: dict[str, object] = {
        "ced_source_config": table,
        "ced_section_index": "0",
        "original_subject": "family one",
        "original_object": "pain in extremities",
    }
    rows = [
        _row("a", "CED:Family_1", PHENOTYPE, "HP:0009763", attributes=lineage),
        _row("b", "CED:Family_1", PHENOTYPE, "NCIT:C143723", attributes=lineage),
    ]
    section = _section(
        PHENOTYPE,
        table=table,
        subject="family one",
        object_id="pain in extremities",
        study_size=8,
        number_of_cases=2,
    )
    report = build_clinical_census(_write_snapshot(tmp_path, rows), [section], generated_at=NOW)
    phenotype = report.predicates["has_phenotype"]
    quantities = phenotype.groups["CED:Family_1"].quantities
    assert len(quantities) == 1
    assert quantities[0].statement_ids == ["a", "b"]
    assert quantities[0].object_ids == ["HP:0009763", "NCIT:C143723"]
    assert quantities[0].value == 2
    assert quantities[0].study_size_origin == "curated_section"
    assert phenotype.supported_quantity_statements == 2
    assert phenotype.supported_quantity_records == 1
    assert phenotype.derived_quantity_records == 0
    assert phenotype.missing_identity_lineage_statements == 0


def test_coalescing_conflicts_and_unmatched_sections_fail_safely(tmp_path: Path) -> None:
    """Only an exact prepared section can join quantities across canonical statement mappings."""
    table = "tables/pain.yaml"
    lineage: dict[str, object] = {
        "ced_source_config": table,
        "ced_section_index": "0",
        "original_subject": "family one",
        "original_object": "pain",
        "study_size": 10,
        "effect_type": "fraction",
    }
    rows = [
        _row("a", "CED:Family_1", PHENOTYPE, "HP:0000001", attributes=lineage | {"effect_size": 0.1}),
        _row("b", "CED:Family_1", PHENOTYPE, "NCIT:0000001", attributes=lineage | {"effect_size": 0.2}),
    ]
    section = _section(PHENOTYPE, table=table, subject="family one", object_id="pain", study_size=10)
    with pytest.raises(ValueError, match="conflicting quantities for curated section"):
        build_clinical_census(_write_snapshot(tmp_path, rows), [section], generated_at=NOW)

    # Without a matching prepared section, identical lineage coordinates must not coalesce.
    rows = [
        _row(
            identifier,
            "CED:Family_1",
            PHENOTYPE,
            object_id,
            attributes=lineage | {"effect_size": 0.2},
        )
        for identifier, object_id in (("a", "HP:0000001"), ("b", "NCIT:0000001"))
    ]
    fallback = tmp_path / "fallback"
    fallback.mkdir()
    report = build_clinical_census(_write_snapshot(fallback, rows), [_section(TREATMENT)], generated_at=NOW)
    quantities = report.predicates["has_phenotype"].groups["CED:Family_1"].quantities
    assert len(quantities) == 2
    assert [quantity.statement_ids for quantity in quantities] == [["a"], ["b"]]
    assert report.predicates["has_phenotype"].supported_quantity_records == 2


def test_curated_table_digest_is_sorted_and_identity_sensitive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.chdir(root)
    first = root / "z" / "table.yaml"
    second = root / "a" / "table.yaml"
    for table, text in ((first, "first"), (second, "second")):
        table.parent.mkdir(parents=True)
        table.write_text(text)
    assert curated_tables_digest([first, second]) == curated_tables_digest([second, first])
    renamed = root / "a" / "renamed.yaml"
    renamed.write_text(second.read_text())
    assert curated_tables_digest([second]) != curated_tables_digest([renamed])

    outside_one = tmp_path / "one" / "table.yaml"
    outside_two = tmp_path / "two" / "table.yaml"
    for table in (outside_one, outside_two):
        table.parent.mkdir()
        table.write_text("same")
    assert curated_tables_digest([outside_one]) != curated_tables_digest([outside_two])


def test_section_lineage_checks_predicate_population_and_conflicts(tmp_path: Path) -> None:
    """Recovered counts require exact source lineage rather than trusting table coordinates alone."""
    table = "tables/treatment.yaml"
    lineage: dict[str, object] = {
        "ced_source_config": table,
        "ced_section_index": "0",
        "original_subject": "drug",
        "original_object": "CED",
    }
    row = _row(
        "t0",
        "Drug:1",
        TREATMENT,
        "CED:Disease",
        group="CED:Family_1",
        attributes=lineage,
    )
    row["qualifiers_json"] = json.dumps(
        {
            "population_context_qualifier": ["CED:Family_1"],
            "original_population_context_qualifier": "Family 1",
        }
    )
    section = _section(
        PHENOTYPE,
        table=table,
        subject="drug",
        object_id="CED",
        population="Family 1",
        study_size=4,
        number_of_cases=1,
    )
    snapshot = _write_snapshot(tmp_path, [row])
    with pytest.raises(ValueError, match="section predicate mismatch"):
        build_clinical_census(snapshot, [section], generated_at=NOW)
    section = _section(
        TREATMENT,
        table=table,
        subject="drug",
        object_id="CED",
        population="Family 2",
        study_size=4,
        number_of_cases=1,
    )
    with pytest.raises(ValueError, match="population label mismatch"):
        build_clinical_census(snapshot, [section], generated_at=NOW)
    section = _section(
        TREATMENT,
        table=table,
        subject="drug",
        object_id="CED",
        population="Family 1",
        study_size=5,
        number_of_cases=1,
    )
    row["attributes_json"] = json.dumps(lineage | {"study_size": 4})
    (snapshot / "statements" / "data.parquet").unlink()
    pq.write_table(pa.Table.from_pylist([row]), snapshot / "statements" / "data.parquet")
    with pytest.raises(ValueError, match="conflicting study_size evidence"):
        build_clinical_census(snapshot, [section], generated_at=NOW)


def test_conflicting_group_qualifiers_fail_closed(tmp_path: Path) -> None:
    row = _row("conflict", "Drug:1", TREATMENT, "CED:Disease", group="CED:Family_1")
    row["qualifiers_json"] = json.dumps({"population_context_qualifier": ["CED:Family_1", "CED:Family_2"]})
    snapshot = _write_snapshot(tmp_path, [row])
    with pytest.raises(ValueError, match="conflicting clinical contexts"):
        build_clinical_census(snapshot, [_section(TREATMENT)], generated_at=NOW)


def test_nonnumeric_effect_size_fails_instead_of_becoming_absence(tmp_path: Path) -> None:
    rows = [
        _row("bad", "CED:Family_1", PHENOTYPE, "HP:0000001", attributes={"effect_size": "0"}),
    ]
    snapshot = _write_snapshot(tmp_path, rows)
    with pytest.raises(ValueError, match="nonnumeric or negative effect_size"):
        build_clinical_census(snapshot, [_section(PHENOTYPE)], generated_at=NOW)
