"""Curated predicate registry and clinical-group census without score/rank access."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import Field

from ced.acquisition.base import sha256_file
from ced.config.loader import read_yaml
from ced.config.models import ConfigBase
from ced.kg.adapters.tablassert import PreparedSection
from ced.model.contexts import (
    CLINICAL_ID_SQL_PATTERN,
    FAMILY_QUALIFIER_NAME,
    clinical_context_conflict_sql,
    clinical_context_sql,
)

PHENOTYPE = "biolink:has_phenotype"
TREATMENT = "biolink:applied_to_treat"
TREATS = "biolink:treats"
LOCATION = "biolink:location_of"
MUTATION_PREDICATES = tuple(
    sorted({"biolink:has_missense_variant", "biolink:has_sequence_variant", "ced:has_mutation"})
)
FRACTION_EFFECT_TYPES = frozenset({"affected_fraction", "fraction", "prevalence"})
EXPECTED_CURATED_LINES = {
    PHENOTYPE: 1015,
    TREATMENT: 141,
    "ced:has_mutation": 123,
    LOCATION: 62,
    "biolink:affects": 62,
    "biolink:located_in": 19,
    "biolink:has_missense_variant": 10,
    "biolink:associated_with": 8,
    "biolink:predisposes_to_condition": 5,
    "biolink:gene_associated_with_condition": 3,
    "biolink:contraindicated_in": 3,
    "biolink:has_sequence_variant": 2,
    "biolink:exacerbates_condition": 2,
    "biolink:has_mode_of_inheritance": 1,
    "biolink:causes": 1,
}


def curated_tables_digest(tables: Iterable[Path]) -> str:
    """Hash sorted table identities and contents; relative paths pin checkout-local provenance."""
    digest = hashlib.sha256()
    root = Path.cwd().resolve()
    for table in sorted(path.resolve() for path in tables):
        identity = table.relative_to(root).as_posix() if table.is_relative_to(root) else table.as_posix()
        digest.update(identity.encode())
        digest.update(b"\0")
        digest.update(sha256_file(table).encode())
        digest.update(b"\n")
    return digest.hexdigest()


type KindClass = Literal["group_target", "object_feature", "context", "census_only", "unclassified"]
type TargetKind = Literal["phenotype", "mutation", "treatment", "location"]


class PredicateRegistryEntry(ConfigBase):
    canonical_predicate: str
    kind_class: KindClass
    target_kind: TargetKind | None = None
    candidate_type: str | None = None
    absence_semantics: Literal["none", "observed_zero_effect_size"] = "none"
    alternate_predicates: list[str] = Field(default_factory=list)
    rankable: bool


type NumberOrigin = Literal["edge", "supporting_study", "curated_section"]


class QuantityEvidence(ConfigBase):
    """One source observation; multiple canonical statements may carry the same evidence."""

    statement_ids: list[str] = Field(min_length=1)
    object_ids: list[str] = Field(min_length=1)
    source_table: str | None = None
    source_section: str | None = None
    effect_size: float | None = None
    study_size: float | None = None
    study_size_origin: NumberOrigin | None = None
    number_of_cases: float | None = None
    number_of_cases_origin: NumberOrigin | None = None
    effect_type: str | None = None


class AffectedQuantity(QuantityEvidence):
    value: float = Field(ge=0)
    basis: Literal["number_of_cases", "effect_size_times_study_size", "observed_zero_effect_size"]
    derived: bool


class GroupPredicateCensus(ConfigBase):
    statements: int = Field(ge=0)
    distinct_objects: int = Field(ge=0)
    positive_objects: int = Field(ge=0)
    observed_zero_statements: int = Field(ge=0)
    quantities: list[AffectedQuantity]
    other_numeric_evidence: list[QuantityEvidence] = Field(default_factory=list)


class ObjectPredicateCensus(ConfigBase):
    """Positive and absence sets may overlap when curated rows disagree; groups is their union."""

    groups: int = Field(ge=0)
    positive_groups: int = Field(ge=0)
    absence_groups: int = Field(ge=0)
    family_groups: int = Field(ge=0)
    case_report_groups: int = Field(ge=0)
    prevalence: float = Field(ge=0, le=1)


class IdentityAmbiguity(ConfigBase):
    """Whitespace/case-normalized curated labels resolved to multiple canonical target identities."""

    source_label: str
    canonical_ids: list[str]
    sections: int = Field(ge=1)
    statements: int = Field(ge=1)


class PredicateCensus(PredicateRegistryEntry):
    curated_lines: int = Field(ge=0)
    snapshot_statements: int = Field(ge=0)
    clinical_statements: int = Field(ge=0)
    target_units: int = Field(ge=0)
    candidate_universe_size: int = Field(ge=0)
    family_groups: int = Field(ge=0)
    case_report_groups: int = Field(ge=0)
    groups_without_statement: int = Field(ge=0)
    observed_zero_statements: int = Field(ge=0)
    supported_quantity_statements: int = Field(ge=0)
    derived_quantity_statements: int = Field(ge=0)
    unsupported_quantity_statements: int = Field(ge=0)
    missing_quantity_statements: int = Field(ge=0)
    supported_quantity_records: int = Field(ge=0)
    derived_quantity_records: int = Field(ge=0)
    missing_identity_lineage_statements: int = Field(ge=0)
    fraction_compatible_odds_ratio_statements: int = Field(default=0, ge=0)
    source_sections_with_multiple_targets: int = Field(default=0, ge=0)
    identity_ambiguities: list[IdentityAmbiguity] = Field(default_factory=list)
    groups: dict[str, GroupPredicateCensus]
    objects: dict[str, ObjectPredicateCensus]


class ClinicalCensusReport(ConfigBase):
    protocol: Literal["census_v2"] = "census_v2"
    generated_at: datetime
    snapshot_id: str
    snapshot_manifest_sha256: str
    curated_tables_sha256: str | None = None
    clinical_groups: int = Field(gt=0)
    clinical_statements: int = Field(ge=0)
    group_target_kinds: list[str]
    target_units_by_kind: dict[str, int]
    unknown_predicates: list[str]
    predicates: dict[str, PredicateCensus]


@dataclass(frozen=True)
class _Statement:
    statement_id: str
    predicate: str
    subject: str
    object: str
    attributes_json: str
    group_id: str = ""
    qualifiers_json: str = "{}"


@dataclass(frozen=True)
class _SectionEvidence:
    predicate: str
    subject_label: str | None
    object_label: str | None
    population_label: str | None
    study_size: float | None
    number_of_cases: float | None


def _entry(
    predicate: str,
    kind_class: KindClass,
    *,
    target_kind: TargetKind | None = None,
    candidate_type: str | None = None,
    absence: Literal["none", "observed_zero_effect_size"] = "none",
    alternates: Iterable[str] = (),
    rankable: bool = False,
) -> PredicateRegistryEntry:
    return PredicateRegistryEntry(
        canonical_predicate=predicate,
        kind_class=kind_class,
        target_kind=target_kind,
        candidate_type=candidate_type,
        absence_semantics=absence,
        alternate_predicates=list(alternates),
        rankable=rankable,
    )


def _definition(predicate: str) -> PredicateRegistryEntry:
    if predicate == PHENOTYPE:
        return _entry(
            predicate,
            "group_target",
            target_kind="phenotype",
            candidate_type="biolink:PhenotypicFeature",
            absence="observed_zero_effect_size",
            rankable=True,
        )
    if predicate in MUTATION_PREDICATES:
        return _entry(
            predicate,
            "group_target",
            target_kind="mutation",
            candidate_type="biolink:SequenceVariant",
            alternates=(value for value in MUTATION_PREDICATES if value != predicate),
            rankable=True,
        )
    if predicate == TREATMENT:
        return _entry(
            predicate,
            "group_target",
            target_kind="treatment",
            candidate_type="biolink:Treatment",
            rankable=True,
        )
    if predicate == LOCATION:
        return _entry(
            predicate,
            "group_target",
            target_kind="location",
            candidate_type="biolink:GeographicLocation",
            rankable=True,
        )
    if predicate == "biolink:located_in":
        return _entry(predicate, "object_feature", candidate_type="biolink:Exon")
    if predicate == "biolink:affects":
        return _entry(predicate, "context", candidate_type="biolink:PopulationOfIndividualOrganisms")
    if predicate in {
        "biolink:associated_with",
        "biolink:predisposes_to_condition",
        "biolink:causes",
        "biolink:exacerbates_condition",
        "biolink:contraindicated_in",
        "biolink:gene_associated_with_condition",
        "biolink:has_mode_of_inheritance",
    }:
        return _entry(predicate, "census_only", candidate_type="biolink:NamedThing")
    if predicate == TREATS:
        return _entry(predicate, "census_only", candidate_type="biolink:Treatment")
    return _entry(predicate, "unclassified")


REGISTRY_PREDICATES: tuple[str, ...] = tuple(
    sorted(
        {
            PHENOTYPE,
            TREATMENT,
            TREATS,
            LOCATION,
            "biolink:located_in",
            "biolink:affects",
            *MUTATION_PREDICATES,
            "biolink:associated_with",
            "biolink:predisposes_to_condition",
            "biolink:causes",
            "biolink:exacerbates_condition",
            "biolink:contraindicated_in",
            "biolink:gene_associated_with_condition",
            "biolink:has_mode_of_inheritance",
        }
    )
)


def predicate_registry() -> dict[str, PredicateRegistryEntry]:
    """Canonical registry definitions for every known curated predicate."""
    return {predicate: _definition(predicate) for predicate in REGISTRY_PREDICATES}


def curated_predicate_counts(sections: Iterable[PreparedSection]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for section in sections:
        annotations = {item.annotation: item.encoding for item in section.tcode.annotations}
        predicate = annotations.get("ced_predicate")
        if not isinstance(predicate, str) or not predicate:
            raise ValueError("curated section is missing canonical predicate lineage")
        counts[predicate] += 1
    if not counts:
        raise ValueError("curated predicate scan is empty")
    return counts


def raw_curated_predicate_counts(table_paths: Iterable[Path], canonicalize: Callable[[str], str]) -> Counter[str]:
    """Independently count effective YAML section predicates, including template inheritance."""
    counts: Counter[str] = Counter()
    for path in table_paths:
        document = read_yaml(path)
        if not isinstance(document, dict):
            raise ValueError(f"curated table is not a mapping: {path}")
        template = document.get("template", {})
        template_statement = template.get("statement", {}) if isinstance(template, dict) else None
        template_predicate = template_statement.get("predicate") if isinstance(template_statement, dict) else None
        sections = document.get("sections", [])
        if not isinstance(sections, list):
            raise ValueError(f"curated table sections are not a list: {path}")
        for section in sections:
            statement = section.get("statement", {}) if isinstance(section, dict) else None
            predicate = statement.get("predicate", template_predicate) if isinstance(statement, dict) else None
            if not isinstance(predicate, str) or not predicate:
                raise ValueError(f"curated section has no effective predicate: {path}")
            counts[canonicalize(predicate)] += 1
    if not counts:
        raise ValueError("raw curated predicate scan is empty")
    return counts


def assert_expected_curated_counts(counts: Mapping[str, int], *, require_known: bool = False) -> None:
    problems: dict[str, dict[str, object]] = {
        predicate: {"expected": expected, "actual": counts.get(predicate, 0)}
        for predicate, expected in EXPECTED_CURATED_LINES.items()
        if counts.get(predicate, 0) != expected
    }
    if require_known:
        problems.update(
            {
                predicate: {"expected": "registered predicate", "actual": count}
                for predicate, count in counts.items()
                if predicate not in EXPECTED_CURATED_LINES
            }
        )
    if problems:
        raise ValueError(f"curated predicate counts changed: {problems}")


def _load_statements(snapshot: Path) -> tuple[list[_Statement], list[_Statement]]:
    with duckdb.connect(config={"threads": "1", "memory_limit": "1GB"}) as connection:
        connection.read_parquet(str(snapshot / "statements/*.parquet")).create_view("canonical_statements")
        connection.execute("CREATE VIEW ced_statements AS SELECT * FROM canonical_statements WHERE source_id='ced'")
        source_rows = connection.execute(
            "SELECT id,predicate,subject,object,attributes_json FROM ced_statements ORDER BY id"
        ).fetchall()
        connection.execute(
            f"""CREATE TEMP TABLE population_contexts AS
                SELECT id, min(context) AS qualifier_context, count(DISTINCT context) > 1 AS qualifier_conflict
                FROM (
                    SELECT s.id, json_extract_string(v.value, '$') AS context
                    FROM ced_statements s, json_each(s.qualifiers_json) q, json_each(q.value) v
                    WHERE (q.key = '{FAMILY_QUALIFIER_NAME}' OR ends_with(q.key, ':{FAMILY_QUALIFIER_NAME}'))
                      AND regexp_matches(json_extract_string(v.value, '$'), '{CLINICAL_ID_SQL_PATTERN}')
                ) GROUP BY id"""
        )
        connection.execute(
            f"""CREATE TEMP VIEW clinical AS
                SELECT s.id,s.predicate,s.subject,s.object,s.attributes_json,s.qualifiers_json,
                    {clinical_context_sql("p.qualifier_context", "s.subject", "s.object")} AS group_id,
                    coalesce(p.qualifier_conflict, false) OR
                    {clinical_context_conflict_sql("p.qualifier_context", "s.subject", "s.object")} AS conflict
                FROM ced_statements s LEFT JOIN population_contexts p ON s.id=p.id"""
        )
        conflict = connection.execute("SELECT count(*) FROM clinical WHERE conflict").fetchone()
        assert conflict is not None
        if conflict[0]:
            raise ValueError(f"conflicting clinical contexts: {conflict[0]}")
        clinical_rows = connection.execute(
            "SELECT id,predicate,subject,object,attributes_json,group_id,qualifiers_json FROM clinical "
            "WHERE group_id IS NOT NULL ORDER BY id"
        ).fetchall()
    source = [_Statement(*row) for row in source_rows]
    clinical = [_Statement(*row) for row in clinical_rows]
    if not clinical:
        raise ValueError("snapshot contains no curated clinical-group statements")
    return clinical, source


def _attributes(statement: _Statement) -> dict[str, object]:
    try:
        value = json.loads(statement.attributes_json or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid attributes_json for {statement.statement_id}") from error
    if not isinstance(value, dict):
        raise ValueError(f"attributes_json is not an object for {statement.statement_id}")
    return value


def _numeric(attributes: Mapping[str, object], field: str, statement_id: str) -> float | None:
    value = attributes.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"nonnumeric or negative {field} for {statement_id}")
    return float(value)


def numeric_attribute(attributes: Mapping[str, object], field: str, statement_id: str) -> float | None:
    """Validate one optional nonnegative numeric attribute for clinical feature providers."""
    return _numeric(attributes, field, statement_id)


def _observed_zero(statement: _Statement) -> bool:
    if statement.predicate != PHENOTYPE:
        return False
    return _numeric(_attributes(statement), "effect_size", statement.statement_id) == 0.0


def _section_key(attributes: Mapping[str, object]) -> tuple[str, str] | None:
    table = attributes.get("ced_source_config")
    section = attributes.get("ced_section_index")
    return (table, section) if isinstance(table, str) and table and isinstance(section, str) and section else None


def _literal_value(value: object, method: object) -> str | None:
    return value if method == "value" and isinstance(value, str) and value else None


def _section_evidence(
    sections: Iterable[PreparedSection], *, required: bool
) -> dict[tuple[str, str], _SectionEvidence]:
    evidence: dict[tuple[str, str], _SectionEvidence] = {}
    for section in sections:
        tcode = section.tcode
        attributes = {item.annotation: item.encoding for item in tcode.annotations}
        key = _section_key(attributes)
        if key is None:
            if required:
                raise ValueError("missing curated table and section lineage")
            continue
        if key in evidence:
            raise ValueError(f"duplicate curated section lineage: {key}")
        values = {item.annotation: item.encoding for item in tcode.annotations if item.method == "value"}
        context = f"{key[0]} section {key[1]}"
        statement = tcode.statement
        population_labels = {
            label
            for qualifier in statement.qualifiers or []
            if qualifier.qualifier == FAMILY_QUALIFIER_NAME
            and (label := _literal_value(qualifier.encoding, qualifier.method)) is not None
        }
        if len(population_labels) > 1:
            raise ValueError(f"conflicting curated population labels: {context}")
        evidence[key] = _SectionEvidence(
            predicate=attributes["ced_predicate"],
            subject_label=_literal_value(statement.subject.encoding, statement.subject.method),
            object_label=_literal_value(statement.object.encoding, statement.object.method),
            population_label=next(iter(population_labels), None),
            study_size=_numeric(values, "study_size", context),
            number_of_cases=_numeric(values, "number_of_cases", context),
        )
    return evidence


def _study_size(attributes: Mapping[str, object], statement_id: str) -> float | None:
    studies = attributes.get("has_supporting_studies")
    if not isinstance(studies, dict):
        return None  # Bare study IDs do not provide denominators.
    sizes = {
        size
        for study in studies.values()
        if isinstance(study, dict) and (size := _numeric(study, "study_size", statement_id)) is not None
    }
    if len(sizes) > 1:
        raise ValueError(f"conflicting supporting-study sizes for {statement_id}")
    return next(iter(sizes), None)


def statement_study_size(attributes: Mapping[str, object], statement_id: str) -> float | None:
    """Reconcile edge and supporting-study denominators without curated-table fallback."""
    return _reconcile_number(
        statement_id,
        "study_size",
        [
            (_numeric(attributes, "study_size", statement_id), "edge"),
            (_study_size(attributes, statement_id), "supporting_study"),
        ],
    )[0]


def _reconcile_number(
    statement_id: str, field: str, options: Iterable[tuple[float | None, NumberOrigin]]
) -> tuple[float | None, NumberOrigin | None]:
    chosen: tuple[float | None, NumberOrigin | None] = (None, None)
    for value, origin in options:
        if value is None:
            continue
        if chosen[0] is None:
            chosen = (value, origin)
        elif value != chosen[0]:
            raise ValueError(f"conflicting {field} evidence for {statement_id}")
    return chosen


def _quantity_evidence(
    statement: _Statement, sections: Mapping[tuple[str, str], _SectionEvidence], *, required: bool
) -> QuantityEvidence:
    attributes = _attributes(statement)
    key = _section_key(attributes)
    source = sections.get(key) if key is not None else None
    ident = statement.statement_id
    if source is None and required:
        raise ValueError(f"canonical statement has no corresponding curated section: {ident} {key}")
    if source is not None:
        if source.predicate != statement.predicate:
            raise ValueError(f"curated section predicate mismatch for {ident}: {key}")
        for label, field in ((source.subject_label, "original_subject"), (source.object_label, "original_object")):
            if label is not None and attributes.get(field) != label:
                raise ValueError(f"curated section {field} mismatch for {ident}: {key}")
        if source.population_label is not None:
            qualifiers = json.loads(statement.qualifiers_json)
            original = qualifiers.get(f"original_{FAMILY_QUALIFIER_NAME}")
            if original != source.population_label and original != [source.population_label]:
                raise ValueError(f"curated section population label mismatch for {ident}: {key}")
        if source.number_of_cases is not None and (source.subject_label is None or source.object_label is None):
            raise ValueError(f"cannot attach section case count without literal endpoints: {ident} {key}")
    study, study_origin = _reconcile_number(
        ident,
        "study_size",
        [
            (_numeric(attributes, "study_size", ident), "edge"),
            (_study_size(attributes, ident), "supporting_study"),
            (source.study_size if source else None, "curated_section"),
        ],
    )
    cases, cases_origin = _reconcile_number(
        ident,
        "number_of_cases",
        [
            (_numeric(attributes, "number_of_cases", ident), "edge"),
            (source.number_of_cases if source else None, "curated_section"),
        ],
    )
    if cases is not None and (not cases.is_integer() or (study is not None and cases > study)):
        raise ValueError(f"invalid number_of_cases for {ident}: {cases} with study_size {study}")
    effect_type = attributes.get("effect_type")
    if effect_type is not None and not isinstance(effect_type, str):
        raise ValueError(f"non-string effect_type for {ident}")
    return QuantityEvidence(
        statement_ids=[ident],
        object_ids=[_census_object(statement)],
        source_table=key[0] if key else None,
        source_section=key[1] if key else None,
        effect_size=_numeric(attributes, "effect_size", ident),
        study_size=study,
        study_size_origin=study_origin,
        number_of_cases=cases,
        number_of_cases_origin=cases_origin,
        effect_type=effect_type,
    )


def _coalesce_evidence(records: Iterable[QuantityEvidence]) -> QuantityEvidence:
    """Count one curated observation, not one copy per canonical mapping."""
    rows = list(records)
    excluded = {"statement_ids", "object_ids"}
    values = rows[0].model_dump(exclude=excluded)
    if any(row.model_dump(exclude=excluded) != values for row in rows[1:]):
        raise ValueError(
            f"conflicting quantities for curated section {values['source_table']}:{values['source_section']}"
        )
    return QuantityEvidence(
        **values,
        statement_ids=sorted({statement_id for row in rows for statement_id in row.statement_ids}),
        object_ids=sorted({object_id for row in rows for object_id in row.object_ids}),
    )


def _quantity(evidence: QuantityEvidence, predicate: str) -> AffectedQuantity | None:
    cases = evidence.number_of_cases
    if cases is not None:
        return AffectedQuantity(**evidence.model_dump(), value=cases, basis="number_of_cases", derived=False)
    effect, study = evidence.effect_size, evidence.study_size
    if effect is None or study is None or study <= 0:
        return None
    if effect == 0 and predicate == PHENOTYPE:
        return AffectedQuantity(**evidence.model_dump(), value=0.0, basis="observed_zero_effect_size", derived=True)
    if effect <= 1 and (evidence.effect_type or "").casefold() in FRACTION_EFFECT_TYPES:
        return AffectedQuantity(
            **evidence.model_dump(), value=effect * study, basis="effect_size_times_study_size", derived=True
        )
    return None


def fraction_compatible(effect: float, study: float) -> bool:
    """Diagnostic only; proximity to k/n does not identify the statistic as a fraction."""
    if not 0 <= effect <= 1 or not math.isfinite(study) or study < 1 or study != round(study):
        return False
    # Allow one unit in the printed last place for rounded/truncated source values.
    exponent = Decimal(str(effect)).normalize().as_tuple().exponent
    assert isinstance(exponent, int)
    tolerance = 10.0**exponent + 1e-12 if exponent < 0 else 0.0
    return abs(round(effect * study) / study - effect) <= tolerance


def _census_object(statement: _Statement) -> str:
    return statement.subject if statement.predicate in {TREATMENT, TREATS} else statement.object


def _identity_evidence(statement: _Statement) -> tuple[tuple[str, str], str] | None:
    attributes = _attributes(statement)
    table = attributes.get("ced_source_config")
    section = attributes.get("ced_section_index")
    label_field = "original_subject" if statement.predicate in {TREATMENT, TREATS} else "original_object"
    label = attributes.get(label_field)
    if not isinstance(table, str) or not isinstance(section, str) or not isinstance(label, str):
        return None
    if not table or not section or not label:
        return None
    normalized_label = " ".join(label.casefold().split())
    if not normalized_label:
        return None
    return (table, section), normalized_label


def _identity_ambiguity(rows: Iterable[_Statement]) -> tuple[int, list[IdentityAmbiguity]]:
    section_targets: dict[tuple[str, str], set[str]] = defaultdict(set)
    label_targets: dict[str, set[str]] = defaultdict(set)
    label_sections: dict[str, set[tuple[str, str]]] = defaultdict(set)
    label_statements: Counter[str] = Counter()
    for row in rows:
        evidence = _identity_evidence(row)
        if evidence is None:
            continue
        section, label = evidence
        target = _census_object(row)
        section_targets[section].add(target)
        label_targets[label].add(target)
        label_sections[label].add(section)
        label_statements[label] += 1
    ambiguities = [
        IdentityAmbiguity(
            source_label=label,
            canonical_ids=sorted(targets),
            sections=len(label_sections[label]),
            statements=label_statements[label],
        )
        for label, targets in sorted(label_targets.items())
        if len(targets) > 1
    ]
    return sum(len(targets) > 1 for targets in section_targets.values()), ambiguities


def build_clinical_census(
    snapshot: Path,
    sections: Iterable[PreparedSection],
    *,
    generated_at: datetime | None = None,
    validate_expected_counts: bool = False,
    curated_tables_sha256: str | None = None,
) -> ClinicalCensusReport:
    """Build one duplicate-aware census from curated sections and canonical CED statements."""
    sections = list(sections)
    curated = curated_predicate_counts(sections)
    if validate_expected_counts:
        assert_expected_curated_counts(curated, require_known=True)
    section_evidence = _section_evidence(sections, required=validate_expected_counts)
    manifest = snapshot / "manifest.json"
    if json.loads(manifest.read_text(encoding="utf-8")).get("snapshot_hash") != snapshot.name:
        raise ValueError("snapshot identity does not match its manifest")
    clinical, source = _load_statements(snapshot)
    canonical = sorted(set(curated) | {row.predicate for row in source})
    definitions = {predicate: _definition(predicate) for predicate in canonical}
    grouped: dict[str, dict[str, list[_Statement]]] = defaultdict(lambda: defaultdict(list))
    section_groups: dict[tuple[str, str], str] = {}
    for row in clinical:
        if not row.group_id:
            raise ValueError(f"clinical statement has no group: {row.statement_id}")
        section = _section_key(_attributes(row))
        if (
            section is not None
            and section in section_evidence
            and section_groups.setdefault(section, row.group_id) != row.group_id
        ):
            raise ValueError(f"curated section maps to multiple clinical groups: {section}")
        grouped[row.predicate][row.group_id].append(row)
    group_count = len({row.group_id for row in clinical})
    source_counts = Counter(row.predicate for row in source)
    kind_universe: dict[str, set[str]] = defaultdict(set)
    predicate_universe: dict[str, set[str]] = defaultdict(set)
    for row in source:
        object_id = _census_object(row)
        predicate_universe[row.predicate].add(object_id)
        kind = definitions[row.predicate].target_kind
        if kind is not None:
            kind_universe[kind].add(object_id)
    entries: dict[str, PredicateCensus] = {}
    used_keys: dict[str, str] = {}
    target_unit_sets: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for predicate in canonical:
        definition = definitions[predicate]
        key = predicate.split(":", 1)[-1]
        if key in used_keys and used_keys[key] != predicate:
            key = predicate
        used_keys[key] = predicate
        rows_by_group = grouped[predicate]
        groups: dict[str, GroupPredicateCensus] = {}
        by_object: dict[str, list[_Statement]] = defaultdict(list)
        supported = derived = unsupported = missing = zero_statements = fraction_like = missing_lineage = 0
        for group_id, rows in sorted(rows_by_group.items()):
            quantities: list[AffectedQuantity] = []
            other_numeric_evidence: list[QuantityEvidence] = []
            # Unmatched lineage stays isolated by statement ID instead of coalescing unrelated observations.
            by_section: dict[tuple[str, str] | str, list[QuantityEvidence]] = defaultdict(list)
            for row in rows:
                by_object[_census_object(row)].append(row)
                evidence = _quantity_evidence(row, section_evidence, required=validate_expected_counts)
                section = (evidence.source_table or "", evidence.source_section or "")
                by_section[section if section in section_evidence else row.statement_id].append(evidence)
                missing_lineage += int(_identity_evidence(row) is None)
            for related in by_section.values():
                evidence = _coalesce_evidence(related)
                quantity = _quantity(evidence, predicate)
                statement_count = len(evidence.statement_ids)
                effect, study = evidence.effect_size, evidence.study_size
                if (evidence.effect_type or "").casefold() == "odds_ratio" and effect is not None and study is not None:
                    fraction_like += statement_count * fraction_compatible(effect, study)
                if quantity is not None:
                    supported += statement_count
                    derived += statement_count * quantity.derived
                    quantities.append(quantity)
                else:
                    if effect is not None or study is not None:
                        other_numeric_evidence.append(evidence)
                    if effect is not None and study is not None:
                        unsupported += statement_count
                    else:
                        missing += statement_count
            zero = sum(_observed_zero(row) for row in rows)
            zero_statements += zero
            positive = [row for row in rows if not _observed_zero(row)]
            groups[group_id] = GroupPredicateCensus(
                statements=len(rows),
                distinct_objects=len({_census_object(row) for row in rows}),
                positive_objects=len({_census_object(row) for row in positive}),
                observed_zero_statements=zero,
                quantities=quantities,
                other_numeric_evidence=other_numeric_evidence,
            )
        objects: dict[str, ObjectPredicateCensus] = {}
        for object_id, rows in sorted(by_object.items()):
            positive = {row.group_id for row in rows if not _observed_zero(row)}
            absent = {row.group_id for row in rows if _observed_zero(row)}
            objects[object_id] = ObjectPredicateCensus(
                groups=len({row.group_id for row in rows}),
                positive_groups=len(positive),
                absence_groups=len(absent),
                family_groups=sum(group.startswith("CED:Family_") for group in positive),
                case_report_groups=sum(group.startswith("CED:Case_Report_") for group in positive),
                prevalence=len(positive) / group_count,
            )
            if definition.target_kind is not None:
                target_unit_sets[definition.target_kind].update((group, object_id) for group in positive)
        multi_target_sections, ambiguities = _identity_ambiguity(row for rows in rows_by_group.values() for row in rows)
        entries[key] = PredicateCensus(
            **definition.model_dump(),
            curated_lines=curated[predicate],
            snapshot_statements=source_counts[predicate],
            clinical_statements=sum(group.statements for group in groups.values()),
            target_units=(
                sum(group.positive_objects for group in groups.values()) if definition.target_kind is not None else 0
            ),
            candidate_universe_size=(
                len(kind_universe[definition.target_kind])
                if definition.target_kind is not None
                else len(predicate_universe[predicate])
            ),
            family_groups=sum(group.startswith("CED:Family_") for group in rows_by_group),
            case_report_groups=sum(group.startswith("CED:Case_Report_") for group in rows_by_group),
            groups_without_statement=group_count - len(groups),
            observed_zero_statements=zero_statements,
            supported_quantity_statements=supported,
            derived_quantity_statements=derived,
            unsupported_quantity_statements=unsupported,
            missing_quantity_statements=missing,
            supported_quantity_records=sum(len(group.quantities) for group in groups.values()),
            derived_quantity_records=sum(q.derived for group in groups.values() for q in group.quantities),
            missing_identity_lineage_statements=missing_lineage,
            fraction_compatible_odds_ratio_statements=fraction_like,
            source_sections_with_multiple_targets=multi_target_sections,
            identity_ambiguities=ambiguities,
            groups=groups,
            objects=objects,
        )
    target_kinds = sorted({entry.target_kind for entry in definitions.values() if entry.target_kind is not None})
    return ClinicalCensusReport(
        generated_at=generated_at or datetime.now(UTC),
        snapshot_id=snapshot.name,
        snapshot_manifest_sha256=sha256_file(manifest),
        curated_tables_sha256=curated_tables_sha256,
        clinical_groups=group_count,
        clinical_statements=len(clinical),
        group_target_kinds=target_kinds,
        target_units_by_kind={kind: len(target_unit_sets[kind]) for kind in target_kinds},
        unknown_predicates=sorted(key for key, entry in entries.items() if entry.kind_class == "unclassified"),
        predicates=dict(sorted(entries.items())),
    )
