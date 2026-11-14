from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from ced.analysis.schemas import FAMILY_EVIDENCE_SCHEMA, FAMILY_FEATURE_SCHEMA, FAMILY_PROFILE_SCHEMA
from ced.config.models import AnalysisSettings, RuntimeConfig
from ced.model.contexts import family_context_from_json

_FAMILY_PATTERN = re.compile(r"^CED:Family_([1-9][0-9]*)$")


@dataclass(frozen=True)
class FamilyInputs:
    profiles: list[dict[str, Any]]
    features: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    matrix: np.ndarray
    matrix_without_genotype: np.ndarray
    feature_columns: list[str]
    family_ids: list[str]


def _number(attributes: dict[str, Any], key: str) -> float | None:
    value = attributes.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _source_table(attributes: dict[str, Any]) -> str:
    return str(attributes.get("ced_source_config", ""))


def _publication(row: dict[str, Any]) -> str:
    publications = row.get("publications") or []
    return str(publications[0]) if publications else ""


def _family_id(value: str) -> int | None:
    match = _FAMILY_PATTERN.fullmatch(value)
    return int(match.group(1)) if match else None


def wilson_interval(count: int, denominator: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval; family members are not independent Bernoulli draws."""
    if denominator <= 0 or not 0 <= count <= denominator:
        raise ValueError("Wilson interval requires 0 <= count <= denominator and a positive denominator")
    proportion = count / denominator
    scale = 1 + z * z / denominator
    center = (proportion + z * z / (2 * denominator)) / scale
    margin = z * math.sqrt(proportion * (1 - proportion) / denominator + z * z / (4 * denominator**2)) / scale
    return max(0.0, center - margin), min(1.0, center + margin)


def _fraction(attributes: dict[str, Any], predicate: str) -> tuple[float | None, str]:
    effect = _number(attributes, "effect_size")
    if effect is None:
        return None, "missing_fraction"
    effect_type = attributes.get("effect_type")
    source = _source_table(attributes)
    if effect_type == "affected_fraction":
        derivation = "reported_affected_fraction"
    elif effect_type == "odds_ratio" and predicate.rsplit(":", 1)[-1] == "has_phenotype" and "/families/" in source:
        # The PMC2564495 family tables report fractions in the legacy effect_size field.
        # Preserve the original record and make the reinterpretation explicit in every row.
        if not 0 <= effect <= 1:
            raise ValueError(f"family affected fraction outside [0,1]: {effect}")
        derivation = "reported_family_fraction_legacy_effect_type_odds_ratio"
    else:
        return None, "uninterpreted_effect_size_not_a_fraction"
    if not 0 <= effect <= 1:
        raise ValueError(f"affected fraction outside [0,1]: {effect}")
    return effect, derivation


def _evidence(row: dict[str, Any], family_id: str) -> dict[str, Any]:
    attributes = row["attributes_parsed"]
    return {
        "family_id": family_id,
        "role": "direct_family_profile",
        "statement_id": row["id"],
        "subject": row["subject"],
        "predicate": row["predicate"],
        "object": row["object"],
        "qualifiers_json": row["qualifiers_json"],
        "attributes_json": row["attributes_json"],
        "publications": row.get("publications") or [],
        "sources_json": row["sources_json"],
        "source_table": _source_table(attributes),
    }


def build_family_inputs(
    statements: pa.Table, nodes: pa.Table, settings: AnalysisSettings, *, model_counts: tuple[int, int] = (0, 0)
) -> FamilyInputs:
    """Build canonical family rows while preserving zero, missing, fractions, and provenance."""
    expected = [f"CED:Family_{number}" for number in range(1, settings.expected_families + 1)]
    expected_set = set(expected)
    rows = statements.to_pylist()
    names = nodes.to_pylist()
    known_families = {row["id"] for row in names if _family_id(str(row["id"])) is not None}
    if known_families != expected_set:
        missing = sorted(expected_set - known_families)
        raise ValueError(f"canonical family set is incomplete: missing {missing}")
    node_names = {row["id"]: (row.get("names") or [row.get("original_label") or row["id"]])[0] for row in names}
    family_sizes: dict[str, set[int]] = {family: set() for family in expected}
    variants: dict[str, set[str]] = {family: set() for family in expected}
    observations: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    evidence: list[dict[str, Any]] = []
    for row in rows:
        attributes = json.loads(row["attributes_json"] or "{}")
        row["attributes_parsed"] = attributes
        direct = _family_id(str(row["subject"]))
        context = family_context_from_json(row["qualifiers_json"] or "{}")
        families = [row["subject"]] if direct else ([context] if context else [])
        for family_id in families:
            if family_id not in expected_set:
                continue
            evidence.append(_evidence(row, family_id))
        if direct is None or row["subject"] not in expected_set:
            continue
        family_id = row["subject"]
        predicate = row["predicate"].rsplit(":", 1)[-1]
        if predicate == "has_mutation":
            denominator = _number(attributes, "study_size")
            if denominator is not None and denominator > 0:
                family_sizes[family_id].add(int(denominator))
            variants[family_id].add(row["object"])
            kind = "genotype"
        elif predicate == "has_phenotype":
            kind = "phenotype"
        else:
            continue
        observations.setdefault((family_id, row["object"], kind), []).append(row)
    profiles: list[dict[str, Any]] = []
    for family_id in expected:
        sizes = family_sizes[family_id]
        if len(sizes) != 1:
            raise ValueError(f"{family_id} requires one verified family size; found {sorted(sizes)}")
        n_family = next(iter(sizes))
        profiles.append(
            {
                "family_id": family_id,
                "family_number": _family_id(family_id),
                "n_family": n_family,
                "family_size_source": "family-level has_mutation study_size",
                "verified_variants": sorted(variants[family_id]),
                "full_model_count": model_counts[0],
                "treatment_free_model_count": model_counts[1],
            }
        )
    features: list[dict[str, Any]] = []
    feature_keys = sorted({(feature, kind) for _, feature, kind in observations})
    for family_id in expected:
        for feature_id, kind in feature_keys:
            matches = observations.get((family_id, feature_id, kind), [])
            # The largest direct family denominator is the display value; all exact
            # statements remain in family_evidence rather than being pooled as independent.
            row = (
                max(matches, key=lambda item: (_number(item["attributes_parsed"], "study_size") or 0, item["id"]))
                if matches
                else None
            )
            if row is None:
                features.append(
                    {
                        "family_id": family_id,
                        "feature_id": feature_id,
                        "feature_name": node_names.get(feature_id, feature_id),
                        "feature_kind": kind,
                        "observed": False,
                        "observed_zero": False,
                        "affected_fraction": None,
                        "denominator": None,
                        "affected_count": None,
                        "count_derived": False,
                        "uncertainty_low": None,
                        "uncertainty_high": None,
                        "statement_id": None,
                        "source_id": None,
                        "publication_id": None,
                        "source_table": None,
                        "derivation": "missing_not_asserted_for_family",
                    }
                )
                continue
            attributes = row["attributes_parsed"]
            denominator_value = _number(attributes, "study_size")
            denominator = int(denominator_value) if denominator_value and denominator_value > 0 else None
            fraction, derivation = _fraction(attributes, row["predicate"])
            reported_count = _number(attributes, "number_of_cases")
            count = int(reported_count) if reported_count is not None else None
            derived = False
            if count is None and fraction is not None and denominator is not None:
                count = round(fraction * denominator)
                derived = True
            low = high = None
            if count is not None and denominator is not None:
                low, high = wilson_interval(count, denominator)
            features.append(
                {
                    "family_id": family_id,
                    "feature_id": feature_id,
                    "feature_name": node_names.get(feature_id, feature_id),
                    "feature_kind": kind,
                    "observed": True,
                    "observed_zero": kind == "phenotype" and fraction == 0,
                    "affected_fraction": fraction if kind == "phenotype" else None,
                    "denominator": denominator,
                    "affected_count": count,
                    "count_derived": derived,
                    "uncertainty_low": low,
                    "uncertainty_high": high,
                    "statement_id": row["id"],
                    "source_id": row["source_id"],
                    "publication_id": _publication(row),
                    "source_table": _source_table(attributes),
                    "derivation": derivation,
                }
            )
    # Two columns per feature retain the observed/missing mask. Observed zero is
    # fraction=0 with mask=1; missing is fraction=0 with mask=0.
    columns = [f"{kind}:{feature}" for feature, kind in feature_keys]
    matrix = np.zeros((len(expected), len(columns) * 2), dtype=np.float64)
    without_genotype_columns = [index for index, column in enumerate(columns) if not column.startswith("genotype:")]
    family_positions = {family: index for index, family in enumerate(expected)}
    column_positions = {column: index for index, column in enumerate(columns)}
    for row in features:
        column = column_positions[f"{row['feature_kind']}:{row['feature_id']}"]
        family = family_positions[row["family_id"]]
        matrix[family, 2 * column] = (
            row["affected_fraction"] if row["affected_fraction"] is not None else float(row["observed"])
        )
        matrix[family, 2 * column + 1] = float(row["observed"])
    expanded_without_genotype = [index for column in without_genotype_columns for index in (2 * column, 2 * column + 1)]
    return FamilyInputs(
        profiles=profiles,
        features=features,
        evidence=sorted(evidence, key=lambda row: (row["family_id"], row["statement_id"])),
        matrix=matrix,
        matrix_without_genotype=matrix[:, expanded_without_genotype],
        feature_columns=columns,
        family_ids=expected,
    )


def load_family_inputs(
    runtime: RuntimeConfig, dataset_root: Path, settings: AnalysisSettings, *, model_counts: tuple[int, int] = (0, 0)
) -> FamilyInputs:
    document = json.loads((dataset_root / "manifest.json").read_text())
    snapshot = runtime.artifact_path("snapshots", document["snapshot_id"])
    connection = duckdb.connect()
    try:
        statements = connection.execute(
            f"""SELECT * FROM read_parquet('{snapshot}/statements/*.parquet')
            WHERE regexp_matches(subject, '^CED:Family_[0-9]+$')
               OR qualifiers_json ILIKE '%population_context_qualifier%'"""
        ).fetch_arrow_table()
        connection.register("family_statements", statements)
        nodes = connection.execute(
            f"""SELECT * FROM read_parquet('{snapshot}/nodes/*.parquet') n
            WHERE regexp_matches(n.id, '^CED:Family_[0-9]+$')
               OR n.id IN (SELECT object FROM family_statements)"""
        ).fetch_arrow_table()
    finally:
        connection.close()
    return build_family_inputs(statements, nodes, settings, model_counts=model_counts)


def empty_family_table(schema: pa.Schema) -> pa.Table:
    return pa.Table.from_pylist([], schema=schema)


__all__ = [
    "FAMILY_EVIDENCE_SCHEMA",
    "FAMILY_FEATURE_SCHEMA",
    "FAMILY_PROFILE_SCHEMA",
    "FamilyInputs",
    "build_family_inputs",
    "empty_family_table",
    "load_family_inputs",
    "wilson_interval",
]
