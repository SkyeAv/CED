from __future__ import annotations

import json
import re
from itertools import combinations
from typing import Any

FAMILY_QUALIFIER_NAME = "population_context_qualifier"
FAMILY_QUALIFIER_KEYS = (
    f"biolink:{FAMILY_QUALIFIER_NAME}",
    f"AMALGAM:{FAMILY_QUALIFIER_NAME}",
    FAMILY_QUALIFIER_NAME,
)
FAMILY_ID_PATTERN = re.compile(r"^CED:Family_([1-9][0-9]*)$")
TREATMENT_PREDICATES = ("biolink:applied_to_treat", "biolink:treats")
TREATMENT_FREE_PREDICATES = frozenset(
    {
        *TREATMENT_PREDICATES,
        "biolink:contraindicated_in",
        "biolink:has_adverse_event",
        "biolink:recommended_for",
        "ced:managed_by",
    }
)
TREATMENT_FREE_CATEGORIES = frozenset(
    {
        "biolink:Treatment",
        "biolink:Drug",
        "biolink:SmallMolecule",
        "biolink:ChemicalEntity",
        "biolink:MolecularEntity",
        "biolink:ClinicalIntervention",
        "biolink:Procedure",
        "biolink:SurgicalProcedure",
    }
)


def family_qualifier_values(qualifiers: dict[str, Any]) -> list[str]:
    """Return sorted, unique family IDs from any supported qualifier namespace."""
    values: set[str] = set()
    for key, raw in qualifiers.items():
        if key != FAMILY_QUALIFIER_NAME and not key.endswith(f":{FAMILY_QUALIFIER_NAME}"):
            continue
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            if isinstance(item, str) and FAMILY_ID_PATTERN.fullmatch(item):
                values.add(item)
    return sorted(values)


def family_context_from_json(payload: str) -> str | None:
    """Extract one unambiguous family context; reject conflicting qualifier values."""
    values = family_qualifier_values(json.loads(payload))
    if len(values) > 1:
        raise ValueError(f"statement has conflicting family contexts: {', '.join(values)}")
    return values[0] if values else None


CLINICAL_ID_SQL_PATTERN = r"^CED:(Family_[1-9][0-9]*|Case_Report_PMC[0-9]+)$"


def _clinical_context_components(qualifier: str, subject: str, object_id: str) -> list[str]:
    return [
        f"CASE WHEN regexp_matches({expression}, '{CLINICAL_ID_SQL_PATTERN}') THEN {expression} ELSE NULL END"
        for expression in (qualifier, subject, object_id)
    ]


def clinical_context_sql(qualifier: str, subject: str, object_id: str) -> str:
    """Return a clinical split group, not a decoder feature identifying an endpoint."""
    return f"coalesce({', '.join(_clinical_context_components(qualifier, subject, object_id))})"


def clinical_context_conflict_sql(qualifier: str, subject: str, object_id: str) -> str:
    """Detect contradictory clinical contexts instead of letting coalesce order choose one."""
    components = _clinical_context_components(qualifier, subject, object_id)
    conflicts = [
        f"({left} IS NOT NULL AND {right} IS NOT NULL AND {left} <> {right})"
        for left, right in combinations(components, 2)
    ]
    return f"({' OR '.join(conflicts)})"


def is_treatment_predicate(predicate: str) -> bool:
    """Keep exposure/use and concrete treats targets distinct while recognizing either CURIE style."""
    return predicate in TREATMENT_PREDICATES or predicate.rsplit(":", 1)[-1] in {"applied_to_treat", "treats"}
