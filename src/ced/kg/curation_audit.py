"""Review exact HPO evidence without changing canonical or curated identifiers."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import duckdb

from ced.acquisition.base import sha256_file
from ced.kg.adapters.kgx_ndjson import read_ndjson
from ced.kg.adapters.tablassert import TablassertAdapter

HP_ID = re.compile(r"HP:[0-9]{7}\Z")
PHENOTYPE = "biolink:PhenotypicFeature"
HAS_PHENOTYPE = "biolink:has_phenotype"
type Endpoint = Literal["subject", "object"]
type MatchBasis = Literal["label", "exact_synonym"]
_ENDPOINTS: tuple[Endpoint, Endpoint] = ("subject", "object")


def _exact(text: str) -> str:
    return " ".join(text.casefold().split())


@dataclass(frozen=True, order=True)
class PhenotypeSlot:
    table: str
    section: str
    endpoint: Endpoint


@dataclass(frozen=True, order=True)
class PhenotypeUse:
    slot: PhenotypeSlot
    predicate: str
    entity_id: str
    label: str
    mapping_status: str


@dataclass(frozen=True)
class HpoRecord:
    hp_id: str
    label: str
    record_line: int
    exact_synonyms: tuple[str, ...] = ()  # Only from a record that explicitly declares EXACT scope.

    def __post_init__(self) -> None:
        if not HP_ID.fullmatch(self.hp_id) or self.record_line < 1 or not _exact(self.label):
            raise ValueError(f"invalid HPO evidence record: {self.hp_id!r}")
        if any(not _exact(term) for term in self.exact_synonyms):
            raise ValueError(f"empty exact synonym for {self.hp_id}")


class HpoEvidence(TypedDict):
    label: str
    matched_text: str
    term_url: str
    source_url: str
    record_line: int


class Proposal(TypedDict):
    ced_local_id: str
    hp_id: str
    match_basis: MatchBasis
    evidence: HpoEvidence


class SlotEvidence(TypedDict):
    table: str
    section: str
    endpoint: str
    predicate: str
    original_label: str


class AuditEntry(TypedDict):
    entity_id: str
    labels: list[str]
    status: Literal["resolved", "proposed", "unresolved"]
    reason: str
    exact_candidate_ids: list[str]
    proposal: Proposal | None
    rows: int
    uses: list[SlotEvidence]


def read_cached_hpo_labels(nodes: Path, expected_sha256: str) -> list[HpoRecord]:
    """Read only directly identified HP records in cached Ubergraph KGX, not xrefs.

    KGX does not establish a synonym's scope. Even a populated generic synonyms
    field cannot prove a literal HPO EXACT synonym.
    """
    if sha256_file(nodes) != expected_sha256:
        raise ValueError(f"cached HPO nodes checksum mismatch: {nodes}")
    records = []
    for line, value in read_ndjson(nodes):
        identifier = value.get("id")
        if not isinstance(identifier, str) or not HP_ID.fullmatch(identifier) or value.get("deprecated"):
            continue
        label = value.get("name")
        if isinstance(label, str) and _exact(label):
            records.append(HpoRecord(identifier, label, line))
    if not records:
        raise ValueError(f"cached HPO nodes contain no direct labeled HP records: {nodes}")
    return records


def curated_phenotype_slots(adapter: TablassertAdapter) -> dict[PhenotypeSlot, str]:
    """Inventory value slots using the same template expansion as the graph build."""
    _, sections = adapter.sections()
    slots: dict[PhenotypeSlot, str] = {}
    for section in sections:
        tcode = section.tcode
        annotations = {item.annotation: item.encoding for item in tcode.annotations}
        statement = tcode.statement
        for endpoint in _ENDPOINTS:
            value = getattr(statement, endpoint)
            if "PhenotypicFeature" not in (value.prioritize or []) and not (
                endpoint == "object" and annotations["ced_original_predicate"] == "has_phenotype"
            ):
                continue
            slot = PhenotypeSlot(str(annotations["ced_source_config"]), str(annotations["ced_section_index"]), endpoint)
            if value.method != "value" or not isinstance(value.encoding, str) or not _exact(value.encoding):
                raise ValueError(f"invalid curated phenotype value slot: {slot}")
            if slot in slots:
                raise ValueError(f"duplicate curated phenotype slot: {slot}")
            slots[slot] = value.encoding
    if not slots:
        raise ValueError("curated phenotype inventory is empty")
    return slots


def read_snapshot_phenotypes(snapshot: Path, slots: Mapping[PhenotypeSlot, str]) -> list[PhenotypeUse]:
    """Reconcile the curated table/section lineage with canonical CED phenotype endpoints.

    Tablassert's preferred category is a hint, not a filter. Include every
    curated phenotype slot even if fullmap returned another category; also
    include canonical phenotype endpoints on other predicates (e.g. indications).
    """
    with duckdb.connect(config={"threads": "1", "memory_limit": "1GB"}) as connection:
        typed = {
            row[0]
            for row in connection.execute(
                "SELECT id FROM read_parquet(?) WHERE list_contains(source_ids, 'ced') AND list_contains(categories, ?)",
                [str(snapshot / "nodes/*.parquet"), PHENOTYPE],
            ).fetchall()
        }
        rows = connection.execute(
            """SELECT predicate, subject, object,
                json_extract_string(attributes_json, '$.ced_source_config'),
                json_extract_string(attributes_json, '$.ced_section_index'),
                json_extract_string(attributes_json, '$.original_subject'),
                json_extract_string(attributes_json, '$.original_object'),
                json_extract_string(attributes_json, '$.subject_mapping_status'),
                json_extract_string(attributes_json, '$.object_mapping_status')
            FROM read_parquet(?) WHERE source_id = 'ced'""",
            [str(snapshot / "statements/*.parquet")],
        ).fetchall()
    uses: list[PhenotypeUse] = []
    seen: set[PhenotypeSlot] = set()
    for predicate, subject, obj, table, section, subject_text, object_text, subject_status, object_status in rows:
        for endpoint, entity, label, status in zip(
            _ENDPOINTS, (subject, obj), (subject_text, object_text), (subject_status, object_status), strict=True
        ):
            slot = PhenotypeSlot(table, section, endpoint)
            if entity not in typed and slot not in slots and not (endpoint == "object" and predicate == HAS_PHENOTYPE):
                continue
            if not table or not section or not label or not status:
                raise ValueError(f"missing CED phenotype lineage: {slot}, {entity}")
            if slot in slots:
                if label != slots[slot]:
                    raise ValueError(f"curated phenotype label mismatch at {slot}")
                seen.add(slot)
            uses.append(PhenotypeUse(slot, predicate, entity, label, status))
    missing = set(slots) - seen
    if missing:
        raise ValueError(f"missing curated phenotype slots in the snapshot: {sorted(missing)[:8]}")
    if not uses:
        raise ValueError("snapshot phenotype inventory is empty")
    return sorted(uses)


def audit_phenotypes(
    uses: Iterable[PhenotypeUse], records: Iterable[HpoRecord], *, source_url: str
) -> list[AuditEntry]:
    witness: dict[str, list[tuple[HpoRecord, MatchBasis, str]]] = defaultdict(list)
    for record in records:
        witness[_exact(record.label)].append((record, "label", record.label))
        for synonym in record.exact_synonyms:
            witness[_exact(synonym)].append((record, "exact_synonym", synonym))
    by_entity: dict[str, list[PhenotypeUse]] = defaultdict(list)
    for use in uses:
        by_entity[use.entity_id].append(use)

    entries: list[AuditEntry] = []
    for entity, items in sorted(by_entity.items()):
        labels = sorted({use.label for use in items})
        proposal = None
        candidates: set[str] = set()
        status: Literal["resolved", "proposed", "unresolved"] = "resolved"
        reason = "existing_nonlocal_mapping"
        if entity.startswith("CED:"):
            if any(use.mapping_status != "unresolved_local" for use in items):
                raise ValueError(f"unexpected local phenotype mapping status: {entity}")
            queries = [witness.get(normalized, []) for normalized in sorted({_exact(label) for label in labels})]
            matches = [value for query in queries for value in query]
            candidates = {value[0].hp_id for value in matches}
            status = "unresolved"
            if not candidates:
                reason = "no_supported_exact_match"
            elif len(candidates) > 1:
                reason = "ambiguous_exact_match"
            elif not all(queries):
                reason = "conflicting_or_unmatched_source_labels"
            else:
                record, basis, text = min(matches, key=lambda row: (row[1] != "label", row[0].record_line, row[2]))
                status, reason = "proposed", "unique_exact_match"
                proposal = Proposal(
                    ced_local_id=entity,
                    hp_id=record.hp_id,
                    match_basis=basis,
                    evidence={
                        "label": record.label,
                        "matched_text": text,
                        "term_url": f"https://purl.obolibrary.org/obo/{record.hp_id.replace(':', '_')}",
                        "source_url": source_url,
                        "record_line": record.record_line,
                    },
                )
        entries.append(
            {
                "entity_id": entity,
                "labels": labels,
                "status": status,
                "reason": reason,
                "exact_candidate_ids": sorted(candidates),
                "proposal": proposal,
                "rows": len(items),
                "uses": [
                    {
                        "table": use.slot.table,
                        "section": use.slot.section,
                        "endpoint": use.slot.endpoint,
                        "predicate": use.predicate,
                        "original_label": use.label,
                    }
                    for use in sorted(set(items))
                ],
            }
        )
    return entries


def audit_counts(entries: Iterable[AuditEntry]) -> dict[str, int]:
    """Include zeros explicitly so no proposal is not confused with a skipped audit."""
    counts = Counter(row["status"] for row in entries)
    return {status: counts[status] for status in ("resolved", "proposed", "unresolved")}
