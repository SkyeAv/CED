from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa

from ced.analysis.io import write_table
from ced.analysis.schemas import (
    CANDIDATE_SCHEMA,
    EXCLUSION_SCHEMA,
    OBSERVED_ASSOCIATION_SCHEMA,
    RANKING_SCHEMA,
)
from ced.config.models import MAX_CPU_WORKERS, AnalysisSettings, duckdb_threads
from ced.model.contexts import TREATMENT_PREDICATES, family_context_from_json
from ced.model.inference import REQUEST_SCHEMA


@dataclass(frozen=True)
class CandidateRequestPlan:
    subjects: list[dict[str, Any]]
    ced: dict[str, Any]
    families: list[dict[str, Any]]
    predicates: list[tuple[str, int]]


@dataclass(frozen=True)
class TreatmentInputs:
    candidates: list[dict[str, Any]]
    observed: list[dict[str, Any]]
    exclusions: list[dict[str, Any]]
    request_plan: CandidateRequestPlan
    calibration_requests: list[dict[str, Any]]


@dataclass(frozen=True)
class RankingOutputs:
    global_rankings: pa.Table
    family_rankings: pa.Table
    novel: pa.Table
    procedures: pa.Table


def _request_id(kind: str, subject: str, predicate: str, object_id: str, context: str | None, suffix: str = "") -> str:
    return hashlib.sha256(
        f"{kind}\0{subject}\0{predicate}\0{object_id}\0{context or ''}\0{suffix}".encode()
    ).hexdigest()


def _candidate_kind(categories: list[str], settings: AnalysisSettings) -> str | None:
    values = set(categories)
    if values.intersection(settings.drug_categories):
        return "drug"
    if values.intersection(settings.procedure_categories):
        return "procedure"
    return None


def _request(
    kind: str,
    subject: dict[str, Any],
    predicate: str,
    object_id: dict[str, Any],
    context: dict[str, Any] | None,
    relation_id: int,
    *,
    label: int,
    statement_id: str | None = None,
    group_id: str | None = None,
    split: str | None = None,
    suffix: str = "",
) -> dict[str, Any]:
    return {
        "request_id": _request_id(
            kind, subject["id"], predicate, object_id["id"], context["id"] if context else None, suffix
        ),
        "request_kind": kind,
        "subject": subject["id"],
        "predicate": predicate,
        "object": object_id["id"],
        "context_id": context and context["id"],
        "statement_id": statement_id,
        "group_id": group_id,
        "split": split,
        "label": label,
        "subject_index": subject["idx"],
        "relation_id": relation_id,
        "object_index": object_id["idx"],
        "context_index": context["idx"] if context else -1,
    }


def candidate_request_batches(plan: CandidateRequestPlan, batch_size: int = 65_536) -> Iterator[pa.Table]:
    """Generate the complete frozen candidate universe without a full Python-row materialization."""
    if batch_size < 1:
        raise ValueError("candidate request batch size must be positive")

    def rows() -> Iterator[dict[str, Any]]:
        for subject in plan.subjects:
            for predicate, relation_id in plan.predicates:
                yield _request("candidate", subject, predicate, plan.ced, None, relation_id, label=-1)
                for family in plan.families:
                    yield _request("candidate", subject, predicate, plan.ced, family, relation_id, label=-1)

    iterator = rows()
    while batch := list(islice(iterator, batch_size)):
        yield pa.Table.from_pylist(batch, schema=REQUEST_SCHEMA)


def build_treatment_inputs(
    statements: pa.Table,
    entities: pa.Table,
    relations: pa.Table,
    topology: pa.Table,
    settings: AnalysisSettings,
    *,
    negative_count: int,
    split_seed: int,
) -> TreatmentInputs:
    """Freeze candidates, evidence, regulatory flags, and qualifier-aware held-out negatives."""
    if not settings.ced_entity_id:
        raise ValueError("analysis.ced_entity_id must be configured before treatment inference")
    entity_by_id = {row["id"]: row for row in entities.to_pylist()}
    if settings.ced_entity_id not in entity_by_id:
        raise ValueError(f"CED entity is absent from prepared entities: {settings.ced_entity_id}")
    ced = entity_by_id[settings.ced_entity_id]
    expected_families = [f"CED:Family_{number}" for number in range(1, settings.expected_families + 1)]
    missing_families = [family for family in expected_families if family not in entity_by_id]
    if missing_families:
        raise ValueError(f"prepared entities are missing families: {missing_families}")
    relation_by_id = {row["id"]: row for row in relations.to_pylist()}
    predicates = [predicate for predicate in TREATMENT_PREDICATES if predicate in relation_by_id]
    if not predicates:
        raise ValueError("neither applied_to_treat nor treats is present in prepared relations")
    canonical = statements.to_pylist()
    observed_rows = [
        row for row in canonical if row["object"] == settings.ced_entity_id and row["predicate"] in predicates
    ]
    candidate_rows: dict[str, dict[str, Any]] = {}
    for row in entity_by_id.values():
        kind = _candidate_kind(row.get("categories") or [], settings)
        if kind is not None:
            candidate_rows[row["id"]] = {"entity": row, "candidate_kind": kind}
    for row in observed_rows:
        if row["subject"] not in candidate_rows:
            entity = entity_by_id.get(row["subject"])
            if entity is not None:
                candidate_rows[row["subject"]] = {"entity": entity, "candidate_kind": "procedure"}
    approvals: dict[str, list[dict[str, Any]]] = {candidate: [] for candidate in candidate_rows}
    contraindications: dict[str, list[dict[str, Any]]] = {candidate: [] for candidate in candidate_rows}
    observed: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    for row in canonical:
        subject = row["subject"]
        if subject not in candidate_rows:
            continue
        attributes = json.loads(row["attributes_json"] or "{}")
        if row["predicate"] in settings.approval_predicates and row["source_id"] in settings.approval_sources:
            approvals[subject].append(row)
        family = family_context_from_json(row["qualifiers_json"] or "{}")
        if row["predicate"].rsplit(":", 1)[-1] == "contraindicated_in" and (
            row["object"] == settings.ced_entity_id or family in expected_families
        ):
            contraindications[subject].append(row)
            exclusions.append(
                {
                    "candidate_id": subject,
                    "predicate": row["predicate"],
                    "object": row["object"],
                    "family_id": family,
                    "reason": "contraindicated_in_CED_or_family",
                    "source_id": row["source_id"],
                    "statement_id": row["id"],
                }
            )
    for row in observed_rows:
        family = family_context_from_json(row["qualifiers_json"] or "{}")
        attributes = json.loads(row["attributes_json"] or "{}")
        observed.append(
            {
                "statement_id": row["id"],
                "subject": row["subject"],
                "predicate": row["predicate"],
                "object": row["object"],
                "family_id": family,
                "scope": "family" if family else "global",
                "source_id": row["source_id"],
                "publications": row.get("publications") or [],
                "sources_json": row["sources_json"],
                "qualifiers_json": row["qualifiers_json"],
                "attributes_json": row["attributes_json"],
                "source_table": str(attributes.get("ced_source_config", "")),
            }
        )
    candidates: list[dict[str, Any]] = []
    for candidate_id in sorted(candidate_rows):
        metadata = candidate_rows[candidate_id]
        evidence = approvals[candidate_id]
        jurisdictions = sorted(
            {str(json.loads(row["attributes_json"] or "{}").get("jurisdiction", "not_reported")) for row in evidence}
        )
        candidates.append(
            {
                "candidate_id": candidate_id,
                "candidate_name": (metadata["entity"].get("names") or [candidate_id])[0],
                "candidate_kind": metadata["candidate_kind"],
                "categories": metadata["entity"].get("categories") or [],
                "approval_status": "approved" if evidence else "status_unknown",
                "jurisdiction": ";".join(jurisdictions) if jurisdictions else "not_reported",
                "approved_indications": sorted({row["object"] for row in evidence}),
                "approval_source_ids": sorted({row["source_id"] for row in evidence}),
                "safety_status": "contraindication_flagged"
                if contraindications[candidate_id]
                else "not_flagged_in_available_evidence",
            }
        )
    request_plan = CandidateRequestPlan(
        subjects=[candidate_rows[candidate_id]["entity"] for candidate_id in sorted(candidate_rows)],
        ced=ced,
        families=[entity_by_id[family] for family in expected_families],
        predicates=[(predicate, relation_by_id[predicate]["idx"]) for predicate in predicates],
    )
    topology_by_id = {row["statement_id"]: row for row in topology.to_pylist()}
    known_pairs = {(row["subject"], row["predicate"]) for row in observed}
    calibration: list[dict[str, Any]] = []
    for evidence in sorted(observed, key=lambda row: row["statement_id"]):
        split_row = topology_by_id.get(evidence["statement_id"])
        if not split_row or split_row["split"] not in {1, 2}:
            continue
        split = "validation" if split_row["split"] == 1 else "test"
        subject = candidate_rows[evidence["subject"]]["entity"]
        context = entity_by_id[evidence["family_id"]] if evidence["family_id"] else None
        relation_id = relation_by_id[evidence["predicate"]]["idx"]
        calibration.append(
            _request(
                "calibration",
                subject,
                evidence["predicate"],
                ced,
                context,
                relation_id,
                label=1,
                statement_id=evidence["statement_id"],
                group_id=split_row["group_id"],
                split=split,
            )
        )
        kind = candidate_rows[evidence["subject"]]["candidate_kind"]
        positive_id = str(evidence["statement_id"])
        pool = [
            candidate
            for candidate, metadata in candidate_rows.items()
            if metadata["candidate_kind"] == kind and (candidate, evidence["predicate"]) not in known_pairs
        ]
        ranked_pool = sorted(
            pool,
            key=lambda candidate: hashlib.sha256(f"{split_seed}\0{positive_id}\0{candidate}".encode()).hexdigest(),
        )
        if len(ranked_pool) < negative_count:
            raise ValueError(f"declared {kind} negative pool is too small for {positive_id}")
        for candidate in ranked_pool[:negative_count]:
            calibration.append(
                _request(
                    "calibration",
                    candidate_rows[candidate]["entity"],
                    evidence["predicate"],
                    ced,
                    context,
                    relation_id,
                    label=0,
                    statement_id=f"{positive_id}:negative:{candidate}",
                    group_id=split_row["group_id"],
                    split=split,
                    suffix="frozen-negative",
                )
            )
    return TreatmentInputs(candidates, observed, exclusions, request_plan, calibration)


def aggregate_rankings(
    run_scores: dict[str, pa.Table | Path],
    candidates: list[dict[str, Any]],
    observed: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
    settings: AnalysisSettings,
    *,
    memory_limit: str = "4GB",
    threads: int | None = None,
    temp_directory: Path | None = None,
) -> RankingOutputs:
    """Aggregate rankings with bounded DuckDB queries; callers may pass up to 80 threads."""
    if not run_scores:
        raise ValueError("at least one inference score table is required")
    threads = duckdb_threads() if threads is None else threads
    if not 1 <= threads <= MAX_CPU_WORKERS:
        raise ValueError(f"threads must be between 1 and {MAX_CPU_WORKERS}")
    connection = duckdb.connect()
    try:
        connection.execute("SET memory_limit=?", [memory_limit])
        connection.execute("SET threads=?", [threads])
        if temp_directory is not None:
            temp_directory.mkdir(parents=True, exist_ok=True)
            connection.execute("SET temp_directory=?", [str(temp_directory)])
        connection.register("candidate_metadata", pa.Table.from_pylist(candidates, schema=CANDIDATE_SCHEMA))
        connection.register("evidence", pa.Table.from_pylist(observed, schema=OBSERVED_ASSOCIATION_SCHEMA))
        connection.register("safety", pa.Table.from_pylist(exclusions, schema=EXCLUSION_SCHEMA))
        connection.execute(
            """CREATE TEMP VIEW any_evidence AS
            SELECT subject, predicate, array_agg(statement_id ORDER BY statement_id) AS ids FROM evidence GROUP BY ALL;
            CREATE TEMP VIEW exact_evidence AS
            SELECT subject, predicate, family_id, array_agg(statement_id ORDER BY statement_id) AS ids
            FROM evidence WHERE family_id IS NOT NULL GROUP BY ALL;
            CREATE TEMP VIEW exact_safety AS SELECT DISTINCT candidate_id, family_id FROM safety WHERE family_id IS NOT NULL;"""
        )
        unions = []
        for index, (run_id, scores) in enumerate(sorted(run_scores.items())):
            if isinstance(scores, Path):
                escaped = str(scores).replace("'", "''")
                connection.execute(f"CREATE TEMP VIEW scores_{index} AS SELECT * FROM read_parquet('{escaped}')")
            else:
                connection.register(f"scores_{index}", scores)
            observed_runs = {
                row[0] for row in connection.execute(f"SELECT DISTINCT run_id FROM scores_{index}").fetchall()
            }
            if observed_runs - {run_id}:
                raise ValueError(f"score table run_id does not match {run_id}")
            unions.append(
                f"""SELECT s.*, c.candidate_name, c.candidate_kind,
                c.approval_status, c.approved_indications, c.safety_status,
                row_number() OVER (PARTITION BY s.predicate, s.context_id, c.candidate_kind
                                   ORDER BY s.raw_score DESC, s.subject) AS seed_rank
                FROM scores_{index} s JOIN candidate_metadata c ON s.subject = c.candidate_id"""
            )
        ced_literal = settings.ced_entity_id.replace("'", "''")
        ranking = connection.execute(
            f"""WITH all_scores AS ({" UNION ALL ".join(unions)}),
            aggregated AS (
                SELECT s.context_id AS family_id, s.predicate, s.subject AS candidate_id,
                    any_value(s.object) AS ced_id, any_value(s.candidate_name) AS candidate_name,
                    any_value(s.candidate_kind) AS candidate_kind, any_value(s.approval_status) AS approval_status,
                    any_value(s.approved_indications) AS approved_indications, any_value(s.safety_status) AS base_safety,
                    avg(s.raw_score) AS raw_score_mean, coalesce(stddev_pop(s.raw_score), 0) AS raw_score_std,
                    avg(s.training_raw_score) AS calibration_score_mean, avg(s.global_raw_score) AS global_score_mean,
                    avg(s.raw_score - s.global_raw_score) AS context_delta_mean,
                    coalesce(stddev_pop(s.raw_score - s.global_raw_score), 0) AS context_delta_std,
                    avg(s.seed_rank) AS rank_mean, coalesce(stddev_pop(s.seed_rank), 0) AS rank_std
                FROM all_scores s GROUP BY s.context_id, s.predicate, s.subject),
            joined AS (
                SELECT a.*, any_e.ids AS any_ids, exact_e.ids AS exact_ids, exact_s.family_id AS family_safety
                FROM aggregated a
                LEFT JOIN any_evidence any_e ON a.candidate_id = any_e.subject AND a.predicate = any_e.predicate
                LEFT JOIN exact_evidence exact_e ON a.candidate_id = exact_e.subject AND a.predicate = exact_e.predicate
                    AND a.family_id = exact_e.family_id
                LEFT JOIN exact_safety exact_s ON a.candidate_id = exact_s.candidate_id AND a.family_id = exact_s.family_id)
            SELECT family_id,
                CASE WHEN family_id IS NULL THEN 'global_' ELSE 'family_' END || candidate_kind AS scope,
                predicate, candidate_id, candidate_name, candidate_kind,
                CASE WHEN exact_ids IS NOT NULL THEN 'known_family_association'
                     WHEN any_ids IS NOT NULL AND family_id IS NULL THEN 'known_global_association'
                     WHEN any_ids IS NOT NULL THEN 'new_to_family' ELSE 'new_to_CED' END AS association_status,
                raw_score_mean, raw_score_std, calibration_score_mean, global_score_mean, context_delta_mean, context_delta_std,
                row_number() OVER (PARTITION BY family_id, predicate, candidate_kind ORDER BY raw_score_mean DESC, candidate_id)
                    AS rank, rank_mean, rank_std,
                NULL::DOUBLE AS probability_mean, 'not_calibrated' AS probability_status, NULL::VARCHAR AS calibration_id,
                approval_status,
                CASE WHEN approval_status = 'approved' AND list_contains(approved_indications, '{ced_literal}') THEN 'approved_for_CED'
                     WHEN approval_status = 'approved' THEN 'off_label' ELSE 'status_unknown' END AS repurposing_status,
                CASE WHEN family_safety IS NOT NULL OR base_safety = 'contraindication_flagged'
                     THEN 'contraindication_flagged' ELSE base_safety END AS safety_status,
                NOT (family_safety IS NOT NULL OR base_safety = 'contraindication_flagged') AS unflagged,
                coalesce(exact_ids, any_ids, []) AS supporting_evidence_ids
            FROM joined"""
        ).fetch_arrow_table()
        # DuckDB produces int64 ranks and list types compatible with the declared schema.
        ranking = ranking.select(RANKING_SCHEMA.names).cast(RANKING_SCHEMA)
        connection.register("ranked", ranking)
        global_rows = connection.execute(
            "SELECT * FROM ranked WHERE family_id IS NULL ORDER BY predicate, rank, candidate_kind, candidate_id"
        ).fetch_arrow_table()
        family_rows = connection.execute(
            """SELECT * FROM ranked WHERE family_id IS NOT NULL
            ORDER BY family_id, predicate, rank, candidate_kind, candidate_id"""
        ).fetch_arrow_table()
        novel = connection.execute(
            """WITH shortlist AS (
                SELECT *, row_number() OVER (PARTITION BY scope, family_id, predicate ORDER BY rank) AS shortlist_rank
                FROM ranked WHERE candidate_kind = 'drug' AND association_status LIKE 'new_%' AND unflagged)
            SELECT * FROM shortlist WHERE shortlist_rank <= ? ORDER BY scope, family_id, predicate, rank""",
            [settings.top_candidates],
        ).fetch_arrow_table()
        procedures = connection.execute(
            "SELECT * FROM ranked WHERE candidate_kind = 'procedure' ORDER BY scope, family_id, predicate, rank"
        ).fetch_arrow_table()
        return RankingOutputs(
            global_rows.select(RANKING_SCHEMA.names).cast(RANKING_SCHEMA),
            family_rows.select(RANKING_SCHEMA.names).cast(RANKING_SCHEMA),
            novel.select(RANKING_SCHEMA.names).cast(RANKING_SCHEMA),
            procedures.select(RANKING_SCHEMA.names).cast(RANKING_SCHEMA),
        )
    finally:
        connection.close()


def write_rankings(root: Path, outputs: RankingOutputs) -> None:
    write_table(root, "global_treatment_rankings", outputs.global_rankings)
    write_table(root, "family_treatment_rankings", outputs.family_rankings)
    write_table(root, "novel_candidates", outputs.novel)
    write_table(root, "procedure_rankings", outputs.procedures)


__all__ = [
    "REQUEST_SCHEMA",
    "RankingOutputs",
    "TreatmentInputs",
    "aggregate_rankings",
    "build_treatment_inputs",
    "write_rankings",
]
