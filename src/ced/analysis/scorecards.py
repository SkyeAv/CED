from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa

from ced.analysis.io import write_table
from ced.analysis.schemas import RANKING_SCHEMA


def personalization_metrics(
    global_rankings: pa.Table, family_rankings: pa.Table, *, model_seeds: int, top_k: int
) -> list[dict[str, Any]]:
    connection = duckdb.connect()
    try:
        connection.register("global_ranking", global_rankings)
        connection.register("family_ranking", family_rankings)
        return (
            connection.execute(
                """SELECT f.family_id, f.predicate,
                corr(f.rank::DOUBLE, g.rank::DOUBLE) AS spearman,
                ?::INTEGER AS top_k,
                sum(CASE WHEN f.rank <= ? AND g.rank <= ? THEN 1 ELSE 0 END)::INTEGER AS shared_top_k,
                sum(CASE WHEN f.rank <= ? AND g.rank <= ? THEN 1 ELSE 0 END) < least(?, count(*)) AS changed_top_k,
                max(abs(f.context_delta_mean)) AS max_absolute_context_delta,
                ?::INTEGER AS model_seeds
            FROM family_ranking f JOIN global_ranking g
              ON f.predicate = g.predicate AND f.candidate_id = g.candidate_id
            WHERE f.candidate_kind = 'drug' AND g.candidate_kind = 'drug'
            GROUP BY f.family_id, f.predicate ORDER BY f.family_id, f.predicate""",
                [top_k, top_k, top_k, top_k, top_k, top_k, model_seeds],
            )
            .fetch_arrow_table()
            .to_pylist()
        )
    finally:
        connection.close()


def scorecard_rows(family_rankings: pa.Table, *, top_k: int) -> list[dict[str, Any]]:
    connection = duckdb.connect()
    try:
        connection.register("family_ranking", family_rankings)
        return (
            connection.execute(
                """WITH sections AS (
                SELECT family_id, predicate, 'known' AS section, candidate_id, candidate_name,
                    raw_score_mean, probability_mean, association_status, repurposing_status, safety_status,
                    supporting_evidence_ids, rank,
                    row_number() OVER (PARTITION BY family_id, predicate ORDER BY rank) AS item_rank
                FROM family_ranking WHERE association_status = 'known_family_association'
                UNION ALL
                SELECT family_id, predicate, 'novel', candidate_id, candidate_name,
                    raw_score_mean, probability_mean, association_status, repurposing_status, safety_status,
                    supporting_evidence_ids, rank,
                    row_number() OVER (PARTITION BY family_id, predicate ORDER BY rank) AS item_rank
                FROM family_ranking
                WHERE candidate_kind = 'drug' AND association_status LIKE 'new_%' AND unflagged
                UNION ALL
                SELECT family_id, predicate, 'procedure', candidate_id, candidate_name,
                    raw_score_mean, probability_mean, association_status, repurposing_status, safety_status,
                    supporting_evidence_ids, rank,
                    row_number() OVER (PARTITION BY family_id, predicate ORDER BY rank) AS item_rank
                FROM family_ranking WHERE candidate_kind = 'procedure')
            SELECT family_id, predicate, section, item_rank, candidate_id, candidate_name,
                raw_score_mean, probability_mean, association_status, repurposing_status, safety_status,
                supporting_evidence_ids
            FROM sections WHERE item_rank <= ? ORDER BY family_id, predicate, section, item_rank""",
                [top_k],
            )
            .fetch_arrow_table()
            .to_pylist()
        )
    finally:
        connection.close()


def write_scorecards(root: Path, rows: list[dict[str, Any]], family_ids: list[str]) -> None:
    write_table(root, "family_scorecards", rows)
    by_family: dict[str, list[dict[str, Any]]] = {family_id: [] for family_id in family_ids}
    for row in rows:
        by_family.setdefault(row["family_id"], []).append(row)
    for family_id, items in sorted(by_family.items()):
        lines = [
            f"# {family_id} treatment hypothesis scorecard",
            "",
            "Association scores are not clinical-benefit probabilities. Null calibrated probabilities mean insufficient support.",
            "Novel shortlists exclude contraindication-flagged candidates; absence of a flag is not evidence of safety.",
            "",
        ]
        for predicate in sorted({row["predicate"] for row in items}):
            lines.append(f"## {predicate}")
            lines.append("")
            for section in ("known", "novel", "procedure"):
                selected = [row for row in items if row["predicate"] == predicate and row["section"] == section]
                if not selected:
                    continue
                lines.append(f"### {section}")
                lines.append("")
                for row in selected:
                    probability = (
                        f"{row['probability_mean']:.4f}" if row["probability_mean"] is not None else "not calibrated"
                    )
                    evidence = ", ".join(row["supporting_evidence_ids"]) or "no direct family statement"
                    lines.append(
                        f"{row['item_rank']}. `{row['candidate_id']}` ({row['candidate_name']}): "
                        f"score={row['raw_score_mean']:.6g}, calibrated_association={probability}, "
                        f"status={row['association_status']}, regulatory={row['repurposing_status']}, "
                        f"safety={row['safety_status']}; evidence: {evidence}."
                    )
                lines.append("")
        destination = root / "treatments/scorecards" / f"{family_id.replace(':', '-').replace('_', '-')}.md"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


__all__ = ["RANKING_SCHEMA", "personalization_metrics", "scorecard_rows", "write_scorecards"]
