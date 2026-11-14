"""Hits@10-first candidate selection over exact filtered validation metrics.

Selection reads validation metrics only: the test split stays sealed until one
candidate is frozen, so a lucky test run can never choose itself. MRR is the
documented tie-break so equally precise candidates still order deterministically;
a full tie on both raises instead of picking silently.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from ced.acquisition.base import atomic_write_json

SELECTION_FILE = "selection.json"
PRIMARY_METRIC = "hits@10"
TIE_BREAK_METRIC = "mrr"


class CandidateMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mrr: float
    hits: dict[str, float]


class CandidateRecord(BaseModel):
    """One trained candidate. ``test`` is recorded for reporting and never read by selection."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    validation: CandidateMetrics
    test: CandidateMetrics | None = None


class SelectionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_metric: str
    tie_break_metric: str
    run_id: str
    validation: CandidateMetrics
    candidates: list[CandidateRecord]


def _validation_key(record: CandidateRecord) -> tuple[float, float]:
    """Return the (hits@10, MRR) ranking key, rejecting missing or nonfinite metrics."""
    hits = record.validation.hits.get(PRIMARY_METRIC)
    if hits is None:
        raise ValueError(f"candidate {record.run_id} validation metrics are missing {PRIMARY_METRIC}")
    values = np.array([hits, record.validation.mrr], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"candidate {record.run_id} validation metrics contain nonfinite values")
    return (float(hits), float(record.validation.mrr))


def select_candidate(candidates: Sequence[CandidateRecord]) -> SelectionRecord:
    """Pick the validation hits@10 winner, breaking exact ties by validation MRR."""
    if not candidates:
        raise ValueError("candidate selection requires at least one candidate")
    scored = [_validation_key(record) for record in candidates]
    best_index = max(range(len(scored)), key=scored.__getitem__)
    best_key = scored[best_index]
    tied = [record.run_id for record, key in zip(candidates, scored, strict=True) if key == best_key]
    if len(tied) > 1:
        raise ValueError(
            f"candidates {sorted(tied)} tie on validation {PRIMARY_METRIC} and {TIE_BREAK_METRIC}; "
            "selection would be arbitrary"
        )
    winner = candidates[best_index]
    return SelectionRecord(
        primary_metric=PRIMARY_METRIC,
        tie_break_metric=TIE_BREAK_METRIC,
        run_id=winner.run_id,
        validation=winner.validation,
        candidates=list(candidates),
    )


def write_selection(runs_root: Path, record: SelectionRecord) -> Path:
    path = runs_root / SELECTION_FILE
    atomic_write_json(path, record.model_dump(mode="json"))
    return path


def read_selection(runs_root: Path) -> SelectionRecord:
    """Load a written selection record; the winner and its evidence travel together."""
    return SelectionRecord.model_validate(json.loads((runs_root / SELECTION_FILE).read_text()))
