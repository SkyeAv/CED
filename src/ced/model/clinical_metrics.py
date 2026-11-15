"""Aggregate exported per-statement ranks into clinical-group metrics on CPU.

Why this module exists: DELIVERABLES.md section 3 requires per-family Hits@10 for every held-out
clinical group, a family-size-weighted summary so a few large pedigrees cannot decide the
conclusion, and sensitivity analyses. Rerunning paid GPU evaluation for each grouping would
multiply Modal spend for arithmetic that is free locally, so ``evaluate_dataset`` exports
per-statement ranks once (``include_statement_ranks=True``) and this module derives every grouping
from them.

Input alignment is the whole correctness argument. ``statement_ranks["positions"]`` are dataset
statement positions in the order ``evaluate_dataset`` evaluated them, and the derived clinical
group index from ``ced.model.clinical_groups`` is indexed by that same statement order, so
``group_index[positions]`` is the group of each evaluated statement. Ranks are kept per direction:
``tail_ranks`` scores the object side, ``head_ranks`` the subject side, and a group's pooled metric
uses both, matching how the existing report aggregates directions.

Weighting uses each group's evaluated statement count, which for a leakage-free held-out group
equals its declared family size in the manifest. Statements outside every clinical group
(``NO_GROUP``) are excluded from group metrics but reported separately, because they are the
non-clinical majority and mixing them in would hide the per-family result.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SELECTION_METRIC = "family_weighted_hits@10"
STATEMENT_RANKS_NAME = "statement-ranks.parquet"
_POSITION_COLUMN = "position"
_TAIL_COLUMN = "tail_rank"
_HEAD_COLUMN = "head_rank"


def write_statement_ranks(path: Path, ranks: Mapping[str, Sequence[int]]) -> None:
    """Persist exported ranks as a compact sidecar table beside the evaluation report.

    Kept out of ``metrics.json`` on purpose: one row per evaluated statement would turn a
    human-readable report into an ~18 MB document, while parquet stores the same ranks as typed
    columns for a fraction of the size and lets later groupings re-read them without a GPU run.
    """
    table = pa.table(
        {
            _POSITION_COLUMN: pa.array(list(ranks["positions"]), type=pa.int64()),
            _TAIL_COLUMN: pa.array(list(ranks["tail_ranks"]), type=pa.int32()),
            _HEAD_COLUMN: pa.array(list(ranks["head_ranks"]), type=pa.int32()),
        }
    )
    pq.write_table(table, path)


def read_statement_ranks(path: Path) -> dict[str, list[int]]:
    """Load a rank sidecar back into the mapping ``clinical_group_metrics`` expects."""
    table = pq.read_table(path, columns=[_POSITION_COLUMN, _TAIL_COLUMN, _HEAD_COLUMN])
    if table.num_rows == 0:
        raise ValueError(f"statement rank sidecar is empty: {path}")
    return {
        "positions": table.column(_POSITION_COLUMN).to_pylist(),
        "tail_ranks": table.column(_TAIL_COLUMN).to_pylist(),
        "head_ranks": table.column(_HEAD_COLUMN).to_pylist(),
    }


def _values(ranks: np.ndarray, hits: Sequence[int]) -> dict[str, float]:
    """Hits@k and MRR as plain floats, the shape the summary means need."""
    vector = ranks.astype(np.float64)
    values = {f"hits@{k}": float((vector <= k).mean()) for k in hits}
    values["mrr"] = float((1.0 / vector).mean())
    return values


def _metrics(ranks: np.ndarray, hits: Sequence[int]) -> dict[str, object]:
    """One rank vector as a report block, matching the shape ``evaluate_dataset`` already emits."""
    values = _values(ranks, hits)
    return {
        "support": int(ranks.size),
        "mrr": values["mrr"],
        "hits": {key: value for key, value in values.items() if key != "mrr"},
    }


def _statement_ranks(statement_ranks: Mapping[str, Sequence[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = np.asarray(statement_ranks["positions"], dtype=np.int64)
    tail = np.asarray(statement_ranks["tail_ranks"], dtype=np.int64)
    head = np.asarray(statement_ranks["head_ranks"], dtype=np.int64)
    if not positions.shape == tail.shape == head.shape:
        raise ValueError("statement rank arrays must have equal length")
    if positions.size == 0:
        raise ValueError("statement ranks are empty")
    if int(positions.min()) < 0:
        raise ValueError("statement rank positions must be non-negative")
    if int(tail.min()) < 1 or int(head.min()) < 1:
        raise ValueError("ranks are 1-based; a rank below 1 means the export is corrupt")
    return positions, tail, head


def clinical_group_metrics(
    statement_ranks: Mapping[str, Sequence[int]],
    group_index: np.ndarray,
    group_ids: Sequence[str],
    *,
    hits: Sequence[int] = (1, 3, 10),
) -> dict[str, object]:
    """Per-clinical-group Hits@k/MRR/support plus pooled, unweighted and family-weighted summaries.

    Raises rather than silently reporting nothing: an out-of-range position, a rank array of
    mismatched length, or an evaluation that touched no clinical statement at all would otherwise
    produce a plausible-looking empty result.
    """
    # Imported lazily: ced.model.clinical_groups pulls in duckdb, which the GPU image does not
    # need, while this module's sidecar writers must stay importable there.
    from ced.model.clinical_groups import NO_GROUP

    positions, tail, head = _statement_ranks(statement_ranks)
    index = np.asarray(group_index)
    if index.ndim != 1:
        raise ValueError("clinical group index must be one-dimensional")
    if int(positions.max()) >= index.shape[0]:
        raise ValueError(f"statement position {int(positions.max())} is outside a {index.shape[0]}-row index")

    membership = index[positions]
    clinical = membership != NO_GROUP
    groups: list[dict[str, object]] = []
    sizes: list[int] = []
    means: list[dict[str, float]] = []
    for position, identifier in enumerate(group_ids):
        selected = membership == position
        if not bool(selected.any()):
            continue
        pooled = np.concatenate((tail[selected], head[selected]))
        pooled_values = _values(pooled, hits)
        entry: dict[str, object] = {
            "id": identifier,
            "statements": int(selected.sum()),
            "support": int(pooled.size),
            "mrr": pooled_values["mrr"],
            "hits": {key: value for key, value in pooled_values.items() if key != "mrr"},
            "tail": _metrics(tail[selected], hits),
            "head": _metrics(head[selected], hits),
        }
        groups.append(entry)
        sizes.append(int(selected.sum()))
        means.append(pooled_values)
    if not groups:
        raise ValueError("no evaluated statement belongs to a clinical group")

    weights = np.array(sizes, dtype=np.float64)
    keys = [f"hits@{k}" for k in hits]
    keys.append("mrr")

    def group_mean(key: str, weighted: bool) -> float:
        values = np.array([entry[key] for entry in means], dtype=np.float64)
        return float((values * weights).sum() / weights.sum()) if weighted else float(values.mean())

    summary = {
        "evaluated_groups": len(groups),
        "evaluated_statements": int(clinical.sum()),
        "unassigned_statements": int((~clinical).sum()),
        "clinical_pooled": _metrics(np.concatenate((tail[clinical], head[clinical])), hits)
        if bool(clinical.any())
        else None,
        "group_mean": {key: group_mean(key, weighted=False) for key in keys},
        "family_weighted_mean": {key: group_mean(key, weighted=True) for key in keys},
    }
    return {
        "hits": list(hits),
        "directions": ["tail", "head"],
        "groups": groups,
        "selection_metric": {
            "name": SELECTION_METRIC,
            "value": summary["family_weighted_mean"]["hits@10"] if 10 in hits else None,
        },
        **summary,
    }
