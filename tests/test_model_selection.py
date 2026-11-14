from __future__ import annotations

import json
from pathlib import Path

import pytest

from ced.model.selection import (
    SELECTION_FILE,
    CandidateMetrics,
    CandidateRecord,
    read_selection,
    select_candidate,
    write_selection,
)


def candidate(
    run_id: str,
    *,
    validation_hits10: float,
    validation_mrr: float,
    test_hits10: float | None = None,
    test_mrr: float | None = None,
) -> CandidateRecord:
    test = (
        None
        if test_hits10 is None
        else CandidateMetrics(mrr=test_mrr or 0.0, hits={"hits@1": 0.1, "hits@10": test_hits10})
    )
    return CandidateRecord(
        run_id=run_id,
        validation=CandidateMetrics(mrr=validation_mrr, hits={"hits@1": 0.1, "hits@10": validation_hits10}),
        test=test,
    )


def test_selection_prefers_validation_hits10_over_mrr() -> None:
    """Hits@10 is primary: a candidate with worse MRR but more top-10 hits must win."""
    mrr_champion = candidate("mrr-champion", validation_hits10=0.50, validation_mrr=0.90)
    hits_champion = candidate("hits-champion", validation_hits10=0.70, validation_mrr=0.20)
    selection = select_candidate([mrr_champion, hits_champion])
    assert selection.run_id == "hits-champion"
    assert selection.primary_metric == "hits@10"
    assert selection.tie_break_metric == "mrr"


def test_selection_breaks_exact_hits10_ties_by_validation_mrr() -> None:
    """Equal validation hits@10 falls back to MRR regardless of candidate order."""
    lower = candidate("lower-mrr", validation_hits10=0.60, validation_mrr=0.40)
    higher = candidate("higher-mrr", validation_hits10=0.60, validation_mrr=0.55)
    assert select_candidate([lower, higher]).run_id == "higher-mrr"
    assert select_candidate([higher, lower]).run_id == "higher-mrr"


def test_test_metrics_cannot_flip_the_choice() -> None:
    """Selection reads validation only; a test-inverted fixture must keep the validation winner.

    If selection ever consulted test metrics, "test-winner" (test hits@10 0.95) would
    beat "validation-winner" (test hits@10 0.10) and invert this assertion.
    """
    validation_winner = candidate(
        "validation-winner", validation_hits10=0.80, validation_mrr=0.70, test_hits10=0.10, test_mrr=0.10
    )
    test_winner = candidate("test-winner", validation_hits10=0.30, validation_mrr=0.20, test_hits10=0.95, test_mrr=0.90)
    selection = select_candidate([validation_winner, test_winner])
    assert selection.run_id == "validation-winner"
    # Test metrics still travel with the record for reporting, but the winner is the
    # validation winner and never a candidate without test metrics at all.
    assert all(record.test is not None for record in selection.candidates)


def test_selection_rejects_missing_and_nonfinite_validation_metrics() -> None:
    """A candidate without finite hits@10 and MRR must fail loudly, not rank as zero."""
    with pytest.raises(ValueError, match="at least one candidate"):
        select_candidate([])
    nan = candidate("nan", validation_hits10=float("nan"), validation_mrr=0.5)
    with pytest.raises(ValueError, match="nonfinite"):
        select_candidate([nan])
    missing = CandidateRecord(run_id="missing", validation=CandidateMetrics(mrr=0.5, hits={"hits@1": 0.5}))
    with pytest.raises(ValueError, match="hits@10"):
        select_candidate([missing])


def test_selection_refuses_a_full_tie_instead_of_picking_silently() -> None:
    """Two candidates equal on hits@10 and MRR have no defensible winner: raise."""
    first = candidate("a", validation_hits10=0.50, validation_mrr=0.50)
    second = candidate("b", validation_hits10=0.50, validation_mrr=0.50)
    with pytest.raises(ValueError, match="tie"):
        select_candidate([first, second])


def test_selection_round_trips_through_runs_root(tmp_path: Path) -> None:
    """selection.json under the runs root records the winner and every candidate."""
    winner = candidate("winner", validation_hits10=0.90, validation_mrr=0.40)
    loser = candidate("loser", validation_hits10=0.20, validation_mrr=0.80, test_hits10=0.50, test_mrr=0.50)
    path = write_selection(tmp_path, select_candidate([winner, loser]))
    assert path == tmp_path / SELECTION_FILE
    assert path.name == "selection.json"
    recorded = json.loads(path.read_text())
    assert recorded["run_id"] == "winner"
    assert recorded["primary_metric"] == "hits@10"
    assert len(recorded["candidates"]) == 2
    restored = read_selection(tmp_path)
    assert restored.run_id == "winner"
    assert restored.validation.hits["hits@10"] == pytest.approx(0.90)
