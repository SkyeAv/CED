"""Contract tests for CPU-side clinical-group aggregation of exported ranks.

Expectations are hand-computed from the fixture ranks so a silent change in pooling, weighting or
direction handling fails loudly. Fixture layout:

    statement position   0   1   2   3   4   5   6   7   8   9
    clinical group       0  -1   1   1   1  -1  -1  -1   0   2

Evaluated positions are 0, 2, 3, 4, 5, 8, 9; position 5 belongs to no clinical group.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ced.model.clinical_groups import NO_GROUP
from ced.model.clinical_metrics import (
    SELECTION_METRIC,
    STATEMENT_RANKS_NAME,
    clinical_group_metrics,
    read_statement_ranks,
    write_statement_ranks,
)

HITS = (1, 3, 10)
GROUP_IDS = ["CED:Family_A", "CED:Family_B", "CED:Case_Report_C"]
GROUP_INDEX = np.array([0, NO_GROUP, 1, 1, 1, NO_GROUP, NO_GROUP, NO_GROUP, 0, 2])
POSITIONS = [0, 2, 3, 4, 5, 8, 9]
TAIL_RANKS = [1, 5, 11, 2, 7, 3, 100]
HEAD_RANKS = [2, 4, 12, 1, 9, 20, 1]


def ranks(**overrides: object) -> dict[str, list[int]]:
    payload: dict[str, list[int]] = {"positions": POSITIONS, "tail_ranks": TAIL_RANKS, "head_ranks": HEAD_RANKS}
    payload.update({key: value for key, value in overrides.items() if isinstance(value, list)})
    return payload


def by_id(report: dict[str, object]) -> dict[str, dict[str, object]]:
    groups = report["groups"]
    assert isinstance(groups, list)
    return {str(entry["id"]): entry for entry in groups}


def test_pools_both_directions_per_group() -> None:
    report = clinical_group_metrics(ranks(), GROUP_INDEX, GROUP_IDS, hits=HITS)
    groups = by_id(report)
    assert sorted(groups) == sorted(GROUP_IDS)
    # Family_A holds positions 0 and 8: tail [1, 3], head [2, 20].
    family_a = groups["CED:Family_A"]
    assert family_a["statements"] == 2
    assert family_a["support"] == 4
    hits = family_a["hits"]
    assert isinstance(hits, dict)
    assert hits["hits@1"] == pytest.approx(0.25)
    assert hits["hits@3"] == pytest.approx(0.75)
    assert hits["hits@10"] == pytest.approx(0.75)
    assert family_a["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 2 + 1 / 20) / 4)


def test_reports_each_direction_separately() -> None:
    report = clinical_group_metrics(ranks(), GROUP_INDEX, GROUP_IDS, hits=HITS)
    family_b = by_id(report)["CED:Family_B"]
    tail = family_b["tail"]
    head = family_b["head"]
    assert isinstance(tail, dict)
    assert isinstance(head, dict)
    assert tail["support"] == 3
    assert head["support"] == 3
    # Family_B holds positions 2, 3, 4: tail [5, 11, 2], head [4, 12, 1].
    tail_hits = tail["hits"]
    head_hits = head["hits"]
    assert isinstance(tail_hits, dict)
    assert isinstance(head_hits, dict)
    assert tail_hits["hits@10"] == pytest.approx(2 / 3)
    assert head_hits["hits@1"] == pytest.approx(1 / 3)
    assert family_b["support"] == 6


def test_excludes_statements_outside_every_clinical_group() -> None:
    report = clinical_group_metrics(ranks(), GROUP_INDEX, GROUP_IDS, hits=HITS)
    assert report["evaluated_statements"] == 6
    assert report["unassigned_statements"] == 1
    assert report["evaluated_groups"] == 3
    pooled = report["clinical_pooled"]
    assert isinstance(pooled, dict)
    # Six clinical statements, both directions; the unassigned rank 7/9 pair is absent.
    assert pooled["support"] == 12


def test_weights_group_means_by_family_size() -> None:
    report = clinical_group_metrics(ranks(), GROUP_INDEX, GROUP_IDS, hits=HITS)
    weighted = report["family_weighted_mean"]
    unweighted = report["group_mean"]
    assert isinstance(weighted, dict)
    assert isinstance(unweighted, dict)
    # Per-group hits@10: Family_A 3/4, Family_B 4/6, Case_Report_C 1/2; sizes 2, 3, 1.
    assert unweighted["hits@10"] == pytest.approx((0.75 + 4 / 6 + 0.5) / 3)
    assert weighted["hits@10"] == pytest.approx((2 * 0.75 + 3 * (4 / 6) + 1 * 0.5) / 6)
    assert weighted["mrr"] == pytest.approx(
        (2 * (1 + 1 / 3 + 1 / 2 + 1 / 20) / 4 + 3 * (1 / 5 + 1 / 11 + 1 / 2 + 1 / 4 + 1 / 12 + 1) / 6 + 1 * 0.505) / 6
    )


def test_selection_metric_is_family_weighted_hits_at_ten() -> None:
    report = clinical_group_metrics(ranks(), GROUP_INDEX, GROUP_IDS, hits=HITS)
    selection = report["selection_metric"]
    assert isinstance(selection, dict)
    assert selection["name"] == SELECTION_METRIC
    weighted = report["family_weighted_mean"]
    assert isinstance(weighted, dict)
    assert selection["value"] == pytest.approx(float(weighted["hits@10"]))


def test_omits_groups_with_no_evaluated_statement() -> None:
    report = clinical_group_metrics(ranks(), GROUP_INDEX, [*GROUP_IDS, "CED:Family_Unheld"], hits=HITS)
    assert report["evaluated_groups"] == 3
    assert "CED:Family_Unheld" not in by_id(report)


def test_rejects_empty_and_mismatched_rank_payloads() -> None:
    with pytest.raises(ValueError, match="empty"):
        clinical_group_metrics({"positions": [], "tail_ranks": [], "head_ranks": []}, GROUP_INDEX, GROUP_IDS)
    with pytest.raises(ValueError, match="equal length"):
        clinical_group_metrics(ranks(head_ranks=HEAD_RANKS[:-1]), GROUP_INDEX, GROUP_IDS)


def test_rejects_positions_outside_the_index() -> None:
    with pytest.raises(ValueError, match="outside"):
        clinical_group_metrics(ranks(positions=[0, 2, 3, 4, 5, 8, 42]), GROUP_INDEX, GROUP_IDS)
    with pytest.raises(ValueError, match="non-negative"):
        clinical_group_metrics(ranks(positions=[-1, *POSITIONS[1:]]), GROUP_INDEX, GROUP_IDS)


def test_rejects_zero_ranks_as_corrupt_export() -> None:
    with pytest.raises(ValueError, match="1-based"):
        clinical_group_metrics(ranks(tail_ranks=[0, *TAIL_RANKS[1:]]), GROUP_INDEX, GROUP_IDS)


def test_rejects_evaluation_that_touched_no_clinical_group() -> None:
    with pytest.raises(ValueError, match="no evaluated statement"):
        clinical_group_metrics(
            {"positions": [1, 5], "tail_ranks": [1, 2], "head_ranks": [3, 4]},
            GROUP_INDEX,
            GROUP_IDS,
        )


def test_rank_sidecar_round_trips(tmp_path: Path) -> None:
    """The container writes the sidecar and the client reads it back; the format has one owner."""
    path = tmp_path / STATEMENT_RANKS_NAME
    write_statement_ranks(path, ranks())
    restored = read_statement_ranks(path)
    assert restored["positions"] == POSITIONS
    assert restored["tail_ranks"] == TAIL_RANKS
    assert restored["head_ranks"] == HEAD_RANKS
    # Metrics from the restored table must equal metrics from the in-memory payload.
    assert clinical_group_metrics(restored, GROUP_INDEX, GROUP_IDS, hits=HITS) == clinical_group_metrics(
        ranks(), GROUP_INDEX, GROUP_IDS, hits=HITS
    )


def test_rank_sidecar_rejects_empty_table(tmp_path: Path) -> None:
    path = tmp_path / STATEMENT_RANKS_NAME
    pq.write_table(
        pa.table(
            {
                "position": pa.array([], type=pa.int64()),
                "tail_rank": pa.array([], type=pa.int32()),
                "head_rank": pa.array([], type=pa.int32()),
            }
        ),
        path,
    )
    with pytest.raises(ValueError, match="empty"):
        read_statement_ranks(path)
