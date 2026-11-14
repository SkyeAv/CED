from __future__ import annotations

import numpy as np
import pytest
from analysis_support import settings

from ced.analysis.clustering import (
    EmbeddingView,
    align_labels,
    cluster_views,
    standardize,
    umap_coordinates,
    weighted_kmeans,
)


def test_weighted_kmeans_is_deterministic_and_recovers_separation() -> None:
    matrix = np.array([[0.0], [0.1], [10.0], [10.1]])
    weights = np.array([4.0, 8.0, 12.0, 16.0])
    first = weighted_kmeans(matrix, weights, 2, seed=7, initializations=4)
    second = weighted_kmeans(matrix, weights, 2, seed=7, initializations=4)
    assert np.array_equal(first.labels, second.labels)
    assert first.inertia == pytest.approx(second.inertia)
    assert first.labels[0] == first.labels[1]
    assert first.labels[2] == first.labels[3]
    assert first.labels[0] != first.labels[2]
    assert first.inertia >= 0
    assert first.iterations >= 1


def test_weighted_kmeans_validation_and_alignment() -> None:
    with pytest.raises(ValueError, match="positive family weights"):
        weighted_kmeans(np.ones((3, 2)), np.array([1.0, 0.0, 1.0]), 2, seed=1)
    with pytest.raises(ValueError, match="finite"):
        standardize(np.array([[np.nan]]))
    with pytest.raises(ValueError, match="max_iterations"):
        weighted_kmeans(np.ones((3, 2)), np.ones(3), 2, seed=1, max_iterations=0)
    assert align_labels(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0]), 2).tolist() == [0, 0, 1, 1]


def test_cluster_views_records_seeds_resamples_and_sensitivity() -> None:
    matrix = np.array([[0.0, 0.0], [0.2, 0.1], [5.0, 5.0], [5.1, 4.9]])
    views = [
        EmbeddingView("raw_clinical", "raw", matrix),
        EmbeddingView("raw_clinical_no_genotype", "raw", matrix[:, :1]),
        EmbeddingView("full_graph", "run-a", matrix),
        EmbeddingView("full_graph", "run-b", matrix + 0.01),
        EmbeddingView("treatment_free", "run-c", matrix - 0.01),
    ]
    result = cluster_views(views, np.array([4, 8, 12, 16]), settings())
    assert result.selected["view"] == "full_graph"
    assert result.selected["weighting"] == "n"
    assert result.selected["k"] == 2
    assert {row["view"] for row in result.assignments} == {view.view for view in views}
    full_primary = [
        row
        for row in result.assignments
        if row["view"] == "full_graph" and row["resample_kind"] == "primary" and row["weighting"] == "n"
    ]
    assert len(full_primary) == 2 * 4
    assert {row["resample_kind"] for row in result.assignments} == {"primary", "leave_one_out", "bootstrap"}
    assert any(row["resample_kind"] == "aggregate" for row in result.stability)
    assert all(row["selected"] for row in result.stability if row["view"] == "full_graph" and row["weighting"] == "n")
    assert len(result.frequencies) == 4 * 2
    assert any(row["representative"] for row in result.frequencies)
    assert any(row["boundary"] for row in result.frequencies)
    selected_coassignment = [
        row for row in result.co_assignment if row["view"] == "full_graph" and row["weighting"] == "n"
    ]
    assert len(selected_coassignment) == 16
    assert all(0 <= row["coassignment_frequency"] <= 1 for row in selected_coassignment)


def test_umap_coordinates_are_finite_and_keep_entity_metadata() -> None:
    matrix = np.array([[0.0, 0.0], [0.1, 0.2], [0.2, 0.1], [4.0, 4.0], [4.1, 4.2], [4.2, 4.1], [8.0, 0.0], [8.1, 0.2]])
    metadata = [
        {"entity_id": f"N{index}", "entity_kind": "family", "selection_rule": "test"} for index in range(len(matrix))
    ]
    rows = umap_coordinates(
        matrix,
        metadata,
        view="full_graph",
        run_id="run-a",
        seed=11,
        neighbors=2,
        cluster_ids={"N0": 0},
    )
    assert len(rows) == len(matrix)
    assert all(np.isfinite([row["x"], row["y"]]).all() for row in rows)
    assert rows[0]["entity_id"] == "N0"
    assert rows[0]["cluster_id"] == 0
    assert rows[1]["cluster_id"] is None
