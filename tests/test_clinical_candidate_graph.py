from __future__ import annotations

import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from ced.acquisition.base import sha256_file
from ced.model.clinical_background import ClinicalExclusion
from ced.model.clinical_candidate_graph import candidate_graph, fit_feature_pruning, graph_profile_scores
from ced.model.clinical_profile import ClinicalStatement, TargetKind


def test_candidate_graph_preserves_direction_and_excludes_held_out_copies(tmp_path: Path) -> None:
    """External mirrors, inverses, and symmetric copies must not restore excluded clinical evidence."""
    statements = tmp_path / "statements"
    statements.mkdir()
    topology = tmp_path / "topology.parquet"
    with duckdb.connect(config={"threads": "1"}) as db:
        db.execute(
            "CREATE TABLE edges(id VARCHAR, source_id VARCHAR, subject VARCHAR, predicate VARCHAR, object VARCHAR)"
        )
        db.executemany(
            "INSERT INTO edges VALUES (?, ?, ?, ?, ?)",
            [
                ("a", "external", "DRUG:A", "biolink:treats", "MONDO:1"),
                ("b", "other", "DRUG:A", "biolink:treats", "MONDO:1"),
                ("c", "external", "DRUG:A", "biolink:applied_to_treat", "MONDO:1"),
                ("d", "external", "MONDO:1", "biolink:treats", "DRUG:A"),
                ("e", "external", "DRUG:A", "biolink:treats", "MONDO:CED"),
                ("f", "external", "DRUG:A", "biolink:treats", "CED:Family_2"),
                ("g", "ced", "DRUG:A", "biolink:treats", "MONDO:2"),
                ("h", "clinical-trials", "DRUG:A", "biolink:treats", "MONDO:2"),
                ("i", "external", "DRUG:A", "biolink:treats", "MONDO:2"),
                ("j", "other", "DRUG:A", "biolink:treats", "MONDO:2"),
                ("k", "external", "DRUG:A", "biolink:treated_by", "MONDO:3"),
                ("l", "external", "DRUG:A", "biolink:treats", "MONDO:4"),
                ("m", "other", "MONDO:4", "biolink:treated_by", "DRUG:A"),
                ("n", "external", "DRUG:A", "biolink:interacts_with", "GENE:1"),
                ("o", "other", "GENE:2", "biolink:interacts_with", "DRUG:B"),
                ("p", "external", "GENE:3", "biolink:interacts_with", "DRUG:A"),
                ("q", "other", "DRUG:A", "biolink:interacts_with", "GENE:3"),
                ("r", "external", "DRUG:A", "biolink:related_to", "CED:trial_has_condition"),
            ],
        )
        db.execute("ALTER TABLE edges ADD COLUMN sources_json VARCHAR DEFAULT '[]'")
        db.execute("UPDATE edges SET sources_json = '[{\"resource_id\":\"infores:ced\"}]' WHERE id = 'n'")
        db.execute("COPY edges TO ? (FORMAT PARQUET)", [str(statements / "data.parquet")])
        db.execute(
            "COPY (SELECT 0::BIGINT AS index, 'i' AS statement_id UNION ALL SELECT 1, 'l' UNION ALL SELECT 2, 'p') TO ? (FORMAT PARQUET)",
            [str(topology)],
        )
    excluded = ClinicalExclusion("dataset", "snapshot", 3, sha256_file(topology), "a" * 64, (0, 1, 2))
    graph = candidate_graph(
        statements / "*.parquet",
        topology,
        excluded,
        ("DRUG:A", "DRUG:B", "DRUG:C", "MONDO:1"),
        denied_sources=("ced", "clinical-trials"),
        denied_endpoints=("MONDO:CED",),
        denied_resources=("infores:ced",),
    )
    assert graph.edges == (
        ("DRUG:A", "biolink:applied_to_treat", "MONDO:1"),
        ("DRUG:A", "biolink:treated_by", "MONDO:3"),
        ("DRUG:A", "biolink:treats", "MONDO:1"),
        ("GENE:2", "biolink:interacts_with", "DRUG:B"),
        ("MONDO:1", "biolink:treats", "DRUG:A"),
    )
    assert graph.stats["eligible_source_rows"] == 6
    assert graph.stats["clinical_statement_ids_matched"] == 3
    assert graph.stats["clinical_group_copy_rows"] == 8
    assert graph.copy_audit == (("ced", 1, 1), ("clinical-trials", 1, 1), ("external", 3, 3), ("other", 3, 3))
    assert ("MONDO:4", "biolink:treated_by", "DRUG:A") not in graph.edges
    assert ("DRUG:A", "biolink:interacts_with", "GENE:3") not in graph.edges
    assert all("CED:" not in edge[0] and "CED:" not in edge[2] for edge in graph.edges)
    for value in ("DRUG:A", "MONDO:1"):
        assert graph.features[value][("in", "predicate", "biolink:treats", "")] == 1
        assert graph.features[value][("out", "predicate", "biolink:treats", "")] == 1
    assert graph.features["DRUG:C"] == {}
    assert graph.features["DRUG:A"][("out", "neighbor", "biolink:treats", "MONDO:1")] == 1
    assert graph.features["DRUG:B"][("in", "namespace", "biolink:interacts_with", "GENE")] == 1
    assert graph.digest == hashlib.sha256(json.dumps(graph.edges, separators=(",", ":")).encode()).hexdigest()
    serialized = tmp_path / "candidate-graph.json"
    identifiers = ("DRUG:A", "DRUG:B", "DRUG:C", "MONDO:1")
    graph.write(serialized)
    assert graph.read(serialized, expected_identifiers=identifiers) == graph
    drifted = json.loads(serialized.read_text())
    drifted["features"][0][-1] += 1
    serialized.write_text(json.dumps(drifted))
    with pytest.raises(ValueError, match="checksum or feature counts"):
        graph.read(serialized, expected_identifiers=identifiers)
    with pytest.raises(ValueError, match="topology checksum"):
        candidate_graph(
            statements / "*.parquet",
            topology,
            ClinicalExclusion("d", "s", 1, "", "", (0,)),
            ("DRUG:A",),
            denied_sources=("ced",),
            denied_endpoints=("MONDO:CED",),
        )


def test_candidate_graph_requires_every_excluded_snapshot_row(tmp_path: Path) -> None:
    """A topology match without a snapshot row must fail closed instead of silently disabling denial."""
    statements = tmp_path / "statements"
    statements.mkdir()
    topology = tmp_path / "topology.parquet"
    with duckdb.connect(config={"threads": "1"}) as db:
        db.execute(
            "CREATE TABLE edges(id VARCHAR, source_id VARCHAR, subject VARCHAR, predicate VARCHAR, object VARCHAR, sources_json VARCHAR)"
        )
        db.execute("INSERT INTO edges VALUES ('a', 'external', 'DRUG:A', 'biolink:related_to', 'GENE:1', '[]')")
        db.execute("COPY edges TO ? (FORMAT PARQUET)", [str(statements / "data.parquet")])
        db.execute("COPY (SELECT 0::BIGINT AS index, 'absent' AS statement_id) TO ? (FORMAT PARQUET)", [str(topology)])
    with pytest.raises(ValueError, match="unique snapshot rows"):
        candidate_graph(
            statements / "*.parquet",
            topology,
            ClinicalExclusion("dataset", "snapshot", 1, sha256_file(topology), "a" * 64, (0,)),
            ("DRUG:A",),
            denied_sources=("ced",),
            denied_endpoints=("MONDO:CED",),
        )


def test_feature_pruning_is_fitted_on_training_objects_only() -> None:
    """Support and exact correlation fits must ignore evaluation rows while preserving affine duplicates."""
    raw = np.array(
        [
            [0, 0, 2, 1, 1, 0, 3],
            [1, 2, 2, 0, 0, 0, 2],
            [2, 4, 2, 0, 1, 0, 1],
            [3, 6, 2, 0, 0, 0, 0],
            [1, 0, 0, 7, 7, 8, 9],
        ],
        dtype=np.float64,
    )
    fit = fit_feature_pruning(raw, (0, 1, 2, 3), min_support=2)
    assert fit.columns == (0, 4, 6)
    assert fit.stats["constant_columns"] == 1
    assert fit.stats["low_support_columns"] == 2
    assert fit.stats["correlated_columns"] == 1
    assert fit.stats["retained_columns"] == 3
    changed = raw.copy()
    changed[4] = [19, 80, 65, 100, 12, 0, 100]
    assert fit_feature_pruning(changed, (0, 1, 2, 3), min_support=2) == fit
    assert fit_feature_pruning(raw[:1], (0,), min_support=2).columns == ()
    with pytest.raises(ValueError, match="reference rows"):
        fit_feature_pruning(raw, (0, 9), min_support=2)
    with pytest.raises(ValueError, match="finite nonnegative integer"):
        fit_feature_pruning(raw * 0.1, (0, 1, 2, 3), min_support=2)
    cancelling = csr_matrix((np.array([1.0, -1.0]), np.array([0, 0]), np.array([0, 2])), shape=(1, 1))
    with pytest.raises(ValueError, match="finite nonnegative integer"):
        fit_feature_pruning(cancelling, (0,), min_support=2)


def test_graph_scorer_ranks_unseen_candidates_without_reading_target_context() -> None:
    """Graph transfer must score unseen candidates without using their held-out clinical statement context."""

    def statement(group: str, value: str, fold: int, *, location: bool = False) -> ClinicalStatement:
        predicate = "biolink:location_of" if location else "biolink:has_phenotype"
        return ClinicalStatement(group, "cv", group, predicate, value, f"{group}:{value}", fold=fold)

    training = [statement("g0", "HP:A", 0), statement("g0", "LOC:1", 0, location=True)]
    query = [statement("g1", "HP:B", 1), statement("g1", "LOC:1", 1, location=True)]
    candidates: dict[TargetKind, tuple[str, ...]] = {"phenotype": ("HP:A", "HP:B", "HP:C"), "location": ("LOC:1",)}
    tokens = {("out", "neighbor", "biolink:associated_with", "X:1"): 1}
    features = {"HP:A": tokens, "HP:B": tokens, "HP:C": {}, "LOC:1": {}}
    scores, report = graph_profile_scores(training + query, candidates, features, fold=1, min_support=None)
    assert scores["g1", "phenotype", "HP:B"] == {"HP:A": 1.0, "HP:B": 1.0, "HP:C": 0.0}
    assert scores["g1", "location", "LOC:1"] == {"LOC:1": 0.0}
    assert report["phenotype"]["total_columns"] == 1
    assert report["phenotype"]["candidate_coverage_before"] == report["phenotype"]["candidate_coverage_after"] == 2
    swapped = [statement("g1", "HP:C", 1), query[1]]
    hidden, _ = graph_profile_scores(training + swapped, candidates, features, fold=1, min_support=None)
    assert hidden["g1", "phenotype", "HP:C"] == scores["g1", "phenotype", "HP:B"]
    pruned, report = graph_profile_scores(training + query, candidates, features, fold=1, min_support=2)
    assert pruned["g1", "phenotype", "HP:B"] == {"HP:A": 0.0, "HP:B": 0.0, "HP:C": 0.0}
    assert report["phenotype"]["retained_columns"] == 0
    assert report["phenotype"]["candidate_coverage_after"] == 0
    with pytest.raises(ValueError, match="train and CV"):
        graph_profile_scores(
            training + query + [ClinicalStatement("g2", "test", "g2", "biolink:has_phenotype", "HP:C", "test")],
            candidates,
            features,
            fold=1,
            min_support=2,
        )
