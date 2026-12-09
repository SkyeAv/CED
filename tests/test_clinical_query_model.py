from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ced.model.clinical_profile import ClinicalStatement, ProfileTarget, TargetKind, build_targets, reference_rows
from ced.model.clinical_query_graph import EventNormalizer, TargetedGraph, build_statement_events
from ced.model.clinical_query_model import (
    QueryScorer,
    TrainingResult,
    _adoption_decision,
    build_graph_input,
    build_query_batch,
    candidate_scores,
    compare_methods,
    dropout_valid,
    ensemble_query_scores,
    graph_loss,
    registration_matches,
    score_query_scorer,
    train_query_scorer,
)


def _target(kind: TargetKind = "phenotype", obj: str = "HP:T", group: str = "CED:Family_1") -> ProfileTarget:
    return ProfileTarget(
        group, "cv", kind, obj, ("biolink:has_phenotype",) if kind == "phenotype" else ("ced:has_mutation",), 0
    )


def _rows(group: str = "CED:Family_1") -> list[ClinicalStatement]:
    return [
        ClinicalStatement(group, "cv", group, "biolink:has_phenotype", "HP:T", "target", fold=0),
        ClinicalStatement(
            group,
            "cv",
            group,
            "biolink:has_phenotype",
            "HP:CONTEXT",
            "pheno",
            attributes_json=json.dumps({"effect_size": 0, "study_size": 4}),
            fold=0,
        ),
        ClinicalStatement(
            "",
            "cv",
            "CHEBI:T",
            "biolink:applied_to_treat",
            "MONDO:D",
            "drug",
            qualifiers_json=json.dumps({"population_context_qualifier": group}),
            fold=0,
        ),
        ClinicalStatement(group, "cv", "CED:Mutation", "biolink:located_in", "CED:Exon8", "exon", fold=0),
    ]


def _fixture() -> tuple[
    TargetedGraph,
    dict[str, np.ndarray],
    dict[str, tuple[str, ...]],
    list[ClinicalStatement],
    list[ProfileTarget],
    tuple[str, ...],
]:
    graph = TargetedGraph(
        ("HP:OTHER", "HP:T"),
        (
            ("HP:CONTEXT", "biolink:related_to", "NCBIGene:7040", "amalgam"),
            ("NCBIGene:7040", "biolink:associated_with", "HP:T", "amalgam"),
        ),
        {"source_counts": {"amalgam": 2}},
    )
    text = {"HP:T": np.ones(8, dtype=np.float32), "HP:OTHER": np.ones(8, dtype=np.float32)}
    categories = {"HP:T": ("biolink:PhenotypicFeature",), "NCBIGene:7040": ("biolink:Gene",)}
    rows = _rows()
    targets = [_target(), _target(obj="HP:OTHER")]
    return graph, text, categories, rows, targets, ("HP:T", "HP:OTHER")


def test_shared_features_and_directional_graph_scoring() -> None:
    graph, text, categories, rows, targets, candidates = _fixture()
    inputs = build_graph_input(graph, text, categories, candidates, ("HP:CONTEXT",))
    batch = build_query_batch(
        rows, targets, candidates, inputs, EventNormalizer.fit(build_statement_events(rows, targets[0]))
    )
    assert batch.valid.sum() == 7
    assert batch.treatment.sum() == 2
    assert batch.allowed[0].tolist() == [True, False]
    single = build_query_batch(
        rows,
        targets[:1],
        candidates,
        inputs,
        EventNormalizer.fit(build_statement_events(rows, targets[0])),
    )
    assert single.allowed[0].tolist() == [True, True]
    assert not any("candidates" in name for name, _ in QueryScorer(inputs.features.shape[1]).named_parameters())
    static = QueryScorer(inputs.features.shape[1], layers=0, dropout=0)
    neural = QueryScorer(inputs.features.shape[1], layers=2, dropout=0)
    assert neural.bases[0].shape == (4, 64)
    static.eval()
    neural.eval()
    with torch.inference_mode():
        isolated = static(inputs, batch)
        assert isolated.shape == (2, 2)
        assert torch.isfinite(isolated).all()
        assert static(inputs, batch).equal(isolated)
        directed = neural(inputs, batch)
        reverse = build_graph_input(
            TargetedGraph(
                graph.seeds,
                tuple(sorted((obj, pred, sub, source) for sub, pred, obj, source in graph.triples)),
                graph.stats,
            ),
            text,
            categories,
            candidates,
            ("HP:CONTEXT",),
        )
        assert not neural(reverse, batch).allclose(directed)
        loss, individual = graph_loss(isolated, batch)
    assert torch.isfinite(loss)
    assert individual.shape == (2,)
    assert loss.item() < 1.0
    output = candidate_scores(isolated, batch)
    assert set(output) == {("CED:Family_1", "phenotype", "HP:T"), ("CED:Family_1", "phenotype", "HP:OTHER")}


def test_empty_queries_and_treatment_masks_are_deterministic() -> None:
    graph, text, categories, rows, targets, candidates = _fixture()
    inputs = build_graph_input(graph, text, categories, candidates, ("HP:CONTEXT",))
    empty_rows = [row for row in rows if row.statement_id == "target"]
    empty = build_query_batch(empty_rows, targets[:1], candidates, inputs, EventNormalizer.fit(()))
    assert not empty.valid.any()
    model = QueryScorer(inputs.features.shape[1], dropout=0)
    model.eval()
    with torch.inference_mode():
        assert torch.isfinite(model(inputs, empty)).all()
    batch = build_query_batch(
        rows, targets, candidates, inputs, EventNormalizer.fit(build_statement_events(rows, targets[0]))
    )
    first = dropout_valid(batch, epoch=2, seed=9, probability=0.5)
    assert first.equal(dropout_valid(batch, epoch=2, seed=9, probability=0.5))
    expected = batch.valid.clone()
    for i, target in enumerate(batch.targets):
        for j in range(batch.features.shape[1]):
            if batch.valid[i, j] and batch.treatment[i, j]:
                digest = hashlib.sha256(f"9\0{2}\0{target.group_id}\0{target.object}\0{j}".encode()).digest()
                expected[i, j] = int.from_bytes(digest[:8], "little") >= 2**63
    assert first.equal(expected)
    assert torch.all(first[~batch.treatment & batch.valid])
    assert dropout_valid(batch, epoch=2, seed=9, probability=0).equal(batch.valid)
    assert not dropout_valid(batch, epoch=2, seed=9, probability=1)[batch.treatment].any()
    with torch.inference_mode():
        changed = model(inputs, batch, valid=batch.valid & ~batch.treatment)
        assert torch.isfinite(changed).all()
        assert changed.allclose(model(inputs, batch, valid=batch.valid & ~batch.treatment))


def test_stop_resume_and_checkpoint_contract(tmp_path: Path) -> None:
    graph, text, categories, rows, _, candidates = _fixture()
    inputs = build_graph_input(graph, text, categories, (*candidates, "CED:M1", "CED:M2"), ("HP:CONTEXT",))
    normalizer = EventNormalizer.fit(build_statement_events(rows, _target()))
    batches = [
        build_query_batch(rows, [_target(), _target(obj="HP:OTHER")], candidates, inputs, normalizer),
        build_query_batch(
            _rows("CED:Family_2"),
            [_target("mutation", "CED:M1", "CED:Family_2"), _target("mutation", "CED:M2", "CED:Family_2")],
            ("CED:M1", "CED:M2"),
            inputs,
            normalizer,
        ),
    ]

    def make() -> QueryScorer:
        torch.manual_seed(10)
        return QueryScorer(inputs.features.shape[1], hidden=8, dropout=0.5)

    def train(
        model: QueryScorer,
        path: Path,
        *,
        resume: bool = False,
        signature: str = "fixture",
        stop_after: int | None = None,
    ) -> TrainingResult:
        return train_query_scorer(
            model,
            inputs,
            batches,
            path=path,
            epochs=2,
            seed=10,
            learning_rate=0.001,
            weight_decay=0.0001,
            treatment_dropout=0.1,
            signature=signature,
            resume=resume,
            checkpoint_interval=1,
            stop_after=stop_after,
        )

    first = train(make(), tmp_path / "partial", stop_after=1)
    assert first.epochs == 1
    resumed = train(make(), tmp_path / "partial", resume=True)
    complete = train(make(), tmp_path / "complete")
    assert resumed.sha256 == complete.sha256
    assert resumed.epochs == 2
    partial_payload = torch.load(tmp_path / "partial/model.pt", weights_only=False)
    complete_payload = torch.load(tmp_path / "complete/model.pt", weights_only=False)
    assert "torch_rng" in partial_payload
    assert torch.equal(
        partial_payload["model"]["node_projection.weight"],
        complete_payload["model"]["node_projection.weight"],
    )
    with pytest.raises(ValueError, match="signature"):
        train(make(), tmp_path / "partial", resume=True, signature="different")
    scores = score_query_scorer(make(), inputs, batches, checkpoint=tmp_path / "partial/model.pt", signature="fixture")
    assert len(scores) == 4


def test_registration_comparison_is_json_canonical() -> None:
    built = {"normalizer": {"mean": (1.0,), "scale": (2.0,)}, "test_consulted": False}
    existing = json.loads(json.dumps(built))
    assert registration_matches(existing, built)
    assert not registration_matches(existing, built | {"test_consulted": True})


def test_fold_local_score_ensembles() -> None:
    groups = {}
    for fold in (0, 1):
        for method in ("graph", "no_graph", "graph_no_treatment"):
            groups[method, fold] = [
                {("CED:Family_1", "phenotype", f"HP:{fold}"): {"HP:T": float(seed + fold)}} for seed in (1, 3)
            ]
    result = ensemble_query_scores(groups, folds=(0, 1), seed_count=2)
    assert result["graph"]["CED:Family_1", "phenotype", "HP:0"]["HP:T"] == 2.0
    assert result["graph"]["CED:Family_1", "phenotype", "HP:1"]["HP:T"] == 3.0
    groups["graph", 1] = groups["graph", 1][:1]
    with pytest.raises(ValueError, match="incomplete seed scores"):
        ensemble_query_scores(groups, folds=(0, 1), seed_count=2)


def test_fold_local_normalizer_excludes_evaluation_cv_rows() -> None:
    train = [
        ClinicalStatement("CED:Family_1", "train", "CED:Family_1", "biolink:has_phenotype", "HP:T", "target"),
        ClinicalStatement(
            "CED:Family_1",
            "train",
            "CED:Family_1",
            "biolink:has_phenotype",
            "HP:CONTEXT",
            "context",
            attributes_json=json.dumps({"effect_size": 2.0}),
        ),
    ]

    def evaluation(effect_size: float) -> list[ClinicalStatement]:
        return [
            ClinicalStatement(
                "CED:Family_2", "cv", "CED:Family_2", "biolink:has_phenotype", "HP:OTHER", "eval-target", fold=1
            ),
            ClinicalStatement(
                "CED:Family_2",
                "cv",
                "CED:Family_2",
                "biolink:has_phenotype",
                "HP:EVAL_CONTEXT",
                "eval-context",
                attributes_json=json.dumps({"effect_size": effect_size}),
                fold=1,
            ),
        ]

    def normalizer(rows: list[ClinicalStatement]) -> EventNormalizer:
        targets = [target for target in build_targets(rows) if target.kind in {"phenotype", "mutation"}]
        return EventNormalizer.fit([event for target in targets for event in build_statement_events(rows, target)])

    reference = reference_rows(train + evaluation(3.0), train_split=None, fold=1)
    assert [row.group_id for row in reference] == ["CED:Family_1", "CED:Family_1"]
    assert normalizer(reference) == normalizer(reference_rows(train + evaluation(999.0), train_split=None, fold=1))


def _prediction(method: str, *, seen: bool, covered: bool, rank: int) -> dict[str, object]:
    return {
        "fold": 0,
        "group_id": "CED:Family_1",
        "kind": "phenotype",
        "object": "HP:X",
        "rank": rank,
        "seen_in_reference": seen,
        "candidate_has_edges": covered,
        "family_size": 4,
        "method": method,
    }


def test_comparison_uses_frozen_unseen_strata() -> None:
    folds = {
        method: [{"predictions": [_prediction(method, seen=False, covered=True, rank=rank)]}]
        for method, rank in (("frozen", 30), ("graph", 4), ("no_graph", 5), ("graph_no_treatment", 4))
    }
    result = compare_methods(folds, iterations=20, seed=7, alpha=0.05, min_unseen_groups=1)
    assert result["phenotype"]["metrics"]["graph"]["unseen"]["support"] == 1
    assert result["phenotype"]["comparisons"]["graph_vs_frozen/unseen"]["metrics"]["hits@10"]["difference"] == 1
    assert not result["phenotype"]["adopted"]
    with pytest.raises(ValueError, match="incomplete"):
        compare_methods(folds | {"graph": []}, iterations=20, seed=7, alpha=0.05)


def test_family_weighted_adoption_and_empty_kind() -> None:
    decision = {"metrics": {"hits@10": {"above_frequency": True}}}
    metrics = {
        "graph": {"unseen": {"groups": 8}, "family_weighted_hits@10": 0.77, "all": {"hits@10": 0.80}},
        "frozen": {"family_weighted_hits@10": 0.80, "all": {"hits@10": 0.81}},
    }
    assert not _adoption_decision(metrics, decision, decision, min_unseen_groups=8, max_overall_hits10_loss=0.02)
    metrics["graph"]["family_weighted_hits@10"] = 0.79
    assert _adoption_decision(metrics, decision, decision, min_unseen_groups=8, max_overall_hits10_loss=0.02)
    metrics["graph"]["family_weighted_hits@10"] = None
    assert not _adoption_decision(metrics, decision, decision, min_unseen_groups=8, max_overall_hits10_loss=0.02)
    folds = {
        method: [{"predictions": [_prediction(method, seen=False, covered=True, rank=1)]}]
        for method in ("frozen", "graph", "no_graph", "graph_no_treatment")
    }
    result = compare_methods(folds, iterations=20, seed=7, alpha=0.05, min_unseen_groups=1)
    assert result["phenotype"]["noninferiority_metric"] == "family_weighted_hits@10"
    assert result["mutation"]["adopted"] is False
