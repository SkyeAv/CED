from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from analysis_support import prepared_dataset
from test_prepare_topology import NODES, STATEMENTS, prepare

from ced.model.contexts import family_context_from_json, family_qualifier_values
from ced.model.decoder import ComplexDecoder
from ced.model.schemas import TensorRef, TrainingExample
from ced.model.training import build_model, train_step


def test_family_qualifier_namespaces_and_conflicts() -> None:
    qualifiers = {
        "biolink:population_context_qualifier": "CED:Family_2",
        "AMALGAM:population_context_qualifier": ["CED:Family_1", "CED:Family_1"],
        "biolink:disease_context_qualifier": "CED:Family_99",
    }
    assert family_qualifier_values(qualifiers) == ["CED:Family_1", "CED:Family_2"]
    assert family_context_from_json('{"population_context_qualifier":"CED:Family_1"}') == "CED:Family_1"
    assert family_context_from_json("{}") is None
    with pytest.raises(ValueError, match="conflicting family contexts"):
        family_context_from_json(json.dumps(qualifiers))


def test_contextual_complex_is_global_at_initialization_and_masked() -> None:
    decoder = ComplexDecoder(4, 2)
    subjects = torch.randn(3, 4, generator=torch.Generator().manual_seed(1))
    objects = torch.randn(3, 4, generator=torch.Generator().manual_seed(2))
    contexts = torch.randn(3, 4, generator=torch.Generator().manual_seed(3))
    relations = torch.tensor([0, 1, 0])
    baseline = decoder.score(subjects, relations, objects)
    assert torch.equal(
        baseline,
        decoder.score(subjects, relations, objects, contexts, torch.zeros(3, dtype=torch.bool)),
    )
    with torch.no_grad():
        decoder.context_projection.weight.copy_(torch.eye(4))
    conditioned = decoder.score(subjects, relations, objects, contexts, torch.tensor([True, False, True]))
    mask = torch.tensor([True, False, True])
    expected = decoder.score(subjects, relations, objects + contexts * mask.unsqueeze(-1))
    assert torch.allclose(conditioned, expected)
    assert not torch.equal(conditioned, baseline)
    conditioned.sum().backward()
    assert decoder.context_projection.weight.grad is not None
    assert torch.isfinite(decoder.context_projection.weight.grad).all()


def test_contextual_complex_rejects_misaligned_or_invalid_context() -> None:
    decoder = ComplexDecoder(4, 1)
    states = torch.randn(2, 4)
    relations = torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match="supplied together"):
        decoder.score(states, relations, states, states)
    with pytest.raises(ValueError, match="align"):
        decoder.score(states, relations, states, states[:1], torch.ones(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="boolean"):
        decoder.score(states, relations, states, states, torch.ones(2, dtype=torch.long))


def test_prepare_resolves_family_context_and_groups_all_family_statements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(NODES, "id", ["CED:Family_1", "N1", "N2", "N3"])
    monkeypatch.setitem(
        STATEMENTS, "subject", ["CED:Family_1" if value == "N0" else value for value in STATEMENTS["subject"]]
    )
    monkeypatch.setitem(
        STATEMENTS, "object", ["CED:Family_1" if value == "N0" else value for value in STATEMENTS["object"]]
    )
    monkeypatch.setitem(
        STATEMENTS,
        "qualifiers_json",
        [
            '{"AMALGAM:population_context_qualifier":"CED:Family_1"}',
            '{"biolink:population_context_qualifier":"CED:Family_1"}',
            "{}",
            "{}",
            "{}",
            "{}",
        ],
    )
    _, dataset, _ = prepare(tmp_path, monkeypatch)
    manifest = json.loads((dataset / "manifest.json").read_text())
    assert manifest["unresolved_family_contexts"] == 0
    topology = pq.read_table(dataset / "topology.parquet").to_pylist()
    entities = pq.read_table(dataset / "entities.parquet", columns=["id", "idx"]).to_pylist()
    assert any(row["id"] == "CED:Family_1" for row in entities)
    assert [row["context_id"] for row in topology] == [-1, -1, -1, -1, -1, -1]
    assert topology[0]["group_id"] == topology[1]["group_id"] == topology[4]["group_id"]
    assert topology[0]["split"] == topology[1]["split"] == topology[4]["split"]
    assert topology[0]["group_id"] != topology[2]["group_id"]
    assert manifest["clinical_groups"][0]["statements"] == 3
    first_batch = manifest["batches"][0]["graph"]
    assert first_batch["positive_context_id"]["shape"] == first_batch["positive_statement_id"]["shape"]


def test_prepare_records_unresolved_family_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        STATEMENTS,
        "qualifiers_json",
        ['{"population_context_qualifier":"CED:Family_1"}', "{}", "{}", "{}", "{}", "{}"],
    )
    _, dataset, _ = prepare(tmp_path, monkeypatch)
    manifest = json.loads((dataset / "manifest.json").read_text())
    assert manifest["unresolved_family_contexts"] == 1
    context = TensorRef.model_validate(manifest["tensors"]["context_id"]).load(dataset)
    assert context.tolist() == [-1] * 6


def test_training_updates_context_projection_on_qualified_positives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, dataset = prepared_dataset(tmp_path, monkeypatch)
    document = json.loads((dataset / "manifest.json").read_text())
    model = build_model(document, dataset, document["edge_type_count"], seed=11)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model.decoder.context_projection.weight.detach().clone()
    qualified_batches = 0
    for batch in document["batches"]:
        example = TrainingExample.model_validate(batch)
        if example.split != "train":
            continue
        graph = example.graph
        assert graph.positive_context_id is not None
        contexts = graph.positive_context_id.load(dataset)
        if not (contexts >= 0).any():
            continue
        # The shard writer must guarantee this; see test_sampled_graph_contains_every_family_context.
        nodes = graph.global_node_id.load(dataset)
        assert np.isin(contexts[contexts >= 0], nodes).all(), "family context entity absent from sampled graph"
        loss = train_step(
            model,
            optimizer,
            dataset,
            batch,
            graph,
            features=None,
            auxiliary_weight=0.0,
            attribute_weight=0.0,
            device=torch.device("cpu"),
        )
        assert math.isfinite(loss)
        qualified_batches += 1
    assert qualified_batches > 0
    assert not torch.equal(before, model.decoder.context_projection.weight.detach())


def test_sampled_graph_contains_every_family_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every qualifier-bearing positive must find its family entity in its own sampled graph.

    Why: the shard writer seeds neighborhood sampling from the positive triple's endpoints and its
    negative-sample endpoints. A family context entity is a separate node, so fanout reached it only
    by chance. Auditing the production dataset found 797 of 960 qualifier-bearing positives with the
    context entity missing -- spread across 572 train, 119 validation and 106 test batches -- which
    made family conditioning dead rather than merely sparse: ``context_projection`` is
    zero-initialised, so with every context masked it would receive no gradient and stay zero,
    silently reducing per-family prediction to the global model.

    ``sample_neighborhood`` always retains its seeds, so adding context entities to the seeds is the
    guarantee. This test asserts the resulting invariant directly, on every batch of every split;
    the small synthetic fixture cannot reproduce the sparse-fanout conditions that hid the bug in
    production, so the invariant itself is what must be pinned.
    """
    _, dataset = prepared_dataset(tmp_path, monkeypatch)
    document = json.loads((dataset / "manifest.json").read_text())
    checked = 0
    for batch in document["batches"]:
        graph = TrainingExample.model_validate(batch).graph
        if graph.positive_context_id is None:
            continue
        contexts = graph.positive_context_id.load(dataset)
        valid = contexts[contexts >= 0]
        if valid.size == 0:
            continue
        nodes = graph.global_node_id.load(dataset)
        absent = valid[~np.isin(valid, nodes)]
        assert absent.size == 0, f"family context entities missing from sampled graph: {absent.tolist()}"
        checked += int(valid.size)
    assert checked > 0, "fixture must exercise at least one qualifier-bearing positive"


def test_treatment_free_preparation_removes_treatment_edges_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(STATEMENTS, "predicate", ["biolink:applied_to_treat", "p1", "p0", "p2", "p0", "p1"])
    _, dataset, _ = prepare(tmp_path, monkeypatch, treatment_free=True)
    manifest = json.loads((dataset / "manifest.json").read_text())
    assert manifest["view"] == "treatment_free"
    relations = pq.read_table(dataset / "relations.parquet", columns=["id"])["id"].to_pylist()
    assert "biolink:applied_to_treat" not in relations
    topology = pq.read_table(dataset / "topology.parquet")
    assert topology.num_rows == 5
    assert manifest["statements"] == 5
