from __future__ import annotations

import importlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.model.clinical_nested import NestedRows, partition_id
from ced.model.clinical_nested_selection import NestedChoices, Selection
from ced.model.clinical_profile import ClinicalStatement, TargetKind, evaluate_masked_profiles
from ced.model.clinical_query_graph import BackgroundSeeds, TargetedGraph


def _row(fold: int, kind: TargetKind, target_id: str) -> ClinicalStatement:
    group = f"CED:Family_{fold + 1}"
    predicate = "biolink:has_phenotype" if kind == "phenotype" else "ced:has_mutation"
    return ClinicalStatement(group, "cv", group, predicate, target_id, f"{fold}:{target_id}", fold=fold)


def test_registered_partition_ranks_and_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    model = importlib.import_module("clinical_nested_partition")
    runner = importlib.import_module("run_clinical_nested_cv")
    by_kind: dict[TargetKind, tuple[str, ...]] = {
        "phenotype": ("HP:A", "HP:B", "HP:C"),
        "mutation": ("CED:M1", "CED:M2", "CED:M3"),
        "treatment": ("CHEBI:T",),
        "location": ("UMLS:L",),
    }
    rows = [_row(fold, kind, by_kind[kind][fold]) for fold in range(3) for kind in runner.KINDS]
    nested = NestedRows.from_rows(rows, 3)
    configuration = {
        "epochs": 2,
        "seeds": [7, 13],
        "hidden_width": 4,
        "relation_bases": 4,
        "dropout": 0.1,
        "learning_rate": 0.003,
        "weight_decay": 0.0001,
        "treatment_dropout": 0.1,
        "frequency_weight": 1.0,
        "max_overall_hits10_loss": 0.02,
        "denied_endpoints": ["MONDO:CED"],
    }
    config = {"residual_weights": [0.25, 1.0], "pair_regularization": 0.1, "torch_threads_per_partition": 1}
    graph = TargetedGraph(("HP:A", "HP:B"), (("HP:A", "biolink:related_to", "HP:B", "amalgam"),), {})
    seeds = BackgroundSeeds(graph.seeds, (), ())
    ids = tuple(sorted({node for values in by_kind.values() for node in values}))
    text = {node: np.array([1.0, i / len(ids)]) for i, node in enumerate(ids)}
    sizes = {row.group_id: 1 for row in rows}
    methods = dict.fromkeys(by_kind, "frequency")
    methods["treatment"] = "cooccurrence"
    inputs = model.PartitionInputs(
        "0-1",
        (0, 1),
        nested.reference((0, 1)),
        {fold: nested.evaluation(fold) for fold in (0, 1)},
        by_kind,
        sizes,
        methods,
        configuration,
        config,
        seeds,
        dict.fromkeys(runner.VIEWS, graph),
        text,
        text,
        {},
    )
    with pytest.raises(ValueError, match="overlap"):
        model.run_partition(replace(inputs, reference=inputs.reference + nested.evaluation(1)), tmp_path, "registered")
    artifact = model.run_partition(inputs, tmp_path, "registered")
    assert artifact["test_statement_rows_read"] == 0
    assert all(entry["epochs"] == 2 for entry in artifact["checkpoints"])
    assert len(artifact["pair_models"]) == 6
    assert set(artifact["evaluations"]) == {"0", "1"}
    frozen = artifact["evaluations"]["1"]["frozen"]
    assert frozen == evaluate_masked_profiles(
        (*nested.reference((0, 1)), *nested.evaluation(1)),
        by_kind,
        split="cv",
        fold=1,
        model_by_kind=methods,
        group_sizes=sizes,
        frequency_weight=1.0,
    )
    assert frozen["predictions"][0]["seen_in_reference"] is False
    registration: dict[str, Any] = {
        "partitions": {"0-1": [0, 1]},
        "reference_groups": {"0-1": ["CED:Family_3"]},
        "evaluation_groups": {"0": ["CED:Family_1"], "1": ["CED:Family_2"]},
        "model": configuration,
        "config": config,
    }
    assert runner.load_partition(tmp_path, "0-1", registration, "registered")["reference_groups"] == ["CED:Family_3"]
    modified = json.loads((tmp_path / "partitions/0-1.json").read_text())
    modified["evaluations"]["1"]["frozen"]["predictions"][0]["group_id"] = "CED:Family_3"
    atomic_write_json(tmp_path / "partitions/0-1.json", modified)
    with pytest.raises(ValueError, match="misassigned"):
        runner.load_partition(tmp_path, "0-1", registration, "registered")
    assert model.run_partition(inputs, tmp_path, "registered") == artifact
    path = tmp_path / artifact["checkpoints"][0]["checkpoint"]
    digest = sha256_file(path)
    path.write_bytes(b"changed bytes")
    assert sha256_file(path) != digest
    with pytest.raises(ValueError, match="checkpoint record differs"):
        runner.load_partition(tmp_path, "0-1", registration, "registered")


def _prediction(fold: int, kind: str, rank: int = 20) -> dict[str, Any]:
    return {
        "fold": fold,
        "kind": kind,
        "group_id": f"g{fold}",
        "object": f"target-{kind}",
        "rank": rank,
        "frequency_rank": 20,
        "seen_in_reference": False,
    }


def test_policy_reads_only_the_other_fold_and_preserves_fixed_kinds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    runner = importlib.import_module("run_clinical_nested_cv")
    registration = {
        "outer_folds": [0, 1, 2],
        "config": {"residual_weights": [0.25, 1.0]},
        "group_sizes": {f"g{i}": 1 for i in range(3)},
        "model": {"max_overall_hits10_loss": 0.02},
    }
    inner = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        evaluations = {}
        for held in (a, b):
            option = "pair" if a == 0 and held == 0 else "graph"
            evaluations[str(held)] = {
                "frozen": {"predictions": [_prediction(held, "phenotype")]},
                "arms": {
                    arm: {str(w): [_prediction(held, "phenotype", 1 if arm == option else 20)] for w in (0.25, 1.0)}
                    for arm in runner.OPTIONS
                },
            }
        inner[partition_id((a, b))] = {"evaluations": evaluations}
    choice = runner.choose_policies(inner, registration)
    assert choice[0]["phenotype"].selected == Selection("graph", 0.25)
    assert choice[0]["mutation"].selected.method == runner.BASELINE

    frozen = [_prediction(0, kind) for kind in ("phenotype", "mutation", "treatment", "location")]
    evaluation = {
        "frozen": {"predictions": frozen},
        "arms": {arm: {"0.25": [_prediction(0, kind, 2) for kind in runner.KINDS]} for arm in runner.OUTER_ARMS},
    }
    picks = {kind: NestedChoices.unchanged((1, 2), (0.25, 1.0)) for kind in runner.KINDS}
    by_method = runner.fold_output(evaluation, picks)
    for arm in runner.METHODS:
        assert [row for row in by_method[arm] if row["kind"] not in runner.KINDS] == frozen[2:][::-1]
    assert all(row["rank"] == 20 for row in by_method["selected"])
    assert next(row for row in by_method["graph"] if row["kind"] == "phenotype")["rank"] == 2
    support = dict.fromkeys((row["kind"] for row in frozen), 1)
    runner._check_oof(by_method, support)
    with pytest.raises(ValueError, match="target support"):
        runner._check_oof(by_method, support | {"phenotype": 2})
    changed = [row | {"rank": 1} if row["kind"] == "treatment" else row for row in by_method["selected"]]
    with pytest.raises(ValueError, match="treatment or location"):
        runner._check_oof(by_method | {"selected": changed}, support)
