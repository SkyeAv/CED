"""Fit one registered nested reference partition, then score only its held-out groups."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from run_clinical_query_graph import KINDS, read_json
from run_clinical_query_model import _tensor_digest

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.kg.records import canonical_json
from ced.model.clinical_pair_ranker import PairRanker, fit_pairs
from ced.model.clinical_profile import ClinicalStatement, TargetKind, build_targets, evaluate_masked_profiles
from ced.model.clinical_query_graph import BackgroundSeeds, EventNormalizer, TargetedGraph, build_statement_events
from ced.model.clinical_query_model import (
    GraphInput,
    QueryBatch,
    QueryScorer,
    ScoreKey,
    build_graph_input,
    build_query_batch,
    score_query_scorer,
    train_query_scorer,
)

type Scores = dict[ScoreKey, dict[str, float]]
COMPONENTS = ("graph_base", "graph", "pair_no_path", "pair", "expanded_pair")
OUTER_ARMS = (
    *COMPONENTS,
    "combined",
    "combined_control",
    "graph_no_treatment",
    "pair_no_treatment",
    "combined_no_treatment",
)


def average_scores(sources: Sequence[Scores]) -> Scores:
    if not sources:
        raise ValueError("score averaging requires at least one model")
    for other in sources[1:]:
        if other.keys() != sources[0].keys():
            raise ValueError("score models have different query keys")
        if any(other[key].keys() != values.keys() for key, values in sources[0].items()):
            raise ValueError("score models have different candidate pools")
    n = len(sources)
    return {
        key: {candidate: math.fsum(source[key][candidate] for source in sources) / n for candidate in candidates}
        for key, candidates in sources[0].items()
    }


def check_evaluation_folds(excluded: tuple[int, ...], folds: Sequence[int]) -> None:
    if tuple(sorted(excluded)) != tuple(sorted(folds)) or len(folds) not in {1, 2} or len(set(folds)) != len(folds):
        raise ValueError("evaluation folds must exactly match the held-out partition")


@dataclass(frozen=True)
class PartitionInputs:
    key: str
    excluded: tuple[int, ...]
    reference: tuple[ClinicalStatement, ...]
    evaluation: dict[int, tuple[ClinicalStatement, ...]]
    candidates: dict[TargetKind, tuple[str, ...]]
    group_sizes: dict[str, int]
    methods: dict[TargetKind, str]
    model: dict[str, Any]
    run: dict[str, Any]
    seed_nodes: BackgroundSeeds
    views: dict[str, TargetedGraph]
    graph_text: Mapping[str, np.ndarray]
    pair_text: Mapping[str, np.ndarray]
    categories: dict[str, tuple[str, ...]]


def _graph_batches(
    rows: Sequence[ClinicalStatement], graph: GraphInput, normalizer: EventNormalizer, inputs: PartitionInputs
) -> list[QueryBatch]:
    targets = build_targets(rows)
    return [
        build_query_batch(rows, selected, inputs.candidates[kind], graph, normalizer)
        for kind in KINDS
        if (selected := [target for target in targets if target.kind == kind])
    ]


def _fit_gnn(
    inputs: PartitionInputs, output: Path, registration_sha: str, normalizer: EventNormalizer, view: str
) -> tuple[GraphInput, list[tuple[QueryScorer, Path, str]], list[dict[str, Any]]]:
    c = inputs.model
    candidates = tuple(sorted({node for kind in KINDS for node in inputs.candidates[kind]}))
    context = tuple(sorted(set(inputs.seed_nodes.context) | set(inputs.seed_nodes.treatments)))
    graph = build_graph_input(inputs.views[view], inputs.graph_text, inputs.categories, candidates, context)
    batches = _graph_batches(inputs.reference, graph, normalizer, inputs)
    training_sha = _tensor_digest(graph, batches)
    checkpoints, models = [], []
    for seed in c["seeds"]:
        signature = hashlib.sha256(
            canonical_json(
                {
                    "registration": registration_sha,
                    "partition": inputs.key,
                    "graph": view,
                    "training": training_sha,
                    "seed": seed,
                }
            ).encode()
        ).hexdigest()
        path = output / "checkpoints" / inputs.key / f"{view}-{seed}"
        torch.manual_seed(seed)
        model = QueryScorer(
            graph.features.shape[1],
            hidden=c["hidden_width"],
            layers=2,
            dropout=c["dropout"],
            relation_bases=c["relation_bases"],
        )
        checkpoint = path / "model.pt"
        history_file = path / "history.json"
        if checkpoint.exists():
            saved = torch.load(checkpoint, weights_only=True)
            if saved["protocol"] != "clinical_query_scorer_checkpoint_v1" or saved["signature"] != signature:
                raise ValueError(f"nested checkpoint signature differs for {inputs.key}/{view}/{seed}")
            state = saved["state"]
            epoch = state["epoch"]
            if epoch == c["epochs"]:
                # The checkpoint is atomically replaced before its redundant history sidecar.
                expected_history = {"signature": signature, **state}
                if not history_file.exists() or read_json(history_file) != expected_history:
                    atomic_write_json(history_file, expected_history)
        else:
            epoch = 0
        if epoch < c["epochs"]:
            train_query_scorer(
                model,
                graph,
                batches,
                path=path,
                epochs=c["epochs"],
                seed=seed,
                learning_rate=c["learning_rate"],
                weight_decay=c["weight_decay"],
                treatment_dropout=c["treatment_dropout"],
                signature=signature,
                resume=bool(epoch),
            )
        history = read_json(history_file)
        if history["signature"] != signature or history["epoch"] != c["epochs"]:
            raise ValueError(f"nested checkpoint history differs for {inputs.key}/{view}/{seed}")
        checkpoints.append(
            {
                "partition": inputs.key,
                "view": view,
                "seed": seed,
                "signature": signature,
                "epochs": history["epoch"],
                "parameters": sum(p.numel() for p in model.parameters()),
                "loss": history["losses"][-1],
                "min_gradient": history["minimum"],
                "max_gradient": history["maximum"],
                "checkpoint": str(checkpoint.relative_to(output)),
                "sha256": sha256_file(checkpoint),
                "history_sha256": sha256_file(history_file),
                "training_tensor_sha256": training_sha,
            }
        )
        models.append((model, checkpoint, signature))
    return graph, models, checkpoints


def _gnn_scores(
    graph: GraphInput, models: Sequence[tuple[QueryScorer, Path, str]], batches: list[QueryBatch], *, no_treatment: bool
) -> Scores:
    return average_scores(
        [
            score_query_scorer(
                model, graph, batches, checkpoint=path, signature=signature, without_treatment=no_treatment
            )
            for model, path, signature in models
        ]
    )


def _fit_pairs(inputs: PartitionInputs) -> tuple[dict[int, dict[str, Scores]], list[dict[str, Any]]]:
    predictions: dict[int, dict[str, Scores]] = {fold: {} for fold in inputs.evaluation}
    models = []
    for kind in KINDS:
        for view in ("base", "expanded"):
            ranker = PairRanker(
                inputs.reference,
                kind,
                inputs.candidates[kind],
                inputs.pair_text,
                inputs.views[view],
                denied_endpoints=inputs.model["denied_endpoints"],
            )
            train = ranker.training_examples()
            for ablation in (False, True) if view == "base" else (False,):
                name = "pair_no_path" if ablation else "pair" if view == "base" else "expanded_pair"
                fit = fit_pairs(
                    train.without_paths() if ablation else train, regularization=inputs.run["pair_regularization"]
                )
                models.append(
                    {
                        "kind": kind,
                        "arm": name,
                        "iterations": fit.iterations,
                        "loss": fit.loss,
                        "features": train.feature_names,
                        "coefficients": fit.coefficients.tolist(),
                        "scale": fit.scale.tolist(),
                    }
                )
                for fold, rows in inputs.evaluation.items():
                    test = ranker.examples(rows)
                    predictions[fold].setdefault(name, {}).update(fit.score(test.without_paths() if ablation else test))
                    if len(inputs.excluded) == 1 and not ablation:
                        predictions[fold].setdefault(f"{name}_no_treatment", {}).update(
                            fit.score(ranker.examples(rows, without_treatment=True))
                        )
    return predictions, models


def evaluate_scores(
    inputs: PartitionInputs,
    fold: int,
    residual: Scores | None = None,
    *,
    weight: float = 1.0,
    neural_kinds: Collection[str] = KINDS,
) -> dict[str, Any]:
    """Use exactly this reference slice and one validation fold in the canonical evaluator."""
    if set(neural_kinds) - set(KINDS):
        raise ValueError("neural scoring kinds must be registered clinical kinds")
    methods = inputs.methods if residual is None else inputs.methods | dict.fromkeys(neural_kinds, "neural")
    return evaluate_masked_profiles(
        (*inputs.reference, *inputs.evaluation[fold]),
        inputs.candidates,
        split="cv",
        fold=fold,
        model_by_kind=methods,
        # Preserve the frozen evaluator's metadata; the validated slice contains no `train` rows.
        train_splits=("train", "train_only", "cv"),
        group_sizes=inputs.group_sizes,
        frequency_weight=inputs.model["frequency_weight"],
        neural_scores=None
        if residual is None
        else {
            key: {candidate: value * weight for candidate, value in values.items()} for key, values in residual.items()
        },
    )


def run_partition(inputs: PartitionInputs, output: Path, registration_sha: str) -> dict[str, Any]:
    check_evaluation_folds(inputs.excluded, tuple(inputs.evaluation))
    reference_groups = {row.group_id for row in inputs.reference}
    if any(row.fold in inputs.excluded or row.split not in {"cv", "train_only"} for row in inputs.reference) or any(
        row.group_id in reference_groups or row.fold != fold or row.split != "cv"
        for fold, rows in inputs.evaluation.items()
        for row in rows
    ):
        raise ValueError("nested partition reference/evaluation groups overlap or are mislabeled")
    torch.set_num_threads(inputs.run["torch_threads_per_partition"])
    torch.use_deterministic_algorithms(True)
    normalizer = EventNormalizer.fit(
        [
            event
            for target in build_targets(inputs.reference)
            if target.kind in KINDS
            for event in build_statement_events(inputs.reference, target)
        ]
    )
    predictions, pairs = _fit_pairs(inputs)
    checkpoints = []
    outer = len(inputs.excluded) == 1
    for view in ("base", "expanded"):
        graph, models, records = _fit_gnn(inputs, output, registration_sha, normalizer, view)
        checkpoints.extend(records)
        for fold, rows in inputs.evaluation.items():
            batches = _graph_batches(rows, graph, normalizer, inputs)
            name = "graph_base" if view == "base" else "graph"
            predictions[fold][name] = _gnn_scores(graph, models, batches, no_treatment=False)
            if outer and view == "expanded":
                predictions[fold]["graph_no_treatment"] = _gnn_scores(graph, models, batches, no_treatment=True)
    result = {}
    for fold, scores in predictions.items():
        scores["combined"] = average_scores((scores["graph"], scores["expanded_pair"]))
        if outer:
            scores["combined_control"] = average_scores((scores["graph_base"], scores["pair_no_path"]))
            scores["combined_no_treatment"] = average_scores(
                (scores["graph_no_treatment"], scores["expanded_pair_no_treatment"])
            )
        result[str(fold)] = {
            "frozen": evaluate_scores(inputs, fold),
            "arms": {
                arm: {
                    str(weight): evaluate_scores(inputs, fold, scores[arm], weight=weight)["predictions"]
                    for weight in inputs.run["residual_weights"]
                }
                for arm in (OUTER_ARMS if outer else ("pair", "graph", "combined"))
            },
        }
    document = {
        "registration_sha256": registration_sha,
        "partition": inputs.key,
        "excluded": inputs.excluded,
        "reference_groups": sorted(reference_groups),
        "test_statement_rows_read": sum(
            row.split == "test"
            for row in (*inputs.reference, *(row for rows in inputs.evaluation.values() for row in rows))
        ),
        "evaluations": result,
        "pair_models": pairs,
        "checkpoints": checkpoints,
    }
    atomic_write_json(output / "partitions" / f"{inputs.key}.json", document)
    print("NESTED_PARTITION_OK", inputs.key, flush=True)
    return document
