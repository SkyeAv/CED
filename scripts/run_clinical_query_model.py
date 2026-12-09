"""Train and evaluate the preregistered compact query GNN without opening the final test."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from run_clinical_query_graph import REPO, Inputs, load_inputs, node_categories, read_json, row_key

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.loader import read_yaml
from ced.kg.records import canonical_json
from ced.model.clinical_profile import ProfileTarget, build_targets, reference_rows
from ced.model.clinical_query_graph import EventNormalizer, TargetedGraph, build_statement_events
from ced.model.clinical_query_model import (
    KINDS,
    MODEL_METHODS,
    NO_GRAPH_ABLATION,
    GraphInput,
    QueryBatch,
    QueryScorer,
    ScoreKey,
    TrainingResult,
    build_graph_input,
    build_query_batch,
    compare_methods,
    ensemble_query_scores,
    registration_matches,
    score_query_scorer,
    train_query_scorer,
)
from ced.model.clinical_representations import load_text_representation


@dataclass
class PreparedFold:
    fold: int
    graph: TargetedGraph
    graph_input: GraphInput
    train: list[QueryBatch]
    evaluation: list[QueryBatch]
    coverage: dict[tuple[int, str, str, str], dict[str, Any]]
    base_signature: dict[str, Any]


def _target(row: dict[str, Any]) -> ProfileTarget:
    return ProfileTarget(row["group_id"], "cv", row["kind"], row["object"], tuple(row["predicates"]), row["fold"])


def _tensor_digest(graph: GraphInput, batches: list[QueryBatch]) -> str:
    digest = hashlib.sha256()
    for value in (graph.features, graph.source, graph.destination, graph.relation, graph.structural):
        array = value.detach().cpu().numpy()
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    for batch in sorted(batches, key=lambda value: value.targets[0].kind):
        digest.update(
            canonical_json([(target.group_id, target.kind, target.object) for target in batch.targets]).encode()
        )
        digest.update(canonical_json(batch.candidates).encode())
        for value in (
            batch.features,
            batch.endpoints,
            batch.valid,
            batch.treatment,
            batch.reliability,
            batch.target_index,
            batch.allowed,
            batch.weights,
        ):
            array = value.detach().cpu().numpy()
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def prepare_fold(
    inputs: Inputs,
    coverage_root: Path,
    coverage: dict[str, Any],
    coverage_rows: dict[str, list[dict[str, Any]]],
    text: Mapping[str, np.ndarray],
    categories: dict[str, tuple[str, ...]],
    fold: int,
) -> PreparedFold:
    chosen = coverage["chosen_background"]
    graph_path = coverage_root / f"fold-{fold}-{chosen}.json"
    seeds = inputs.seeds(fold)
    graph = TargetedGraph.read(graph_path, expected_seeds=seeds.identifiers)
    if sha256_file(graph_path) != coverage["folds"][str(fold)][chosen]["sha256"]:
        raise ValueError("selected fold graph checksum differs")
    all_candidates = tuple(sorted({value for kind in KINDS for value in inputs.candidates[kind]}))
    context = tuple(sorted(set(seeds.context) | set(seeds.treatments)))
    graph_input = build_graph_input(graph, text, categories, all_candidates, context)
    train_rows = reference_rows(inputs.rows, train_split=None, fold=fold)
    train_targets = [target for target in build_targets(train_rows) if target.kind in KINDS]
    events = [event for target in train_targets for event in build_statement_events(train_rows, target)]
    normalizer = EventNormalizer.fit(events)
    train_batches = [
        build_query_batch(
            train_rows,
            [target for target in train_targets if target.kind == kind],
            inputs.candidates[kind],
            graph_input,
            normalizer,
        )
        for kind in KINDS
    ]
    evaluation_rows = [row for row in inputs.rows if row.split == "cv" and row.fold == fold]
    evaluation_targets = [_target(row) for row in inputs.controls[fold]["predictions"] if row["kind"] in KINDS]
    evaluation_batches = [
        build_query_batch(
            evaluation_rows,
            [target for target in evaluation_targets if target.kind == kind],
            inputs.candidates[kind],
            graph_input,
            normalizer,
        )
        for kind in KINDS
    ]
    lookup = {row_key(row): row for row in coverage_rows[chosen] if row["fold"] == fold}
    base = {
        "fold": fold,
        "graph_sha256": graph.digest,
        "graph_file_sha256": sha256_file(graph_path),
        "training_tensor_sha256": _tensor_digest(graph_input, train_batches),
        "evaluation_tensor_sha256": _tensor_digest(graph_input, evaluation_batches),
        "normalizer": normalizer.__dict__,
        "train_targets": len(train_targets),
        "evaluation_targets": len(evaluation_targets),
        "candidate_counts": {kind: len(inputs.candidates[kind]) for kind in KINDS},
    }
    return PreparedFold(fold, graph, graph_input, train_batches, evaluation_batches, lookup, base)


def _result_record(result: TrainingResult, output: Path) -> dict[str, Any]:
    return {
        "path": str(result.path.relative_to(output)),
        "sha256": result.sha256,
        "epochs": result.epochs,
        "parameters": result.parameters,
        "minimum_finite_gradient": result.minimum_finite_gradient,
        "maximum_finite_gradient": result.maximum_finite_gradient,
        "final_loss": result.losses[-1],
        "losses": len(result.losses),
        "resumed_from": str(result.resumed_from.relative_to(output)) if result.resumed_from else None,
    }


def _resume_result(path: Path, signature: str, epochs: int, output: Path) -> dict[str, Any] | None:
    history_path = path / "history.json"
    checkpoint = path / "model.pt"
    if not history_path.exists():
        return None
    history = read_json(history_path)
    if history["signature"] != signature or history["epoch"] != epochs or not checkpoint.exists():
        return None
    return {
        "path": str(path.relative_to(output)),
        "sha256": sha256_file(checkpoint),
        "epochs": epochs,
        "parameters": None,
        "minimum_finite_gradient": history["minimum"],
        "maximum_finite_gradient": history["maximum"],
        "final_loss": history["losses"][-1],
        "losses": len(history["losses"]),
        "resumed_from": str(path.relative_to(output)),
    }


def run(inputs: Inputs, coverage_root: Path, output: Path, *, resume: bool) -> dict[str, Any]:
    coverage_root = coverage_root.resolve()
    c = inputs.config
    coverage_path = coverage_root / "coverage.json"
    coverage = read_json(coverage_path)
    registration = read_json(coverage_root / "registration.json")
    if (
        coverage["test_consulted"] is not False
        or coverage["registration_sha256"] != sha256_file(coverage_root / "registration.json")
        or registration["config_sha256"] != sha256_file(REPO / "src/ced/config/clinical-query-graph-v1.yaml")
        or registration["split_id"] != inputs.manifest.split_id
    ):
        raise ValueError("coverage registration is not bound to this experiment")
    for name, expected in registration["implementation_sha256"].items():
        if sha256_file(REPO / name) != expected:
            raise ValueError(f"coverage implementation changed: {name}")
    coverage_rows = read_json(coverage_root / "coverage-rows.json")
    if sha256_file(coverage_root / "coverage-rows.json") != coverage["coverage_rows_sha256"]:
        raise ValueError("coverage row checksum differs")
    graphs = [
        TargetedGraph.read(
            coverage_root / f"fold-{fold}-{coverage['chosen_background']}.json",
            expected_seeds=inputs.seeds(fold).identifiers,
        )
        for fold in inputs.controls
    ]
    all_candidates = {value for kind in KINDS for value in inputs.candidates[kind]}
    nodes = set(all_candidates)
    for graph in graphs:
        nodes.update(graph.nodes)
    text = load_text_representation(inputs.text_index, sorted(nodes), width=96, missing_policy="zero")
    categories = node_categories(inputs.snapshot, sorted(nodes))
    prepared = [
        prepare_fold(inputs, coverage_root, coverage, coverage_rows, text.values, categories, fold)
        for fold in sorted(inputs.controls)
    ]
    implementation = {
        name: sha256_file(REPO / name)
        for name in (
            "scripts/run_clinical_query_model.py",
            "scripts/run_clinical_query_graph.py",
            "src/ced/model/clinical_query_model.py",
            "src/ced/model/clinical_query_graph.py",
            "src/ced/model/clinical_representations.py",
            "src/ced/model/clinical_profile.py",
        )
    }
    model_registration_path = output / "registration.json"
    model_registration = {
        "protocol": "clinical_query_model_registration_v1",
        "coverage_path": str(coverage_root),
        "coverage_sha256": sha256_file(coverage_path),
        "config_sha256": registration["config_sha256"],
        "split_id": inputs.manifest.split_id,
        "implementation_sha256": implementation,
        "fold_signatures": {str(item.fold): item.base_signature for item in prepared},
        "test_consulted": False,
    }
    if resume:
        if not model_registration_path.exists():
            raise FileNotFoundError(model_registration_path)
        existing_registration = read_json(model_registration_path)
        existing_registration.pop("registered_at", None)
        if not registration_matches(existing_registration, model_registration):
            raise ValueError("model resume registration differs")
    else:
        output.mkdir(parents=True)
        with model_registration_path.open("x", encoding="utf-8") as stream:
            json.dump(
                model_registration | {"registered_at": datetime.now(UTC).isoformat()}, stream, indent=2, sort_keys=True
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    torch.set_num_threads(int(c["torch_threads"]))
    torch.use_deterministic_algorithms(True)
    seed_scores: dict[tuple[str, int], list[dict[ScoreKey, dict[str, float]]]] = defaultdict(list)
    checkpoints = []
    for item in prepared:
        for method, layers in (("graph", 2), ("no_graph", 0)):
            for seed in c["seeds"]:
                signature = hashlib.sha256(
                    canonical_json(
                        {
                            **item.base_signature,
                            "method": method,
                            "layers": layers,
                            "seed": seed,
                            "hidden": c["hidden_width"],
                            "relation_bases": c["relation_bases"],
                            "dropout": c["dropout"],
                            "epochs": c["epochs"],
                            "learning_rate": c["learning_rate"],
                            "weight_decay": c["weight_decay"],
                            "treatment_dropout": c["treatment_dropout"],
                            "implementation": implementation,
                        }
                    ).encode()
                ).hexdigest()
                path = output / "checkpoints" / f"fold-{item.fold}" / f"{method}-{seed}"
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = QueryScorer(
                    item.graph_input.features.shape[1],
                    hidden=c["hidden_width"],
                    layers=layers,
                    dropout=c["dropout"],
                    relation_bases=c["relation_bases"],
                )
                record = _resume_result(path, signature, c["epochs"], output) if resume else None
                if record is None:
                    result = train_query_scorer(
                        model,
                        item.graph_input,
                        item.train,
                        path=path,
                        epochs=c["epochs"],
                        seed=seed,
                        learning_rate=c["learning_rate"],
                        weight_decay=c["weight_decay"],
                        treatment_dropout=c["treatment_dropout"],
                        signature=signature,
                        resume=resume and (path / "model.pt").exists(),
                    )
                    record = _result_record(result, output)
                record["parameters"] = sum(parameter.numel() for parameter in model.parameters())
                checkpoints.append(record)
                atomic_write_json(
                    output / "progress.json",
                    {
                        "checkpoints": checkpoints,
                        "complete": len(checkpoints) == len(prepared) * 2 * len(c["seeds"]),
                    },
                )
                full_scores = score_query_scorer(
                    model, item.graph_input, item.evaluation, checkpoint=path / "model.pt", signature=signature
                )
                seed_scores[method, item.fold].append(full_scores)
                if method == "graph":
                    seed_scores["graph_no_treatment", item.fold].append(
                        score_query_scorer(
                            model,
                            item.graph_input,
                            item.evaluation,
                            checkpoint=path / "model.pt",
                            signature=signature,
                            without_treatment=True,
                        )
                    )
    ensemble = ensemble_query_scores(seed_scores, folds=tuple(inputs.controls), seed_count=len(c["seeds"]))
    folds: dict[str, list[dict[str, Any]]] = {"frozen": [], **{method: [] for method in MODEL_METHODS}}
    for item in prepared:
        control = copy.deepcopy(inputs.controls[item.fold])
        for row in control["predictions"]:
            row["family_size"] = inputs.group_sizes[row["group_id"]]
            row["candidate_has_edges"] = bool(item.graph.degrees[row["object"]])
            if row["kind"] in KINDS:
                evidence = item.coverage[row_key(row)]
                row["two_hop_query_connection"] = evidence["two_hop_query_connection"]
        folds["frozen"].append(control)
        for method in MODEL_METHODS:
            scores = {
                key: values
                for key, values in ensemble[method].items()
                if key[2] in {target.object for target in item.evaluation[0].targets + item.evaluation[1].targets}
            }
            result = evaluate_fold(inputs, item.fold, scores)
            for row in result["predictions"]:
                if row["kind"] not in KINDS:
                    original = next(
                        value for value in inputs.controls[item.fold]["predictions"] if row_key(value) == row_key(row)
                    )
                    if row != original:
                        raise ValueError("treatment/location control changed")
                row["family_size"] = inputs.group_sizes[row["group_id"]]
                row["candidate_has_edges"] = bool(item.graph.degrees[row["object"]])
                if row["kind"] in KINDS:
                    row["two_hop_query_connection"] = item.coverage[row_key(row)]["two_hop_query_connection"]
            folds[method].append(result)
    comparisons = compare_methods(
        folds,
        iterations=c["bootstrap_iterations"],
        seed=c["bootstrap_seed"],
        alpha=c["alpha"],
        min_unseen_groups=c["min_unseen_groups_for_adoption"],
        max_overall_hits10_loss=c["max_overall_hits10_loss"],
    )
    oof_path = output / "oof.json"
    atomic_write_json(oof_path, folds)
    report = {
        "protocol": "clinical_query_model_cv_v1",
        "registration_sha256": sha256_file(model_registration_path),
        "coverage_sha256": sha256_file(coverage_path),
        "split_id": inputs.manifest.split_id,
        "test_consulted": False,
        "test_statement_rows_read": 0,
        "test_statement_rows_loaded_for_scoring": 0,
        "control_reproduced": True,
        "control_targets": sum(len(fold["predictions"]) for fold in folds["frozen"]),
        "fixed_epochs": c["epochs"],
        "no_graph_ablation": NO_GRAPH_ABLATION,
        "seeds": c["seeds"],
        "checkpoints": checkpoints,
        "execution_device": "cpu",
        "torch_threads": c["torch_threads"],
        "deterministic_algorithms": True,
        "background": coverage["chosen_background"],
        "coverage": coverage["coverage"][coverage["chosen_background"]],
        "comparisons": comparisons,
        "selection": {
            kind: {
                "status": "exploratory_adopted" if values["adopted"] else "retained_frozen_control",
                "adopted": values["adopted"],
            }
            for kind, values in comparisons.items()
        },
        "oof_sha256": sha256_file(oof_path),
        "scope": (
            "phenotype/mutation exploratory grouped CV; frozen treatment/location controls only; "
            "no clinical-benefit claim; no_graph is zero message passing with graph degree/connectivity features retained"
        ),
    }
    atomic_write_json(output / "report.json", report)
    print(
        "QUERY_MODEL_CV_OK",
        {kind: values["metrics"]["graph"]["unseen"] for kind, values in comparisons.items()},
        sha256_file(output / "report.json"),
        flush=True,
    )
    return report


def evaluate_fold(inputs: Inputs, fold: int, scores: dict[ScoreKey, dict[str, float]]) -> dict[str, Any]:
    from ced.model.clinical_profile import evaluate_masked_profiles

    return evaluate_masked_profiles(
        inputs.rows,
        inputs.candidates,
        **inputs.options(fold),
        model_by_kind=inputs.methods | dict.fromkeys(KINDS, "neural"),
        neural_scores=scores,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--coverage", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    inputs = load_inputs(
        args.production, args.artifacts, read_yaml(REPO / "src/ced/config/clinical-query-graph-v1.yaml")
    )
    run(inputs, args.coverage, args.output, resume=args.resume)


if __name__ == "__main__":
    main()
