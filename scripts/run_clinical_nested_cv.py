"""Registered nested grouped CV of clinical graph, pair, and combined scorers."""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile
from typing import Any

import numpy as np
from build_clinical_nested_graphs import DEFAULT_CONFIG as GRAPH_CONFIG
from build_clinical_nested_graphs import VIEWS, load_graph, load_nested_inputs, reference_seeds
from build_clinical_nested_graphs import verify as verify_graphs
from clinical_nested_partition import OUTER_ARMS, PartitionInputs, run_partition
from run_clinical_query_graph import REPO, Inputs, node_categories, read_json, read_yaml, row_key, summarize_coverage

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.model.clinical_nested import NestedRows, partition_id
from ced.model.clinical_nested_selection import (
    BASELINE,
    KINDS,
    OPTIONS,
    NestedChoices,
    Prediction,
    align_predictions,
    compare_nested,
    matched_control,
    select_nested,
)
from ced.model.clinical_query_model import registration_matches
from ced.model.clinical_representations import load_text_representation

PROTOCOL = "clinical_nested_cv_v1"
DEFAULT_CONFIG = REPO / "src/ced/config/clinical-nested-cv-v1.yaml"
POLICY_ARMS = ("selected", "selected_control", "selected_no_treatment")
METHODS = (BASELINE, *OUTER_ARMS, *POLICY_ARMS)
FROZEN_SUPPORT = {"phenotype": 586, "mutation": 71, "treatment": 65, "location": 46}


@dataclass(frozen=True)
class RunPaths:
    production: Path
    artifacts: Path
    graphs: Path
    output: Path
    config: Path


def registered_sources() -> tuple[Path, ...]:
    return tuple(
        REPO / name
        for name in (
            "pyproject.toml",
            "uv.lock",
            "scripts/run_clinical_nested_cv.py",
            "scripts/clinical_nested_partition.py",
            "scripts/build_clinical_nested_graphs.py",
            "scripts/run_clinical_query_graph.py",
            "scripts/run_clinical_query_model.py",
            "src/ced/config/clinical-nested-evidence-v1.yaml",
            "src/ced/config/clinical-query-graph-v1.yaml",
            "src/ced/model/clinical_nested.py",
            "src/ced/model/clinical_nested_selection.py",
            "src/ced/model/clinical_pair_ranker.py",
            "src/ced/model/clinical_profile.py",
            "src/ced/model/clinical_query_graph.py",
            "src/ced/model/clinical_query_model.py",
            "src/ced/model/clinical_representations.py",
            "src/ced/model/clinical_baselines.py",
            "src/ced/model/clinical_census.py",
            "src/ced/model/clinical_split.py",
            "src/ced/model/clinical_background.py",
            "src/ced/model/clinical_candidate_graph.py",
        )
    )


def start_registration(paths: RunPaths, inputs: Inputs, rows: NestedRows, config: dict[str, Any], resume: bool) -> str:
    source_paths = {str(path.relative_to(REPO)): path for path in registered_sources()}
    source_paths["config/clinical-nested-cv.yaml"] = paths.config
    registration = {
        "protocol": PROTOCOL,
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "config": config,
        "config_sha256": sha256_file(paths.config),
        "graph_report_sha256": sha256_file(paths.graphs / "coverage.json"),
        "split_id": inputs.manifest.split_id,
        "dataset_id": inputs.manifest.dataset_id,
        "snapshot_id": inputs.manifest.snapshot_id,
        "partitions": {partition_id(part): part for part in rows.exclusions},
        "reference_groups": {
            partition_id(part): sorted({row.group_id for row in rows.reference(part)}) for part in rows.exclusions
        },
        "evaluation_groups": {
            str(fold): sorted({row.group_id for row in statements}) for fold, statements in enumerate(rows.folds)
        },
        "outer_folds": list(range(len(rows.folds))),
        "model": inputs.config,
        "implementation_sha256": {name: sha256_file(path) for name, path in source_paths.items()},
        "group_sizes": inputs.group_sizes,
        "frozen_support": FROZEN_SUPPORT,
        "scope": "exploratory masked-profile grouped CV; final test not accessed; no clinical-benefit probabilities",
        "test_consulted": False,
    }
    path = paths.output / "registration.json"
    if resume:
        existing = read_json(path)
        existing.pop("registered_at")
        if not registration_matches(existing, registration) or (paths.output / "report.json").exists():
            raise ValueError("registered nested run changed or already completed")
    else:
        paths.output.mkdir(parents=True)
        for name, source in source_paths.items():
            dest = paths.output / "implementation" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, dest)
            if sha256_file(dest) != registration["implementation_sha256"][name]:
                raise ValueError(f"registered implementation changed while copying: {name}")
        atomic_write_json(path, registration | {"registered_at": datetime.now(UTC).isoformat()})
    return sha256_file(path)


def load_partition(output: Path, key: str, registration: Mapping[str, Any], registration_sha: str) -> dict[str, Any]:
    path = output / "partitions" / f"{key}.json"
    artifact = read_json(path)
    excluded = registration["partitions"][key]
    if (
        artifact["registration_sha256"] != registration_sha
        or artifact["partition"] != key
        or artifact["excluded"] != excluded
        or artifact["test_statement_rows_read"] != 0
        or artifact["reference_groups"] != registration["reference_groups"][key]
        or set(artifact["evaluations"]) != {str(fold) for fold in excluded}
    ):
        raise ValueError(f"nested partition is not bound to its registered holdouts: {key}")
    arms = OUTER_ARMS if len(excluded) == 1 else OPTIONS
    weights = {str(weight) for weight in registration["config"]["residual_weights"]}
    for fold, evidence in artifact["evaluations"].items():
        if set(evidence["arms"]) != set(arms) or any(set(values) != weights for values in evidence["arms"].values()):
            raise ValueError(f"nested prediction grid is incomplete for {key}/{fold}")
        groups = set(registration["evaluation_groups"][fold])
        for rows in (
            evidence["frozen"]["predictions"],
            *(v for arm in evidence["arms"].values() for v in arm.values()),
        ):
            if any(row["fold"] != int(fold) or row["group_id"] not in groups for row in rows):
                raise ValueError(f"misassigned validation prediction in {key}/{fold}")
    expected = {(view, seed) for view in VIEWS for seed in registration["model"]["seeds"]}
    records = artifact["checkpoints"]
    if len(records) != len(expected) or {(record["view"], record["seed"]) for record in records} != expected:
        raise ValueError(f"nested checkpoint matrix incomplete for {key}")
    for record in records:
        checkpoint = Path("checkpoints") / key / f"{record['view']}-{record['seed']}" / "model.pt"
        history = output / checkpoint.with_name("history.json")
        if (
            Path(record["checkpoint"]) != checkpoint
            or record["partition"] != key
            or record["epochs"] != registration["model"]["epochs"]
            or record["parameters"] < 1
            or not all(math.isfinite(record[name]) for name in ("loss", "min_gradient", "max_gradient"))
            or sha256_file(output / checkpoint) != record["sha256"]
            or sha256_file(history) != record["history_sha256"]
        ):
            raise ValueError(f"nested checkpoint record differs for {key}")
    pairs = artifact["pair_models"]
    if (
        len(pairs) != 6
        or {(r["kind"], r["arm"]) for r in pairs}
        != {(kind, arm) for kind in KINDS for arm in ("pair", "pair_no_path", "expanded_pair")}
        or any(
            len(r["features"]) != len(r["coefficients"])
            or len(r["features"]) != len(r["scale"])
            or not all(math.isfinite(v) for v in (r["loss"], *r["coefficients"], *r["scale"]))
            or not r["features"]
            or any(v <= 0 for v in r["scale"])
            for r in pairs
        )
    ):
        raise ValueError(f"nested pair fit evidence differs for {key}")
    return artifact


def predictions(rows: Sequence[Mapping[str, Any]], kind: str | None = None) -> tuple[Prediction, ...]:
    return tuple(
        Prediction(
            row["fold"],
            row["group_id"],
            row["kind"],
            row["object"],
            row["rank"],
            row["frequency_rank"],
            row["seen_in_reference"],
        )
        for row in rows
        if kind is None or kind == row["kind"]
    )


def choose_policies(inner: Mapping[str, Any], registration: Mapping[str, Any]) -> dict[int, dict[str, NestedChoices]]:
    """This function receives only inner partition objects, never outer prediction artifacts."""
    folds = registration["outer_folds"]
    weights = registration["config"]["residual_weights"]
    result = {}
    for outer in folds:
        evaluations = [inner[partition_id((outer, held))]["evaluations"][str(held)] for held in folds if held != outer]
        choice = {}
        for kind in KINDS:
            base = tuple(row for run in evaluations for row in predictions(run["frozen"]["predictions"], kind))
            grid = {
                (arm, weight): tuple(
                    row for run in evaluations for row in predictions(run["arms"][arm][str(weight)], kind)
                )
                for arm in OPTIONS
                for weight in weights
            }
            choice[kind] = select_nested(
                base,
                grid,
                registration["group_sizes"],
                outer=outer,
                folds=folds,
                weights=weights,
                max_loss=registration["model"]["max_overall_hits10_loss"],
            )
        result[outer] = choice
    return result


def fold_output(evaluation: Mapping[str, Any], choices: Mapping[str, NestedChoices]) -> dict[str, list[dict[str, Any]]]:
    floor = evaluation["frozen"]["predictions"]
    rows = {method: [] for method in METHODS}
    rows[BASELINE] = floor
    for kind in KINDS:
        baseline = [row for row in floor if row["kind"] == kind]
        baseline_by_key = {row_key(row): row for row in baseline}
        chosen = choices[kind]
        descriptive = {
            "pair": "pair",
            "graph": "graph",
            "combined": "combined",
            "pair_no_path": "pair",
            "graph_base": "graph",
            "combined_control": "combined",
            "expanded_pair": "combined",
            "graph_no_treatment": "graph",
            "pair_no_treatment": "pair",
            "combined_no_treatment": "combined",
        }
        selected = chosen.selected
        arms = {method: (method, chosen.by_option[option]) for method, option in descriptive.items()} | {
            "selected": (selected.method, selected.weight),
            "selected_control": (matched_control(selected.method), selected.weight),
            "selected_no_treatment": (
                selected.method if selected.method == BASELINE else f"{selected.method}_no_treatment",
                selected.weight,
            ),
        }
        for method, (arm, weight) in arms.items():
            used = (
                baseline
                if arm == BASELINE
                else [row for row in evaluation["arms"][arm][str(weight)] if row["kind"] == kind]
            )
            align_predictions(predictions(baseline), predictions(used))
            rows[method].extend(
                baseline_by_key[row_key(row)] | {"rank": row["rank"], "residual_arm": arm, "residual_weight": weight}
                for row in used
            )
    for name in METHODS:
        if name != BASELINE:
            rows[name].extend(row for row in floor if row["kind"] not in KINDS)
    return {name: sorted(values, key=row_key) for name, values in rows.items()}


def execute_partitions(
    parts: Sequence[tuple[int, ...]],
    paths: RunPaths,
    inputs: Inputs,
    rows: NestedRows,
    graphs: Mapping[str, Any],
    registration: Mapping[str, Any],
    registration_sha: str,
    graph_text: Mapping[str, np.ndarray],
    pair_text: Mapping[str, np.ndarray],
    categories: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    completed = {}
    pending = []
    for excluded in parts:
        key = partition_id(excluded)
        if (paths.output / "partitions" / f"{key}.json").is_file():
            completed[key] = load_partition(paths.output, key, registration, registration_sha)
            continue
        seeds = reference_seeds(inputs, rows, excluded)
        pending.append(
            PartitionInputs(
                key,
                excluded,
                rows.reference(excluded),
                {fold: rows.evaluation(fold) for fold in excluded},
                inputs.candidates,
                inputs.group_sizes,
                inputs.methods,
                inputs.config,
                registration["config"],
                seeds,
                {
                    view: load_graph(paths.graphs, graphs, excluded, view, expected_seeds=seeds.identifiers)
                    for view in VIEWS
                },
                graph_text,
                pair_text,
                categories,
            )
        )
    workers = min(len(pending), registration["config"]["parallel_partitions"])
    if not workers:
        return completed
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = {pool.submit(run_partition, part, paths.output, registration_sha): part.key for part in pending}
        for job in as_completed(jobs):
            job.result()
            key = jobs[job]
            completed[key] = load_partition(paths.output, key, registration, registration_sha)
    return completed


def score_report(oof: Mapping[str, Sequence[Mapping[str, Any]]], registration: Mapping[str, Any]) -> dict[str, Any]:
    c = registration["model"]
    return compare_nested(
        {method: predictions(rows) for method, rows in oof.items()},
        registration["group_sizes"],
        iterations=c["bootstrap_iterations"],
        seed=c["bootstrap_seed"],
        alpha=c["alpha"],
        min_groups=c["min_unseen_groups_for_adoption"],
        max_loss=c["max_overall_hits10_loss"],
    )


def treatment_sensitivity(oof: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    result = {}
    for method in (*OPTIONS, "selected"):
        full = predictions(oof[method])
        clean = align_predictions(full, predictions(oof[f"{method}_no_treatment"]))
        pairs = list(zip(full, clean, strict=True))
        result[method] = {}
        for kind in KINDS:
            result[method][kind] = {}
            for label in ("all", "unseen"):
                rows = [(a, b) for a, b in pairs if a.kind == kind and (label == "all" or not a.seen)]
                result[method][kind][label] = {
                    "support": len(rows),
                    "rank_changes": sum(a.rank != b.rank for a, b in rows),
                    "hits10_changes": sum((a.rank <= 10) != (b.rank <= 10) for a, b in rows),
                }
    return result


def _check_oof(oof: Mapping[str, Sequence[Mapping[str, Any]]], expected: Mapping[str, int]) -> None:
    if set(oof) != set(METHODS):
        raise ValueError("nested OOF methods differ from registration")
    floor = oof[BASELINE]
    if {kind: sum(row["kind"] == kind for row in floor) for kind in expected} != expected:
        raise ValueError("nested CV did not reproduce the frozen target support")
    fixed = [row for row in floor if row["kind"] not in KINDS]
    for method, values in oof.items():
        align_predictions(predictions(floor), predictions(values))
        if [row for row in values if row["kind"] not in KINDS] != fixed:
            raise ValueError(f"treatment or location ranks changed for {method}")


def run(paths: RunPaths, *, resume: bool) -> None:
    config = read_yaml(paths.config)
    workers, threads = config["parallel_partitions"], config["torch_threads_per_partition"]
    if config["schema_version"] != 1 or min(workers, threads) < 1 or workers * threads > min(80, os.cpu_count() or 1):
        raise ValueError("invalid nested CPU execution budget")
    graph_report = verify_graphs(paths.graphs)
    if sha256_file(paths.graphs / "coverage.json") != config["graph_coverage_sha256"]:
        raise ValueError("nested graph coverage does not match preregistered digest")
    inputs, rows = load_nested_inputs(paths.production, paths.artifacts, read_yaml(GRAPH_CONFIG))
    if graph_report["split_id"] != inputs.manifest.split_id:
        raise ValueError("nested graphs have the wrong grouped CV split")
    for excluded in rows.exclusions:
        record = graph_report["partitions"][partition_id(excluded)]
        if record["reference_groups"] != sorted({row.group_id for row in rows.reference(excluded)}):
            raise ValueError("nested graph references differ from the frozen training partition")
    registration_sha = start_registration(paths, inputs, rows, config, resume)
    registration = read_json(paths.output / "registration.json")
    print("NESTED_REGISTERED", registration_sha, flush=True)
    candidate_nodes = {node for values in inputs.candidates.values() for node in values}
    graph_nodes = set(candidate_nodes)
    for excluded in rows.exclusions:
        for view in VIEWS:
            graph_nodes.update(load_graph(paths.graphs, graph_report, excluded, view).nodes)
    graph_text = load_text_representation(
        inputs.text_index, sorted(graph_nodes), width=config["gnn_text_width"], missing_policy="zero"
    )
    pair_text = load_text_representation(
        inputs.text_index, sorted(candidate_nodes), width=config["pair_text_width"], missing_policy="zero"
    )
    categories = node_categories(inputs.snapshot, sorted(graph_nodes))
    args = (
        paths,
        inputs,
        rows,
        graph_report,
        registration,
        registration_sha,
        graph_text.values,
        pair_text.values,
        categories,
    )
    inner = execute_partitions([part for part in rows.exclusions if len(part) == 2], *args)
    choices = choose_policies(inner, registration)
    selection_file = paths.output / "selection.json"
    selection = {
        "registration_sha256": registration_sha,
        "inner_partition_sha256": {
            key: sha256_file(paths.output / "partitions" / f"{key}.json") for key in sorted(inner)
        },
        "choices": {
            str(fold): {kind: asdict(choice) for kind, choice in by_kind.items()} for fold, by_kind in choices.items()
        },
    }
    if selection_file.exists():
        if not registration_matches(read_json(selection_file), selection):
            raise ValueError("frozen inner choices changed on resume")
    else:
        atomic_write_json(selection_file, selection)
    selected_sha = sha256_file(selection_file)
    print("NESTED_INNER_SELECTION_FROZEN", selected_sha, flush=True)
    outer = execute_partitions([part for part in rows.exclusions if len(part) == 1], *args)
    result: dict[str, list[dict[str, Any]]] = {method: [] for method in METHODS}
    for fold, chosen in sorted(choices.items()):
        evaluation = outer[str(fold)]["evaluations"][str(fold)]
        if evaluation["frozen"] != inputs.controls[fold]:
            raise ValueError(f"outer fold {fold} failed to reproduce the frozen controls")
        for name, values in fold_output(evaluation, chosen).items():
            result[name].extend(values)
    _check_oof(result, FROZEN_SUPPORT)
    atomic_write_json(paths.output / "oof.json", result)
    records = inner | outer
    report = {
        "protocol": PROTOCOL,
        "split_id": inputs.manifest.split_id,
        "registration_sha256": registration_sha,
        "selection_sha256": selected_sha,
        "oof_sha256": sha256_file(paths.output / "oof.json"),
        "partition_sha256": {key: sha256_file(paths.output / "partitions" / f"{key}.json") for key in sorted(records)},
        "test_consulted": False,
        "test_statement_rows_read": sum(value["test_statement_rows_read"] for value in records.values()),
        "control_reproduced": True,
        "scope": registration["scope"],
        "fixed_epochs": inputs.config["epochs"],
        "gnn_checkpoints": sum(len(value["checkpoints"]) for value in records.values()),
        "pair_models": sum(len(value["pair_models"]) for value in records.values()),
        "text": {"graph": graph_text.metadata, "pair": pair_text.metadata, "index_sha256": graph_text.sha256},
        "coverage": {
            view: summarize_coverage(values) for view, values in read_json(paths.graphs / "coverage-rows.json").items()
        },
        "treatment_sensitivity": treatment_sensitivity(result),
        "results": score_report(result, registration),
    }
    atomic_write_json(paths.output / "report.json", report)
    verify(paths.output)
    print("NESTED_CV_OK", sha256_file(paths.output / "report.json"), flush=True)


def verify(output: Path) -> dict[str, Any]:
    registration_path = output / "registration.json"
    registration = read_json(registration_path)
    report = read_json(output / "report.json")
    selection = read_json(output / "selection.json")
    registered_sha = sha256_file(registration_path)
    if (
        registration["protocol"] != PROTOCOL
        or report["protocol"] != PROTOCOL
        or report["registration_sha256"] != registered_sha
        or selection["registration_sha256"] != registered_sha
        or report["split_id"] != registration["split_id"]
        or report["test_consulted"] is not False
        or report["test_statement_rows_read"] != 0
        or report["control_reproduced"] is not True
        or report["selection_sha256"] != sha256_file(output / "selection.json")
        or report["oof_sha256"] != sha256_file(output / "oof.json")
        or set(report["partition_sha256"]) != set(registration["partitions"])
    ):
        raise ValueError("invalid nested report binding")
    for name, digest in registration["implementation_sha256"].items():
        if sha256_file(output / "implementation" / name) != digest:
            raise ValueError(f"archived run implementation checksum differs: {name}")
    artifacts = {}
    for key, digest in report["partition_sha256"].items():
        if sha256_file(output / "partitions" / f"{key}.json") != digest:
            raise ValueError(f"nested partition checksum differs: {key}")
        artifacts[key] = load_partition(output, key, registration, registered_sha)
    inner = {key: value for key, value in artifacts.items() if len(value["excluded"]) == 2}
    if not registration_matches(
        selection["inner_partition_sha256"], {key: report["partition_sha256"][key] for key in inner}
    ):
        raise ValueError("selection references different inner evidence")
    replay = choose_policies(inner, registration)
    if not registration_matches(
        selection["choices"],
        {str(fold): {kind: asdict(c) for kind, c in values.items()} for fold, values in replay.items()},
    ):
        raise ValueError("inner choices do not reproduce")
    rebuilt: dict[str, list[dict[str, Any]]] = {method: [] for method in METHODS}
    for fold, choices in sorted(replay.items()):
        for name, values in fold_output(artifacts[str(fold)]["evaluations"][str(fold)], choices).items():
            rebuilt[name].extend(values)
    _check_oof(rebuilt, registration["frozen_support"])
    if (
        rebuilt != read_json(output / "oof.json")
        or score_report(rebuilt, registration) != report["results"]
        or treatment_sensitivity(rebuilt) != report["treatment_sensitivity"]
    ):
        raise ValueError("outer predictions or statistics do not reproduce")
    if report["gnn_checkpoints"] != 4 * len(artifacts) or report["pair_models"] != 6 * len(artifacts):
        raise ValueError("nested fits are incomplete")
    evidence_path = Path(registration["paths"]["production"]) / "clinical-neural-grid-v2-oof.json"
    if sha256_file(evidence_path) != registration["model"]["inputs_sha256"]["evidence"]:
        raise ValueError("frozen evidence digest differs")
    evidence = read_json(evidence_path)
    baseline = evidence["baseline_fold_results"]["1.0"]
    frozen_rows = sorted(
        (
            row
            for method in ("frequency", "cooccurrence")
            for fold in baseline[method]
            for row in fold["predictions"]
            if (row["kind"] == "treatment") == (method == "cooccurrence")
        ),
        key=row_key,
    )
    if frozen_rows != sorted(rebuilt[BASELINE], key=row_key):
        raise ValueError("out-of-fold frozen controls do not reproduce the registered evidence")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    for name in ("production", "artifacts", "graphs", "output"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.verify is not None:
        report = verify(args.verify.resolve())
        print(
            "NESTED_CV_VERIFIED",
            report["gnn_checkpoints"],
            report["pair_models"],
            sha256_file(args.verify / "report.json"),
        )
        return
    names = ("production", "artifacts", "graphs", "output", "config")
    if any(getattr(args, name) is None for name in names):
        parser.error("run requires --production, --artifacts, --graphs and --output")
    run(RunPaths(*(getattr(args, name).resolve() for name in names)), resume=args.resume)


if __name__ == "__main__":
    main()
