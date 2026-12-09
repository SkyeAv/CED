"""Shared frozen inputs and artifact checks for the unseen-candidate experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from build_clinical_nested_graphs import DEFAULT_CONFIG, load_graph, load_nested_inputs, reference_seeds
from build_clinical_nested_graphs import verify as verify_graphs
from clinical_nested_partition import PartitionInputs, Scores, evaluate_scores
from run_clinical_nested_cv import FROZEN_SUPPORT, KINDS, load_partition, registered_sources
from run_clinical_query_graph import REPO, Inputs, node_categories, read_json, read_yaml, row_key

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.model.clinical_nested import NestedRows, partition_id
from ced.model.clinical_query_model import registration_matches
from ced.model.clinical_representations import load_text_representation

LEGACY_REPORT = "63828d0ad7368ec82ec2d03547103aff57301e905672953482f43f86e90a1527"
BOOTSTRAP = {"iterations": 12000, "seed": 20261210, "confidence": 0.95}
type RawRanks = list[dict[str, Any]]


@dataclass(frozen=True)
class FrozenRun:
    source: Path
    inputs: Inputs
    rows: NestedRows
    parts: dict[str, PartitionInputs]
    registered: dict[str, Any]
    legacy: dict[str, Any]
    records: dict[str, Any]
    oof: dict[str, RawRanks]
    expanded_coverage: RawRanks


def require_digest(path: Path, expected: str) -> None:
    if sha256_file(path) != expected:
        raise ValueError(f"registered checksum differs: {path}")


def load_frozen_run(source: Path, *, with_graph_text: bool) -> FrozenRun:
    require_digest(source / "report.json", LEGACY_REPORT)
    report = read_json(source / "report.json")
    registration_sha = report["registration_sha256"]
    require_digest(source / "registration.json", registration_sha)
    require_digest(source / "oof.json", report["oof_sha256"])
    registered = read_json(source / "registration.json")
    production, artifacts, graphs = (Path(registered["paths"][key]) for key in ("production", "artifacts", "graphs"))
    require_digest(graphs / "coverage.json", registered["graph_report_sha256"])
    graph_report = verify_graphs(graphs)
    inputs, rows = load_nested_inputs(production, artifacts, read_yaml(DEFAULT_CONFIG))
    if (
        report["test_consulted"]
        or report["test_statement_rows_read"]
        or registered["test_consulted"]
        or registered["split_id"] != inputs.manifest.split_id
        or registered["frozen_support"] != FROZEN_SUPPORT
        or registered["group_sizes"] != inputs.group_sizes
        or registered["model"] != inputs.config
    ):
        raise ValueError("legacy run differs from the frozen non-test inputs")
    records = {}
    views = {}
    seeds = {}
    candidate_nodes = {node for values in inputs.candidates.values() for node in values}
    graph_nodes = set(candidate_nodes)
    for excluded in rows.exclusions:
        key = partition_id(excluded)
        require_digest(source / "partitions" / f"{key}.json", report["partition_sha256"][key])
        records[key] = load_partition(source, key, registered, registration_sha)
        if records[key]["reference_groups"] != sorted({row.group_id for row in rows.reference(excluded)}):
            raise ValueError(f"reference groups differ from frozen run: {key}")
        seeds[key] = reference_seeds(inputs, rows, excluded)
        views[key] = {
            name: load_graph(graphs, graph_report, excluded, name, expected_seeds=seeds[key].identifiers)
            for name in ("base", "expanded")
        }
        graph_nodes.update(node for view in views[key].values() for node in view.nodes)
    config = registered["config"]
    pair_text = load_text_representation(
        inputs.text_index, sorted(candidate_nodes), width=config["pair_text_width"], missing_policy="zero"
    ).values
    graph_text = (
        load_text_representation(
            inputs.text_index, sorted(graph_nodes), width=config["gnn_text_width"], missing_policy="zero"
        ).values
        if with_graph_text
        else {}
    )
    categories = node_categories(inputs.snapshot, sorted(graph_nodes)) if with_graph_text else {}
    parts = {}
    for excluded in rows.exclusions:
        key = partition_id(excluded)
        parts[key] = PartitionInputs(
            key,
            excluded,
            rows.reference(excluded),
            {fold: rows.evaluation(fold) for fold in excluded},
            inputs.candidates,
            inputs.group_sizes,
            inputs.methods,
            inputs.config,
            config,
            seeds[key],
            views[key],
            graph_text,
            pair_text,
            categories,
        )
    oof = read_json(source / "oof.json")
    reproduced = [row for fold in registered["outer_folds"] for row in inputs.controls[fold]["predictions"]]
    if oof["frozen"] != sorted(reproduced, key=row_key):
        raise ValueError("legacy OOF frozen ranks do not reproduce")
    return FrozenRun(
        source,
        inputs,
        rows,
        parts,
        registered,
        report,
        records,
        oof,
        read_json(graphs / "coverage-rows.json")["expanded"],
    )


def rank_scores(
    part: PartitionInputs, fold: int, scores: Scores, *, prior: float, only_phenotype: bool = False
) -> RawRanks:
    """Keep catalog filters; unrelated kinds use frequency only for phenotype-only experiments."""
    rows = evaluate_scores(
        replace(part, model=part.model | {"frequency_weight": prior}),
        fold,
        scores,
        neural_kinds=("phenotype",) if only_phenotype else KINDS,
    )["predictions"]
    # Frequency ablations are defined only for the two modeled kinds; do not change untouched controls.
    return [row for row in rows if row["kind"] in KINDS]


def start_report(
    output: Path, frozen: FrozenRun, protocol: str, settings: dict[str, Any], sources: Sequence[Path]
) -> str:
    protected = (frozen.source, *(Path(frozen.registered["paths"][key]) for key in ("artifacts", "graphs")))
    if any(output.is_relative_to(path) for path in protected):
        raise ValueError("unseen reports must not write inside the frozen inputs")
    output.mkdir(parents=True, exist_ok=False)
    implementation = sorted(set(registered_sources()) | set(sources) | {Path(__file__)})
    registration = {
        "protocol": protocol,
        "scope": "exploratory masked-profile grouped CV; frozen models unchanged",
        "split_id": frozen.registered["split_id"],
        "test_consulted": False,
        "source": str(frozen.source),
        "source_report_sha256": LEGACY_REPORT,
        "settings": settings,
        "group_sizes": frozen.inputs.group_sizes,
        "implementation_sha256": {str(path.relative_to(REPO)): sha256_file(path) for path in implementation},
    }
    atomic_write_json(output / "registration.json", registration)
    return sha256_file(output / "registration.json")


def verify_report(output: Path, protocol: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    registration = read_json(output / "registration.json")
    report = read_json(output / "report.json")
    if (
        registration["protocol"] != protocol
        or report["protocol"] != protocol
        or report["registration_sha256"] != sha256_file(output / "registration.json")
        or registration["test_consulted"] is not False
        or report["test_statement_rows_read"] != 0
        or report["scope"] != registration["scope"]
        or registration["source_report_sha256"] != LEGACY_REPORT
    ):
        raise ValueError("unseen run differs from its non-test registration")
    for name, digest in registration["implementation_sha256"].items():
        require_digest(REPO / name, digest)
    require_digest(Path(registration["source"]) / "report.json", LEGACY_REPORT)
    require_digest(output / "ranks.json", report["ranks_sha256"])
    return registration, report, read_json(output / "ranks.json")


def same_report(saved: Mapping[str, Any], computed: Mapping[str, Any]) -> None:
    if not registration_matches(saved, computed):
        raise ValueError("unseen evidence does not reproduce")
