"""Build or verify preregistered graph views for nested non-test clinical CV."""

from __future__ import annotations

import argparse
import hashlib
import re
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

from run_clinical_query_graph import AMALGAM_SOURCE, REPO, Inputs, coverage_rows, load_inputs, read_json, read_yaml

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.kg.records import canonical_json
from ced.model.clinical_nested import NestedRows, partition_id
from ced.model.clinical_profile import TARGET_KINDS, TargetKind
from ced.model.clinical_query_graph import (
    FOCUS_BLOCKED_PREDICATES,
    FOCUS_BLOCKED_PREFIXES,
    BackgroundSeeds,
    TargetedGraph,
    build_targeted_graphs,
    fold_seeds,
)

VIEWS = ("base", "expanded")
DEFAULT_CONFIG = REPO / "src/ced/config/clinical-nested-evidence-v1.yaml"
QUERY_GRAPH_CONFIG = REPO / "src/ced/config/clinical-query-graph-v1.yaml"
GRAPH_PROTOCOL = "clinical_nested_graph_v1"


def load_nested_inputs(production: Path, artifacts: Path, config: dict[str, Any]) -> tuple[Inputs, NestedRows]:
    if config["schema_version"] != 1 or sha256_file(QUERY_GRAPH_CONFIG) != config["query_graph_config_sha256"]:
        raise ValueError("nested inputs require the pinned frozen query registration")
    catalog_path = production / "clinical-query-catalog-v1.json"
    if sha256_file(catalog_path) != config["candidate_catalog_sha256"]:
        raise ValueError("frozen candidate catalog checksum differs")
    catalog = read_json(catalog_path)
    if set(catalog) != set(TARGET_KINDS):
        raise ValueError("frozen candidate catalog kinds differ")
    candidates: dict[TargetKind, tuple[str, ...]] = {kind: tuple(catalog[kind]) for kind in TARGET_KINDS}
    if any(not values or values != tuple(sorted(set(values))) for values in candidates.values()):
        raise ValueError("frozen candidate catalog must be nonempty, sorted and unique per kind")
    inputs = load_inputs(production, artifacts, read_yaml(QUERY_GRAPH_CONFIG), frozen_candidates=candidates)
    expected = {entry.group: (entry.split, entry.fold) for entry in inputs.manifest.groups if entry.split != "test"}
    if {row.group_id: (row.split, row.fold) for row in inputs.rows} != expected:
        raise ValueError("nested groups do not match the frozen non-test registry")
    return inputs, NestedRows.from_rows(inputs.rows, inputs.manifest.cv_folds)


def reference_seeds(inputs: Inputs, rows: NestedRows, excluded: tuple[int, ...]) -> BackgroundSeeds:
    return fold_seeds(
        rows.reference(excluded),
        set(inputs.candidates["phenotype"]) | set(inputs.candidates["mutation"]),
        inputs.candidates["treatment"],
        inputs.config["denied_endpoints"],
    )


def load_graph(
    root: Path,
    summary: Mapping[str, Any],
    excluded: tuple[int, ...],
    view: str,
    *,
    expected_seeds: tuple[str, ...] | None = None,
) -> TargetedGraph:
    key = partition_id(excluded)
    record = summary["partitions"][key]["views"][view]
    path = root / f"{key}-{view}.json"
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"nested graph artifact checksum differs: {path.name}")
    graph = TargetedGraph.read(
        path, expected_seeds=tuple(record["seeds"]) if expected_seeds is None else expected_seeds
    )
    if graph.digest != record["graph_sha256"] or len(graph.triples) != record["directed_source_triples"]:
        raise ValueError(f"nested graph record differs: {path.name}")
    return graph


def verify(root: Path) -> dict[str, Any]:
    report = read_json(root / "coverage.json")
    registration = read_json(root / "registration.json")
    if (
        report["protocol"] != GRAPH_PROTOCOL
        or registration["protocol"] != GRAPH_PROTOCOL
        or report["registration_sha256"] != sha256_file(root / "registration.json")
        or report["coverage_rows_sha256"] != sha256_file(root / "coverage-rows.json")
        or report["split_id"] != registration["split_id"]
        or report["test_consulted"] is not False
        or registration["test_consulted"] is not False
        or report["test_statement_rows_read"] != 0
        or report["candidate_catalog_sha256"] != registration["config"]["candidate_catalog_sha256"]
        or set(report["partitions"]) != set(registration["partitions"])
    ):
        raise ValueError("nested graph report, registration or coverage rows differ")
    fanout = registration["config"]["candidate_fanout"]
    fold_count = registration["cv_folds"]
    expected = {
        partition_id(excluded): list(excluded) for size in (1, 2) for excluded in combinations(range(fold_count), size)
    }
    if fold_count < 3 or expected != registration["partitions"]:
        raise ValueError("nested graph registration must contain all outer and inner reference sets")
    blocked_prefix = re.compile(FOCUS_BLOCKED_PREFIXES)
    for key, excluded in expected.items():
        record = report["partitions"][key]
        if record["excluded"] != excluded or record["reference_groups"] != registration["reference_groups"][key]:
            raise ValueError("nested reference partition differs from registration")
        base, expanded = (load_graph(root, report, tuple(excluded), view) for view in VIEWS)
        additions = set(expanded.triples) - set(base.triples)
        if (
            base.seeds != expanded.seeds
            or not set(base.triples) <= set(expanded.triples)
            or len(additions) != expanded.stats["candidate_leaf_additions"]
            or len(additions) > fanout * sum(report["candidate_counts"][kind] for kind in ("phenotype", "mutation"))
            or any(edge[3] != "amalgam" for edge in additions)
            or any(
                p in FOCUS_BLOCKED_PREDICATES or blocked_prefix.match(s) or blocked_prefix.match(o)
                for s, p, o, _ in expanded.triples
            )
        ):
            raise ValueError(f"invalid matched graph views for {key}")
    return report


def build(production: Path, artifacts: Path, amalgam: Path, output: Path, config_path: Path) -> None:
    config = read_yaml(config_path)
    inputs, rows = load_nested_inputs(production, artifacts, config)
    c = inputs.config
    partitions = rows.exclusions
    seeds = {index: reference_seeds(inputs, rows, excluded) for index, excluded in enumerate(partitions)}
    groups = {
        partition_id(excluded): sorted({row.group_id for row in rows.reference(excluded)}) for excluded in partitions
    }
    records: dict[str, Any] = {}
    implementation = (
        Path(__file__),
        REPO / "scripts/run_clinical_query_graph.py",
        AMALGAM_SOURCE,
        REPO / c["curated_exon_table"],
        *(
            REPO / "src/ced/model" / name
            for name in (
                "clinical_nested.py",
                "clinical_query_graph.py",
                "clinical_profile.py",
                "clinical_split.py",
                "clinical_background.py",
                "clinical_candidate_graph.py",
                "clinical_census.py",
                "clinical_baselines.py",
                "topology.py",
            )
        ),
    )
    registration = {
        "protocol": GRAPH_PROTOCOL,
        "split_id": inputs.manifest.split_id,
        "dataset_id": inputs.manifest.dataset_id,
        "snapshot_id": inputs.manifest.snapshot_id,
        "config": config,
        "config_sha256": sha256_file(config_path),
        "reference_config_sha256": sha256_file(QUERY_GRAPH_CONFIG),
        "cv_folds": inputs.manifest.cv_folds,
        "partitions": {partition_id(excluded): excluded for excluded in partitions},
        "reference_groups": groups,
        "amalgam_manifest_sha256": c["amalgam_manifest_sha256"],
        "implementation_sha256": {str(path.resolve().relative_to(REPO)): sha256_file(path) for path in implementation},
        "test_consulted": False,
    }
    output.mkdir(parents=True)
    registration_path = output / "registration.json"
    atomic_write_json(registration_path, registration)
    views = build_targeted_graphs(
        inputs.snapshot / "statements/*.parquet",
        inputs.dataset / "topology.parquet",
        inputs.exclusion,
        seeds,
        amalgam_root=amalgam,
        amalgam_manifest_sha256=c["amalgam_manifest_sha256"],
        amalgam_relations=config["amalgam_relations"],
        predicate_overrides=read_yaml(AMALGAM_SOURCE)["mapping"]["predicate_overrides"],
        denied_sources=c["denied_sources"],
        denied_endpoints=c["denied_endpoints"],
        denied_resources=c["denied_resources"],
        snapshot_predicates=config["snapshot_predicates"],
        snapshot_nodes=inputs.snapshot / "nodes/*.parquet",
        treatment_ids=inputs.candidates["treatment"],
        mutation_ids=inputs.candidates["mutation"],
        curated_exon_table=c["curated_exon_table"],
        max_intermediate_degree=c["max_intermediate_degree"],
        max_triples=c["max_triples"],
        memory_limit=c["memory_limit"],
        focus_fanout=config["candidate_fanout"],
    )
    evidence: dict[str, list[dict[str, Any]]] = {view: [] for view in VIEWS}
    for index, excluded in enumerate(partitions):
        key = partition_id(excluded)
        record = {
            "excluded": excluded,
            "reference_groups": groups[key],
            "reference_rows": len(rows.reference(excluded)),
            "views": {},
        }
        records[key] = record
        for view, graph in zip(VIEWS, views[index], strict=True):
            path = output / f"{key}-{view}.json"
            graph.write(path)
            degree = graph.degrees
            record["views"][view] = {
                "seeds": seeds[index].identifiers,
                "sha256": sha256_file(path),
                "graph_sha256": graph.digest,
                "covered_candidates": {
                    kind: sum(bool(degree[node]) for node in inputs.candidates[kind])
                    for kind in ("phenotype", "mutation")
                },
                **graph.stats,
            }
            if len(excluded) == 1:
                fold = excluded[0]
                evidence[view].extend(coverage_rows(graph, inputs.controls[fold]["predictions"], rows.evaluation(fold)))
        print("NESTED_GRAPH", key, *(len(graph.triples) for graph in views[index]), flush=True)
    rows_path = output / "coverage-rows.json"
    atomic_write_json(rows_path, evidence)
    atomic_write_json(
        output / "coverage.json",
        {
            "protocol": GRAPH_PROTOCOL,
            "registration_sha256": sha256_file(registration_path),
            "split_id": inputs.manifest.split_id,
            "test_consulted": False,
            "test_statement_rows_read": sum(row.split == "test" for row in inputs.rows),
            "background_exclusion_scope": "whole-cohort opaque IDs and forbidden triples used only for denial",
            "candidate_counts": {kind: len(values) for kind, values in inputs.candidates.items()},
            "candidate_catalog_sha256": hashlib.sha256(canonical_json(inputs.candidates).encode()).hexdigest(),
            "partitions": records,
            "coverage_rows_sha256": sha256_file(rows_path),
        },
    )
    verify(output)
    print("NESTED_GRAPH_OK", sha256_file(output / "coverage.json"), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    for name in ("production", "artifacts", "amalgam", "output"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args()
    if args.verify is not None:
        report = verify(args.verify)
        print("NESTED_GRAPH_VERIFIED", len(report["partitions"]), sha256_file(args.verify / "coverage.json"))
    else:
        if any(getattr(args, key) is None for key in ("production", "artifacts", "amalgam", "output")):
            parser.error("build requires --production, --artifacts, --amalgam and --output")
        build(args.production, args.artifacts, args.amalgam, args.output, args.config)


if __name__ == "__main__":
    main()
