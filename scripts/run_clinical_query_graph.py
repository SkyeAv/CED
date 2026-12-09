"""Audit and evaluate one compact, offline clinical query graph on frozen non-test CV folds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.loader import read_yaml
from ced.config.models import duckdb_threads
from ced.kg.records import canonical_json
from ced.model.clinical_background import ClinicalExclusion
from ced.model.clinical_baselines import clinical_group_sizes
from ced.model.clinical_candidate_graph import CandidateGraph
from ced.model.clinical_profile import (
    TARGET_KINDS,
    ClinicalStatement,
    ProfileTarget,
    TargetKind,
    evaluate_masked_profiles,
    load_candidate_objects,
    load_frozen_clinical_statements,
    reference_rows,
)
from ced.model.clinical_query_graph import (
    BackgroundSeeds,
    TargetedGraph,
    adjacency,
    build_statement_events,
    build_targeted_graphs,
    fold_seeds,
    two_hop,
)
from ced.model.clinical_split import ClinicalSplitManifest, load_frozen_manifest

REPO = Path(__file__).resolve().parents[1]
AMALGAM_SOURCE = REPO / "src/ced/config/sources/amalgam.yaml"
KINDS: tuple[TargetKind, ...] = ("phenotype", "mutation")
INPUTS = {
    "selection": "clinical-selection-v2.json",
    "evidence": "clinical-neural-grid-v2-oof.json",
    "manifest": "clinical-split-v2-manifest.json",
    "sentinel": "clinical-split-v2-start-sentinel.json",
    "exclusion": "us016-clinical-exclusion.json",
    "text": "us017-candidate-text-sapbert/index.json",
    "previous_graph": "clinical-candidate-graph-v2.json",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def row_key(row: Mapping[str, Any]) -> tuple[int, str, str, str]:
    return row["fold"], row["group_id"], row["kind"], row["object"]


@dataclass(frozen=True)
class Inputs:
    config: dict[str, Any]
    manifest: ClinicalSplitManifest
    dataset: Path
    snapshot: Path
    exclusion: ClinicalExclusion
    text_index: Path
    rows: list[ClinicalStatement]
    candidates: dict[TargetKind, tuple[str, ...]]
    methods: dict[TargetKind, str]
    group_sizes: dict[str, int]
    controls: dict[int, dict[str, Any]]
    previous_graph: CandidateGraph

    def options(self, fold: int) -> dict[str, Any]:
        return {
            "split": "cv",
            "fold": fold,
            "train_splits": ("train", "train_only", "cv"),
            "group_sizes": self.group_sizes,
            "frequency_weight": float(self.config["frequency_weight"]),
        }

    def seeds(self, fold: int) -> BackgroundSeeds:
        return fold_seeds(
            reference_rows(self.rows, train_split=None, fold=fold),
            {value for kind in KINDS for value in self.candidates[kind]},
            self.candidates["treatment"],
            self.config["denied_endpoints"],
        )


def load_inputs(
    production: Path,
    artifacts: Path,
    config: dict[str, Any],
    *,
    frozen_candidates: dict[TargetKind, tuple[str, ...]] | None = None,
) -> Inputs:
    paths = {key: production / name for key, name in INPUTS.items()}
    if config["schema_version"] != 1 or set(config["inputs_sha256"]) != set(paths):
        raise ValueError("invalid query-graph input registration")
    for key, path in paths.items():
        if sha256_file(path) != config["inputs_sha256"][key]:
            raise ValueError(f"registered {key} checksum differs")
    selection, evidence, text = (read_json(paths[key]) for key in ("selection", "evidence", "text"))
    manifest = load_frozen_manifest(paths["manifest"])
    if (
        any(doc.get("test_consulted") is not False for doc in (selection, evidence, text))
        or selection["test_statement_rows_read"] != 0
        or text["test_statement_rows_read"] != 0
        or any(doc["split_id"] != manifest.split_id for doc in (selection, evidence))
        or text["snapshot_manifest_sha256"] != manifest.snapshot_manifest_sha256
        or selection["oof_evidence_sha256"] != config["inputs_sha256"]["evidence"]
    ):
        raise ValueError("query-graph inputs are not bound to frozen non-test CV")
    methods: dict[TargetKind, str] = {kind: str(selection["selection"][kind]["method"]) for kind in TARGET_KINDS}
    if methods != dict.fromkeys(TARGET_KINDS, "frequency") | {"treatment": "cooccurrence"}:
        raise ValueError("query-graph controls must match the frozen methods")
    dataset, snapshot = artifacts / "datasets" / manifest.dataset_id, artifacts / "snapshots" / manifest.snapshot_id
    rows = load_frozen_clinical_statements(
        dataset,
        snapshot,
        artifacts / "derived/clinical-groups" / manifest.dataset_id,
        paths["manifest"],
        paths["sentinel"],
        splits=("cv", "train_only"),
    )
    if len(rows) != selection["non_test_statement_rows"] or any(row.split not in {"cv", "train_only"} for row in rows):
        raise ValueError("non-test clinical inputs differ from frozen selection")
    # New experiments pass the checksum-bound existing catalog rather than querying candidate IDs again.
    candidates = frozen_candidates
    if candidates is None:
        candidates = load_candidate_objects(
            snapshot,
            expected_snapshot_id=manifest.snapshot_id,
            expected_manifest_sha256=manifest.snapshot_manifest_sha256,
        )
    controls = {}
    groups = clinical_group_sizes(rows)
    baseline = evidence["baseline_fold_results"]["1.0"]
    for fold in range(manifest.cv_folds):
        control = evaluate_masked_profiles(
            rows,
            candidates,
            split="cv",
            fold=fold,
            model_by_kind=methods,
            group_sizes=groups,
            frequency_weight=float(config["frequency_weight"]),
            train_splits=("train", "train_only", "cv"),
        )
        for kind, method in methods.items():
            frozen = baseline[method][fold]
            if (
                frozen["fold"] != fold
                or control["metrics"].get(kind) != frozen["metrics"].get(kind)
                or [row for row in control["predictions"] if row["kind"] == kind]
                != [row for row in frozen["predictions"] if row["kind"] == kind]
            ):
                raise ValueError(f"frozen control predictions differ for {kind}/fold {fold}")
        controls[fold] = control
    previous = CandidateGraph.read(
        paths["previous_graph"], expected_identifiers=sorted({v for vs in candidates.values() for v in vs})
    )
    return Inputs(
        config,
        manifest,
        dataset,
        snapshot,
        ClinicalExclusion.read(paths["exclusion"], dataset),
        paths["text"],
        rows,
        candidates,
        methods,
        groups,
        controls,
        previous,
    )


def coverage_rows(
    graph: TargetedGraph,
    control: Sequence[Mapping[str, Any]],
    queries: Sequence[ClinicalStatement],
) -> list[dict[str, Any]]:
    neighbors = adjacency(graph.triples)
    reach = {row["object"]: two_hop(neighbors, row["object"]) for row in control if row["kind"] in KINDS}
    evidence = []
    for row in control:
        if row["kind"] not in KINDS:
            continue
        target = ProfileTarget(row["group_id"], "cv", row["kind"], row["object"], tuple(row["predicates"]), row["fold"])
        events = build_statement_events(queries, target)
        query_nodes = {node for event in events for node in event.endpoints}
        evidence.append(
            {
                "fold": target.fold,
                "group_id": target.group_id,
                "kind": target.kind,
                "object": target.object,
                "seen_in_reference": row["seen_in_reference"],
                "candidate_has_edges": bool(neighbors.get(target.object)),
                "two_hop_query_connection": bool(reach[target.object] & query_nodes),
                "query_events": len(events),
                "query_endpoints_with_edges": sum(bool(neighbors.get(node)) for node in query_nodes),
                "treatment_events": sum(event.is_treatment for event in events),
                "observed_zero_events": sum(event.absence for event in events),
                "fraction_events": sum(math.isfinite(event.numeric[3]) for event in events),
            }
        )
    return evidence


def summarize_coverage(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        kind: {
            stratum: {
                "targets": len(subset),
                "groups": len({row["group_id"] for row in subset}),
                "candidate_has_edges": sum(row["candidate_has_edges"] for row in subset),
                "two_hop_query_connection": sum(row["two_hop_query_connection"] for row in subset),
                "nonempty_queries": sum(bool(row["query_events"]) for row in subset),
                "queries_with_treatment": sum(bool(row["treatment_events"]) for row in subset),
                "queries_with_observed_zero": sum(bool(row["observed_zero_events"]) for row in subset),
                "queries_with_fraction": sum(bool(row["fraction_events"]) for row in subset),
            }
            for stratum, subset in (
                ("all", [row for row in rows if row["kind"] == kind]),
                ("unseen", [row for row in rows if row["kind"] == kind and not row["seen_in_reference"]]),
            )
        }
        for kind in KINDS
    }


def audit(inputs: Inputs, root: Path, amalgam: Path, registration_sha256: str) -> dict[str, Any]:
    c = inputs.config
    seeds = {fold: inputs.seeds(fold) for fold in inputs.controls}
    graphs = build_targeted_graphs(
        inputs.snapshot / "statements/*.parquet",
        inputs.dataset / "topology.parquet",
        inputs.exclusion,
        seeds,
        amalgam_root=amalgam,
        amalgam_manifest_sha256=c["amalgam_manifest_sha256"],
        amalgam_relations=c["amalgam_relations"],
        predicate_overrides=read_yaml(AMALGAM_SOURCE)["mapping"]["predicate_overrides"],
        denied_sources=c["denied_sources"],
        denied_endpoints=c["denied_endpoints"],
        denied_resources=c["denied_resources"],
        snapshot_predicates=c["snapshot_predicates"],
        snapshot_nodes=inputs.snapshot / "nodes/*.parquet",
        treatment_ids=inputs.candidates["treatment"],
        mutation_ids=inputs.candidates["mutation"],
        curated_exon_table=c["curated_exon_table"],
        max_intermediate_degree=c["max_intermediate_degree"],
        max_triples=c["max_triples"],
        memory_limit=c["memory_limit"],
    )
    audits: dict[str, list[dict[str, Any]]] = {"amalgam": [], "augmented": []}
    fold_info = {}
    for fold, views in graphs.items():
        query = [row for row in inputs.rows if row.split == "cv" and row.fold == fold]
        fold_info[str(fold)] = {}
        for name, graph in zip(audits, views, strict=True):
            path = root / f"fold-{fold}-{name}.json"
            graph.write(path)
            if TargetedGraph.read(path, expected_seeds=seeds[fold].identifiers) != graph:
                raise ValueError("targeted graph failed round-trip")
            audits[name].extend(coverage_rows(graph, inputs.controls[fold]["predictions"], query))
            degree = graph.degrees
            fold_info[str(fold)][name] = {
                "file": path.name,
                "sha256": sha256_file(path),
                "graph_sha256": graph.digest,
                "nodes": len(graph.nodes),
                "covered_candidates": {
                    kind: sum(bool(degree[node]) for node in inputs.candidates[kind]) for kind in KINDS
                },
                **graph.stats,
            }
        print("QUERY_GRAPH_AUDITED_FOLD", fold, [len(view.triples) for view in views], flush=True)
    gains, losses = {}, {}
    for kind in KINDS:
        pairs = [
            (a, b)
            for a, b in zip(audits["amalgam"], audits["augmented"], strict=True)
            if a["kind"] == kind and not a["seen_in_reference"]
        ]
        for a, b in pairs:
            if row_key(a) != row_key(b):
                raise ValueError("unpaired coverage evidence")
        new = [b for a, b in pairs if not a["two_hop_query_connection"] and b["two_hop_query_connection"]]
        gains[kind] = {"targets": len(new), "groups": len({row["group_id"] for row in new})}
        losses[kind] = sum(a["two_hop_query_connection"] and not b["two_hop_query_connection"] for a, b in pairs)
    use_augmented = any(
        gain["targets"] >= c["min_new_unseen_links"] and gain["groups"] >= c["min_new_unseen_groups"]
        for gain in gains.values()
    )
    chosen = "augmented" if use_augmented else "amalgam"
    rows_path = root / "coverage-rows.json"
    atomic_write_json(rows_path, audits)
    report = {
        "protocol": "clinical_query_graph_coverage_v1",
        "registration_sha256": registration_sha256,
        "split_id": inputs.manifest.split_id,
        "test_consulted": False,
        "test_statement_rows_loaded_for_scoring": 0,
        "background_exclusion_scope": "whole-cohort opaque IDs and forbidden triples used only for denial",
        "chosen_background": chosen,
        "targeted_expansion": use_augmented,
        "new_unseen_query_connections": gains,
        "lost_unseen_query_connections": losses,
        "folds": fold_info,
        "coverage_rows_sha256": sha256_file(rows_path),
        "coverage": {name: summarize_coverage(rows) for name, rows in audits.items()},
        "candidate_counts": {kind: len(values) for kind, values in inputs.candidates.items()},
        "us021_candidate_coverage": {
            kind: sum(bool(inputs.previous_graph.features[node]) for node in inputs.candidates[kind]) for kind in KINDS
        },
    }
    atomic_write_json(root / "coverage.json", report)
    print("QUERY_GRAPH_COVERAGE_OK", chosen, gains, sha256_file(root / "coverage.json"), flush=True)
    return report


def node_categories(snapshot: Path, nodes: Sequence[str]) -> dict[str, tuple[str, ...]]:
    with duckdb.connect(config={"threads": str(duckdb_threads())}) as db:
        rows = db.execute(
            "SELECT id,categories FROM read_parquet(?) SEMI JOIN (SELECT unnest(?) id) USING(id)",
            [str(snapshot / "nodes/*.parquet"), list(nodes)],
        ).fetchall()
    return {identifier: tuple(categories or ()) for identifier, categories in rows}


def registration(inputs: Inputs, config_path: Path) -> dict[str, Any]:
    files = [Path(__file__), AMALGAM_SOURCE, REPO / inputs.config["curated_exon_table"]]
    files.extend(
        REPO / "src/ced/model" / name
        for name in (
            "clinical_query_graph.py",
            "clinical_candidate_graph.py",
            "clinical_profile.py",
            "clinical_baselines.py",
            "clinical_census.py",
            "clinical_background.py",
            "clinical_split.py",
            "clinical_representations.py",
            "topology.py",
        )
    )
    return {
        "protocol": "clinical_query_graph_registration_v1",
        "config": inputs.config,
        "config_sha256": sha256_file(config_path),
        "split_id": inputs.manifest.split_id,
        "snapshot_id": inputs.manifest.snapshot_id,
        "dataset_id": inputs.manifest.dataset_id,
        "candidate_catalog_sha256": hashlib.sha256(canonical_json(inputs.candidates).encode()).hexdigest(),
        "implementation_sha256": {str(path.resolve().relative_to(REPO)): sha256_file(path) for path in files},
        "test_consulted": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--amalgam", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=REPO / "src/ced/config/clinical-query-graph-v1.yaml")
    args = parser.parse_args()
    inputs = load_inputs(args.production, args.artifacts, read_yaml(args.config))
    args.output.mkdir(parents=True)
    path = args.output / "registration.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(
            registration(inputs, args.config) | {"registered_at": datetime.now(UTC).isoformat()},
            stream,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    audit(inputs, args.output, args.amalgam, sha256_file(path))


if __name__ == "__main__":
    main()
