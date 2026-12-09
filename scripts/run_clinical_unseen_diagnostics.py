"""Replay frozen clinical CV and isolate popularity, query dependence and late fitting."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import torch
from clinical_nested_partition import PartitionInputs, Scores, average_scores
from clinical_unseen_run import (
    BOOTSTRAP,
    FROZEN_SUPPORT,
    FrozenRun,
    RawRanks,
    load_frozen_run,
    rank_scores,
    require_digest,
    same_report,
    start_report,
    verify_report,
)
from run_clinical_nested_cv import predictions
from run_clinical_query_graph import read_json, row_key
from run_clinical_query_model import _tensor_digest

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.models import duckdb_threads
from ced.model.clinical_nested_selection import KINDS, Prediction
from ced.model.clinical_pair_ranker import FittedPairRanker, PairRanker
from ced.model.clinical_profile import ClinicalStatement, build_targets
from ced.model.clinical_query_graph import EventNormalizer, build_statement_events
from ced.model.clinical_query_model import (
    GraphInput,
    QueryBatch,
    QueryScorer,
    build_graph_input,
    build_query_batch,
    candidate_scores,
    train_query_scorer,
)
from ced.model.clinical_unseen import allele_notation, profile_donors, rank_comparison

PROTOCOL = "clinical_unseen_diagnostics_v1"
ARMS = ("graph", "pair", "combined")
VARIANTS = ("full", "no_prior", "shuffled", "shuffled_no_prior")
EPOCHS = (25, 100, 300)
SETTINGS = {"shuffle_seed": 20261210, "epochs": EPOCHS, "residual_weight": 1.0, "bootstrap": BOOTSTRAP}


def _batches(
    part: PartitionInputs,
    rows: Sequence[ClinicalStatement],
    graph: GraphInput,
    normalizer: EventNormalizer,
    donors: Mapping[str, str] | None = None,
) -> list[QueryBatch]:
    targets = build_targets(rows)
    return [
        build_query_batch(rows, selected, part.candidates[kind], graph, normalizer, context_groups=donors)
        for kind in KINDS
        if (selected := [target for target in targets if target.kind == kind])
    ]


def _setup(part: PartitionInputs) -> tuple[GraphInput, EventNormalizer, list[QueryBatch]]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    candidates = tuple(sorted({node for kind in KINDS for node in part.candidates[kind]}))
    context = tuple(sorted(set(part.seed_nodes.context) | set(part.seed_nodes.treatments)))
    graph = build_graph_input(part.views["expanded"], part.graph_text, part.categories, candidates, context)
    normalizer = EventNormalizer.fit(
        [
            event
            for target in build_targets(part.reference)
            if target.kind in KINDS
            for event in build_statement_events(part.reference, target)
        ]
    )
    return graph, normalizer, _batches(part, part.reference, graph, normalizer)


def _model(part: PartitionInputs, graph: GraphInput, seed: int) -> QueryScorer:
    c = part.model
    torch.manual_seed(seed)
    return QueryScorer(
        graph.features.shape[1],
        hidden=c["hidden_width"],
        layers=2,
        dropout=c["dropout"],
        relation_bases=c["relation_bases"],
    )


def _forward(model: QueryScorer, graph: GraphInput, batches: Sequence[QueryBatch]) -> Scores:
    result: Scores = {}
    model.eval()
    with torch.inference_mode():
        for batch in batches:
            result.update(candidate_scores(model(graph, batch), batch))
    return result


def _load_state(model: QueryScorer, path: Path, signature: str, epoch: int) -> None:
    saved = torch.load(path, weights_only=True)
    if (
        saved["protocol"] != "clinical_query_scorer_checkpoint_v1"
        or saved["signature"] != signature
        or saved["state"]["epoch"] != epoch
    ):
        raise ValueError(f"unexpected frozen scorer state: {path}")
    model.load_state_dict(saved["model"])


def _checkpoints(part: PartitionInputs, record: Mapping[str, Any], training_sha: str) -> list[dict[str, Any]]:
    checkpoints = [row for row in record["checkpoints"] if row["view"] == "expanded"]
    if {r["seed"] for r in checkpoints} != set(part.model["seeds"]) or any(
        r["training_tensor_sha256"] != training_sha or r["epochs"] != EPOCHS[-1] for r in checkpoints
    ):
        raise ValueError(f"training tensors do not match US-026: {part.key}")
    return checkpoints


def _pair_scores(
    part: PartitionInputs, rows: Sequence[ClinicalStatement], record: Mapping[str, Any], donors: Mapping[str, str]
) -> dict[tuple[str, bool], Scores]:
    result: dict[tuple[str, bool], Scores] = defaultdict(dict)
    for entry in record["pair_models"]:
        name = entry["arm"]
        if name not in {"pair", "expanded_pair"}:
            continue
        kind = entry["kind"]
        ranker = PairRanker(
            part.reference,
            kind,
            part.candidates[kind],
            part.pair_text,
            part.views["base" if name == "pair" else "expanded"],
            denied_endpoints=part.model["denied_endpoints"],
        )
        fit = FittedPairRanker(
            kind,
            part.candidates[kind],
            np.asarray(entry["coefficients"]),
            np.asarray(entry["scale"]),
            entry["loss"],
            entry["iterations"],
        )
        for shuffled in (False, True):
            design = ranker.examples(rows, context_groups=donors if shuffled else None)
            if tuple(entry["features"]) != design.feature_names:
                raise ValueError("recorded pair feature layout differs")
            result[name, shuffled].update(fit.score(design))
    return result


def outer_replay(part: PartitionInputs, record: dict[str, Any], source: Path) -> dict[str, Any]:
    (fold,) = part.excluded
    rows = part.evaluation[fold]
    donors = profile_donors(rows, seed=int(SETTINGS["shuffle_seed"]) + fold)
    graph, normalizer, train = _setup(part)
    batches = {
        shuffled: _batches(part, rows, graph, normalizer, donors if shuffled else None) for shuffled in (False, True)
    }
    ensemble: dict[bool, list[Scores]] = defaultdict(list)
    for entry in _checkpoints(part, record, _tensor_digest(graph, train)):
        model = _model(part, graph, entry["seed"])
        _load_state(model, source / entry["checkpoint"], entry["signature"], EPOCHS[-1])
        for shuffled in batches:
            ensemble[shuffled].append(_forward(model, graph, batches[shuffled]))
    pair = _pair_scores(part, rows, record, donors)
    expected = record["evaluations"][str(fold)]
    variants = {"frozen": expected["frozen"]["predictions"]}
    for shuffled, scores in ensemble.items():
        full_graph = average_scores(scores)
        arms = {
            "graph": full_graph,
            "pair": pair["pair", shuffled],
            "expanded_pair": pair["expanded_pair", shuffled],
            "combined": average_scores((full_graph, pair["expanded_pair", shuffled])),
        }
        for name, logits in arms.items():
            for prior in (1.0, 0.0):
                mode = VARIANTS[2 * int(shuffled) + int(prior == 0)]
                ranks = rank_scores(part, fold, logits, prior=prior)
                original = [row for row in expected["arms"][name]["1.0"] if row["kind"] in KINDS]
                if mode == "full" and ranks != original:
                    raise ValueError(f"US-026 rank replay differs: {part.key}/{name}")
                if name in ARMS:
                    variants[f"{name}_{mode}"] = ranks
    print("UNSEEN_OUTER_REPLAY_OK", fold, len(variants["frozen"]), flush=True)
    return {"ranks": variants, "donors": donors}


def inner_curve(part: PartitionInputs, record: dict[str, Any], source: Path, output: Path) -> dict[str, Any]:
    graph, normalizer, train = _setup(part)
    batches = {fold: _batches(part, rows, graph, normalizer) for fold, rows in part.evaluation.items()}
    expected = record["evaluations"]
    ensembles: dict[tuple[int, int], list[Scores]] = defaultdict(list)
    evidence = []
    for entry in _checkpoints(part, record, _tensor_digest(graph, train)):
        seed, signature = entry["seed"], entry["signature"]
        model = _model(part, graph, seed)
        original = source / entry["checkpoint"]
        history = read_json(original.with_name("history.json"))["losses"]
        prefix = output / "prefixes" / part.key / f"{seed}"
        c = part.model
        for position, epoch in enumerate(EPOCHS):
            if epoch == EPOCHS[-1]:
                _load_state(model, original, signature, epoch)
            else:
                fit = train_query_scorer(
                    model,
                    graph,
                    train,
                    path=prefix,
                    epochs=c["epochs"],
                    seed=seed,
                    learning_rate=c["learning_rate"],
                    weight_decay=c["weight_decay"],
                    treatment_dropout=c["treatment_dropout"],
                    signature=signature,
                    stop_after=epoch,
                    resume=position > 0,
                )
                if list(fit.losses) != history[:epoch]:
                    raise ValueError(f"US-026 training-loss prefix differs: {part.key}/{seed}/{epoch}")
                archive = prefix / f"epoch-{epoch}.pt"
                archive.hardlink_to(prefix / "model.pt")
                archive_history = archive.with_name(f"epoch-{epoch}-history.json")
                archive_history.hardlink_to(prefix / "history.json")
                evidence.append(
                    {
                        "seed": seed,
                        "epoch": epoch,
                        "loss": history[epoch - 1],
                        "signature": signature,
                        "prefix": str(archive.relative_to(output)),
                        "sha256": sha256_file(archive),
                        "history": str(archive_history.relative_to(output)),
                        "history_sha256": sha256_file(archive_history),
                    }
                )
            if epoch == EPOCHS[-1]:
                evidence.append({"seed": seed, "epoch": epoch, "loss": history[epoch - 1]})
            for fold, heldout in batches.items():
                ensembles[epoch, fold].append(_forward(model, graph, heldout))
    evaluations = {}
    for fold in batches:
        ranks: dict[str, RawRanks] = {"frozen": expected[str(fold)]["frozen"]["predictions"]}
        for epoch in EPOCHS:
            scores = average_scores(ensembles[epoch, fold])
            for prior in (1.0, 0.0):
                current = rank_scores(part, fold, scores, prior=prior)
                original = [row for row in expected[str(fold)]["arms"]["graph"]["1.0"] if row["kind"] in KINDS]
                if epoch == EPOCHS[-1] and prior == 1.0 and current != original:
                    raise ValueError(f"US-026 inner rank replay differs: {part.key}/{fold}")
                ranks[f"e{epoch}_prior{prior:g}"] = current
        evaluations[str(fold)] = ranks
    print("UNSEEN_INNER_CURVE_OK", part.key, flush=True)
    return {"evaluations": evaluations, "training": evidence}


def mutation_descriptors(frozen: FrozenRun) -> dict[str, Any]:
    candidates = frozen.inputs.candidates["mutation"]
    with duckdb.connect(config={"threads": str(duckdb_threads())}) as db:
        rows = db.execute(
            "SELECT id,names,original_label FROM read_parquet(?) WHERE id IN (SELECT unnest(?))",
            [str(frozen.inputs.snapshot / "nodes/*.parquet"), list(candidates)],
        ).fetchall()
    if len(rows) != len(candidates) or {row[0] for row in rows} != set(candidates):
        raise ValueError("frozen mutation catalog does not match snapshot nodes")
    names = {node: (*(labels or ()), original) for node, labels, original in rows}
    unseen = [row for row in frozen.oof["frozen"] if row["kind"] == "mutation" and not row["seen_in_reference"]]
    exons = {
        s
        for part in frozen.parts.values()
        for s, p, _, source in part.views["expanded"].triples
        if p == "biolink:located_in" and source == "ced" and s in names
    }
    covered = sum(
        row["kind"] == "mutation" and not row["seen_in_reference"] and row["candidate_has_edges"]
        for row in frozen.expanded_coverage
    )
    return {
        "catalog_candidates": len(candidates),
        "catalog_named": sum(any(labels) for labels in names.values()),
        "catalog_with_allele_notation": sum(allele_notation(labels) for labels in names.values()),
        "catalog_with_curated_exon_edge": len(exons),
        "unseen_targets": len(unseen),
        "unseen_groups": len({row["group_id"] for row in unseen}),
        "unseen_with_allele_notation": sum(allele_notation(names[row["object"]]) for row in unseen),
        "unseen_with_graph_edges": covered,
    }


def _summary(ranks: dict[str, Any], sizes: Mapping[str, int]) -> dict[str, Any]:
    outer: dict[str, RawRanks] = defaultdict(list)
    for fold in ranks["outer"].values():
        for name, values in fold["ranks"].items():
            outer[name].extend(values)
    if {kind: sum(r["kind"] == kind for r in outer["frozen"]) for kind in FROZEN_SUPPORT} != FROZEN_SUPPORT:
        raise ValueError("diagnostic outer support differs from the frozen CV")
    contrasts = [
        (f"{arm}_{left}", f"{arm}_{right}")
        for arm in ARMS
        for left, right in (("no_prior", "full"), ("full", "shuffled"), ("no_prior", "shuffled_no_prior"))
    ] + [(f"{arm}_no_prior", "frozen") for arm in ARMS]
    inner: dict[str, list[Prediction]] = defaultdict(list)
    losses: dict[int, list[float]] = defaultdict(list)
    for partition, evidence in ranks["inner"].items():
        for entry in evidence["training"]:
            losses[entry["epoch"]].append(entry["loss"])
        for fold in evidence["evaluations"].values():
            for name, values in fold.items():
                # These repeated predictions are distinguished by the other held-out fold.
                # Keep the clinical group as the cluster across all repeats.
                inner[name].extend(
                    replace(p, object_id=f"{partition}/{p.object_id}") for p in predictions(values) if p.kind in KINDS
                )
    return {
        "outer": rank_comparison(
            {name: [p for p in predictions(values) if p.kind in KINDS] for name, values in outer.items()},
            sizes,
            contrasts,
            baseline="frozen",
            **BOOTSTRAP,
        ),
        "inner_learning_curves": rank_comparison(
            inner,
            sizes,
            [(f"e300_prior{prior}", f"e{epoch}_prior{prior}") for epoch in EPOCHS[:-1] for prior in (0, 1)],
            baseline="frozen",
            **BOOTSTRAP,
        ),
        "mean_training_loss": {str(epoch): float(np.mean(values)) for epoch, values in sorted(losses.items())},
        "mutation_descriptors": ranks["mutation_descriptors"],
    }


def verify(output: Path) -> None:
    registration, report, ranks = verify_report(output, PROTOCOL)
    same_report(registration["settings"], SETTINGS)
    source = Path(registration["source"])
    require_digest(source / "oof.json", read_json(source / "report.json")["oof_sha256"])
    originals = read_json(source / "oof.json")
    original_report = read_json(source / "report.json")
    n = 0
    for fold, entry in ranks["outer"].items():
        path = source / "partitions" / f"{fold}.json"
        require_digest(path, original_report["partition_sha256"][fold])
        original_ranks = read_json(path)["evaluations"][fold]
        if sorted(entry["ranks"]["frozen"], key=row_key) != [
            row for row in originals["frozen"] if row["fold"] == int(fold)
        ]:
            raise ValueError("bad frozen diagnostic ranks")
        for name in ARMS:
            original = [row for row in original_ranks["arms"][name]["1.0"] if row["kind"] in KINDS]
            if entry["ranks"][f"{name}_full"] != original:
                raise ValueError(f"diagnostic original rank mismatch: {fold}/{name}")
        n += len(entry["ranks"]["frozen"])
    saved = 0
    source_registration = read_json(source / "registration.json")
    require_digest(source / "registration.json", original_report["registration_sha256"])
    expected_inner = {key for key, excluded in source_registration["partitions"].items() if len(excluded) == 2}
    expected_outer = {key for key, excluded in source_registration["partitions"].items() if len(excluded) == 1}
    if set(ranks["inner"]) != expected_inner or set(ranks["outer"]) != expected_outer:
        raise ValueError("unseen partition grid differs from the archive")
    for key, entry in ranks["inner"].items():
        path = source / "partitions" / f"{key}.json"
        require_digest(path, original_report["partition_sha256"][key])
        original = read_json(path)
        if set(entry["evaluations"]) != set(original["evaluations"]):
            raise ValueError(f"unseen inner fold grid differs: {key}")
        for fold, methods in entry["evaluations"].items():
            expected = {f"e{epoch}_prior{prior:g}" for epoch in EPOCHS for prior in (0, 1)} | {"frozen"}
            if set(methods) != expected:
                raise ValueError(f"unseen epoch/prior grid differs: {key}/{fold}")
            for name in expected - {"frozen"}:
                if {row["kind"] for row in methods[name]} != set(KINDS):
                    raise ValueError("diagnostic variants must not include untouched treatment/location controls")
            if (
                methods["e300_prior1"]
                != [row for row in original["evaluations"][fold]["arms"]["graph"]["1.0"] if row["kind"] in KINDS]
                or methods["frozen"] != original["evaluations"][fold]["frozen"]["predictions"]
            ):
                raise ValueError(f"unseen inner epoch-300 replay differs: {key}/{fold}")
        expected_training = {(record["seed"], epoch) for record in original["checkpoints"] for epoch in EPOCHS}
        if {(item["seed"], item["epoch"]) for item in entry["training"]} != expected_training:
            raise ValueError(f"unseen seed/epoch evidence differs: {key}")
        for item in entry["training"]:
            checkpoint = next(
                record
                for record in original["checkpoints"]
                if record["view"] == "expanded" and record["seed"] == item["seed"]
            )
            require_digest(
                source / Path(checkpoint["checkpoint"]).with_name("history.json"), checkpoint["history_sha256"]
            )
            history = read_json(source / Path(checkpoint["checkpoint"]).with_name("history.json"))["losses"]
            if item["loss"] != history[item["epoch"] - 1]:
                raise ValueError(f"unseen training loss differs from archive: {key}")
            if "prefix" in item:
                require_digest(output / item["prefix"], item["sha256"])
                require_digest(output / item["history"], item["history_sha256"])
                recovered = read_json(output / item["history"])
                if recovered["losses"] != history[: item["epoch"]] or recovered["signature"] != item["signature"]:
                    raise ValueError(f"recovered prefix history differs from archive: {key}")
                state = torch.load(output / item["prefix"], weights_only=True)
                if state["signature"] != item["signature"] or state["state"]["epoch"] != item["epoch"]:
                    raise ValueError(f"recovered prefix checkpoint differs from archive: {key}")
                saved += 1
    if n != sum(FROZEN_SUPPORT.values()) or saved != 40:
        raise ValueError("incomplete unseen diagnostic evidence")
    same_report(report["results"], _summary(ranks, registration["group_sizes"]))
    print("UNSEEN_DIAGNOSTICS_VERIFIED", n, saved, sha256_file(output / "report.json"), flush=True)


def run(source: Path, output: Path, *, workers: int) -> None:
    if not 1 <= workers <= min(20, os.cpu_count() or 1):
        raise ValueError("unseen diagnostic CPU budget must be between 1 and 20")
    frozen = load_frozen_run(source, with_graph_text=True)
    sha = start_report(
        output,
        frozen,
        PROTOCOL,
        SETTINGS,
        [Path(__file__), Path(__file__).parents[1] / "src/ced/model/clinical_unseen.py"],
    )
    audit = mutation_descriptors(frozen)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("forkserver")) as pool:
        jobs = {
            key: (
                pool.submit(outer_replay, part, frozen.records[key], source)
                if len(part.excluded) == 1
                else pool.submit(inner_curve, part, frozen.records[key], source, output)
            )
            for key, part in frozen.parts.items()
        }
        outer, inner = {}, {}
        for key, future in jobs.items():
            (inner if "-" in key else outer)[key] = future.result()
    ranks = {"outer": outer, "inner": inner, "mutation_descriptors": audit}
    atomic_write_json(output / "ranks.json", ranks)
    atomic_write_json(
        output / "report.json",
        {
            "protocol": PROTOCOL,
            "registration_sha256": sha,
            "ranks_sha256": sha256_file(output / "ranks.json"),
            "scope": read_json(output / "registration.json")["scope"],
            "test_statement_rows_read": 0,
            "results": _summary(ranks, frozen.inputs.group_sizes),
        },
    )
    verify(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--workers", type=int, default=15)
    args = parser.parse_args()
    if args.verify is not None:
        verify(args.verify.resolve())
    elif args.source is not None and args.output is not None:
        run(args.source.resolve(), args.output.resolve(), workers=args.workers)
    else:
        parser.error("run requires --source and --output")


if __name__ == "__main__":
    main()
