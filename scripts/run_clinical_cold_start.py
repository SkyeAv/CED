"""Exploratory non-test simulated-unseen phenotype ranker with matched path controls."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from clinical_nested_partition import PartitionInputs, Scores
from clinical_unseen_run import (
    BOOTSTRAP,
    FROZEN_SUPPORT,
    load_frozen_run,
    rank_scores,
    require_digest,
    same_report,
    start_report,
    verify_report,
)
from run_clinical_nested_cv import predictions
from run_clinical_query_graph import read_json, row_key

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.kg.records import canonical_json
from ced.model.clinical_cold_start import (
    COLD_METHODS,
    COLD_PRIORS,
    ColdChoices,
    bucket_id,
    cold_episodes,
    episode_examples,
    ranker,
    select_cold_start,
)
from ced.model.clinical_nested import partition_id
from ced.model.clinical_nested_selection import Prediction
from ced.model.clinical_pair_ranker import FittedPairRanker, PairExamples, fit_pairs
from ced.model.clinical_profile import ProfileTarget, build_targets
from ced.model.clinical_unseen import rank_comparison

PROTOCOL = "clinical_cold_start_v1"
FIXED = ("ordinary", "episodic", "episodic_no_path")
SETTINGS = {
    "episode_salt": "us028-cold-start-v1",
    "buckets": 3,
    "priors": COLD_PRIORS,
    "max_weighted_hits_loss": 0.02,
    "bootstrap": BOOTSTRAP,
}
CONTRASTS = [
    ("ordinary", "frozen"),
    ("episodic", "ordinary"),
    ("episodic_no_path", "episodic"),
    ("selected", "frozen"),
    ("selected_control", "selected"),
    ("selected_no_treatment", "selected"),
]


def _fit_record(fit: FittedPairRanker, design: PairExamples, method: str) -> dict[str, Any]:
    return {
        "method": method,
        "loss": fit.loss,
        "iterations": fit.iterations,
        "features": list(design.feature_names),
        "scale": fit.scale.tolist(),
        "coefficients": fit.coefficients.tolist(),
        "training_targets": len(design.targets),
        "training_groups": len({target.group_id for target in design.targets}),
        "zero_training_prior": not bool(design.prior.any()),
        "zero_exact_reference": not bool(design.features[:, :, -2].any()),
    }


def cold_partition(part: PartitionInputs, original: Mapping[str, Any], salt: str) -> dict[str, Any]:
    """Fit once on each inner/outer reference partition, then score every held-out fold."""
    torch_threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    if torch_threads != 1:
        raise ValueError("cold-start partitions require one BLAS thread each")
    candidates = part.candidates["phenotype"]
    ordinary_ranker = ranker(part, part.reference)
    ordinary_design = ordinary_ranker.training_examples()
    episodes = cold_episodes(part.reference, candidates, salt=salt)
    episode_design, episode_rankers = episode_examples(part, episodes)
    ordinary_fit = fit_pairs(ordinary_design, regularization=part.run["pair_regularization"])
    episodic_fit = fit_pairs(episode_design, regularization=part.run["pair_regularization"])
    pathless_design = episode_design.without_paths()
    pathless_fit = fit_pairs(pathless_design, regularization=part.run["pair_regularization"])
    fits = [
        _fit_record(ordinary_fit, ordinary_design, "ordinary"),
        _fit_record(episodic_fit, episode_design, "episodic"),
        _fit_record(pathless_fit, pathless_design, "episodic_no_path"),
    ]
    evaluations = {}
    for fold, rows in part.evaluation.items():
        targets = [target for target in build_targets(rows) if target.kind == "phenotype"]
        if not targets:
            raise ValueError("cold-start evaluation fold has no phenotype targets")
        scores: dict[str, dict[bool, Scores]] = {"ordinary": {}, "episodic": {}, "episodic_no_path": {}}
        for without_treatment in (False, True):
            design = ordinary_ranker.examples(rows, without_treatment=without_treatment)
            scores["ordinary"][without_treatment] = ordinary_fit.score(design)
            for method, fit in (("episodic", episodic_fit), ("episodic_no_path", pathless_fit)):
                scores[method][without_treatment] = {}
                grouped: dict[tuple[int, int], list[ProfileTarget]] = defaultdict(list)
                for target in targets:
                    grouped[bucket_id(target.group_id, salt=salt), bucket_id(target.object, salt=salt)].append(target)
                for key, selected in grouped.items():
                    if key not in episode_rankers:
                        raise ValueError(f"cold evaluation episode was not trained: {part.key}/{key}")
                    episode_ranker = episode_rankers[key]
                    episode_design = episode_ranker.examples(
                        rows, targets=selected, without_treatment=without_treatment
                    )
                    if method == "episodic_no_path":
                        episode_design = episode_design.without_paths()
                    scores[method][without_treatment].update(fit.score(episode_design))
        ranks: dict[str, list[dict[str, Any]]] = {"frozen": original["evaluations"][str(fold)]["frozen"]["predictions"]}
        for method in FIXED:
            for prior in COLD_PRIORS:
                if method == "ordinary" and prior != 0.0:
                    continue
                for without_treatment in (False, True):
                    name = f"{method}_prior{prior:g}" + ("_no_treatment" if without_treatment else "")
                    values = rank_scores(
                        part, fold, scores[method][without_treatment], prior=prior, only_phenotype=True
                    )
                    ranks[name] = [row for row in values if row["kind"] == "phenotype"]
        evaluations[str(fold)] = ranks
    total_targets = sum(len(ranks["ordinary_prior0"]) for ranks in evaluations.values())
    print("COLD_PARTITION_OK", part.key, total_targets, flush=True)
    return {
        "partition": part.key,
        "excluded": list(part.excluded),
        "reference_groups": sorted({row.group_id for row in part.reference}),
        "evaluations": evaluations,
        "fits": fits,
        "episodes": [
            {
                "group_bucket": e.group_bucket,
                "object_bucket": e.object_bucket,
                "reference_statements": len(e.references),
                "training_targets": len(e.targets),
            }
            for e in episodes
        ],
        "test_statement_rows_read": 0,
    }


def _predictions(rows: Sequence[Mapping[str, Any]]) -> tuple[Prediction, ...]:
    return tuple(row for row in predictions(rows) if row.kind == "phenotype")


def _choices(inner: Mapping[str, Any], registration: Mapping[str, Any]) -> dict[str, ColdChoices]:
    settings = registration["settings"]
    result = {}
    for outer in registration["outer_folds"]:
        baseline: list[Prediction] = []
        grid: dict[tuple[str, float], list[Prediction]] = {key: [] for key in product(COLD_METHODS, COLD_PRIORS)}
        for fold in registration["outer_folds"]:
            if fold == outer:
                continue
            key = partition_id((outer, fold))
            evaluation = inner[key]["evaluations"][str(fold)]
            baseline.extend(_predictions(evaluation["frozen"]))
            for method, prior in grid:
                grid[method, prior].extend(_predictions(evaluation[f"{method}_prior{prior:g}"]))
        result[str(outer)] = select_cold_start(
            baseline,
            grid,
            registration["group_sizes"],
            outer=outer,
            folds=tuple(registration["outer_folds"]),
            max_loss=settings["max_weighted_hits_loss"],
        )
    return result


def _oof(outer: Mapping[str, Any], choices: Mapping[str, ColdChoices]) -> dict[str, list[dict[str, Any]]]:
    names = [
        "frozen",
        "ordinary",
        "episodic",
        "episodic_no_path",
        "ordinary_no_treatment",
        "episodic_no_treatment",
        "episodic_no_path_no_treatment",
        "selected",
        "selected_control",
        "selected_no_treatment",
    ]
    result = {name: [] for name in names}
    for outer_fold, choice in choices.items():
        ranks = outer[outer_fold]["evaluations"][outer_fold]
        floor = ranks["frozen"]
        result["frozen"].extend(floor)
        for method in FIXED:
            result[method].extend(ranks[f"{method}_prior0"])
            result[f"{method}_no_treatment"].extend(ranks[f"{method}_prior0_no_treatment"])
        if choice.selected_method == "frozen":
            selected = [row for row in floor if row["kind"] == "phenotype"]
            control = no_treatment = selected
        else:
            selected = ranks[f"{choice.selected_method}_prior{choice.selected_prior:g}"]
            control = ranks[f"episodic_no_path_prior{choice.selected_prior:g}"]
            no_treatment = ranks[f"{choice.selected_method}_prior{choice.selected_prior:g}_no_treatment"]
        result["selected"].extend(selected)
        result["selected_control"].extend(control)
        result["selected_no_treatment"].extend(no_treatment)
    return {name: sorted(rows, key=row_key) for name, rows in result.items()}


def _topology(
    oof: Mapping[str, Any], coverage: Sequence[Mapping[str, Any]], sizes: Mapping[str, int]
) -> dict[str, Any]:
    connected = {
        (row["fold"], row["group_id"], row["kind"], row["object"]): bool(row["two_hop_query_connection"])
        for row in coverage
        if row["kind"] == "phenotype"
    }
    if len(connected) != FROZEN_SUPPORT["phenotype"] or set(connected.values()) != {False, True}:
        raise ValueError("expanded phenotype topology evidence is incomplete")
    result = {}
    for label, value in (("connected", True), ("disconnected", False)):
        subset = {method: [p for p in _predictions(rows) if connected[p.key] == value] for method, rows in oof.items()}
        if not subset["frozen"]:
            raise ValueError("missing cold-start topology stratum")
        result[label] = rank_comparison(
            subset,
            sizes,
            [("episodic_no_path", "episodic"), ("episodic", "frozen")],
            baseline="frozen",
            **BOOTSTRAP,
        )["phenotype"]
    return result


def _summary(
    oof: Mapping[str, Any],
    inner: Mapping[str, Any],
    choices: Mapping[str, ColdChoices],
    coverage: Sequence[Mapping[str, Any]],
    sizes: Mapping[str, int],
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    methods = {name: _predictions(rows) for name, rows in oof.items()}
    comparison = rank_comparison(methods, sizes, CONTRASTS, baseline="frozen", **BOOTSTRAP)["phenotype"]
    episode_targets = sum(e["training_targets"] for part in inner.values() for e in part["episodes"])
    return {
        "outer": comparison,
        "topology": _topology(oof, coverage, sizes),
        "selection": {fold: asdict(choice) for fold, choice in choices.items()},
        "episode_training_targets_inner": episode_targets,
        "adopted": False,
        "interpretation": "Exploratory repeated-CV analysis; no untouched or final-test generalization claim.",
        "settings": settings,
    }


def _check_frozen_floors(ranks: Mapping[str, Any], source: Path, source_report: Mapping[str, Any]) -> None:
    for partition, entry in (*ranks["inner"].items(), *ranks["outer"].items()):
        require_digest(source / "partitions" / f"{partition}.json", source_report["partition_sha256"][partition])
        original = read_json(source / "partitions" / f"{partition}.json")
        for fold, methods in entry["evaluations"].items():
            if methods["frozen"] != original["evaluations"][fold]["frozen"]["predictions"]:
                raise ValueError("cold-start frozen floor differs")


def verify(output: Path) -> None:
    registration, report, ranks = verify_report(output, PROTOCOL)
    settings = registration["settings"]
    same_report(settings, SETTINGS)
    if set(ranks) != {"inner", "outer"}:
        raise ValueError("cold-start settings or partitions differ")
    source = Path(registration["source"])
    source_report = read_json(source / "report.json")
    _check_frozen_floors(ranks, source, source_report)
    for entry in ranks["outer"].values():
        for methods in entry["evaluations"].values():
            if set(methods) != {"frozen", "ordinary_prior0", "ordinary_prior0_no_treatment"} | {
                f"{method}_prior{prior:g}{suffix}"
                for method in COLD_METHODS
                for prior in COLD_PRIORS
                for suffix in ("", "_no_treatment")
            }:
                raise ValueError("cold-start rank grid differs")
            for name, rows in methods.items():
                if name != "frozen" and any(row["kind"] != "phenotype" for row in rows):
                    raise ValueError("cold-start variants must contain phenotype only")
    if sum(len(entry["evaluations"][key]["frozen"]) for key, entry in ranks["outer"].items()) != sum(
        FROZEN_SUPPORT.values()
    ):
        raise ValueError("cold-start support differs from frozen CV")
    choices = _choices(ranks["inner"], registration)
    saved_choices = read_json(output / "selection.json")
    require_digest(output / "selection.json", report["selection_sha256"])
    if saved_choices["registration_sha256"] != report["registration_sha256"]:
        raise ValueError("cold-start selection registration differs")
    if saved_choices["inner_sha256"] != hashlib.sha256(canonical_json(ranks["inner"]).encode()).hexdigest():
        raise ValueError("cold-start selection inner-rank digest differs")
    if canonical_json({fold: asdict(choice) for fold, choice in choices.items()}) != canonical_json(
        saved_choices["choices"]
    ):
        raise ValueError("cold-start selection is not reproducible")
    oof = _oof(ranks["outer"], choices)
    require_digest(output / "oof.json", report["oof_sha256"])
    if oof != read_json(output / "oof.json"):
        raise ValueError("cold-start OOF ranks differ")
    require_digest(Path(registration["source_graphs"]) / "coverage-rows.json", registration["source_coverage_sha256"])
    source_coverage = read_json(Path(registration["source_graphs"]) / "coverage-rows.json")["expanded"]
    same_report(
        report["results"],
        _summary(oof, ranks["inner"], choices, source_coverage, registration["group_sizes"], settings),
    )
    for partition in (*ranks["inner"].values(), *ranks["outer"].values()):
        if partition["test_statement_rows_read"] != 0:
            raise ValueError("cold-start partition opened test rows")
        for fit in partition["fits"]:
            if not fit["zero_training_prior"] or not fit["zero_exact_reference"] or not math.isfinite(fit["loss"]):
                raise ValueError("cold-start fit retains a label shortcut")
    print("COLD_START_VERIFIED", len(oof["frozen"]), sha256_file(output / "report.json"), flush=True)


def run(source: Path, output: Path, *, workers: int) -> None:
    if not 1 <= workers <= min(15, os.cpu_count() or 1):
        raise ValueError("cold-start CPU budget must be between 1 and 15")
    frozen = load_frozen_run(source, with_graph_text=False)
    sha = start_report(
        output,
        frozen,
        PROTOCOL,
        SETTINGS,
        [
            Path(__file__),
            Path(__file__).parents[1] / "src/ced/model/clinical_cold_start.py",
            Path(__file__).parents[1] / "src/ced/model/clinical_unseen.py",
        ],
    )
    registration = read_json(output / "registration.json")
    registration["outer_folds"] = frozen.registered["outer_folds"]
    registration["source_graphs"] = frozen.registered["paths"]["graphs"]
    registration["source_coverage_sha256"] = sha256_file(Path(registration["source_graphs"]) / "coverage-rows.json")
    atomic_write_json(output / "registration.json", registration)
    sha = sha256_file(output / "registration.json")
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("forkserver")) as pool:
        inner = {}
        jobs = {
            key: pool.submit(cold_partition, part, frozen.records[key], SETTINGS["episode_salt"])
            for key, part in frozen.parts.items()
            if len(part.excluded) == 2
        }
        for key, job in jobs.items():
            inner[key] = job.result()
        choices = _choices(inner, registration)
        selection = {
            "registration_sha256": sha,
            "inner_sha256": hashlib.sha256(canonical_json(inner).encode()).hexdigest(),
            "choices": {fold: asdict(choice) for fold, choice in choices.items()},
        }
        atomic_write_json(output / "selection.json", selection)
        outer = {}
        jobs = {
            key: pool.submit(cold_partition, part, frozen.records[key], SETTINGS["episode_salt"])
            for key, part in frozen.parts.items()
            if len(part.excluded) == 1
        }
        for key, job in jobs.items():
            outer[key] = job.result()
    ranks = {"inner": inner, "outer": outer}
    atomic_write_json(output / "ranks.json", ranks)
    oof = _oof(outer, choices)
    atomic_write_json(output / "oof.json", oof)
    results = _summary(oof, inner, choices, frozen.expanded_coverage, frozen.inputs.group_sizes, SETTINGS)
    atomic_write_json(
        output / "report.json",
        {
            "protocol": PROTOCOL,
            "registration_sha256": sha,
            "ranks_sha256": sha256_file(output / "ranks.json"),
            "oof_sha256": sha256_file(output / "oof.json"),
            "selection_sha256": sha256_file(output / "selection.json"),
            "scope": registration["scope"],
            "test_statement_rows_read": 0,
            "results": results,
        },
    )
    verify(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.verify is not None:
        verify(args.verify.resolve())
    elif args.source is not None and args.output is not None:
        run(args.source.resolve(), args.output.resolve(), workers=args.workers)
    else:
        parser.error("run requires --source and --output")


if __name__ == "__main__":
    main()
