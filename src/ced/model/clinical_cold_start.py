"""Deterministic simulated-unseen training episodes for the shared pair scorer."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from ced.model.clinical_nested_selection import Prediction, _means, _weighted_hits, align_predictions
from ced.model.clinical_pair_ranker import PairExamples, PairRanker
from ced.model.clinical_profile import (
    ClinicalStatement,
    ProfileTarget,
    build_targets,
    qualifier_items,
    statement_in_group,
)

COLD_METHODS = ("episodic", "episodic_no_path")
COLD_PRIORS = (0.0, 0.25, 1.0)
BUCKETS = 3


def bucket_id(value: str, *, salt: str, buckets: int = BUCKETS) -> int:
    """Stable assignments are independent of hash randomization and group order."""
    if not value or buckets < 2 or not salt:
        raise ValueError("cold-start buckets require a salt, identifiers and at least two buckets")
    return int.from_bytes(hashlib.sha256(f"{salt}:{value}".encode()).digest()[:8], "big") % buckets


@dataclass(frozen=True)
class ColdEpisode:
    group_bucket: int
    object_bucket: int
    groups: tuple[str, ...]
    objects: tuple[str, ...]
    references: tuple[ClinicalStatement, ...]
    targets: tuple[ProfileTarget, ...]


def cold_episodes(
    references: Sequence[ClinicalStatement], candidates: Sequence[str], *, salt: str
) -> tuple[ColdEpisode, ...]:
    """Each target has exactly one episode whose references cannot identify that target."""
    if not candidates or len(candidates) != len(set(candidates)):
        raise ValueError("cold episodes require unique candidates")
    targets = [target for target in build_targets(references) if target.kind == "phenotype"]
    if any(target.object not in candidates for target in targets):
        raise ValueError("cold episodes require every phenotype target in the candidate catalog")
    groups = sorted({target.group_id for target in targets})
    if len(groups) < BUCKETS:
        raise ValueError("cold episodes need at least three phenotype reference groups")
    episodes = []
    for group_bucket, object_bucket in product(range(BUCKETS), repeat=2):
        selected_groups = tuple(group for group in groups if bucket_id(group, salt=salt) == group_bucket)
        selected_objects = tuple(obj for obj in candidates if bucket_id(obj, salt=salt) == object_bucket)
        selected_targets = tuple(
            target for target in targets if target.group_id in selected_groups and target.object in selected_objects
        )
        blocked_groups = set(selected_groups)
        blocked_objects = set(selected_objects)
        kept = tuple(
            row
            for row in references
            if not any(statement_in_group(row, group) for group in blocked_groups)
            and not blocked_objects.intersection((row.subject, row.object))
            and not blocked_objects.intersection(value for _, value in qualifier_items(row))
        )
        for row in kept:
            if any(statement_in_group(row, group) for group in blocked_groups):
                raise ValueError("cold episode retained a blocked group")
        episodes.append(
            ColdEpisode(group_bucket, object_bucket, selected_groups, selected_objects, kept, selected_targets)
        )
    covered = [target for episode in episodes for target in episode.targets]
    if Counter(covered) != Counter(targets):
        raise ValueError("cold episodes must assign every target to exactly one episode")
    return tuple(episodes)


def ranker(part: Any, references: Sequence[ClinicalStatement]) -> PairRanker:
    return PairRanker(
        references,
        "phenotype",
        part.candidates["phenotype"],
        part.pair_text,
        part.views["expanded"],
        denied_endpoints=part.model["denied_endpoints"],
        exact_reference=False,
        training_prior=False,
    )


def episode_examples(
    part: Any, episodes: Sequence[ColdEpisode]
) -> tuple[PairExamples, dict[tuple[int, int], PairRanker]]:
    """Pool one shared fit after constructing each target's isolated reference view."""
    merged = []
    scorers = {}
    for episode in episodes:
        fitted = ranker(part, episode.references)
        design = fitted.training_examples(part.reference, targets=episode.targets)
        if design.targets != episode.targets or design.features[:, :, -2].any() or design.prior.any():
            raise ValueError("cold training design retains an exact reference or prior")
        scorers[episode.group_bucket, episode.object_bucket] = fitted
        merged.append(design)
    if not merged:
        raise ValueError("no cold training episodes")
    candidates, kind = merged[0].candidates, merged[0].kind
    if any(design.candidates != candidates or design.kind != kind for design in merged):
        raise ValueError("cold episode design differs across buckets")
    targets: list[ProfileTarget] = [target for design in merged for target in design.targets]
    counts = Counter(target.group_id for target in targets)
    return PairExamples(
        kind,
        candidates,
        tuple(targets),
        np.concatenate([design.features for design in merged]),
        np.concatenate([design.prior for design in merged]),
        np.concatenate([design.allowed for design in merged]),
        np.concatenate([design.target_index for design in merged]),
        np.asarray([1.0 / (len(counts) * counts[target.group_id]) for target in targets]),
    ), scorers


@dataclass(frozen=True)
class ColdChoices:
    selected_method: str
    selected_prior: float
    by_method: dict[str, float]
    qualifying: dict[str, float]
    inner_folds: tuple[int, ...]


def select_cold_start(
    baseline: Sequence[Prediction],
    grid: Mapping[tuple[str, float], Sequence[Prediction]],
    sizes: Mapping[str, int],
    *,
    outer: int,
    folds: tuple[int, ...],
    max_loss: float,
) -> ColdChoices:
    """Inner unseen performance first, guarded by family-size-weighted overall Hits@10."""
    if not math.isfinite(max_loss) or max_loss < 0:
        raise ValueError("cold weighted guard must be finite and nonnegative")
    if outer not in folds or set(grid) != set(product(COLD_METHODS, COLD_PRIORS)):
        raise ValueError("cold selection requires a complete preregistered inner grid")
    baseline = tuple(baseline)
    aligned = {key: align_predictions(baseline, values) for key, values in grid.items()}
    for rows in [baseline, *aligned.values()]:
        if any(row.fold in {outer, None} or row.fold not in folds or row.kind != "phenotype" for row in rows):
            raise ValueError("cold inner selection folds or kind differ from the outer partition")
    base_quality = _means([row for row in baseline if not row.seen])
    base_weighted = _weighted_hits(baseline, sizes)
    base_hits, base_mrr = base_quality
    inner_folds = tuple(fold for fold in folds if fold != outer)
    if base_weighted is None or base_hits is None or base_mrr is None:
        return ColdChoices("frozen", 0.0, {}, {}, inner_folds)
    choices: dict[str, dict[float, tuple[float, float, float]]] = {method: {} for method in COLD_METHODS}
    for (method, prior), rows in aligned.items():
        unseen_hits, unseen_mrr = _means([row for row in rows if not row.seen])
        weighted = _weighted_hits(rows, sizes)
        if (
            unseen_hits is None
            or unseen_mrr is None
            or weighted is None
            or any(not math.isfinite(v) for v in (unseen_hits, unseen_mrr, weighted))
        ):
            raise ValueError("cold inner selection requires finite complete ranks")
        choices[method][prior] = (unseen_hits, unseen_mrr, weighted)
    by_method = {
        method: max(COLD_PRIORS, key=lambda prior: (choices[method][prior][0], choices[method][prior][1], -prior))
        for method in COLD_METHODS
    }
    qualifying: dict[str, float] = {}
    for method in COLD_METHODS:
        options = [prior for prior, (_, _, weighted) in choices[method].items() if weighted + max_loss >= base_weighted]
        if not options:
            continue
        qualifying[method] = max(
            options, key=lambda prior: (choices[method][prior][0], choices[method][prior][1], -prior)
        )
    # The frozen floor participates in the same lexicographic comparison. A candidate
    # may trade MRR for more unseen hits, or improve MRR at equal unseen hits.
    candidates = [("frozen", 0.0), *((method, prior) for method, prior in qualifying.items())]
    method_order = ("frozen", "ordinary", *COLD_METHODS)

    def quality(item: tuple[str, float]) -> tuple[float, float, int]:
        method, prior = item
        if method == "frozen":
            hits, mrr = base_hits, base_mrr
        else:
            hits, mrr, _ = choices[method][prior]
        tie = 0 if method == "frozen" else 1 + method_order.index(method) * len(COLD_PRIORS) + COLD_PRIORS.index(prior)
        return hits, mrr, -tie

    method, prior = max(candidates, key=quality)
    return ColdChoices(method, prior, by_method, qualifying.copy(), inner_folds)


def check_targets(targets: Sequence[ProfileTarget]) -> None:
    if any(target.kind != "phenotype" or target.fold is None for target in targets):
        raise ValueError("cold evaluation requires grouped CV phenotype targets")
