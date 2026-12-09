"""Select clinical evidence policies inside each outer training partition."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Self

from ced.model.clinical_baselines import paired_difference_ci
from ced.model.clinical_profile import TargetKind

BASELINE = "frozen"
OPTIONS = ("pair", "graph", "combined")
MATCHED = {"pair": "pair_no_path", "graph": "graph_base", "combined": "combined_control"}
KINDS: tuple[TargetKind, ...] = ("phenotype", "mutation")
type RankGrid = Mapping[tuple[str, float], Sequence[Prediction]]


@dataclass(frozen=True)
class Prediction:
    fold: int
    group_id: str
    kind: TargetKind
    object_id: str
    rank: int
    frequency_rank: int
    seen: bool

    def __post_init__(self) -> None:
        if self.fold < 0 or not self.group_id or not self.object_id or min(self.rank, self.frequency_rank) < 1:
            raise ValueError("predictions require valid folds, identities and positive ranks")

    @property
    def key(self) -> tuple[int, str, TargetKind, str]:
        return self.fold, self.group_id, self.kind, self.object_id

    def with_rank(self, rank: int) -> Self:
        return replace(self, rank=rank)


@dataclass(frozen=True)
class Selection:
    method: str
    weight: float


@dataclass(frozen=True)
class NestedChoices:
    inner_folds: tuple[int, ...]
    selected: Selection
    by_option: dict[str, float]
    qualifying: dict[str, float | None]

    @classmethod
    def unchanged(cls, folds: tuple[int, ...], weights: Sequence[float]) -> Self:
        return cls(folds, Selection(BASELINE, 0.0), dict.fromkeys(OPTIONS, min(weights)), dict.fromkeys(OPTIONS))


def matched_control(method: str) -> str:
    return BASELINE if method == BASELINE else MATCHED[method]


def align_predictions(base: Sequence[Prediction], other: Sequence[Prediction]) -> tuple[Prediction, ...]:
    lookup = {row.key: row for row in other}
    keys = {row.key for row in base}
    if len(keys) != len(base) or len(lookup) != len(other) or keys != lookup.keys():
        raise ValueError("paired predictions must be aligned, unique and complete")
    aligned = tuple(lookup[row.key] for row in base)
    if any((a.seen, a.frequency_rank) != (b.seen, b.frequency_rank) for a, b in zip(base, aligned, strict=True)):
        raise ValueError("paired predictions must have aligned unseen labels and frequency ranks")
    return aligned


def _value(rank: int, metric: str) -> float:
    return float(rank <= 10) if metric == "hits@10" else 1.0 / rank


def _means(rows: Sequence[Prediction]) -> tuple[float | None, float | None]:
    if not rows:
        return None, None
    return sum(row.rank <= 10 for row in rows) / len(rows), math.fsum(1.0 / row.rank for row in rows) / len(rows)


def _per_group(rows: Sequence[Prediction]) -> dict[str, tuple[float | None, float | None]]:
    groups: dict[str, list[Prediction]] = defaultdict(list)
    for row in rows:
        groups[row.group_id].append(row)
    return {group: _means(values) for group, values in sorted(groups.items())}


def _weighted_hits(rows: Sequence[Prediction], sizes: Mapping[str, int]) -> float | None:
    if not rows:
        return None
    groups = _per_group(rows)
    if set(groups) - sizes.keys() or any(sizes[group] < 1 for group in groups):
        raise ValueError("family-size weights must be present and positive")
    return math.fsum(float(hits or 0) * sizes[group] for group, (hits, _) in groups.items()) / sum(
        sizes[group] for group in groups
    )


def select_nested(
    baseline: Sequence[Prediction],
    grid: RankGrid,
    sizes: Mapping[str, int],
    *,
    outer: int,
    folds: Sequence[int],
    weights: Sequence[float],
    max_loss: float,
) -> NestedChoices:
    """Select by pooled inner unseen Hits@10/MRR, with overall group-weighted non-inferiority."""
    if outer not in folds or len(set(folds)) != len(folds) or len(folds) < 3:
        raise ValueError("nested selection requires a registered outer fold and distinct inner folds")
    inner = tuple(sorted(set(folds) - {outer}))
    if any(row.fold not in inner for row in baseline):
        raise ValueError("inner validation rows must exclude outer and unknown folds")
    if len({row.kind for row in baseline}) > 1 or any(row.rank != row.frequency_rank for row in baseline):
        raise ValueError("inner selection requires the frequency control for one kind")
    if not weights or len(set(weights)) != len(weights) or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("inner residual weights must be finite, positive and distinct")
    if not 0 <= max_loss <= 1 or set(grid) != {(option, weight) for option in OPTIONS for weight in weights}:
        raise ValueError("invalid inner candidate grid or non-inferiority margin")
    aligned = {key: align_predictions(baseline, rows) for key, rows in grid.items()}
    base_unseen = _means([row for row in baseline if not row.seen])
    base_overall = _weighted_hits(baseline, sizes)
    if base_unseen[0] is None or base_overall is None:
        return NestedChoices.unchanged(inner, weights)

    def quality(rows: Sequence[Prediction]) -> tuple[float, float]:
        hits, mrr = _means([row for row in rows if not row.seen])
        assert hits is not None
        assert mrr is not None
        return hits, mrr

    ranked: list[tuple[tuple[float, float], int, Selection]] = [(quality(baseline), 0, Selection(BASELINE, 0.0))]
    chosen = {}
    qualifying: dict[str, float | None] = {}
    for position, option in enumerate(OPTIONS, 1):
        scores = {weight: quality(aligned[option, weight]) for weight in weights}
        ordered = sorted(weights, key=lambda w: (-scores[w][0], -scores[w][1], w))
        eligible = []
        for weight in ordered:
            overall = _weighted_hits(aligned[option, weight], sizes)
            if overall is not None and overall >= base_overall - max_loss:
                eligible.append(weight)
        best = eligible[0] if eligible else None
        qualifying[option] = best
        chosen[option] = ordered[0] if best is None else best
        if best is not None:
            ranked.append((scores[best], position, Selection(option, best)))
    selected = min(ranked, key=lambda item: (-item[0][0], -item[0][1], item[1], item[2].weight))[2]
    return NestedChoices(inner, selected, chosen, qualifying)


def _metrics(rows: Sequence[Prediction], sizes: Mapping[str, int]) -> dict[str, Any]:
    hits, mrr = _means(rows)
    groups = _per_group(rows)
    if not groups:
        group_mrr = weighted_mrr = group_hits = None
    else:
        group_hits = math.fsum(pair[0] or 0 for pair in groups.values()) / len(groups)
        group_mrr = math.fsum(pair[1] or 0 for pair in groups.values()) / len(groups)
        weighted_mrr = math.fsum((values[1] or 0) * sizes[group] for group, values in groups.items()) / sum(
            sizes[group] for group in groups
        )
    return {
        "support": len(rows),
        "groups": len(groups),
        "hits@10": hits,
        "mrr": mrr,
        "group_mean": {"hits@10": group_hits, "mrr": group_mrr},
        "family_size_weighted": {"hits@10": _weighted_hits(rows, sizes), "mrr": weighted_mrr},
        "per_group": {group: {"hits@10": pair[0], "mrr": pair[1]} for group, pair in groups.items()},
    }


def _stratum(rows: Sequence[Prediction], label: str) -> list[Prediction]:
    return [row for row in rows if label == "all" or row.seen == (label == "seen")]


def _paired(
    left: Sequence[Prediction],
    right: Sequence[Prediction],
    *,
    iterations: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    aligned = align_predictions(left, right)
    return {
        "support": len(left),
        "confidence": confidence,
        "metrics": {
            metric: (
                paired_difference_ci(
                    [_value(a.rank, metric) - _value(b.rank, metric) for a, b in zip(left, aligned, strict=True)],
                    [row.group_id for row in left],
                    iterations=iterations,
                    seed=seed,
                    confidence=confidence,
                )
                if left
                else {"difference": None, "ci": None, "above_frequency": False}
            )
            for metric in ("hits@10", "mrr")
        },
    }


def compare_nested(
    methods: Mapping[str, Sequence[Prediction]],
    sizes: Mapping[str, int],
    *,
    iterations: int,
    seed: int,
    alpha: float,
    min_groups: int,
    max_loss: float,
) -> dict[str, Any]:
    """Exploratory outer comparisons; only the prospectively selected policy is eligible."""
    if iterations < 1 or not 0 < alpha < 1 or min_groups < 1 or not 0 <= max_loss <= 1:
        raise ValueError("invalid nested adoption settings")
    baseline = methods[BASELINE]
    aligned = {name: align_predictions(baseline, rows) for name, rows in methods.items()}
    comparisons = [
        ("selected", BASELINE),
        ("selected", "selected_control"),
        ("selected_no_treatment", "selected"),
        *((option, BASELINE) for option in OPTIONS if option in aligned),
        *((option, MATCHED[option]) for option in OPTIONS if option in aligned),
        *(("combined", component) for component in ("graph", "expanded_pair") if component in aligned),
    ]
    report = {}
    for kind in KINDS:
        kinds = {name: [row for row in rows if row.kind == kind] for name, rows in aligned.items()}
        metrics = {
            name: {label: _metrics(_stratum(rows, label), sizes) for label in ("all", "seen", "unseen")}
            for name, rows in kinds.items()
        }
        pair_stats = {}
        for left, right in comparisons:
            for label in ("all", "unseen"):
                confidence = 1 - alpha / 4 if left == "selected" and label == "unseen" else 1 - alpha
                pair_stats[f"{left}_vs_{right}/{label}"] = _paired(
                    _stratum(kinds[left], label),
                    _stratum(kinds[right], label),
                    iterations=iterations,
                    seed=seed,
                    confidence=confidence,
                )
        chosen, frozen = metrics["selected"], metrics[BASELINE]
        overall, base_overall = (record["all"]["family_size_weighted"]["hits@10"] for record in (chosen, frozen))
        gates = {
            "unseen_group_support": chosen["unseen"]["groups"] >= min_groups,
            "beats_frozen": pair_stats["selected_vs_frozen/unseen"]["metrics"]["hits@10"]["above_frequency"],
            "beats_matched": pair_stats["selected_vs_selected_control/unseen"]["metrics"]["hits@10"]["above_frequency"],
            "family_size_noninferiority": overall is not None
            and base_overall is not None
            and overall >= base_overall - max_loss,
        }
        report[kind] = {"methods": metrics, "comparisons": pair_stats, "gates": gates, "adopted": all(gates.values())}
    return report
