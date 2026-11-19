"""Leakage-safe masked-profile baselines for clinical phenotypes and mutations.

The fully cold-group evaluation remains in ``evaluation.py``. This module implements a separate
protocol: one group/kind/object is masked, all other structured statements for that group remain
available, and only train groups provide labeled reference profiles.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, Self

import duckdb
import numpy as np
from safetensors import safe_open

from ced.model.clinical_groups import family_group_hash, load_clinical_group_index

PHENOTYPE_PREDICATE = "biolink:has_phenotype"
TargetKind = Literal["phenotype", "mutation"]
MUTATION_PREDICATES = frozenset({"ced:has_mutation", "biolink:has_sequence_variant", "biolink:has_missense_variant"})
TARGET_KIND_BY_PREDICATE: dict[str, TargetKind] = {
    PHENOTYPE_PREDICATE: "phenotype",
    "ced:has_mutation": "mutation",
    "biolink:has_sequence_variant": "mutation",
    "biolink:has_missense_variant": "mutation",
}


@dataclass(frozen=True)
class ClinicalStatement:
    group_id: str
    split: str
    subject: str
    predicate: str
    object: str
    statement_id: str
    attributes_json: str = "{}"


@dataclass(frozen=True)
class ProfileTarget:
    group_id: str
    split: str
    kind: TargetKind
    object: str
    predicates: tuple[str, ...]


@dataclass(frozen=True)
class ProfileExample:
    target: ProfileTarget
    features: frozenset[str]


@dataclass(frozen=True)
class _Reference:
    example: ProfileExample
    weights: dict[str, float]
    norm: float


@dataclass(frozen=True)
class _RankedTarget:
    target: ProfileTarget
    rank: int
    frequency_rank: int
    feature_count: int


def _observed_zero(statement: ClinicalStatement) -> bool:
    if statement.predicate != PHENOTYPE_PREDICATE:
        return False
    try:
        attributes = json.loads(statement.attributes_json or "{}")
        value = attributes.get("effect_size")
        if value is None:
            return False
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            raise ValueError(f"non-numeric effect_size for {statement.statement_id}")
        return float(value) == 0.0
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid attributes_json for {statement.statement_id}") from error


def build_targets(statements: Iterable[ClinicalStatement]) -> list[ProfileTarget]:
    """Deduplicate targets and never turn observed-zero phenotypes into positive supervision."""
    grouped: dict[tuple[str, str, TargetKind, str], set[str]] = defaultdict(set)
    for statement in statements:
        kind = TARGET_KIND_BY_PREDICATE.get(statement.predicate)
        if kind is None or _observed_zero(statement):
            continue
        grouped[statement.group_id, statement.split, kind, statement.object].add(statement.predicate)
    return [ProfileTarget(*key, tuple(sorted(predicates))) for key, predicates in sorted(grouped.items())]


def profile_features(
    statements: Iterable[ClinicalStatement], group_id: str, masked: ProfileTarget | None = None
) -> frozenset[str]:
    """Build group-level features after removing every representation of the masked target."""
    features: set[str] = set()
    for statement in statements:
        if statement.group_id != group_id:
            continue
        if masked is not None and masked.object in {statement.subject, statement.object}:
            continue
        if statement.subject == group_id:
            feature = f"out|{statement.predicate}|{statement.object}"
        elif statement.object == group_id:
            feature = f"in|{statement.predicate}|{statement.subject}"
        else:
            feature = f"qualified|{statement.predicate}|{statement.subject}|{statement.object}"
        if _observed_zero(statement):
            feature = f"absent|{feature}"
        features.add(feature)
    return frozenset(features)


def _by_group(statements: Iterable[ClinicalStatement]) -> dict[str, list[ClinicalStatement]]:
    grouped: dict[str, list[ClinicalStatement]] = defaultdict(list)
    for statement in statements:
        grouped[statement.group_id].append(statement)
    return grouped


def profile_examples(statements: Sequence[ClinicalStatement], split: str) -> list[ProfileExample]:
    selected = [statement for statement in statements if statement.split == split]
    grouped = _by_group(selected)
    return [
        ProfileExample(target, profile_features(grouped[target.group_id], target.group_id, target))
        for target in build_targets(selected)
    ]


def candidate_objects(statements: Iterable[ClinicalStatement]) -> dict[TargetKind, tuple[str, ...]]:
    """Fixed graph-object vocabularies, without using associations as training references."""
    candidates: dict[TargetKind, set[str]] = {"phenotype": set(), "mutation": set()}
    for statement in statements:
        kind = TARGET_KIND_BY_PREDICATE.get(statement.predicate)
        if kind is not None:
            candidates[kind].add(statement.object)
    return {kind: tuple(sorted(values)) for kind, values in candidates.items()}


@dataclass(frozen=True)
class SemanticGraph:
    ids: tuple[str, ...]
    similarity: np.ndarray

    def propagate(self, scores: Mapping[str, float]) -> dict[str, float]:
        if not self.ids:
            if scores:
                raise ValueError("label-propagation scores require a non-empty candidate universe")
            return {}
        if unknown := set(scores) - set(self.ids):
            raise ValueError(f"label-propagation scores contain unknown candidates: {sorted(unknown)}")
        base = np.asarray([max(scores.get(value, 0.0), 0.0) for value in self.ids], dtype=np.float64)
        similarity = np.maximum(self.similarity, 0.0)
        transferred = np.maximum(base, (similarity * base[np.newaxis, :]).max(axis=1))
        return {value: float(score) for value, score in zip(self.ids, transferred, strict=True)}


def build_semantic_graph(
    candidates: Mapping[TargetKind, Sequence[str]], vectors: Mapping[str, np.ndarray]
) -> dict[TargetKind, SemanticGraph]:
    identifiers = {value for values in candidates.values() for value in values}
    if missing := identifiers - set(vectors):
        raise ValueError(f"semantic graph is missing {len(missing)} candidate vectors")
    graphs: dict[TargetKind, SemanticGraph] = {}
    for kind, values in candidates.items():
        ids = tuple(values)
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate semantic graph candidates for {kind}")
        rows = []
        for value in ids:
            vector = np.asarray(vectors[value], dtype=np.float32)
            if vector.ndim != 1:
                raise ValueError(f"semantic vector for {value} is not one-dimensional")
            norm = float(np.linalg.norm(vector))
            rows.append(vector / norm if norm else vector)
        if rows and len({row.shape[0] for row in rows}) != 1:
            raise ValueError("semantic candidate vectors have inconsistent dimensions")
        matrix = np.stack(rows) if rows else np.empty((0, 0), dtype=np.float32)
        graphs[kind] = SemanticGraph(ids, matrix @ matrix.T if rows else matrix)
    return graphs


def _with_frequency_prior(
    scores: Mapping[str, float],
    frequencies: Mapping[str, int],
    weight: float,
    candidates: Sequence[str] | None = None,
) -> dict[str, float]:
    """Add the train-only prior before propagation, identically for every learned method."""
    normalizer = math.log1p(max(frequencies.values(), default=1))
    values = tuple(scores) if candidates is None else candidates
    return {
        value: scores.get(value, 0.0)
        + weight * (math.log1p(frequencies.get(value, 0)) / normalizer if normalizer else 0.0)
        for value in values
    }


class NearestProfileRanker:
    """Weighted cosine to masked train profiles, with a train-frequency tie/prior option."""

    def __init__(self, neighbors: int = 1, frequency_weight: float = 0.0) -> None:
        if neighbors < 1:
            raise ValueError("neighbors must be positive")
        if frequency_weight < 0:
            raise ValueError("frequency_weight must be non-negative")
        self.neighbors = neighbors
        self.frequency_weight = frequency_weight
        self._references: dict[TargetKind, list[_Reference]] = {"phenotype": [], "mutation": []}
        self._frequencies: dict[TargetKind, Counter[str]] = {"phenotype": Counter(), "mutation": Counter()}
        self._idf: dict[str, float] = {}
        self._default_idf = 1.0
        self._fitted = False

    def fit(self, statements: Sequence[ClinicalStatement]) -> Self:
        self._fitted = False
        self._references = {"phenotype": [], "mutation": []}
        self._frequencies = {"phenotype": Counter(), "mutation": Counter()}
        examples = profile_examples(statements, "train")
        if not examples:
            raise ValueError("masked-profile ranking requires at least one train target")
        frequencies = Counter(feature for example in examples for feature in example.features)
        count = len(examples)
        self._idf = {feature: math.log((count + 1) / (frequency + 1)) + 1 for feature, frequency in frequencies.items()}
        self._default_idf = math.log(count + 1) + 1
        for example in examples:
            weights = {feature: self._idf[feature] for feature in example.features}
            norm = math.sqrt(sum(value * value for value in weights.values()))
            self._references[example.target.kind].append(_Reference(example, weights, norm))
            self._frequencies[example.target.kind][example.target.object] += 1
        self._fitted = True
        return self

    def _similarities(self, kind: TargetKind, features: frozenset[str]) -> dict[str, list[float]]:
        query = {feature: self._idf.get(feature, self._default_idf) for feature in features}
        query_norm = math.sqrt(sum(value * value for value in query.values()))
        similarities: dict[str, list[float]] = defaultdict(list)
        for reference in self._references[kind]:
            if not query_norm or not reference.norm:
                similarity = 0.0
            else:
                smaller, larger = (
                    (query, reference.weights) if len(query) < len(reference.weights) else (reference.weights, query)
                )
                intersection = sum(value * larger[feature] for feature, value in smaller.items() if feature in larger)
                similarity = intersection / (query_norm * reference.norm)
            similarities[reference.example.target.object].append(similarity)
        return similarities

    def scores(self, kind: TargetKind, features: frozenset[str]) -> dict[str, float]:
        if not self._fitted:
            raise ValueError("nearest profile ranker is not fitted")
        scores: dict[str, float] = {}
        for candidate, values in self._similarities(kind, features).items():
            ordered = sorted(values, reverse=True)[: self.neighbors]
            scores[candidate] = sum(ordered) / len(ordered)
        return _with_frequency_prior(scores, self._frequencies[kind], self.frequency_weight)

    def rank(
        self,
        target: ProfileTarget,
        features: frozenset[str],
        candidates: Sequence[str],
        known: frozenset[str],
        semantic: Mapping[str, float] | None = None,
        semantic_weight: float = 0.0,
        semantic_graph: SemanticGraph | None = None,
        propagation_weight: float = 0.0,
    ) -> tuple[int, list[str]]:
        if target.object not in candidates:
            raise ValueError(f"target {target.object} is outside the {target.kind} candidate universe")
        if semantic_weight < 0:
            raise ValueError("semantic_weight must be non-negative")
        if not 0 <= propagation_weight <= 1:
            raise ValueError("propagation_weight must be between zero and one")
        scores = self.scores(target.kind, features)
        if propagation_weight:
            if semantic_graph is None:
                raise ValueError("semantic graph is required for label propagation")
            if len(semantic_graph.ids) != len(candidates) or set(semantic_graph.ids) != set(candidates):
                raise ValueError("semantic graph must cover the exact candidate universe")
            propagated = semantic_graph.propagate(scores)
        else:
            propagated = {}
        semantic = semantic or {}
        if semantic_weight and set(semantic) != set(candidates):
            raise ValueError("semantic scores must cover the complete candidate universe")
        frequencies = self._frequencies[target.kind]
        ordered = sorted(
            candidates,
            key=lambda value: (
                -(
                    scores.get(value, 0.0)
                    + propagation_weight * (propagated.get(value, 0.0) - scores.get(value, 0.0))
                    + semantic_weight * semantic.get(value, 0.0)
                ),
                -frequencies[value],
                value,
            ),
        )
        filtered = [value for value in ordered if value == target.object or value not in known]
        return filtered.index(target.object) + 1, filtered


class KernelProfileRanker:
    """Cosine-kernel ridge regression from masked train profiles to target objects."""

    def __init__(self, regularization: float = 1.0) -> None:
        if regularization <= 0:
            raise ValueError("kernel regularization must be positive")
        self.regularization = regularization
        self._vocabulary: dict[str, int] = {}
        self._idf = np.empty(0, dtype=np.float64)
        self._matrix = np.empty((0, 0), dtype=np.float64)
        self._weights = np.empty((0, 0), dtype=np.float64)
        self._columns: list[tuple[TargetKind, str]] = []

    def fit(self, statements: Sequence[ClinicalStatement]) -> Self:
        examples = profile_examples(statements, "train")
        if not examples:
            raise ValueError("kernel profile ranking requires at least one train target")
        document_frequency = Counter(feature for example in examples for feature in example.features)
        self._vocabulary = {feature: index for index, feature in enumerate(sorted(document_frequency))}
        count = len(examples)
        idf = {feature: math.log((count + 1) / (document_frequency[feature] + 1)) + 1 for feature in self._vocabulary}
        self._idf = np.asarray([idf[feature] for feature in self._vocabulary], dtype=np.float64)
        matrix = np.zeros((count, len(self._vocabulary)), dtype=np.float64)
        columns: list[tuple[TargetKind, str]] = sorted(
            {(example.target.kind, example.target.object) for example in examples}
        )
        column_indices = {column: index for index, column in enumerate(columns)}
        targets = np.zeros((count, len(columns)), dtype=np.float64)
        for row, example in enumerate(examples):
            for feature in example.features:
                matrix[row, self._vocabulary[feature]] = idf[feature]
            targets[row, column_indices[example.target.kind, example.target.object]] = 1.0
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
        gram = matrix @ matrix.T
        gram.flat[:: count + 1] += self.regularization
        self._matrix = matrix
        self._weights = np.linalg.solve(gram, targets)
        self._columns = columns
        return self

    def scores(self, kind: TargetKind, features: frozenset[str]) -> dict[str, float]:
        if not self._columns:
            raise ValueError("kernel profile ranker is not fitted")
        query = np.zeros(len(self._vocabulary), dtype=np.float64)
        for feature in features:
            index = self._vocabulary.get(feature)
            if index is not None:
                query[index] = self._idf[index]
        norm = np.linalg.norm(query)
        if norm:
            query /= norm
        # Unseen features contribute no linear-kernel similarity.
        values = (query @ self._matrix.T) @ self._weights
        return {
            object_id: float(value)
            for (column_kind, object_id), value in zip(self._columns, values, strict=True)
            if column_kind == kind
        }


class CooccurrenceRanker:
    """Normalized pointwise mutual information between train-group target objects."""

    def __init__(self) -> None:
        self._counts: dict[TargetKind, Counter[str]] = {}
        self._pairs: dict[TargetKind, Counter[tuple[str, str]]] = {}
        self._groups: dict[TargetKind, int] = {}

    def fit(self, statements: Sequence[ClinicalStatement]) -> Self:
        targets = build_targets([statement for statement in statements if statement.split == "train"])
        grouped: dict[tuple[TargetKind, str], set[str]] = defaultdict(set)
        for target in targets:
            grouped[target.kind, target.group_id].add(target.object)
        self._counts = {"phenotype": Counter(), "mutation": Counter()}
        self._pairs = {"phenotype": Counter(), "mutation": Counter()}
        self._groups = {"phenotype": 0, "mutation": 0}
        for (kind, _), objects in grouped.items():
            self._groups[kind] += 1
            self._counts[kind].update(objects)
            self._pairs[kind].update(
                (candidate, anchor) for candidate in objects for anchor in objects if candidate != anchor
            )
        return self

    def scores(self, target: ProfileTarget, known: frozenset[str]) -> dict[str, float]:
        group_count = self._groups[target.kind]
        if not group_count or not known:
            return {}
        scores: dict[str, float] = {}
        candidates = set(self._counts[target.kind])
        for candidate in candidates:
            values: list[float] = []
            for anchor in known:
                pair = self._pairs[target.kind][candidate, anchor]
                if not pair:
                    continue
                joint = pair / group_count
                expected = (self._counts[target.kind][candidate] / group_count) * (
                    self._counts[target.kind][anchor] / group_count
                )
                denominator = -math.log(joint)
                values.append(1.0 if denominator == 0 else math.log(joint / expected) / denominator)
            if values:
                scores[candidate] = max(values)
        return scores


def _known_objects(targets: Sequence[ProfileTarget], target: ProfileTarget) -> frozenset[str]:
    return frozenset(
        other.object
        for other in targets
        if other.group_id == target.group_id and other.kind == target.kind and other.object != target.object
    )


def semantic_profile_scores(
    statements: Sequence[ClinicalStatement],
    candidates: Mapping[TargetKind, Sequence[str]],
    vectors: Mapping[str, np.ndarray],
    *,
    split: str,
) -> dict[tuple[str, TargetKind, str], dict[str, float]]:
    """Score semantic similarity to other known objects, never to the masked target itself."""
    targets = build_targets([statement for statement in statements if statement.split == split])
    normalized: dict[str, np.ndarray] = {}
    for entity_id, vector in vectors.items():
        array = np.asarray(vector, dtype=np.float32)
        if array.ndim != 1:
            raise ValueError(f"semantic vector for {entity_id} is not one-dimensional")
        norm = float(np.linalg.norm(array))
        if norm > 0:
            normalized[entity_id] = array / norm
    results: dict[tuple[str, TargetKind, str], dict[str, float]] = {}
    for target in targets:
        anchors = [normalized[value] for value in _known_objects(targets, target) if value in normalized]
        values = list(candidates[target.kind])
        scores = dict.fromkeys(values, 0.0)
        available = [value for value in values if value in normalized]
        if anchors and available:
            candidate_matrix = np.stack([normalized[value] for value in available])
            similarities = candidate_matrix @ np.stack(anchors).T
            best = similarities.max(axis=1)
            scores.update({value: float(score) for value, score in zip(available, best, strict=True)})
        results[target.group_id, target.kind, target.object] = scores
    return results


def _frequency_rank(
    target: ProfileTarget, counts: Counter[str], candidates: Sequence[str], known: frozenset[str]
) -> int:
    ordered = sorted(candidates, key=lambda value: (-counts[value], value))
    filtered = [value for value in ordered if value == target.object or value not in known]
    return filtered.index(target.object) + 1


def frequency_rank(
    target: ProfileTarget, train: Sequence[ClinicalStatement], candidates: Sequence[str], known: frozenset[str]
) -> int:
    counts = Counter(other.object for other in build_targets(train) if other.kind == target.kind)
    return _frequency_rank(target, counts, candidates, known)


def _summary(ranks: Sequence[int]) -> dict[str, int | float]:
    values = np.asarray(ranks, dtype=np.float64)
    return {
        "support": int(values.size),
        "mrr": float((1.0 / values).mean()),
        "hits@1": float((values <= 1).mean()),
        "hits@3": float((values <= 3).mean()),
        "hits@10": float((values <= 10).mean()),
    }


def evaluate_masked_profiles(
    statements: Sequence[ClinicalStatement],
    candidates: Mapping[TargetKind, Sequence[str]],
    *,
    split: str,
    neighbors: int = 1,
    regularization: float = 1.0,
    frequency_weight: float = 0.0,
    semantic_weight: float = 0.0,
    semantic_scores: Mapping[tuple[str, TargetKind, str], Mapping[str, float]] | None = None,
    semantic_graph: Mapping[TargetKind, SemanticGraph] | None = None,
    propagation_weight: float = 0.0,
    model_by_kind: Mapping[TargetKind, str] | None = None,
    group_sizes: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate frozen settings on one split; no fitting or selection touches that split's labels."""
    if split not in {"validation", "test"}:
        raise ValueError("masked-profile split must be validation or test")
    if semantic_weight < 0:
        raise ValueError("semantic_weight must be non-negative")
    if not 0 <= propagation_weight <= 1:
        raise ValueError("propagation_weight must be between zero and one")
    methods = {"phenotype": "nearest", "mutation": "nearest"} | dict(model_by_kind or {})
    if set(methods) - {"phenotype", "mutation"}:
        raise ValueError("masked-profile method keys must be phenotype or mutation")
    if set(methods.values()) - {"nearest", "cooccurrence", "kernel", "frequency"}:
        raise ValueError("masked-profile methods must be nearest, cooccurrence, kernel, or frequency")
    targets = build_targets([statement for statement in statements if statement.split == split])
    if not targets:
        raise ValueError(f"no masked-profile targets in {split}")
    propagation_kinds: set[TargetKind] = {target.kind for target in targets if methods[target.kind] != "frequency"}
    evaluated_kinds: set[TargetKind] = {target.kind for target in targets}
    for kind in evaluated_kinds:
        if len(set(candidates[kind])) != len(candidates[kind]):
            raise ValueError(f"duplicate candidates for {kind}")
    if propagation_weight:
        for kind in propagation_kinds:
            graph = (semantic_graph or {}).get(kind)
            if graph is None:
                raise ValueError(f"semantic graph is required for {kind} label propagation")
            if len(graph.ids) != len(candidates[kind]) or set(graph.ids) != set(candidates[kind]):
                raise ValueError(f"semantic graph must cover the exact {kind} candidate universe")
    train = [statement for statement in statements if statement.split == "train"]
    grouped_statements = _by_group(statements)
    train_targets = build_targets(train)
    frequencies = {
        kind: Counter(target.object for target in train_targets if target.kind == kind)
        for kind in ("phenotype", "mutation")
    }
    ranker = NearestProfileRanker(neighbors, frequency_weight).fit(train) if "nearest" in methods.values() else None
    cooccurrence = CooccurrenceRanker().fit(train) if "cooccurrence" in methods.values() else None
    kernel = KernelProfileRanker(regularization).fit(train) if "kernel" in methods.values() else None
    rows: dict[TargetKind, list[_RankedTarget]] = {"phenotype": [], "mutation": []}
    for target in targets:
        known = _known_objects(targets, target)
        features = profile_features(grouped_statements[target.group_id], target.group_id, target)
        method = methods[target.kind]
        semantic = None
        if semantic_weight and method != "frequency":
            semantic = (semantic_scores or {}).get((target.group_id, target.kind, target.object))
            if semantic is None:
                raise ValueError(f"missing semantic scores for {target.group_id} {target.kind} {target.object}")
        baseline = _frequency_rank(target, frequencies[target.kind], candidates[target.kind], known)
        if method == "nearest":
            assert ranker is not None
            rank, _ = ranker.rank(
                target,
                features,
                candidates[target.kind],
                known,
                semantic=semantic,
                semantic_weight=semantic_weight,
                semantic_graph=(semantic_graph or {}).get(target.kind),
                propagation_weight=propagation_weight,
            )
        elif method in {"cooccurrence", "kernel"}:
            if method == "cooccurrence":
                assert cooccurrence is not None
                scores = cooccurrence.scores(target, known)
            else:
                assert kernel is not None
                scores = kernel.scores(target.kind, features)
            scores = _with_frequency_prior(scores, frequencies[target.kind], frequency_weight, candidates[target.kind])
            propagated = (
                semantic_graph[target.kind].propagate(scores)
                if propagation_weight and semantic_graph is not None
                else {}
            )
            semantic_values: Mapping[str, float] = semantic if semantic is not None else {}
            if semantic_weight and set(semantic_values) != set(candidates[target.kind]):
                raise ValueError("semantic scores must cover the complete candidate universe")
            ordered = sorted(
                candidates[target.kind],
                key=lambda value: (
                    -(
                        scores.get(value, 0.0)
                        + propagation_weight * (propagated.get(value, 0.0) - scores.get(value, 0.0))
                        + semantic_weight * semantic_values.get(value, 0.0)
                    ),
                    -frequencies[target.kind][value],
                    value,
                ),
            )
            filtered = [value for value in ordered if value == target.object or value not in known]
            rank = filtered.index(target.object) + 1
        else:
            rank = baseline
        rows[target.kind].append(_RankedTarget(target, rank, baseline, len(features)))

    metrics: dict[str, object] = {}
    detailed: list[dict[str, object]] = []
    for kind, kind_rows in rows.items():
        if not kind_rows:
            continue
        grouped: dict[str, list[int]] = defaultdict(list)
        for row in kind_rows:
            target = row.target
            grouped[target.group_id].append(row.rank)
            detailed.append(
                {
                    "group_id": target.group_id,
                    "kind": kind,
                    "object": target.object,
                    "predicates": list(target.predicates),
                    "rank": row.rank,
                    "frequency_rank": row.frequency_rank,
                    "method": methods[kind],
                    "profile_features": row.feature_count,
                }
            )
        group_metrics = {group: _summary(ranks) for group, ranks in sorted(grouped.items())}
        if group_sizes is not None and (missing := set(grouped) - set(group_sizes)):
            raise ValueError(f"missing clinical group sizes: {sorted(missing)}")
        weights = {group: len(ranks) if group_sizes is None else group_sizes[group] for group, ranks in grouped.items()}
        if any(weight <= 0 for weight in weights.values()):
            raise ValueError("clinical group sizes must be positive")
        weighted = {
            key: float(
                sum(float(group_metrics[group][key]) * weights[group] for group in grouped) / sum(weights.values())
            )
            for key in ("mrr", "hits@1", "hits@3", "hits@10")
        }
        metrics[kind] = {
            **_summary([row.rank for row in kind_rows]),
            "frequency_baseline": _summary([row.frequency_rank for row in kind_rows]),
            "candidates": len(candidates[kind]),
            "effective_hits_k": min(10, len(candidates[kind])),
            "groups": group_metrics,
            "group_mean": {
                key: float(np.mean([float(values[key]) for values in group_metrics.values()]))
                for key in ("mrr", "hits@1", "hits@3", "hits@10")
            },
            "family_weighted_mean": weighted,
            "evaluated_groups": len(grouped),
        }
    return {
        "protocol": "masked_profile",
        "split": split,
        "neighbors": neighbors,
        "regularization": regularization,
        "frequency_weight": frequency_weight,
        "semantic_weight": semantic_weight,
        "propagation_weight": propagation_weight,
        "effective_weight_by_kind": {
            kind: {
                "frequency_weight": frequency_weight if method != "frequency" else 0.0,
                "semantic_weight": semantic_weight if method != "frequency" else 0.0,
                "propagation_weight": propagation_weight if method != "frequency" else 0.0,
            }
            for kind, method in methods.items()
        },
        "model_by_kind": methods,
        "metrics": metrics,
        "predictions": detailed,
    }


def _sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def load_clinical_statements(
    dataset_root: Path, snapshot_root: Path, derived_root: Path, splits: Collection[str] | None = None
) -> list[ClinicalStatement]:
    """Load canonical statements using the verified manifest/group-hash mapping."""
    try:
        _, document = load_clinical_group_index(derived_root)
    except FileNotFoundError as error:
        raise ValueError("clinical group index is missing; run build_clinical_group_index first") from error
    groups = [group for group in document.groups if splits is None or group.split in splits]
    if not groups:
        raise ValueError("no clinical groups match the requested splits")
    values = ", ".join("(?, ?, ?)" for _ in groups)
    parameters: list[object] = []
    for group in groups:
        parameters.extend((group.id, group.split, family_group_hash(group.id)))
    connection = duckdb.connect()
    try:
        connection.execute("SET threads=4")
        rows = connection.execute(
            f"""SELECT mapping.group_id, mapping.split, s.subject, s.predicate, s.object, s.id, s.attributes_json
            FROM read_parquet('{_sql_path(snapshot_root)}/statements/*.parquet') s
            JOIN read_parquet('{_sql_path(dataset_root)}/topology.parquet') t ON s.id = t.statement_id
            JOIN (VALUES {values}) AS mapping(group_id, split, group_hash) ON t.group_id = mapping.group_hash""",
            parameters,
        ).fetchall()
    finally:
        connection.close()
    return [ClinicalStatement(*row) for row in rows]


def load_candidate_objects(snapshot_root: Path) -> dict[TargetKind, tuple[str, ...]]:
    predicates = sorted(TARGET_KIND_BY_PREDICATE)
    placeholders = ", ".join("?" for _ in predicates)
    connection = duckdb.connect()
    try:
        connection.execute("SET threads=4")
        rows = connection.execute(
            f"""SELECT predicate, object FROM read_parquet('{_sql_path(snapshot_root)}/statements/*.parquet')
            WHERE predicate IN ({placeholders}) GROUP BY predicate, object""",
            predicates,
        ).fetchall()
    finally:
        connection.close()
    candidates: dict[TargetKind, set[str]] = {"phenotype": set(), "mutation": set()}
    for predicate, object_id in rows:
        candidates[TARGET_KIND_BY_PREDICATE[predicate]].add(object_id)
    return {kind: tuple(sorted(values)) for kind, values in candidates.items()}


def load_semantic_vectors(dataset_root: Path, entity_ids: Collection[str]) -> dict[str, np.ndarray]:
    """Read only requested node-name rows from the checksummed dense text store."""
    identifiers = sorted(set(entity_ids))
    if not identifiers:
        return {}
    manifest = json.loads((dataset_root / "manifest.json").read_text())
    dense = manifest["features"]["dense"]
    placeholders = ", ".join("?" for _ in identifiers)
    connection = duckdb.connect()
    try:
        connection.execute("SET threads=4")
        entity_rows = connection.execute(
            f"SELECT id, idx FROM read_parquet('{_sql_path(dataset_root)}/entities.parquet') WHERE id IN ({placeholders})",
            identifiers,
        ).fetchall()
        by_index = {int(index): entity_id for entity_id, index in entity_rows}
        if set(by_index.values()) != set(identifiers):
            raise ValueError("semantic candidate is missing from dataset entities")
        indices = sorted(by_index)
        index_placeholders = ", ".join("?" for _ in indices)
        index_path = dataset_root / str(dense["index"]["path"])
        text_rows = connection.execute(
            f"""SELECT owner_index, row FROM read_parquet('{_sql_path(index_path)}')
            WHERE role = 'node_name' AND owner_index IN ({index_placeholders}) ORDER BY owner_index, row""",
            indices,
        ).fetchall()
    finally:
        connection.close()
    rows_by_index: dict[int, list[int]] = defaultdict(list)
    for owner_index, row in text_rows:
        rows_by_index[int(owner_index)].append(int(row))
    if set(rows_by_index) != set(indices):
        raise ValueError("semantic candidate is missing a node-name text row")
    parts = list(dense["parts"])
    starts = [int(part["row_start"]) for part in parts]
    if not starts or starts[0] != 0 or any(current <= previous for previous, current in pairwise(starts)):
        raise ValueError("dense text parts must have strictly increasing row_start values beginning at zero")
    vectors: dict[str, np.ndarray] = {}
    with ExitStack() as stack:
        handles: dict[int, Any] = {}
        for index in indices:
            rows: list[np.ndarray] = []
            for row in rows_by_index[index]:
                part_index = int(np.searchsorted(np.asarray(starts), row, side="right") - 1)
                if part_index < 0:
                    raise ValueError("semantic text row precedes the dense store")
                part = parts[part_index]
                offset = row - starts[part_index]
                if offset < 0 or offset >= int(part["shape"][0]):
                    raise ValueError("semantic text row is outside its dense part")
                if part_index not in handles:
                    handles[part_index] = stack.enter_context(
                        safe_open(dataset_root / str(part["path"]), framework="np")
                    )
                block = handles[part_index].get_slice(str(part["column"]))[offset : offset + 1]
                rows.append(np.asarray(block[0], dtype=np.float32))
            vectors[by_index[index]] = np.mean(np.stack(rows), axis=0, dtype=np.float32)
    return vectors


__all__ = [
    "MUTATION_PREDICATES",
    "PHENOTYPE_PREDICATE",
    "ClinicalStatement",
    "CooccurrenceRanker",
    "KernelProfileRanker",
    "NearestProfileRanker",
    "ProfileExample",
    "ProfileTarget",
    "SemanticGraph",
    "build_semantic_graph",
    "build_targets",
    "candidate_objects",
    "evaluate_masked_profiles",
    "load_candidate_objects",
    "load_clinical_statements",
    "load_semantic_vectors",
    "profile_examples",
    "profile_features",
    "semantic_profile_scores",
]
