"""Leakage-safe masked-profile baselines for clinical phenotypes and mutations.

The fully cold-group evaluation remains in ``evaluation.py``. This module implements a separate
protocol: one group/kind/object is masked, all other structured statements for that group remain
available, and only train groups provide labeled reference profiles.
"""

from __future__ import annotations

import json
import math
import re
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

from ced.acquisition.base import sha256_file
from ced.config.models import duckdb_threads
from ced.model.clinical_census import PHENOTYPE, TREATMENT, predicate_registry
from ced.model.clinical_groups import family_group_hash, load_clinical_group_index
from ced.model.clinical_split import ClinicalSplitManifest, load_frozen_manifest, read_test_groups_guarded

PHENOTYPE_PREDICATE = PHENOTYPE
type TargetKind = Literal["phenotype", "mutation", "treatment", "location"]
type ProfileScores = Mapping[tuple[str, TargetKind, str], Mapping[str, float]]
TARGET_KINDS: tuple[TargetKind, ...] = ("mutation", "phenotype", "treatment", "location")
# Rankable group-target kinds come from the census predicate registry, never a local table.
REGISTRY = predicate_registry()
TARGET_KIND_BY_PREDICATE: dict[str, TargetKind] = {
    predicate: entry.target_kind
    for predicate, entry in REGISTRY.items()
    if entry.rankable and entry.target_kind is not None
}
TARGET_PREDICATE_BY_KIND: dict[TargetKind, frozenset[str]] = {
    kind: frozenset(predicate for predicate, value in TARGET_KIND_BY_PREDICATE.items() if value == kind)
    for kind in TARGET_KINDS
}
MUTATION_PREDICATES = TARGET_PREDICATE_BY_KIND["mutation"]
# Census semantics: applied_to_treat names its target in the subject position (treatment applied_to_treat CED).
SUBJECT_TARGET_KINDS = frozenset({"treatment"})
REFERENCE_SPLITS = frozenset({"train", "train_only", "cv"})


@dataclass(frozen=True)
class ClinicalStatement:
    group_id: str
    split: str
    subject: str
    predicate: str
    object: str
    statement_id: str
    attributes_json: str = "{}"
    qualifiers_json: str = "{}"
    fold: int | None = None


@dataclass(frozen=True)
class ProfileTarget:
    group_id: str
    split: str
    kind: TargetKind
    object: str
    predicates: tuple[str, ...]
    fold: int | None = None


@dataclass(frozen=True)
class ProfileExample:
    target: ProfileTarget
    features: frozenset[str]
    object_features: frozenset[str] = frozenset()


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
    tie_block_size: int | None = None


ABSENCE_PREDICATES = frozenset(
    predicate for predicate, entry in REGISTRY.items() if entry.absence_semantics == "observed_zero_effect_size"
)
CLINICAL_GROUP_PATTERN = re.compile(r"CED:(?:Family_[1-9][0-9]*|Case_Report_PMC[0-9]+)")


def _qualifier_values(statement: ClinicalStatement) -> frozenset[str]:
    try:
        payload = json.loads(statement.qualifiers_json or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid qualifiers_json for {statement.statement_id}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"qualifiers_json must contain an object for {statement.statement_id}")
    values: set[str] = set()

    def collect(value: object) -> None:
        if isinstance(value, str):
            values.add(value)
        elif isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)

    collect(payload)
    return frozenset(values)


def qualifier_items(statement: ClinicalStatement) -> frozenset[tuple[str, str]]:
    """Flatten scalar qualifier values with their typed keys for feature providers."""
    try:
        payload = json.loads(statement.qualifiers_json or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid qualifiers_json for {statement.statement_id}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"qualifiers_json must contain an object for {statement.statement_id}")
    items: set[tuple[str, str]] = set()

    def collect(key: str, value: object) -> None:
        if isinstance(value, str):
            items.add((key, value))
        elif isinstance(value, bool):
            items.add((key, "true" if value else "false"))
        elif isinstance(value, int | float) and math.isfinite(value):
            items.add((key, str(value)))
        elif isinstance(value, list):
            for item in value:
                collect(key, item)
        elif isinstance(value, dict):
            for child_key, item in value.items():
                collect(f"{key}.{child_key}" if key else child_key, item)

    for key, value in payload.items():
        collect(key, value)
    return frozenset(items)


def _qualifier_groups(statement: ClinicalStatement) -> frozenset[str]:
    """Return only explicit clinical population qualifiers, never arbitrary labels."""
    try:
        payload = json.loads(statement.qualifiers_json or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid qualifiers_json for {statement.statement_id}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"qualifiers_json must contain an object for {statement.statement_id}")
    groups: set[str] = set()
    for key, value in payload.items():
        if key != "population_context_qualifier" and not key.endswith(":population_context_qualifier"):
            continue
        values = value if isinstance(value, list) else [value]
        for item in values:
            if isinstance(item, str) and CLINICAL_GROUP_PATTERN.fullmatch(item):
                groups.add(item)
    return frozenset(groups)


def _target_object(statement: ClinicalStatement) -> str:
    """Resolve the target object per census semantics: subject for treatment, object otherwise."""
    if TARGET_KIND_BY_PREDICATE.get(statement.predicate) in SUBJECT_TARGET_KINDS:
        return statement.subject
    return statement.object


def _observed_zero(statement: ClinicalStatement) -> bool:
    if statement.predicate not in ABSENCE_PREDICATES:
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
    """Build canonical four-kind units; qualifier treatment rows are the only treatment targets."""
    grouped: dict[tuple[str, str, TargetKind, str], tuple[set[str], int | None]] = {}
    for statement in statements:
        kind = TARGET_KIND_BY_PREDICATE.get(statement.predicate)
        if kind is None or _observed_zero(statement):
            continue
        if kind == "treatment":
            groups = _qualifier_groups(statement)
            if not groups:
                # Legacy unqualified treatment statements are context, not target labels.
                continue
            if statement.group_id and statement.group_id not in groups:
                raise ValueError(f"treatment group and population qualifier disagree: {statement.statement_id}")
        else:
            if not statement.group_id:
                raise ValueError(f"clinical statement has no group: {statement.statement_id}")
            groups = frozenset({statement.group_id})
        for group_id in sorted(groups):
            key = (group_id, statement.split, kind, _target_object(statement))
            predicates, fold = grouped.setdefault(key, (set(), statement.fold))
            if fold != statement.fold:
                raise ValueError(f"target appears in conflicting CV folds: {group_id}/{kind}/{key[3]}")
            predicates.add(statement.predicate)
    return [ProfileTarget(*key, tuple(sorted(predicates)), fold) for key, (predicates, fold) in sorted(grouped.items())]


def statement_is_masked(statement: ClinicalStatement, masked: ProfileTarget) -> bool:
    """Canonical strict (group, object) mask used by every clinical feature source."""
    if masked.object in {statement.subject, statement.object}:
        return True
    if masked.kind == "treatment" and masked.group_id in _qualifier_groups(statement):
        return masked.object in _qualifier_values(statement)
    return False


def object_side_features(statements: Iterable[ClinicalStatement], masked: ProfileTarget) -> frozenset[str]:
    """Expose only allowed object-side exon context, never the masked target predicate."""
    if masked.kind not in {"mutation", "location"}:
        return frozenset()
    features: set[str] = set()
    for statement in statements:
        if statement.predicate != "biolink:located_in":
            continue
        if statement.subject == masked.object and statement.object != masked.object:
            features.add(f"object|{statement.predicate}|{statement.object}")
        elif statement.object == masked.object and statement.subject != masked.object:
            features.add(f"object|{statement.predicate}|{statement.subject}")
    return frozenset(features)


def profile_features(
    statements: Iterable[ClinicalStatement], group_id: str, masked: ProfileTarget | None = None
) -> frozenset[str]:
    """Build strictly masked group features; object-side exon context is handled separately."""
    features: set[str] = set()
    for statement in statements:
        if statement.group_id != group_id and group_id not in _qualifier_groups(statement):
            continue
        if masked is not None and statement_is_masked(statement, masked):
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


def statement_in_group(statement: ClinicalStatement, group_id: str) -> bool:
    return statement.group_id == group_id or group_id in _qualifier_groups(statement)


def clinical_group_statements(statements: Iterable[ClinicalStatement], group_id: str) -> list[ClinicalStatement]:
    """Return direct and explicitly population-qualified rows for one clinical group."""
    return [statement for statement in statements if statement_in_group(statement, group_id)]


def _by_group(statements: Iterable[ClinicalStatement]) -> dict[str, list[ClinicalStatement]]:
    grouped: dict[str, list[ClinicalStatement]] = defaultdict(list)
    for statement in statements:
        groups = {statement.group_id} if statement.group_id else set()
        groups.update(_qualifier_groups(statement))
        for group_id in groups:
            grouped[group_id].append(statement)
    return grouped


def profile_examples(
    statements: Sequence[ClinicalStatement], split: str, *, fold: int | None = None
) -> list[ProfileExample]:
    rows = [
        statement for statement in statements if statement.split == split and (fold is None or statement.fold == fold)
    ]
    return _masked_examples(rows, fold=fold)


def _masked_examples(rows: Sequence[ClinicalStatement], *, fold: int | None = None) -> list[ProfileExample]:
    """Masked-profile examples from exactly the given rows, without split filtering."""
    grouped = _by_group(rows)
    examples: list[ProfileExample] = []
    for target in build_targets(rows):
        if fold is not None and target.fold != fold:
            continue
        features = profile_features(grouped[target.group_id], target.group_id, target)
        object_features = object_side_features(grouped[target.group_id], target)
        examples.append(ProfileExample(target, features | object_features, object_features))
    return examples


def typed_candidate_objects(object_types: Mapping[str, Collection[str]]) -> dict[TargetKind, tuple[str, ...]]:
    """Build complete graph-object vocabularies from node categories, not target associations."""
    candidates: dict[TargetKind, tuple[str, ...]] = {}
    for kind in TARGET_KINDS:
        candidate_types = {
            entry.candidate_type
            for entry in REGISTRY.values()
            if entry.target_kind == kind and entry.rankable and entry.candidate_type is not None
        }
        if len(candidate_types) != 1:
            raise ValueError(f"candidate type registry is incomplete for {kind}")
        candidate_type = next(iter(candidate_types))
        candidates[kind] = tuple(
            sorted(node for node, categories in object_types.items() if candidate_type in categories)
        )
    return candidates


def candidate_objects(
    statements: Iterable[ClinicalStatement], *, object_types: Mapping[str, Collection[str]] | None = None
) -> dict[TargetKind, tuple[str, ...]]:
    """Legacy association-derived candidates, or strict typed candidates when node types are supplied.

    The legacy path intentionally retains observed-zero objects for sealed-candidate compatibility;
    they are absence features, never positive target units.
    """
    if object_types is not None:
        return typed_candidate_objects(object_types)
    candidates: dict[TargetKind, set[str]] = {kind: set() for kind in TARGET_KINDS}
    for statement in statements:
        kind = TARGET_KIND_BY_PREDICATE.get(statement.predicate)
        if kind is not None:
            if kind == "treatment" and not _qualifier_groups(statement):
                continue
            candidates[kind].add(_target_object(statement))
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


def reference_rows(
    statements: Sequence[ClinicalStatement],
    *,
    train_split: str | None = "train",
    train_splits: Collection[str] | None = None,
    fold: int | None = None,
) -> list[ClinicalStatement]:
    allowed = (
        set(train_splits)
        if train_splits is not None
        else ({train_split} if train_split is not None else set(REFERENCE_SPLITS))
    )
    if not allowed or not allowed <= REFERENCE_SPLITS:
        raise ValueError("reference rows must come from train, train_only, or cv splits")
    return [
        statement for statement in statements if statement.split in allowed and (fold is None or statement.fold != fold)
    ]


# Backward-compatible internal alias; new callers use the public reference_rows API.
_reference_rows = reference_rows


class NearestProfileRanker:
    """Weighted cosine to masked train profiles, with a train-frequency tie/prior option."""

    def __init__(self, neighbors: int = 1, frequency_weight: float = 0.0) -> None:
        if neighbors < 1:
            raise ValueError("neighbors must be positive")
        if frequency_weight < 0:
            raise ValueError("frequency_weight must be non-negative")
        self.neighbors = neighbors
        self.frequency_weight = frequency_weight
        self._references: dict[TargetKind, list[_Reference]] = {kind: [] for kind in TARGET_KINDS}
        self._frequencies: dict[TargetKind, Counter[str]] = {kind: Counter() for kind in TARGET_KINDS}
        self._idf: dict[str, float] = {}
        self._default_idf = 1.0
        self._fitted = False

    def fit(
        self,
        statements: Sequence[ClinicalStatement],
        *,
        train_split: str | None = "train",
        train_splits: Collection[str] | None = None,
        fold: int | None = None,
    ) -> Self:
        self._fitted = False
        self._references = {kind: [] for kind in TARGET_KINDS}
        self._frequencies = {kind: Counter() for kind in TARGET_KINDS}
        rows = _reference_rows(statements, train_split=train_split, train_splits=train_splits, fold=fold)
        examples = _masked_examples(rows)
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

    def fit(
        self,
        statements: Sequence[ClinicalStatement],
        *,
        train_split: str | None = "train",
        train_splits: Collection[str] | None = None,
        fold: int | None = None,
    ) -> Self:
        rows = _reference_rows(statements, train_split=train_split, train_splits=train_splits, fold=fold)
        examples = _masked_examples(rows)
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

    def fit(
        self,
        statements: Sequence[ClinicalStatement],
        *,
        train_split: str | None = "train",
        train_splits: Collection[str] | None = None,
        fold: int | None = None,
    ) -> Self:
        rows = _reference_rows(statements, train_split=train_split, train_splits=train_splits, fold=fold)
        targets = build_targets(rows)
        grouped: dict[tuple[TargetKind, str], set[str]] = defaultdict(set)
        for target in targets:
            grouped[target.kind, target.group_id].add(target.object)
        self._counts = {kind: Counter() for kind in TARGET_KINDS}
        self._pairs = {kind: Counter() for kind in TARGET_KINDS}
        self._groups = dict.fromkeys(TARGET_KINDS, 0)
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
    fold: int | None = None,
) -> dict[tuple[str, TargetKind, str], dict[str, float]]:
    """Score semantic similarity to other known objects, never to the masked target itself."""
    targets = build_targets(
        [statement for statement in statements if statement.split == split and (fold is None or statement.fold == fold)]
    )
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


def _rank_exact_ties(
    target: ProfileTarget,
    candidates: Sequence[str],
    known: frozenset[str],
    primary: Mapping[str, float],
    frequencies: Counter[str],
    ties: Mapping[str, float],
) -> tuple[int, int]:
    prefix = {value: (-primary.get(value, 0.0), -frequencies[value]) for value in candidates}
    eligible = [value for value in candidates if value == target.object or value not in known]
    ordered = sorted(eligible, key=lambda value: (*prefix[value], -ties[value], value))
    return ordered.index(target.object) + 1, sum(prefix[value] == prefix[target.object] for value in eligible)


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


def _optional_summary(ranks: Sequence[int]) -> dict[str, int | float] | None:
    return _summary(ranks) if ranks else None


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
    neural_scores: Mapping[tuple[str, TargetKind, str], Mapping[str, float]] | None = None,
    tie_break_scores: ProfileScores | None = None,
    semantic_graph: Mapping[TargetKind, SemanticGraph] | None = None,
    propagation_weight: float = 0.0,
    model_by_kind: Mapping[TargetKind, str] | None = None,
    group_sizes: Mapping[str, int] | None = None,
    fold: int | None = None,
    train_splits: Collection[str] | None = None,
) -> dict[str, Any]:
    """Evaluate one validation, final-test, or CV fold without reference leakage."""
    if split not in {"validation", "test", "cv"}:
        raise ValueError("masked-profile split must be validation or test, or cv with a fold")
    if split == "cv" and fold is None:
        raise ValueError("CV evaluation requires a fold")
    if split != "cv" and fold is not None:
        raise ValueError("fold is only valid for CV evaluation")
    if semantic_weight < 0:
        raise ValueError("semantic_weight must be non-negative")
    if not 0 <= propagation_weight <= 1:
        raise ValueError("propagation_weight must be between zero and one")
    methods = dict.fromkeys(TARGET_KINDS, "nearest") | dict(model_by_kind or {})
    if set(methods) - set(TARGET_KINDS):
        raise ValueError("masked-profile method keys must be registered target kinds")
    if set(methods.values()) - {"nearest", "cooccurrence", "kernel", "frequency", "neural"}:
        raise ValueError("masked-profile methods must be nearest, cooccurrence, kernel, frequency, or neural")
    target_rows = [
        statement for statement in statements if statement.split == split and (fold is None or statement.fold == fold)
    ]
    targets = build_targets(target_rows)
    if not targets:
        raise ValueError(f"no masked-profile targets in {split}")
    if tie_break_scores is not None:
        if any(methods[target.kind] not in {"frequency", "cooccurrence"} for target in targets):
            raise ValueError("tie-break scores require frequency or cooccurrence primary methods")
        if semantic_weight or propagation_weight:
            raise ValueError("tie-break ranking cannot combine semantic or propagation weights")
    propagation_kinds: set[TargetKind] = {target.kind for target in targets if methods[target.kind] != "frequency"}
    evaluated_kinds: set[TargetKind] = {target.kind for target in targets}
    for kind in evaluated_kinds:
        values = tuple(candidates.get(kind, ()))
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate candidates for {kind}")
        missing = {target.object for target in targets if target.kind == kind} - set(values)
        if missing:
            raise ValueError(f"incomplete candidate universe for {kind}: {sorted(missing)[:3]}")
    if propagation_weight:
        for kind in propagation_kinds:
            graph = (semantic_graph or {}).get(kind)
            if graph is None:
                raise ValueError(f"semantic graph is required for {kind} label propagation")
            if len(graph.ids) != len(candidates[kind]) or set(graph.ids) != set(candidates[kind]):
                raise ValueError(f"semantic graph must cover the exact {kind} candidate universe")
    reference_splits = (
        tuple(train_splits)
        if train_splits is not None
        else (("train",) if split == "validation" else ("train", "train_only", "cv"))
    )
    train = _reference_rows(statements, train_splits=reference_splits, fold=fold)
    feature_rows = [*train, *target_rows]
    grouped_statements = _by_group(feature_rows)
    train_targets = build_targets(train)
    reference_objects = {
        kind: {target.object for target in train_targets if target.kind == kind} for kind in TARGET_KINDS
    }
    frequencies = {
        kind: Counter(target.object for target in train_targets if target.kind == kind) for kind in TARGET_KINDS
    }
    fit_methods = {methods[kind] for kind in evaluated_kinds if frequencies[kind]}
    ranker = (
        NearestProfileRanker(neighbors, frequency_weight).fit(statements, train_splits=reference_splits, fold=fold)
        if "nearest" in fit_methods
        else None
    )
    cooccurrence = (
        CooccurrenceRanker().fit(statements, train_splits=reference_splits, fold=fold)
        if "cooccurrence" in fit_methods
        else None
    )
    kernel = (
        KernelProfileRanker(regularization).fit(statements, train_splits=reference_splits, fold=fold)
        if "kernel" in fit_methods
        else None
    )
    rows: dict[TargetKind, list[_RankedTarget]] = {kind: [] for kind in TARGET_KINDS}
    for target in targets:
        known = _known_objects(targets, target)
        features = profile_features(grouped_statements[target.group_id], target.group_id, target)
        features = features | object_side_features(grouped_statements[target.group_id], target)
        method = methods[target.kind]
        semantic = None
        if semantic_weight and method != "frequency":
            semantic = (semantic_scores or {}).get((target.group_id, target.kind, target.object))
            if semantic is None:
                raise ValueError(f"missing semantic scores for {target.group_id} {target.kind} {target.object}")
        values = candidates[target.kind]
        counts = frequencies[target.kind]
        baseline = _frequency_rank(target, counts, values, known)
        tie_block_size = None
        if tie_break_scores is not None:
            ties = tie_break_scores.get((target.group_id, target.kind, target.object))
            if ties is None:
                raise ValueError(f"missing tie-break scores for {target.group_id} {target.kind} {target.object}")
            if set(ties) != set(values):
                raise ValueError("tie-break scores must cover the complete candidate universe")
            if not all(math.isfinite(value) for value in ties.values()):
                raise ValueError("tie-break scores must be finite")
            if not counts:
                rank = baseline
            else:
                primary: Mapping[str, float] = {}
                if method == "cooccurrence":
                    assert cooccurrence is not None
                    primary = _with_frequency_prior(
                        cooccurrence.scores(target, known), counts, frequency_weight, values
                    )
                rank, tie_block_size = _rank_exact_ties(target, values, known, primary, counts, ties)
        elif not counts:
            rank = baseline
        elif method == "nearest":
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
        elif method in {"cooccurrence", "kernel", "neural"}:
            if method == "cooccurrence":
                assert cooccurrence is not None
                scores = cooccurrence.scores(target, known)
            elif method == "kernel":
                assert kernel is not None
                scores = kernel.scores(target.kind, features)
            else:
                supplied = (neural_scores or {}).get((target.group_id, target.kind, target.object))
                if supplied is None:
                    raise ValueError(f"missing neural scores for {target.group_id} {target.kind} {target.object}")
                if set(supplied) != set(candidates[target.kind]):
                    raise ValueError("neural scores must cover the complete candidate universe")
                if not all(math.isfinite(value) for value in supplied.values()):
                    raise ValueError("neural scores must be finite")
                scores = dict(supplied)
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
        rows[target.kind].append(_RankedTarget(target, rank, baseline, len(features), tie_block_size))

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
                    "empty_profile": row.feature_count == 0,
                    "fold": target.fold,
                    "seen_in_reference": target.object in reference_objects[kind],
                    "candidate_in_universe": target.object in candidates[kind],
                    **({"tie_block_size": row.tie_block_size} if row.tie_block_size is not None else {}),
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
            "candidate_coverage": float(np.mean([row.target.object in candidates[kind] for row in kind_rows])),
            "reference_support": sum(frequencies[kind].values()),
            "seen": _optional_summary([row.rank for row in kind_rows if row.target.object in reference_objects[kind]]),
            "unseen": _optional_summary(
                [row.rank for row in kind_rows if row.target.object not in reference_objects[kind]]
            ),
            "empty_profile_support": sum(row.feature_count == 0 for row in kind_rows),
            "metric_status": (
                "unsupported_small_candidate_universe"
                if len(candidates[kind]) < 10
                else "unsupported_no_fold_positives"
                if not frequencies[kind]
                else "supported"
            ),
            "groups": group_metrics,
            "group_mean": {
                key: float(np.mean([float(values[key]) for values in group_metrics.values()]))
                for key in ("mrr", "hits@1", "hits@3", "hits@10")
            },
            "family_weighted_mean": weighted,
            "family_weighting": "family_size" if group_sizes is not None else "target_count_fallback",
            "evaluated_groups": len(grouped),
        }
    unsupported = {
        kind: (
            "no_fold_positives"
            if kind not in evaluated_kinds
            else "small_candidate_universe"
            if len(candidates.get(kind, ())) < 10
            else "no_fold_training_positives"
            if not frequencies[kind]
            else None
        )
        for kind in TARGET_KINDS
    }
    return {
        "protocol": "masked_profile",
        "split": split,
        "fold": fold,
        "reference_splits": list(reference_splits),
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
            if kind in evaluated_kinds
        },
        "model_by_kind": methods,
        "unsupported": {kind: reason for kind, reason in unsupported.items() if reason is not None},
        "metrics": metrics,
        "predictions": detailed,
    }


def _sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def load_clinical_statements(
    dataset_root: Path,
    snapshot_root: Path,
    derived_root: Path,
    splits: Collection[str] | None = None,
    *,
    split_assignments: Mapping[str, tuple[str, int | None]] | None = None,
    protocol: str = "cold_group",
) -> list[ClinicalStatement]:
    """Load non-final-test rows; frozen masked-test rows require the sentinel-guarded wrapper."""
    return _load_clinical_statements(
        dataset_root,
        snapshot_root,
        derived_root,
        splits,
        split_assignments=split_assignments,
        protocol=protocol,
        allow_test=False,
    )


def _load_clinical_statements(
    dataset_root: Path,
    snapshot_root: Path,
    derived_root: Path,
    splits: Collection[str] | None = None,
    *,
    split_assignments: Mapping[str, tuple[str, int | None]] | None = None,
    protocol: str = "cold_group",
    allow_test: bool,
) -> list[ClinicalStatement]:
    """Internal query path; allow_test is enabled only after the frozen sentinel guard."""
    if protocol not in {"cold_group", "masked_profile"}:
        raise ValueError("clinical statement protocol must be cold_group or masked_profile")
    if (split_assignments is None) != (protocol == "cold_group"):
        raise ValueError("masked_profile requires split assignments; cold_group forbids them")
    try:
        _, document = load_clinical_group_index(derived_root)
    except FileNotFoundError as error:
        raise ValueError("clinical group index is missing; run build_clinical_group_index first") from error
    known_groups = {group.id for group in document.groups}
    assignments: dict[str, tuple[str, int | None]]
    if split_assignments is None:
        assignments = {group.id: (group.split, None) for group in document.groups}
    else:
        if set(split_assignments) != known_groups:
            raise ValueError("frozen split assignments do not exactly cover the clinical group index")
        assignments = dict(split_assignments)
    groups = [
        (group_id, split, fold)
        for group_id, (split, fold) in sorted(assignments.items())
        if splits is None or split in splits
    ]
    if not groups:
        raise ValueError("no clinical groups match the requested splits")
    if protocol == "masked_profile":
        for group_id, split, fold in groups:
            if split not in {"test", "cv", "train_only"}:
                raise ValueError(f"invalid frozen split for {group_id}: {split}")
            if split == "test" and not allow_test:
                raise ValueError("masked final-test reads require load_frozen_clinical_statements")
            if (split == "cv") != (fold is not None):
                raise ValueError(f"CV fold assignment is inconsistent for {group_id}")
    values = ", ".join("(?, ?, CAST(? AS INTEGER), ?)" for _ in groups)
    parameters: list[object] = []
    for group_id, split, fold in groups:
        parameters.extend((group_id, split, fold, family_group_hash(group_id)))
    connection = duckdb.connect(config={"threads": str(duckdb_threads()), "memory_limit": "4GB"})
    try:
        rows = connection.execute(
            f"""SELECT mapping.group_id, mapping.split, s.subject, s.predicate, s.object, s.id,
                s.attributes_json, s.qualifiers_json, mapping.fold
            FROM read_parquet('{_sql_path(snapshot_root)}/statements/*.parquet') s
            JOIN read_parquet('{_sql_path(dataset_root)}/topology.parquet') t ON s.id = t.statement_id
            JOIN (VALUES {values}) AS mapping(group_id, split, fold, group_hash) ON t.group_id = mapping.group_hash
            ORDER BY mapping.group_id, s.id""",
            parameters,
        ).fetchall()
    finally:
        connection.close()
    return [ClinicalStatement(*row) for row in rows]


def _validate_frozen_roots(
    dataset_root: Path,
    snapshot_root: Path,
    manifest: ClinicalSplitManifest,
) -> dict[str, tuple[str, int | None]]:
    dataset_document = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    snapshot_document = json.loads((snapshot_root / "manifest.json").read_text(encoding="utf-8"))
    if dataset_document.get("dataset_id") != manifest.dataset_id:
        raise ValueError("frozen split dataset id does not match the dataset root")
    if dataset_document.get("snapshot_id") != manifest.snapshot_id:
        raise ValueError("frozen split snapshot id does not match the dataset manifest")
    if snapshot_document.get("snapshot_hash") != manifest.snapshot_id:
        raise ValueError("frozen split snapshot id does not match the snapshot root")
    if sha256_file(dataset_root / "manifest.json") != manifest.dataset_manifest_sha256:
        raise ValueError("frozen split dataset manifest checksum does not match")
    if sha256_file(snapshot_root / "manifest.json") != manifest.snapshot_manifest_sha256:
        raise ValueError("frozen split snapshot manifest checksum does not match")
    return {entry.group: (entry.split, entry.fold) for entry in manifest.groups}


def load_frozen_clinical_statements(
    dataset_root: Path,
    snapshot_root: Path,
    derived_root: Path,
    manifest_path: Path,
    sentinel_path: Path,
    *,
    splits: Collection[str] = ("cv", "train_only"),
) -> list[ClinicalStatement]:
    """Load frozen CV/reference rows by default; guard every explicit final-test read."""
    manifest = load_frozen_manifest(manifest_path)
    assignments = _validate_frozen_roots(dataset_root, snapshot_root, manifest)
    _, group_index = load_clinical_group_index(derived_root)
    if group_index.dataset_id != manifest.dataset_id:
        raise ValueError("clinical group index belongs to a different dataset")
    requested = set(splits)
    if not requested or not requested <= {"test", "cv", "train_only"}:
        raise ValueError("frozen statement splits must be test, cv, or train_only")
    if "test" in requested:
        read_test_groups_guarded(sentinel_path, manifest, lambda _groups: None)
    return _load_clinical_statements(
        dataset_root,
        snapshot_root,
        derived_root,
        requested,
        split_assignments=assignments,
        protocol="masked_profile",
        allow_test=True,
    )


def load_candidate_objects(
    snapshot_root: Path,
    *,
    expected_snapshot_id: str | None = None,
    expected_manifest_sha256: str | None = None,
) -> dict[TargetKind, tuple[str, ...]]:
    """Return only distinct registry-typed candidate endpoints, bound to an optional snapshot identity."""
    if (expected_snapshot_id is None) != (expected_manifest_sha256 is None):
        raise ValueError("snapshot id and manifest checksum must be supplied together")
    if expected_snapshot_id is not None:
        document = json.loads((snapshot_root / "manifest.json").read_text(encoding="utf-8"))
        if document.get("snapshot_hash") != expected_snapshot_id:
            raise ValueError("candidate snapshot id does not match the frozen split")
        if sha256_file(snapshot_root / "manifest.json") != expected_manifest_sha256:
            raise ValueError("candidate snapshot manifest checksum does not match the frozen split")
    connection = duckdb.connect(config={"threads": str(duckdb_threads()), "memory_limit": "4GB"})
    predicates = sorted(TARGET_KIND_BY_PREDICATE)
    placeholders = ", ".join("?" for _ in predicates)
    try:
        rows = connection.execute(
            f"""SELECT DISTINCT predicate,
                CASE WHEN predicate = ? THEN subject ELSE object END AS object_id
            FROM read_parquet('{_sql_path(snapshot_root)}/statements/*.parquet')
            WHERE source_id = 'ced' AND predicate IN ({placeholders})""",
            [TREATMENT, *predicates],
        ).fetchall()
    finally:
        connection.close()
    candidates: dict[TargetKind, set[str]] = {kind: set() for kind in TARGET_KINDS}
    for predicate, object_id in rows:
        candidates[TARGET_KIND_BY_PREDICATE[predicate]].add(object_id)
    result: dict[TargetKind, tuple[str, ...]] = {kind: tuple(sorted(values)) for kind, values in candidates.items()}
    empty = [kind for kind in TARGET_KINDS if not result[kind]]
    if empty:
        raise ValueError(f"typed candidate universe is empty for: {empty}")
    return result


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
        connection.execute(f"SET threads={duckdb_threads()}")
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
    "TARGET_KINDS",
    "TARGET_KIND_BY_PREDICATE",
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
    "load_frozen_clinical_statements",
    "load_semantic_vectors",
    "object_side_features",
    "profile_examples",
    "profile_features",
    "reference_rows",
    "semantic_profile_scores",
    "typed_candidate_objects",
]
