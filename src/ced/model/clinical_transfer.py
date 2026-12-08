"""Fold-local masked-profile similarity transferred through candidate vectors."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from ced.model.clinical_profile import (
    REFERENCE_SPLITS,
    TARGET_KINDS,
    ClinicalStatement,
    ProfileScores,
    TargetKind,
    build_targets,
    profile_features,
    qualifier_items,
    reference_rows,
)


def _check_fold(statements: Sequence[ClinicalStatement], fold: int) -> None:
    if fold < 0:
        raise ValueError("transfer fold must be nonnegative")
    assignments: dict[str, tuple[str, int | None]] = {}
    for row in statements:
        if row.split not in REFERENCE_SPLITS or (row.split == "cv") != (row.fold is not None):
            raise ValueError("transfer accepts only consistent train and CV rows")
        if assignments.setdefault(row.group_id, (row.split, row.fold)) != (row.split, row.fold):
            raise ValueError(f"transfer group spans folds or splits: {row.group_id}")
    for row in statements:
        for key, value in qualifier_items(row):
            if key.rsplit(":", 1)[-1] != "population_context_qualifier":
                continue
            if assignments.get(value) != (row.split, row.fold):
                raise ValueError(f"transfer population qualifier crosses group splits or folds: {value}")


def _cosines(identifiers: Sequence[str], vectors: Mapping[str, np.ndarray]) -> np.ndarray:
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("transfer candidates must be nonempty and unique")
    if missing := sorted(set(identifiers) - vectors.keys()):
        raise ValueError(f"missing transfer vectors: {missing[:3]}")
    matrix = np.stack([vectors[value] for value in identifiers]).astype(np.float64, copy=False)
    if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
        raise ValueError("transfer vectors must be finite, nonempty vectors")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalized = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
    return np.clip(normalized @ normalized.T, 0.0, 1.0)


def profile_transfer_scores(
    statements: Sequence[ClinicalStatement],
    candidates: Mapping[TargetKind, Sequence[str]],
    vectors: Mapping[str, np.ndarray],
    *,
    fold: int,
    affinity_floor: float = 0.1,
) -> ProfileScores:
    """Transfer weighted train-profile affinity to all candidates, not only observed labels."""
    return profile_similarity_scores(
        statements, candidates, lambda _kind, ids: _cosines(ids, vectors), fold=fold, affinity_floor=affinity_floor
    )


def profile_similarity_scores(
    statements: Sequence[ClinicalStatement],
    candidates: Mapping[TargetKind, Sequence[str]],
    similarity: Callable[[TargetKind, Sequence[str]], np.ndarray],
    *,
    fold: int,
    affinity_floor: float = 0.1,
) -> ProfileScores:
    """Transfer one nonnegative candidate similarity matrix per kind through fold-local profiles."""
    if not 0 <= affinity_floor <= 1:
        raise ValueError("transfer affinity floor must be between zero and one")
    _check_fold(statements, fold)
    training = reference_rows(statements, train_split=None, fold=fold)
    evaluation = [row for row in statements if row.split == "cv" and row.fold == fold]
    if not training or not evaluation:
        raise ValueError("transfer requires both training and evaluation rows")
    train_targets = build_targets(training)
    queries = build_targets(evaluation)
    # Only group context is admitted. Target-specific exon/side features would expose the label.
    train_features = [profile_features(training, target.group_id, target) for target in train_targets]
    query_features = [profile_features(evaluation, target.group_id, target) for target in queries]
    document_frequency = Counter(feature for features in train_features for feature in features)
    idf = {
        feature: math.log((len(train_features) + 1) / (count + 1)) + 1 for feature, count in document_frequency.items()
    }
    kind_indices: dict[TargetKind, list[int]] = defaultdict(list)
    for index, target in enumerate(train_targets):
        kind_indices[target.kind].append(index)
    result: dict[tuple[str, TargetKind, str], dict[str, float]] = {}
    for kind in TARGET_KINDS:
        query_indices = [index for index, target in enumerate(queries) if target.kind == kind]
        if not query_indices:
            continue
        ids = tuple(candidates.get(kind, ()))
        positions = {value: index for index, value in enumerate(ids)}
        similarities = similarity(kind, ids)
        if similarities.shape != (len(ids), len(ids)) or not np.all((similarities >= 0) & (similarities <= 1)):
            raise ValueError(f"transfer similarities for {kind} must be square and in [0, 1]")
        references = kind_indices[kind]
        for target in (*(train_targets[index] for index in references), *(queries[index] for index in query_indices)):
            if target.object not in positions:
                raise ValueError(f"transfer target outside the {kind} candidate universe: {target.object}")
        # Sort columns even if unrelated input row order or hash randomization changes.
        used = sorted({feature for index in references for feature in train_features[index]})
        columns = {feature: index for index, feature in enumerate(used)}
        features = [
            *(train_features[index] for index in references),
            *(query_features[index] for index in query_indices),
        ]
        matrix = np.zeros((len(features), len(columns)), dtype=np.float64)
        for row, tokens in enumerate(features):
            for feature in tokens:
                if feature in columns:
                    matrix[row, columns[feature]] = idf[feature]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
        labels = [positions[train_targets[index].object] for index in references]
        if labels:
            affinity = np.clip(matrix[len(references) :] @ matrix[: len(references)].T, 0.0, 1.0)
            prior = Counter(labels)
            maximum = max(prior.values())
            floor = np.asarray([prior[label] / maximum for label in labels]) * affinity_floor
            weights = np.zeros((len(query_indices), len(ids)), dtype=np.float64)
            np.maximum.at(weights.T, labels, np.maximum(affinity, floor).T)
            scores = np.stack([(similarities * row).max(axis=1) for row in weights])
        else:
            scores = np.zeros((len(query_indices), len(ids)), dtype=np.float64)
        for index, values in zip(query_indices, scores, strict=True):
            target = queries[index]
            result[target.group_id, kind, target.object] = dict(zip(ids, map(float, values), strict=True))
    return result
