"""Leakage-safe masked affected-fraction targets and nearest-profile regression."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

from ced.model.clinical_census import FRACTION_EFFECT_TYPES, PHENOTYPE, fraction_compatible, statement_study_size
from ced.model.clinical_profile import ClinicalStatement, ProfileTarget, profile_features, reference_rows

FAMILY_PATTERN = re.compile(r"CED:Family_[1-9][0-9]*")


@dataclass(frozen=True)
class FractionTarget:
    group_id: str
    split: str
    object: str
    lineage: tuple[tuple[str, str], ...]
    value: float
    study_size: float
    effect_type: str
    fold: int | None
    statement_ids: tuple[str, ...]
    derived: bool = True

    @property
    def source_table(self) -> str:
        return self.lineage[0][0]

    @property
    def source_section(self) -> str:
        return self.lineage[0][1]

    @property
    def profile_target(self) -> ProfileTarget:
        return ProfileTarget(self.group_id, self.split, "phenotype", self.object, (PHENOTYPE,), self.fold)

    @property
    def affected_count(self) -> float:
        return self.value * self.study_size


@dataclass(frozen=True)
class _FractionExample:
    target: FractionTarget
    weights: dict[str, float]
    norm: float


def _attributes(statement: ClinicalStatement) -> dict[str, object]:
    try:
        value = json.loads(statement.attributes_json or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid attributes_json for {statement.statement_id}") from error
    if not isinstance(value, dict):
        raise ValueError(f"attributes_json must contain an object for {statement.statement_id}")
    return value


def _number(attributes: Mapping[str, object], field: str, statement_id: str) -> float | None:
    value = attributes.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"nonnumeric or negative {field} for {statement_id}")
    return float(value)


def build_fraction_targets(statements: Sequence[ClinicalStatement]) -> list[FractionTarget]:
    """Coalesce duplicate quantities across sections without merging distinct section values."""
    grouped: dict[tuple[str, str, str, str, str], tuple[float, float, str, int | None, set[str]]] = {}
    folds: dict[tuple[str, str, str], int | None] = {}
    for statement in statements:
        if statement.predicate != PHENOTYPE or not FAMILY_PATTERN.fullmatch(statement.group_id):
            continue
        attributes = _attributes(statement)
        effect = _number(attributes, "effect_size", statement.statement_id)
        study = statement_study_size(attributes, statement.statement_id)
        effect_type = attributes.get("effect_type")
        if effect_type is not None and not isinstance(effect_type, str):
            raise ValueError(f"non-string effect_type for {statement.statement_id}")
        if effect == 0:
            continue
        normalized_type = (effect_type or "").casefold()
        # Family tables historically label some reconstructed counts as odds ratios. Reuse the
        # census predicate; an incompatible odds ratio is never interpreted as a fraction.
        explicit_fraction = normalized_type in FRACTION_EFFECT_TYPES
        if effect is None or study is None or not (explicit_fraction or fraction_compatible(effect, study)):
            continue
        if study <= 0:
            raise ValueError(f"fraction study_size must be positive for {statement.statement_id}")
        if not 0 < effect <= 1:
            if explicit_fraction:
                raise ValueError(f"affected fraction is outside (0, 1] for {statement.statement_id}")
            continue
        fold_key = (statement.group_id, statement.split, statement.object)
        if fold_key in folds and folds[fold_key] != statement.fold:
            raise ValueError(f"conflicting CV folds for {statement.group_id}/{statement.object}")
        folds[fold_key] = statement.fold
        raw_table = attributes.get("ced_source_config")
        raw_section = attributes.get("ced_section_index")
        table = raw_table if isinstance(raw_table, str) else ""
        section = raw_section if isinstance(raw_section, str) else ""
        key = (statement.group_id, statement.split, statement.object, table, section)
        current = grouped.setdefault(key, (effect, study, normalized_type, statement.fold, set()))
        if current[:4] != (effect, study, normalized_type, statement.fold):
            raise ValueError(
                f"conflicting fraction targets for {statement.group_id}/{statement.object} "
                f"at {table or '<unknown>'} section {section or '<unknown>'}"
            )
        current[4].add(statement.statement_id)

    merged: dict[
        tuple[str, str, str, float, float, str, int | None],
        tuple[set[str], set[tuple[str, str]]],
    ] = {}
    for (group_id, split, object_id, table, section), (
        value,
        study,
        effect_type,
        fold,
        identifiers,
    ) in grouped.items():
        key = (group_id, split, object_id, value, study, effect_type, fold)
        all_identifiers, lineage = merged.setdefault(key, (set(), set()))
        all_identifiers.update(identifiers)
        lineage.add((table, section))

    targets: list[FractionTarget] = []
    ordered = sorted(merged, key=lambda key: (*key[:6], -1 if key[6] is None else key[6]))
    for group_id, split, object_id, value, study, effect_type, fold in ordered:
        identifiers, lineage = merged[(group_id, split, object_id, value, study, effect_type, fold)]
        targets.append(
            FractionTarget(
                group_id=group_id,
                split=split,
                object=object_id,
                lineage=tuple(sorted(lineage)),
                value=value,
                study_size=study,
                effect_type=effect_type,
                fold=fold,
                statement_ids=tuple(sorted(identifiers)),
            )
        )
    return targets


class MaskedFractionRegressor:
    """Weighted cosine neighbors over strictly masked family profiles."""

    def __init__(self, neighbors: int = 1) -> None:
        if neighbors < 1:
            raise ValueError("neighbors must be positive")
        self.neighbors = neighbors
        self._examples: list[_FractionExample] = []
        self._idf: dict[str, float] = {}
        self._default_idf = 1.0
        self.train_mean = 0.0
        self._fitted = False

    def fit(
        self,
        statements: Sequence[ClinicalStatement],
        *,
        train_split: str | None = "train",
        train_splits: Collection[str] | None = None,
        fold: int | None = None,
    ) -> Self:
        rows = reference_rows(statements, train_split=train_split, train_splits=train_splits, fold=fold)
        targets = build_fraction_targets(rows)
        if not targets:
            raise ValueError("masked fraction regression requires at least one train fraction target")
        profiles = [(target, profile_features(rows, target.group_id, target.profile_target)) for target in targets]
        frequencies = Counter(feature for _, features in profiles for feature in features)
        count = len(profiles)
        self._idf = {feature: math.log((count + 1) / (frequency + 1)) + 1 for feature, frequency in frequencies.items()}
        self._default_idf = math.log(count + 1) + 1
        self._examples = []
        for target, features in profiles:
            weights = {feature: self._idf[feature] for feature in features}
            norm = math.sqrt(sum(value * value for value in weights.values()))
            self._examples.append(_FractionExample(target, weights, norm))
        self.train_mean = math.fsum(target.value for target in targets) / len(targets)
        self._fitted = True
        return self

    @property
    def train_support(self) -> int:
        return len(self._examples)

    def predict(self, statements: Sequence[ClinicalStatement], target: FractionTarget) -> tuple[float, int, bool]:
        if not self._fitted:
            raise ValueError("masked fraction regressor is not fitted")
        features = profile_features(statements, target.group_id, target.profile_target)
        query = {feature: self._idf.get(feature, self._default_idf) for feature in features}
        query_norm = math.sqrt(sum(value * value for value in query.values()))
        similarities: list[tuple[float, float]] = []
        for example in self._examples:
            if not query_norm or not example.norm:
                similarity = 0.0
            else:
                smaller, larger = (
                    (query, example.weights) if len(query) < len(example.weights) else (example.weights, query)
                )
                intersection = sum(value * larger[feature] for feature, value in smaller.items() if feature in larger)
                similarity = intersection / (query_norm * example.norm)
            similarities.append((similarity, example.target.value))
        nearest = sorted(similarities, key=lambda item: -item[0])[: self.neighbors]
        positive = [(similarity, value) for similarity, value in nearest if similarity > 0]
        if not positive:
            return self.train_mean, len(features), True
        normalizer = math.fsum(similarity for similarity, _ in positive)
        prediction = math.fsum(similarity * value for similarity, value in positive) / normalizer
        return prediction, len(features), False


def _mae(errors: Sequence[float]) -> float:
    return math.fsum(errors) / len(errors)


def evaluate_masked_fractions(
    statements: Sequence[ClinicalStatement],
    *,
    split: str,
    fold: int | None = None,
    neighbors: int = 1,
    train_splits: Collection[str] | None = None,
) -> dict[str, Any]:
    """Evaluate fraction regression and its fold-specific train-mean baseline."""
    if split not in {"validation", "test", "cv"}:
        raise ValueError("masked-fraction split must be validation or test, or cv with a fold")
    if (split == "cv") != (fold is not None):
        raise ValueError("exactly CV evaluation requires a fold")
    evaluation_rows = [
        statement for statement in statements if statement.split == split and (fold is None or statement.fold == fold)
    ]
    targets = build_fraction_targets(evaluation_rows)
    if not targets:
        raise ValueError(f"no masked affected-fraction targets in {split}")
    reference_splits = (
        tuple(train_splits)
        if train_splits is not None
        else (("train",) if split == "validation" else ("train", "train_only", "cv"))
    )
    model = MaskedFractionRegressor(neighbors).fit(statements, train_splits=reference_splits, fold=fold)
    references = reference_rows(statements, train_splits=reference_splits, fold=fold)
    feature_rows = [*references, *evaluation_rows]
    predictions: list[dict[str, object]] = []
    errors: list[float] = []
    baseline_errors: list[float] = []
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for target in targets:
        prediction, feature_count, fallback = model.predict(feature_rows, target)
        error = abs(prediction - target.value)
        baseline_error = abs(model.train_mean - target.value)
        grouped[target.group_id].append((error, baseline_error))
        errors.append(error)
        baseline_errors.append(baseline_error)
        predictions.append(
            {
                "group_id": target.group_id,
                "object": target.object,
                "source_table": target.source_table,
                "source_section": target.source_section,
                "lineage": [list(item) for item in target.lineage],
                "split": target.split,
                "fold": target.fold,
                "value": target.value,
                "prediction": prediction,
                "train_mean_baseline": model.train_mean,
                "absolute_error": error,
                "baseline_absolute_error": baseline_error,
                "study_size": target.study_size,
                "effect_type": target.effect_type,
                "affected_count": target.affected_count,
                "derived": target.derived,
                "statement_ids": list(target.statement_ids),
                "profile_features": feature_count,
                "empty_profile": feature_count == 0,
                "train_mean_fallback": fallback,
            }
        )
    groups = {
        group: {
            "support": len(values),
            "mae": _mae([value[0] for value in values]),
            "train_mean_baseline_mae": _mae([value[1] for value in values]),
        }
        for group, values in sorted(grouped.items())
    }
    return {
        "protocol": "masked_affected_fraction",
        "split": split,
        "fold": fold,
        "reference_splits": list(reference_splits),
        "neighbors": neighbors,
        "metrics": {
            "support": len(targets),
            "train_support": model.train_support,
            "mae": _mae(errors),
            "train_mean_baseline_mae": _mae(baseline_errors),
            "group_mean_mae": _mae([_mae([pair[0] for pair in values]) for values in grouped.values()]),
            "empty_profile_support": sum(bool(prediction["empty_profile"]) for prediction in predictions),
            "train_mean_fallback_support": sum(bool(prediction["train_mean_fallback"]) for prediction in predictions),
            "groups": groups,
        },
        "predictions": predictions,
    }


__all__ = [
    "FractionTarget",
    "MaskedFractionRegressor",
    "build_fraction_targets",
    "evaluate_masked_fractions",
]
