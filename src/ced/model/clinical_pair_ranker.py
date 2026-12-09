"""A shared, listwise ranker over strictly masked clinical query evidence."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from ced.model.clinical_profile import (
    REFERENCE_SPLITS,
    TARGET_KIND_BY_PREDICATE,
    ClinicalStatement,
    ProfileTarget,
    TargetKind,
    build_targets,
)
from ced.model.clinical_query_graph import StatementEvent, TargetedGraph, build_statement_events

_CHANNELS = ("present", "absent", "mutation", "other", "applied", "treats", "treatment_other")
_SIGNALS = ("text_max", "text_mean", "path_out", "path_in", "path_bridge")
_FEATURE_NAMES = (
    *(f"{channel}_{signal}" for channel in _CHANNELS for signal in _SIGNALS),
    "ref_exact",
    "ref_text",
)
_PATH_COLUMNS = tuple(i for i, name in enumerate(_FEATURE_NAMES) if "_path_" in name)
_TREATMENT_CHANNELS = frozenset(_CHANNELS[-3:])
type _Token = tuple[str, str, str, str]
type _Context = frozenset[_Token]
type PairKey = tuple[str, TargetKind, str]


def _channel(event: StatementEvent) -> str:
    if event.predicate == "biolink:applied_to_treat":
        return "applied"
    if event.predicate == "biolink:treats":
        return "treats"
    if event.is_treatment:
        return "treatment_other"
    if event.absence:
        return "absent"
    kind = TARGET_KIND_BY_PREDICATE.get(event.predicate)
    if kind == "phenotype":
        return "present"
    if kind == "mutation":
        return "mutation"
    return "other"


def _group_rows(rows: Iterable[ClinicalStatement]) -> dict[str, list[ClinicalStatement]]:
    groups: dict[str, list[ClinicalStatement]] = defaultdict(list)
    for row in rows:
        if row.split not in REFERENCE_SPLITS or not row.group_id:
            raise ValueError("pair ranking requires non-test statements with clinical groups")
        group = groups[row.group_id]
        if group and (group[0].split, group[0].fold) != (row.split, row.fold):
            raise ValueError("pair queries require a consistent group split and fold")
        group.append(row)
    return dict(groups)


@dataclass(frozen=True)
class PairExamples:
    kind: TargetKind
    candidates: tuple[str, ...]
    targets: tuple[ProfileTarget, ...]
    features: np.ndarray
    prior: np.ndarray
    allowed: np.ndarray
    target_index: np.ndarray
    weights: np.ndarray

    @property
    def feature_names(self) -> tuple[str, ...]:
        return _FEATURE_NAMES

    def without_paths(self) -> PairExamples:
        features = self.features.copy()
        features[..., _PATH_COLUMNS] = 0.0
        return replace(self, features=features)


@dataclass(frozen=True)
class _Exemplar:
    group: str
    candidate: int
    context: _Context


class PairRanker:
    """Build fixed-layout features using only candidate data, masked context and the given reference partition."""

    def __init__(
        self,
        references: Sequence[ClinicalStatement],
        kind: TargetKind,
        candidates: Sequence[str],
        text: Mapping[str, np.ndarray],
        graph: TargetedGraph | None,
        *,
        denied_endpoints: Sequence[str] = (),
        exact_reference: bool = True,
        training_prior: bool = True,
    ) -> None:
        if kind not in {"mutation", "phenotype"}:
            raise ValueError("pair scoring supports phenotype and mutation only")
        if not candidates or len(candidates) != len(set(candidates)):
            raise ValueError("pair ranking requires nonempty, unique candidates")
        self.kind: TargetKind = kind
        self.candidates = tuple(candidates)
        self._candidate_index = {node: i for i, node in enumerate(self.candidates)}
        self._denied = frozenset(denied_endpoints)
        self._reference_rows = tuple(references)
        self._exact_reference = exact_reference
        self._training_prior = training_prior
        self._groups = _group_rows(references)
        self._counts = np.zeros(len(candidates), dtype=np.int64)
        self._exemplars: list[_Exemplar] = []
        self._contexts: dict[PairKey, _Context] = {}
        for target in self._targets(references):
            candidate = self._candidate_index[target.object]
            context = self._context(self._groups[target.group_id], target, without_treatment=False)
            self._counts[candidate] += 1
            self._contexts[target.group_id, target.kind, target.object] = context
            self._exemplars.append(_Exemplar(target.group_id, candidate, context))
        self._no_treatment_exemplars = tuple(
            replace(ref, context=frozenset(token for token in ref.context if token[0] not in _TREATMENT_CHANNELS))
            for ref in self._exemplars
        )
        self._text: dict[str, np.ndarray] = {}
        width = next(iter(text.values())).size if text else 0
        for node, vector in text.items():
            values = np.asarray(vector, dtype=np.float64)
            norm = np.linalg.norm(values)
            if values.ndim != 1 or values.size != width or not np.isfinite(norm):
                raise ValueError("pair text vectors must be finite and have one shared width")
            if norm > 0:
                self._text[node] = values / norm
        self._candidate_text = np.stack([self._text.get(node, np.zeros(width)) for node in self.candidates])
        # Related candidates share reference evidence softly, not through identity merging.
        similarity = self._candidate_text @ self._candidate_text.T
        self._text_transfer = np.clip((similarity - 0.5) / 0.5, 0.0, 1.0) ** 2
        np.fill_diagonal(self._text_transfer, 0.0)
        self._out: dict[str, set[str]] = defaultdict(set)
        self._incoming: dict[str, set[str]] = defaultdict(set)
        for source, _, destination, _ in () if graph is None else graph.triples:
            if source != destination and source not in self._denied and destination not in self._denied:
                self._out[source].add(destination)
                self._incoming[destination].add(source)
        self._adjacent = {
            node: self._out.get(node, set()) | self._incoming.get(node, set())
            for node in self._out.keys() | self._incoming.keys()
        }

    def _targets(self, rows: Sequence[ClinicalStatement]) -> tuple[ProfileTarget, ...]:
        targets = tuple(target for target in build_targets(rows) if target.kind == self.kind)
        if any(target.object not in self._candidate_index for target in targets):
            raise ValueError("pair target is missing from the fixed candidate catalog")
        return targets

    def _context(
        self,
        rows: Sequence[ClinicalStatement],
        target: ProfileTarget,
        *,
        without_treatment: bool,
        context_group: str | None = None,
    ) -> _Context:
        return frozenset(
            (channel, event.predicate, direction, endpoint)
            for event in build_statement_events(rows, target, context_group=context_group)
            if not (without_treatment and event.is_treatment)
            for channel in (_channel(event),)
            for direction, endpoint in (("subject", event.subject), ("object", event.object))
            if endpoint is not None and endpoint not in self._denied
        )

    def _features(self, context: _Context, excluded_group: str | None, *, without_treatment: bool) -> np.ndarray:
        matrix = np.zeros((len(self.candidates), len(_FEATURE_NAMES)), dtype=np.float64)
        for i, channel in enumerate(_CHANNELS):
            anchors = sorted({node for kind, _, _, node in context if kind == channel})
            text = [self._text[node] for node in anchors if node in self._text]
            offset = i * len(_SIGNALS)
            if text:
                similarity = np.maximum(0.0, self._candidate_text @ np.stack(text).T)
                matrix[:, offset] = similarity.max(axis=1)
                matrix[:, offset + 1] = similarity.mean(axis=1)
            for node in anchors:
                anchor_neighbors = self._adjacent.get(node)
                if not anchor_neighbors:
                    continue
                for candidate in sorted(anchor_neighbors):
                    if candidate in self._candidate_index:
                        col = self._candidate_index[candidate]
                        if node in self._out.get(candidate, ()):
                            matrix[col, offset + 2] = 1.0
                        if node in self._incoming.get(candidate, ()):
                            matrix[col, offset + 3] = 1.0
                bridge: dict[int, float] = defaultdict(float)
                for middle in sorted(anchor_neighbors):
                    adjacent = self._adjacent[middle]
                    for candidate in adjacent:
                        if candidate != node and (col := self._candidate_index.get(candidate)) is not None:
                            bridge[col] += 1.0 / math.log2(1 + len(adjacent))
                for col, support in bridge.items():
                    matrix[col, offset + 4] = max(matrix[col, offset + 4], min(1.0, support))
        transfer = np.zeros(len(self.candidates), dtype=np.float64)
        examples = self._no_treatment_exemplars if without_treatment else self._exemplars
        for ref in examples:
            if ref.group != excluded_group and (overlap := len(context & ref.context)):
                score = overlap / (len(context) + len(ref.context) - overlap)
                transfer[ref.candidate] = max(transfer[ref.candidate], score)
        matrix[:, -2] = transfer if self._exact_reference else 0.0
        matrix[:, -1] = (self._text_transfer * transfer).max(axis=1)
        return matrix

    def _examples(
        self,
        rows: Sequence[ClinicalStatement],
        *,
        training: bool,
        without_treatment: bool,
        context_groups: Mapping[str, str] | None = None,
        targets: Sequence[ProfileTarget] | None = None,
    ) -> PairExamples:
        groups = self._groups if training else _group_rows(rows)
        query_groups = _group_rows(rows)
        if not training and groups.keys() & self._groups.keys():
            raise ValueError("pair reference and evaluation groups overlap")
        targets = self._targets(rows) if targets is None else tuple(targets)
        counts = Counter(target.group_id for target in targets)
        positives: dict[str, set[int]] = defaultdict(set)
        for target in targets:
            positives[target.group_id].add(self._candidate_index[target.object])
        priors = {}
        for group, known in positives.items():
            frequency = (
                np.zeros(len(self.candidates), dtype=np.int64) if not self._training_prior else self._counts.copy()
            )
            # Label-derived features and offsets cannot see the training query's other positives.
            if training and self._training_prior:
                frequency[sorted(known)] -= 1
            priors[group] = np.log1p(frequency) / math.log1p(max(1, int(frequency.max())))
        matrix = np.empty((len(targets), len(self.candidates), len(_FEATURE_NAMES)), dtype=np.float64)
        prior = np.empty(matrix.shape[:2], dtype=np.float64)
        allowed = np.ones(matrix.shape[:2], dtype=np.bool_)
        target_index = np.empty(len(targets), dtype=np.int64)
        for index, target in enumerate(targets):
            key = (target.group_id, target.kind, target.object)
            group = target.group_id if context_groups is None else context_groups[target.group_id]
            context = (
                self._contexts[key]
                if training and key in self._contexts
                else self._context(
                    query_groups.get(group, []), target, without_treatment=without_treatment, context_group=group
                )
            )
            matrix[index] = self._features(
                context, target.group_id if training else None, without_treatment=without_treatment
            )
            column = self._candidate_index[target.object]
            prior[index] = priors[target.group_id]
            allowed[index, sorted(positives[target.group_id] - {column})] = False
            target_index[index] = column
        weights = np.asarray([1.0 / (len(counts) * counts[target.group_id]) for target in targets], dtype=np.float64)
        return PairExamples(self.kind, self.candidates, targets, matrix, prior, allowed, target_index, weights)

    def training_examples(
        self, rows: Sequence[ClinicalStatement] | None = None, *, targets: Sequence[ProfileTarget] | None = None
    ) -> PairExamples:
        return self._examples(
            self._reference_rows if rows is None else rows,
            training=True,
            without_treatment=False,
            targets=targets,
        )

    def examples(
        self,
        rows: Sequence[ClinicalStatement],
        *,
        without_treatment: bool = False,
        context_groups: Mapping[str, str] | None = None,
        targets: Sequence[ProfileTarget] | None = None,
    ) -> PairExamples:
        return self._examples(
            rows,
            training=False,
            without_treatment=without_treatment,
            context_groups=context_groups,
            targets=targets,
        )


@dataclass(frozen=True)
class FittedPairRanker:
    kind: TargetKind
    candidates: tuple[str, ...]
    coefficients: np.ndarray
    scale: np.ndarray
    loss: float
    iterations: int

    def score(self, examples: PairExamples) -> dict[PairKey, dict[str, float]]:
        if examples.kind != self.kind or examples.candidates != self.candidates:
            raise ValueError("pair examples do not match the fitted kind and candidate catalog")
        scores = examples.features @ (self.coefficients / self.scale)
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite residual pair scores")
        return {
            (target.group_id, target.kind, target.object): dict(zip(self.candidates, map(float, row), strict=True))
            for target, row in zip(examples.targets, scores, strict=True)
        }


def fit_pairs(examples: PairExamples, *, regularization: float = 0.1) -> FittedPairRanker:
    """Fit one group-balanced listwise log-loss; leave frequency outside the learned residual."""
    if not math.isfinite(regularization) or regularization <= 0:
        raise ValueError("pair regularization must be finite and positive")
    if not examples.targets:
        raise ValueError("pair fitting requires nonempty labeled reference examples")
    if not examples.allowed[np.arange(len(examples.targets)), examples.target_index].all():
        raise ValueError("pair target must be allowed by the known-positive mask")
    if not np.isfinite(examples.features).all() or not np.isfinite(examples.prior).all():
        raise ValueError("pair fitting requires finite features and prior")
    raw = examples.features[examples.allowed]
    scale = np.maximum(np.sqrt(np.mean(raw**2, axis=0)), 0.1)
    design = np.ascontiguousarray(examples.features / scale)
    n, c, d = design.shape
    flat = design.reshape(n * c, d)
    row = np.arange(n)

    def objective(coef: np.ndarray) -> tuple[float, np.ndarray]:
        logits = (flat @ coef).reshape(n, c) + examples.prior
        logits[~examples.allowed] = -np.inf
        normalizer = logsumexp(logits, axis=1)
        loss = float(np.dot(examples.weights, normalizer - logits[row, examples.target_index]))
        probability = np.exp(logits - normalizer[:, None])
        probability[row, examples.target_index] -= 1
        gradient = (probability * examples.weights.reshape(n, 1)).reshape(-1) @ flat
        return float(loss + 0.5 * regularization * (coef @ coef)), gradient + regularization * coef

    result = minimize(objective, np.zeros(d), method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-10})
    if not result.success or not math.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError(f"pair fit did not converge to a finite solution: {result.message}")
    return FittedPairRanker(examples.kind, examples.candidates, result.x, scale, float(result.fun), int(result.nit))
