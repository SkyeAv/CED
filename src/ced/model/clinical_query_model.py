"""Compact shared-feature relation encoder for strictly masked clinical queries."""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.kg.records import canonical_json
from ced.model.clinical_baselines import _metric, paired_difference_ci
from ced.model.clinical_profile import ClinicalStatement, ProfileTarget, TargetKind
from ced.model.clinical_query_graph import (
    EventNormalizer,
    TargetedGraph,
    build_statement_events,
    hash_features,
)

KINDS: tuple[TargetKind, ...] = ("phenotype", "mutation")
MODEL_METHODS = ("graph", "no_graph", "graph_no_treatment")
NO_GRAPH_ABLATION = "zero message passing; static text and graph degree/connectivity features retained"
type ScoreKey = tuple[str, TargetKind, str]
CATEGORIES = (
    "biolink:Gene",
    "biolink:SequenceVariant",
    "biolink:Disease",
    "biolink:PhenotypicFeature",
    "biolink:Drug",
    "biolink:SmallMolecule",
    "biolink:AnatomicalEntity",
    "biolink:Procedure",
    "biolink:Pathway",
)


@dataclass(frozen=True)
class GraphInput:
    nodes: tuple[str, ...]
    features: torch.Tensor
    source: torch.Tensor
    destination: torch.Tensor
    relation: torch.Tensor
    structural: torch.Tensor
    node_index: dict[str, int]

    def __post_init__(self) -> None:
        if not self.nodes or len(set(self.nodes)) != len(self.nodes):
            raise ValueError("graph input nodes must be unique")
        if self.features.ndim != 2 or self.features.shape[0] != len(self.nodes):
            raise ValueError("graph feature/node shape mismatch")
        if not (self.source.shape == self.destination.shape and self.source.shape[0] == self.relation.shape[0]):
            raise ValueError("graph directed-edge shapes differ")
        if self.structural.shape != (len(self.nodes),):
            raise ValueError("graph structural feature shape mismatch")


def build_graph_input(
    graph: TargetedGraph,
    text: Mapping[str, np.ndarray],
    categories: Mapping[str, Sequence[str]],
    candidates: Sequence[str],
    context_nodes: Sequence[str] = (),
) -> GraphInput:
    """Use static cached text plus shared structure; never create candidate-ID parameters."""
    text_width = next(iter(text.values())).shape[0]
    nodes = tuple(sorted(set(graph.nodes) | set(candidates) | set(context_nodes)))
    index = {identifier: position for position, identifier in enumerate(nodes)}
    degree = graph.degrees
    maximum = max(degree.values(), default=1)
    triples = sorted(graph.triples)
    namespaces = namespace_features(nodes)
    features = []
    for node, namespace in zip(nodes, namespaces, strict=True):
        features.append(
            np.concatenate(
                (
                    text.get(node, np.zeros(text_width, dtype=np.float32)),
                    namespace.numpy(),
                    np.asarray(
                        [
                            math.log1p(degree[node]) / math.log1p(maximum),
                            float(degree[node] > 0),
                            float(node in text),
                            float(node in candidates),
                            float(node in context_nodes),
                        ],
                        dtype=np.float32,
                    ),
                    np.asarray(
                        [float(category in categories.get(node, ())) for category in CATEGORIES], dtype=np.float32
                    ),
                )
            )
        )
    return GraphInput(
        nodes,
        torch.tensor(np.stack(features), dtype=torch.float32),
        torch.tensor([index[source] for source, _, _, _ in triples], dtype=torch.long),
        torch.tensor([index[object_id] for _, _, object_id, _ in triples], dtype=torch.long),
        torch.tensor(
            [
                hash_features((f"raw|{source}|{predicate}", f"reverse|{source}|{predicate}"), 32)
                for source, predicate, _, _ in triples
            ]
            if triples
            else [],
            dtype=torch.float32,
        ).reshape(len(triples), 32),
        torch.tensor([float(degree[node] > 0) for node in nodes], dtype=torch.float32),
        index,
    )


def namespace_features(identifiers: Sequence[str], width: int = 24) -> torch.Tensor:
    return torch.tensor(
        [hash_features((f"namespace|{identifier.partition(':')[0]}",), width) for identifier in identifiers]
    )


@dataclass(frozen=True)
class QueryBatch:
    targets: tuple[Any, ...]
    candidates: tuple[str, ...]
    features: torch.Tensor
    endpoints: torch.Tensor
    valid: torch.Tensor
    treatment: torch.Tensor
    reliability: torch.Tensor
    target_index: torch.Tensor
    allowed: torch.Tensor
    groups: tuple[str, ...]
    weights: torch.Tensor

    def __post_init__(self) -> None:
        if not self.targets or any(target.kind not in KINDS for target in self.targets):
            raise ValueError("query batches require supported target kinds")
        if len({target.kind for target in self.targets}) != 1:
            raise ValueError("one query batch must contain one kind")
        if not self.candidates or len(set(self.candidates)) != len(self.candidates):
            raise ValueError("query candidates must be unique and nonempty")
        expected = (len(self.targets), self.features.shape[1])
        for name in ("endpoints", "valid", "treatment", "reliability"):
            value = getattr(self, name)
            if value.shape[:2] != expected:
                raise ValueError(f"query tensor shape differs: {name}")
        if self.allowed.shape != (len(self.targets), len(self.candidates)):
            raise ValueError("query candidate mask shape differs")


def build_query_batch(
    rows: Sequence[ClinicalStatement],
    targets: Sequence[ProfileTarget],
    candidates: Sequence[str],
    graph: GraphInput,
    normalizer: EventNormalizer,
    *,
    context_groups: Mapping[str, str] | None = None,
) -> QueryBatch:
    events = [
        build_statement_events(
            rows, target, context_group=None if context_groups is None else context_groups[target.group_id]
        )
        for target in targets
    ]
    maximum = max(1, max((len(value) for value in events), default=0))
    width = normalizer.transform((math.nan,) * 4)
    features = np.zeros((len(targets), maximum, 64 + len(width)), dtype=np.float32)
    endpoints = np.full((len(targets), maximum, 2), -1, dtype=np.int64)
    valid = np.zeros((len(targets), maximum), dtype=bool)
    treatment = np.zeros_like(valid)
    reliability = np.zeros_like(features[:, :, 0])
    for row, values in enumerate(events):
        for column, event in enumerate(values):
            features[row, column] = (*event.features, *normalizer.transform(event.numeric))
            endpoints[row, column] = [
                graph.node_index[node] if node is not None and node in graph.node_index else -1
                for node in (event.subject, event.object)
            ]
            valid[row, column] = True
            treatment[row, column] = event.is_treatment
            reliability[row, column] = event.reliability
    known = {
        (target.group_id, target.kind): {
            other.object for other in targets if other.group_id == target.group_id and other.kind == target.kind
        }
        for target in targets
    }
    counts = defaultdict(int)
    for target in targets:
        counts[target.kind, target.group_id] += 1
    return QueryBatch(
        tuple(targets),
        tuple(candidates),
        torch.tensor(features),
        torch.tensor(endpoints),
        torch.tensor(valid),
        torch.tensor(treatment),
        torch.tensor(reliability),
        torch.tensor([candidates.index(target.object) for target in targets], dtype=torch.long),
        torch.tensor(
            [
                [node == target.object or node not in known[target.group_id, target.kind] for node in candidates]
                for target in targets
            ]
        ),
        tuple(target.group_id for target in targets),
        torch.tensor([1.0 / counts[target.kind, target.group_id] for target in targets], dtype=torch.float32),
    )


def dropout_valid(batch: QueryBatch, *, epoch: int, seed: int, probability: float) -> torch.Tensor:
    valid = batch.valid.clone()
    # Hash the same coordinates as the dense loop without a Python/Torch dispatch at every padded slot.
    threshold = int(probability * 2**64)
    for row, column in (batch.valid & batch.treatment).nonzero().tolist():
        target = batch.targets[row]
        digest = hashlib.sha256(f"{seed}\0{epoch}\0{target.group_id}\0{target.object}\0{column}".encode()).digest()
        valid[row, column] = int.from_bytes(digest[:8], "little") >= threshold
    return valid


class QueryScorer(nn.Module):
    def __init__(
        self, feature_width: int, hidden: int = 64, layers: int = 2, dropout: float = 0.1, relation_bases: int = 4
    ):
        super().__init__()
        if layers not in {0, 2} or hidden < 1 or relation_bases != 4 or not 0 <= dropout < 1:
            raise ValueError("unsupported query scorer architecture")
        self.layers = layers
        self.hidden_width = hidden
        self.node_projection = nn.Linear(feature_width, hidden)
        self.event_projection = nn.Linear(hidden + 72, hidden)
        self.attention = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)
        self.query_projection = nn.Linear(hidden * 2, hidden)
        self.heads = nn.ModuleDict(
            {kind: nn.Sequential(nn.Linear(hidden * 3 + 1, hidden), nn.Tanh(), nn.Linear(hidden, 1)) for kind in KINDS}
        )
        self.message = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.relation = nn.ModuleList([nn.Linear(32, relation_bases, bias=False) for _ in range(layers)])
        self.bases = nn.ParameterList([nn.Parameter(torch.randn(relation_bases, hidden) * 0.02) for _ in range(layers)])

    def encode_graph(self, graph: GraphInput) -> torch.Tensor:
        values = self.node_projection(graph.features)
        for layer, relation, bases in zip(self.message, self.relation, self.bases, strict=True):
            transformed = layer(values)
            forward_scale = 1.0 + relation(graph.relation) @ bases
            reverse_scale = 1.0 + relation(torch.roll(graph.relation, shifts=16, dims=1)) @ bases
            forward = transformed[graph.source] * forward_scale
            reverse = transformed[graph.destination] * reverse_scale
            aggregated = values.clone()
            aggregated.index_add_(0, graph.destination, forward)
            aggregated.index_add_(0, graph.source, reverse)
            degree = torch.zeros((values.shape[0], 1), dtype=values.dtype, device=values.device)
            degree.index_add_(0, graph.destination, torch.ones((graph.source.shape[0], 1), device=values.device))
            degree.index_add_(0, graph.source, torch.ones((graph.source.shape[0], 1), device=values.device))
            values = self.dropout(F.gelu(aggregated / (degree + 1.0).sqrt()))
        return values

    def query(self, nodes: torch.Tensor, batch: QueryBatch, valid: torch.Tensor | None = None) -> torch.Tensor:
        active = batch.valid if valid is None else valid
        safe = batch.endpoints.clamp_min(0)
        endpoints = nodes[safe]
        endpoints[batch.endpoints < 0] = 0.0
        endpoint = endpoints.mean(dim=2)
        hidden = F.gelu(self.event_projection(torch.cat((endpoint, batch.features), dim=2)))
        logits = self.attention(hidden).squeeze(-1) + 0.1 * batch.reliability.log1p()
        pooled = F.softmax(logits.masked_fill(~active, -torch.inf), dim=1)
        pooled = torch.where(active.any(dim=1, keepdim=True), pooled, torch.zeros_like(pooled))
        values = (hidden * pooled.unsqueeze(-1)).sum(dim=1)
        empty = (~active.any(dim=1)).to(hidden.dtype).unsqueeze(-1)
        return self.query_projection(torch.cat((values, empty.expand(-1, self.hidden_width)), dim=1))

    def forward(self, graph: GraphInput, batch: QueryBatch, *, valid: torch.Tensor | None = None) -> torch.Tensor:
        nodes = self.encode_graph(graph)
        query = self.query(nodes, batch, valid)
        kind = batch.targets[0].kind
        indices = torch.tensor([graph.node_index[node] for node in batch.candidates], device=nodes.device)
        candidates = nodes[indices]
        structural = graph.structural[indices].view(1, -1, 1)
        q = query.unsqueeze(1).expand(-1, candidates.shape[0], -1)
        c = candidates.unsqueeze(0).expand(q.shape[0], -1, -1)
        return self.heads[kind](torch.cat((q, c, q * c, structural.expand(q.shape[0], -1, -1)), dim=2)).squeeze(-1)


def graph_loss(logits: torch.Tensor, batch: QueryBatch) -> tuple[torch.Tensor, torch.Tensor]:
    losses = F.cross_entropy(logits.masked_fill(~batch.allowed, -torch.inf), batch.target_index, reduction="none")
    grouped = []
    for group in sorted(set(batch.groups)):
        indices = torch.tensor(
            [index for index, value in enumerate(batch.groups) if value == group], device=losses.device
        )
        grouped.append((losses[indices] * batch.weights[indices]).sum())
    return torch.stack(grouped).mean(), losses.detach()


def candidate_scores(scores: torch.Tensor, batch: QueryBatch) -> dict[ScoreKey, dict[str, float]]:
    values = scores.detach().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("non-finite query graph scores")
    return {
        (target.group_id, target.kind, target.object): dict(zip(batch.candidates, map(float, row), strict=True))
        for target, row in zip(batch.targets, values, strict=True)
    }


def point_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "support": len(rows),
        "groups": len({row["group_id"] for row in rows}),
        **{
            metric: float(np.mean([_metric(int(row["rank"]), metric) for row in rows])) if rows else None
            for metric in ("hits@1", "hits@3", "hits@10", "mrr")
        },
    }


def metric_rows(folds: Sequence[Mapping[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [dict(row) for fold in folds for row in fold["predictions"] if row["kind"] == kind]


def _difference(
    left: Sequence[Mapping[str, Any]],
    right: Sequence[Mapping[str, Any]],
    *,
    iterations: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    def key(row: Mapping[str, Any]) -> tuple[int, str, str, str]:
        return row["fold"], row["group_id"], row["kind"], row["object"]

    if not left and not right:
        return {
            "metrics": {
                metric: {"difference": None, "ci": None, "above_frequency": False, "below_frequency": False}
                for metric in ("hits@10", "mrr")
            },
            "confidence": confidence,
            "support": 0,
        }
    lookup = {key(row): row for row in right}
    if len(left) != len(right) or set(map(key, left)) != set(lookup):
        raise ValueError("paired prediction rows differ")
    return {
        "metrics": {
            metric: paired_difference_ci(
                [_metric(int(row["rank"]), metric) - _metric(int(lookup[key(row)]["rank"]), metric) for row in left],
                [str(row["group_id"]) for row in left],
                iterations=iterations,
                seed=seed,
                confidence=confidence,
            )
            for metric in ("hits@10", "mrr")
        },
        "confidence": confidence,
        "support": len(left),
    }


def registration_matches(existing: Mapping[str, Any], built: Mapping[str, Any]) -> bool:
    """Compare registrations after canonical JSON normalization (tuples serialize as arrays)."""
    return canonical_json(dict(existing)) == canonical_json(dict(built))


def ensemble_query_scores(
    score_groups: Mapping[tuple[str, int], Sequence[Mapping[ScoreKey, Mapping[str, float]]]],
    *,
    folds: Sequence[int],
    seed_count: int,
) -> dict[str, dict[ScoreKey, dict[str, float]]]:
    """Average raw scores within each fold; never compare fold-disjoint target keys."""
    expected = {(method, fold) for fold in folds for method in MODEL_METHODS}
    if set(score_groups) != expected or seed_count < 1:
        raise ValueError("incomplete fold/method score groups")
    ensemble: dict[str, dict[ScoreKey, dict[str, float]]] = defaultdict(dict)
    for (method, fold), entries in sorted(score_groups.items()):
        if len(entries) != seed_count:
            raise ValueError(f"incomplete seed scores for {method}/fold {fold}")
        keys = set(entries[0])
        if any(set(values) != keys for values in entries[1:]):
            raise ValueError("seed prediction keys differ within a fold")
        ensemble[method].update(
            {
                key: {
                    candidate: float(np.mean([values[key][candidate] for values in entries]))
                    for candidate in entries[0][key]
                }
                for key in sorted(keys)
            }
        )
    return dict(ensemble)


def _adoption_decision(
    metrics: Mapping[str, Mapping[str, Any]],
    primary: Mapping[str, Any],
    ablation: Mapping[str, Any],
    *,
    min_unseen_groups: int,
    max_overall_hits10_loss: float,
) -> bool:
    graph_overall = metrics["graph"]["family_weighted_hits@10"]
    frozen_overall = metrics["frozen"]["family_weighted_hits@10"]
    return bool(
        metrics["graph"]["unseen"]["groups"] >= min_unseen_groups
        and primary["metrics"]["hits@10"]["above_frequency"]
        and ablation["metrics"]["hits@10"]["above_frequency"]
        and graph_overall is not None
        and frozen_overall is not None
        and graph_overall >= frozen_overall - max_overall_hits10_loss
    )


def compare_methods(
    folds: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    iterations: int,
    seed: int,
    alpha: float,
    min_unseen_groups: int = 8,
    max_overall_hits10_loss: float = 0.02,
) -> dict[str, Any]:
    """Compute paired comparisons from evaluator ranks and frozen seen/unseen labels."""
    result = {}
    for kind in KINDS:
        methods = {name: metric_rows(folds[name], kind) for name in ("frozen", *MODEL_METHODS)}
        if any(len(rows) != len(methods["frozen"]) for rows in methods.values()):
            raise ValueError("incomplete OOF predictions")
        metrics = {}
        for method, rows in methods.items():
            weights = {row["group_id"]: row["family_size"] for row in rows}
            metrics[method] = {
                stratum: point_metrics(
                    [row for row in rows if stratum == "all" or (stratum == "seen") == bool(row["seen_in_reference"])]
                )
                for stratum in ("all", "seen", "unseen")
            }
            metrics[method].update(
                {
                    "covered": point_metrics([row for row in rows if row.get("candidate_has_edges")]),
                    "uncovered": point_metrics([row for row in rows if not row.get("candidate_has_edges")]),
                    "family_weighted_hits@10": (
                        sum(_metric(int(row["rank"]), "hits@10") * weights[row["group_id"]] for row in rows)
                        / sum(weights[row["group_id"]] for row in rows)
                        if rows
                        else None
                    ),
                    "group_mean_hits@10": (
                        float(
                            np.mean(
                                [
                                    np.mean(
                                        [
                                            _metric(int(item["rank"]), "hits@10")
                                            for item in rows
                                            if item["group_id"] == group
                                        ]
                                    )
                                    for group in weights
                                ]
                            )
                        )
                        if rows
                        else None
                    ),
                }
            )
        comparisons = {}
        for left_name, right_name in (("graph", "frozen"), ("graph", "no_graph"), ("graph_no_treatment", "graph")):
            for stratum in ("all", "unseen"):
                left = [row for row in methods[left_name] if stratum == "all" or not row["seen_in_reference"]]
                right = [row for row in methods[right_name] if stratum == "all" or not row["seen_in_reference"]]
                confidence = 1 - alpha / 4 if left_name == "graph" and stratum == "unseen" else 1 - alpha
                comparisons[f"{left_name}_vs_{right_name}/{stratum}"] = _difference(
                    left, right, iterations=iterations, seed=seed, confidence=confidence
                )
        primary, ablation = comparisons["graph_vs_frozen/unseen"], comparisons["graph_vs_no_graph/unseen"]
        adopted = _adoption_decision(
            metrics,
            primary,
            ablation,
            min_unseen_groups=min_unseen_groups,
            max_overall_hits10_loss=max_overall_hits10_loss,
        )
        result[kind] = {
            "metrics": metrics,
            "comparisons": comparisons,
            "adopted": adopted,
            "primary": "unseen_hits@10",
            "noninferiority_metric": "family_weighted_hits@10",
        }
    return result


@dataclass(frozen=True)
class TrainingResult:
    path: Path
    sha256: str
    epochs: int
    parameters: int
    minimum_finite_gradient: float
    maximum_finite_gradient: float
    losses: tuple[float, ...]
    resumed_from: Path | None


@dataclass
class FitState:
    epoch: int
    losses: list[float]
    minimum: float
    maximum: float


def train_query_scorer(
    model: QueryScorer,
    graph: GraphInput,
    batches: Sequence[QueryBatch],
    *,
    path: Path,
    epochs: int,
    seed: int,
    learning_rate: float,
    weight_decay: float,
    treatment_dropout: float,
    signature: str,
    resume: bool = False,
    checkpoint_interval: int = 100,
    stop_after: int | None = None,
) -> TrainingResult:
    """Fit only fold-training queries, with a checkpoint bound to data, code, and architecture."""
    if (
        epochs < 1
        or checkpoint_interval < 1
        or (stop_after is not None and not 1 <= stop_after <= epochs)
        or len({batch.targets[0].kind for batch in batches}) != len(KINDS)
    ):
        raise ValueError("query training requires a positive budget and both target heads")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    state = FitState(0, [], math.inf, 0.0)
    resumed_from = None
    checkpoint = path / "model.pt"

    def save() -> None:
        payload = {
            "protocol": "clinical_query_scorer_checkpoint_v1",
            "signature": signature,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "state": state.__dict__,
            "torch_rng": torch.get_rng_state(),
        }
        path.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(checkpoint)
        atomic_write_json(path / "history.json", {"signature": signature, **state.__dict__})

    if resume:
        resumed_from = checkpoint
        payload = torch.load(checkpoint, weights_only=False)
        if payload["protocol"] != "clinical_query_scorer_checkpoint_v1" or payload["signature"] != signature:
            raise ValueError("query checkpoint signature differs")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        torch.set_rng_state(payload["torch_rng"])
        values = payload["state"]
        state = FitState(
            int(values["epoch"]), list(values["losses"]), float(values["minimum"]), float(values["maximum"])
        )
        if state.epoch >= epochs:
            raise ValueError("query checkpoint already completed its budget")
    elif checkpoint.exists():
        raise FileExistsError(checkpoint)
    for epoch in range(state.epoch, epochs):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for batch in batches:
            valid = dropout_valid(batch, epoch=epoch, seed=seed, probability=treatment_dropout)
            loss, _ = graph_loss(model(graph, batch, valid=valid), batch)
            loss.backward()
            losses.append(loss.detach())
        gradients = [
            float(parameter.grad.abs().max()) for parameter in model.parameters() if parameter.grad is not None
        ]
        if (
            not gradients
            or not all(math.isfinite(value) for value in gradients)
            or any(not torch.isfinite(value) for value in losses)
        ):
            raise ValueError("non-finite query graph loss or gradient")
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        state.minimum = min(state.minimum, *gradients)
        state.maximum = max(state.maximum, *gradients)
        state.losses.append(float(torch.stack(losses).mean()))
        state.epoch = epoch + 1
        if state.epoch % checkpoint_interval == 0 or state.epoch == epochs or state.epoch == stop_after:
            save()
            print("QUERY_MODEL_PROGRESS", path.name, state.epoch, state.losses[-1], flush=True)
        if state.epoch == stop_after:
            break
    return TrainingResult(
        path,
        sha256_file(checkpoint),
        state.epoch,
        sum(parameter.numel() for parameter in model.parameters()),
        state.minimum,
        state.maximum,
        tuple(state.losses),
        resumed_from,
    )


def score_query_scorer(
    model: QueryScorer,
    graph: GraphInput,
    batches: Sequence[QueryBatch],
    *,
    checkpoint: Path,
    signature: str,
    without_treatment: bool = False,
) -> dict[ScoreKey, dict[str, float]]:
    payload = torch.load(checkpoint, weights_only=False)
    if payload["protocol"] != "clinical_query_scorer_checkpoint_v1" or payload["signature"] != signature:
        raise ValueError("query checkpoint signature differs")
    model.load_state_dict(payload["model"])
    model.eval()
    scores = {}
    with torch.inference_mode():
        for batch in batches:
            valid = batch.valid & ~batch.treatment if without_treatment else batch.valid
            scores.update(candidate_scores(model(graph, batch, valid=valid), batch))
    return scores
