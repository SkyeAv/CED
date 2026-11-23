"""Feature-based multitask masked-profile scorer with restartable deterministic training."""

from __future__ import annotations

import hashlib
import math
import multiprocessing as mp
import os
import random
import threading
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ced.acquisition.base import sha256_file
from ced.kg.records import canonical_json
from ced.model.clinical_context_features import (
    ClinicalContextFeatures,
    ContextFeatureConfig,
    build_context_features,
)
from ced.model.clinical_profile import (
    TARGET_KINDS,
    ClinicalStatement,
    ProfileTarget,
    TargetKind,
    build_targets,
    clinical_group_statements,
    object_side_features,
    profile_features,
    reference_rows,
    statement_is_masked,
)
from ced.model.clinical_representations import ClinicalRepresentations

EncoderSource = Literal["context_query", "profile_query", "background", "text", "background_text"]
HeadSharing = Literal["shared", "separate"]
NEURAL_TRAINING_PROTOCOL = "clinical_multitask_ce_v3"
_INITIALIZATION_LOCK = threading.Lock()


@dataclass(frozen=True)
class NeuralConfig:
    input_width: int
    hidden_width: int
    head_sharing: HeadSharing
    seed: int
    candidate_input_width: int | None = None
    epochs: int = 40
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    checkpoint_interval: int = 10
    negative_ratio: int | None = None

    def __post_init__(self) -> None:
        if self.input_width < 1 or self.hidden_width < 1:
            raise ValueError("neural input and hidden widths must be positive")
        if self.candidate_input_width is not None and self.candidate_input_width < 1:
            raise ValueError("neural candidate input width must be positive")
        if self.epochs < 1 or self.checkpoint_interval < 1:
            raise ValueError("epochs and checkpoint interval must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be positive and finite")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight decay must be nonnegative and finite")
        if self.negative_ratio is not None and self.negative_ratio < 1:
            raise ValueError("negative ratio must be positive when specified")

    @property
    def config_sha256(self) -> str:
        return hashlib.sha256(canonical_json(asdict(self)).encode()).hexdigest()


@dataclass(frozen=True)
class NeuralExample:
    target: ProfileTarget
    profile: np.ndarray
    candidates: np.ndarray
    candidate_ids: tuple[str, ...]
    allowed: np.ndarray
    target_index: int

    def __post_init__(self) -> None:
        if self.profile.ndim != 1 or self.candidates.ndim != 2:
            raise ValueError("neural profile and candidate tensors have invalid ranks")
        if self.candidates.shape[0] != len(self.candidate_ids) or self.candidates.shape[1] < 1:
            raise ValueError("neural candidate tensor is not aligned with its candidate identifiers")
        if len(set(self.candidate_ids)) != len(self.candidate_ids) or not self.candidate_ids:
            raise ValueError("neural candidate identifiers must be nonempty and unique")
        if self.allowed.shape != (len(self.candidate_ids),) or self.allowed.dtype != np.bool_:
            raise ValueError("neural candidate mask must be one boolean value per candidate")
        if not 0 <= self.target_index < len(self.candidate_ids):
            raise ValueError("neural target index is outside the candidate universe")
        if self.candidate_ids[self.target_index] != self.target.object or not self.allowed[self.target_index]:
            raise ValueError("neural target must remain in the allowed candidate universe")
        if not bool(np.isfinite(self.profile).all()) or not bool(np.isfinite(self.candidates).all()):
            raise ValueError("neural features must be finite")


@dataclass(frozen=True)
class PreparedExample:
    """Canonical masked features plus optional checksum-bound external representations."""

    target: ProfileTarget
    context_profile: np.ndarray
    profile_query: np.ndarray
    candidates: np.ndarray
    candidate_ids: tuple[str, ...]
    allowed: np.ndarray
    target_index: int
    masked_statement_ids: tuple[str, ...]
    background_profile: np.ndarray | None = None
    background_candidates: np.ndarray | None = None
    text_candidates: np.ndarray | None = None

    def for_source(self, source: EncoderSource) -> NeuralExample:
        profile = self.profile_query if source == "profile_query" else self.context_profile
        candidates = self.candidates
        if source in {"background", "background_text"}:
            if self.background_profile is None or self.background_candidates is None:
                raise ValueError("background encoder source requires its registered representation")
            profile = np.concatenate((profile, self.background_profile))
            candidates = np.concatenate((candidates, self.background_candidates), axis=1)
        if source in {"text", "background_text"}:
            if self.text_candidates is None:
                raise ValueError("text encoder source requires its registered representation")
            candidates = np.concatenate((candidates, self.text_candidates), axis=1)
        return NeuralExample(self.target, profile, candidates, self.candidate_ids, self.allowed, self.target_index)


@dataclass(frozen=True)
class TrainingResult:
    model: MultitaskProfileScorer
    history: tuple[float, ...]
    checkpoint_path: Path | None
    resumed_epoch: int
    complete: bool
    training_sha256: str


class MultitaskProfileScorer(nn.Module):
    """One shared profile encoder, per-kind scalar heads, and optional shared candidate projection."""

    def __init__(
        self,
        input_width: int,
        hidden_width: int,
        head_sharing: HeadSharing,
        candidate_input_width: int | None = None,
    ) -> None:
        super().__init__()
        if input_width < 1 or hidden_width < 1 or (candidate_input_width is not None and candidate_input_width < 1):
            raise ValueError("neural widths must be positive")
        if head_sharing not in {"shared", "separate"}:
            raise ValueError("head sharing must be shared or separate")
        self.input_width = input_width
        self.candidate_input_width = candidate_input_width or input_width
        self.hidden_width = hidden_width
        self.head_sharing = head_sharing
        self.profile_encoder = nn.Sequential(nn.Linear(input_width, hidden_width), nn.Tanh())
        if head_sharing == "shared":
            self.shared_candidate_encoder = nn.Sequential(
                nn.Linear(self.candidate_input_width, hidden_width), nn.Tanh()
            )
            self.candidate_encoders = None
        else:
            self.shared_candidate_encoder = None
            self.candidate_encoders = nn.ModuleDict(
                {
                    kind: nn.Sequential(nn.Linear(self.candidate_input_width, hidden_width), nn.Tanh())
                    for kind in TARGET_KINDS
                }
            )
        self.heads = nn.ModuleDict({kind: nn.Linear(hidden_width * 3, 1) for kind in TARGET_KINDS})

    @classmethod
    def parameter_count(
        cls, input_width: int, hidden_width: int, head_sharing: HeadSharing, candidate_input_width: int | None = None
    ) -> int:
        """Return the exact trainable-parameter count used for preregistered parsimony ties."""
        candidate_width = candidate_input_width if candidate_input_width is not None else input_width
        if min(input_width, hidden_width, candidate_width) < 1:
            raise ValueError("neural widths must be positive")
        if head_sharing not in {"shared", "separate"}:
            raise ValueError("head sharing must be shared or separate")
        candidate_encoders = 1 if head_sharing == "shared" else len(TARGET_KINDS)
        return (
            input_width * hidden_width
            + hidden_width
            + candidate_encoders * (candidate_width * hidden_width + hidden_width)
            + len(TARGET_KINDS) * (hidden_width * 3 + 1)
        )

    def _candidate(self, kind: TargetKind, values: torch.Tensor) -> torch.Tensor:
        if self.shared_candidate_encoder is not None:
            return self.shared_candidate_encoder(values)
        assert self.candidate_encoders is not None
        return self.candidate_encoders[kind](values)

    def forward(self, kind: TargetKind, profile: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """Score complete candidate matrices; no candidate-ID embedding excludes unseen objects."""
        if kind not in TARGET_KINDS:
            raise ValueError(f"unknown neural target kind: {kind}")
        if profile.ndim != 2 or candidates.ndim != 3:
            raise ValueError("neural forward expects [batch, width] and [batch, candidates, width]")
        if profile.shape[0] != candidates.shape[0] or profile.shape[1] != self.input_width:
            raise ValueError("neural profile and candidate batch dimensions are inconsistent")
        if candidates.shape[2] != self.candidate_input_width:
            raise ValueError("neural candidate width differs from the model candidate input width")
        encoded_profile = self.profile_encoder(profile)
        encoded_candidates = self._candidate(kind, candidates)
        expanded = encoded_profile[:, None, :].expand(-1, candidates.shape[1], -1)
        joined = torch.cat((expanded, encoded_candidates, expanded * encoded_candidates), dim=-1)
        return self.heads[kind](joined).squeeze(-1)


def _profile_tensor(
    statements: Sequence[ClinicalStatement], target: ProfileTarget, config: ContextFeatureConfig
) -> tuple[np.ndarray, tuple[str, ...]]:
    rows = clinical_group_statements(statements, target.group_id)
    tokens = frozenset(
        f"profile|{token}"
        for token in (profile_features(rows, target.group_id, target) | object_side_features(rows, target))
    )
    masked_ids = tuple(sorted(statement.statement_id for statement in rows if statement_is_masked(statement, target)))
    return ClinicalContextFeatures(config, tokens, (), masked_ids).tensor(), masked_ids


def _candidate_reference_index(
    statements: Sequence[ClinicalStatement],
) -> dict[str, list[ClinicalStatement]]:
    indexed: dict[str, list[ClinicalStatement]] = defaultdict(list)
    for statement in statements:
        indexed[statement.subject].append(statement)
        if statement.object != statement.subject:
            indexed[statement.object].append(statement)
    return indexed


def _prepare_target(
    target: ProfileTarget,
    selected_targets: Sequence[ProfileTarget],
    query_statements: Sequence[ClinicalStatement],
    reference_index: Mapping[str, Sequence[ClinicalStatement]],
    candidates: Mapping[TargetKind, Sequence[str]],
    config: ContextFeatureConfig,
    training: bool,
    publication_embeddings: Mapping[str, Sequence[float]] | None,
    representations: ClinicalRepresentations | None,
) -> PreparedExample:
    values = tuple(candidates[target.kind])
    if len(set(values)) != len(values) or target.object not in values:
        raise ValueError(f"target {target.object} is outside the {target.kind} candidate universe")
    feature_target = replace(target, fold=None) if training else target
    context = build_context_features(
        query_statements,
        feature_target,
        config,
        candidate=None,
        publication_embeddings=publication_embeddings,
    )
    profile, profile_masked_ids = _profile_tensor(query_statements, feature_target, config)
    background_profile = (
        representations.background.require([target.group_id])[0]
        if representations is not None and representations.background is not None
        else None
    )
    background_candidates = (
        representations.background.require(list(values))
        if representations is not None and representations.background is not None
        else None
    )
    text_candidates = (
        representations.text.require(list(values))
        if representations is not None and representations.text is not None
        else None
    )
    candidate_rows: list[np.ndarray] = []
    for candidate in values:
        encoded = build_context_features(
            query_statements,
            feature_target,
            config,
            reference_statements=reference_index.get(candidate, ()),
            candidate=candidate,
            publication_embeddings=publication_embeddings,
        )
        candidate_rows.append(encoded.tensor())
    known = {
        other.object
        for other in selected_targets
        if other.group_id == target.group_id and other.kind == target.kind and other.object != target.object
    }
    allowed = np.asarray([value not in known or value == target.object for value in values], dtype=np.bool_)
    return PreparedExample(
        target=target,
        context_profile=context.tensor(),
        profile_query=profile,
        candidates=np.stack(candidate_rows).astype(np.float32, copy=False),
        candidate_ids=values,
        allowed=allowed,
        target_index=values.index(target.object),
        masked_statement_ids=tuple(sorted(set(context.masked_statement_ids) | set(profile_masked_ids))),
        background_profile=background_profile,
        background_candidates=background_candidates,
        text_candidates=text_candidates,
    )


_FEATURE_WORKER_STATE: dict[str, Any] = {}


def _feature_worker_init(state: dict[str, Any]) -> None:
    _FEATURE_WORKER_STATE.clear()
    _FEATURE_WORKER_STATE.update(state)


def _feature_worker_prepare(target: ProfileTarget) -> PreparedExample:
    return _prepare_target(target, **_FEATURE_WORKER_STATE)


def prepare_neural_examples(
    query_statements: Sequence[ClinicalStatement],
    reference_statements: Sequence[ClinicalStatement],
    candidates: Mapping[TargetKind, Sequence[str]],
    config: ContextFeatureConfig,
    *,
    targets: Sequence[ProfileTarget] | None = None,
    training: bool = False,
    publication_embeddings: Mapping[str, Sequence[float]] | None = None,
    representations: ClinicalRepresentations | None = None,
    workers: int = 1,
) -> list[PreparedExample]:
    """Tensorize canonical masked targets; training labels come only from supplied reference rows."""
    if workers < 1:
        raise ValueError("neural feature workers must be positive")
    if any(statement.split == "test" for statement in (*query_statements, *reference_statements)):
        raise ValueError("neural feature preparation forbids final-test statements")
    if training and set(query_statements) != set(reference_statements):
        raise ValueError("neural training query rows must equal the permitted reference rows")
    selected_targets = sorted(
        list(targets) if targets is not None else build_targets(query_statements),
        key=lambda value: (value.group_id, value.kind, value.object, -1 if value.fold is None else value.fold),
    )
    state: dict[str, Any] = {
        "selected_targets": selected_targets,
        "query_statements": query_statements,
        "reference_index": _candidate_reference_index(reference_statements),
        "candidates": candidates,
        "config": config,
        "training": training,
        "publication_embeddings": publication_embeddings,
        "representations": representations,
    }
    if workers > 1 and selected_targets:
        # Spawn avoids forking a CUDA-initialized parent. Each worker receives all target identities
        # for known-positive filtering but only tensorizes its assigned targets.
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_feature_worker_init,
            initargs=(state,),
        ) as executor:
            return list(executor.map(_feature_worker_prepare, selected_targets, chunksize=1))
    return [_prepare_target(target, **state) for target in selected_targets]


def _examples_sha256(examples: Sequence[NeuralExample]) -> str:
    digest = hashlib.sha256()
    ordered = sorted(
        examples,
        key=lambda value: (
            value.target.group_id,
            value.target.kind,
            value.target.object,
            -1 if value.target.fold is None else value.target.fold,
        ),
    )
    for example in ordered:
        target = example.target
        identity = (
            target.group_id,
            target.split,
            target.kind,
            target.object,
            target.predicates,
            target.fold,
            example.candidate_ids,
        )
        digest.update(canonical_json(identity).encode())
        for array in (example.profile, example.candidates, example.allowed):
            contiguous = np.ascontiguousarray(array)
            digest.update(str(contiguous.dtype).encode())
            digest.update(canonical_json(contiguous.shape).encode())
            digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _seed_everything(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.default_generator.manual_seed(seed)
    if device.type == "cuda":
        # Seed only this worker's device; manual_seed/manual_seed_all would reset peer devices.
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def _batch(examples: Sequence[NeuralExample], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "profile": torch.from_numpy(np.stack([example.profile for example in examples])).to(device),
        "candidates": torch.from_numpy(np.stack([example.candidates for example in examples])).to(device),
        "allowed": torch.from_numpy(np.stack([example.allowed for example in examples])).to(device),
        "targets": torch.asarray([example.target_index for example in examples], dtype=torch.int64, device=device),
    }


def _sampled_allowed(
    examples: Sequence[NeuralExample],
    ratio: int,
    *,
    seed: int,
    epoch: int,
    training_sha256: str,
) -> np.ndarray:
    """Sample eligible negatives without replacement; targets and known-positive masks are immutable."""
    if ratio < 1 or not examples:
        raise ValueError("negative sampling requires a positive ratio and at least one example")
    if any(example.target.kind != examples[0].target.kind for example in examples):
        raise ValueError("negative sampling batches must contain one target kind")
    identity = f"{training_sha256}\0{seed}\0{epoch}\0{ratio}\0{examples[0].target.kind}"
    generator = np.random.default_rng(int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little"))
    sampled = np.stack([example.allowed for example in examples])
    for index, example in enumerate(examples):
        eligible = np.flatnonzero(example.allowed)
        negatives = eligible[eligible != example.target_index]
        count = min(ratio, len(negatives))
        chosen = generator.choice(negatives, size=count, replace=False) if count else np.asarray([], dtype=np.int64)
        sampled[index] = False
        sampled[index, example.target_index] = True
        sampled[index, chosen] = True
    return sampled


def _multitask_loss(
    model: MultitaskProfileScorer,
    batches: Mapping[TargetKind, dict[str, torch.Tensor]],
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for kind in TARGET_KINDS:
        batch = batches.get(kind)
        if batch is None:
            continue
        logits = model(kind, batch["profile"], batch["candidates"])
        masked = logits.masked_fill(~batch["allowed"], -torch.finfo(logits.dtype).max)
        losses.append(F.cross_entropy(masked, batch["targets"]))
    if not losses:
        raise ValueError("neural training requires at least one reference target")
    return torch.stack(losses).mean()


def _checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp-{os.getpid()}")
    torch.save(dict(payload), temporary)
    temporary.replace(path)
    checksum = path.with_suffix(f"{path.suffix}.sha256")
    temporary_checksum = checksum.with_suffix(f"{checksum.suffix}.tmp-{os.getpid()}")
    temporary_checksum.write_text(f"{sha256_file(path)}  {path.name}\n", encoding="utf-8")
    temporary_checksum.replace(checksum)


def _verify_checkpoint(path: Path) -> None:
    checksum = path.with_suffix(f"{path.suffix}.sha256")
    if not checksum.is_file():
        raise ValueError(f"neural checkpoint checksum is missing: {checksum}")
    expected = checksum.read_text(encoding="utf-8").split()[0]
    if sha256_file(path) != expected:
        raise ValueError(f"neural checkpoint checksum does not match: {path}")


def train_multitask(
    examples: Sequence[NeuralExample],
    config: NeuralConfig,
    *,
    device: str | torch.device = "cpu",
    checkpoint_path: Path | None = None,
    resume: bool = False,
    stop_after_epoch: int | None = None,
) -> TrainingResult:
    """Full-batch grouped multitask training; evaluation folds never drive optimization or stopping."""
    if resume and not checkpoint_path:
        raise ValueError("neural resume requires a checkpoint path")
    resolved = torch.device(device)
    stop = config.epochs if stop_after_epoch is None else stop_after_epoch
    if not 1 <= stop <= config.epochs:
        raise ValueError("stop_after_epoch must be within the configured training horizon")
    # Model initialization uses the process-wide torch generator. Serialize only this short
    # section; the full-batch training loop has no random operations and can run concurrently.
    with _INITIALIZATION_LOCK:
        _seed_everything(config.seed, resolved)
        model = MultitaskProfileScorer(
            config.input_width, config.hidden_width, config.head_sharing, config.candidate_input_width
        ).to(resolved)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    grouped: dict[TargetKind, list[NeuralExample]] = defaultdict(list)
    for example in examples:
        grouped[example.target.kind].append(example)
    ordered: dict[TargetKind, list[NeuralExample]] = {
        kind: sorted(values, key=lambda value: (value.target.group_id, value.target.object))
        for kind, values in grouped.items()
    }
    batches: dict[TargetKind, dict[str, torch.Tensor]] = {
        kind: _batch(values, resolved) for kind, values in ordered.items()
    }
    start = 0
    history: list[float] = []
    training_sha256 = _examples_sha256(examples)
    if resume:
        assert checkpoint_path is not None
        _verify_checkpoint(checkpoint_path)
        payload = torch.load(checkpoint_path, map_location=resolved, weights_only=False)
        if payload.get("schema_version") != 1 or payload.get("training_protocol") != NEURAL_TRAINING_PROTOCOL:
            raise ValueError("neural checkpoint training protocol does not match")
        if payload.get("config_sha256") != config.config_sha256:
            raise ValueError("neural checkpoint configuration does not match")
        if payload.get("training_sha256") != training_sha256:
            raise ValueError("neural checkpoint training data does not match")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start = int(payload["epoch"])
        history = [float(value) for value in payload["history"]]
        with _INITIALIZATION_LOCK:
            torch.set_rng_state(payload["torch_rng"].cpu())
            if resolved.type == "cuda" and payload.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(payload["cuda_rng"].cpu(), device=resolved)
        if start > stop or len(history) != start:
            raise ValueError("neural checkpoint epoch or history is inconsistent")
    for epoch in range(start + 1, stop + 1):
        optimizer.zero_grad(set_to_none=True)
        epoch_batches: dict[TargetKind, dict[str, torch.Tensor]] = batches
        if config.negative_ratio is not None:
            sampled_batches: dict[TargetKind, dict[str, torch.Tensor]] = {}
            for kind, batch in batches.items():
                sampled_allowed = _sampled_allowed(
                    ordered[kind],
                    config.negative_ratio,
                    seed=config.seed,
                    epoch=epoch,
                    training_sha256=training_sha256,
                )
                sampled_batches[kind] = batch | {"allowed": torch.from_numpy(sampled_allowed).to(resolved)}
            epoch_batches = sampled_batches
        loss = _multitask_loss(model, epoch_batches)
        value = float(loss.detach().cpu())
        if not math.isfinite(value):
            raise ValueError(f"nonfinite neural loss at epoch {epoch}")
        loss.backward()
        if not all(
            bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters() if parameter.grad is not None
        ):
            raise ValueError(f"nonfinite neural gradient at epoch {epoch}")
        optimizer.step()
        history.append(value)
        if checkpoint_path is not None and (epoch % config.checkpoint_interval == 0 or epoch == stop):
            _checkpoint(
                checkpoint_path,
                {
                    "schema_version": 1,
                    "training_protocol": NEURAL_TRAINING_PROTOCOL,
                    "epoch": epoch,
                    "configured_epochs": config.epochs,
                    "complete": epoch == config.epochs,
                    "config_sha256": config.config_sha256,
                    "training_sha256": training_sha256,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "history": history,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(resolved) if resolved.type == "cuda" else None,
                },
            )
    return TrainingResult(
        model,
        tuple(history),
        checkpoint_path,
        start,
        stop == config.epochs,
        training_sha256,
    )


@torch.no_grad()
def neural_score_overrides(
    models: Sequence[MultitaskProfileScorer],
    examples: Sequence[NeuralExample],
    *,
    device: str | torch.device = "cpu",
) -> dict[tuple[str, TargetKind, str], dict[str, float]]:
    """Average the preregistered seed ensemble before ranking, once per out-of-fold target."""
    if not models:
        raise ValueError("neural scoring requires at least one seed model")
    resolved = torch.device(device)
    output: dict[tuple[str, TargetKind, str], dict[str, float]] = {}
    grouped: dict[TargetKind, list[NeuralExample]] = defaultdict(list)
    for example in examples:
        grouped[example.target.kind].append(example)
    for kind, values in grouped.items():
        ordered_examples = sorted(values, key=lambda value: (value.target.group_id, value.target.object))
        batch = _batch(ordered_examples, resolved)
        ensemble = torch.zeros_like(batch["candidates"][:, :, 0], device=resolved)
        for model in models:
            model.to(resolved).eval()
            scores = model(kind, batch["profile"], batch["candidates"])
            if not bool(torch.isfinite(scores).all()):
                raise ValueError("neural scoring produced nonfinite values")
            ensemble += scores / len(models)
        for row, example in enumerate(ordered_examples):
            values_by_candidate = {
                candidate: float(score)
                for candidate, score in zip(example.candidate_ids, ensemble[row].cpu().numpy(), strict=True)
            }
            output[example.target.group_id, kind, example.target.object] = values_by_candidate
    return output


__all__ = [
    "EncoderSource",
    "HeadSharing",
    "MultitaskProfileScorer",
    "NeuralConfig",
    "NeuralExample",
    "PreparedExample",
    "TrainingResult",
    "neural_score_overrides",
    "prepare_neural_examples",
    "reference_rows",
    "train_multitask",
]
