from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import torch
from torch import nn

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.kg.records import canonical_json
from ced.model.clinical_background import canonical_statement_ids, statement_exclusion_hash
from ced.model.decoder import ComplexDecoder
from ced.model.dense_features import RandomProjectionProvider, SemanticFeatureProvider
from ced.model.encoder import RelationalAttentionEncoder
from ced.model.feature_index import FeatureIndex, load_feature_metadata
from ced.model.losses import AuxiliaryAttributeDecoder, auxiliary_loss, link_loss
from ced.model.message_opposites import augment_biolink_opposites
from ced.model.schemas import (
    GraphBatch,
    PublicationFeatureStore,
    SemanticFeatureStore,
    StatementAttributeStore,
    TensorRef,
    TrainingExample,
)
from ced.model.semantic import SemanticFeatureProvider as StatementSemanticFeatureProvider
from ced.model.statement_features import StatementAttributeProvider
from ced.model.topology import biolink_opposite_relation_ids, load_topology_config

Device = Literal["auto", "cpu", "cuda"]

# Encoder widths are part of run identity: a checkpoint restored into a model built
# with a different dimension would crash deep inside state_dict loading, or worse,
# silently misalign projections. Keep one pair of constants so build_model and the
# identity hash can never disagree.
MODEL_DIMENSION = 32
STATEMENT_DIMENSION = 16
DEFAULT_LEARNING_RATE = 1e-3


def persisted_edge_type_count(
    document: dict[str, Any], root: Path, *, arrays: dict[str, np.ndarray] | None = None
) -> int:
    """Validate and return the single edge-type vocabulary shared by training and evaluation."""
    count = document.get("edge_type_count")
    reference = document.get("tensors", {}).get("edge_type_id")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("edge type count must be a positive integer")
    if reference is None:
        raise ValueError("edge type tensor is missing from the dataset manifest")
    if arrays is None:
        arrays = {
            name: TensorRef.model_validate(document["tensors"][name]).load(root) for name in ("edge_type_id", "split")
        }
    train = arrays["split"] == 0
    if not np.any(train):
        raise ValueError("edge type metadata requires at least one training statement")
    observed = np.unique(arrays["edge_type_id"][train])
    if not np.array_equal(observed, np.arange(count, dtype=observed.dtype)):
        raise ValueError(f"edge type IDs do not form the declared contiguous vocabulary of size {count}")
    return count


class FeatureProvider(Protocol):
    def node_features(self, global_node_id: torch.Tensor) -> torch.Tensor: ...

    def statement_features(self, relation_id: torch.Tensor, statement_id: torch.Tensor) -> torch.Tensor: ...

    def reconstruction_loss(self, relation_id: torch.Tensor, statement_id: torch.Tensor) -> torch.Tensor | None: ...


class PublicationFeatureProvider(RandomProjectionProvider):
    """Add learned publication and evidence projections to random relation features."""

    publication_vectors: torch.Tensor
    publication_evidence: torch.Tensor

    def __init__(
        self,
        dimension: int,
        statement_dimension: int,
        relations: int,
        seed: int,
        publication_vectors: torch.Tensor,
        publication_evidence: torch.Tensor,
        base: FeatureProvider | None = None,
    ) -> None:
        super().__init__(dimension, statement_dimension, relations, seed)
        self.base = base
        if publication_vectors.dtype != torch.float32 or publication_vectors.ndim != 2:
            raise ValueError("publication vectors must be a float32 matrix")
        if publication_evidence.dtype != torch.float32 or publication_evidence.shape != (publication_vectors.shape[0],):
            raise ValueError("publication evidence must be one float32 value per statement")
        if not bool(torch.isfinite(publication_vectors).all()):
            raise ValueError("publication vectors contain nonfinite values")
        if not bool(torch.isfinite(publication_evidence).all()):
            raise ValueError("publication evidence contains nonfinite values")
        self.register_buffer("publication_vectors", publication_vectors, persistent=False)
        self.register_buffer("publication_evidence", publication_evidence, persistent=False)
        self.publication_projection = nn.Linear(publication_vectors.shape[1] + 1, statement_dimension, bias=False)

    def statement_features(self, relation_id: torch.Tensor, statement_id: torch.Tensor) -> torch.Tensor:
        base = (
            self.base.statement_features(relation_id, statement_id)
            if self.base is not None
            else super().statement_features(relation_id, statement_id)
        )
        features = torch.cat(
            (self.publication_vectors[statement_id], self.publication_evidence[statement_id, None]), dim=1
        )
        return base + self.publication_projection(features)

    def node_features(self, global_node_id: torch.Tensor) -> torch.Tensor:
        return (
            self.base.node_features(global_node_id) if self.base is not None else super().node_features(global_node_id)
        )

    def reconstruction_loss(self, relation_id: torch.Tensor, statement_id: torch.Tensor) -> torch.Tensor | None:
        return self.base.reconstruction_loss(relation_id, statement_id) if self.base is not None else None


class RelationalAutoencoder(nn.Module):
    def __init__(
        self,
        encoder: RelationalAttentionEncoder,
        decoder: ComplexDecoder,
        attributes: AuxiliaryAttributeDecoder,
        features: FeatureProvider,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.attributes = attributes
        self.features = features


def _load(reference: TensorRef | dict[str, Any], root: Path, device: torch.device) -> torch.Tensor:
    ref: TensorRef = reference if isinstance(reference, TensorRef) else TensorRef.model_validate(reference)
    return torch.from_numpy(ref.load(root).copy()).to(device)


TextStore = Literal["host_fp32", "device_fp16", "host_fp16"]


def resolve_device(device: Device) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_text_store(text_store: TextStore, device: torch.device) -> tuple[torch.dtype, torch.device]:
    """Resolve where the frozen dense text matrix lives and at what precision.

    ``host_fp32`` is the portable default: a multi-gigabyte lookup table in host memory with only
    the gathered rows moved per batch. ``device_fp16`` keeps the whole store in accelerator memory,
    which measured 4 ms per batch against 329 ms for the same gather from host memory. It requires
    roughly half the store's float32 size in free VRAM, so it is opt-in rather than automatic.
    """
    if text_store == "host_fp32":
        return torch.float32, torch.device("cpu")
    if text_store == "host_fp16":
        return torch.float16, torch.device("cpu")
    if text_store == "device_fp16":
        if device.type != "cuda":
            raise ValueError("text store placement device_fp16 requires a CUDA device")
        return torch.float16, device
    raise ValueError(f"unsupported text store placement: {text_store}")


def build_model(
    document: dict[str, Any],
    root: Path,
    edge_type_count: int,
    seed: int,
    *,
    text_dtype: torch.dtype | None = None,
    text_device: torch.device | str | None = None,
    excluded_statement_ids: Sequence[int] | None = None,
    include_publications: bool = True,
) -> RelationalAutoencoder:
    relation_count = document["relations"]
    counts, numeric = load_feature_metadata(root)
    torch.manual_seed(seed)
    encoder = RelationalAttentionEncoder(MODEL_DIMENSION, STATEMENT_DIMENSION, edge_type_count)
    decoder = ComplexDecoder(MODEL_DIMENSION, relation_count)
    attributes = AuxiliaryAttributeDecoder(MODEL_DIMENSION, counts, numeric)
    features: FeatureProvider
    if document.get("statement_attributes"):
        store = StatementAttributeStore.model_validate(document["statement_attributes"])
        features = StatementAttributeProvider(MODEL_DIMENSION, STATEMENT_DIMENSION, relation_count, seed, store, root)
    elif document.get("semantic"):
        store = SemanticFeatureStore.model_validate(document["semantic"])
        features = StatementSemanticFeatureProvider(
            MODEL_DIMENSION, STATEMENT_DIMENSION, relation_count, seed, store, root
        )
    else:
        features = RandomProjectionProvider(MODEL_DIMENSION, STATEMENT_DIMENSION, relation_count, seed)
    dense = document.get("features", {}).get("dense")
    if dense is not None:
        if dense.get("schema_version") != 1:
            raise ValueError("legacy dense features require re-running ced encode-text")
        features = SemanticFeatureProvider(
            document, root, seed, fallback=features, text_dtype=text_dtype, text_device=text_device
        )
    if document.get("publications") and include_publications:
        publication_store = PublicationFeatureStore.model_validate(document["publications"])
        if publication_store.statements != document["statements"]:
            raise ValueError("publication features and dataset statements are not aligned")
        features = PublicationFeatureProvider(
            MODEL_DIMENSION,
            STATEMENT_DIMENSION,
            relation_count,
            seed,
            torch.from_numpy(publication_store.vectors.load(root)),
            torch.from_numpy(publication_store.evidence.load(root)),
            base=features,
        )
    if excluded_statement_ids:
        provider: Any = features
        while provider is not None:
            setter = getattr(provider, "set_statement_exclusions", None)
            if setter is not None:
                setter(excluded_statement_ids)
            provider = getattr(provider, "base", None)
    return RelationalAutoencoder(encoder=encoder, decoder=decoder, attributes=attributes, features=features)


def config_hash(
    document: dict[str, Any],
    *,
    learning_rate: float,
    seed: int,
    auxiliary_weight: float,
    attribute_weight: float = 0.1,
    statement_exclusion_sha256: str | None = None,
    include_publications: bool = True,
    biolink_opposites_sha256: str | None = None,
) -> str:
    payload = {
        "dataset_id": document.get("dataset_id"),
        "snapshot_id": document.get("snapshot_id"),
        "learning_rate": learning_rate,
        "seed": seed,
        "dimension": MODEL_DIMENSION,
        "auxiliary_weight": auxiliary_weight,
        "publication_feature_key": (document.get("publications") or {}).get("feature_key")
        if include_publications
        else None,
        "model_version": 5,
    }
    if statement_exclusion_sha256 is not None:
        payload["statement_exclusion_sha256"] = statement_exclusion_sha256
    if not include_publications:
        payload["include_publications"] = False
    if biolink_opposites_sha256 is not None:
        payload["biolink_opposites_sha256"] = biolink_opposites_sha256
    if document.get("statement_attributes"):
        payload.update(
            model_version=5,
            attribute_weight=attribute_weight,
            statement_attributes=document["statement_attributes"],
        )
    dense = document.get("features", {}).get("dense")
    if dense is not None:
        payload["text_encoder"] = dense["encoder_key"]
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def _subsample(
    edge_index: torch.Tensor,
    relation_id: torch.Tensor,
    edge_type_id: torch.Tensor,
    statement_id: torch.Tensor,
    reduction: int,
    supervision: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically thin message-passing edges under CUDA memory pressure.

    Supervision statements always survive the modulo keep mask: the decoder
    scores them from their endpoints' states, so dropping them would turn the
    retry into a batch with no learnable signal. ``reduction <= 1`` is an
    identity transform.
    """
    if reduction <= 1:
        return edge_index, relation_id, edge_type_id, statement_id
    keep = torch.arange(edge_index.shape[1], device=edge_index.device) % reduction == 0
    keep |= torch.isin(statement_id, supervision)
    return edge_index[:, keep], relation_id[keep], edge_type_id[keep], statement_id[keep]


def _decoder_context(
    state: torch.Tensor,
    global_nodes: torch.Tensor,
    context_ids: torch.Tensor,
    stats: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Resolve global family entity IDs into sampled hidden states, masking what the graph lacks.

    A positive's family context entity is not guaranteed to be in the sampled neighborhood: the
    shard writer seeds sampling from the positive triple's endpoints and its negative-sample
    endpoints, and the context entity is a separate node that fanout may simply not reach. It used
    to raise here, which made every batch past the first few unusable and blocked training entirely.

    Masking is the behaviour the decoder was built for, not a fallback bolted on to dodge the error:
    ``context_projection`` is zero-initialised and ``context_mask`` gates its contribution per
    positive, so a masked row scores exactly as the unconditioned global model does. That is the
    designed degenerate case for "no qualifier evidence in this subgraph".

    It is deliberately not silent. Callers that pass ``stats`` get ``[required, missing]``
    accumulated in place, so the masked fraction is reported alongside the run metrics and can be
    judged rather than quietly weakening family conditioning.
    """
    valid = context_ids >= 0
    if not bool(valid.any()):
        return {}
    if global_nodes.numel() == 0:
        raise ValueError("family context requires sampled graph nodes")
    clamped = context_ids.clamp_min(0)
    positions = torch.searchsorted(global_nodes, clamped)
    gathered = positions.clamp_max(global_nodes.numel() - 1)
    matches = (positions < global_nodes.numel()) & (global_nodes[gathered] == clamped)
    if stats is not None:
        stats[0] += int(valid.sum())
        stats[1] += int((valid & ~matches).sum())
    # Only matched rows index a real state; masked rows keep the clamped index, which is in range by
    # construction, and the decoder multiplies their contribution by zero.
    return {"contexts": state[gathered], "context_mask": valid & matches}


def _supervision_mask(positive: torch.Tensor, unique_statements: torch.Tensor) -> torch.Tensor:
    """Boolean mask of supervision positives present in the sampled statement set.

    Shard-time injection plus the shard-writer guard make an empty survivor set
    data corruption: the batch would otherwise silently contribute zero loss and
    training would look healthy while supervision vanished. Raise instead of
    returning an all-false mask so the failure surfaces at the corrupt batch.
    The same mask selects the aligned negative rows.
    """
    selected = torch.isin(positive, unique_statements)
    if not bool(selected.any()):
        raise ValueError("training batch lost all supervision statements")
    return selected


def _owner_states(
    state: torch.Tensor, mapping_ids: torch.Tensor, owner_rows: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    positions = torch.searchsorted(mapping_ids, owner_rows.to(mapping_ids.device))
    del rows
    return state[positions]


def _auxiliary_tensors(
    features: FeatureIndex | None, state: torch.Tensor, global_nodes: torch.Tensor, statements: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    empty_long = torch.empty(0, dtype=torch.long, device=state.device)
    empty_float = torch.empty(0, dtype=torch.float32, device=state.device)
    empty_bool = torch.empty(0, dtype=torch.bool, device=state.device)
    if features is None or statements.numel() == 0:
        return state[:0], empty_long, empty_long, empty_long, empty_float, empty_bool
    statement_owners = features.statement_owner(statements)
    node_rows, node_fields, node_values = features.categorical_rows(global_nodes)
    statement_rows, statement_fields, statement_values = features.categorical_rows(statement_owners)
    categorical_fields = torch.cat((node_fields, statement_fields)).to(state.device)
    categorical_targets = torch.cat((node_values, statement_values)).to(state.device)
    categorical_states = torch.cat(
        (
            _owner_states(state, global_nodes, features.cat_owner[node_rows], node_rows),
            _owner_states(state, statements, features.cat_owner[statement_rows] - features.node_count, statement_rows),
        )
    )
    numeric_rows, numeric_fields, numeric_values, numeric_valid = features.numeric_rows(global_nodes)
    statement_numeric_rows, statement_numeric_fields, statement_numeric_values, statement_numeric_valid = (
        features.numeric_rows(statement_owners)
    )
    numeric_fields = torch.cat((numeric_fields, statement_numeric_fields)).to(state.device)
    numeric_values = torch.cat((numeric_values, statement_numeric_values)).to(state.device)
    numeric_valid = torch.cat((numeric_valid, statement_numeric_valid)).to(state.device)
    numeric_states = torch.cat(
        (
            _owner_states(state, global_nodes, features.num_owner[numeric_rows], numeric_rows),
            _owner_states(
                state,
                statements,
                features.num_owner[statement_numeric_rows] - features.node_count,
                statement_numeric_rows,
            ),
        )
    )
    return (
        torch.cat((categorical_states, numeric_states)),
        categorical_fields,
        categorical_targets,
        numeric_fields,
        numeric_values,
        numeric_valid,
    )


def _filter_statement_exclusions(
    edge_index: torch.Tensor,
    relation_id: torch.Tensor,
    edge_type_id: torch.Tensor,
    statement_id: torch.Tensor,
    positive_statement_id: torch.Tensor,
    excluded_statement_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if excluded_statement_ids is None or excluded_statement_ids.numel() == 0:
        positive_keep = torch.ones_like(positive_statement_id, dtype=torch.bool)
        return edge_index, relation_id, edge_type_id, statement_id, positive_statement_id, positive_keep
    excluded = excluded_statement_ids.to(statement_id.device)
    keep = ~torch.isin(statement_id, excluded)
    positive_keep = ~torch.isin(positive_statement_id, excluded)
    return (
        edge_index[:, keep],
        relation_id[keep],
        edge_type_id[keep],
        statement_id[keep],
        positive_statement_id[positive_keep],
        positive_keep,
    )


class _AllStatementsExcluded(Exception):
    """The sampled batch has no background supervision after whole-cohort exclusion."""


def train_step(
    model: RelationalAutoencoder,
    optimizer: torch.optim.Optimizer,
    root: Path,
    document: dict[str, Any],
    graph: GraphBatch,
    features: FeatureIndex | None,
    *,
    device: torch.device,
    auxiliary_weight: float,
    attribute_weight: float = 0.1,
    memory_reduction: int = 1,
    use_bf16: bool = False,
    context_stats: list[int] | None = None,
    excluded_statement_ids: torch.Tensor | None = None,
    opposite_relations: torch.Tensor | None = None,
) -> float:
    reset_feature_loss = getattr(model.features, "reset_autoencoder_loss", None)
    if callable(reset_feature_loss):
        reset_feature_loss()
    edge_index = _load(graph.edge_index, root, device)
    relation_id = _load(graph.relation_id, root, device)
    edge_type_id = _load(graph.edge_type_id, root, device)
    statement_id = _load(graph.statement_id, root, device)
    positive = _load(graph.positive_statement_id, root, device)
    global_nodes = _load(graph.global_node_id, root, device)
    positive_keep: torch.Tensor | None = None
    forbidden_edge_index: torch.Tensor | None = None
    forbidden_relations: torch.Tensor | None = None
    if excluded_statement_ids is not None:
        excluded = excluded_statement_ids.to(statement_id.device)
        excluded_messages = torch.isin(statement_id, excluded)
        forbidden_edge_index = edge_index[:, excluded_messages]
        forbidden_relations = relation_id[excluded_messages]
        edge_index, relation_id, edge_type_id, statement_id, positive, positive_keep = _filter_statement_exclusions(
            edge_index, relation_id, edge_type_id, statement_id, positive, excluded_statement_ids
        )
        if positive.numel() == 0:
            raise _AllStatementsExcluded
    if opposite_relations is not None:
        edge_index, relation_id, edge_type_id, statement_id = augment_biolink_opposites(
            edge_index,
            relation_id,
            edge_type_id,
            statement_id,
            opposite_relations,
            forbidden_edge_index=forbidden_edge_index,
            forbidden_relations=forbidden_relations,
        )
    unique_statements = torch.unique(statement_id)
    selected = _supervision_mask(positive, unique_statements)
    positive = positive[selected]
    positive_context_values = (
        _load(graph.positive_context_id, root, device) if graph.positive_context_id is not None else None
    )
    if positive_context_values is not None and positive_keep is not None:
        positive_context_values = positive_context_values[positive_keep]
    positive_context = (
        positive_context_values[selected]
        if positive_context_values is not None
        else torch.full((positive.numel(),), -1, dtype=torch.long, device=device)
    )
    positions = torch.searchsorted(unique_statements, positive)
    heads = edge_index[0, positions]
    tails = edge_index[1, positions]
    relations = relation_id[positions]
    negative_subject = _load(graph.negative.subject, root, device)
    negative_object = _load(graph.negative.object, root, device)
    negative_valid = _load(graph.negative.valid, root, device)
    if positive_keep is not None:
        negative_subject = negative_subject[positive_keep]
        negative_object = negative_object[positive_keep]
        negative_valid = negative_valid[positive_keep]
    negative_subject = negative_subject[selected]
    negative_object = negative_object[selected]
    negative_valid = negative_valid[selected]
    edge_index, relation_id, edge_type_id, statement_id = _subsample(
        edge_index, relation_id, edge_type_id, statement_id, memory_reduction, supervision=positive
    )
    context = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16 and device.type == "cuda"
        else torch.autocast(device.type, enabled=False)
    )
    with context:
        state = model.encoder(
            model.features.node_features(global_nodes),
            edge_index,
            edge_type_id,
            model.features.statement_features(relation_id, statement_id),
        )
        subjects = torch.searchsorted(global_nodes, negative_subject[negative_valid])
        objects = torch.searchsorted(global_nodes, negative_object[negative_valid])
        negative_relations = (
            relations[:, None].expand(-1, negative_subject.shape[1]).reshape(-1)[negative_valid.reshape(-1)]
        )
        negative_context = (
            positive_context[:, None].expand(-1, negative_subject.shape[1]).reshape(-1)[negative_valid.reshape(-1)]
        )
        positive_scores = model.decoder.score(
            state[heads],
            relations,
            state[tails],
            **_decoder_context(state, global_nodes, positive_context, context_stats),
        )
        negative_scores = model.decoder.score(
            state[subjects],
            negative_relations,
            state[objects],
            **_decoder_context(state, global_nodes, negative_context, context_stats),
        )
        scores = torch.cat((positive_scores, negative_scores))
        targets = torch.cat((torch.ones_like(positive_scores), torch.zeros_like(negative_scores)))
        loss = link_loss(scores, targets)
        reconstruction = model.features.reconstruction_loss(relations, positive)
        if reconstruction is not None:
            loss = loss + attribute_weight * reconstruction
        # Skip the auxiliary head entirely at zero weight rather than computing a term that is
        # multiplied by zero. It is not a rounding shortcut: the categorical heads materialise
        # logits for the whole category vocabulary across every selected row at once, which measured
        # 23.49 GiB on one production batch. That fits in host memory but not on a 16 GB
        # accelerator, so a zero weight that still allocated would make the head impossible to
        # disable on GPU.
        if features is not None and auxiliary_weight > 0:
            states, categorical_fields, categorical_targets, numeric_fields, numeric_values, numeric_valid = (
                _auxiliary_tensors(features, state, global_nodes, positive)
            )
            loss = loss + auxiliary_loss(
                model.attributes,
                states,
                categorical_fields,
                categorical_targets,
                numeric_fields,
                numeric_values,
                numeric_valid,
                weight=auxiliary_weight,
            )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    # Clip only what the optimizer manages, not ``model.parameters()``. The two norms are
    # identical -- ``clip_grad_norm_`` skips parameters whose ``grad is None``, and the optimizer
    # never updates them -- but the iteration cost is not: the auxiliary attribute decoder holds one
    # ``nn.Linear`` per categorical field, so ``model.parameters()`` yields 543,248 tensors against
    # 4,230 trainable ones. Measured on a production batch, clipping all of them cost 1.126 s versus
    # 0.013 s for the managed set, which was 45% of total step time.
    torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], 10)
    optimizer.step()
    return float(loss.detach())


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    checksum = path.parent / "checkpoint.sha256"
    checksum_temporary = checksum.with_suffix(".tmp")
    checksum_temporary.write_text(f"{sha256_file(path)}  {path.name}\n", encoding="utf-8")
    checksum_temporary.replace(checksum)
    atomic_write_json(
        path.parent / "checkpoint.json",
        {key: payload[key] for key in ("epoch", "cursor", "config_hash", "metrics", "device") if key in payload},
    )


def train_batches(
    root: Path,
    *,
    epochs: int = 1,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = 20261110,
    checkpoint_path: Path | None = None,
    device: Device = "auto",
    selected_indices: Sequence[int] | None = None,
    start_epoch: int = 0,
    start_cursor: int = 0,
    global_cursor: int | None = None,
    max_batches: int | None = None,
    checkpoint_every: int | None = None,
    auxiliary_weight: float = 0.1,
    attribute_weight: float = 0.1,
    edge_type_count: int | None = None,
    max_memory_reductions: int = 4,
    text_store: TextStore = "host_fp32",
    excluded_statement_ids: Sequence[int] | None = None,
    include_publications: bool = True,
    biolink_opposites: bool = False,
) -> dict[str, Any]:
    document = json.loads((root / "manifest.json").read_text())
    examples = [TrainingExample.model_validate(item) for item in document["batches"]]
    resolved_device = resolve_device(device)
    if attribute_weight < 0:
        raise ValueError("attribute weight must be nonnegative")
    persisted_count = persisted_edge_type_count(document, root)
    if edge_type_count is not None and edge_type_count != persisted_count:
        raise ValueError(f"planned edge type count {edge_type_count} differs from persisted count {persisted_count}")
    edge_type_count = persisted_count
    text_dtype, text_device = resolve_text_store(text_store, resolved_device)
    excluded = canonical_statement_ids(excluded_statement_ids or [])
    exclusion_sha256 = statement_exclusion_hash(excluded) if excluded else None
    excluded_tensor = torch.tensor(excluded, dtype=torch.int64, device=resolved_device)
    opposite = biolink_opposite_relation_ids(root) if biolink_opposites else None
    opposite_tensor = torch.from_numpy(opposite).to(resolved_device) if opposite is not None else None
    opposites_sha256 = load_topology_config().config_sha256 if biolink_opposites else None
    model = build_model(
        document,
        root,
        edge_type_count,
        seed,
        text_dtype=text_dtype,
        text_device=text_device,
        excluded_statement_ids=excluded,
        include_publications=include_publications,
    )
    # At zero auxiliary weight the attribute decoder is dead weight: train_step skips
    # _auxiliary_tensors, so its parameters receive no gradient and AdamW never updates them. It
    # holds 231M of the model's 234M parameters, so it must never be sent to the accelerator at all.
    # Moving the whole model and then moving it back still counts toward peak VRAM, because
    # max_memory_allocated records the high-water mark: measured 15,917 MiB transient versus
    # 14,415 MiB steady on a 16,384 MiB P100, which is the margin that decides whether an unusually
    # large batch survives. Place every submodule except the attribute decoder instead.
    keep_on_host = auxiliary_weight == 0
    for name, child in model.named_children():
        if not (keep_on_host and name == "attributes"):
            child.to(resolved_device)
    trainable = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and not (keep_on_host and name.startswith("attributes."))
    ]
    # fused AdamW is a CUDA-only kernel choice; the CPU path stays bitwise unchanged.
    optimizer = (
        torch.optim.AdamW(trainable, lr=learning_rate, fused=True)
        if resolved_device.type == "cuda"
        else torch.optim.AdamW(trainable, lr=learning_rate)
    )
    identity = config_hash(
        document,
        learning_rate=learning_rate,
        seed=seed,
        auxiliary_weight=auxiliary_weight,
        attribute_weight=attribute_weight,
        statement_exclusion_sha256=exclusion_sha256,
        include_publications=include_publications,
        biolink_opposites_sha256=opposites_sha256,
    )
    requested_start_epoch = start_epoch
    requested_start_cursor = start_cursor
    metrics: dict[str, Any] = {"loss": 0.0, "batches": 0.0}
    if exclusion_sha256 is not None:
        metrics.update(
            statement_exclusion_sha256=exclusion_sha256,
            excluded_statement_ids=len(excluded),
            excluded_batches=0,
        )
    if opposite is not None:
        metrics.update(
            biolink_opposites=True,
            biolink_opposites_sha256=opposites_sha256,
            mapped_opposite_relations=int((opposite >= 0).sum()),
        )
    total = 0.0
    trained = 0
    reductions = 0
    # Training time only. Callers that divide wall clock by batch count report a per-batch cost
    # inflated by model construction and store loading, which measured 275 s against 45 s of actual
    # training on a 40-batch run -- a 7x overstatement that would corrupt any throughput claim.
    # Initialised before the restore so a resumed run can carry the prior value forward.
    train_seconds = 0.0
    # Family-qualifier conditioning accounting: [positives needing a context, contexts the sampled
    # graph could not supply and were therefore masked]. Masking is reported, never silent.
    context_stats = [0, 0]
    start_epoch = requested_start_epoch
    start_cursor = 0
    restored: dict[str, Any] | None = None
    if checkpoint_path is not None and checkpoint_path.is_file():
        restored = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert restored is not None
        if restored.get("config_hash") != identity:
            raise ValueError("checkpoint configuration does not match requested run")
        model.load_state_dict(restored["state"])
        optimizer.load_state_dict(restored["optimizer"])
        metrics = dict(restored["metrics"])
        total = float(metrics.get("loss", 0.0)) * float(metrics.get("batches", 0.0))
        trained = int(metrics.get("batches", 0.0))
        reductions = int(metrics.get("reductions", 0.0))
        # Carry prior training time forward so ms/batch stays cumulative across a resume, matching
        # the already-cumulative loss and batch counters.
        train_seconds = float(metrics.get("train_seconds", 0.0))
        context_stats = [
            int(metrics.get("context_required", 0.0)),
            int(metrics.get("context_masked", 0.0)),
        ]
        if selected_indices is None:
            start_epoch = int(restored["epoch"])
            start_cursor = int(restored["cursor"])
        random.setstate(restored["rng"]["python"])
        numpy_state = restored["rng"]["numpy"]
        np.random.set_state(
            (
                numpy_state[0],
                np.asarray(numpy_state[1], dtype=np.uint32),
                int(numpy_state[2]),
                int(numpy_state[3]),
                float(numpy_state[4]),
            )
        )
        torch.set_rng_state(restored["rng"]["torch"])
    # The feature index exists only to feed the auxiliary attribute decoder, so at zero auxiliary
    # weight it is dead weight on the accelerator: building it cost 24.7 s and roughly 1.1 GiB of
    # VRAM on a production run that never read it.
    features = (
        FeatureIndex(root, document).to(resolved_device)
        if auxiliary_weight > 0 and document.get("features", {}).get("categorical")
        else None
    )
    use_bf16 = resolved_device.type == "cuda" and torch.cuda.get_device_capability(resolved_device)[0] >= 8
    all_indices = list(range(len(examples)))
    consumed = 0
    current_epoch = start_epoch
    current_cursor = start_cursor
    stop = False
    # Periodic saving is opt-in and restricted to the whole-dataset path. The grouped
    # ``selected_indices`` path already checkpoints per group and resumes through
    # ``global_cursor``, so an additional in-group save would desynchronise that accounting.
    periodic = checkpoint_every if (checkpoint_every and checkpoint_path and selected_indices is None) else None
    since_save = 0

    def save_now() -> None:
        """Persist resumable state atomically so an interrupted run loses at most ``periodic`` batches.

        A production epoch is tens of thousands of batches and many hours long, and the only
        failure modes on a shared workstation -- OOM on an unusually large batch, preemption,
        reboot -- are all unrecoverable without an intermediate checkpoint.
        """
        assert checkpoint_path is not None  # guaranteed by how ``periodic`` is derived
        numpy_state = np.random.get_state()
        _save_checkpoint(
            checkpoint_path,
            {
                "state": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": current_epoch,
                "cursor": current_cursor,
                "metrics": {
                    "loss": total / trained if trained else 0.0,
                    "batches": float(trained),
                    "epoch": float(current_epoch),
                    "cursor": float(current_cursor),
                    "consumed": float(consumed),
                    "reductions": float(reductions),
                    "context_required": float(context_stats[0]),
                    "context_masked": float(context_stats[1]),
                    **(
                        {
                            "statement_exclusion_sha256": exclusion_sha256,
                            "excluded_statement_ids": len(excluded),
                            "excluded_batches": int(metrics.get("excluded_batches", 0)),
                        }
                        if exclusion_sha256 is not None
                        else {}
                    ),
                    **({"include_publications": False} if not include_publications else {}),
                },
                "config_hash": identity,
                "rng": {
                    "python": random.getstate(),
                    "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
                    "torch": torch.get_rng_state(),
                },
                "device": str(resolved_device),
            },
        )

    def run_indices(indices: Sequence[int]) -> None:
        nonlocal consumed, current_cursor, stop, total, trained, reductions, since_save, train_seconds
        for index in indices:
            if max_batches is not None and consumed >= max_batches:
                stop = True
                return
            consumed += 1
            current_cursor += 1
            example = examples[index]
            if example.split != "train":
                continue
            reduction = 1
            batch_started = time.perf_counter()
            while True:
                try:
                    loss = train_step(
                        model,
                        optimizer,
                        root,
                        document,
                        example.graph,
                        features,
                        device=resolved_device,
                        auxiliary_weight=auxiliary_weight,
                        attribute_weight=attribute_weight,
                        memory_reduction=reduction,
                        use_bf16=use_bf16,
                        context_stats=context_stats,
                        excluded_statement_ids=excluded_tensor if excluded else None,
                        opposite_relations=opposite_tensor,
                    )
                    break
                except _AllStatementsExcluded:
                    loss = None
                    break
                except torch.cuda.OutOfMemoryError:
                    if reduction >= 2**max_memory_reductions or resolved_device.type != "cuda":
                        raise
                    torch.cuda.empty_cache()
                    reduction *= 2
            if loss is None:
                metrics["excluded_batches"] += 1
                train_seconds += time.perf_counter() - batch_started
                if periodic is not None:
                    since_save += 1
                    if since_save >= periodic:
                        save_now()
                        since_save = 0
                continue
            assert loss is not None
            if not math.isfinite(loss):
                raise ValueError(f"non-finite training loss: {loss}")
            total += loss
            trained += 1
            train_seconds += time.perf_counter() - batch_started
            if reduction > 1:
                # CUDA OOM truncation is invisible in the loss; count the batches
                # that trained on a thinned graph so runs remain comparable.
                reductions += 1
            if periodic is not None:
                since_save += 1
                if since_save >= periodic:
                    save_now()
                    since_save = 0

    if selected_indices is not None:
        if restored:
            restored_epoch = int(restored["epoch"])
            if restored_epoch > start_epoch:
                raise ValueError(f"checkpoint epoch {restored_epoch} exceeds requested epoch {start_epoch}")
            restored_global_cursor = int(restored["cursor"])
            if restored_epoch == start_epoch and global_cursor is not None and restored_global_cursor != global_cursor:
                raise ValueError(
                    f"checkpoint global cursor {restored_global_cursor} does not match group start {global_cursor}"
                )
            current_cursor = restored_global_cursor if global_cursor is None else global_cursor
        else:
            current_cursor = requested_start_cursor if global_cursor is None else global_cursor
        run_indices(list(selected_indices)[requested_start_cursor:])
    else:
        for epoch in range(start_epoch, epochs):
            current_epoch = epoch
            run_indices(all_indices[start_cursor:] if epoch == start_epoch else all_indices)
            if stop:
                break
            current_cursor = 0
            current_epoch = epoch + 1
    if excluded and not trained:
        raise ValueError("clinical exclusion left no background training batches")
    excluded_batches = int(metrics.get("excluded_batches", 0))
    metrics = {
        "loss": total / trained if trained else 0.0,
        "batches": float(trained),
        "epoch": float(current_epoch),
        "cursor": float(current_cursor),
        "consumed": float(consumed),
        "reductions": float(reductions),
        "context_required": float(context_stats[0]),
        "context_masked": float(context_stats[1]),
        "train_seconds": train_seconds,
    }
    if exclusion_sha256 is not None:
        metrics.update(
            statement_exclusion_sha256=exclusion_sha256,
            excluded_statement_ids=len(excluded),
            excluded_batches=excluded_batches,
        )
    if not include_publications:
        metrics["include_publications"] = False
    if opposite is not None:
        metrics.update(
            biolink_opposites=True,
            biolink_opposites_sha256=opposites_sha256,
            mapped_opposite_relations=int((opposite >= 0).sum()),
        )
    if checkpoint_path is not None:
        numpy_state = np.random.get_state()
        _save_checkpoint(
            checkpoint_path,
            {
                "state": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": current_epoch,
                "cursor": current_cursor,
                "metrics": metrics,
                "config_hash": identity,
                "rng": {
                    "python": random.getstate(),
                    "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
                    "torch": torch.get_rng_state(),
                },
                "device": str(resolved_device),
            },
        )
    if not consumed and not trained:
        raise ValueError("dataset contains no training batches")
    return metrics


def checkpoint(model: nn.Module, path: Path, metrics: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"state": model.state_dict(), "metrics": metrics}, temporary)
    temporary.replace(path)
    (path.parent / "checkpoint.sha256").write_text(f"{sha256_file(path)}  {path.name}\n", encoding="utf-8")
