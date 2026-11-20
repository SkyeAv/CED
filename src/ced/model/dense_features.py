from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

from ced.model.schemas import DenseFeatureStore, TensorRef
from ced.model.tensors import read_tensor

_AUTOENCODER_WEIGHT = 0.1
_OWNER_CHUNK = 4096


class FeatureProvider(Protocol):
    def node_features(self, global_node_id: torch.Tensor) -> torch.Tensor: ...

    def statement_features(self, relation_id: torch.Tensor, statement_id: torch.Tensor) -> torch.Tensor: ...

    def reconstruction_loss(self, relation_id: torch.Tensor, statement_id: torch.Tensor) -> torch.Tensor | None: ...


class RandomProjectionProvider(nn.Module):
    """Deterministic temporary provider; semantic providers remain swappable."""

    node_vectors: torch.Tensor
    statement_vectors: torch.Tensor

    def __init__(self, dimension: int, statement_dimension: int, relations: int, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("node_vectors", torch.randn(65_536, dimension, generator=generator))
        self.register_buffer(
            "statement_vectors", torch.randn(max(1, 2 * relations), statement_dimension, generator=generator)
        )

    def node_features(self, global_node_id: torch.Tensor) -> torch.Tensor:
        return self.node_vectors[global_node_id % self.node_vectors.shape[0]]

    def statement_features(self, relation_id: torch.Tensor, statement_id: torch.Tensor) -> torch.Tensor:
        del statement_id
        return self.statement_vectors[relation_id.clamp(0, self.statement_vectors.shape[0] - 1)]

    def reconstruction_loss(self, relation_id: torch.Tensor, statement_id: torch.Tensor) -> torch.Tensor | None:
        del relation_id, statement_id
        return None


def _ranges(starts: torch.Tensor, ends: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return concatenated half-open ranges and their original owner positions."""
    counts = ends - starts
    owners = torch.nonzero(counts > 0, as_tuple=False).squeeze(1)
    starts = starts[owners]
    counts = counts[owners]
    total = int(counts.sum().item())
    if total == 0:
        empty = starts.new_empty(0)
        return empty, empty
    offsets = torch.cumsum(counts, dim=0) - counts
    repeated_offsets = torch.repeat_interleave(offsets, counts)
    rows = torch.arange(total, device=starts.device) - repeated_offsets + torch.repeat_interleave(starts, counts)
    positions = owners[torch.repeat_interleave(torch.arange(len(owners), device=starts.device), counts)]
    return rows, positions


def require_dense_dimension(shape: list[int], dimension: int) -> None:
    """Reject cache parts whose restored width differs from the encoded dimension.

    Encode pipelines pin every cache part to the encoder dimension; a mismatch means
    the cache was written by a different encoder, and the projection heads would
    silently consume misaligned rows instead of failing at restore time.
    """
    if len(shape) != 2 or shape[-1] != dimension:
        raise ValueError("dense text part width does not match the encoded dimension")


class SemanticNodeHead(nn.Module):
    """Attention over semantic tokens, followed by a residual bottleneck autoencoder."""

    def __init__(self, text_dimension: int, prefix_count: int, category_count: int, hidden: int = 64) -> None:
        super().__init__()
        self.prefix_embedding = nn.Embedding(prefix_count, 16, padding_idx=0)
        self.category_embedding = nn.Embedding(category_count, 16, padding_idx=0)
        self.text_projection = nn.Linear(text_dimension, hidden, bias=False)
        self.class_text_projection = nn.Linear(text_dimension, hidden, bias=False)
        self.prefix_projection = nn.Linear(16, hidden)
        self.category_projection = nn.Linear(16, hidden)
        self.topology_projection = nn.Linear(32, hidden)
        self.degree_projection = nn.Linear(1, hidden)
        self.attention = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
        self.attention_norm = nn.LayerNorm(hidden)
        self.bottleneck = nn.Linear(hidden, 32)
        self.residual_norm = nn.LayerNorm(32)
        self.residual = nn.Sequential(nn.Linear(32, hidden), nn.GELU(), nn.Linear(hidden, 32))
        self.output_norm = nn.LayerNorm(32)
        self.reconstruction = nn.Sequential(nn.Linear(32, hidden), nn.GELU(), nn.Linear(hidden, hidden))

    def forward(
        self,
        text: torch.Tensor,
        class_text: torch.Tensor,
        prefix_id: torch.Tensor,
        categories: torch.Tensor,
        topology: torch.Tensor,
        degree: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.stack(
            (
                self.text_projection(text),
                self.class_text_projection(class_text),
                self.prefix_projection(self.prefix_embedding(prefix_id)),
                self.category_projection(categories),
                self.topology_projection(topology),
                self.degree_projection(torch.log1p(degree).unsqueeze(-1)),
            ),
            dim=1,
        )
        attended = self.attention(tokens, tokens, tokens, need_weights=False)[0]
        summary = self.attention_norm(tokens + attended).mean(dim=1)
        embedded = self.bottleneck(summary)
        embedded = self.output_norm(embedded + self.residual(self.residual_norm(embedded)))
        if not self.training:
            return embedded, embedded.new_zeros(())
        reconstructed = self.reconstruction(embedded)
        return embedded, nn.functional.mse_loss(reconstructed, summary.detach())


class SemanticFeatureProvider(nn.Module):
    """Disk-backed text lookup with learned prefix/category and statement feature heads."""

    text_owners: torch.Tensor
    text_roles: torch.Tensor
    text_rows: torch.Tensor
    prefix_ids: torch.Tensor
    category_ids: torch.Tensor
    category_indptr: torch.Tensor
    node_degrees: torch.Tensor

    def __init__(
        self,
        document: dict[str, Any],
        root: Path,
        seed: int,
        *,
        fallback: FeatureProvider | None = None,
        text_dtype: torch.dtype | None = None,
        text_device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self._text_dtype = text_dtype or torch.float32
        self._text_device = torch.device(text_device) if text_device is not None else torch.device("cpu")
        dense_value = document["features"]["dense"]
        self.store = DenseFeatureStore.model_validate(dense_value)
        self.root = root
        self.node_count = int(document["entities"])
        self.statement_count = int(document.get("statements", document["tensors"]["split"]["shape"][0]))
        self.fallback = (
            fallback if fallback is not None else RandomProjectionProvider(32, 16, int(document["relations"]), seed)
        )
        self.node_head = SemanticNodeHead(
            self.store.dimension,
            self.store.node.prefix_vocabulary_size,
            self.store.node.category_vocabulary_size,
        )
        self.qualifier_projection = nn.Linear(self.store.dimension, 16, bias=False)
        for part in self.store.parts:
            require_dense_dimension(part.shape, self.store.dimension)
        table = pq.read_table(root / self.store.index.path, columns=["owner_index", "row", "role"])
        owners = np.array(table["owner_index"].to_numpy(zero_copy_only=False), dtype=np.int64, copy=True, order="C")
        rows = np.array(table["row"].to_numpy(zero_copy_only=False), dtype=np.int64, copy=True, order="C")
        role_ids = {
            "node": 0,
            "node_name": 0,
            "node_class": 1,
            "statement": 2,
            "qualifier": 2,
        }
        try:
            roles = np.array([role_ids[role] for role in table["role"].to_pylist()], dtype=np.int8)
        except KeyError as exception:
            raise ValueError(f"unsupported dense text role: {exception.args[0]}") from exception
        starts = [part.row_start for part in self.store.parts]
        part_ids = np.searchsorted(np.asarray(starts, dtype=np.int64), rows, side="right") - 1
        if rows.size and (part_ids.min() < 0 or part_ids.max() >= len(self.store.parts)):
            raise ValueError("dense text index references a missing cache part")
        offsets = rows - np.asarray(starts, dtype=np.int64)[part_ids] if rows.size else rows
        # Collapse (part, offset) into one global row index so lookups index a single resident
        # matrix. Caching one part at a time cannot work at production scale: cache rows are
        # ordered by text sha256, so a 4096-node batch scatters across every part and would
        # re-read the whole store on each of the three per-batch gathers.
        part_starts = np.concatenate(([0], np.cumsum([part.shape[0] for part in self.store.parts])))
        text_rows = (part_starts[part_ids] + offsets) if rows.size else np.zeros(0, dtype=np.int64)
        total_rows = int(part_starts[-1])
        if text_rows.size and (int(text_rows.min()) < 0 or int(text_rows.max()) >= total_rows):
            raise ValueError("dense text index references a row outside the cache parts")
        self.register_buffer("text_owners", torch.from_numpy(np.ascontiguousarray(owners)), persistent=False)
        self.register_buffer("text_roles", torch.from_numpy(roles), persistent=False)
        self.register_buffer("text_rows", torch.from_numpy(np.ascontiguousarray(text_rows)), persistent=False)
        node = self.store.node
        self.register_buffer("prefix_ids", torch.from_numpy(node.prefix_id.load(root)), persistent=False)
        self.register_buffer("category_ids", torch.from_numpy(node.category_id.load(root)), persistent=False)
        self.register_buffer("category_indptr", torch.from_numpy(node.category_indptr.load(root)), persistent=False)
        self._text_vectors = self._load_resident_text(root)
        # A host-resident store must be indexed with host-side rows. ``text_rows`` is a registered
        # buffer, so build_model's .to(device) moves it to the accelerator, and indexing a CPU
        # tensor with CUDA indices raises. Keep a host mirror for exactly that case; when the store
        # itself lives on the accelerator the registered buffer is already on the right device and
        # the mirror is dropped rather than wasting host memory.
        self._text_rows_host = self.text_rows.detach().to("cpu", copy=True) if self._text_device.type == "cpu" else None
        if self._text_device.type != "cpu":
            # The index buffers are registered, so build_model's .to(device) would move them anyway;
            # doing it here keeps them on the store's device when the provider is used standalone.
            for name in ("text_owners", "text_roles", "text_rows"):
                setattr(self, name, getattr(self, name).to(self._text_device))
        self._autoencoder_losses: list[tuple[torch.Tensor, int]] = []
        self._head = TensorRef.model_validate(document["tensors"]["head"])
        self._tail = TensorRef.model_validate(document["tensors"]["tail"])
        self._split = TensorRef.model_validate(document["tensors"]["split"])
        self.degree_scope = "train"
        self._degree_cache_scope = "train"
        self.register_buffer("node_degrees", torch.empty(0, dtype=torch.float32), persistent=False)
        self.register_buffer("excluded_statement_ids", torch.empty(0, dtype=torch.int64), persistent=False)

    def set_statement_exclusions(self, statement_ids: Sequence[int]) -> None:
        values = tuple(sorted({int(value) for value in statement_ids}))
        if any(value < 0 or value >= self.statement_count for value in values):
            raise ValueError("statement exclusion id is outside the dataset")
        self.excluded_statement_ids = torch.as_tensor(values, dtype=torch.int64)
        self.node_degrees = self.node_degrees.new_empty(0)
        self._degree_cache_scope = ""

    def _degrees(self, device: torch.device) -> torch.Tensor:
        if self.node_degrees.numel() != self.node_count or self._degree_cache_scope != self.degree_scope:
            head = torch.from_numpy(self._head.load(self.root)).to(device)
            tail = torch.from_numpy(self._tail.load(self.root)).to(device)
            split = torch.from_numpy(self._split.load(self.root)).to(device)
            selected = split >= 0 if self.degree_scope == "all" else split == 0
            if self.excluded_statement_ids.numel():
                selected = selected.clone()
                selected[self.excluded_statement_ids.to(device)] = False
            degrees = torch.bincount(head[selected], minlength=self.node_count)
            degrees += torch.bincount(tail[selected], minlength=self.node_count)
            self.node_degrees = degrees.to(torch.float32)
            self._degree_cache_scope = self.degree_scope
        return self.node_degrees

    def _load_resident_text(self, root: Path) -> torch.Tensor:
        """Load every dense text part once into a single resident matrix.

        Deliberately a plain attribute rather than a registered buffer: ``build_model`` calls
        ``.to(device)``, and a multi-gigabyte frozen lookup table must not be moved implicitly.

        Placement is explicit instead. On hosts with roomy VRAM the whole store is passed as
        ``float16`` on the accelerator, which removes the dominant per-batch cost: gathering rows
        from a host-resident matrix measured 329 ms per production batch versus 4 ms for the same
        gather from device memory. Means are still accumulated in float32 by ``_mean_text``, so
        half precision only rounds the stored vectors, not the reduction.

        Verification is not repeated here because ``dataset_transfer_plan`` already validates
        every dataset checksum before a run starts.
        """
        total_rows = sum(part.shape[0] for part in self.store.parts)
        vectors = torch.empty((total_rows, self.store.dimension), dtype=self._text_dtype, device=self._text_device)
        for part in self.store.parts:
            block = read_tensor(root / part.path, column=part.column, dtype=part.dtype, shape=part.shape)
            start = int(part.row_start)
            source = torch.from_numpy(block)
            if self._text_device.type == "cuda":
                # Convert in host memory first, then copy: allocating a float32 block directly on
                # the device would need twice the VRAM the store itself requires.
                source = source.to(self._text_dtype).pin_memory()
            else:
                source = source.to(self._text_dtype)
            vectors[start : start + source.shape[0]] = source.to(self._text_device, non_blocking=True)
        return vectors

    def _mean_text(self, owner_ids: torch.Tensor, role: int) -> torch.Tensor:
        owner_ids = owner_ids.contiguous()
        unique, inverse = torch.unique(owner_ids, return_inverse=True)
        means = unique.new_zeros((len(unique), self.store.dimension), dtype=torch.float32)
        if self.text_owners.numel() and len(unique):
            left = torch.searchsorted(self.text_owners, unique)
            right = torch.searchsorted(self.text_owners, unique, right=True)
            selected, positions = _ranges(left, right)
            matching = self.text_roles[selected] == role
            selected = selected[matching]
            positions = positions[matching]
            if selected.numel():
                if self._text_rows_host is None:
                    rows = self.text_rows[selected]
                else:
                    # Gather on the host where the store lives, then move only the selected rows.
                    rows = self._text_rows_host[selected.to("cpu")]
                # Cast to the float32 accumulator, not just to the device: index_add_ requires
                # matching dtypes, and a half-precision store must still reduce in float32.
                vectors = self._text_vectors[rows].to(device=unique.device, dtype=means.dtype)
                means.index_add_(0, positions, vectors)
                counts = torch.bincount(positions, minlength=len(unique)).clamp_min(1).unsqueeze(-1)
                means = means / counts
        return means[inverse]

    def _node_features_chunk(self, global_node_id: torch.Tensor) -> torch.Tensor:
        text = self._mean_text(global_node_id, 0)
        class_text = self._mean_text(global_node_id, 1)
        prefix = self.prefix_ids[global_node_id]
        starts = self.category_indptr[global_node_id]
        ends = self.category_indptr[global_node_id + 1]
        selected, positions = _ranges(starts, ends)
        categories = self.node_head.category_embedding.weight.new_zeros((len(global_node_id), 16))
        if selected.numel():
            embedded = self.node_head.category_embedding(self.category_ids[selected])
            categories.index_add_(0, positions, embedded)
            counts = torch.bincount(positions, minlength=len(global_node_id)).clamp_min(1).unsqueeze(-1)
            categories = categories / counts
        degree = self._degrees(global_node_id.device)[global_node_id]
        embedded, loss = self.node_head(
            text, class_text, prefix, categories, self.fallback.node_features(global_node_id), degree
        )
        self._autoencoder_losses.append((loss * _AUTOENCODER_WEIGHT, len(global_node_id)))
        return embedded

    def node_features(self, global_node_id: torch.Tensor) -> torch.Tensor:
        if not self.training:
            self.reset_autoencoder_loss()
        chunks = [
            self._node_features_chunk(global_node_id[start : start + _OWNER_CHUNK])
            for start in range(0, len(global_node_id), _OWNER_CHUNK)
        ]
        if not chunks:
            return self.qualifier_projection.weight.new_empty((0, 32))
        return torch.cat(chunks)

    def statement_features(self, relation_id: torch.Tensor, statement_id: torch.Tensor) -> torch.Tensor:
        chunks = []
        for start in range(0, len(statement_id), _OWNER_CHUNK):
            chunk = statement_id[start : start + _OWNER_CHUNK]
            text = self._mean_text(chunk + self.node_count, 2)
            fallback = self.fallback.statement_features(relation_id[start : start + _OWNER_CHUNK], chunk)
            chunks.append(fallback + self.qualifier_projection(text))
        if not chunks:
            return self.qualifier_projection.weight.new_empty((0, 16))
        return torch.cat(chunks)

    def reconstruction_loss(self, relation_id: torch.Tensor, statement_id: torch.Tensor) -> torch.Tensor:
        loss = self.autoencoder_loss()
        statement_loss = self.fallback.reconstruction_loss(relation_id, statement_id)
        return loss if statement_loss is None else loss + statement_loss

    def reset_autoencoder_loss(self) -> None:
        self._autoencoder_losses.clear()

    def autoencoder_loss(self) -> torch.Tensor:
        if not self._autoencoder_losses:
            return self.qualifier_projection.weight.new_zeros(())
        total = torch.stack([loss * count for loss, count in self._autoencoder_losses]).sum()
        count = sum(count for _, count in self._autoencoder_losses)
        self.reset_autoencoder_loss()
        return total / max(1, count)
