"""Regression tests for the resident dense-text matrix in SemanticFeatureProvider.

Why these exist: production batches scatter across every cache part, because cache rows are ordered
by text sha256 rather than by owner. The previous one-part cache therefore re-read the whole store
on each of the three per-batch gathers, which measured 38.5 s per batch on the real full dataset
(about 1143 hours per epoch). These tests pin the replacement behaviour: every part is read exactly
once at construction, gathers index one resident matrix, and the means are unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.model import dense_features
from ced.model.dense_features import SemanticFeatureProvider
from ced.model.schemas import DenseFeatureStore, DensePartRef, FileArtifact, NodeSemanticArtifacts, TensorRef
from ced.model.tensors import write_tensor
from ced.model.training import resolve_text_store

DIMENSION = 4
NODE_COUNT = 3


def _int_ref(root: Path, name: str, values: np.ndarray) -> dict[str, object]:
    """Write one int tensor and return its manifest-ready reference."""
    path = root / name
    write_tensor(path, values)
    return TensorRef(path=name, dtype=str(values.dtype), shape=list(values.shape), sha256=sha256_file(path)).model_dump(
        mode="json"
    )


def write_store(root: Path) -> DenseFeatureStore:
    """Three real parts with distinct vectors, plus an index whose owners span all three."""
    artifact = root / "text-encoder"
    (artifact / "parts").mkdir(parents=True)
    blocks = [
        np.arange(8, dtype=np.float32).reshape(2, DIMENSION),
        (np.arange(16, dtype=np.float32).reshape(4, DIMENSION) + 100.0),
        np.arange(4, dtype=np.float32).reshape(1, DIMENSION) + 1000.0,
    ]
    parts = []
    row_start = 0
    for index, block in enumerate(blocks):
        name = f"parts/part-{index:06d}.safetensors"
        write_tensor(artifact / name, block)
        parts.append(
            DensePartRef(
                path=f"text-encoder/{name}",
                dtype="float32",
                shape=list(block.shape),
                sha256=sha256_file(artifact / name),
                row_start=row_start,
            )
        )
        row_start += block.shape[0]

    # owner 0 spans part 0 row 0 and part 1 row 2 (global rows 0 and 4); owner 1 is part 1 row 0
    # (global row 2); owner 2 is part 2 row 0 (global row 6) as a class text.
    index_rows = {
        "owner_index": [0, 0, 1, 2],
        "row": [0, 4, 2, 6],
        "role": ["node", "node", "node_name", "node_class"],
    }
    index = artifact / "text-index.parquet"
    pq.write_table(pa.table(index_rows), index)

    prefixes = artifact / "node-prefixes.safetensors"
    categories = artifact / "node-categories.safetensors"
    indptr = artifact / "node-category-indptr.safetensors"
    write_tensor(prefixes, np.zeros(NODE_COUNT, dtype=np.int64))
    write_tensor(categories, np.zeros(NODE_COUNT, dtype=np.int64))
    write_tensor(indptr, np.zeros(NODE_COUNT + 1, dtype=np.int64))

    return DenseFeatureStore(
        provider="modal_ensemble",
        model="fixture",
        encoder_key="encoder",
        dimension=DIMENSION,
        rows=row_start,
        index=FileArtifact(path="text-encoder/text-index.parquet", rows=4, sha256=sha256_file(index)),
        node=NodeSemanticArtifacts(
            prefix_id=TensorRef(
                path="text-encoder/node-prefixes.safetensors",
                dtype="int64",
                shape=[NODE_COUNT],
                sha256=sha256_file(prefixes),
            ),
            category_id=TensorRef(
                path="text-encoder/node-categories.safetensors",
                dtype="int64",
                shape=[NODE_COUNT],
                sha256=sha256_file(categories),
            ),
            category_indptr=TensorRef(
                path="text-encoder/node-category-indptr.safetensors",
                dtype="int64",
                shape=[NODE_COUNT + 1],
                sha256=sha256_file(indptr),
            ),
            prefix_vocabulary_size=1,
            category_vocabulary_size=1,
        ),
        parts=parts,
        checksums={
            str(path.relative_to(root)): sha256_file(path) for path in sorted(artifact.rglob("*")) if path.is_file()
        },
    )


def build_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[SemanticFeatureProvider, list[str]]:
    root = tmp_path / "dataset"
    root.mkdir()
    store = write_store(root)
    document = {
        "entities": NODE_COUNT,
        "relations": 2,
        "features": {"dense": store.model_dump(mode="json")},
        "tensors": {
            "head": _int_ref(root, "head.safetensors", np.array([0, 1], dtype=np.int64)),
            "tail": _int_ref(root, "tail.safetensors", np.array([1, 2], dtype=np.int64)),
            "split": _int_ref(root, "split.safetensors", np.array([0, 0], dtype=np.int8)),
        },
    }
    atomic_write_json(root / "manifest.json", document)
    reads: list[str] = []
    real_read = dense_features.read_tensor

    def counting_read(path: Path, **kwargs: object) -> np.ndarray:
        reads.append(Path(str(path)).name)
        return real_read(path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(dense_features, "read_tensor", counting_read)
    provider = SemanticFeatureProvider(document, root, 20261110)
    return provider, reads


def test_gathered_means_match_the_underlying_vectors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _ = build_provider(tmp_path, monkeypatch)
    means = provider._mean_text(torch.tensor([0, 1, 2]), 0)
    # owner 0 averages global rows 0 and 4; owner 1 is global row 2; owner 2 has no role-0 text.
    expected_owner_zero = (np.arange(4, dtype=np.float32) + (np.arange(8, 12, dtype=np.float32) + 100.0)) / 2
    assert means[0].numpy() == pytest.approx(expected_owner_zero)
    assert means[1].numpy() == pytest.approx(np.arange(4, dtype=np.float32) + 100.0)
    assert torch.equal(means[2], torch.zeros(DIMENSION))


def test_statement_exclusions_remove_degrees_in_every_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _ = build_provider(tmp_path, monkeypatch)
    assert provider._degrees(torch.device("cpu")).tolist() == [1.0, 2.0, 1.0]

    provider.set_statement_exclusions([1])
    assert provider._degrees(torch.device("cpu")).tolist() == [1.0, 1.0, 0.0]
    provider.degree_scope = "all"
    assert provider._degrees(torch.device("cpu")).tolist() == [1.0, 1.0, 0.0]

    provider.set_statement_exclusions([])
    assert provider._degrees(torch.device("cpu")).tolist() == [1.0, 2.0, 1.0]
    with pytest.raises(ValueError, match="outside the dataset"):
        provider.set_statement_exclusions([-1])
    with pytest.raises(ValueError, match="outside the dataset"):
        provider.set_statement_exclusions([2])


def test_class_role_is_selected_separately(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _ = build_provider(tmp_path, monkeypatch)
    means = provider._mean_text(torch.tensor([2]), 1)
    assert means[0].numpy() == pytest.approx(np.arange(4, dtype=np.float32) + 1000.0)


def test_every_part_is_read_once_not_once_per_gather(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, reads = build_provider(tmp_path, monkeypatch)
    part_reads = [name for name in reads if name.startswith("part-")]
    assert sorted(part_reads) == ["part-000000.safetensors", "part-000001.safetensors", "part-000002.safetensors"]
    before = len(reads)
    for _ in range(3):
        provider._mean_text(torch.tensor([0, 1, 2]), 0)
        provider._mean_text(torch.tensor([0, 1, 2]), 1)
    assert len(reads) == before, "repeated gathers must not re-read any part"


def test_resident_matrix_stays_in_host_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _ = build_provider(tmp_path, monkeypatch)
    assert provider._text_vectors.shape == (7, DIMENSION)
    assert provider._text_vectors.device.type == "cpu"
    # .to() must not attempt to move the frozen lookup table onto an accelerator.
    provider.to(torch.device("cpu"))
    assert provider._text_vectors.device.type == "cpu"
    assert not any(buffer is provider._text_vectors for buffer in provider.buffers())


def test_index_row_beyond_the_parts_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    store = write_store(root)
    index = root / "text-encoder/text-index.parquet"
    pq.write_table(
        pa.table({"owner_index": [0], "row": [99], "role": ["node"]}),
        index,
    )
    store.index = FileArtifact(path="text-encoder/text-index.parquet", rows=1, sha256=sha256_file(index))
    document = {
        "entities": NODE_COUNT,
        "relations": 2,
        "features": {"dense": store.model_dump(mode="json")},
        "tensors": {
            "head": _int_ref(root, "head.safetensors", np.array([0, 1], dtype=np.int64)),
            "tail": _int_ref(root, "tail.safetensors", np.array([1, 2], dtype=np.int64)),
            "split": _int_ref(root, "split.safetensors", np.array([0, 0], dtype=np.int8)),
        },
    }
    with pytest.raises(ValueError, match="outside the cache parts"):
        SemanticFeatureProvider(document, root, 20261110)


def test_text_store_placement_resolution() -> None:
    """Placement names map to explicit dtype/device pairs, and never silently fall back."""
    assert resolve_text_store("host_fp32", torch.device("cuda")) == (torch.float32, torch.device("cpu"))
    assert resolve_text_store("host_fp16", torch.device("cuda")) == (torch.float16, torch.device("cpu"))
    assert resolve_text_store("device_fp16", torch.device("cuda")) == (torch.float16, torch.device("cuda"))


def test_device_placement_requires_a_cuda_device() -> None:
    """Half precision on the accelerator is meaningless without one, so refuse instead of degrading."""
    with pytest.raises(ValueError, match="requires a CUDA device"):
        resolve_text_store("device_fp16", torch.device("cpu"))


def test_unsupported_placement_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported text store placement"):
        resolve_text_store("device_fp8", torch.device("cuda"))  # type: ignore[arg-type]


def test_half_precision_store_keeps_means(tmp_path: Path) -> None:
    """An fp16 store rounds only the stored vectors; the reduction still runs in float32.

    Why: ``device_fp16`` halves the memory the resident matrix needs so the whole store fits in a
    16 GB P100, which is what makes the on-device gather affordable. If the means drifted with the
    storage dtype the speedup would not be usable.
    """
    root = tmp_path / "dataset"
    root.mkdir()
    store = write_store(root)
    document = {
        "entities": NODE_COUNT,
        "relations": 2,
        "features": {"dense": store.model_dump(mode="json")},
        "tensors": {
            "head": _int_ref(root, "head.safetensors", np.array([0, 1], dtype=np.int64)),
            "tail": _int_ref(root, "tail.safetensors", np.array([1, 2], dtype=np.int64)),
            "split": _int_ref(root, "split.safetensors", np.array([0, 0], dtype=np.int8)),
        },
    }
    atomic_write_json(root / "manifest.json", document)

    wide = SemanticFeatureProvider(document, root, 20261110)
    assert wide._text_vectors.dtype is torch.float32
    assert wide._text_vectors.device.type == "cpu"

    narrow = SemanticFeatureProvider(document, root, 20261110, text_dtype=torch.float16)
    assert narrow._text_vectors.dtype is torch.float16

    owners = torch.tensor([0, 1, 2])
    exact = wide._mean_text(owners, 0)
    rounded = narrow._mean_text(owners, 0)
    assert rounded.dtype is torch.float32
    # Fixture values are small integers, exactly representable in float16, so the means must match
    # bit for bit rather than merely approximately.
    assert torch.equal(exact, rounded)


def test_host_store_keeps_a_host_row_mirror(tmp_path: Path) -> None:
    """A host-resident store keeps host-side rows; a device store does not duplicate them."""
    root = tmp_path / "dataset"
    root.mkdir()
    store = write_store(root)
    document = {
        "entities": NODE_COUNT,
        "relations": 2,
        "features": {"dense": store.model_dump(mode="json")},
        "tensors": {
            "head": _int_ref(root, "head.safetensors", np.array([0, 1], dtype=np.int64)),
            "tail": _int_ref(root, "tail.safetensors", np.array([1, 2], dtype=np.int64)),
            "split": _int_ref(root, "split.safetensors", np.array([0, 0], dtype=np.int8)),
        },
    }
    atomic_write_json(root / "manifest.json", document)

    host = SemanticFeatureProvider(document, root, 20261110, text_dtype=torch.float16)
    assert host._text_rows_host is not None
    assert host._text_rows_host.device.type == "cpu"
    assert torch.equal(host._text_rows_host, host.text_rows)

    device = SemanticFeatureProvider(document, root, 20261110, text_device="meta")
    assert device._text_rows_host is None
    assert device._text_vectors.device.type == "meta"


def test_host_store_gathers_with_device_side_indices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Gathering from a host store must work when the index buffers report another device.

    Why: ``text_rows`` is a registered buffer, so ``build_model(...).to(device)`` relocates it to
    the accelerator while ``_text_vectors`` deliberately stays in host memory. Indexing a CPU tensor
    with device-side indices raises ``indices should be either on cpu or on the same device as the
    indexed tensor``, which made every host_fp32/host_fp16 GPU run fail on its first batch.

    A stand-in device models that split on a CPU-only test host: the registered buffer reports the
    stand-in, the store and its row mirror stay real, so the gather path is exercised end to end.
    """
    root = tmp_path / "dataset"
    root.mkdir()
    store = write_store(root)
    document = {
        "entities": NODE_COUNT,
        "relations": 2,
        "features": {"dense": store.model_dump(mode="json")},
        "tensors": {
            "head": _int_ref(root, "head.safetensors", np.array([0, 1], dtype=np.int64)),
            "tail": _int_ref(root, "tail.safetensors", np.array([1, 2], dtype=np.int64)),
            "split": _int_ref(root, "split.safetensors", np.array([0, 0], dtype=np.int8)),
        },
    }
    atomic_write_json(root / "manifest.json", document)
    provider = SemanticFeatureProvider(document, root, 20261110)
    reference = provider._mean_text(torch.tensor([0, 1, 2]), 0).clone()

    monkeypatch.setitem(provider._buffers, "text_rows", _DeviceStandIn(provider.text_rows))
    assert provider._text_vectors.device.type == "cpu"
    assert provider.text_rows.device.type == "cuda"
    assert torch.equal(provider._mean_text(torch.tensor([0, 1, 2]), 0), reference)


class _DeviceStandIn:
    """Reports a non-CPU device while still holding real, indexable CPU data.

    Swapped into ``_buffers`` directly because ``nn.Module.__getattr__`` resolves buffers before
    class attributes, so a class-level patch would be shadowed by the real buffer.
    """

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor
        self.device = torch.device("cuda")

    def __getitem__(self, item: object) -> torch.Tensor:
        return self._tensor[item]  # type: ignore[index]

    def to(self, *args: object, **kwargs: object) -> torch.Tensor:
        return self._tensor.to(*args, **kwargs)  # type: ignore[arg-type]
