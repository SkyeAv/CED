"""Lossless batch-shard tensor compression contract tests.

Why these exist: ``tensor_compression="zstd"`` must round-trip every supported dtype
exactly, refuse corrupt, truncated and oversized frames before allocating, and leave
the default ``"none"`` artifacts byte-identical to the frozen reference writer while
still separating dataset identity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zstandard

from ced.acquisition.base import sha256_file
from ced.config.loader import load_runtime
from ced.config.models import BatchSettings, PreprocessingSettings, RuntimeConfig, SplitSettings
from ced.kg.audit import validate_checksums
from ced.model.prepare import dataset_identity, prepare_dataset, save_tensor
from ced.model.schemas import NegativeBatch, TensorRef, TrainingExample
from ced.model.shards import write_batch_shards
from ced.model.tensors import read_tensor, write_tensor, write_tensor_compressed

pytest.importorskip("test_prepare_topology")
from test_prepare_topology import write_snapshot


def runtime(tmp_path: Path, **batch: object) -> RuntimeConfig:
    return RuntimeConfig.model_validate(
        {
            "remote_project": str(tmp_path),
            "artifact_root": str(tmp_path / "artifacts"),
            "cpu_workers": 4,
            "memory_limit": "4GB",
            "disk_reserve_gb": 0.5,
            "batch": batch or {"tensor_compression": "none"},
        }
    )


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        ("int64", np.array([[1, -2, 3], [4, 5, -6]], dtype=np.int64)),
        ("float32", np.array([[1.5, -2.25, 0.0], [3.5, 0.25, -1.0]], dtype=np.float32)),
        ("bool", np.array([[True, False, True], [False, True, False]])),
        ("int8", np.array([[1, -2, 3], [4, 5, -6]], dtype=np.int8)),
        ("int64", np.empty(0, dtype=np.int64)),
        ("float32", np.empty((0, 4), dtype=np.float32)),
        ("bool", np.empty(0, dtype=bool)),
        ("int8", np.empty(0, dtype=np.int8)),
    ],
)
def test_compressed_roundtrip_exact(tmp_path: Path, dtype: str, values: np.ndarray) -> None:
    """Every supported dtype round-trips exactly through one zstd-compressed frame."""
    path = tmp_path / "values.safetensors.zst"
    write_tensor_compressed(path, values)
    loaded = read_tensor(path, column="value", dtype=dtype, shape=list(values.shape))
    assert loaded.dtype == np.dtype(dtype)
    assert loaded.shape == values.shape
    np.testing.assert_array_equal(loaded, values)
    assert loaded.flags.c_contiguous
    assert loaded.flags.writeable


def test_compressed_roundtrip_noncontiguous_input(tmp_path: Path) -> None:
    """Fortran-ordered input is normalized to the C-contiguous contract."""
    values = np.asfortranarray(np.arange(6, dtype=np.int64).reshape(2, 3))
    path = tmp_path / "values.safetensors.zst"
    write_tensor_compressed(path, values)
    loaded = read_tensor(path, column="value", dtype="int64", shape=[2, 3])
    np.testing.assert_array_equal(loaded, values)
    assert loaded.flags.c_contiguous


def test_compressed_write_is_atomic_without_raw_duplicate(tmp_path: Path) -> None:
    """Only the .zst frame lands under the artifact root; no raw or temp file remains."""
    path = tmp_path / "values.safetensors.zst"
    write_tensor_compressed(path, np.arange(4, dtype=np.int64))
    assert [item.name for item in tmp_path.iterdir()] == ["values.safetensors.zst"]
    assert path.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"


def test_corrupt_frame_fails_loudly(tmp_path: Path) -> None:
    path = tmp_path / "values.safetensors.zst"
    write_tensor_compressed(path, np.arange(1024, dtype=np.int64))
    frame = bytearray(path.read_bytes())
    frame[-32] ^= 0xFF
    path.write_bytes(bytes(frame))
    with pytest.raises(ValueError, match="corrupt or truncated"):
        read_tensor(path, column="value", dtype="int64", shape=[1024])


def test_truncated_frame_fails_loudly(tmp_path: Path) -> None:
    path = tmp_path / "values.safetensors.zst"
    write_tensor_compressed(path, np.arange(1024, dtype=np.int64))
    path.write_bytes(path.read_bytes()[:-9])
    with pytest.raises(ValueError, match="corrupt or truncated"):
        read_tensor(path, column="value", dtype="int64", shape=[1024])


def test_missing_file_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing"):
        read_tensor(tmp_path / "absent.safetensors.zst", column="value", dtype="int64", shape=[1])


def test_wrong_dtype_and_shape_fail_loudly(tmp_path: Path) -> None:
    path = tmp_path / "values.safetensors.zst"
    values = np.arange(6, dtype=np.int64)
    write_tensor_compressed(path, values)
    with pytest.raises(ValueError, match="dtype mismatch"):
        read_tensor(path, column="value", dtype="float32", shape=[6])
    with pytest.raises(ValueError, match="shape mismatch"):
        read_tensor(path, column="value", dtype="int64", shape=[2, 3])


def test_missing_column_fails_loudly(tmp_path: Path) -> None:
    path = tmp_path / "values.safetensors.zst"
    write_tensor_compressed(path, np.arange(6, dtype=np.int64), column="other")
    with pytest.raises(ValueError, match="column is missing"):
        read_tensor(path, column="value", dtype="int64", shape=[6])


def test_oversized_frame_refused_before_allocation(tmp_path: Path) -> None:
    """A frame decompressing beyond tensor bytes plus the bounded header is refused."""
    bound = 8 + 1_048_576  # small-tensor bound: header allowance dominates
    payload = np.random.default_rng(7).integers(0, 255, size=bound + 4096, dtype=np.uint8).tobytes()
    frame = zstandard.ZstdCompressor(level=3, threads=0, write_checksum=True).compress(payload)
    path = tmp_path / "bomb.safetensors.zst"
    path.write_bytes(frame)
    with pytest.raises(ValueError, match="bounded limit"):
        read_tensor(path, column="value", dtype="int64", shape=[1])


def test_multi_tensor_payload_refused(tmp_path: Path) -> None:
    """A decompressed payload whose size does not match one tensor is rejected."""
    from safetensors.numpy import save

    payload = save({"a": np.arange(4, dtype=np.int64), "b": np.arange(4, dtype=np.int64)})
    frame = zstandard.ZstdCompressor(level=3, threads=0, write_checksum=True).compress(payload)
    path = tmp_path / "multi.safetensors.zst"
    path.write_bytes(frame)
    with pytest.raises(ValueError, match="exactly one column"):
        read_tensor(path, column="a", dtype="int64", shape=[4])


def test_default_save_tensor_stays_byte_equal(tmp_path: Path) -> None:
    """The default 'none' path keeps the frozen plain-safetensors artifacts."""
    values = np.arange(6, dtype=np.int64)
    plain = tmp_path / "values.safetensors"
    write_tensor(plain, values)
    reference = save_tensor(tmp_path, "values", values)
    compressed = save_tensor(tmp_path, "zstd", values, compression="zstd")
    assert reference.path == "values.safetensors"
    assert reference.sha256 == sha256_file(plain)
    assert compressed.path == "zstd.safetensors.zst"
    assert compressed.sha256 != reference.sha256
    np.testing.assert_array_equal(compressed.load(tmp_path), values)


def test_batch_identity_separates_compression() -> None:
    """None and zstd cannot share a dataset id; the topology-v10 label is retained."""
    split = SplitSettings(seed=1, negatives=16)
    preprocessing = PreprocessingSettings(isolated_tree_max_nodes=2)
    baseline = dataset_identity("s", split=split, preprocessing=preprocessing, view="full")
    compressed = dataset_identity(
        "s", split=split, preprocessing=preprocessing, view="full", batch=BatchSettings(tensor_compression="zstd")
    )
    assert baseline != compressed
    assert BatchSettings().model_dump_json() != BatchSettings(tensor_compression="zstd").model_dump_json()


def _shard_arrays() -> dict[str, np.ndarray]:
    statements = 6
    return {
        "head": np.array([0, 0, 1, 2, 3, 1], dtype=np.int64),
        "tail": np.array([1, 2, 2, 3, 0, 3], dtype=np.int64),
        "relation_id": np.zeros(statements, dtype=np.int64),
        "split": np.array([0, 0, 0, 1, 1, 2], dtype=np.int8),
        "type_set_id": np.zeros(4, dtype=np.int64),
        "context_id": np.full(statements, -1, dtype=np.int64),
    }


def _shard_examples(runtime_config: RuntimeConfig, root: Path) -> list:
    return write_batch_shards(root, _shard_arrays(), runtime_config)


def test_batch_shards_compressed_match_uncompressed_exactly(tmp_path: Path) -> None:
    """Compressed and uncompressed batches hold identical arrays and valid checksums."""
    plain_root = tmp_path / "plain"
    zstd_root = tmp_path / "zstd"
    plain_examples = _shard_examples(runtime(tmp_path), plain_root)
    zstd_examples = _shard_examples(runtime(tmp_path, tensor_compression="zstd"), zstd_root)
    assert len(plain_examples) == len(zstd_examples)
    assert {p.relative_to(plain_root).name for p in plain_root.rglob("*.safetensors")} == {
        p.relative_to(zstd_root).name.removesuffix(".zst") for p in zstd_root.rglob("*.safetensors.zst")
    }
    assert not list(zstd_root.rglob("*.safetensors"))
    validate_checksums(
        zstd_root, {p.relative_to(zstd_root).as_posix(): sha256_file(p) for p in zstd_root.rglob("*.zst")}
    )
    for plain_example, zstd_example in zip(plain_examples, zstd_examples, strict=True):
        for field_name in type(plain_example.graph).model_fields:
            plain_ref = getattr(plain_example.graph, field_name)
            zstd_ref = getattr(zstd_example.graph, field_name)
            if isinstance(plain_ref, TensorRef):
                np.testing.assert_array_equal(plain_ref.load(plain_root), zstd_ref.load(zstd_root))
            elif isinstance(plain_ref, NegativeBatch):
                for field in ("subject", "object", "valid"):
                    np.testing.assert_array_equal(
                        getattr(plain_ref, field).load(plain_root), getattr(zstd_ref, field).load(zstd_root)
                    )


def test_prepare_dataset_zstd_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tiny full prepare with batch.tensor_compression='zstd' writes compressed shards."""
    monkeypatch.setattr("ced.model.prepare.require_cpu_worker", lambda runtime_config: None)
    runtime_config = runtime(tmp_path, tensor_compression="zstd")
    write_snapshot(runtime_config.artifact_path("snapshots", "snapshot"))
    dataset = prepare_dataset(runtime_config, "snapshot")
    manifest = json.loads((dataset / "manifest.json").read_text())
    shard_paths = [example["graph"]["global_node_id"]["path"] for example in manifest["batches"]]
    assert shard_paths
    assert all(path.endswith(".safetensors.zst") for path in shard_paths)
    validate_checksums(dataset, manifest["checksums"])
    for example in manifest["batches"]:
        batch = TrainingExample.model_validate(example)
        for field_name in type(batch.graph).model_fields:
            ref = getattr(batch.graph, field_name)
            if isinstance(ref, TensorRef):
                ref.load(dataset)
            elif isinstance(ref, NegativeBatch):
                for field in (ref.subject, ref.object, ref.valid):
                    field.load(dataset)


def test_batch_tensor_compression_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    default_path = Path(__file__).parents[1] / "src" / "ced" / "config" / "default.yaml"
    monkeypatch.delenv("CED_BATCH_TENSOR_COMPRESSION", raising=False)
    assert load_runtime(default_path).batch.tensor_compression == "none"
    monkeypatch.setenv("CED_BATCH_TENSOR_COMPRESSION", "zstd")
    assert load_runtime(default_path).batch.tensor_compression == "zstd"
    monkeypatch.setenv("CED_BATCH_TENSOR_COMPRESSION", "gzip")
    with pytest.raises(Exception, match="tensor_compression"):
        load_runtime(default_path)
