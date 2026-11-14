from __future__ import annotations

import math
import mmap
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import zstandard
from safetensors import TensorSpec, safe_open, serialize_file
from safetensors.numpy import load, save, save_file

SUPPORTED_DTYPES = ("int64", "float32", "bool", "int8")
DEFAULT_COLUMN = "value"
COMPRESSED_SUFFIX = ".safetensors.zst"
# Safetensors keeps one JSON header per file; a single-tensor batch header stays far
# below 1 MiB, so anything larger is corruption rather than a plausible header.
MAX_COMPRESSED_HEADER_BYTES = 1_048_576
SAFETENSORS_HEADER_LENGTH_BYTES = 8


def is_compressed_tensor(path: Path) -> bool:
    """Return whether the path names a zstandard-compressed safetensors frame."""
    return path.name.endswith(COMPRESSED_SUFFIX)


def tensor_dtype(dtype: str) -> np.dtype:
    """Return a supported tensor dtype or reject silent narrowing and widening."""
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"unsupported tensor dtype: {dtype}; expected one of {', '.join(SUPPORTED_DTYPES)}")
    return np.dtype(dtype)


def write_tensor(path: Path, values: np.ndarray, *, column: str = DEFAULT_COLUMN) -> None:
    """Atomically write one named, C-contiguous tensor to a safetensors file."""
    array = np.ascontiguousarray(values)
    tensor_dtype(array.dtype.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    save_file({column: array}, temporary)
    temporary.replace(path)


def write_tensor_compressed(path: Path, values: np.ndarray, *, column: str = DEFAULT_COLUMN) -> None:
    """Atomically write one tensor as zstd(level 3) over official safetensors bytes.

    The frame embeds a content size and an xxhash checksum so corrupt or truncated
    artifacts fail decompression instead of decoding silently. The safetensors bytes
    live only in memory; no raw duplicate is ever placed under the artifact root.
    """
    array = np.ascontiguousarray(values)
    tensor_dtype(array.dtype.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = save({column: array})
    compressor = zstandard.ZstdCompressor(level=3, threads=0, write_checksum=True)
    frame = compressor.compress(payload)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(frame)
    temporary.replace(path)


def read_compressed_tensor(path: Path, *, column: str, dtype: str, shape: Sequence[int]) -> np.ndarray:
    """Decode a zstd-compressed safetensors frame with bounded allocation.

    ``max_output_size`` refuses any frame whose decompressed content exceeds the
    declared tensor bytes plus a bounded single-tensor header: the frame's declared
    content size is checked before decompression allocates, and a size-declaring-free
    frame is capped by ``max_output_size``, so neither path can drive the allocation.
    The exact decompressed length is checked against ``8 + header + data`` after the
    semantic checks, which also rejects multi-tensor and padded payloads.
    """
    expected_dtype = tensor_dtype(dtype)
    expected_count = math.prod(shape)
    data_bytes = expected_count * expected_dtype.itemsize
    bound = SAFETENSORS_HEADER_LENGTH_BYTES + MAX_COMPRESSED_HEADER_BYTES + data_bytes
    frame = path.read_bytes()
    # decompress() trusts an embedded frame content size for its allocation, so the
    # declared size is refused here, before any decompression allocation happens.
    declared = zstandard.frame_content_size(frame)
    if declared > bound:
        raise ValueError(f"compressed tensor declares {declared} bytes beyond the bounded limit: {path.name}")
    decompressor = zstandard.ZstdDecompressor()
    try:
        payload = decompressor.decompress(frame, max_output_size=bound)
    except zstandard.ZstdError as error:
        raise ValueError(f"compressed tensor is corrupt or truncated: {path.name}: {error}") from error
    if len(payload) < SAFETENSORS_HEADER_LENGTH_BYTES:
        raise ValueError(f"compressed tensor header is truncated: {path.name}")
    header_bytes = int.from_bytes(payload[:SAFETENSORS_HEADER_LENGTH_BYTES], "little")
    if header_bytes > MAX_COMPRESSED_HEADER_BYTES:
        raise ValueError(f"compressed tensor header exceeds the bounded limit: {path.name}")
    tensors = load(payload)
    if len(tensors) != 1:
        raise ValueError(f"compressed tensor must hold exactly one column: {path.name}")
    values = tensors.get(column)
    if values is None:
        raise ValueError(f"tensor column is missing: {path.name}:{column}")
    if values.dtype != expected_dtype:
        raise ValueError(f"tensor dtype mismatch: {path.name}:{column} is {values.dtype}, expected {expected_dtype}")
    expected_shape = tuple(shape)
    if values.shape != expected_shape:
        raise ValueError(
            f"tensor shape mismatch: {path.name}:{column} holds shape {values.shape}, expected {expected_shape}"
        )
    # Exact total length rejects padding, multi-tensor payloads and truncated data
    # only after the semantic checks, so dtype/shape errors keep their own message.
    if len(payload) != SAFETENSORS_HEADER_LENGTH_BYTES + header_bytes + data_bytes:
        raise ValueError(
            f"compressed tensor size mismatch: {path.name} holds {len(payload)} bytes, "
            f"expected {SAFETENSORS_HEADER_LENGTH_BYTES + header_bytes + data_bytes}"
        )
    if not values.flags.writeable:
        values = values.copy()
    return np.ascontiguousarray(values)


def write_tensor_stream(
    path: Path,
    batches: Iterable[np.ndarray],
    *,
    shape: Sequence[int],
    dtype: str,
    column: str = DEFAULT_COLUMN,
) -> None:
    """Stream batches through a mapped staging file into the official safetensors writer."""
    expected_dtype = tensor_dtype(dtype)
    little_dtype = expected_dtype.newbyteorder("<")
    expected_count = math.prod(shape)
    raw = path.with_name(f"{path.name}.raw.tmp-{os.getpid()}")
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        with raw.open("wb") as stream:
            for values in batches:
                array = np.ascontiguousarray(values)
                if array.dtype.name != dtype:
                    raise ValueError(f"tensor dtype mismatch: {path.name} is {array.dtype}, expected {dtype}")
                array = array.astype(little_dtype, copy=False)
                array.tofile(stream)
                count += array.size
        if count != expected_count:
            raise ValueError(f"tensor shape mismatch: {path.name} holds {count} values, expected {expected_count}")
        if count == 0:
            write_tensor(path, np.empty(shape, dtype=little_dtype), column=column)
            return
        with raw.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buffer:
            array = np.frombuffer(buffer, dtype=little_dtype).reshape(shape)
            try:
                spec = TensorSpec(
                    dtype=array.dtype.name,
                    shape=array.shape,
                    data_ptr=array.ctypes.data,
                    data_len=array.nbytes,
                )
                serialize_file({column: spec}, temporary)
            finally:
                del array
        temporary.replace(path)
    finally:
        raw.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)


def read_tensor(path: Path, *, column: str, dtype: str, shape: Sequence[int]) -> np.ndarray:
    """Read one named tensor into an owned C-contiguous array of the declared dtype and shape."""
    if is_compressed_tensor(path):
        if not path.is_file():
            raise FileNotFoundError(f"dataset tensor is missing: {path.name}")
        return read_compressed_tensor(path, column=column, dtype=dtype, shape=shape)
    if not path.is_file():
        raise FileNotFoundError(f"dataset tensor is missing: {path.name}")
    expected_dtype = tensor_dtype(dtype)
    with safe_open(path, framework="np") as handle:
        columns = set(handle.keys())
        if column not in columns:
            raise ValueError(f"tensor column is missing: {path.name}:{column}")
        values = handle.get_tensor(column)
    if values.dtype != expected_dtype:
        raise ValueError(f"tensor dtype mismatch: {path.name}:{column} is {values.dtype}, expected {expected_dtype}")
    expected_shape = tuple(shape)
    if values.shape != expected_shape:
        raise ValueError(
            f"tensor shape mismatch: {path.name}:{column} holds shape {values.shape}, expected {expected_shape}"
        )
    if not values.flags.writeable:
        values = values.copy()
    return np.ascontiguousarray(values)
