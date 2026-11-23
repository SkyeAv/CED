from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.kg.audit import validate_checksums
from ced.model.clinical_background import canonical_statement_ids, statement_exclusion_hash
from ced.model.evaluation import _full_messages
from ced.model.message_opposites import augment_biolink_opposites
from ced.model.schemas import DatasetManifest
from ced.model.scoring import load_scoring_state
from ced.model.topology import biolink_opposite_relation_ids, load_topology_config
from ced.model.training import RelationalAutoencoder, TextStore, build_model, resolve_text_store

REQUEST_KEY_COLUMNS = (
    "request_id",
    "request_kind",
    "subject",
    "predicate",
    "object",
    "context_id",
    "statement_id",
    "group_id",
    "split",
    "label",
)
REQUEST_SCHEMA = pa.schema(
    [
        ("request_id", pa.string()),
        ("request_kind", pa.string()),
        ("subject", pa.string()),
        ("predicate", pa.string()),
        ("object", pa.string()),
        ("context_id", pa.string()),
        ("statement_id", pa.string()),
        ("group_id", pa.string()),
        ("split", pa.string()),
        ("label", pa.int8()),
        ("subject_index", pa.int64()),
        ("relation_id", pa.int64()),
        ("object_index", pa.int64()),
        ("context_index", pa.int64()),
    ]
)
RESULT_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        *[REQUEST_SCHEMA.field(name) for name in REQUEST_KEY_COLUMNS],
        ("raw_score", pa.float32()),
        ("global_raw_score", pa.float32()),
        ("training_raw_score", pa.float32()),
        ("context_delta", pa.float32()),
    ]
)
NODE_EMBEDDING_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("entity_id", pa.string()),
        ("entity_index", pa.int64()),
        ("message_scope", pa.string()),
        ("dimension", pa.int32()),
        ("z_node", pa.list_(pa.float32())),
    ]
)
INFERENCE_OUTPUTS = (
    "node-embeddings.parquet",
    "scores.parquet",
    "calibration-scores.parquet",
    "inference-stats.json",
)
CHECKSUMMED_INFERENCE_OUTPUTS = tuple(name for name in INFERENCE_OUTPUTS if name != "inference-stats.json")


def _arrays(root: Path, manifest: DatasetManifest) -> dict[str, np.ndarray]:
    return {name: reference.load(root) for name, reference in manifest.tensors.items()}


def _messages(
    arrays: dict[str, np.ndarray],
    scope: Literal["all", "train"],
    excluded_statement_ids: Sequence[int] | None = None,
    opposite_relations: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    splits = arrays["split"]
    # Descriptive inference uses every non-schema canonical statement. Schema
    # statements retain their non-message role and original zero edge features.
    selected = splits if scope == "train" else np.where(splits < 3, 0, 3)
    selected = selected.copy()
    excluded = canonical_statement_ids(excluded_statement_ids or [])
    included = np.ones(len(selected), dtype=np.bool_)
    if excluded:
        if excluded[-1] >= len(selected):
            raise ValueError("excluded statement id exceeds dataset tensors")
        included[list(excluded)] = False
        selected[list(excluded)] = 3
    edge_types = arrays["edge_type_id"].copy()
    if scope == "all":
        types = arrays["type_set_id"]
        keys = np.column_stack((types[arrays["head"]], arrays["relation_id"], types[arrays["tail"]]))
        training_indices = np.flatnonzero((splits == 0) & included)
        additional_indices = np.flatnonzero((splits != 0) & (splits < 3) & included)
        combined = np.concatenate((training_indices, additional_indices))
        _, inverse = np.unique(keys[combined], axis=0, return_inverse=True)
        learned = np.zeros(int(inverse.max()) + 1, dtype=np.int64)
        learned[inverse[: len(training_indices)]] = edge_types[training_indices]
        edge_types[additional_indices] = learned[inverse[len(training_indices) :]]
    selected_tensor = torch.from_numpy(selected.astype(np.int64))
    edge_index = torch.from_numpy(np.stack((arrays["head"], arrays["tail"])))
    relations = torch.from_numpy(arrays["relation_id"])
    statements = torch.nonzero(selected_tensor == 0).flatten()
    if opposite_relations is None:
        edges, message_relations, message_types, edge_type_count = _full_messages(
            edge_index, relations, selected_tensor, torch.from_numpy(edge_types)
        )
        return edges, torch.cat((statements, statements)), message_relations, message_types, edge_type_count
    if not statements.numel():
        raise ValueError("evaluation requires at least one training statement for topology")
    train_relations = relations[statements]
    train_types = torch.from_numpy(edge_types)[statements]
    excluded_indices = torch.asarray(excluded, dtype=torch.long)
    edges, message_relations, message_types, message_statements = augment_biolink_opposites(
        edge_index[:, statements],
        train_relations,
        train_types,
        statements,
        opposite_relations,
        forbidden_edge_index=edge_index[:, excluded_indices],
        forbidden_relations=relations[excluded_indices],
    )
    return edges, message_statements, message_relations, message_types, int(train_types.max()) + 1


def _degree_scope(model: torch.nn.Module, scope: Literal["all", "train"]) -> None:
    """Switch semantic node degree features to the same message scope as the encoder."""
    provider: Any = model.features  # pyright: ignore[reportAttributeAccessIssue]
    while provider is not None:
        if hasattr(provider, "degree_scope"):
            provider.degree_scope = scope
        provider = getattr(provider, "base", None)


@torch.inference_mode()
def _encode(
    model: RelationalAutoencoder,
    arrays: dict[str, np.ndarray],
    entities: int,
    device: torch.device,
    scope: Literal["all", "train"],
    expected_edge_types: int,
    excluded_statement_ids: Sequence[int] | None = None,
    opposite_relations: torch.Tensor | None = None,
) -> torch.Tensor:
    edges, statements, relations, edge_types, edge_type_count = _messages(
        arrays, scope, excluded_statement_ids, opposite_relations
    )
    if edge_type_count > expected_edge_types:
        raise ValueError(
            f"{scope} inference edge type count {edge_type_count} differs from manifest count {expected_edge_types}"
        )
    _degree_scope(model, scope)
    nodes = torch.arange(entities, dtype=torch.long, device=device)
    edges = edges.to(device)
    relations = relations.to(device)
    statements = statements.to(device)
    return model.encoder(
        model.features.node_features(nodes),
        edges,
        edge_types.to(device),
        model.features.statement_features(relations, statements),
    )


def _validate_request_indices(requests: pa.Table, by_index: dict[int, str], relation_ids: list[str]) -> None:
    """Fail on stale request/dataset joins instead of scoring a different entity."""
    for name, index_name in (
        ("subject", "subject_index"),
        ("object", "object_index"),
        ("context_id", "context_index"),
    ):
        identifiers = requests.column(name).to_pylist()
        indices = requests.column(index_name).to_numpy(zero_copy_only=False)
        for position, (identifier, index) in enumerate(zip(identifiers, indices, strict=True)):
            if name == "context_id" and identifier is None:
                if int(index) != -1:
                    raise ValueError("global scoring requests must use context_index=-1")
                continue
            if by_index.get(int(index)) != identifier:
                raise ValueError(f"stale {name} index at request row {position}")
    for position, (predicate, relation) in enumerate(
        zip(
            requests.column("predicate").to_pylist(),
            requests.column("relation_id").to_numpy(zero_copy_only=False),
            strict=True,
        )
    ):
        if not 0 <= int(relation) < len(relation_ids) or relation_ids[int(relation)] != predicate:
            raise ValueError(f"stale predicate index at request row {position}")


@torch.inference_mode()
def _score_requests(
    model: RelationalAutoencoder,
    requests_path: Path,
    output_path: Path,
    descriptive_state: torch.Tensor,
    training_state: torch.Tensor,
    entities: pa.Table,
    relations: pa.Table,
    batch_size: int,
    device: torch.device,
    run_id: str,
) -> int:
    request_file = pq.ParquetFile(requests_path)
    missing = set(REQUEST_SCHEMA.names) - set(request_file.schema_arrow.names)
    if missing:
        raise ValueError(f"scoring request schema is missing: {sorted(missing)}")
    # These mappings depend on the dataset, not on the batch of requests.
    by_index = dict(zip(entities.column("idx").to_pylist(), entities.column("id").to_pylist(), strict=True))
    relation_ids = relations.column("id").to_pylist()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with pq.ParquetWriter(output_path, RESULT_SCHEMA, compression="zstd") as writer:
        for record_batch in request_file.iter_batches(batch_size=batch_size, columns=REQUEST_SCHEMA.names):
            batch = pa.Table.from_batches([record_batch], schema=REQUEST_SCHEMA)
            _validate_request_indices(batch, by_index, relation_ids)
            kind = batch.column("request_kind").to_pylist()
            if len(set(kind)) > 1:
                raise ValueError("each scoring request file must contain exactly one request_kind")
            state = training_state if kind and kind[0] == "calibration" else descriptive_state
            subject_index = torch.from_numpy(batch.column("subject_index").to_numpy(zero_copy_only=False)).to(device)
            relation_id = torch.from_numpy(batch.column("relation_id").to_numpy(zero_copy_only=False)).to(device)
            object_index = torch.from_numpy(batch.column("object_index").to_numpy(zero_copy_only=False)).to(device)
            context_index = torch.from_numpy(batch.column("context_index").to_numpy(zero_copy_only=False)).to(device)
            subjects = state[subject_index]
            objects = state[object_index]
            mask = context_index >= 0
            global_scores = model.decoder.score(subjects, relation_id, objects)  # pyright: ignore[reportAttributeAccessIssue]
            if bool(mask.any()):
                contexts = state[context_index.clamp_min(0)]
                raw_scores = model.decoder.score(  # pyright: ignore[reportAttributeAccessIssue]
                    subjects, relation_id, objects, contexts, mask
                )
            else:
                raw_scores = global_scores
            if kind and kind[0] == "calibration":
                training_raw = raw_scores
            else:
                training_subjects = training_state[subject_index]
                training_objects = training_state[object_index]
                if bool(mask.any()):
                    training_raw = model.decoder.score(
                        training_subjects,
                        relation_id,
                        training_objects,
                        training_state[context_index.clamp_min(0)],
                        mask,
                    )
                else:
                    training_raw = model.decoder.score(training_subjects, relation_id, training_objects)
            global_array = global_scores.float().cpu().numpy().astype(np.float32)
            raw_array = raw_scores.float().cpu().numpy().astype(np.float32)
            training_array = training_raw.float().cpu().numpy().astype(np.float32)
            if (
                not np.isfinite(raw_array).all()
                or not np.isfinite(global_array).all()
                or not np.isfinite(training_array).all()
            ):
                raise ValueError("non-finite treatment score")
            result = pa.Table.from_arrays(
                [pa.array([run_id] * batch.num_rows)]
                + [batch.column(name) for name in REQUEST_KEY_COLUMNS]
                + [
                    pa.array(raw_array),
                    pa.array(global_array),
                    pa.array(training_array),
                    pa.array(raw_array - global_array),
                ],
                schema=RESULT_SCHEMA,
            )
            writer.write_table(result)
            rows += result.num_rows
    return rows


def infer_dataset(
    root: Path,
    request_path: Path,
    calibration_request_path: Path,
    output: Path,
    checkpoint_path: Path,
    *,
    run_id: str,
    config_sha256: str,
    device: str = "cuda",
    batch_size: int = 4096,
    text_store: TextStore = "host_fp32",
    excluded_statement_ids: Sequence[int] | None = None,
    include_publications: bool = True,
    biolink_opposites: bool = False,
) -> dict[str, Any]:
    """Export hidden states and stream family-conditioned scores with no ranking on Modal."""
    started = time.perf_counter()
    document = json.loads((root / "manifest.json").read_text())
    manifest = DatasetManifest.model_validate(document)
    if manifest.schema_version < 4:
        raise ValueError("family inference requires prepared dataset schema 4 or newer")
    if manifest.unresolved_family_contexts:
        raise ValueError("family inference refuses datasets with unresolved population_context qualifiers")
    validate_checksums(root, manifest.checksums)
    selected_checkpoint = checkpoint_path
    checkpoint = torch.load(selected_checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["config_hash"] != config_sha256:
        raise ValueError("inference checkpoint configuration does not match its dataset")
    excluded = canonical_statement_ids(excluded_statement_ids or [])
    exclusion_sha256 = statement_exclusion_hash(excluded) if excluded else None
    checkpoint_metrics = checkpoint.get("metrics", {})
    if checkpoint_metrics.get("statement_exclusion_sha256") != exclusion_sha256:
        raise ValueError("inference clinical exclusions do not match the training checkpoint")
    if checkpoint_metrics.get("include_publications", True) != include_publications:
        raise ValueError("inference publication toggle does not match the training checkpoint")
    if bool(checkpoint_metrics.get("biolink_opposites", False)) != biolink_opposites:
        raise ValueError("inference Biolink opposite toggle does not match the training checkpoint")
    opposite = biolink_opposite_relation_ids(root) if biolink_opposites else None
    opposites_sha256 = checkpoint_metrics.get("biolink_opposites_sha256") if biolink_opposites else None
    if biolink_opposites and opposites_sha256 != load_topology_config().config_sha256:
        raise ValueError("inference Biolink opposite topology does not match the training checkpoint")
    opposite_tensor = torch.from_numpy(opposite) if opposite is not None else None
    arrays = _arrays(root, manifest)
    entities = pq.read_table(root / "entities.parquet", columns=["id", "idx"])
    relations = pq.read_table(root / "relations.parquet", columns=["id", "idx"])
    if entities.column("idx").to_pylist() != list(range(manifest.entities)):
        raise ValueError("entity indices must be dense and ordered for z_node export")
    resolved_device = torch.device(device)
    text_dtype, text_device = resolve_text_store(text_store, resolved_device)
    model = build_model(
        document,
        root,
        edge_type_count=manifest.edge_type_count,
        seed=0,
        text_dtype=text_dtype,
        text_device=text_device,
        excluded_statement_ids=excluded,
        include_publications=include_publications,
    )
    load_scoring_state(model, checkpoint["state"])
    model.to(resolved_device)
    model.eval()
    encode_started = time.perf_counter()
    descriptive = _encode(
        model, arrays, manifest.entities, resolved_device, "all", manifest.edge_type_count, excluded, opposite_tensor
    )
    training = _encode(
        model, arrays, manifest.entities, resolved_device, "train", manifest.edge_type_count, excluded, opposite_tensor
    )
    dimension = int(checkpoint["state"]["decoder.projection.weight"].shape[1])
    if descriptive.shape != (manifest.entities, dimension) or training.shape != (manifest.entities, dimension):
        raise ValueError("checkpoint dimension does not match exported z_node")
    encode_seconds = time.perf_counter() - encode_started
    output.mkdir(parents=True, exist_ok=True)
    entity_ids = entities.column("id")
    indices = entities.column("idx")
    with pq.ParquetWriter(output / "node-embeddings.parquet", NODE_EMBEDDING_SCHEMA, compression="zstd") as writer:
        for scope, state in (("all", descriptive), ("train", training)):
            vectors = state.float().cpu().numpy()
            for start in range(0, manifest.entities, batch_size):
                stop = min(start + batch_size, manifest.entities)
                writer.write_table(
                    pa.Table.from_arrays(
                        [
                            pa.array([run_id] * (stop - start)),
                            entity_ids.slice(start, stop - start),
                            indices.slice(start, stop - start),
                            pa.array([scope] * (stop - start)),
                            pa.array([dimension] * (stop - start), pa.int32()),
                            pa.array(vectors[start:stop].tolist(), pa.list_(pa.float32())),
                        ],
                        schema=NODE_EMBEDDING_SCHEMA,
                    )
                )
    score_started = time.perf_counter()
    score_rows = _score_requests(
        model,
        request_path,
        output / "scores.parquet",
        descriptive,
        training,
        entities,
        relations,
        batch_size,
        resolved_device,
        run_id,
    )
    calibration_rows = _score_requests(
        model,
        calibration_request_path,
        output / "calibration-scores.parquet",
        descriptive,
        training,
        entities,
        relations,
        batch_size,
        resolved_device,
        run_id,
    )
    score_seconds = time.perf_counter() - score_started
    stats: dict[str, Any] = {
        "schema_version": 1,
        "mode": "inference",
        "run_id": run_id,
        "dataset_id": manifest.dataset_id,
        "snapshot_id": manifest.snapshot_id,
        "checkpoint_sha256": sha256_file(selected_checkpoint),
        "checkpoint_config_hash": config_sha256,
        "request_sha256": sha256_file(request_path),
        "calibration_request_sha256": sha256_file(calibration_request_path),
        "device": str(resolved_device),
        "text_store": text_store,
        "excluded_statement_ids": len(excluded),
        "statement_exclusion_sha256": exclusion_sha256,
        "include_publications": include_publications,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "entities": manifest.entities,
        "statements": manifest.statements,
        "dimension": dimension,
        "score_rows": score_rows,
        "calibration_rows": calibration_rows,
        "batch_size": batch_size,
        "encode_seconds": encode_seconds,
        "score_seconds": score_seconds,
        "remote_wall_seconds": time.perf_counter() - started,
        "cuda_peak_bytes": torch.cuda.max_memory_allocated(resolved_device) if resolved_device.type == "cuda" else 0,
    }
    if opposite is not None:
        stats.update(
            biolink_opposites=True,
            biolink_opposites_sha256=opposites_sha256,
            mapped_opposite_relations=int((opposite >= 0).sum()),
        )
    atomic_write_json(output / "inference-stats.json", stats)
    stats["checksums"] = {name: sha256_file(output / name) for name in CHECKSUMMED_INFERENCE_OUTPUTS}
    return stats


def write_request_batches(path: Path, batches: Iterable[pa.Table]) -> None:
    """Atomically stream request batches with one canonical schema and bounded memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    with pq.ParquetWriter(temporary, REQUEST_SCHEMA, compression="zstd", version="2.6") as writer:
        for batch in batches:
            if not batch.schema.equals(REQUEST_SCHEMA):
                raise ValueError("request batch does not match REQUEST_SCHEMA")
            writer.write_table(batch)
    temporary.replace(path)


def write_empty_requests(path: Path, kind: Literal["candidate", "calibration"]) -> None:
    del kind
    empty = pa.Table.from_arrays([pa.array([], field.type) for field in REQUEST_SCHEMA], schema=REQUEST_SCHEMA)
    write_request_batches(path, [empty])
