from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from analysis_support import prepared_dataset

from ced.acquisition.base import sha256_file
from ced.analysis.treatments import build_treatment_inputs, candidate_request_batches
from ced.model.inference import (
    CHECKSUMMED_INFERENCE_OUTPUTS,
    REQUEST_SCHEMA,
    _messages,
    _validate_request_indices,
    infer_dataset,
)
from ced.model.schemas import TensorRef
from ced.model.training import build_model


def inference_inputs(runtime, dataset):
    result = build_treatment_inputs(
        pq.read_table(runtime.artifact_path("snapshots/analysis-snapshot/statements/part-00000.parquet")),
        pq.read_table(dataset / "entities.parquet"),
        pq.read_table(dataset / "relations.parquet"),
        pq.read_table(dataset / "topology.parquet"),
        runtime.analysis,
        negative_count=2,
        split_seed=17,
    )
    return pa.concat_tables(list(candidate_request_batches(result.request_plan, batch_size=7))), pa.Table.from_pylist(
        result.calibration_requests, schema=REQUEST_SCHEMA
    )


def test_infer_dataset_exports_hidden_states_scores_and_local_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    document = json.loads((dataset / "manifest.json").read_text())
    document["checksums"]["topology.parquet"] = sha256_file(dataset / "topology.parquet")
    (dataset / "manifest.json").write_text(json.dumps(document))
    model = build_model(document, dataset, document["edge_type_count"], seed=0)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"state": model.state_dict(), "config_hash": "test-config", "metrics": {}}, checkpoint)
    requests, calibration = inference_inputs(runtime, dataset)
    request_path = tmp_path / "requests.parquet"
    calibration_path = tmp_path / "calibration.parquet"
    pq.write_table(requests, request_path)
    pq.write_table(calibration, calibration_path)
    output = tmp_path / "output"
    stats = infer_dataset(
        dataset,
        request_path,
        calibration_path,
        output,
        checkpoint,
        run_id="run-a",
        config_sha256="test-config",
        device="cpu",
        batch_size=7,
    )
    entities = pq.read_table(dataset / "entities.parquet")
    embeddings = pq.read_table(output / "node-embeddings.parquet")
    assert embeddings.num_rows == entities.num_rows * 2
    assert set(embeddings.column("message_scope").to_pylist()) == {"all", "train"}
    assert set(embeddings.column("run_id").to_pylist()) == {"run-a"}
    exported_ids = {row["entity_id"] for row in embeddings.to_pylist()}
    assert exported_ids == set(entities.column("id").to_pylist())
    assert set(embeddings.column("dimension").to_pylist()) == {32}
    scores = pq.read_table(output / "scores.parquet").to_pylist()
    assert len(scores) == requests.num_rows
    assert {row["run_id"] for row in scores} == {"run-a"}
    assert any(row["context_id"] is not None for row in scores)
    assert all(row["raw_score"] == row["global_raw_score"] for row in scores)  # zero-initialized context projection
    calibration_scores = pq.read_table(output / "calibration-scores.parquet").to_pylist()
    assert all(row["raw_score"] == row["training_raw_score"] for row in calibration_scores)
    assert stats["score_rows"] == len(scores)
    assert stats["request_sha256"] == sha256_file(request_path)
    assert set(stats["checksums"]) == set(CHECKSUMMED_INFERENCE_OUTPUTS)


def test_infer_dataset_rejects_checkpoint_config_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    document = json.loads((dataset / "manifest.json").read_text())
    document["checksums"]["topology.parquet"] = sha256_file(dataset / "topology.parquet")
    (dataset / "manifest.json").write_text(json.dumps(document))
    model = build_model(document, dataset, document["edge_type_count"], seed=0)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"state": model.state_dict(), "config_hash": "actual", "metrics": {}}, checkpoint)
    requests, calibration = inference_inputs(runtime, dataset)
    pq.write_table(requests, tmp_path / "requests.parquet")
    pq.write_table(calibration, tmp_path / "calibration.parquet")
    with pytest.raises(ValueError, match="configuration does not match"):
        infer_dataset(
            dataset,
            tmp_path / "requests.parquet",
            tmp_path / "calibration.parquet",
            tmp_path / "output",
            checkpoint,
            run_id="run-a",
            config_sha256="expected",
            device="cpu",
        )


def test_request_indices_are_validated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    requests, _ = inference_inputs(runtime, dataset)
    entities = pq.read_table(dataset / "entities.parquet", columns=["id", "idx"])
    relations = pq.read_table(dataset / "relations.parquet", columns=["id", "idx"])
    by_index = dict(zip(entities.column("idx").to_pylist(), entities.column("id").to_pylist(), strict=True))
    relation_ids = relations.column("id").to_pylist()
    _validate_request_indices(requests.slice(0, 2), by_index, relation_ids)
    stale = requests.slice(0, 1).to_pylist()
    stale[0]["subject_index"] += 1
    with pytest.raises(ValueError, match="stale subject index"):
        _validate_request_indices(pa.Table.from_pylist(stale, schema=REQUEST_SCHEMA), by_index, relation_ids)
    global_row = next(row for row in requests.to_pylist() if row["context_id"] is None)
    global_row["context_index"] = 0
    with pytest.raises(ValueError, match="context_index=-1"):
        _validate_request_indices(pa.Table.from_pylist([global_row], schema=REQUEST_SCHEMA), by_index, relation_ids)


def test_message_scopes_use_all_edges_only_for_descriptive_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, dataset = prepared_dataset(tmp_path, monkeypatch)
    document = json.loads((dataset / "manifest.json").read_text())
    arrays = {
        name: TensorRef.model_validate(reference).load(dataset) for name, reference in document["tensors"].items()
    }
    train_edges, train_statements, _, _, _ = _messages(arrays, "train")
    all_edges, all_statements, _, _, _ = _messages(arrays, "all")
    assert all_edges.shape[1] == 2 * int((arrays["split"] < 3).sum())
    assert train_edges.shape[1] == 2 * int((arrays["split"] == 0).sum())
    assert all_statements.numel() == all_edges.shape[1]
    assert train_statements.numel() == train_edges.shape[1]
