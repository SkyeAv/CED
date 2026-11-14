from __future__ import annotations

import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from analysis_support import prepared_dataset

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.models import ModalSettings
from ced.modal_plan import dataset_transfer_plan, execute_plan
from ced.model.inference import (
    CHECKSUMMED_INFERENCE_OUTPUTS,
    INFERENCE_OUTPUTS,
    NODE_EMBEDDING_SCHEMA,
    RESULT_SCHEMA,
    write_empty_requests,
)


class FakeVolume:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.removed = []

    def upload(self, files) -> None:
        pass

    def download(self, remote: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.root / remote.removeprefix("outputs/infer/"), local)

    def remove(self, remote: str, *, recursive: bool = False) -> None:
        self.removed.append((remote, recursive))

    def list(self, prefix: str) -> list[str]:
        return []


class FakeRunner:
    def __init__(self, checksums):
        self.checksums = checksums
        self.calls = []

    def call(self, function, payload):
        self.calls.append((function, payload))
        return {"checksums": self.checksums}

    def stream(self, function, payload):
        raise AssertionError("inference does not stream training batches")


def artifacts(root: Path) -> dict[str, str]:
    root.mkdir()
    pq.write_table(pa.Table.from_pylist([], schema=NODE_EMBEDDING_SCHEMA), root / "node-embeddings.parquet")
    (root / "z_node.safetensors").write_bytes(b"safe")
    pq.write_table(pa.Table.from_pylist([], schema=RESULT_SCHEMA), root / "scores.parquet")
    pq.write_table(pa.Table.from_pylist([], schema=RESULT_SCHEMA), root / "calibration-scores.parquet")
    atomic_write_json(root / "inference-stats.json", {"remote_wall_seconds": 0.01})
    return {name: sha256_file(root / name) for name in CHECKSUMMED_INFERENCE_OUTPUTS}


def test_infer_transfer_downloads_validates_and_records_local_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    runtime.modal = ModalSettings(retries=1)
    requests = tmp_path / "requests.parquet"
    calibration = tmp_path / "calibration.parquet"
    write_empty_requests(requests, "candidate")
    write_empty_requests(calibration, "calibration")
    plan = dataset_transfer_plan(
        dataset,
        runtime,
        "infer",
        extra_shared={
            "analysis/scoring-requests.parquet": requests,
            "analysis/calibration-requests.parquet": calibration,
        },
    )
    source = tmp_path / "remote"
    checksums = artifacts(source)
    runner = FakeRunner(checksums)
    volume = FakeVolume(source)
    output = tmp_path / "local"
    execute_plan(
        plan,
        runtime,
        volume,
        runner,
        output,
        payload_overrides={"run_id": "run-a", "config_sha256": "abc"},
    )
    assert {path.name for path in output.iterdir()} == set(INFERENCE_OUTPUTS)
    stats = json.loads((output / "inference-stats.json").read_text())
    assert stats["artifact_sha256"] == checksums
    assert stats["downloaded_bytes"] > 0
    assert stats["local_wall_seconds"] >= 0
    assert runner.calls[0][0] == "infer"
    assert runner.calls[0][1]["run_id"] == "run-a"
    assert ("outputs", True) in volume.removed


def test_infer_transfer_rejects_checksum_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    runtime.modal = ModalSettings(retries=1)
    request = tmp_path / "requests.parquet"
    calibration = tmp_path / "calibration.parquet"
    write_empty_requests(request, "candidate")
    write_empty_requests(calibration, "calibration")
    plan = dataset_transfer_plan(
        dataset,
        runtime,
        "infer",
        extra_shared={
            "analysis/scoring-requests.parquet": request,
            "analysis/calibration-requests.parquet": calibration,
        },
    )
    source = tmp_path / "remote"
    checksums = artifacts(source)
    checksums["scores.parquet"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        execute_plan(plan, runtime, FakeVolume(source), FakeRunner(checksums), tmp_path / "local")


def test_inference_plan_rejects_unsafe_extra_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    request = tmp_path / "requests.parquet"
    write_empty_requests(request, "candidate")
    with pytest.raises(ValueError, match="invalid extra shared"):
        dataset_transfer_plan(dataset, runtime, "infer", extra_shared={"../secret": request})
    with pytest.raises(FileNotFoundError, match="required inference"):
        dataset_transfer_plan(dataset, runtime, "infer", extra_shared={"analysis/missing": tmp_path / "missing"})
