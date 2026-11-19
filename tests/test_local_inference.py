from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from analysis_support import make_run, prepared_dataset

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.local_inference import inference_local
from ced.model.inference import CHECKSUMMED_INFERENCE_OUTPUTS


def test_local_inference_writes_and_reuses_modal_compatible_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    run_root = make_run(runtime, dataset, "run-a")
    atomic_write_json(run_root / "checkpoint.json", {"config_hash": "test-config"})
    guards = []
    monkeypatch.setattr("ced.local_inference.require_gpu_worker", lambda runtime: guards.append(runtime))
    monkeypatch.setattr(
        "ced.local_inference.validate_checkpoint", lambda root, config: sha256_file(root / "checkpoint.pt")
    )
    released = []
    monkeypatch.setattr("ced.local_inference.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("ced.local_inference.torch.cuda.empty_cache", lambda: released.append(True))
    calls = []

    def fake_infer(root, requests, calibration, output, checkpoint, **kwargs):
        started = time.perf_counter()
        calls.append(kwargs)
        for name in CHECKSUMMED_INFERENCE_OUTPUTS:
            (output / name).write_bytes(f"{name}:run-a".encode())
        stats = {
            "checkpoint_sha256": sha256_file(checkpoint),
            "request_sha256": sha256_file(requests),
            "calibration_request_sha256": sha256_file(calibration),
            "text_store": kwargs["text_store"],
            "device": kwargs["device"],
            "remote_wall_seconds": time.perf_counter() - started,
        }
        atomic_write_json(output / "inference-stats.json", stats)
        return {
            **stats,
            "checksums": {name: sha256_file(output / name) for name in CHECKSUMMED_INFERENCE_OUTPUTS},
        }

    monkeypatch.setattr("ced.local_inference.infer_dataset", fake_infer)
    analysis = tmp_path / "analysis"
    requests = analysis / "inputs/scoring-requests.parquet"
    calibration = analysis / "inputs/calibration-requests.parquet"
    requests.parent.mkdir(parents=True)
    requests.write_bytes(b"requests")
    calibration.write_bytes(b"calibration")

    output = inference_local(runtime, "run-a", analysis, text_store="host_fp16")

    assert calls == [
        {
            "run_id": "run-a",
            "config_sha256": "test-config",
            "device": "cuda",
            "batch_size": 4096,
            "text_store": "host_fp16",
        }
    ]
    stats = json.loads((output / "inference-stats.json").read_text())
    assert stats["downloaded_bytes"] == 0
    assert stats["local_download_seconds"] == 0
    assert stats["local_wall_seconds"] >= stats["remote_wall_seconds"] >= 0
    assert set(stats["artifact_sha256"]) == set(CHECKSUMMED_INFERENCE_OUTPUTS)
    assert released == [True]

    assert inference_local(runtime, "run-a", analysis, text_store="host_fp16") == output
    assert len(calls) == len(guards) == 1
    with pytest.raises(ValueError, match="different device or text-store"):
        inference_local(runtime, "run-a", analysis, text_store="host_fp32")
    assert len(guards) == 1
    (run_root / "checkpoint.pt").write_bytes(b"checkpoint-changed")
    with pytest.raises(ValueError, match="different checkpoint"):
        inference_local(runtime, "run-a", analysis, text_store="host_fp16")
    assert len(calls) == len(guards) == 1


def test_local_inference_rejects_registered_checkpoint_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    run_root = make_run(runtime, dataset, "run-a")
    atomic_write_json(run_root / "checkpoint.json", {"config_hash": "test-config"})
    config = json.loads((run_root / "run-config.json").read_text())
    config["checkpoint_sha256"] = "0" * 64
    atomic_write_json(run_root / "run-config.json", config)
    monkeypatch.setattr("ced.local_inference.require_gpu_worker", lambda runtime: None)
    monkeypatch.setattr("ced.local_inference.validate_checkpoint", lambda root, config: "1" * 64)
    with pytest.raises(ValueError, match="registered run configuration"):
        inference_local(runtime, "run-a", tmp_path / "analysis")
