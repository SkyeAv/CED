from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq
import pytest
from analysis_support import fake_inference, make_run, prepared_dataset

from ced.acquisition.base import sha256_file
from ced.analysis.io import read_table, validate_analysis
from ced.analysis.pipeline import analyze, regenerate_figures
from ced.config.models import TextEncodingSettings
from ced.model.encoding import encode_dataset_text


@pytest.mark.parametrize("backend", ["modal", "local"])
def test_end_to_end_analysis_reuses_inference_and_figure_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: Literal["modal", "local"]
) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    runtime.text_encoding = TextEncodingSettings(provider="random", dimension=8, batch_size=2)
    runtime.analysis.inference_backend = backend
    monkeypatch.setattr("ced.model.encoding.require_cpu_worker", lambda runtime: None)
    encode_dataset_text(runtime, dataset.name)
    document = json.loads((dataset / "manifest.json").read_text())
    # The execution is synthetic, but the analysis guard still requires a declared
    # non-random provider. All semantic tensors are real generated fixture artifacts.
    document["features"]["dense"]["provider"] = "test_semantic_fixture"
    (dataset / "manifest.json").write_text(json.dumps(document))
    for run_id in ("run-a", "run-b"):
        make_run(runtime, dataset, run_id)
    calls = []

    def record_inference(runtime, run_id, analysis_root, **kwargs):
        assert kwargs["text_store"] == "host_fp32"
        calls.append(run_id)
        return fake_inference(runtime, run_id, analysis_root, **kwargs)

    target = "ced.local_inference.inference_local" if backend == "local" else "ced.modal_app.inference_remote"
    monkeypatch.setattr(target, record_inference)
    monkeypatch.setattr("ced.preflight.require_cpu_worker", lambda runtime: None)
    root = analyze(runtime, ["run-b", "run-a"], analysis_id="ab-test", assume_yes=True)
    assert sorted(calls) == ["run-a", "run-b"]
    assert read_table(root, "family_profiles").num_rows == 4
    assert read_table(root, "cluster_stability").num_rows > 0
    assert read_table(root, "datamap_coordinates").num_rows > 4
    assert read_table(root, "family_treatment_rankings").num_rows == 48
    assert read_table(root, "calibration_predictions").num_rows > 0
    assert read_table(root, "inference_stats").num_rows == 2
    assert len(list((root / "treatments/scorecards").glob("*.md"))) == 4
    for figure in ("figure-1-workflow", "figure-2-family-atlas", "figure-3-treatment-predictions"):
        assert (root / f"paper/figures/{figure}.png").read_bytes().startswith(b"\x89PNG")
        assert (root / f"paper/figures/{figure}.pdf").read_bytes().startswith(b"%PDF")
    manifest = validate_analysis(root)
    assert manifest.scope == ["A", "B"]
    assert all("explanation" not in path for path in manifest.artifacts)
    request_path = root / "inputs/scoring-requests.parquet"
    score_path = root / "runs/run-a/scores.parquet"
    before = sha256_file(request_path), sha256_file(score_path)
    assert analyze(runtime, ["run-a", "run-b"], analysis_id="ab-test", assume_yes=True) == root
    assert len(calls) == 2
    regenerate_figures(runtime, "ab-test")
    assert before == (sha256_file(request_path), sha256_file(score_path))
    assert pq.read_table(score_path).column("run_id").to_pylist()[0] == "run-a"


def test_analysis_rejects_insufficient_seeds_and_bad_analysis_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    make_run(runtime, dataset, "run-a")
    monkeypatch.setattr("ced.preflight.require_cpu_worker", lambda runtime: None)
    with pytest.raises(ValueError, match="at least 2"):
        analyze(runtime, ["run-a"])
    with pytest.raises(ValueError, match="analysis ID"):
        regenerate_figures(runtime, "../escape")


def test_analysis_rejects_random_only_semantics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    for run_id in ("run-a", "run-b"):
        make_run(runtime, dataset, run_id)
    monkeypatch.setattr("ced.preflight.require_cpu_worker", lambda runtime: None)
    with pytest.raises(ValueError, match="random-only"):
        analyze(runtime, ["run-a", "run-b"])
