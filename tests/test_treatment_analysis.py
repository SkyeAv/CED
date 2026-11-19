from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from analysis_support import prepared_dataset, score_requests

from ced.analysis.calibration import apply_ranking_calibration, calibrate, fit_platt
from ced.analysis.io import read_table
from ced.analysis.scorecards import personalization_metrics, scorecard_rows, write_scorecards
from ced.analysis.treatments import (
    aggregate_rankings,
    build_treatment_inputs,
    candidate_request_batches,
    write_rankings,
)
from ced.model.inference import write_request_batches


def request_table(result) -> pa.Table:
    batches = list(candidate_request_batches(result.request_plan, batch_size=7))
    assert all(batch.num_rows <= 7 for batch in batches)
    return pa.concat_tables(batches)


def treatment_inputs(runtime, dataset):
    return build_treatment_inputs(
        pq.read_table(runtime.artifact_path("snapshots", "analysis-snapshot/statements/part-00000.parquet")),
        pq.read_table(dataset / "entities.parquet"),
        pq.read_table(dataset / "relations.parquet"),
        pq.read_table(dataset / "topology.parquet"),
        runtime.analysis,
        negative_count=2,
        split_seed=17,
    )


def test_frozen_candidates_requests_regulatory_and_negative_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    result = treatment_inputs(runtime, dataset)
    assert len(result.candidates) == 6
    assert request_table(result).num_rows == 6 * 2 * (1 + 4)
    assert len(result.observed) == 6
    assert {row["label"] for row in result.calibration_requests} == {0, 1}
    assert sum(row["label"] == 1 for row in result.calibration_requests) == 4
    assert sum(row["label"] == 0 for row in result.calibration_requests) == 8
    candidates = {row["candidate_id"]: row for row in result.candidates}
    assert candidates["CHEBI:D2"]["approval_status"] == "approved"
    assert candidates["CHEBI:D2"]["jurisdiction"] == "FDA"
    assert candidates["CHEBI:D2"]["approved_indications"] == ["MONDO:OTHER"]
    assert candidates["CHEBI:D3"]["safety_status"] == "contraindication_flagged"
    assert candidates["CHEBI:D4"]["safety_status"] == "not_flagged_in_available_evidence"
    known = {(row["subject"], row["predicate"]) for row in result.observed}
    assert all(
        (row["subject"], row["predicate"]) not in known for row in result.calibration_requests if row["label"] == 0
    )
    repeat = treatment_inputs(runtime, dataset)
    assert [row["request_id"] for row in repeat.calibration_requests] == [
        row["request_id"] for row in result.calibration_requests
    ]


def test_aggregate_rankings_preserves_predicates_scopes_novelty_and_procedures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    result = treatment_inputs(runtime, dataset)
    requests = request_table(result)
    outputs = aggregate_rankings(
        {"run-a": score_requests(requests, "run-a"), "run-b": score_requests(requests, "run-b")},
        result.candidates,
        result.observed,
        result.exclusions,
        runtime.analysis,
    )
    assert outputs.global_rankings.num_rows == 12
    assert outputs.family_rankings.num_rows == 48
    family = {
        (row["family_id"], row["predicate"], row["candidate_id"]): row for row in outputs.family_rankings.to_pylist()
    }
    known = family[("CED:Family_1", "biolink:applied_to_treat", "CHEBI:D1")]
    assert known["association_status"] == "known_family_association"
    assert known["supporting_evidence_ids"] == ["treatment-family-1"]
    new_to_family = family[("CED:Family_2", "biolink:applied_to_treat", "CHEBI:D1")]
    assert new_to_family["association_status"] == "new_to_family"
    off_label = family[("CED:Family_1", "biolink:applied_to_treat", "CHEBI:D2")]
    assert off_label["repurposing_status"] == "off_label"
    flagged = family[("CED:Family_1", "biolink:treats", "CHEBI:D3")]
    assert not flagged["unflagged"]
    assert flagged["safety_status"] == "contraindication_flagged"
    assert flagged["raw_score_std"] > 0
    assert all(row["candidate_id"] != "CHEBI:D3" for row in outputs.novel.to_pylist())
    assert all(row["candidate_kind"] == "procedure" for row in outputs.procedures.to_pylist())
    write_rankings(tmp_path, outputs)
    assert read_table(tmp_path, "family_treatment_rankings").num_rows == 48
    metrics = personalization_metrics(outputs.global_rankings, outputs.family_rankings, model_seeds=2, top_k=2)
    assert len(metrics) == 8
    assert all(row["model_seeds"] == 2 for row in metrics)
    cards = scorecard_rows(outputs.family_rankings, top_k=2)
    assert {row["section"] for row in cards} >= {"known", "novel", "procedure"}
    write_scorecards(tmp_path, cards, [f"CED:Family_{number}" for number in range(1, 5)])
    assert read_table(tmp_path, "family_scorecards").num_rows == len(cards)
    assert len(list((tmp_path / "treatments/scorecards").glob("*.md"))) == 4
    assert "not clinical-benefit probabilities" in (tmp_path / "treatments/scorecards/CED-Family-1.md").read_text()
    for run_id in ("run-a", "run-b"):
        pq.write_table(score_requests(requests, run_id), tmp_path / f"{run_id}.parquet")
    from_paths = aggregate_rankings(
        {run_id: tmp_path / f"{run_id}.parquet" for run_id in ("run-a", "run-b")},
        result.candidates,
        result.observed,
        result.exclusions,
        runtime.analysis,
        temp_directory=tmp_path / "spill",
    )
    assert from_paths.global_rankings.equals(outputs.global_rankings)
    assert from_paths.family_rankings.equals(outputs.family_rankings)
    assert from_paths.novel.equals(outputs.novel)
    assert from_paths.procedures.equals(outputs.procedures)


def test_request_and_path_validation_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    result = treatment_inputs(runtime, dataset)
    with pytest.raises(ValueError, match="batch size must be positive"):
        list(candidate_request_batches(result.request_plan, batch_size=0))
    with pytest.raises(ValueError, match="does not match REQUEST_SCHEMA"):
        write_request_batches(tmp_path / "invalid.parquet", [pa.table({"unexpected": [1]})])
    stale_path = tmp_path / "stale.parquet"
    pq.write_table(score_requests(request_table(result), "another-run"), stale_path)
    with pytest.raises(ValueError, match="score table run_id does not match run-a"):
        aggregate_rankings(
            {"run-a": stale_path},
            result.candidates,
            result.observed,
            result.exclusions,
            runtime.analysis,
        )


def test_calibration_insufficient_support_stays_null(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    result = treatment_inputs(runtime, dataset)
    calibration_requests = pa.Table.from_pylist(result.calibration_requests)
    scores = {"run-a": score_requests(calibration_requests, "run-a")}
    runtime.analysis.calibration_min_positives = 99
    outputs = calibrate(scores, runtime.analysis)
    assert outputs.fits
    assert all(fit.status == "insufficient_support" for fit in outputs.fits.values())
    assert all(row["probability_mean"] is None for row in outputs.predictions)
    assert all(row["brier_score"] is None for row in outputs.metrics)


def test_platt_fit_covariance_and_fitted_test_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.linspace(-2, 2, 40)
    y = (x + np.sin(np.arange(40) * 2.3) > 0).astype(float)
    model = fit_platt(x, y)
    probabilities = model.predict(x)
    assert np.all((probabilities > 0) & (probabilities < 1))
    assert model.covariance.shape == (2, 2)
    assert np.isfinite(model.covariance).all()
    runtime, dataset = prepared_dataset(tmp_path, monkeypatch)
    result = treatment_inputs(runtime, dataset)
    requests = pa.Table.from_pylist(result.calibration_requests)
    scores = {"run-a": score_requests(requests, "run-a"), "run-b": score_requests(requests, "run-b")}
    outputs = calibrate(scores, runtime.analysis)
    assert any(fit.status == "fitted" for fit in outputs.fits.values())
    test_metrics = [row for row in outputs.metrics if row["split"] == "test" and row["status"] == "fitted"]
    assert test_metrics
    assert all(row["brier_score"] is not None and row["ece"] is not None for row in test_metrics)
    assert all(row["slope_se"] is not None for row in test_metrics)
    assert len(outputs.bins) == len(outputs.fits) * 2 * runtime.analysis.calibration_bins
    rankings = aggregate_rankings(
        {
            "run-a": score_requests(request_table(result), "run-a"),
            "run-b": score_requests(request_table(result), "run-b"),
        },
        result.candidates,
        result.observed,
        result.exclusions,
        runtime.analysis,
    )
    calibrated = apply_ranking_calibration(rankings, outputs.fits)
    probabilities = calibrated.family_rankings.column("probability_mean").to_pylist()
    assert any(value is not None for value in probabilities)
