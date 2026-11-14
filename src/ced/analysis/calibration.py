from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from ced.analysis.schemas import RANKING_SCHEMA
from ced.analysis.treatments import RankingOutputs
from ced.config.models import AnalysisSettings

_PLATT_PENALTY = 1e-3


@dataclass(frozen=True)
class PlattModel:
    slope: float
    intercept: float
    covariance: np.ndarray

    def predict(self, scores: np.ndarray) -> np.ndarray:
        logits = np.clip(self.slope * scores + self.intercept, -700, 700)
        return 1.0 / (1.0 + np.exp(-logits))


@dataclass(frozen=True)
class CalibrationFit:
    calibration_id: str
    model: PlattModel | None
    status: str
    positives: int
    negatives: int
    families: int


@dataclass(frozen=True)
class CalibrationOutputs:
    predictions: list[dict[str, Any]]
    metrics: list[dict[str, Any]]
    bins: list[dict[str, Any]]
    fits: dict[tuple[str, str], CalibrationFit]


def fit_platt(scores: np.ndarray, labels: np.ndarray) -> PlattModel:
    """Fit two-parameter logistic calibration by stable Newton iterations with covariance."""
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("Platt calibration requires aligned finite score vectors")
    if not set(np.unique(y)).issubset({0.0, 1.0}) or len(np.unique(y)) < 2:
        raise ValueError("Platt calibration requires both binary classes")
    mean = float(x.mean())
    scale = float(x.std())
    scale = scale if scale > 1e-12 else 1.0
    standardized = (x - mean) / scale
    design = np.column_stack((standardized, np.ones_like(standardized)))
    parameters = np.zeros(2, dtype=np.float64)
    converged = False
    for _iteration in range(100):
        logits = np.clip(design @ parameters, -700, 700)
        probability = 1 / (1 + np.exp(-logits))
        gradient = design.T @ (y - probability) - _PLATT_PENALTY * parameters
        weights = np.clip(probability * (1 - probability), 1e-12, None)
        hessian = design.T @ (design * weights[:, None]) + np.eye(2) * _PLATT_PENALTY
        step = np.linalg.solve(hessian, gradient)
        if not np.isfinite(step).all():
            raise ValueError("non-finite Platt Newton step")
        objective = float(
            np.sum(np.logaddexp(0, logits) - y * logits) + 0.5 * _PLATT_PENALTY * np.square(parameters).sum()
        )
        accepted = False
        for _backtrack in range(30):
            candidate = parameters + step
            candidate_logits = np.clip(design @ candidate, -700, 700)
            candidate_objective = float(
                np.sum(np.logaddexp(0, candidate_logits) - y * candidate_logits)
                + 0.5 * _PLATT_PENALTY * np.square(candidate).sum()
            )
            if candidate_objective <= objective + 1e-12:
                parameters = candidate
                converged = bool(np.max(np.abs(step)) < 1e-8)
                accepted = True
                break
            step *= 0.5
        if not accepted:
            raise ValueError("Platt optimization failed to find a descending step")
        if converged:
            break
    if not converged:
        raise ValueError("Platt optimization did not converge in 100 iterations")
    probability = 1 / (1 + np.exp(-np.clip(design @ parameters, -700, 700)))
    weights = np.clip(probability * (1 - probability), 1e-12, None)
    covariance = np.linalg.pinv(design.T @ (design * weights[:, None]) + np.eye(2) * _PLATT_PENALTY)
    transform = np.array([[1 / scale, 0], [-mean / scale, 1]], dtype=np.float64)
    raw_parameters = transform @ parameters
    return PlattModel(float(raw_parameters[0]), float(raw_parameters[1]), transform @ covariance @ transform.T)


def aggregate_calibration_scores(run_scores: dict[str, pa.Table]) -> list[dict[str, Any]]:
    if not run_scores:
        raise ValueError("calibration requires at least one inference run")
    connection = duckdb.connect()
    try:
        unions = []
        for index, (run_id, table) in enumerate(sorted(run_scores.items())):
            if set(table.column("run_id").to_pylist()) - {run_id}:
                raise ValueError(f"calibration score table run_id does not match {run_id}")
            connection.register(f"calibration_{index}", table)
            unions.append(f"SELECT * FROM calibration_{index}")
        connection.register("calibration_scores", connection.execute(" UNION ALL ".join(unions)).fetch_arrow_table())
        return (
            connection.execute(
                """SELECT predicate, CASE WHEN context_id IS NULL THEN 'global' ELSE 'family' END AS scope,
                statement_id, group_id, split, context_id AS family_id, label,
                avg(training_raw_score) AS raw_score_mean
            FROM calibration_scores
            GROUP BY predicate, context_id, statement_id, group_id, split, label
            ORDER BY predicate, scope, split, statement_id"""
            )
            .fetch_arrow_table()
            .to_pylist()
        )
    finally:
        connection.close()


def _calibration_id(predicate: str, scope: str, rows: list[dict[str, Any]], run_ids: list[str]) -> str:
    identity = [
        {"statement_id": row["statement_id"], "label": row["label"], "score": row["raw_score_mean"]}
        for row in rows
        if row["split"] == "validation"
    ]
    payload = f"{predicate}\0{scope}\0{sorted(run_ids)}\0{identity}".encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def _fit_group(
    predicate: str, scope: str, rows: list[dict[str, Any]], settings: AnalysisSettings, run_ids: list[str]
) -> CalibrationFit:
    validation = [row for row in rows if row["split"] == "validation"]
    positives = sum(int(row["label"] == 1) for row in validation)
    negatives = sum(int(row["label"] == 0) for row in validation)
    families = len({row["family_id"] or "global" for row in validation})
    calibration_id = _calibration_id(predicate, scope, rows, run_ids)
    required_families = settings.calibration_min_families if scope == "family" else 1
    if (
        positives < settings.calibration_min_positives
        or negatives < settings.calibration_min_negatives
        or families < required_families
    ):
        return CalibrationFit(calibration_id, None, "insufficient_support", positives, negatives, families)
    try:
        model = fit_platt(
            np.array([row["raw_score_mean"] for row in validation]),
            np.array([row["label"] for row in validation]),
        )
    except ValueError:
        return CalibrationFit(calibration_id, None, "optimization_failed", positives, negatives, families)
    return CalibrationFit(calibration_id, model, "fitted", positives, negatives, families)


def _metrics(labels: np.ndarray, probabilities: np.ndarray, bins: int) -> tuple[float, float, float]:
    if not len(labels):
        return math.nan, math.nan, math.nan
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    brier = float(np.mean(np.square(probabilities - labels)))
    log_loss = -float(np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped)))
    ece = 0.0
    for index in range(bins):
        selected = (probabilities >= index / bins) & (
            probabilities < (index + 1) / bins if index + 1 < bins else probabilities <= 1
        )
        if selected.any():
            ece += float(selected.mean()) * abs(float(probabilities[selected].mean() - labels[selected].mean()))
    return brier, ece, log_loss


def calibrate(run_scores: dict[str, pa.Table], settings: AnalysisSettings) -> CalibrationOutputs:
    aggregated = aggregate_calibration_scores(run_scores)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in aggregated:
        groups.setdefault((row["predicate"], row["scope"]), []).append(row)
    fits = {key: _fit_group(key[0], key[1], rows, settings, sorted(run_scores)) for key, rows in sorted(groups.items())}
    predictions: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    reliability: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items()):
        predicate, scope = key
        fit = fits[key]
        for row in rows:
            probability = fit.model.predict(np.array([row["raw_score_mean"]]))[0] if fit.model else None
            predictions.append(
                {
                    **{
                        field: row[field]
                        for field in (
                            "predicate",
                            "scope",
                            "statement_id",
                            "group_id",
                            "split",
                            "family_id",
                            "label",
                            "raw_score_mean",
                        )
                    },
                    "probability_mean": float(probability) if probability is not None else None,
                    "probability_status": "calibrated_association_probability" if fit.model else fit.status,
                    "calibration_id": fit.calibration_id,
                }
            )
        for split in ("validation", "test"):
            selected = [row for row in rows if row["split"] == split]
            labels = np.array([row["label"] for row in selected], dtype=np.float64)
            probabilities = (
                fit.model.predict(np.array([row["raw_score_mean"] for row in selected]))
                if fit.model and selected
                else np.array([], dtype=np.float64)
            )
            brier, ece, log_loss = (
                _metrics(labels, probabilities, settings.calibration_bins) if fit.model else (math.nan,) * 3
            )
            metrics.append(
                {
                    "predicate": predicate,
                    "scope": scope,
                    "split": split,
                    "calibration_id": fit.calibration_id,
                    "status": fit.status,
                    "positives": int(labels.sum()),
                    "negatives": int(len(labels) - labels.sum()),
                    "families": len({row["family_id"] or "global" for row in selected}),
                    "brier_score": brier if math.isfinite(brier) else None,
                    "ece": ece if math.isfinite(ece) else None,
                    "log_loss": log_loss if math.isfinite(log_loss) else None,
                    "slope": fit.model.slope if fit.model else None,
                    "intercept": fit.model.intercept if fit.model else None,
                    "slope_se": float(np.sqrt(fit.model.covariance[0, 0])) if fit.model else None,
                    "intercept_se": float(np.sqrt(fit.model.covariance[1, 1])) if fit.model else None,
                    "cov_00": float(fit.model.covariance[0, 0]) if fit.model else None,
                    "cov_01": float(fit.model.covariance[0, 1]) if fit.model else None,
                    "cov_11": float(fit.model.covariance[1, 1]) if fit.model else None,
                }
            )
            for index in range(settings.calibration_bins):
                lower, upper = index / settings.calibration_bins, (index + 1) / settings.calibration_bins
                selected_bins = (probabilities >= lower) & (
                    probabilities < upper if index + 1 < settings.calibration_bins else probabilities <= 1
                )
                count = int(selected_bins.sum())
                reliability.append(
                    {
                        "predicate": predicate,
                        "scope": scope,
                        "split": split,
                        "calibration_id": fit.calibration_id,
                        "bin": index,
                        "lower": lower,
                        "upper": upper,
                        "count": count,
                        "mean_prediction": float(probabilities[selected_bins].mean()) if count else None,
                        "observed_fraction": float(labels[selected_bins].mean()) if count else None,
                    }
                )
    return CalibrationOutputs(predictions, metrics, reliability, fits)


def _apply_to_table(table: pa.Table, fits: dict[tuple[str, str], CalibrationFit]) -> pa.Table:
    if not table.num_rows:
        return table
    predicates = np.array(table.column("predicate").to_pylist())
    scopes = np.array([str(value).split("_", 1)[0] for value in table.column("scope").to_pylist()])
    scores = table.column("calibration_score_mean").to_numpy(zero_copy_only=False)
    probabilities = np.full(table.num_rows, np.nan)
    calibrated = np.zeros(table.num_rows, dtype=bool)
    statuses = np.full(table.num_rows, "insufficient_support", dtype=object)
    identifiers = np.full(table.num_rows, None, dtype=object)
    for (predicate, scope), fit in fits.items():
        selected = (predicates == predicate) & (scopes == scope)
        if not selected.any():
            continue
        identifiers[selected] = fit.calibration_id
        statuses[selected] = fit.status
        if fit.model:
            probabilities[selected] = fit.model.predict(scores[selected])
            calibrated[selected] = True
            statuses[selected] = "calibrated_on_mean_training_score"
    return (
        table.set_column(
            RANKING_FIELD_INDICES["probability_mean"], "probability_mean", pa.array(probabilities, mask=~calibrated)
        )
        .set_column(RANKING_FIELD_INDICES["probability_status"], "probability_status", pa.array(statuses))
        .set_column(RANKING_FIELD_INDICES["calibration_id"], "calibration_id", pa.array(identifiers))
    )


RANKING_FIELD_INDICES = {
    name: RANKING_SCHEMA.get_field_index(name) for name in ("probability_mean", "probability_status", "calibration_id")
}


def apply_ranking_calibration(outputs: RankingOutputs, fits: dict[tuple[str, str], CalibrationFit]) -> RankingOutputs:
    return RankingOutputs(
        *[
            _apply_to_table(table, fits)
            for table in (outputs.global_rankings, outputs.family_rankings, outputs.novel, outputs.procedures)
        ]
    )
