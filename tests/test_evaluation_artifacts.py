"""Evaluation artifacts must not clobber training metrics or each other.

Why: the transfer plan always downloads container metrics into `metrics.json`, so evaluating
validation and then test used to destroy both the training record and the first report, and both
landed in one shared `evaluation.json`. US-005 selection must read validation metrics after a
test evaluation exists, and US-006 requires exact filtered validation and test metrics for every
run, so each evaluation is split-scoped and `metrics.json` stays training-owned.
"""

from __future__ import annotations

import json
from pathlib import Path

from ced.model.evaluation import preserve_training_metrics, write_evaluation_report

TRAINING = {"loss": 0.4125, "epochs": 12.0}
VALIDATION = {
    "support": 514090,
    "mrr": 0.31,
    "hits": {"hits@10": 0.52},
    "ced_family": {"support": 120, "mrr": 0.4, "hits": {"hits@10": 0.61}},
}
TEST = {"support": 514732, "mrr": 0.29, "hits": {"hits@10": 0.49}}


def _run_root(tmp_path: Path) -> Path:
    root = tmp_path / "run-1"
    root.mkdir()
    (root / "metrics.json").write_text(json.dumps(TRAINING), encoding="utf-8")
    return root


def _evaluate(root: Path, report: dict[str, object], *, split: str, ranking: str = "exact") -> Path:
    """Mirror evaluate_remote: snapshot, let the plan overwrite, then write the split artifact."""
    preserved = preserve_training_metrics(root)
    (root / "metrics.json").write_text(json.dumps(report), encoding="utf-8")
    downloaded = json.loads((root / "metrics.json").read_text())
    return write_evaluation_report(root, downloaded, split=split, ranking=ranking, training_metrics=preserved)


def test_validation_and_test_reports_coexist_and_training_metrics_survive(tmp_path: Path) -> None:
    root = _run_root(tmp_path)

    _evaluate(root, VALIDATION, split="validation")
    _evaluate(root, TEST, split="test")

    validation = json.loads((root / "evaluation-validation-exact.json").read_text())
    test = json.loads((root / "evaluation-test-exact.json").read_text())
    assert validation["support"] == 514090
    assert validation["ced_family"]["hits"]["hits@10"] == 0.61
    assert validation["split"] == "validation"
    assert validation["ranking"] == "exact"
    assert test["support"] == 514732
    assert test["split"] == "test"
    assert json.loads((root / "metrics.json").read_text()) == TRAINING


def test_ranking_is_part_of_the_artifact_name(tmp_path: Path) -> None:
    """A sampled re-run must not overwrite the exact ranking used for selection."""
    root = _run_root(tmp_path)

    _evaluate(root, VALIDATION, split="validation", ranking="exact")
    _evaluate(root, {"support": 514090, "mrr": 0.3, "hits": {"hits@10": 0.5}}, split="validation", ranking="sampled")

    assert json.loads((root / "evaluation-validation-exact.json").read_text())["mrr"] == 0.31
    assert json.loads((root / "evaluation-validation-sampled.json").read_text())["ranking"] == "sampled"


def test_missing_training_metrics_neither_invents_nor_blocks_the_report(tmp_path: Path) -> None:
    """An interrupted training run has no metrics.json; the evaluation must still persist."""
    root = tmp_path / "run-partial"
    root.mkdir()

    assert preserve_training_metrics(root) is None
    path = write_evaluation_report(root, TEST, split="test", ranking="exact", training_metrics=None)

    assert path == root / "evaluation-test-exact.json"
    assert json.loads(path.read_text())["mrr"] == 0.29
    assert not (root / "metrics.json").exists()
