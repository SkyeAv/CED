from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from ced.acquisition.base import sha256_file
from ced.model.clinical_baselines import summarize_grouped_cv
from ced.model.clinical_neural import MultitaskProfileScorer
from ced.model.clinical_profile import TARGET_KINDS, ClinicalStatement, TargetKind
from ced.model.clinical_representations import ClinicalRepresentations, RepresentationVectors
from ced.model.clinical_selection import (
    FeatureVariant,
    NeuralGrid,
    execute_neural_grid,
    load_neural_grid,
    materialize_neural_grid,
    select_clinical_methods,
    verify_neural_grid,
    write_neural_selection,
)


def fold_result(fold: int, rank: int, method: str) -> dict[str, object]:
    seen = fold == 0
    summary = {
        "support": 1,
        "mrr": 1.0 / rank,
        "hits@1": float(rank <= 1),
        "hits@3": float(rank <= 3),
        "hits@10": float(rank <= 10),
    }
    return {
        "split": "cv",
        "fold": fold,
        "metrics": {
            "phenotype": {
                **summary,
                "candidates": 12,
                "reference_support": 1,
                "seen": summary if seen else None,
                "unseen": None if seen else summary,
                "metric_status": "supported",
            }
        },
        "predictions": [
            {
                "group_id": f"CED:Family_{fold + 1}",
                "kind": "phenotype",
                "object": f"HP:{fold}",
                "fold": fold,
                "rank": rank,
                "frequency_rank": 5 if fold == 0 else 8,
                "method": method,
                "seen_in_reference": seen,
            }
        ],
    }


def test_checked_in_grid_is_complete_frozen_and_preregistered(tmp_path: Path) -> None:
    grid = load_neural_grid()
    cells = grid.cells()
    assert len(cells) == 32
    assert len(grid.seeds) == 2
    assert grid.negative_ratios == (8,)
    assert grid.directionality == "biolink_directed_v10"
    assert grid.biolink_opposites is True
    assert grid.biolink_opposites_sha256 == "a5cce08af02b811301cf735092e5b4e1138ce422549bea22fdd7d37298b09d49"
    assert set(grid.encoder_sources) == {"context_query", "text"}
    assert {variant.name for variant in grid.feature_variants} == {"core", "provenance"}
    assert {cell.head_sharing for cell in cells} == {"shared", "separate"}
    assert {cell.kernel_regularization for cell in cells} == {1.0}
    assert grid.epochs == 1000
    assert grid.learning_rate == 0.03
    assert grid.representation_sha256 == {"text": "8277eb5c926fd140b3121ac7b00ef96dabbc2b37e3611e397a7fbcb3959be82e"}
    assert grid.preregistration_note is not None
    assert "unexecuted us017-context-v1" in grid.preregistration_note
    with pytest.raises(ValidationError):
        grid.epochs = 41
    path = materialize_neural_grid(grid, tmp_path / "grid.json")
    verify_neural_grid(grid, path)
    with pytest.raises(FileExistsError):
        materialize_neural_grid(grid, path)
    document = json.loads(path.read_text())
    document["cells"][0]["hidden_width"] = 999
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="immutable preregistration"):
        verify_neural_grid(grid, path)


def test_generic_summary_accepts_neural_and_preserves_alignment_checks() -> None:
    folds = {
        "frequency": [fold_result(0, 5, "frequency"), fold_result(1, 8, "frequency")],
        "neural": [fold_result(0, 1, "neural"), fold_result(1, 2, "neural")],
    }
    sizes = {"CED:Family_1": 10, "CED:Family_2": 20}
    result = summarize_grouped_cv(folds, group_sizes=sizes, bootstrap_iterations=20)
    assert result["test_consulted"] is False
    assert result["methods"]["phenotype"]["neural"]["support"] == 2
    assert result["methods"]["phenotype"]["neural"]["paired_vs_frequency"]["mrr"]["difference"] > 0
    changed = {"frequency": folds["frequency"], "neural": [fold_result(0, 1, "neural"), fold_result(1, 2, "neural")]}
    changed["neural"][0]["predictions"][0]["frequency_rank"] = 99  # type: ignore[index]
    with pytest.raises(ValueError, match="frequency floor differs"):
        summarize_grouped_cv(changed, group_sizes=sizes, bootstrap_iterations=20)


def metrics(hits: float, mrr: float, *, above: bool = False) -> dict[str, object]:
    return {
        "hits@10": hits,
        "mrr": mrr,
        "hits@1": mrr,
        "paired_vs_frequency": {
            "hits@10": {
                "difference": hits,
                "ci": {"lower": 0.1 if above else -0.1, "upper": 0.2},
                "above_frequency": above,
            }
        },
    }


def test_selection_retains_frequency_without_significance_and_selects_a_neural_win() -> None:
    grid = load_neural_grid()
    cell = grid.cells()[0]
    baseline = {1.0: {"methods": {kind: {"frequency": metrics(0.5, 0.4)} for kind in TARGET_KINDS}}}
    cells = {
        cell.architecture_id: {
            "methods": {kind: {"neural": metrics(0.6, 0.5, above=kind == "phenotype")} for kind in TARGET_KINDS}
        }
    }
    selected = select_clinical_methods(grid, cells, baseline)
    assert selected["phenotype"]["method"] == "neural"
    assert selected["phenotype"]["cell_id"] == cell.architecture_id
    assert selected["phenotype"]["reason"] == "paired_hits10_ci_above_frequency"
    for kind in ("mutation", "treatment", "location"):
        assert selected[kind]["method"] == "frequency"
        assert selected[kind]["reason"] == "frequency_retained_no_significant_hits10_win"

    pilot_payload = grid.canonical_payload() | {
        "pilot": True,
        "selection_mode": "grouped_fold_pilot",
        "seeds": [20261120],
    }
    pilot = select_clinical_methods(NeuralGrid.model_validate(pilot_payload), cells, baseline)
    assert pilot["phenotype"]["status"] == "pilot_recommendation"

    context_cells = [cell for cell in grid.cells() if cell.encoder_source == "context_query"]
    simpler, larger = sorted(
        context_cells,
        key=lambda cell: MultitaskProfileScorer.parameter_count(
            cell.context_width, cell.hidden_width, cell.head_sharing, cell.context_width
        ),
    )[:2]
    tied = {
        cell.architecture_id: {
            "methods": {kind: {"neural": metrics(0.6, 0.5, above=kind == "phenotype")} for kind in TARGET_KINDS}
        }
        for cell in (simpler, larger)
    }
    parsimonious = select_clinical_methods(grid, tied, baseline)
    assert parsimonious["phenotype"]["cell_id"] == simpler.architecture_id


def tiny_grid() -> NeuralGrid:
    return NeuralGrid(
        schema_version=1,
        preregistration_id="test-grid",
        preregistered=True,
        selection_mode="grouped_kfold_cv",
        primary_metric="hits@10",
        secondary_metric="mrr",
        encoder_sources=("context_query",),
        feature_variants=(
            FeatureVariant(name="core", include_provenance=False, include_publications=False),
            FeatureVariant(name="provenance", include_provenance=True, include_publications=False),
        ),
        context_widths=(8,),
        hidden_widths=(4,),
        head_sharing=("shared",),
        kernel_regularization=(1.0,),
        seeds=(7, 11),
        epochs=1,
        learning_rate=0.001,
        weight_decay=0.0001,
        context_cap=16,
        feature_hash_seed=17,
        checkpoint_interval=1,
        bootstrap_iterations=10,
        bootstrap_seed=19,
        selection_rule="significant_hits10_then_mrr_then_parsimony",
        frequency_retention="retain_when_no_challenger_has_paired_hits10_ci_above_zero",
        unavailable_encoder_sources={},
    )


def clinical_rows() -> list[ClinicalStatement]:
    rows = []
    for index, split, fold in ((1, "cv", 0), (2, "cv", 1), (3, "train_only", None)):
        group = f"CED:Family_{index}"
        rows.append(
            ClinicalStatement(
                group,
                split,
                group,
                "biolink:has_phenotype",
                f"HP:{index}",
                f"statement-{index}",
                json.dumps({"study_size": index + 1}),
                "{}",
                fold,
            )
        )
    return rows


def test_external_grid_requires_matching_representation_checksums(tmp_path: Path) -> None:
    payload = tiny_grid().canonical_payload()
    payload["encoder_sources"] = ["background"]
    with pytest.raises(ValidationError, match="representation sources"):
        NeuralGrid.model_validate(payload)
    payload["representation_sha256"] = {"background": "a" * 64}
    payload["representation_metadata"] = {"background": {"scope": "all"}}
    grid = NeuralGrid.model_validate(payload)
    registration = materialize_neural_grid(grid, tmp_path / "external-grid.json")
    rows = clinical_rows()
    candidates: dict[TargetKind, tuple[str, ...]] = {"phenotype": tuple(f"HP:{index}" for index in range(1, 13))}
    with pytest.raises(ValueError, match="representation checksums"):
        execute_neural_grid(
            rows,
            candidates,
            folds=(0,),
            group_sizes={f"CED:Family_{index}": index + 1 for index in range(1, 4)},
            split_id="a" * 64,
            grid=grid,
            preregistration_path=registration,
            checkpoint_root=tmp_path / "checkpoints",
        )


def test_pilot_and_final_grid_validator_boundaries() -> None:
    payload = tiny_grid().canonical_payload()
    with pytest.raises(ValidationError, match="final-selection seeds"):
        NeuralGrid.model_validate(payload | {"seeds": [7]})
    with pytest.raises(ValidationError, match="final grids require core and provenance"):
        NeuralGrid.model_validate(payload | {"feature_variants": [payload["feature_variants"][0]]})
    with pytest.raises(ValidationError, match="pilot flag"):
        NeuralGrid.model_validate(payload | {"pilot": True})
    with pytest.raises(ValidationError, match="negative ratios"):
        NeuralGrid.model_validate(payload | {"negative_ratios": [0]})
    with pytest.raises(ValidationError, match="feature variant names must be unique"):
        NeuralGrid.model_validate(
            payload
            | {
                "feature_variants": [
                    payload["feature_variants"][0],
                    payload["feature_variants"][0] | {"include_provenance": True},
                ]
            }
        )
    pilot = NeuralGrid.model_validate(
        payload
        | {
            "pilot": True,
            "selection_mode": "grouped_fold_pilot",
            "seeds": [7],
            "feature_variants": [payload["feature_variants"][0]],
            "negative_ratios": [1, None],
        }
    )
    assert pilot.pilot is True
    assert len(pilot.seeds) == 1
    assert {cell.negative_ratio for cell in pilot.cells()} == {None, 1}
    assert len({cell.architecture_id for cell in pilot.cells()}) == 2


def test_tiny_external_representation_execution_is_aligned(tmp_path: Path) -> None:
    rows = clinical_rows()
    candidates: dict[TargetKind, tuple[str, ...]] = {"phenotype": tuple(f"HP:{index}" for index in range(1, 13))}
    identifiers = sorted(set(candidates["phenotype"]) | {row.group_id for row in rows})
    values = {
        identifier: np.asarray([1.0, float(index % 3)], dtype=np.float32)
        for index, identifier in enumerate(identifiers)
    }
    background = RepresentationVectors("background", "a" * 64, 2, 2, values)
    text = RepresentationVectors("text", "b" * 64, 2, 2, values)
    representations = ClinicalRepresentations(background=background, text=text)
    payload = tiny_grid().canonical_payload() | {
        "encoder_sources": ["background_text"],
        "representation_sha256": representations.sha256,
        "representation_metadata": representations.metadata,
        "representation_width": 2,
        "negative_ratios": [1, None],
    }
    grid = NeuralGrid.model_validate(payload)
    registration = materialize_neural_grid(grid, tmp_path / "external-grid.json")
    run = execute_neural_grid(
        rows,
        candidates,
        folds=(0, 1),
        group_sizes={f"CED:Family_{index}": index + 1 for index in range(1, 4)},
        split_id="a" * 64,
        grid=grid,
        preregistration_path=registration,
        checkpoint_root=tmp_path / "external-checkpoints",
        representations=representations,
    )
    assert len(run.selection["checkpoints"]) == 16
    assert all(item["finite_loss"] for item in run.selection["checkpoints"])
    assert run.selection["representation_metadata"] == representations.metadata
    assert set(run.selection["selection"]) == set(TARGET_KINDS)


def test_tiny_grouped_cv_execution_never_needs_test_rows(tmp_path: Path) -> None:
    grid = tiny_grid()
    registration = materialize_neural_grid(grid, tmp_path / "grid.json")
    rows = clinical_rows()
    candidates: dict[TargetKind, tuple[str, ...]] = {"phenotype": tuple(f"HP:{index}" for index in range(1, 13))}
    sizes = {f"CED:Family_{index}": index + 1 for index in range(1, 4)}
    run = execute_neural_grid(
        rows,
        candidates,
        folds=(0, 1),
        group_sizes=sizes,
        split_id="a" * 64,
        grid=grid,
        preregistration_path=registration,
        checkpoint_root=tmp_path / "checkpoints",
    )
    assert run.selection["test_consulted"] is False
    assert run.selection["grid_preregistered"] is True
    assert run.selection["selection_mode"] == "grouped_kfold_cv"
    assert set(run.selection["selection"]) == set(TARGET_KINDS)
    assert run.selection["selection"]["phenotype"]["method"] == "frequency"
    assert len(run.selection["checkpoints"]) == 8
    assert all(len(results["neural"]) == 2 for results in run.evidence["cell_fold_results"].values())
    output = tmp_path / "clinical-selection-v2.json"
    evidence = tmp_path / "oof.json"
    write_neural_selection(run, output, evidence)
    document = json.loads(output.read_text())
    assert document["oof_evidence_sha256"] == sha256_file(evidence)
    assert document["test_consulted"] is False
    with pytest.raises(FileExistsError, match="out-of-fold evidence"):
        write_neural_selection(run, output, evidence)
