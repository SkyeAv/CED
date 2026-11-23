"""Preregistered neural-grid execution and per-kind grouped-CV method selection."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.loader import read_yaml
from ced.kg.records import canonical_json
from ced.model.clinical_baselines import (
    BASELINE_METHODS,
    NEAR_CEILING_HITS10,
    evaluate_baseline_cv,
    summarize_grouped_cv,
)
from ced.model.clinical_context_features import ContextFeatureConfig
from ced.model.clinical_neural import (
    EncoderSource,
    HeadSharing,
    MultitaskProfileScorer,
    NeuralConfig,
    NeuralExample,
    PreparedExample,
    neural_score_overrides,
    prepare_neural_examples,
    train_multitask,
)
from ced.model.clinical_profile import (
    TARGET_KINDS,
    ClinicalStatement,
    TargetKind,
    build_targets,
    evaluate_masked_profiles,
    reference_rows,
)
from ced.model.clinical_representations import ClinicalRepresentations
from ced.model.topology import load_topology_config

DEFAULT_GRID_PATH = Path("src/ced/config/clinical-neural-grid-v2.yaml")
FrozenModel = ConfigDict(extra="forbid", frozen=True)


class FeatureVariant(BaseModel):
    model_config = FrozenModel

    name: str
    include_provenance: bool
    include_publications: bool
    publication_dimension: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _publication_width(self) -> FeatureVariant:
        if self.include_publications and self.publication_dimension < 1:
            raise ValueError("publication feature variants require a publication width")
        return self


class NeuralGrid(BaseModel):
    model_config = FrozenModel

    schema_version: Literal[1]
    preregistration_id: str
    preregistered: Literal[True]
    preregistration_note: str | None = None
    pilot: bool = False
    selection_mode: Literal["grouped_kfold_cv", "grouped_fold_pilot"]
    directionality: Literal["biolink_directed_v10"] = "biolink_directed_v10"
    biolink_opposites: bool = False
    biolink_opposites_sha256: str | None = None
    primary_metric: Literal["hits@10"]
    secondary_metric: Literal["mrr"]
    encoder_sources: tuple[EncoderSource, ...]
    feature_variants: tuple[FeatureVariant, ...]
    context_widths: tuple[int, ...]
    hidden_widths: tuple[int, ...]
    head_sharing: tuple[HeadSharing, ...]
    kernel_regularization: tuple[float, ...]
    seeds: tuple[int, ...]
    negative_ratios: tuple[int | None, ...] = (None,)
    epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    context_cap: int = Field(gt=0)
    feature_hash_seed: int
    representation_width: int = Field(default=32, gt=0)
    representation_sha256: Mapping[str, str] = {}
    representation_metadata: Mapping[str, Mapping[str, str]] = {}
    checkpoint_interval: int = Field(gt=0)
    bootstrap_iterations: int = Field(gt=0)
    bootstrap_seed: int
    selection_rule: Literal["significant_hits10_then_mrr_then_parsimony"]
    frequency_retention: Literal["retain_when_no_challenger_has_paired_hits10_ci_above_zero"]
    unavailable_encoder_sources: Mapping[str, str]

    @model_validator(mode="after")
    def _complete_grid(self) -> NeuralGrid:
        for name in (
            "encoder_sources",
            "feature_variants",
            "context_widths",
            "hidden_widths",
            "head_sharing",
            "kernel_regularization",
        ):
            values = getattr(self, name)
            if not values or len(set(values)) != len(values):
                raise ValueError(f"grid {name} must be nonempty and unique")
        if any(value < 1 for value in (*self.context_widths, *self.hidden_widths)):
            raise ValueError("grid widths must be positive")
        if any(value <= 0 or not math.isfinite(value) for value in self.kernel_regularization):
            raise ValueError("grid kernel regularization must be positive and finite")
        minimum_seeds = 1 if self.pilot else 2
        if not minimum_seeds <= len(self.seeds) <= 3 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("grid requires one pilot seed or two to three final-selection seeds")
        if (
            not self.negative_ratios
            or len(set(self.negative_ratios)) != len(self.negative_ratios)
            or any(value is not None and value < 1 for value in self.negative_ratios)
        ):
            raise ValueError("grid negative ratios must be unique null/all values or positive integers")
        if self.pilot != (self.selection_mode == "grouped_fold_pilot"):
            raise ValueError("pilot flag and grouped selection mode are inconsistent")
        if self.biolink_opposites and self.biolink_opposites_sha256 != load_topology_config().config_sha256:
            raise ValueError("grid Biolink opposite topology checksum does not match the pinned configuration")
        if not self.biolink_opposites and self.biolink_opposites_sha256 is not None:
            raise ValueError("disabled Biolink opposites cannot carry a topology checksum")
        feature_names = {variant.name for variant in self.feature_variants}
        if len(feature_names) != len(self.feature_variants):
            raise ValueError("grid feature variant names must be unique")
        if (self.pilot and not feature_names <= {"core", "provenance"}) or (
            not self.pilot and feature_names != {"core", "provenance"}
        ):
            raise ValueError("pilot features are optional; final grids require core and provenance variants")
        if not math.isfinite(self.learning_rate) or not math.isfinite(self.weight_decay):
            raise ValueError("grid optimization values must be finite")
        required = {
            name
            for source in self.encoder_sources
            for name in (
                ("background", "text")
                if source == "background_text"
                else (source,)
                if source in {"background", "text"}
                else ()
            )
        }
        if (
            set(self.representation_sha256) != required
            or set(self.representation_metadata) != required
            or any(
                len(value) != 64 or any(character not in "0123456789abcdef" for character in value)
                for value in self.representation_sha256.values()
            )
        ):
            raise ValueError("grid representation sources, scopes, and SHA-256 bindings are inconsistent")
        return self

    def cells(self) -> tuple[NeuralCell, ...]:
        return tuple(
            NeuralCell(
                encoder_source=source,
                feature=feature,
                context_width=context,
                hidden_width=hidden,
                head_sharing=sharing,
                kernel_regularization=regularization,
                seeds=self.seeds,
                negative_ratio=negative_ratio,
            )
            for source, feature, context, hidden, sharing, negative_ratio, regularization in product(
                self.encoder_sources,
                self.feature_variants,
                self.context_widths,
                self.hidden_widths,
                self.head_sharing,
                self.negative_ratios,
                self.kernel_regularization,
            )
        )

    def canonical_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @property
    def grid_sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.canonical_payload()).encode()).hexdigest()


class NeuralCell(BaseModel):
    model_config = FrozenModel

    encoder_source: EncoderSource
    feature: FeatureVariant
    context_width: int = Field(gt=0)
    hidden_width: int = Field(gt=0)
    head_sharing: HeadSharing
    kernel_regularization: float = Field(gt=0)
    seeds: tuple[int, ...]
    negative_ratio: int | None = None

    @property
    def architecture_id(self) -> str:
        regularization = f"{self.kernel_regularization:.12g}"
        negatives = "all" if self.negative_ratio is None else str(self.negative_ratio)
        return (
            f"{self.encoder_source}__{self.feature.name}__c{self.context_width}__h{self.hidden_width}"
            f"__{self.head_sharing}__n{negatives}__k{regularization}"
        )

    @property
    def neural_id(self) -> str:
        return self.architecture_id.rsplit("__k", 1)[0]

    def context_config(self, grid: NeuralGrid) -> ContextFeatureConfig:
        return ContextFeatureConfig(
            context_cap=grid.context_cap,
            hash_dimension=self.context_width,
            seed=grid.feature_hash_seed,
            include_provenance=self.feature.include_provenance,
            include_publications=self.feature.include_publications,
            publication_dimension=self.feature.publication_dimension,
            include_biolink_opposites=grid.biolink_opposites,
        )


@dataclass(frozen=True)
class NeuralGridRun:
    selection: dict[str, Any]
    evidence: dict[str, Any]


@dataclass(frozen=True)
class _ArchitectureResult:
    neural_id: str
    fold: int
    scores: dict[tuple[str, TargetKind, str], dict[str, float]]
    checkpoints: tuple[dict[str, Any], ...]


def load_neural_grid(path: Path = DEFAULT_GRID_PATH) -> NeuralGrid:
    return NeuralGrid.model_validate(read_yaml(path))


def materialize_neural_grid(grid: NeuralGrid, path: Path) -> Path:
    """Create the run-bound grid exactly once; later edits require a new preregistration path."""
    document = {
        "protocol": "clinical_neural_grid_preregistration_v1",
        "grid_sha256": grid.grid_sha256,
        "grid": grid.canonical_payload(),
        "cells": [cell.model_dump(mode="json") | {"cell_id": cell.architecture_id} for cell in grid.cells()],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return path


def verify_neural_grid(grid: NeuralGrid, path: Path) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("protocol") != "clinical_neural_grid_preregistration_v1":
        raise ValueError("invalid neural grid preregistration protocol")
    if document.get("grid_sha256") != grid.grid_sha256 or document.get("grid") != grid.canonical_payload():
        raise ValueError("neural grid differs from its immutable preregistration")
    expected = [cell.model_dump(mode="json") | {"cell_id": cell.architecture_id} for cell in grid.cells()]
    if document.get("cells") != expected:
        raise ValueError("neural grid cells differ from their immutable preregistration")


def _estimate_training_bytes(examples: Sequence[PreparedExample]) -> int:
    # Inputs, device copies, activations, gradients, and optimizer temporaries. This is a
    # conservative admission check, not a substitute for observing actual CUDA high-water marks.
    return 12 * sum(
        example.context_profile.nbytes
        + example.candidates.nbytes
        + example.allowed.nbytes
        + (example.background_profile.nbytes if example.background_profile is not None else 0)
        + (example.background_candidates.nbytes if example.background_candidates is not None else 0)
        + (example.text_candidates.nbytes if example.text_candidates is not None else 0)
        for example in examples
    )


def _estimate_neural_bytes(examples: Sequence[NeuralExample]) -> int:
    return 12 * sum(example.profile.nbytes + example.candidates.nbytes + example.allowed.nbytes for example in examples)


def _preflight_device(device: str, training: Sequence[NeuralExample], evaluation: Sequence[NeuralExample]) -> None:
    if not device.startswith("cuda"):
        return
    required = max(_estimate_neural_bytes(training), _estimate_neural_bytes(evaluation))
    free, total = torch.cuda.mem_get_info(torch.device(device))
    if free < required:
        raise ValueError(
            f"insufficient free CUDA memory on {device}: need at most {required} admission bytes, have {free}/{total}"
        )


def _train_architecture(
    neural_id: str,
    fold: int,
    cells: Sequence[NeuralCell],
    grid: NeuralGrid,
    train: Sequence[PreparedExample],
    evaluation: Sequence[PreparedExample],
    checkpoint_root: Path,
    device: str,
) -> _ArchitectureResult:
    cell = cells[0]
    train_examples = [example.for_source(cell.encoder_source) for example in train]
    evaluation_examples = [example.for_source(cell.encoder_source) for example in evaluation]
    _preflight_device(device, train_examples, evaluation_examples)
    models: list[MultitaskProfileScorer] = []
    checkpoints: list[dict[str, Any]] = []
    base_width = cell.context_width + (cell.feature.publication_dimension if cell.feature.include_publications else 0)
    background_width = grid.representation_width if cell.encoder_source in {"background", "background_text"} else 0
    text_width = grid.representation_width if cell.encoder_source in {"text", "background_text"} else 0
    input_width = base_width + background_width
    candidate_input_width = base_width + background_width + text_width
    for seed in cell.seeds:
        path = checkpoint_root / neural_id / f"fold-{fold}" / f"seed-{seed}.pt"
        config = NeuralConfig(
            input_width=input_width,
            candidate_input_width=candidate_input_width,
            hidden_width=cell.hidden_width,
            head_sharing=cell.head_sharing,
            seed=seed,
            epochs=grid.epochs,
            learning_rate=grid.learning_rate,
            weight_decay=grid.weight_decay,
            checkpoint_interval=grid.checkpoint_interval,
            negative_ratio=cell.negative_ratio,
        )
        result = train_multitask(
            train_examples,
            config,
            device=device,
            checkpoint_path=path,
            resume=path.is_file(),
        )
        if not result.complete:
            raise ValueError(f"neural checkpoint is incomplete: {path}")
        models.append(result.model)
        checkpoints.append(
            {
                "cell_id": neural_id,
                "fold": fold,
                "seed": seed,
                "device": device,
                "path": str(path),
                "sha256": sha256_file(path),
                "config_sha256": config.config_sha256,
                "training_sha256": result.training_sha256,
                "epochs": len(result.history),
                "resumed_epoch": result.resumed_epoch,
                "initial_loss": result.history[0],
                "final_loss": result.history[-1],
                "finite_loss": all(math.isfinite(value) for value in result.history),
                "memory_admission_bytes": _estimate_neural_bytes(train_examples),
            }
        )
    scores = neural_score_overrides(models, evaluation_examples, device=device)
    return _ArchitectureResult(neural_id, fold, scores, tuple(checkpoints))


def _baseline_fold(baseline: Mapping[float, Any], regularization: float, method: str, fold: int) -> Mapping[str, Any]:
    results = baseline[regularization]["fold_results"][method]
    return next(result for result in results if result["fold"] == fold)


def _selection_options(
    kind: TargetKind,
    grid: NeuralGrid,
    cell_summaries: Mapping[str, Mapping[str, Any]],
    baseline_summaries: Mapping[float, Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    frequency: dict[str, Any] | None = None
    options: list[dict[str, Any]] = []
    for regularization, summary in baseline_summaries.items():
        methods = summary["methods"].get(kind, {})
        if "frequency" in methods:
            if frequency is not None and methods["frequency"] != frequency:
                raise ValueError("frequency floor differs across baseline regularization variants")
            frequency = methods["frequency"]
        for method, metrics in methods.items():
            if method == "frequency" or (
                method in {"nearest", "cooccurrence"} and regularization != grid.kernel_regularization[0]
            ):
                continue
            options.append(
                {
                    "method": method,
                    "cell_id": None if method != "kernel" else f"kernel:{regularization:.12g}",
                    "hits@10": metrics["hits@10"],
                    "mrr": metrics["mrr"],
                    "hits@1": metrics["hits@1"],
                    "paired_hits@10": metrics["paired_vs_frequency"]["hits@10"],
                    "complexity": 0,
                    "priority": BASELINE_METHODS.index(method),
                }
            )
    cells = {cell.architecture_id: cell for cell in grid.cells()}
    for cell_id, summary in cell_summaries.items():
        metrics = summary["methods"].get(kind, {}).get("neural")
        if metrics is None:
            continue
        cell = cells[cell_id]
        base_width = cell.context_width + (
            cell.feature.publication_dimension if cell.feature.include_publications else 0
        )
        background_width = grid.representation_width if cell.encoder_source in {"background", "background_text"} else 0
        text_width = grid.representation_width if cell.encoder_source in {"text", "background_text"} else 0
        options.append(
            {
                "method": "neural",
                "cell_id": cell_id,
                "hits@10": metrics["hits@10"],
                "mrr": metrics["mrr"],
                "hits@1": metrics["hits@1"],
                "paired_hits@10": metrics["paired_vs_frequency"]["hits@10"],
                "complexity": MultitaskProfileScorer.parameter_count(
                    base_width + background_width,
                    cell.hidden_width,
                    cell.head_sharing,
                    base_width + background_width + text_width,
                ),
                "priority": len(BASELINE_METHODS),
            }
        )
    return frequency, options


def select_clinical_methods(
    grid: NeuralGrid,
    cell_summaries: Mapping[str, Mapping[str, Any]],
    baseline_summaries: Mapping[float, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Recommend a pilot method or freeze a final method; never silently replace frequency."""
    selection: dict[str, dict[str, Any]] = {}
    for kind in TARGET_KINDS:
        frequency, options = _selection_options(kind, grid, cell_summaries, baseline_summaries)
        if frequency is None:
            selection[kind] = {"method": None, "status": "unsupported", "reason": "no_supported_frequency_evidence"}
            continue
        eligible = [option for option in options if option["paired_hits@10"]["above_frequency"]]
        if not eligible:
            selection[kind] = {
                "method": "frequency",
                "cell_id": None,
                "status": "pilot_recommendation" if grid.pilot else "selected",
                "reason": "frequency_retained_no_significant_hits10_win",
                "hits@10": frequency["hits@10"],
                "mrr": frequency["mrr"],
                "hits@1": frequency["hits@1"],
            }
        else:
            winner = min(
                eligible,
                key=lambda option: (
                    -option["hits@10"],
                    -option["mrr"],
                    option["complexity"],
                    option["priority"],
                    option["cell_id"] or option["method"],
                ),
            )
            selection[kind] = {key: value for key, value in winner.items() if key not in {"complexity", "priority"}} | {
                "status": "pilot_recommendation" if grid.pilot else "selected",
                "reason": "paired_hits10_ci_above_frequency",
            }
        if frequency["hits@10"] >= NEAR_CEILING_HITS10:
            selection[kind]["near_ceiling_review"] = {
                "frequency_hits@10": frequency["hits@10"],
                "selected_mrr": selection[kind]["mrr"],
                "selected_hits@1": selection[kind]["hits@1"],
            }
    return selection


def execute_neural_grid(
    statements: Sequence[ClinicalStatement],
    candidates: Mapping[TargetKind, Sequence[str]],
    *,
    folds: Sequence[int],
    group_sizes: Mapping[str, int],
    split_id: str,
    grid: NeuralGrid,
    preregistration_path: Path,
    checkpoint_root: Path,
    devices: Sequence[str] = ("cpu",),
    representations: ClinicalRepresentations | None = None,
    feature_workers: int = 1,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> NeuralGridRun:
    """Execute the frozen grid with fold-only references and seed-ensemble out-of-fold scores."""
    if any(statement.split == "test" for statement in statements):
        raise ValueError("neural grid execution forbids final-test statements")
    if not folds or len(set(folds)) != len(folds) or any(fold < 0 for fold in folds):
        raise ValueError("neural grid folds must be unique nonnegative integers")
    if not devices:
        raise ValueError("neural grid requires at least one execution device")
    if len(set(devices)) != len(devices):
        raise ValueError("neural grid execution devices must be unique")
    if feature_workers < 1:
        raise ValueError("neural grid feature workers must be positive")
    verify_neural_grid(grid, preregistration_path)
    supplied_representations = representations or ClinicalRepresentations()
    if supplied_representations.sha256 != dict(grid.representation_sha256):
        raise ValueError("executed representation checksums differ from the frozen grid")
    if supplied_representations.metadata != dict(grid.representation_metadata):
        raise ValueError("executed representation scopes differ from the frozen grid")
    if any(
        values.dimension != grid.representation_width
        for values in (supplied_representations.background, supplied_representations.text)
        if values is not None
    ):
        raise ValueError("executed representation widths differ from the frozen grid")

    def report(**event: Any) -> None:
        if progress_callback is not None:
            progress_callback(event)

    cells = grid.cells()
    report(event="grid_start", cells=len(cells), folds=list(folds), devices=list(devices))
    cell_by_id = {cell.architecture_id: cell for cell in cells}
    if len(cell_by_id) != len(cells):
        raise ValueError("neural grid cell identifiers are not unique")
    baselines: dict[float, dict[str, Any]] = {}
    for regularization in grid.kernel_regularization:
        report(event="baseline_start", regularization=regularization)
        baselines[regularization] = evaluate_baseline_cv(
            statements,
            candidates,
            folds=folds,
            group_sizes=group_sizes,
            split_id=split_id,
            regularization=regularization,
            bootstrap_iterations=grid.bootstrap_iterations,
            bootstrap_seed=grid.bootstrap_seed,
        )
        report(event="baseline_complete", regularization=regularization)
    cell_folds: dict[str, dict[str, list[Mapping[str, Any]]]] = {
        cell.architecture_id: {"frequency": [], "neural": []} for cell in cells
    }
    checkpoint_manifest: list[dict[str, Any]] = []
    feature_cells: dict[tuple[str, int], list[NeuralCell]] = {}
    for cell in cells:
        feature_cells.setdefault((cell.feature.name, cell.context_width), []).append(cell)
    for fold in folds:
        report(event="fold_start", fold=fold)
        reference = reference_rows(statements, train_splits=("train", "train_only", "cv"), fold=fold)
        query = [statement for statement in statements if statement.split == "cv" and statement.fold == fold]
        train_targets = build_targets(reference)
        evaluation_targets = build_targets(query)
        for matching in feature_cells.values():
            context_config = matching[0].context_config(grid)
            report(
                event="feature_start",
                fold=fold,
                feature=matching[0].feature.name,
                context_width=context_config.hash_dimension,
            )
            train = prepare_neural_examples(
                reference,
                reference,
                candidates,
                context_config,
                targets=train_targets,
                training=True,
                representations=supplied_representations,
                workers=feature_workers,
            )
            evaluation = prepare_neural_examples(
                query,
                reference,
                candidates,
                context_config,
                targets=evaluation_targets,
                representations=supplied_representations,
                workers=feature_workers,
            )
            report(
                event="feature_complete",
                fold=fold,
                feature=matching[0].feature.name,
                context_width=context_config.hash_dimension,
                training_targets=len(train),
                evaluation_targets=len(evaluation),
                training_admission_bytes=_estimate_training_bytes(train),
            )
            architectures: dict[str, list[NeuralCell]] = {}
            for cell in matching:
                architectures.setdefault(cell.neural_id, []).append(cell)
            results: dict[str, _ArchitectureResult] = {}
            with ThreadPoolExecutor(max_workers=len(devices)) as executor:
                futures = {
                    executor.submit(
                        _train_architecture,
                        neural_id,
                        fold,
                        architecture_cells,
                        grid,
                        train,
                        evaluation,
                        checkpoint_root,
                        devices[index % len(devices)],
                    ): neural_id
                    for index, (neural_id, architecture_cells) in enumerate(sorted(architectures.items()))
                }
                for future, neural_id in futures.items():
                    results[neural_id] = future.result()
                    report(event="architecture_complete", fold=fold, neural_id=neural_id)
            for neural_id, result in results.items():
                checkpoint_manifest.extend(result.checkpoints)
                neural_result = evaluate_masked_profiles(
                    statements,
                    candidates,
                    split="cv",
                    fold=fold,
                    model_by_kind=dict.fromkeys(TARGET_KINDS, "neural"),
                    neural_scores=result.scores,
                    group_sizes=group_sizes,
                    train_splits=("train", "train_only", "cv"),
                )
                for cell in architectures[neural_id]:
                    frequency = _baseline_fold(baselines, cell.kernel_regularization, "frequency", fold)
                    cell_folds[cell.architecture_id]["frequency"].append(frequency)
                    cell_folds[cell.architecture_id]["neural"].append(neural_result)
    cell_summaries = {
        cell_id: summarize_grouped_cv(
            results,
            group_sizes=group_sizes,
            split_id=split_id,
            bootstrap_iterations=grid.bootstrap_iterations,
            bootstrap_seed=grid.bootstrap_seed,
        )
        for cell_id, results in cell_folds.items()
    }
    baseline_summaries = {
        regularization: summarize_baseline_cv_from_result(result) for regularization, result in baselines.items()
    }
    selection = select_clinical_methods(grid, cell_summaries, baseline_summaries)
    artifact = {
        "protocol": "masked_profile_neural_selection_v2",
        "grid_preregistered": True,
        "grid_sha256": grid.grid_sha256,
        "preregistration_id": grid.preregistration_id,
        "selection_mode": grid.selection_mode,
        "pilot": grid.pilot,
        "split_id": split_id,
        "test_consulted": False,
        "test_statement_rows_read": 0,
        "execution_devices": list(devices),
        "feature_workers": feature_workers,
        "primary_metric": "hits@10",
        "secondary_metric": "mrr",
        "directionality": grid.directionality,
        "biolink_opposites": grid.biolink_opposites,
        "biolink_opposites_sha256": grid.biolink_opposites_sha256,
        "selection_rule": grid.selection_rule,
        "selection": selection,
        "cells": {
            cell_id: {"config": cell_by_id[cell_id].model_dump(mode="json"), "summary": summary}
            for cell_id, summary in cell_summaries.items()
        },
        "baselines": {str(key): value for key, value in baseline_summaries.items()},
        "unavailable_encoder_sources": dict(grid.unavailable_encoder_sources),
        "representation_sha256": dict(grid.representation_sha256),
        "representation_metadata": grid.representation_metadata,
        "representation_width": grid.representation_width,
        "neural_training_architectures": len({cell.neural_id for cell in cells}),
        "kernel_regularization_note": (
            "Kernel regularization changes the kernel baseline only; paired neural cells share the same "
            "preregistered neural architecture and out-of-fold scores."
        ),
        "checkpoints": sorted(checkpoint_manifest, key=lambda value: (value["cell_id"], value["fold"], value["seed"])),
    }
    report(event="grid_complete", checkpoints=len(checkpoint_manifest))
    evidence = {
        "protocol": "masked_profile_neural_oof_v2",
        "grid_sha256": grid.grid_sha256,
        "split_id": split_id,
        "test_consulted": False,
        "cell_fold_results": cell_folds,
        "baseline_fold_results": {str(key): value["fold_results"] for key, value in baselines.items()},
    }
    return NeuralGridRun(artifact, evidence)


def summarize_baseline_cv_from_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Strip raw baseline observations from an already computed canonical summary."""
    return {key: value for key, value in result.items() if key != "fold_results"}


def write_neural_selection(run: NeuralGridRun, output_path: Path, evidence_path: Path) -> None:
    """Write OOF evidence once and bind its checksum into the frozen selection artifact."""
    if evidence_path.exists():
        raise FileExistsError(f"out-of-fold evidence already exists: {evidence_path}")
    atomic_write_json(evidence_path, run.evidence)
    artifact = dict(run.selection) | {
        "oof_evidence_path": str(evidence_path),
        "oof_evidence_sha256": sha256_file(evidence_path),
    }
    atomic_write_json(output_path, artifact)


__all__ = [
    "DEFAULT_GRID_PATH",
    "FeatureVariant",
    "NeuralCell",
    "NeuralGrid",
    "NeuralGridRun",
    "execute_neural_grid",
    "load_neural_grid",
    "materialize_neural_grid",
    "select_clinical_methods",
    "verify_neural_grid",
    "write_neural_selection",
]
