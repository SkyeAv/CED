"""Immutable clinical-context pruning views and paired grouped-CV adoption decisions."""

from __future__ import annotations

import fnmatch
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ced.acquisition.base import atomic_write_json
from ced.config.loader import read_yaml
from ced.kg.records import canonical_json
from ced.model.clinical_baselines import paired_difference_ci
from ced.model.clinical_profile import (
    CLINICAL_GROUP_PATTERN,
    TARGET_KIND_BY_PREDICATE,
    TARGET_KINDS,
    ClinicalStatement,
    TargetKind,
    build_targets,
)

DEFAULT_PRUNING_CONFIG_PATH = Path("src/ced/config/clinical-pruning-v1.yaml")
FrozenModel = ConfigDict(extra="forbid", frozen=True)


class DuplicateCollapseView(BaseModel):
    model_config = FrozenModel

    name: str = Field(min_length=1)
    rule: Literal["duplicate_collapse"]


class HubExclusionView(BaseModel):
    model_config = FrozenModel

    name: str = Field(min_length=1)
    rule: Literal["hub_exclusion"]
    minimum_background_degree: int = Field(gt=0)


class SourceScopedExclusionView(BaseModel):
    model_config = FrozenModel

    name: str = Field(min_length=1)
    rule: Literal["source_scoped_exclusion"]
    attribute: str = Field(min_length=1)
    path_patterns: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_patterns(self) -> SourceScopedExclusionView:
        if any(not pattern for pattern in self.path_patterns) or len(set(self.path_patterns)) != len(
            self.path_patterns
        ):
            raise ValueError("source path patterns must be nonempty and unique")
        return self


class NonclinicalExclusionView(BaseModel):
    model_config = FrozenModel

    name: str = Field(min_length=1)
    rule: Literal["nonclinical_exclusion"]
    predicates: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _context_only(self) -> NonclinicalExclusionView:
        if len(set(self.predicates)) != len(self.predicates):
            raise ValueError("nonclinical predicates must be unique")
        if protected := sorted(set(self.predicates) & set(TARGET_KIND_BY_PREDICATE)):
            raise ValueError(f"protected target predicates cannot be excluded: {protected}")
        return self


PruningView = Annotated[
    DuplicateCollapseView | HubExclusionView | SourceScopedExclusionView | NonclinicalExclusionView,
    Field(discriminator="rule"),
]


class PruningConfig(BaseModel):
    model_config = FrozenModel

    schema_version: Literal[1]
    preregistration_id: str = Field(min_length=1)
    preregistration_note: str = Field(min_length=1)
    selection_mode: Literal["grouped_kfold_cv"]
    primary_metric: Literal["hits@10"]
    secondary_metric: Literal["mrr"]
    cv_folds: int = Field(ge=3)
    bootstrap_iterations: int = Field(gt=0)
    bootstrap_seed: int
    mrr_tolerance: float = Field(ge=0, le=1)
    other_kind_hits10_tolerance: float = Field(ge=0, le=1)
    frozen_selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    frozen_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    neural_grid_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    views: tuple[PruningView, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_views(self) -> PruningConfig:
        names = [view.name for view in self.views]
        if len(set(names)) != len(names):
            raise ValueError("pruning view names must be unique")
        return self

    @property
    def grid_sha256(self) -> str:
        return self.neural_grid_sha256

    def canonical_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @property
    def config_sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.canonical_payload()).encode()).hexdigest()


@dataclass(frozen=True)
class PruningViewResult:
    statements: tuple[ClinicalStatement, ...]
    document: dict[str, Any]


def load_pruning_config(path: Path = DEFAULT_PRUNING_CONFIG_PATH) -> PruningConfig:
    return PruningConfig.model_validate(read_yaml(path))


def _statement_payload(statement: ClinicalStatement) -> dict[str, Any]:
    return asdict(statement)


def _canonical_statements(statements: Sequence[ClinicalStatement]) -> tuple[ClinicalStatement, ...]:
    return tuple(
        sorted(
            statements,
            key=lambda statement: (
                statement.group_id,
                statement.split,
                -1 if statement.fold is None else statement.fold,
                statement.statement_id,
                statement.subject,
                statement.predicate,
                statement.object,
                statement.attributes_json,
                statement.qualifiers_json,
            ),
        )
    )


def _statements_sha256(statements: Sequence[ClinicalStatement]) -> str:
    payload = [_statement_payload(statement) for statement in statements]
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def _targets_sha256(statements: Sequence[ClinicalStatement]) -> str:
    payload = [asdict(target) for target in build_targets(statements)]
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def _view_digest(source: Mapping[str, Any], view: Mapping[str, Any], statements: Sequence[Mapping[str, Any]]) -> str:
    payload = {"source": dict(source), "view": dict(view), "statements": list(statements)}
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def _duplicate_key(statement: ClinicalStatement) -> tuple[Any, ...]:
    return (
        statement.group_id,
        statement.split,
        statement.fold,
        statement.subject,
        statement.predicate,
        statement.object,
        statement.attributes_json,
        statement.qualifiers_json,
    )


def _triple_key(statement: ClinicalStatement) -> tuple[Any, ...]:
    return (
        statement.group_id,
        statement.split,
        statement.fold,
        statement.subject,
        statement.predicate,
        statement.object,
    )


def _collapse_duplicates(statements: Sequence[ClinicalStatement]) -> tuple[ClinicalStatement, ...]:
    grouped: dict[tuple[Any, ...], list[ClinicalStatement]] = {}
    for statement in statements:
        grouped.setdefault(_duplicate_key(statement), []).append(statement)
    return _canonical_statements([min(rows, key=lambda row: row.statement_id) for rows in grouped.values()])


def _background_hub(statement: ClinicalStatement, degrees: Mapping[str, int], minimum: int) -> bool:
    endpoints = {
        value
        for value in (statement.subject, statement.object)
        if value != statement.group_id and not CLINICAL_GROUP_PATTERN.fullmatch(value)
    }
    missing = endpoints - set(degrees)
    if missing:
        raise ValueError(f"background degrees are missing non-group endpoints: {sorted(missing)}")
    return any(degrees[value] >= minimum for value in endpoints)


def _source_excluded(statement: ClinicalStatement, view: SourceScopedExclusionView) -> bool:
    try:
        attributes = json.loads(statement.attributes_json or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid attributes_json for {statement.statement_id}") from error
    if not isinstance(attributes, dict):
        raise ValueError(f"attributes_json must contain an object for {statement.statement_id}")
    value = attributes.get(view.attribute)
    if not isinstance(value, str) or not value:
        raise ValueError(f"source attribute {view.attribute} must be a nonempty string for {statement.statement_id}")
    return any(fnmatch.fnmatchcase(value, pattern) for pattern in view.path_patterns)


def materialize_pruning_view(
    statements: Sequence[ClinicalStatement],
    view: PruningView,
    *,
    source: Mapping[str, Any],
    background_degrees: Mapping[str, int] | None = None,
) -> PruningViewResult:
    """Build a derived context view without changing any target unit or raw input bytes."""
    if any(statement.split == "test" for statement in statements):
        raise ValueError("clinical pruning CV forbids final-test statements")
    before = _canonical_statements(statements)
    identifiers = [statement.statement_id for statement in before]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("clinical pruning requires unique input statement IDs")
    if background_degrees is not None and any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in background_degrees.values()
    ):
        raise ValueError("background degrees must be nonnegative integers")
    collisions = 0
    if isinstance(view, DuplicateCollapseView):
        after = _collapse_duplicates(before)
        triples = Counter(_triple_key(statement) for statement in after)
        collisions = sum(count - 1 for count in triples.values() if count > 1)
    else:
        kept: list[ClinicalStatement] = []
        for statement in before:
            if statement.predicate in TARGET_KIND_BY_PREDICATE:
                kept.append(statement)
            elif isinstance(view, HubExclusionView):
                if background_degrees is None:
                    raise ValueError("hub pruning view requires background degrees")
                if not _background_hub(statement, background_degrees, view.minimum_background_degree):
                    kept.append(statement)
            elif isinstance(view, SourceScopedExclusionView):
                if not _source_excluded(statement, view):
                    kept.append(statement)
            elif isinstance(view, NonclinicalExclusionView):
                if statement.predicate not in view.predicates:
                    kept.append(statement)
            else:
                raise TypeError(f"unsupported pruning view: {type(view).__name__}")
        after = _canonical_statements(kept)
    if build_targets(before) != build_targets(after):
        raise ValueError(f"pruning view {view.name} changed the protected target identities")
    before_nodes = {value for statement in before for value in (statement.subject, statement.object)}
    after_nodes = {value for statement in after for value in (statement.subject, statement.object)}
    view_payload = view.model_dump(mode="json")
    statement_payload = [_statement_payload(statement) for statement in after]
    target_counts = Counter(target.kind for target in build_targets(before))
    document = {
        "protocol": "clinical_pruning_view_v1",
        "name": view.name,
        "rule": view.rule,
        "view": view_payload,
        "source": dict(source),
        "raw_evidence_deleted": False,
        "statement_count_before": len(before),
        "statement_count_after": len(after),
        "statement_delta": len(after) - len(before),
        "removed_statements": len(before) - len(after),
        "node_count_before": len(before_nodes),
        "node_count_after": len(after_nodes),
        "node_delta": len(after_nodes) - len(before_nodes),
        "target_units": {kind: target_counts.get(kind, 0) for kind in TARGET_KINDS},
        "target_identity_preserved": True,
        "source_target_identity_sha256": _targets_sha256(before),
        "target_identity_sha256": _targets_sha256(after),
        "source_statements_sha256": _statements_sha256(before),
        "statements_sha256": _statements_sha256(after),
        "semantic_triple_collisions_preserved": collisions,
        "view_sha256": _view_digest(source, view_payload, statement_payload),
        "statements": statement_payload,
    }
    return PruningViewResult(after, document)


def write_pruning_view(result: PruningViewResult, path: Path) -> Path:
    """Write a view once; an existing path is accepted only with identical content."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != result.document:
            raise ValueError(f"immutable pruning view differs at {path}")
        return path
    atomic_write_json(path, result.document)
    return path


def read_pruning_view(path: Path) -> tuple[tuple[ClinicalStatement, ...], dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("protocol") != "clinical_pruning_view_v1":
        raise ValueError(f"invalid pruning view protocol: {path}")
    statements = tuple(ClinicalStatement(**row) for row in document["statements"])
    canonical = _canonical_statements(statements)
    if document.get("statements_sha256") != _statements_sha256(canonical):
        raise ValueError(f"pruning view statement checksum differs: {path}")
    expected = _view_digest(document["source"], document["view"], document["statements"])
    if document.get("view_sha256") != expected:
        raise ValueError(f"pruning view identity checksum differs: {path}")
    return canonical, document


def _selected_results(
    selection: Mapping[str, Any], evidence: Mapping[str, Any], kind: TargetKind
) -> tuple[dict[str, Any], list[Mapping[str, Any]]] | None:
    selected = selection["selection"][kind]
    method = selected.get("method")
    if method is None or selected.get("status") == "unsupported":
        return None
    cell_id = selected.get("cell_id")
    if method == "neural":
        if not isinstance(cell_id, str) or not cell_id:
            raise ValueError(f"neural selection for {kind} lacks a cell ID")
        results = evidence["cell_fold_results"][cell_id]["neural"]
    else:
        regularization = "1.0"
        if method == "kernel":
            if not isinstance(cell_id, str) or not cell_id.startswith("kernel:"):
                raise ValueError(f"kernel selection for {kind} lacks a regularization ID")
            regularization = str(float(cell_id.split(":", 1)[1]))
        elif cell_id is not None:
            raise ValueError(f"{method} selection for {kind} must not carry a cell ID")
        baseline_results = evidence["baseline_fold_results"]
        if regularization not in baseline_results or method not in baseline_results[regularization]:
            raise ValueError(f"selected {method} evidence is missing for {kind} at regularization {regularization}")
        results = baseline_results[regularization][method]
    return dict(selected), list(results)


def _observations(results: Sequence[Mapping[str, Any]], kind: TargetKind) -> list[dict[str, Any]]:
    observations = [
        dict(prediction) for result in results for prediction in result["predictions"] if prediction["kind"] == kind
    ]
    keys = [_observation_key(observation) for observation in observations]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate selected out-of-fold targets for {kind}")
    return [observation for _, observation in sorted(zip(keys, observations, strict=True))]


def _observation_key(observation: Mapping[str, Any]) -> tuple[str, str, str, int]:
    return (
        str(observation["group_id"]),
        str(observation["kind"]),
        str(observation["object"]),
        int(observation["fold"]),
    )


def _rank_metric(rank: int, metric: str) -> float:
    if rank < 1:
        raise ValueError("ranks must be one-based")
    return 1.0 / rank if metric == "mrr" else float(rank <= int(metric.removeprefix("hits@")))


def _points(observations: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    return {
        "support": len(observations),
        **{
            metric: sum(_rank_metric(int(observation["rank"]), metric) for observation in observations)
            / len(observations)
            for metric in ("hits@1", "hits@10", "mrr")
        },
    }


def _paired(
    before: Sequence[Mapping[str, Any]], after: Sequence[Mapping[str, Any]], metric: str, *, iterations: int, seed: int
) -> dict[str, Any]:
    differences = [
        _rank_metric(int(new["rank"]), metric) - _rank_metric(int(old["rank"]), metric)
        for old, new in zip(before, after, strict=True)
    ]
    clusters = [str(observation["group_id"]) for observation in before]
    result = paired_difference_ci(differences, clusters, iterations=iterations, seed=seed)
    return {
        "difference": result["difference"],
        "ci": result["ci"],
        "ci_excludes_zero": result["ci_excludes_zero"],
        "above_unpruned": result["above_frequency"],
        "below_unpruned": result["below_frequency"],
    }


def compare_selected_methods(
    unpruned_selection: Mapping[str, Any],
    unpruned_evidence: Mapping[str, Any],
    challenger_selection: Mapping[str, Any],
    challenger_evidence: Mapping[str, Any],
    *,
    bootstrap_iterations: int = 2000,
    bootstrap_seed: int = 20261120,
) -> dict[str, dict[str, Any]]:
    """Compare two per-kind selections directly on identical out-of-fold target identities."""
    comparisons: dict[str, dict[str, Any]] = {}
    for kind_index, kind in enumerate(TARGET_KINDS):
        before_selected = _selected_results(unpruned_selection, unpruned_evidence, kind)
        after_selected = _selected_results(challenger_selection, challenger_evidence, kind)
        if before_selected is None or after_selected is None:
            comparisons[kind] = {"status": "unsupported", "pooled": False}
            continue
        before = _observations(before_selected[1], kind)
        after = _observations(after_selected[1], kind)
        if not before and not after:
            comparisons[kind] = {"status": "unsupported", "pooled": False, "reason": "no_oof_targets"}
            continue
        if [_observation_key(observation) for observation in before] != [
            _observation_key(observation) for observation in after
        ]:
            raise ValueError(f"selected target identity differs for {kind}")
        for old, new in zip(before, after, strict=True):
            if old["frequency_rank"] != new["frequency_rank"] or old["seen_in_reference"] != new["seen_in_reference"]:
                raise ValueError(f"selected reference metadata differs for {kind}")
        comparisons[kind] = {
            "status": "supported",
            "unpruned": before_selected[0] | _points(before),
            "challenger": after_selected[0] | _points(after),
            "paired_hits@10": _paired(
                before,
                after,
                "hits@10",
                iterations=bootstrap_iterations,
                seed=bootstrap_seed + 100 * kind_index,
            ),
            "paired_mrr": _paired(
                before,
                after,
                "mrr",
                iterations=bootstrap_iterations,
                seed=bootstrap_seed + 100 * kind_index + 1,
            ),
        }
    return comparisons


def adopt_pruning_views(
    config: PruningConfig, comparisons: Mapping[str, Mapping[str, Mapping[str, Any]]]
) -> dict[str, dict[str, Any]]:
    """Adopt per kind only on a paired Hits@10 win with preregistered collateral tolerances."""
    expected = {view.name for view in config.views}
    if set(comparisons) != expected:
        raise ValueError(f"pruning comparisons must exactly cover {sorted(expected)}")
    adoption: dict[str, dict[str, Any]] = {}
    for kind in TARGET_KINDS:
        eligible: list[tuple[str, Mapping[str, Any]]] = []
        reasons: dict[str, str] = {}
        for view_name in sorted(comparisons):
            values = comparisons[view_name][kind]
            if values.get("status") != "supported":
                reasons[view_name] = "unsupported"
                continue
            if values["paired_hits@10"]["ci"]["lower"] <= 0:
                reasons[view_name] = "no_ci_supported_hits10_win"
                continue
            if values["paired_mrr"]["difference"] < -config.mrr_tolerance:
                reasons[view_name] = "mrr_tolerance_exceeded"
                continue
            collateral = False
            for other in TARGET_KINDS:
                other_values = comparisons[view_name][other]
                if other_values.get("status") != "supported":
                    reasons[view_name] = "other_kind_unsupported"
                    collateral = True
                    break
                if other_values["paired_hits@10"]["difference"] < -config.other_kind_hits10_tolerance:
                    reasons[view_name] = "other_kind_tolerance_exceeded"
                    collateral = True
                    break
                if other_values["paired_mrr"]["difference"] < -config.mrr_tolerance:
                    reasons[view_name] = "other_kind_mrr_tolerance_exceeded"
                    collateral = True
                    break
            if not collateral:
                eligible.append((view_name, values))
        if not eligible:
            best_view = max(
                comparisons,
                key=lambda name: (
                    comparisons[name][kind].get("paired_hits@10", {}).get("difference", float("-inf")),
                    comparisons[name][kind].get("paired_mrr", {}).get("difference", float("-inf")),
                    name,
                ),
            )
            adoption[kind] = {
                "adopted": False,
                "view": None,
                "method": "unpruned_frozen",
                "reason": reasons[best_view],
                "best_view": best_view,
            }
            continue
        view_name, values = min(
            eligible,
            key=lambda item: (
                -item[1]["paired_hits@10"]["difference"],
                -item[1]["paired_mrr"]["difference"],
                item[0],
            ),
        )
        adoption[kind] = {
            "adopted": True,
            "view": view_name,
            "method": values["challenger"]["method"],
            "cell_id": values["challenger"].get("cell_id"),
            "reason": "paired_hits10_ci_above_unpruned_with_tolerances",
            "paired_hits@10": values["paired_hits@10"],
            "paired_mrr": values["paired_mrr"],
        }
    return adoption


def build_pruning_report(
    config: PruningConfig,
    view_documents: Sequence[Mapping[str, Any]],
    comparisons: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Build the durable report; view row payloads stay in their separate immutable artifacts."""
    by_name = {document["name"]: document for document in view_documents}
    if set(by_name) != {view.name for view in config.views}:
        raise ValueError("pruning report views differ from the preregistration")
    adoption = adopt_pruning_views(config, comparisons)
    return {
        "protocol": "clinical_pruning_report_v1",
        "preregistration_id": config.preregistration_id,
        "preregistration_config_sha256": config.config_sha256,
        "preregistration_note": config.preregistration_note,
        "raw_evidence_deleted": False,
        "comparison_mode": "grouped_kfold_cv",
        "test_consulted": False,
        "test_statement_rows_read": 0,
        "primary_metric": "hits@10",
        "secondary_metric": "mrr",
        "mrr_tolerance": config.mrr_tolerance,
        "other_kind_hits10_tolerance": config.other_kind_hits10_tolerance,
        "frozen_selection_sha256": config.frozen_selection_sha256,
        "frozen_evidence_sha256": config.frozen_evidence_sha256,
        "neural_grid_sha256": config.neural_grid_sha256,
        "views": [
            {key: value for key, value in by_name[view.name].items() if key != "statements"} for view in config.views
        ],
        "comparisons": comparisons,
        "adoption": adoption,
        "no_win_outcome": not any(values["adopted"] for values in adoption.values()),
    }


__all__ = [
    "DEFAULT_PRUNING_CONFIG_PATH",
    "DuplicateCollapseView",
    "HubExclusionView",
    "NonclinicalExclusionView",
    "PruningConfig",
    "PruningView",
    "PruningViewResult",
    "SourceScopedExclusionView",
    "adopt_pruning_views",
    "build_pruning_report",
    "compare_selected_methods",
    "load_pruning_config",
    "materialize_pruning_view",
    "read_pruning_view",
    "write_pruning_view",
]
