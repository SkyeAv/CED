"""Frozen clinical split registry with burned-group exclusions and grouped CV folds.

The 13 groups revealed by the sealed baseline are excluded from the final test.
The four old test groups are train-only references; the nine old validation groups
remain CV-eligible. Selection consumes only the new census. ``cold_group`` and
``masked_profile`` remain explicit, distinct protocols. Frozen manifests bind the
new dataset, census, and topology configuration and carry their start sentinel.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import Field, PositiveInt, model_validator

from ced.acquisition.base import atomic_write_json
from ced.config.models import ConfigBase
from ced.model.clinical_census import ClinicalCensusReport
from ced.model.contexts import FAMILY_ID_PATTERN

BURNED_GROUPS: tuple[str, ...] = (
    "CED:Case_Report_PMC11978542",
    "CED:Case_Report_PMC5902284",
    "CED:Case_Report_PMC8984528",
    "CED:Family_24",
    "CED:Case_Report_PMC2719210",
    "CED:Case_Report_PMC5334020",
    "CED:Case_Report_PMC5549422",
    "CED:Case_Report_PMC7208356",
    "CED:Case_Report_PMC8076616",
    "CED:Family_15",
    "CED:Family_17",
    "CED:Family_5",
    "CED:Family_6",
)
SEALED_TEST_GROUPS: tuple[str, ...] = BURNED_GROUPS[:4]
SEALED_VALIDATION_GROUPS: tuple[str, ...] = BURNED_GROUPS[4:]
NEW_CASE_REPORTS: tuple[str, ...] = (
    "CED:Case_Report_PMC11665146",
    "CED:Case_Report_PMC3180724",
    "CED:Case_Report_PMC3849834",
    "CED:Case_Report_PMC9450549",
)
CASE_REPORT_ID_PATTERN = re.compile(r"^CED:Case_Report_PMC[0-9]+$")
MAX_TEST_GROUPS = 12
MIN_CV_FOLDS = 3
PREFERRED_CV_FOLDS = 5
ASSIGNMENT_RULE = (
    "13 sealed groups are excluded from final test; four old test groups are train-only references "
    "and nine old validation groups remain CV-eligible; deterministic final test (<= 12 groups) "
    "uses sha256(snapshot_id:clinical-split-v2 + NUL + group); families and case reports remain in "
    "test and CV/train; positive-object support stays positive in test, every fold evaluation, "
    "and every complementary fold-training pool (prefer 5 folds, at least 3)"
)
GroupKind = Literal["family", "case_report"]


def clinical_group_kind(group: str) -> GroupKind:
    """Classify a validated clinical group ID; never label unknown IDs as reports."""
    if FAMILY_ID_PATTERN.fullmatch(group):
        return "family"
    if CASE_REPORT_ID_PATTERN.fullmatch(group):
        return "case_report"
    raise ValueError(f"invalid clinical group ID: {group}")


def salt_digest(snapshot_id: str, group: str) -> str:
    return hashlib.sha256(f"{snapshot_id}:clinical-split-v2\0{group}".encode()).hexdigest()


class GroupAssignment(ConfigBase):
    group: str
    kind: GroupKind
    split: Literal["test", "cv", "train_only"]
    fold: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _fold_label(self) -> GroupAssignment:
        if self.split == "cv" and self.fold is None:
            raise ValueError(f"cv group {self.group} needs a fold")
        if self.split != "cv" and self.fold is not None:
            raise ValueError(f"non-CV group {self.group} must not carry a fold")
        clinical_group_kind(self.group)
        return self


class KindSupport(ConfigBase):
    """Summed per-predicate positive objects; alternate mutation predicates are not deduplicated."""

    test: PositiveInt
    train: PositiveInt
    folds: list[PositiveInt] = Field(min_length=MIN_CV_FOLDS)
    train_folds: list[PositiveInt] = Field(min_length=MIN_CV_FOLDS)


class StartSentinel(ConfigBase):
    """Written before the frozen manifest and every final-test statement read."""

    protocol: Literal["clinical_split_start_sentinel"] = "clinical_split_start_sentinel"
    started_at_utc: datetime
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _utc(self) -> StartSentinel:
        if self.started_at_utc.utcoffset() != timedelta(0):
            raise ValueError("clinical split start sentinel must be timezone-aware UTC")
        return self


class ClinicalSplitManifest(ConfigBase):
    protocol: Literal["clinical_split_v2"] = "clinical_split_v2"
    split_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    snapshot_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    snapshot_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    clinical_census_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    topology_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    clinical_groups: PositiveInt
    final_test_protocol: Literal["masked_profile"] = "masked_profile"
    model_selection_protocol: Literal["masked_profile"] = "masked_profile"
    background_graph_protocol: Literal["cold_group"] = "cold_group"
    assignment_rule: str
    burned_groups: list[str]
    new_case_reports: list[str]
    cv_folds: int = Field(ge=MIN_CV_FOLDS)
    groups: list[GroupAssignment]
    kind_support: dict[str, KindSupport]
    start_sentinel: StartSentinel | None = None
    canonical_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _invariants(self) -> ClinicalSplitManifest:
        if self.split_id != self.canonical_sha256:
            raise ValueError("split id and canonical manifest hash differ")
        if (
            len(self.groups) != self.clinical_groups
            or len({entry.group for entry in self.groups}) != self.clinical_groups
        ):
            raise ValueError("clinical group assignments are incomplete or duplicated")
        test = {entry.group for entry in self.groups if entry.split == "test"}
        cv = [entry for entry in self.groups if entry.split == "cv"]
        reference_only = {entry.group for entry in self.groups if entry.split == "train_only"}
        if reference_only != set(SEALED_TEST_GROUPS):
            raise ValueError("exactly the four old sealed test groups must be train-only references")
        if not 1 <= len(test) <= MAX_TEST_GROUPS or not cv:
            raise ValueError("final test and CV populations must both be nonempty")
        if len(self.burned_groups) != 13 or set(self.burned_groups) != set(BURNED_GROUPS):
            raise ValueError("burned-group registry does not match the 13 sealed groups")
        if set(self.new_case_reports) != set(NEW_CASE_REPORTS) or len(self.new_case_reports) != 4:
            raise ValueError("new-case-report registry does not match the four integrated reports")
        if test & set(BURNED_GROUPS) or set(BURNED_GROUPS) & set(NEW_CASE_REPORTS):
            raise ValueError("burned groups cannot enter final test or the new-report registry")
        if {entry.kind for entry in self.groups if entry.group in test} != {"family", "case_report"}:
            raise ValueError("final test must contain both families and case reports")
        if {entry.kind for entry in cv} != {"family", "case_report"}:
            raise ValueError("CV/train must contain both families and case reports")
        if any(entry.fold is None or not 0 <= entry.fold < self.cv_folds for entry in cv):
            raise ValueError("CV fold assignment is outside the registered fold range")
        if {entry.fold for entry in cv} != set(range(self.cv_folds)):
            raise ValueError("CV folds must be contiguous and nonempty")
        for kind, support in self.kind_support.items():
            if len(support.folds) != self.cv_folds or len(support.train_folds) != self.cv_folds:
                raise ValueError(f"fold support length differs from CV registry for {kind}")
        if self.start_sentinel is not None and self.start_sentinel.manifest_sha256 != self.canonical_sha256:
            raise ValueError("embedded start sentinel does not match the frozen manifest")
        return self

    @property
    def test_groups(self) -> list[str]:
        return [entry.group for entry in self.groups if entry.split == "test"]

    def canonical_payload(self) -> str:
        payload = self.model_dump(mode="json")
        for field in ("split_id", "canonical_sha256", "start_sentinel"):
            payload.pop(field)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _rankable_target_supports(census: ClinicalCensusReport) -> dict[str, dict[str, int]]:
    """Positive-object support per rankable kind; observed zeros never count as positives."""
    supports: dict[str, dict[str, int]] = {}
    for predicate in sorted(census.predicates):
        entry = census.predicates[predicate]
        if not entry.rankable or entry.target_kind is None:
            continue
        target = supports.setdefault(entry.target_kind, {})
        for group, group_census in entry.groups.items():
            target[group] = target.get(group, 0) + group_census.positive_objects
    supports = {kind: groups for kind, groups in supports.items() if sum(groups.values()) > 0}
    if set(supports) != set(census.group_target_kinds):
        raise ValueError("rankable positive support does not cover the registered target kinds")
    return supports


def _group_population(census: ClinicalCensusReport) -> set[str]:
    population: set[str] = set()
    for entry in census.predicates.values():
        population.update(entry.groups)
    if census.clinical_groups != len(population):
        raise ValueError(
            f"census declares {census.clinical_groups} clinical groups but predicates cover {len(population)}"
        )
    missing = [group for group in (*BURNED_GROUPS, *NEW_CASE_REPORTS) if group not in population]
    if missing:
        raise ValueError(f"registered groups absent from census population: {missing}")
    for group in population:
        clinical_group_kind(group)
    return population


def _select_test_groups(
    eligible: list[str], supports: dict[str, dict[str, int]], kinds: dict[str, GroupKind]
) -> list[str]:
    """Select in hash order without zeroing a remaining group-kind or target-kind support."""
    selected: list[str] = []
    remaining_kinds: dict[GroupKind, int] = {"family": 0, "case_report": 0}
    for kind in kinds.values():
        remaining_kinds[kind] += 1
    totals = {kind: sum(support.values()) for kind, support in supports.items()}
    selected_support = dict.fromkeys(supports, 0)
    for group in eligible:
        if len(selected) >= MAX_TEST_GROUPS:
            break
        if not any(support.get(group, 0) > 0 for support in supports.values()):
            continue
        kind = kinds[group]
        if remaining_kinds[kind] - 1 < 1:
            continue
        if any(totals[kind] - selected_support[kind] - support.get(group, 0) < 1 for kind, support in supports.items()):
            continue
        selected.append(group)
        remaining_kinds[kind] -= 1
        for kind, support in supports.items():
            selected_support[kind] += support.get(group, 0)
    if {kinds[group] for group in selected} != {"family", "case_report"}:
        raise ValueError("test selection feasibility failed: families and case reports must both be represented")
    missing = [kind for kind, support in supports.items() if sum(support.get(group, 0) for group in selected) < 1]
    if missing:
        raise ValueError(f"test selection feasibility failed: no positive support for {missing}")
    return selected


def _assign_folds(
    cv_groups: list[str],
    supports: dict[str, dict[str, int]],
    folds: int,
    salt: str,
    kinds: dict[str, GroupKind],
    train_totals: dict[str, int],
) -> dict[str, int] | None:
    """Balance folds and require positive evaluation and complementary training support."""
    kind_names = sorted(supports)
    order = sorted(cv_groups, key=lambda group: (hashlib.sha256(f"{salt}\0{group}".encode()).hexdigest(), group))
    fold_supports = [[0] * folds for _ in kind_names]
    fold_kinds: list[dict[GroupKind, int]] = [{"family": 0, "case_report": 0} for _ in range(folds)]
    assignment: dict[str, int] = {}
    for group in order:
        scores: list[tuple[int, int, int]] = []
        for fold in range(folds):
            newly_covered = sum(
                1
                for index, kind in enumerate(kind_names)
                if supports[kind].get(group, 0) > 0 and fold_supports[index][fold] == 0
            )
            scores.append(
                (
                    newly_covered,
                    -fold_kinds[fold][kinds[group]],
                    -sum(fold_supports[index][fold] for index in range(len(kind_names))),
                )
            )
        chosen = max(range(folds), key=lambda fold: (scores[fold], -fold))
        assignment[group] = chosen
        for index, kind in enumerate(kind_names):
            fold_supports[index][chosen] += supports[kind].get(group, 0)
        fold_kinds[chosen][kinds[group]] += 1
    if any(
        fold_supports[index][fold] < 1 or train_totals[kind] - fold_supports[index][fold] < 1
        for fold in range(folds)
        for index, kind in enumerate(kind_names)
    ):
        return None
    return assignment


def build_split_manifest(
    census: ClinicalCensusReport,
    *,
    dataset_id: str,
    dataset_manifest_sha256: str,
    clinical_census_sha256: str,
    topology_config_sha256: str,
) -> ClinicalSplitManifest:
    """Build a deterministic manifest bound to the reprepared dataset and topology."""
    supports = _rankable_target_supports(census)
    population = _group_population(census)
    eligible = sorted(population - set(BURNED_GROUPS), key=lambda group: salt_digest(census.snapshot_id, group))
    kinds: dict[str, GroupKind] = {group: clinical_group_kind(group) for group in sorted(population)}
    test_groups = _select_test_groups(eligible, supports, kinds)
    train_groups = sorted(population - set(test_groups), key=lambda group: salt_digest(census.snapshot_id, group))
    cv_groups = [group for group in train_groups if group not in set(SEALED_TEST_GROUPS)]
    train_totals = {kind: sum(support.get(group, 0) for group in train_groups) for kind, support in supports.items()}
    salt = f"{census.snapshot_id}:clinical-split-v2"
    assignment: dict[str, int] | None = None
    folds = MIN_CV_FOLDS
    for candidate_folds in range(PREFERRED_CV_FOLDS, MIN_CV_FOLDS - 1, -1):
        assignment = _assign_folds(cv_groups, supports, candidate_folds, salt, kinds, train_totals)
        if assignment is not None:
            folds = candidate_folds
            break
    if assignment is None:
        raise ValueError(
            f"CV fold feasibility failed: no K in [{MIN_CV_FOLDS}, {PREFERRED_CV_FOLDS}] keeps every "
            "rankable target kind positive in every fold; split registry refuses to weaken constraints"
        )
    entries = [GroupAssignment(group=group, kind=kinds[group], split="test") for group in sorted(test_groups)]
    entries += [
        GroupAssignment(group=group, kind=kinds[group], split="cv", fold=assignment[group])
        for group in sorted(cv_groups)
    ]
    entries += [
        GroupAssignment(group=group, kind=kinds[group], split="train_only") for group in sorted(SEALED_TEST_GROUPS)
    ]
    kind_support = {}
    for kind, support in sorted(supports.items()):
        fold_support = [
            sum(support.get(group, 0) for group in cv_groups if assignment[group] == fold) for fold in range(folds)
        ]
        kind_support[kind] = KindSupport(
            test=sum(support.get(group, 0) for group in test_groups),
            train=train_totals[kind],
            folds=fold_support,
            train_folds=[train_totals[kind] - value for value in fold_support],
        )
    manifest = ClinicalSplitManifest(
        split_id="0" * 64,
        snapshot_id=census.snapshot_id,
        snapshot_manifest_sha256=census.snapshot_manifest_sha256,
        dataset_id=dataset_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        clinical_census_sha256=clinical_census_sha256,
        topology_config_sha256=topology_config_sha256,
        clinical_groups=census.clinical_groups,
        assignment_rule=ASSIGNMENT_RULE,
        burned_groups=list(BURNED_GROUPS),
        new_case_reports=list(NEW_CASE_REPORTS),
        cv_folds=folds,
        groups=entries,
        kind_support=kind_support,
        canonical_sha256="0" * 64,
    )
    canonical = hashlib.sha256(manifest.canonical_payload().encode()).hexdigest()
    return manifest.model_copy(update={"split_id": canonical, "canonical_sha256": canonical})


def write_start_sentinel(
    path: Path, manifest: ClinicalSplitManifest, *, now: Callable[[], datetime] | None = None
) -> StartSentinel:
    """Atomically write a sentinel; an existing sentinel is reusable only for the same split."""
    sentinel = StartSentinel(
        started_at_utc=(now or (lambda: datetime.now(UTC)))().replace(microsecond=0),
        manifest_sha256=manifest.canonical_sha256,
    )
    if path.exists():
        existing = StartSentinel.model_validate_json(path.read_text(encoding="utf-8"))
        if existing.manifest_sha256 != sentinel.manifest_sha256:
            raise ValueError("start sentinel belongs to a different frozen split; use a new split id")
        return existing
    atomic_write_json(path, sentinel.model_dump(mode="json"))
    return sentinel


def write_frozen_manifest(
    path: Path,
    sentinel_path: Path,
    manifest: ClinicalSplitManifest,
    *,
    now: Callable[[], datetime] | None = None,
) -> ClinicalSplitManifest:
    """Write sentinel first, then the immutable manifest embedding that sentinel."""
    if path.exists():
        existing = load_frozen_manifest(path)
        if existing.canonical_sha256 != manifest.canonical_sha256:
            raise ValueError("frozen manifest already exists for a different split; use a new split id")
        load_start_sentinel(sentinel_path, existing)
        return existing
    sentinel = write_start_sentinel(sentinel_path, manifest, now=now)
    frozen = ClinicalSplitManifest.model_validate(manifest.model_copy(update={"start_sentinel": sentinel}))
    atomic_write_json(path, frozen.model_dump(mode="json"))
    return frozen


def load_start_sentinel(path: Path, manifest: ClinicalSplitManifest) -> StartSentinel:
    """Validate the separate and embedded sentinels before any final-test read."""
    if not path.exists():
        raise ValueError(f"start sentinel missing; final-test statements must not be read: {path}")
    sentinel = StartSentinel.model_validate_json(path.read_text(encoding="utf-8"))
    if sentinel.manifest_sha256 != manifest.canonical_sha256 or sentinel != manifest.start_sentinel:
        raise ValueError("start sentinel does not match the frozen split manifest")
    return sentinel


def read_test_groups_guarded(
    sentinel_path: Path, manifest: ClinicalSplitManifest, read: Callable[[list[str]], None]
) -> None:
    """Invoke a final-test read hook only after sentinel ordering is proven."""
    load_start_sentinel(sentinel_path, manifest)
    read(manifest.test_groups)


def load_frozen_manifest(path: Path) -> ClinicalSplitManifest:
    """Verify identity, canonical content, and the embedded sentinel when loading a frozen split."""
    manifest = ClinicalSplitManifest.model_validate_json(path.read_text(encoding="utf-8"))
    canonical = hashlib.sha256(manifest.canonical_payload().encode()).hexdigest()
    if manifest.split_id != canonical or manifest.canonical_sha256 != canonical:
        raise ValueError(f"frozen split manifest content changed; re-register as a new split id: {path}")
    if manifest.start_sentinel is None:
        raise ValueError("frozen split manifest has no embedded start sentinel")
    return manifest
