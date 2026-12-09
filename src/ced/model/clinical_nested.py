"""Reference partitions for nested CV of frozen, non-test clinical groups."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from ced.model.clinical_profile import CLINICAL_GROUP_PATTERN, ClinicalStatement, qualifier_items


def partition_id(excluded: tuple[int, ...]) -> str:
    return "-".join(map(str, sorted(excluded)))


@dataclass(frozen=True)
class NestedRows:
    folds: tuple[tuple[ClinicalStatement, ...], ...]
    train_only: tuple[ClinicalStatement, ...]

    @classmethod
    def from_rows(cls, rows: Sequence[ClinicalStatement], fold_count: int) -> NestedRows:
        """Reject group or statement ownership that could bypass an inner/outer holdout."""
        if fold_count < 3:
            raise ValueError("nested CV requires at least three folds")
        by_fold: list[list[ClinicalStatement]] = [[] for _ in range(fold_count)]
        train_only = []
        assignments: dict[str, tuple[str, int | None]] = {}
        owners: dict[str, str] = {}
        ordered = sorted(rows, key=lambda row: (row.group_id, row.statement_id))
        for row in ordered:
            if row.split == "cv" and row.fold is not None and 0 <= row.fold < fold_count:
                by_fold[row.fold].append(row)
            elif row.split == "train_only" and row.fold is None:
                train_only.append(row)
            else:
                raise ValueError("nested CV accepts only consistent frozen non-test rows")
            assignment = (row.split, row.fold)
            if not row.group_id or assignments.setdefault(row.group_id, assignment) != assignment:
                raise ValueError(f"clinical group spans folds/splits or is missing: {row.group_id}")
            if owners.setdefault(row.statement_id, row.group_id) != row.group_id:
                raise ValueError(f"clinical statement spans groups: {row.statement_id}")
        if not all(by_fold):
            raise ValueError("nested CV requires nonempty CV folds")
        for row in ordered:
            assignment = (row.split, row.fold)
            for key, value in qualifier_items(row):
                # The encoder can consume any group-shaped qualifier value. Original free-text
                # annotations are audit-only, but original or nested structured group IDs are not.
                if (
                    key.rsplit(":", 1)[-1] == "population_context_qualifier" or CLINICAL_GROUP_PATTERN.fullmatch(value)
                ) and (assignments.get(value) != assignment):
                    raise ValueError(f"population qualifier crosses a fold/split: {row.statement_id}")
            for endpoint in (row.subject, row.object):
                if CLINICAL_GROUP_PATTERN.fullmatch(endpoint) and assignments.get(endpoint) != assignment:
                    raise ValueError(f"clinical endpoint crosses a fold/split: {row.statement_id}")
        return cls(tuple(map(tuple, by_fold)), tuple(train_only))

    @property
    def exclusions(self) -> tuple[tuple[int, ...], ...]:
        return (*combinations(range(len(self.folds)), 1), *combinations(range(len(self.folds)), 2))

    def reference(self, excluded: tuple[int, ...]) -> tuple[ClinicalStatement, ...]:
        if tuple(sorted(excluded)) not in self.exclusions:
            raise ValueError("invalid held-out folds for a nested reference partition")
        return (
            *self.train_only,
            *(row for fold, rows in enumerate(self.folds) if fold not in excluded for row in rows),
        )

    def evaluation(self, fold: int) -> tuple[ClinicalStatement, ...]:
        if not 0 <= fold < len(self.folds):
            raise ValueError("invalid evaluation fold")
        return self.folds[fold]
