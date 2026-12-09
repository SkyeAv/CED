"""Controls and summaries for exploratory non-test candidate cold start."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ced.model.clinical_nested_selection import Prediction, _metrics, _paired, _stratum, align_predictions
from ced.model.clinical_profile import ClinicalStatement

_ALLELE = re.compile(
    r"(?i)(?:\b[cnmg]\.\s*[-*]?\d[\w_+>*-]*|\bp\.\s*\(?[a-z]{1,3}\d[\w_*]*|"
    r"\b[a-z]{1,3}\d{1,5}(?:[a-z]{1,3}|\*)\b|\b\d+[acgt]\s*(?:>|→)\s*[acgt]\b|"
    r"\b\d+(?:_\d+)?(?:del|dup|ins)[acgt\d]*\b)"
)


def allele_notation(labels: Sequence[str | None]) -> bool:
    """Count recognizable notation, without inferring identities or validating alleles."""
    return any(label and _ALLELE.search(label) for label in labels)


def profile_donors(rows: Sequence[ClinicalStatement], *, seed: int) -> dict[str, str]:
    """One seeded derangement per fold, moving complete group profiles, not individual events."""
    if not rows or any(row.split != "cv" or row.fold is None or not row.group_id for row in rows):
        raise ValueError("profile shuffling requires grouped rows from a single CV fold")
    if len({row.fold for row in rows}) != 1:
        raise ValueError("profile shuffling requires a single CV fold")
    groups = sorted({row.group_id for row in rows})
    if len(groups) < 2:
        raise ValueError("profile shuffling requires at least two groups")
    order = np.random.default_rng(seed).permutation(groups).tolist()
    return dict(zip(order, order[1:] + order[:1], strict=True))


def rank_comparison(
    methods: Mapping[str, Sequence[Prediction]],
    group_sizes: Mapping[str, int],
    contrasts: Sequence[tuple[str, str]],
    *,
    baseline: str,
    iterations: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    """Summarize the same held-out targets in each method, clustered by clinical group."""
    aligned = {name: align_predictions(methods[baseline], rows) for name, rows in methods.items()}
    strata = ("all", "seen", "unseen")
    result = {}
    for kind in sorted({row.kind for row in aligned[baseline]}):
        rows_by_method = {
            name: {label: _stratum([row for row in rows if row.kind == kind], label) for label in strata}
            for name, rows in aligned.items()
        }
        result[kind] = {
            "methods": {
                name: {label: _metrics(rows, group_sizes) for label, rows in subsets.items()}
                for name, subsets in rows_by_method.items()
            },
            "contrasts": {
                f"{left}_vs_{right}": {
                    label: _direction_names(
                        _paired(
                            rows_by_method[left][label],
                            rows_by_method[right][label],
                            iterations=iterations,
                            seed=seed,
                            confidence=confidence,
                        )
                    )
                    for label in strata
                }
                for left, right in contrasts
            },
        }
    return result


_DIRECTION_FIELDS = {"above_right": "above_frequency", "below_right": "below_frequency"}


def _direction_names(comparison: dict[str, Any]) -> dict[str, Any]:
    metrics = {}
    for metric, fields in comparison["metrics"].items():
        fields = dict(fields)
        metrics[metric] = fields | {key: fields.pop(old, False) for key, old in _DIRECTION_FIELDS.items()}
    return comparison | {"metrics": metrics}
