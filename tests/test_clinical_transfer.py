from __future__ import annotations

import numpy as np
import pytest

from ced.model.clinical_profile import ClinicalStatement, TargetKind, evaluate_masked_profiles
from ced.model.clinical_transfer import profile_transfer_scores


def row(group: str, value: str, fold: int, predicate: str = "biolink:has_phenotype") -> ClinicalStatement:
    return ClinicalStatement(group, "cv", group, predicate, value, f"{group}-{value}", fold=fold)


def test_transfer_uses_only_train_exemplars_and_preserves_the_candidate_universe() -> None:
    training = [row("g1", "HP:A", 0), row("g1", "LOC:A", 0, "biolink:location_of")]
    query = [row("g2", "HP:B", 1), row("g2", "LOC:A", 1, "biolink:location_of")]
    candidates: dict[TargetKind, tuple[str, ...]] = {"phenotype": ("HP:A", "HP:B", "HP:C"), "location": ("LOC:A",)}
    vectors = {
        "HP:A": np.array([1.0, 0.0]),
        "HP:B": np.array([0.0, 1.0]),
        "HP:C": np.array([0.6, 0.8]),
        "LOC:A": np.array([0.0, 0.0]),
    }
    scores = profile_transfer_scores(training + query, candidates, vectors, fold=1)
    assert scores["g2", "phenotype", "HP:B"] == pytest.approx({"HP:A": 1.0, "HP:B": 0.0, "HP:C": 0.6})
    assert scores["g2", "location", "LOC:A"] == {"LOC:A": 0.0}
    swapped = [row("g2", "HP:C", 1), query[1]]
    other = profile_transfer_scores(training + swapped, candidates, vectors, fold=1)
    assert other["g2", "phenotype", "HP:C"] == scores["g2", "phenotype", "HP:B"]
    assert profile_transfer_scores(list(reversed(training + query)), candidates, vectors, fold=1) == scores
    with pytest.raises(ValueError, match="missing transfer vectors"):
        profile_transfer_scores(training + query, candidates, {"HP:A": vectors["HP:A"]}, fold=1)
    with pytest.raises(ValueError, match="finite"):
        profile_transfer_scores(training + query, candidates, vectors | {"HP:C": np.array([np.nan, 1])}, fold=1)
    with pytest.raises(ValueError, match="train and CV"):
        profile_transfer_scores(
            training + query + [ClinicalStatement("g3", "test", "g3", "biolink:has_phenotype", "HP:A", "test")],
            candidates,
            vectors,
            fold=1,
        )


def test_tie_break_cannot_cross_frozen_primary_or_frequency_and_uses_filtered_tie_size() -> None:
    rows = [row("g1", "HP:A", 0), row("g0", "HP:A", 0), row("g2", "HP:Z", 1), row("g2", "HP:K", 1)]
    candidates: dict[TargetKind, tuple[str, ...]] = {"phenotype": ("HP:A", "HP:B", "HP:K", "HP:Z")}
    ties: dict[tuple[str, TargetKind, str], dict[str, float]] = {
        ("g2", "phenotype", target): {"HP:A": -10.0, "HP:B": 0.0, "HP:K": 10.0, "HP:Z": 10.0}
        for target in ("HP:Z", "HP:K")
    }
    for method, prior in [("frequency", 0.0), ("cooccurrence", 0.0), ("cooccurrence", 1.0)]:
        methods: dict[TargetKind, str] = {"phenotype": method}
        control = evaluate_masked_profiles(
            rows, candidates, split="cv", fold=1, model_by_kind=methods, frequency_weight=prior
        )
        challenger = evaluate_masked_profiles(
            rows, candidates, split="cv", fold=1, model_by_kind=methods, frequency_weight=prior, tie_break_scores=ties
        )
        old = next(r for r in control["predictions"] if r["object"] == "HP:Z")
        new = next(r for r in challenger["predictions"] if r["object"] == "HP:Z")
        assert old["rank"] == new["frequency_rank"] == 3
        assert "tie_block_size" not in old
        assert new["rank"] == 2
        assert new["tie_block_size"] == 2
        neutral = evaluate_masked_profiles(
            rows,
            candidates,
            split="cv",
            fold=1,
            model_by_kind=methods,
            frequency_weight=prior,
            tie_break_scores={key: dict.fromkeys(candidates["phenotype"], 0.0) for key in ties},
        )
        assert neutral["metrics"] == control["metrics"]
        assert [r["rank"] for r in neutral["predictions"]] == [r["rank"] for r in control["predictions"]]
    with pytest.raises(ValueError, match="missing tie-break scores"):
        evaluate_masked_profiles(
            rows, candidates, split="cv", fold=1, model_by_kind={"phenotype": "frequency"}, tie_break_scores={}
        )
    with pytest.raises(ValueError, match="complete candidate universe"):
        evaluate_masked_profiles(
            rows,
            candidates,
            split="cv",
            fold=1,
            model_by_kind={"phenotype": "frequency"},
            tie_break_scores={key: {"HP:A": 0.0} for key in ties},
        )


def test_tie_break_rejects_incompatible_scoring_and_nonfinite_values() -> None:
    rows = [row("g1", "HP:A", 0), row("g2", "HP:B", 1)]
    candidates: dict[TargetKind, tuple[str, ...]] = {"phenotype": ("HP:A", "HP:B")}
    with pytest.raises(ValueError, match="frequency or cooccurrence"):
        evaluate_masked_profiles(rows, candidates, split="cv", fold=1, tie_break_scores={})
    with pytest.raises(ValueError, match="cannot combine"):
        evaluate_masked_profiles(
            rows,
            candidates,
            split="cv",
            fold=1,
            model_by_kind={"phenotype": "frequency"},
            tie_break_scores={},
            semantic_weight=0.1,
        )
    with pytest.raises(ValueError, match="scores must be finite"):
        evaluate_masked_profiles(
            rows,
            candidates,
            split="cv",
            fold=1,
            model_by_kind={"phenotype": "frequency"},
            tie_break_scores={("g2", "phenotype", "HP:B"): {"HP:A": 0.0, "HP:B": float("nan")}},
        )
