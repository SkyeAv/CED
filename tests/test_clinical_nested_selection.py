from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from ced.model.clinical_nested_selection import (
    BASELINE,
    OPTIONS,
    NestedChoices,
    Prediction,
    Selection,
    compare_nested,
    matched_control,
    select_nested,
)


def pred(fold: int, group: str, target: str, rank: int, *, seen: bool, floor: int = 20) -> Prediction:
    return Prediction(fold, group, "phenotype", target, rank, floor, seen)


BASE = (
    pred(1, "small", "u", 20, seen=False),
    pred(1, "small", "v", 20, seen=False),
    pred(1, "big", "b", 1, seen=True, floor=1),
    pred(2, "other", "o", 20, seen=False),
)
WEIGHTS = (0.25, 1.0)
SIZES = {"small": 1, "big": 10, "other": 1}


def change(ranks: tuple[int, ...], base: tuple[Prediction, ...] = BASE) -> tuple[Prediction, ...]:
    return tuple(row.with_rank(rank) for row, rank in zip(base, ranks, strict=True))


def test_nested_selector_checks_family_weights_and_owned_inner_folds() -> None:
    records = {
        (option, weight): (change((5, 5, 20, 5)) if weight == 1.0 else change((7, 20, 1, 20)))
        for option in OPTIONS
        for weight in WEIGHTS
    }
    choices = select_nested(BASE, records, SIZES, outer=0, folds=(0, 1, 2), weights=WEIGHTS, max_loss=0.02)
    assert choices.selected == Selection("pair", 0.25)
    assert choices.by_option == dict.fromkeys(OPTIONS, 0.25)
    assert choices.qualifying == dict.fromkeys(OPTIONS, 0.25)
    assert matched_control(choices.selected.method) == "pair_no_path"
    assert matched_control(BASELINE) == BASELINE
    assert matched_control("combined") == "combined_control"
    assert choices.inner_folds == (1, 2)
    with pytest.raises(ValueError, match="exclude outer"):
        select_nested(BASE, records, SIZES, outer=1, folds=(0, 1, 2), weights=WEIGHTS, max_loss=0.02)
    broken = records | {("pair", 1.0): BASE[:-1]}
    with pytest.raises(ValueError, match="aligned"):
        select_nested(BASE, broken, SIZES, outer=0, folds=(0, 1, 2), weights=WEIGHTS, max_loss=0.02)
    wrong = records | {("pair", 1.0): change((5, 5, 1, 5), (*BASE[:-1], pred(2, "other", "o", 20, seen=True)))}
    with pytest.raises(ValueError, match="aligned"):
        select_nested(BASE, wrong, SIZES, outer=0, folds=(0, 1, 2), weights=WEIGHTS, max_loss=0.02)


def test_descriptive_arm_can_fall_back_without_being_selected() -> None:
    different = {key: change((5, 5, 20, 5)) for key in ((o, w) for o in OPTIONS for w in WEIGHTS)}
    choices = select_nested(BASE, different, SIZES, outer=0, folds=(0, 1, 2), weights=WEIGHTS, max_loss=0.02)
    assert choices.selected == Selection(BASELINE, 0.0)
    assert choices.by_option == dict.fromkeys(OPTIONS, 0.25)
    assert choices.qualifying == dict.fromkeys(OPTIONS)
    equal = dict.fromkeys(different, BASE)
    tie = select_nested(BASE, equal, SIZES, outer=0, folds=(0, 1, 2), weights=WEIGHTS, max_loss=0.02)
    assert tie.selected.method == BASELINE
    assert NestedChoices.unchanged((1, 2), WEIGHTS).selected == Selection(BASELINE, 0.0)
    empty = select_nested(
        (), dict.fromkeys(different, ()), {}, outer=0, folds=(0, 1, 2), weights=WEIGHTS, max_loss=0.02
    )
    assert empty.selected.method == BASELINE


def test_held_out_comparison_requires_both_controls_and_enough_groups() -> None:
    frozen = tuple(pred(i % 5, f"g{i}", "q", 20, seen=False) for i in range(9))
    improved = change((2,) * len(frozen), frozen)
    weights = {row.group_id: 1 for row in frozen}
    methods = {"frozen": frozen, "selected": improved, "selected_control": frozen, "selected_no_treatment": frozen}
    report = compare_nested(methods, weights, iterations=100, seed=99, alpha=0.05, min_groups=8, max_loss=0.02)
    assert report["phenotype"]["adopted"] is True
    assert report["phenotype"]["comparisons"]["selected_vs_frozen/unseen"]["confidence"] == pytest.approx(0.9875)
    assert report["phenotype"]["methods"]["selected"]["unseen"]["family_size_weighted"]["hits@10"] == 1
    assert report["mutation"]["adopted"] is False
    same = compare_nested(
        methods | {"selected_control": improved},
        weights,
        iterations=100,
        seed=99,
        alpha=0.05,
        min_groups=8,
        max_loss=0.02,
    )
    assert same["phenotype"]["adopted"] is False
    small = compare_nested(methods, weights, iterations=100, seed=99, alpha=0.05, min_groups=10, max_loss=0.02)
    assert small["phenotype"]["adopted"] is False


def test_runner_rejects_inner_outer_fit_contamination_before_using_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    runner = importlib.import_module("clinical_nested_partition")
    with pytest.raises(ValueError, match="held-out partition"):
        runner.check_evaluation_folds((1, 3), (1, 4))
    runner.check_evaluation_folds((1, 3), (1, 3))
    key = ("g", "phenotype", "HP:A")
    scores = runner.average_scores(({key: {"HP:A": 2.0, "HP:B": 4.0}}, {key: {"HP:A": 0.0, "HP:B": 8.0}}))
    assert scores == {key: {"HP:A": 1.0, "HP:B": 6.0}}
    with pytest.raises(ValueError, match="candidate"):
        runner.average_scores(({key: {"HP:A": 2.0}}, {key: {"HP:B": 0.0}}))
