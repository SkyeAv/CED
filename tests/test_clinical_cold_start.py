from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ced.acquisition.base import sha256_file
from ced.model.clinical_cold_start import (
    COLD_METHODS,
    COLD_PRIORS,
    bucket_id,
    cold_episodes,
    episode_examples,
    select_cold_start,
)
from ced.model.clinical_nested import partition_id
from ced.model.clinical_nested_selection import Prediction
from ced.model.clinical_pair_ranker import PairRanker
from ced.model.clinical_profile import ClinicalStatement, qualifier_items, statement_in_group
from ced.model.clinical_query_graph import TargetedGraph

SALT = "test-cold-start"


def _rows() -> list[ClinicalStatement]:
    rows = []
    for i in range(12):
        group = f"CED:Family_{i}"
        rows.append(ClinicalStatement(group, "cv", group, "biolink:has_phenotype", f"HP:{i}", f"target-{i}", fold=0))
        rows.append(ClinicalStatement(group, "cv", group, "biolink:has_phenotype", "HP:context", f"other-{i}", fold=0))
        rows.append(
            ClinicalStatement(
                group,
                "cv",
                "CHEBI:drug",
                "biolink:applied_to_treat",
                f"HP:{i}",
                f"qualifier-{i}",
                qualifiers_json=json.dumps({"population_context_qualifier": group}),
                fold=0,
            )
        )
    return rows


def test_every_episode_excludes_group_bucket_and_object_endpoints_and_qualifiers() -> None:
    rows = _rows()
    candidates = tuple(sorted((*(f"HP:{i}" for i in range(12)), "HP:context")))
    episodes = cold_episodes(rows, candidates, salt=SALT)
    assert len(episodes) == 9
    assert {(episode.group_bucket, episode.object_bucket) for episode in episodes} == {
        (group, obj) for group in range(3) for obj in range(3)
    }
    assert any(not episode.targets for episode in episodes)
    assert sum(len(episode.targets) for episode in episodes) == 24
    for episode in episodes:
        assert all(target.group_id in episode.groups and target.object in episode.objects for target in episode.targets)
        for row in episode.references:
            assert not any(statement_in_group(row, group) for group in episode.groups)
            assert not set(episode.objects).intersection((row.subject, row.object))
            assert not set(episode.objects).intersection(value for _, value in qualifier_items(row))
    assert {bucket_id(group, salt=SALT) for group in {row.group_id for row in rows}} == {0, 1}
    assert bucket_id("HP:0", salt=SALT) == bucket_id("HP:0", salt=SALT)
    assert bucket_id("HP:0", salt="another", buckets=3) in range(3)


def test_episode_fit_has_no_exact_label_or_prior_and_preserves_filters() -> None:
    rows = _rows()
    candidates = tuple(sorted((*(f"HP:{i}" for i in range(12)), "HP:context")))
    episodes = cold_episodes(rows, candidates, salt=SALT)
    part = SimpleNamespace(
        reference=rows,
        candidates={"phenotype": candidates},
        pair_text={candidate: np.full(4, index + 1) for index, candidate in enumerate(candidates)},
        views={"expanded": TargetedGraph(candidates, (), {})},
        model={"denied_endpoints": []},
    )
    merged, scorers = episode_examples(part, episodes)
    assert not merged.prior.any()
    assert not merged.features[:, :, -2].any()
    assert np.any(merged.features)
    assert merged.allowed.shape == (24, 13)
    assert merged.allowed[np.arange(24), merged.target_index].all()
    assert merged.weights.sum() == pytest.approx(1)
    assert all(
        scorers[episode.group_bucket, episode.object_bucket]
        .training_examples(part.reference, targets=episode.targets)
        .targets
        == episode.targets
        for episode in episodes
    )
    assert len(scorers) == len(episodes)
    with pytest.raises(ValueError, match="three phenotype"):
        cold_episodes(rows[:3], candidates, salt=SALT)


def test_no_prior_and_exact_reference_flags_preserve_default_behavior() -> None:
    rows = _rows()[:6]
    candidates = ("HP:0", "HP:context", "HP:1")
    text: dict[str, np.ndarray] = {candidate: np.ones(4) for candidate in candidates}
    default = PairRanker(rows, "phenotype", candidates, text, None)
    cold = PairRanker(rows, "phenotype", candidates, text, None, exact_reference=False, training_prior=False)
    assert default.training_examples().prior.max() > 0
    assert cold.training_examples().prior.max() == 0
    assert default.training_examples().features[:, :, -2].max() > 0
    assert cold.training_examples().features[:, :, -2].max() == 0


def _pred(fold: int, group: str, rank: int, *, seen: bool, floor: int = 20) -> Prediction:
    return Prediction(fold, group, "phenotype", f"HP:{group}", rank, floor, seen)


def test_cold_policy_uses_unseen_hits_then_mrr_and_weighted_guard() -> None:
    baseline = (
        _pred(1, "small", 20, seen=False),
        _pred(1, "big", 1, seen=True, floor=1),
        _pred(2, "other", 20, seen=False),
    )
    sizes = {"small": 1, "big": 10, "other": 1}
    grid = {}
    for method in COLD_METHODS:
        for prior in COLD_PRIORS:
            grid[method, prior] = tuple(
                row.with_rank({0.0: 5, 0.25: 20, 1.0: 5}[prior]) if not row.seen else row for row in baseline
            )
    choices = select_cold_start(baseline, grid, sizes, outer=0, folds=(0, 1, 2), max_loss=0.02)
    assert choices.selected_method == "episodic"
    assert choices.selected_prior == 0.0
    for key, rows in grid.items():
        grid[key] = tuple(row.with_rank(1 if not row.seen else 20) for row in rows)
    poor_overall = select_cold_start(baseline, grid, sizes, outer=0, folds=(0, 1, 2), max_loss=0.02)
    assert poor_overall.selected_method == "frozen"
    tied = select_cold_start(
        baseline,
        dict.fromkeys(grid, baseline),
        sizes,
        outer=0,
        folds=(0, 1, 2),
        max_loss=0.02,
    )
    assert tied.selected_method == "frozen"
    with pytest.raises(ValueError, match="complete preregistered"):
        select_cold_start(baseline, {}, sizes, outer=0, folds=(0, 1, 2), max_loss=0.02)


def test_cold_policy_accepts_equal_hits_better_mrr() -> None:
    baseline = (_pred(1, "small", 20, seen=False),)
    grid = {
        (method, prior): tuple(row.with_rank(11) for row in baseline)
        for method in COLD_METHODS
        for prior in COLD_PRIORS
    }
    choices = select_cold_start(baseline, grid, {"small": 1}, outer=0, folds=(0, 1, 2), max_loss=0.02)
    assert choices.selected_method == "episodic"
    assert choices.selected_prior == 0.0


def test_inner_frozen_floor_verification_checks_source_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    runner = importlib.import_module("run_clinical_cold_start")
    source = tmp_path / "source"
    partition = source / "partitions" / "0-1.json"
    partition.parent.mkdir(parents=True)
    partition.write_text(json.dumps({"evaluations": {"1": {"frozen": {"predictions": [{"rank": 1}]}}}}))
    report = {"partition_sha256": {"0-1": sha256_file(partition)}}
    ranks = {"inner": {"0-1": {"evaluations": {"1": {"frozen": [{"rank": 1}]}}}}, "outer": {}}
    runner._check_frozen_floors(ranks, source, report)
    ranks["inner"]["0-1"]["evaluations"]["1"]["frozen"] = [{"rank": 2}]
    with pytest.raises(ValueError, match="frozen floor"):
        runner._check_frozen_floors(ranks, source, report)
    outer = source / "partitions" / "2.json"
    outer.write_text(json.dumps({"evaluations": {"2": {"frozen": {"predictions": [{"rank": 1}]}}}}))
    report["partition_sha256"]["2"] = sha256_file(outer)
    ranks["outer"]["2"] = {"evaluations": {"2": {"frozen": [{"rank": 3}]}}}
    with pytest.raises(ValueError, match="frozen floor"):
        runner._check_frozen_floors(ranks, source, report)


def test_cold_policy_does_not_trade_unseen_hits_for_mrr() -> None:
    baseline = (_pred(1, "small", 5, seen=False), _pred(1, "big", 20, seen=True))
    grid = {
        (method, prior): tuple(row.with_rank(20 if not row.seen else 1) for row in baseline)
        for method in COLD_METHODS
        for prior in COLD_PRIORS
    }
    choices = select_cold_start(baseline, grid, {"small": 1, "big": 1}, outer=0, folds=(0, 1, 2), max_loss=1.0)
    assert choices.selected_method == "frozen"


def test_inner_choice_uses_canonical_sorted_partition_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    runner = importlib.import_module("run_clinical_cold_start")
    inner = {}
    for first in range(3):
        for second in range(first + 1, 3):
            evaluations = {}
            for fold in (first, second):
                raw = {
                    "fold": fold,
                    "group_id": "small",
                    "kind": "phenotype",
                    "object": "HP:small",
                    "rank": 20,
                    "frequency_rank": 20,
                    "seen_in_reference": False,
                }
                evaluations[str(fold)] = {
                    "frozen": [raw],
                    **{f"{method}_prior{prior:g}": [raw] for method in COLD_METHODS for prior in COLD_PRIORS},
                }
            inner[partition_id((first, second))] = {"evaluations": evaluations}
    choices = runner._choices(
        inner,
        {"outer_folds": [0, 1, 2], "group_sizes": {"small": 1}, "settings": {"max_weighted_hits_loss": 0.02}},
    )
    assert set(choices) == {"0", "1", "2"}
    assert all(choice.selected_method == "frozen" for choice in choices.values())


def test_cold_policy_reports_best_unguarded_method_separately() -> None:
    baseline = (
        _pred(1, "small", 20, seen=False),
        _pred(1, "big", 1, seen=True, floor=1),
    )
    grid = {}
    for method in COLD_METHODS:
        for prior in COLD_PRIORS:
            grid[method, prior] = tuple(
                row.with_rank(1 if method == "episodic" and not row.seen else 20 if method == "episodic" else row.rank)
                for row in baseline
            )
    choices = select_cold_start(baseline, grid, {"small": 1, "big": 10}, outer=0, folds=(0, 1, 2), max_loss=0.02)
    assert choices.by_method["episodic"] == 0.0
    assert "episodic" not in choices.qualifying
    assert choices.selected_method == "frozen"
