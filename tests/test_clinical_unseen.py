from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
import pytest

from ced.model.clinical_nested_selection import Prediction
from ced.model.clinical_pair_ranker import PairRanker
from ced.model.clinical_profile import ClinicalStatement, build_targets
from ced.model.clinical_query_graph import EventNormalizer, TargetedGraph
from ced.model.clinical_query_model import build_graph_input, build_query_batch
from ced.model.clinical_unseen import allele_notation, profile_donors, rank_comparison


def _row(group: int, obj: str, *, predicate: str = "biolink:has_phenotype") -> ClinicalStatement:
    subject = f"CED:Family_{group}"
    return ClinicalStatement(subject, "cv", subject, predicate, obj, f"{group}-{obj}-{predicate}", fold=0)


def test_profile_shuffle_is_a_fold_local_group_derangement() -> None:
    rows = [_row(1, "HP:A"), _row(1, "HP:B"), _row(2, "HP:B"), _row(3, "HP:C")]
    donors = profile_donors(rows, seed=17)
    assert donors == profile_donors(rows[::-1], seed=17)
    assert donors.keys() == set(donors.values()) == {row.group_id for row in rows}
    assert all(group != donor for group, donor in donors.items())
    with pytest.raises(ValueError, match="single CV fold"):
        profile_donors([*rows, replace(_row(4, "HP:A"), fold=1)], seed=17)
    with pytest.raises(ValueError, match="single CV fold"):
        profile_donors([*rows, replace(_row(4, "HP:A"), split="test")], seed=17)
    with pytest.raises(ValueError, match="two groups"):
        profile_donors(rows[:2], seed=17)


def test_shuffled_features_use_donor_and_remask_recipient_but_keep_filters() -> None:
    recipient = [_row(1, "HP:A"), _row(1, "HP:B")]
    donor = [
        _row(2, "HP:A"),
        _row(2, "HP:C"),
        replace(
            _row(2, "HP:D", predicate="biolink:associated_with"),
            qualifiers_json='{"anatomical_context_qualifier":"HP:A"}',
        ),
    ]
    rows = recipient + donor
    mapping = profile_donors(rows, seed=17)
    candidates: tuple[str, ...] = ("HP:A", "HP:B", "HP:C", "HP:D")
    text: dict[str, np.ndarray] = dict(zip(candidates, np.eye(4), strict=True))
    pair = PairRanker([], "phenotype", candidates, text, None)
    original = pair.examples(rows)
    shuffled = pair.examples(rows, context_groups=mapping)
    index = shuffled.targets.index(build_targets(recipient)[0])
    np.testing.assert_array_equal(shuffled.features[index, :, 0], [0.0, 0.0, 1.0, 0.0])
    np.testing.assert_array_equal(shuffled.allowed, original.allowed)
    np.testing.assert_array_equal(shuffled.target_index, original.target_index)
    assert shuffled.targets == original.targets

    graph = build_graph_input(TargetedGraph(candidates, (), {}), text, {}, candidates, ())
    targets = build_targets(rows)
    normalizer = EventNormalizer.fit(())
    query = build_query_batch(rows, targets, candidates, graph, normalizer)
    counterfactual = build_query_batch(rows, targets, candidates, graph, normalizer, context_groups=mapping)
    assert counterfactual.valid[index].sum().item() == 1
    assert graph.node_index["HP:C"] in counterfactual.endpoints[index, 0].tolist()
    assert counterfactual.allowed.equal(query.allowed)
    assert counterfactual.target_index.equal(query.target_index)
    assert counterfactual.targets == query.targets
    assert counterfactual.groups == query.groups
    with pytest.raises(ValueError, match="crosses the target split or fold"):
        build_query_batch(
            [*rows, replace(donor[0], fold=1)], targets, candidates, graph, normalizer, context_groups=mapping
        )


@pytest.mark.parametrize("label", ["p.Arg218His", "R218C", "c.653G>A", "653G\u2192A", "c.52_60dup", "p.(Leu4del)"])
def test_allele_notation_detects_descriptors_without_interpreting_them(label: str) -> None:
    assert allele_notation([label])
    assert not allele_notation(["unknown variant", "Exon 4", None])


def test_prior_diagnostic_never_ablates_untouched_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    helper = importlib.import_module("clinical_unseen_run")
    seen: list[dict[str, object]] = []

    @dataclass(frozen=True)
    class Part:
        model: dict[str, Any]

    def evaluate(part: Part, fold: int, scores: object, *, neural_kinds: Any = ()) -> dict[str, object]:
        assert fold == 0
        assert scores == {"unused": {}}
        assert set(neural_kinds) == {"phenotype", "mutation"}
        model = part.model
        seen.append(model)
        return {"predictions": [{"kind": kind} for kind in ("phenotype", "mutation", "treatment", "location")]}

    monkeypatch.setattr(helper, "evaluate_scores", evaluate)
    part = cast(Any, Part(model={"frequency_weight": 1.0}))
    rows = helper.rank_scores(part, 0, {"unused": {}}, prior=0)
    assert seen == [{"frequency_weight": 0.0}]
    assert rows == [{"kind": "phenotype"}, {"kind": "mutation"}]


def test_comparisons_name_the_actual_right_hand_comparator() -> None:
    base = Prediction(0, "g", "phenotype", "HP:X", 20, 20, False)
    improved = base.with_rank(5)
    result = rank_comparison(
        {"frozen": (base,), "new": (improved,)},
        {"g": 1},
        [("new", "frozen")],
        baseline="frozen",
        iterations=20,
        seed=1,
        confidence=0.95,
    )
    metrics = result["phenotype"]["contrasts"]["new_vs_frozen"]["unseen"]["metrics"]["hits@10"]
    assert metrics["above_right"] is True
    assert metrics["below_right"] is False
    assert "above_frequency" not in metrics
    assert metrics["difference"] == 1.0
