from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
import pytest

from ced.model.clinical_pair_ranker import PairExamples, PairRanker, fit_pairs
from ced.model.clinical_profile import ClinicalStatement, TargetKind
from ced.model.clinical_query_graph import TargetedGraph

IDS = ("HP:A", "HP:B", "HP:C", "HP:D")


def row(
    group: int, obj: str, *, rel: str = "biolink:has_phenotype", split: str = "cv", fold: int = 0
) -> ClinicalStatement:
    entity = f"CED:Family_{group}"
    if rel == "biolink:applied_to_treat":
        return ClinicalStatement(entity, split, obj, rel, "MONDO:CED", f"{group}-{obj}", fold=fold)
    return ClinicalStatement(entity, split, entity, rel, obj, f"{group}-{obj}", fold=fold)


def design(kind: TargetKind = "phenotype", *, paths: bool = True) -> PairRanker:
    graph = TargetedGraph(
        IDS,
        (
            ("HP:A", "biolink:subclass_of", "HP:MID", "amalgam"),
            ("HP:MID", "AMALGAM:disease-feature", "HP:B", "amalgam"),
            ("HP:Q", "AMALGAM:disease-feature", "HP:A", "amalgam"),
        ),
        {},
    )
    vectors = {
        "HP:A": np.array([1.0, 0.0]),
        "HP:B": np.array([0.9, 0.1]),
        "HP:C": np.array([0.0, 1.0]),
        "HP:D": np.array([-1.0, 0.0]),
        "HP:Q": np.array([0.5, 0.5]),
        "CHEBI:T": np.array([0.0, 1.0]),
        "CED:M": np.array([0.7, 0.7]),
    }
    context = [row(1, "CED:M", rel="ced:has_mutation"), row(2, "CED:M", rel="ced:has_mutation")]
    refs = [row(1, "HP:A"), row(1, "HP:B"), row(2, "HP:C"), *context]
    return PairRanker(refs, kind, IDS, vectors, graph if paths else None, denied_endpoints=("MONDO:CED",))


def example(
    queries: Sequence[ClinicalStatement], *, paths: bool = True, without_treatment: bool = False
) -> PairExamples:
    return design(paths=paths).examples(queries, without_treatment=without_treatment)


def features(batch: PairExamples, target: str, *, group: str = "CED:Family_3") -> Mapping[str, np.ndarray]:
    index = next(i for i, t in enumerate(batch.targets) if t.object == target and t.group_id == group)
    return dict(zip(batch.feature_names, batch.features[index].T, strict=True))


def test_pair_query_masks_duplicates_alternates_and_qualifiers() -> None:
    query = [
        row(3, "HP:A"),
        row(3, "HP:B"),
        row(3, "HP:Q", rel="biolink:associated_with"),
        row(3, "CHEBI:T", rel="biolink:applied_to_treat"),
    ]
    target_leaks = [
        replace(query[0], statement_id="duplicate"),
        row(3, "HP:A", rel="biolink:associated_with"),
        replace(
            row(3, "HP:C"),
            predicate="biolink:associated_with",
            qualifiers_json=json.dumps({"qualifier": {"x": ["HP:A"]}}),
        ),
    ]
    pristine, guarded = example(query), example([*query, *target_leaks])
    baseline = features(pristine, "HP:A")
    comparable = features(guarded, "HP:A")
    for name in baseline:
        np.testing.assert_array_equal(baseline[name], comparable[name])
    assert pristine.allowed[0].tolist() == [True, False, True, True]
    assert baseline["present_path_bridge"][0] > 0
    assert baseline["other_path_in"][0] > 0
    assert not baseline["other_path_out"].any()
    assert baseline["applied_text_max"][2] > 0
    without = features(example(query, without_treatment=True), "HP:A")
    assert not without["applied_text_max"].any()
    np.testing.assert_array_equal(without["present_path_bridge"], baseline["present_path_bridge"])
    ablation = features(pristine.without_paths(), "HP:A")
    np.testing.assert_array_equal(pristine.without_paths().features, example(query, paths=False).features)
    assert not any(values.any() for key, values in ablation.items() if "path_" in key)
    for key, values in baseline.items():
        if "path_" not in key:
            np.testing.assert_array_equal(ablation[key], values)


def test_fold_reference_training_excludes_own_group_from_every_reference_signal() -> None:
    ranker = design()
    train = ranker.training_examples()
    a = features(train, "HP:A", group="CED:Family_1")
    row_index = next(i for i, t in enumerate(train.targets) if t.object == "HP:A")
    assert train.prior[row_index].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert a["ref_exact"][0] == a["ref_exact"][1] == 0.0
    assert a["ref_exact"][2] > 0.0
    with pytest.raises(ValueError, match="overlap"):
        ranker.examples([row(1, "HP:A")])
    with pytest.raises(ValueError, match="non-test"):
        ranker.examples([row(9, "HP:A", split="test")])
    with pytest.raises(ValueError, match="candidate"):
        ranker.examples([row(9, "HP:NOT_IN_POOL")])


def test_listwise_fit_is_finite_reproducible_and_ranks_complete_pool() -> None:
    ranker = design()
    train = ranker.training_examples()
    assert train.weights.tolist() == pytest.approx([0.25, 0.25, 0.50])
    left, right = fit_pairs(train), fit_pairs(train)
    np.testing.assert_array_equal(left.coefficients, right.coefficients)
    assert np.isfinite(left.loss)
    query = ranker.examples([row(3, "HP:A"), row(3, "HP:B"), row(3, "CED:M", rel="ced:has_mutation")])
    scores = left.score(query)
    assert set(scores) == {("CED:Family_3", "phenotype", "HP:A"), ("CED:Family_3", "phenotype", "HP:B")}
    assert all(set(values) == set(IDS) and np.isfinite(list(values.values())).all() for values in scores.values())
    assert left.score(ranker.examples([])) == {}
    with pytest.raises(ValueError, match="positive"):
        fit_pairs(train, regularization=0)
    with pytest.raises(ValueError, match="nonempty"):
        fit_pairs(ranker.examples([]))
    with pytest.raises(ValueError, match="target must be allowed"):
        fit_pairs(replace(train, allowed=np.zeros_like(train.allowed)))
    with pytest.raises(ValueError, match="finite features"):
        fit_pairs(replace(train, features=np.full_like(train.features, np.nan)))


def test_shared_features_do_not_need_candidate_id_parameters() -> None:
    rows = [row(1, "HP:A"), row(1, "HP:B"), row(2, "HP:C")]
    batch = PairRanker(rows, "phenotype", IDS, {}, None).training_examples()
    assert len(batch.targets) == 3
    with pytest.raises(ValueError, match="nonempty, unique"):
        PairRanker(rows, "phenotype", ("HP:A", "HP:A"), {}, None)
    with pytest.raises(ValueError, match="finite"):
        PairRanker(rows, "phenotype", IDS, {"HP:A": np.array([np.nan])}, None)
    with pytest.raises(ValueError, match="consistent group split and fold"):
        PairRanker([*rows, row(1, "HP:D", fold=1)], "phenotype", IDS, {}, None)
    with pytest.raises(ValueError, match="supports phenotype and mutation only"):
        PairRanker(rows, "treatment", IDS, {}, None)


def test_unseen_mutation_borrows_reference_context_through_text_not_identity() -> None:
    def mutation(group: int, obj: str) -> ClinicalStatement:
        return row(group, obj, rel="ced:has_mutation")

    ids: tuple[str, ...] = ("CED:SEEN1", "CED:SEEN2", "CED:UNSEEN")
    refs = [mutation(1, ids[0]), row(1, "HP:REF"), mutation(2, ids[1]), row(2, "HP:OTHER")]
    vectors: dict[str, np.ndarray] = {
        ids[0]: np.array([1.0, 0.0]),
        ids[1]: np.array([0.0, 1.0]),
        ids[2]: np.array([0.9, 0.1]),
    }
    ranker = PairRanker(refs, "mutation", ids, vectors, None)
    batch = ranker.examples([mutation(3, ids[2]), row(3, "HP:REF")])
    scores = features(batch, ids[2])
    assert scores["ref_exact"].tolist() == [1.0, 0.0, 0.0]
    assert scores["ref_text"][2] > 0.9
    assert batch.prior[0, 2] == 0
    assert not any(values.any() for key, values in scores.items() if "path_" in key)


def test_absence_and_treatment_predicates_stay_distinct() -> None:
    query = [
        row(3, "HP:A"),
        replace(row(3, "HP:Q"), attributes_json='{"effect_size":0}'),
        row(3, "CHEBI:T", rel="biolink:applied_to_treat"),
        row(3, "CED:M", rel="biolink:treats"),
    ]
    full = features(example(query), "HP:A")
    assert full["absent_text_max"].any()
    assert not full["present_text_max"].any()
    assert not np.array_equal(full["treats_text_max"], full["applied_text_max"])
    clean = features(example(query, without_treatment=True), "HP:A")
    assert not any(value.any() for name, value in clean.items() if name.startswith(("applied_", "treats_")))
    np.testing.assert_array_equal(full["absent_text_max"], clean["absent_text_max"])
