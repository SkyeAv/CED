from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from safetensors.numpy import save_file

from ced.model.clinical_profile import (
    ClinicalStatement,
    CooccurrenceRanker,
    KernelProfileRanker,
    NearestProfileRanker,
    ProfileTarget,
    build_semantic_graph,
    build_targets,
    candidate_objects,
    evaluate_masked_profiles,
    load_semantic_vectors,
    profile_features,
    semantic_profile_scores,
)


def row(
    group: str,
    split: str,
    predicate: str,
    object_id: str,
    identifier: str,
    *,
    effect_size: float | None = None,
) -> ClinicalStatement:
    attributes = {} if effect_size is None else {"effect_size": effect_size, "effect_type": "odds_ratio"}
    return ClinicalStatement(group, split, group, predicate, object_id, identifier, json.dumps(attributes))


def fixture() -> list[ClinicalStatement]:
    rows: list[ClinicalStatement] = []
    for number, phenotype, variant, drug in ((1, "HP:A", "VAR:1", "DRUG:1"), (2, "HP:B", "VAR:2", "DRUG:2")):
        group = f"CED:Family_{number}"
        rows.extend(
            [
                row(group, "train", "biolink:has_phenotype", phenotype, f"train-phenotype-{number}"),
                row(group, "train", "biolink:has_phenotype", "HP:Shared", f"train-shared-{number}"),
                row(group, "train", "ced:has_mutation", variant, f"train-variant-{number}"),
                row(group, "train", "biolink:applied_to_treat", drug, f"train-drug-{number}"),
            ]
        )
    rows.extend(
        [
            row("CED:Family_3", "validation", "biolink:has_phenotype", "HP:A", "validation-phenotype"),
            row("CED:Family_3", "validation", "biolink:has_phenotype", "HP:Shared", "validation-shared"),
            row("CED:Family_3", "validation", "ced:has_mutation", "VAR:1", "validation-variant"),
            row("CED:Family_3", "validation", "biolink:applied_to_treat", "DRUG:1", "validation-drug"),
        ]
    )
    return rows


def test_masked_profile_recovers_phenotype_and_mutation_from_remaining_group_context() -> None:
    rows = fixture()
    result = evaluate_masked_profiles(rows, candidate_objects(rows), split="validation")
    assert result["protocol"] == "masked_profile"
    assert result["metrics"]["phenotype"]["hits@1"] == 1.0
    assert result["metrics"]["mutation"]["hits@1"] == 1.0
    assert {prediction["kind"] for prediction in result["predictions"]} == {"phenotype", "mutation"}
    assert all(prediction["profile_features"] > 0 for prediction in result["predictions"])


def test_duplicate_rows_cannot_change_targets_features_or_ranks() -> None:
    rows = fixture()
    original = evaluate_masked_profiles(rows, candidate_objects(rows), split="validation")
    duplicated = [
        ClinicalStatement(**{**statement.__dict__, "statement_id": f"{statement.statement_id}-{copy}"})
        for statement in rows
        for copy in range(10)
    ]
    repeated = evaluate_masked_profiles(duplicated, candidate_objects(duplicated), split="validation")
    assert repeated["metrics"] == original["metrics"]
    assert repeated["predictions"] == original["predictions"]
    assert len(build_targets(duplicated)) == len(build_targets(rows))


def test_observed_zero_is_absence_not_positive_supervision() -> None:
    rows = fixture()
    zero = row("CED:Family_3", "validation", "biolink:has_phenotype", "HP:Absent", "zero", effect_size=0)
    targets = build_targets([*rows, zero])
    assert all(target.object != "HP:Absent" for target in targets)
    target = next(target for target in targets if target.group_id == "CED:Family_3" and target.object == "HP:A")
    features = profile_features([*rows, zero], target.group_id, target)
    assert "absent|out|biolink:has_phenotype|HP:Absent" in features
    assert "out|biolink:has_phenotype|HP:Absent" not in features


def test_mask_removes_all_duplicates_and_alternate_mutation_predicates() -> None:
    group = "CED:Family_3"
    target = ProfileTarget(group, "validation", "mutation", "VAR:1", ("ced:has_mutation",))
    rows = [
        row(group, "validation", "ced:has_mutation", "VAR:1", "one"),
        row(group, "validation", "biolink:has_sequence_variant", "VAR:1", "two"),
        row(group, "validation", "biolink:related_to", "VAR:1", "alternate-predicate"),
        ClinicalStatement(group, "validation", "VAR:1", "biolink:related_to", group, "subject-arm", "{}"),
        row(group, "validation", "ced:has_mutation", "VAR:2", "three"),
    ]
    features = profile_features(rows, group, target)
    assert not any("VAR:1" in feature for feature in features)
    assert "out|ced:has_mutation|VAR:2" in features


def test_validation_associations_cannot_change_train_reference_scores() -> None:
    rows = fixture()
    train = [statement for statement in rows if statement.split == "train"]
    target = next(
        target for target in build_targets(rows) if target.split == "validation" and target.kind == "phenotype"
    )
    features = profile_features(rows, target.group_id, target)
    train_only = NearestProfileRanker().fit(train).scores("phenotype", features)
    with_validation = NearestProfileRanker().fit(rows).scores("phenotype", features)
    assert with_validation == train_only


def test_known_positives_are_filtered_but_target_and_unseen_candidates_remain() -> None:
    rows = fixture()
    target = next(
        target for target in build_targets(rows) if target.split == "validation" and target.kind == "phenotype"
    )
    features = profile_features(rows, target.group_id, target)
    candidates = (*candidate_objects(rows)["phenotype"], "HP:Unseen")
    rank, ordered = NearestProfileRanker().fit(rows).rank(target, features, candidates, frozenset({"HP:Shared"}))
    assert rank >= 1
    assert "HP:Shared" not in ordered
    assert "HP:Unseen" in ordered
    assert target.object in ordered


def test_empty_profile_and_candidate_pool_smaller_than_ten_are_explicit() -> None:
    rows = [
        row("CED:Family_1", "train", "biolink:has_phenotype", "HP:A", "train"),
        row("CED:Family_2", "validation", "biolink:has_phenotype", "HP:A", "validation"),
    ]
    result = evaluate_masked_profiles(rows, {"phenotype": ("HP:A",), "mutation": ()}, split="validation")
    assert result["predictions"][0]["profile_features"] == 0
    assert result["metrics"]["phenotype"]["hits@10"] == 1.0
    assert result["metrics"]["phenotype"]["support"] == 1
    assert result["metrics"]["phenotype"]["candidates"] == 1
    assert result["metrics"]["phenotype"]["effective_hits_k"] == 1


def test_semantic_profile_generalizes_to_unseen_target_without_self_anchor() -> None:
    rows = [
        row("CED:Family_1", "train", "biolink:has_phenotype", "HP:A", "train"),
        row("CED:Family_2", "validation", "biolink:has_phenotype", "HP:Shared", "known"),
        row("CED:Family_2", "validation", "biolink:has_phenotype", "HP:Unseen", "masked"),
    ]
    candidates = candidate_objects(rows)
    vectors = {
        "HP:A": np.array([0.0, 1.0]),
        "HP:Shared": np.array([1.0, 0.0]),
        "HP:Unseen": np.array([0.9, 0.1]),
    }
    semantic = semantic_profile_scores(rows, candidates, vectors, split="validation")
    unseen = semantic["CED:Family_2", "phenotype", "HP:Unseen"]
    assert unseen["HP:Unseen"] > 0.99
    assert unseen["HP:A"] == 0.0
    # When Shared is masked, its score comes from Unseen rather than a forbidden self-anchor.
    shared = semantic["CED:Family_2", "phenotype", "HP:Shared"]
    assert 0.99 < shared["HP:Shared"] < 1.0
    result = evaluate_masked_profiles(
        rows,
        candidates,
        split="validation",
        semantic_weight=1.0,
        semantic_scores=semantic,
    )
    assert result["metrics"]["phenotype"]["hits@1"] == 1.0


def test_label_propagation_recovers_an_unseen_target_from_static_candidate_similarity() -> None:
    rows = [
        row("CED:Family_1", "train", "biolink:has_phenotype", "HP:A", "train-a"),
        row("CED:Family_1", "train", "biolink:applied_to_treat", "DRUG:1", "train-drug-a"),
        row("CED:Family_2", "train", "biolink:has_phenotype", "HP:B", "train-b"),
        row("CED:Family_2", "train", "biolink:applied_to_treat", "DRUG:2", "train-drug-b"),
        row("CED:Family_3", "validation", "biolink:has_phenotype", "HP:A", "known-a"),
        row("CED:Family_3", "validation", "biolink:has_phenotype", "HP:Unseen", "masked-unseen"),
        row("CED:Family_3", "validation", "biolink:applied_to_treat", "DRUG:1", "validation-drug"),
    ]
    candidates = candidate_objects(rows)
    vectors = {
        "HP:A": np.array([1.0, 0.0]),
        "HP:B": np.array([0.0, 1.0]),
        "HP:Unseen": np.array([0.9, 0.1]),
    }
    graph = build_semantic_graph(candidates, vectors)
    baseline = evaluate_masked_profiles(rows, candidates, split="validation")
    propagated = evaluate_masked_profiles(
        rows,
        candidates,
        split="validation",
        semantic_graph=graph,
        propagation_weight=1.0,
    )
    assert baseline["metrics"]["phenotype"]["hits@1"] == 0.5
    assert propagated["metrics"]["phenotype"]["hits@1"] == 1.0
    prediction = next(value for value in propagated["predictions"] if value["object"] == "HP:Unseen")
    assert prediction["rank"] == 1
    with pytest.raises(ValueError, match="missing 1 candidate vectors"):
        build_semantic_graph(candidates, {key: value for key, value in vectors.items() if key != "HP:B"})
    with pytest.raises(ValueError, match="propagation_weight must be between"):
        evaluate_masked_profiles(
            rows,
            candidates,
            split="validation",
            semantic_graph=graph,
            propagation_weight=1.1,
        )


def test_frequency_can_be_selected_independently_for_each_kind() -> None:
    rows = fixture()
    result = evaluate_masked_profiles(
        rows,
        candidate_objects(rows),
        split="validation",
        semantic_weight=1.0,
        propagation_weight=0.5,
        model_by_kind={"phenotype": "frequency", "mutation": "frequency"},
    )
    for metrics in result["metrics"].values():
        assert metrics["hits@10"] == metrics["frequency_baseline"]["hits@10"]
        assert metrics["mrr"] == metrics["frequency_baseline"]["mrr"]
    assert all(
        weights == {"frequency_weight": 0.0, "semantic_weight": 0.0, "propagation_weight": 0.0}
        for weights in result["effective_weight_by_kind"].values()
    )


def test_semantic_loader_averages_node_names_and_excludes_class_rows(tmp_path: Path) -> None:
    pq.write_table(pa.table({"id": ["HP:A", "HP:B"], "idx": [0, 1]}), tmp_path / "entities.parquet")
    text = tmp_path / "text"
    (text / "parts").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "owner_index": [0, 0, 0, 1],
                "row": [0, 1, 2, 3],
                "role": ["node_name", "node_name", "node_class", "node_name"],
            }
        ),
        text / "index.parquet",
    )
    save_file(
        {"value": np.array([[1.0, 2.0], [2.0, 3.0], [100.0, 100.0], [4.0, 5.0]], dtype=np.float32)},
        str(text / "parts/part.safetensors"),
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "features": {
                    "dense": {
                        "index": {"path": "text/index.parquet"},
                        "parts": [
                            {
                                "row_start": 0,
                                "shape": [4, 2],
                                "path": "text/parts/part.safetensors",
                                "column": "value",
                            }
                        ],
                    }
                }
            }
        )
    )
    vectors = load_semantic_vectors(tmp_path, {"HP:A", "HP:B"})
    np.testing.assert_array_equal(vectors["HP:A"], np.array([1.5, 2.5], dtype=np.float32))
    np.testing.assert_array_equal(vectors["HP:B"], np.array([4.0, 5.0], dtype=np.float32))
    document = json.loads((tmp_path / "manifest.json").read_text())
    part = document["features"]["dense"]["parts"][0]
    document["features"]["dense"]["parts"] = [
        {**part, "row_start": 2, "shape": [2, 2]},
        {**part, "row_start": 0, "shape": [2, 2]},
    ]
    (tmp_path / "manifest.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="strictly increasing row_start"):
        load_semantic_vectors(tmp_path, {"HP:A"})


def test_kernel_profile_learns_from_masked_train_profiles() -> None:
    rows = [
        row("CED:Family_1", "train", "biolink:has_phenotype", "HP:A", "a1"),
        row("CED:Family_1", "train", "biolink:applied_to_treat", "DRUG:1", "d1"),
        row("CED:Family_2", "train", "biolink:has_phenotype", "HP:B", "b2"),
        row("CED:Family_2", "train", "biolink:applied_to_treat", "DRUG:2", "d2"),
        row("CED:Family_3", "validation", "biolink:has_phenotype", "HP:A", "a3"),
        row("CED:Family_3", "validation", "biolink:applied_to_treat", "DRUG:1", "d3"),
    ]
    result = evaluate_masked_profiles(
        rows,
        candidate_objects(rows),
        split="validation",
        regularization=0.1,
        model_by_kind={"phenotype": "kernel"},
    )
    assert result["metrics"]["phenotype"]["hits@1"] == 1.0
    with pytest.raises(ValueError, match="regularization must be positive"):
        KernelProfileRanker(regularization=0)


def test_cooccurrence_uses_train_groups_and_is_duplicate_invariant() -> None:
    rows = [
        row("CED:Family_1", "train", "biolink:has_phenotype", "HP:A", "a1"),
        row("CED:Family_1", "train", "biolink:has_phenotype", "HP:B", "b1"),
        row("CED:Family_2", "train", "biolink:has_phenotype", "HP:A", "a2"),
        row("CED:Family_2", "train", "biolink:has_phenotype", "HP:C", "c2"),
        row("CED:Family_3", "train", "biolink:has_phenotype", "HP:A", "a3"),
        row("CED:Family_3", "train", "biolink:has_phenotype", "HP:B", "b3"),
        row("CED:Family_4", "train", "biolink:has_phenotype", "HP:C", "c4"),
        row("CED:Family_5", "validation", "biolink:has_phenotype", "HP:A", "a5"),
        row("CED:Family_5", "validation", "biolink:has_phenotype", "HP:B", "b5"),
    ]
    target = next(target for target in build_targets(rows) if target.split == "validation" and target.object == "HP:B")
    scores = CooccurrenceRanker().fit(rows).scores(target, frozenset({"HP:A"}))
    assert scores["HP:B"] > scores["HP:C"]
    duplicated = [
        ClinicalStatement(**{**statement.__dict__, "statement_id": f"{statement.statement_id}-{copy}"})
        for statement in rows
        for copy in range(10)
    ]
    assert CooccurrenceRanker().fit(duplicated).scores(target, frozenset({"HP:A"})) == scores
    result = evaluate_masked_profiles(
        rows,
        candidate_objects(rows),
        split="validation",
        model_by_kind={"phenotype": "cooccurrence"},
    )
    assert result["metrics"]["phenotype"]["hits@1"] == 1.0


def test_family_weighting_requires_declared_sizes_and_uses_group_means() -> None:
    rows = [
        row("CED:Family_1", "train", "biolink:has_phenotype", "HP:A", "train-a-1"),
        row("CED:Family_2", "train", "biolink:has_phenotype", "HP:A", "train-a-2"),
        row("CED:Family_3", "train", "biolink:has_phenotype", "HP:B", "train-b"),
        row("CED:Family_4", "validation", "biolink:has_phenotype", "HP:A", "validation-a"),
        row("CED:Family_5", "validation", "biolink:has_phenotype", "HP:B", "validation-b"),
    ]
    candidates = candidate_objects(rows)
    result = evaluate_masked_profiles(
        rows,
        candidates,
        split="validation",
        model_by_kind={"phenotype": "frequency"},
        group_sizes={"CED:Family_4": 10, "CED:Family_5": 30},
    )
    metrics = result["metrics"]["phenotype"]
    assert metrics["group_mean"]["hits@1"] == 0.5
    assert metrics["group_mean"]["mrr"] == 0.75
    assert metrics["family_weighted_mean"]["hits@1"] == 0.25
    assert metrics["family_weighted_mean"]["mrr"] == 0.625
    with pytest.raises(ValueError, match="missing clinical group sizes"):
        evaluate_masked_profiles(rows, candidates, split="validation", group_sizes={"CED:Family_4": 10})


def test_rare_candidate_is_not_deflated_by_fewer_than_k_references() -> None:
    rows = fixture()
    target = next(
        target for target in build_targets(rows) if target.split == "validation" and target.kind == "phenotype"
    )
    features = profile_features(rows, target.group_id, target)
    one = NearestProfileRanker(neighbors=1).fit(rows).scores("phenotype", features)
    five = NearestProfileRanker(neighbors=5).fit(rows).scores("phenotype", features)
    assert five["HP:A"] == one["HP:A"]


def test_invalid_parameters_and_empty_references_fail() -> None:
    with pytest.raises(ValueError, match="neighbors must be positive"):
        NearestProfileRanker(neighbors=0)
    with pytest.raises(ValueError, match="at least one train target"):
        NearestProfileRanker().fit([])
    with pytest.raises(ValueError, match="nearest profile ranker is not fitted"):
        NearestProfileRanker().scores("phenotype", frozenset())
    rows = fixture()
    with pytest.raises(ValueError, match="missing semantic scores"):
        evaluate_masked_profiles(rows, candidate_objects(rows), split="validation", semantic_weight=1.0)
    with pytest.raises(ValueError, match="split must be validation or test"):
        evaluate_masked_profiles(rows, candidate_objects(rows), split="train")
    with pytest.raises(ValueError, match="method keys"):
        evaluate_masked_profiles(
            rows,
            candidate_objects(rows),
            split="validation",
            model_by_kind={"pheno": "nearest"},  # type: ignore[dict-item]
        )
    duplicate_candidates = candidate_objects(rows)
    duplicate_candidates["phenotype"] = (*duplicate_candidates["phenotype"], "HP:A")
    with pytest.raises(ValueError, match="duplicate candidates"):
        evaluate_masked_profiles(rows, duplicate_candidates, split="validation")
    malformed = row("CED:Family_1", "train", "biolink:has_phenotype", "HP:A", "bad")
    malformed = ClinicalStatement(**{**malformed.__dict__, "attributes_json": "not-json"})
    with pytest.raises(ValueError, match="invalid attributes_json"):
        build_targets([malformed])
    nonnumeric = row("CED:Family_1", "train", "biolink:has_phenotype", "HP:A", "nonnumeric")
    nonnumeric = ClinicalStatement(**{**nonnumeric.__dict__, "attributes_json": '{"effect_size": "0"}'})
    with pytest.raises(ValueError, match="non-numeric effect_size"):
        build_targets([nonnumeric])
