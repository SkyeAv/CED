"""Clinical context features must mask every source before tensorization."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ced.model.clinical_context_features import (
    ContextFeatureConfig,
    build_context_features,
    provenance_grid_entries,
)
from ced.model.clinical_profile import ClinicalStatement, ProfileTarget, TargetKind


def row(
    identifier: str,
    predicate: str = "biolink:has_phenotype",
    object_id: str = "HP:B",
    *,
    group: str = "CED:Family_3",
    split: str = "validation",
    subject: str | None = None,
    attributes: dict[str, object] | None = None,
    qualifiers: dict[str, object] | None = None,
    fold: int | None = None,
) -> ClinicalStatement:
    return ClinicalStatement(
        group,
        split,
        subject or group,
        predicate,
        object_id,
        identifier,
        json.dumps(attributes or {}, sort_keys=True),
        json.dumps(qualifiers or {}, sort_keys=True),
        fold,
    )


def target(kind: TargetKind = "phenotype", object_id: str = "HP:A", fold: int | None = None) -> ProfileTarget:
    return ProfileTarget("CED:Family_3", "validation", kind, object_id, ("biolink:has_phenotype",), fold)


def visible_row(identifier: str = "visible") -> ClinicalStatement:
    return row(
        identifier,
        attributes={
            "effect_size": 0.5,
            "effect_type": "affected_fraction",
            "study_size": 4,
            "number_of_cases": 2,
            "ced_source_config": "families/example.yaml",
            "publication": "PMC2",
        },
        qualifiers={"population_context_qualifier": "CED:Family_3", "object_direction_qualifier": "increased"},
    )


def test_masked_statement_cannot_change_any_feature_or_publication_tensor() -> None:
    masked = row(
        "target",
        object_id="HP:A",
        attributes={"effect_size": "not numeric", "publication": "PMC1"},
        qualifiers={"publication": "PMC1"},
    )
    config = ContextFeatureConfig(include_provenance=True, include_publications=True, publication_dimension=2)
    embeddings = {"PMC1": [100.0, 100.0], "PMC2": [1.0, 2.0]}
    with_target = build_context_features(
        [visible_row(), masked], target(), config, candidate="HP:B", publication_embeddings=embeddings
    )
    without_target = build_context_features(
        [visible_row()], target(), config, candidate="HP:B", publication_embeddings=embeddings
    )
    assert with_target.masked_statement_ids == ("target",)
    assert without_target.tokens == with_target.tokens
    assert without_target.publication_vector == with_target.publication_vector
    assert without_target.feature_sha256 == with_target.feature_sha256
    np.testing.assert_array_equal(without_target.tensor(), with_target.tensor())
    assert not any("100.0" in token for token in with_target.tokens)


def test_numeric_fraction_qualifier_and_exon_features_are_explicit() -> None:
    features = build_context_features([visible_row()], target(), ContextFeatureConfig())
    assert "group|numeric|effect_size|0.5" in features.tokens
    assert "group|numeric|study_size|4" in features.tokens
    assert "group|numeric|number_of_cases|2" in features.tokens
    assert "group|derived|effect_fraction|0.5" in features.tokens
    assert "group|derived|affected_fraction|0.5" in features.tokens
    assert "group|qualifier|object_direction_qualifier|increased" in features.tokens
    assert "group|population_context_qualifier|CED:Family_3" in features.tokens

    exon = row("exon", "biolink:located_in", "EXON:12", subject="VAR:1")
    mutation = build_context_features([exon], target("mutation", "VAR:1"), ContextFeatureConfig(), candidate="VAR:1")
    assert "candidate|object|biolink:located_in|EXON:12" in mutation.tokens
    assert not any(token.endswith("|CED:Family_3") for token in mutation.tokens if "object|" in token)


def test_location_target_cannot_reenter_through_object_side_exon_features() -> None:
    target_row = row("location-target", "biolink:located_in", "GEO:US")
    location_target = target("location", "GEO:US")
    without = build_context_features([], location_target, ContextFeatureConfig(), candidate="GEO:US")
    with_target = build_context_features([target_row], location_target, ContextFeatureConfig(), candidate="GEO:US")
    assert with_target.masked_statement_ids == ("location-target",)
    assert with_target.tokens == without.tokens == frozenset()
    assert not any("GEO:US" in token or "CED:Family_3" in token for token in with_target.tokens)


def test_train_reference_target_row_is_masked_from_candidate_graph_and_publications() -> None:
    reference = row(
        "train-target-reference",
        "biolink:located_in",
        "GEO:US",
        split="train",
        attributes={"publication": "PMC9"},
    )
    config = ContextFeatureConfig(include_publications=True, publication_dimension=2)
    without = build_context_features([], target("location", "GEO:US"), config, candidate="GEO:US")
    with_reference = build_context_features(
        [],
        target("location", "GEO:US"),
        config,
        reference_statements=[reference],
        candidate="GEO:US",
        publication_embeddings={"PMC9": [9.0, 9.0]},
    )
    assert with_reference.tokens == without.tokens == frozenset()
    assert with_reference.publication_vector == without.publication_vector == (0.0, 0.0)


def test_zero_study_size_is_invalid_even_without_an_effect() -> None:
    invalid = row("zero-study", attributes={"study_size": 0})
    with pytest.raises(ValueError, match="study_size must be positive"):
        build_context_features([invalid], target(), ContextFeatureConfig())


def test_mutated_object_keeps_only_its_own_exon_edges() -> None:
    target_row = row("mutation-target", "ced:has_mutation", "VAR:1")
    own_exon = row("own-exon", "biolink:located_in", "EXON:12", subject="VAR:1")
    other_exon = row("other-exon", "biolink:located_in", "EXON:13", subject="VAR:2")
    masked_cross_exon = row("masked-cross-exon", "biolink:located_in", "VAR:2", subject="VAR:1")
    features = build_context_features(
        [target_row, own_exon, other_exon, masked_cross_exon],
        target("mutation", "VAR:1"),
        ContextFeatureConfig(),
        candidate="VAR:1",
    )
    assert "candidate|object|biolink:located_in|EXON:12" in features.tokens
    assert "candidate|object|biolink:located_in|EXON:13" not in features.tokens
    assert not any(token.endswith("|VAR:1") and "object|" in token for token in features.tokens)
    other_candidate = build_context_features(
        [target_row, own_exon, masked_cross_exon],
        target("mutation", "VAR:1"),
        ContextFeatureConfig(),
        candidate="VAR:2",
    )
    assert not any("VAR:1" in token for token in other_candidate.tokens)


def test_duplicates_and_input_order_do_not_change_features_or_tensors() -> None:
    duplicate = visible_row("duplicate")
    other = row("other", object_id="HP:C", qualifiers={"object_direction_qualifier": "decreased"})
    config = ContextFeatureConfig(seed=17)
    original = build_context_features([visible_row(), other], target(), config)
    repeated = build_context_features([other, duplicate, visible_row()], target(), config)
    assert repeated.tokens == original.tokens
    assert repeated.feature_sha256 == original.feature_sha256
    np.testing.assert_array_equal(repeated.tensor(), original.tensor())
    changed_seed = build_context_features([visible_row(), other], target(), ContextFeatureConfig(seed=18))
    assert not np.array_equal(changed_seed.tensor(), original.tensor())


@pytest.mark.parametrize("value", ["high", True, float("nan"), float("inf"), -1])
def test_nonnumeric_or_invalid_effect_values_raise(value: object) -> None:
    invalid = row("invalid-effect", attributes={"effect_size": value})
    with pytest.raises(ValueError, match="invalid-effect"):
        build_context_features([invalid], target(), ContextFeatureConfig())


def test_observed_zero_is_absence_not_positive_numeric_support() -> None:
    zero = row(
        "zero",
        object_id="HP:Zero",
        attributes={"effect_size": 0, "effect_type": "affected_fraction", "study_size": 4},
    )
    features = build_context_features([zero], target(), ContextFeatureConfig())
    assert "group|absent|numeric|effect_size|0" in features.tokens
    assert "group|absent|derived|effect_fraction|0" in features.tokens
    assert "group|numeric|effect_size|0" not in features.tokens
    assert "group|derived|effect_fraction|0" not in features.tokens


def test_provenance_and_publication_toggles_are_independent() -> None:
    off = build_context_features([visible_row()], target(), ContextFeatureConfig())
    provenance = build_context_features([visible_row()], target(), ContextFeatureConfig(include_provenance=True))
    publications = build_context_features(
        [visible_row()],
        target(),
        ContextFeatureConfig(include_publications=True, publication_dimension=2),
        publication_embeddings={"PMC2": [1.0, 3.0]},
    )
    assert not any("provenance|" in token for token in off.tokens)
    assert "group|provenance|ced_source_config|families/example.yaml" in provenance.tokens
    assert "group|provenance|publication|PMC2" in provenance.tokens
    assert provenance.publication_vector == ()
    assert publications.publication_vector == (1.0, 3.0)
    assert len(publications.tensor()) == publications.config.hash_dimension + 2


def test_missing_or_invalid_publication_embeddings_fail_explicitly() -> None:
    config = ContextFeatureConfig(include_publications=True, publication_dimension=2)
    with pytest.raises(ValueError, match="missing publication embedding for PMC2"):
        build_context_features([visible_row()], target(), config, publication_embeddings={})
    with pytest.raises(ValueError, match="invalid publication embedding for PMC2"):
        build_context_features([visible_row()], target(), config, publication_embeddings={"PMC2": [1.0]})


def test_empty_context_has_stable_zero_tensor() -> None:
    features = build_context_features([], target(), ContextFeatureConfig())
    assert features.tokens == frozenset()
    assert features.publication_vector == ()
    assert features.feature_sha256 == build_context_features([], target(), ContextFeatureConfig()).feature_sha256
    np.testing.assert_array_equal(features.tensor(), np.zeros(features.config.hash_dimension, dtype=np.float32))


def test_candidate_graph_is_capped_and_reference_folds_are_enforced() -> None:
    masked = target(fold=1)
    references = [
        row(
            f"ref-{index}",
            split="cv",
            fold=0,
            object_id="HP:A",
            subject=f"REF:{index}",
            group=f"CED:Family_{index + 10}",
        )
        for index in range(3)
    ]
    features = build_context_features(
        [], masked, ContextFeatureConfig(context_cap=2), reference_statements=references, candidate="HP:A"
    )
    assert len([token for token in features.tokens if token.startswith("candidate|in|")]) == 2
    held_out = row("held-out-ref", split="cv", fold=1, object_id="HP:A")
    with pytest.raises(ValueError, match="held-out CV fold"):
        build_context_features([], masked, ContextFeatureConfig(), reference_statements=[held_out], candidate="HP:A")
    validation = row("validation-ref", split="validation", object_id="HP:A")
    with pytest.raises(ValueError, match="not train/fold-only"):
        build_context_features([], masked, ContextFeatureConfig(), reference_statements=[validation], candidate="HP:A")


def test_location_and_treatment_provenance_grid_entries_are_distinct() -> None:
    entries = provenance_grid_entries()
    assert len(entries) == 4
    assert {entry["kind"] for entry in entries} == {"location", "treatment"}
    assert len({(entry["kind"], entry["variant"]) for entry in entries}) == 4
    for kind in ("location", "treatment"):
        variants = [entry for entry in entries if entry["kind"] == kind]
        assert {entry["include_provenance"] for entry in variants} == {False, True}
        assert {entry["include_publications"] for entry in variants} == {False, True}
