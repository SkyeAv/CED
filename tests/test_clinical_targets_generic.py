from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ced.acquisition.base import sha256_file
from ced.model.clinical_groups import GROUPS_FILE, INDEX_FILE, ClinicalGroupIndexDocument, family_group_hash
from ced.model.clinical_profile import (
    TARGET_KINDS,
    ClinicalStatement,
    NearestProfileRanker,
    ProfileTarget,
    TargetKind,
    build_targets,
    candidate_objects,
    evaluate_masked_profiles,
    load_candidate_objects,
    load_clinical_statements,
    load_frozen_clinical_statements,
    object_side_features,
    profile_examples,
    profile_features,
    typed_candidate_objects,
)
from ced.model.schemas import ClinicalGroupManifest, TensorRef
from ced.model.tensors import write_tensor_compressed


def row(
    group: str,
    split: str,
    predicate: str,
    object_id: str,
    identifier: str,
    *,
    subject: str | None = None,
    qualifiers: dict[str, object] | None = None,
    fold: int | None = None,
    effect_size: float | None = None,
) -> ClinicalStatement:
    attributes = {} if effect_size is None else {"effect_size": effect_size}
    return ClinicalStatement(
        group,
        split,
        subject or group,
        predicate,
        object_id,
        identifier,
        json.dumps(attributes),
        json.dumps(qualifiers or {}),
        fold,
    )


def treatment(group: str, split: str, drug: str, identifier: str, *, fold: int | None = None) -> ClinicalStatement:
    return row(
        group,
        split,
        "biolink:applied_to_treat",
        "MONDO:0007542",
        identifier,
        subject=drug,
        qualifiers={"population_context_qualifier": [group]},
        fold=fold,
    )


def test_registry_targets_cover_four_kinds_and_collapse_alternate_mutations() -> None:
    group = "CED:Family_1"
    rows = [
        row(group, "train", "biolink:has_phenotype", "HP:A", "phenotype"),
        row(group, "train", "ced:has_mutation", "VAR:A", "mutation-a"),
        row(group, "train", "biolink:has_sequence_variant", "VAR:A", "mutation-b"),
        row(group, "train", "biolink:has_missense_variant", "VAR:A", "mutation-c"),
        treatment(group, "train", "DRUG:A", "treatment"),
        treatment(group, "train", "DRUG:A", "treatment-duplicate"),
        row(group, "train", "biolink:location_of", "GEO:A", "location"),
        row(group, "train", "biolink:located_in", "EXON:A", "exon", subject="VAR:A"),
        row(group, "train", "biolink:affects", group, "membership", subject="MONDO:0007542"),
        row(group, "train", "biolink:applied_to_treat", "DRUG:UNQUALIFIED", "context-only"),
    ]
    targets = build_targets(rows)
    assert {(target.kind, target.object) for target in targets} == {
        ("phenotype", "HP:A"),
        ("mutation", "VAR:A"),
        ("treatment", "DRUG:A"),
        ("location", "GEO:A"),
    }
    mutation = next(target for target in targets if target.kind == "mutation")
    assert mutation.predicates == (
        "biolink:has_missense_variant",
        "biolink:has_sequence_variant",
        "ced:has_mutation",
    )
    assert len([target for target in targets if target.kind == "treatment"]) == 1


def test_treatment_mask_is_group_and_object_strict_but_preserves_other_treatments() -> None:
    group = "CED:Family_1"
    other_group = "CED:Family_2"
    target = ProfileTarget(group, "validation", "treatment", "DRUG:A", ("biolink:applied_to_treat",))
    rows = [
        treatment(group, "validation", "DRUG:A", "target"),
        treatment(group, "validation", "DRUG:B", "other-treatment"),
        row(group, "validation", "biolink:related_to", "HP:A", "derived-copy", subject="DRUG:A"),
        row(group, "validation", "biolink:related_to", "DRUG:A", "subject-position"),
        row(
            group,
            "validation",
            "biolink:related_to",
            "SUMMARY:A",
            "qualifier-copy",
            qualifiers={"population_context_qualifier": [group], "nested": {"drug": "DRUG:A"}},
        ),
        treatment(other_group, "validation", "DRUG:A", "other-group"),
        row(group, "validation", "biolink:has_phenotype", "HP:Shared", "context"),
    ]
    features = profile_features(rows, group, target)
    assert not any("DRUG:A" in feature for feature in features)
    assert not any("SUMMARY:A" in feature for feature in features)
    assert any("DRUG:B" in feature for feature in features)
    assert not any(other_group in feature for feature in features)
    assert "out|biolink:has_phenotype|HP:Shared" in features


def test_strict_mutation_mask_and_object_side_exon_feature_are_separate() -> None:
    group = "CED:Family_1"
    target = ProfileTarget(group, "validation", "mutation", "VAR:A", ("ced:has_mutation",))
    rows = [
        row(group, "validation", "ced:has_mutation", "VAR:A", "target"),
        row(group, "validation", "biolink:has_sequence_variant", "VAR:A", "alternate"),
        row(group, "validation", "biolink:located_in", "EXON:7", "exon", subject="VAR:A"),
        row(group, "validation", "biolink:affects", group, "membership", subject="MONDO:0007542"),
    ]
    assert profile_features(rows, group, target) == {"in|biolink:affects|MONDO:0007542"}
    assert object_side_features(rows, target) == {"object|biolink:located_in|EXON:7"}


def test_typed_candidates_are_complete_and_legacy_phenotype_mutation_sets_regress() -> None:
    object_types = {
        "HP:A": ["biolink:PhenotypicFeature"],
        "HP:Unseen": ["biolink:PhenotypicFeature"],
        "VAR:A": ["biolink:SequenceVariant"],
        "VAR:Unseen": ["biolink:SequenceVariant"],
        "DRUG:A": ["biolink:Treatment"],
        "GEO:A": ["biolink:GeographicLocation"],
        "MONDO:0007542": ["biolink:Disease"],
    }
    candidates = typed_candidate_objects(object_types)
    assert set(candidates) == set(TARGET_KINDS)
    assert candidates["phenotype"] == ("HP:A", "HP:Unseen")
    assert candidates["mutation"] == ("VAR:A", "VAR:Unseen")
    assert candidates["treatment"] == ("DRUG:A",)
    assert candidates["location"] == ("GEO:A",)
    group = "CED:Family_1"
    rows = [
        row(group, "train", "biolink:has_phenotype", "HP:A", "positive"),
        row(group, "train", "biolink:has_phenotype", "HP:Zero", "zero", effect_size=0),
        row(group, "train", "biolink:has_sequence_variant", "VAR:A", "variant"),
        treatment(group, "train", "DRUG:A", "drug"),
    ]
    legacy = candidate_objects(rows)
    assert legacy["phenotype"] == ("HP:A", "HP:Zero")
    assert legacy["mutation"] == ("VAR:A",)
    assert legacy["treatment"] == ("DRUG:A",)


def test_fold_references_and_object_features_exclude_the_held_out_fold_and_other_eval_groups() -> None:
    rows = [
        row("CED:Family_1", "cv", "biolink:has_phenotype", "HP:A", "fold-0", fold=0),
        row("CED:Family_2", "cv", "biolink:has_phenotype", "HP:B", "fold-1", fold=1),
        row("CED:Family_3", "cv", "biolink:has_phenotype", "HP:C", "other-fold-1", fold=1),
        row(
            "CED:Family_3",
            "cv",
            "biolink:located_in",
            "EXON:SECRET",
            "secret-exon",
            subject="VAR:B",
            fold=1,
        ),
        row(
            "CED:Family_2",
            "cv",
            "biolink:located_in",
            "EXON:ALLOWED",
            "allowed-exon",
            subject="VAR:B",
            fold=1,
        ),
        row("CED:Family_2", "cv", "ced:has_mutation", "VAR:B", "mutation", fold=1),
    ]
    held_out = profile_examples(rows, "cv", fold=1)
    mutation = next(example for example in held_out if example.target.kind == "mutation")
    assert mutation.object_features == {"object|biolink:located_in|EXON:ALLOWED"}
    assert not any("EXON:SECRET" in feature for feature in mutation.features)
    ranker = NearestProfileRanker().fit(rows, train_splits=("cv",), fold=1)
    phenotype = next(
        target for target in build_targets(rows) if target.group_id == "CED:Family_2" and target.kind == "phenotype"
    )
    features = profile_features(rows, "CED:Family_2", phenotype)
    scores = ranker.scores("phenotype", features)
    assert "HP:A" in scores
    assert "HP:B" not in scores
    assert "HP:C" not in scores


def test_treatment_targets_carry_fold_identity_and_reject_conflicts() -> None:
    rows = [
        treatment("CED:Family_1", "cv", "DRUG:A", "fold-0", fold=0),
        treatment("CED:Family_2", "cv", "DRUG:B", "fold-1", fold=1),
    ]
    target = next(value for value in build_targets(rows) if value.group_id == "CED:Family_2")
    assert target.fold == 1
    assert target.object == "DRUG:B"
    examples = profile_examples(rows, "cv", fold=1)
    assert [(example.target.object, example.target.fold) for example in examples] == [("DRUG:B", 1)]
    ranker = NearestProfileRanker().fit(rows, train_splits=("cv",), fold=1)
    features = profile_features(rows, target.group_id, target)
    assert set(ranker.scores("treatment", features)) == {"DRUG:A"}
    with pytest.raises(ValueError, match="conflicting CV folds"):
        build_targets([*rows, treatment("CED:Family_2", "cv", "DRUG:B", "conflict", fold=2)])
    mismatch = treatment("CED:Family_1", "cv", "DRUG:A", "mismatch", fold=0)
    mismatch = ClinicalStatement(
        **{**mismatch.__dict__, "qualifiers_json": '{"population_context_qualifier":["CED:Family_2"]}'}
    )
    with pytest.raises(ValueError, match="group and population qualifier disagree"):
        build_targets([mismatch])


def test_cv_metrics_and_unsupported_no_reference_outcome_are_explicit() -> None:
    rows = [
        row("CED:Family_1", "cv", "biolink:has_phenotype", "HP:A", "train-fold", fold=0),
        row("CED:Family_2", "cv", "biolink:has_phenotype", "HP:B", "eval-fold", fold=1),
    ]
    result = evaluate_masked_profiles(
        rows,
        {"phenotype": ("HP:A", "HP:B")},
        split="cv",
        fold=1,
        model_by_kind={"phenotype": "nearest"},
    )
    metrics = result["metrics"]["phenotype"]
    assert result["fold"] == 1
    assert result["reference_splits"] == ["train", "train_only", "cv"]
    assert metrics["support"] == 1
    assert metrics["reference_support"] == 1
    assert metrics["seen"] is None
    assert metrics["unseen"]["support"] == 1
    assert result["predictions"][0]["seen_in_reference"] is False
    assert result["unsupported"]["phenotype"] == "small_candidate_universe"
    unsupported = evaluate_masked_profiles(
        [ClinicalStatement(**{**rows[1].__dict__, "split": "validation", "fold": None})],
        {"phenotype": ("HP:B", *(f"HP:Unused:{index}" for index in range(9)))},
        split="validation",
    )
    assert unsupported["metrics"]["phenotype"]["metric_status"] == "unsupported_no_fold_positives"
    assert unsupported["metrics"]["phenotype"]["reference_support"] == 0
    assert unsupported["predictions"][0]["rank"] == 1


def test_all_four_kind_metrics_are_separate_and_known_positives_are_filtered() -> None:
    rows: list[ClinicalStatement] = []
    for number in (1, 2):
        group = f"CED:Family_{number}"
        rows.extend(
            [
                row(group, "train", "biolink:has_phenotype", "HP:A", f"p-{number}"),
                row(group, "train", "ced:has_mutation", "VAR:A", f"m-{number}"),
                treatment(group, "train", "DRUG:A", f"t-{number}"),
                row(group, "train", "biolink:location_of", "GEO:A", f"l-{number}"),
            ]
        )
    group = "CED:Family_3"
    rows.extend(
        [
            row(group, "validation", "biolink:has_phenotype", "HP:A", "eval-p"),
            row(group, "validation", "biolink:has_phenotype", "HP:Known", "eval-known"),
            row(group, "validation", "ced:has_mutation", "VAR:A", "eval-m"),
            treatment(group, "validation", "DRUG:A", "eval-t"),
            treatment(group, "validation", "DRUG:Known", "eval-known-t"),
            row(group, "validation", "biolink:location_of", "GEO:A", "eval-l"),
        ]
    )
    candidates: dict[TargetKind, tuple[str, ...]] = {
        "phenotype": ("HP:A", "HP:Known", "HP:Unseen"),
        "mutation": ("VAR:A", "VAR:Unseen"),
        "treatment": ("DRUG:A", "DRUG:Known", "DRUG:Unseen"),
        "location": ("GEO:A", "GEO:Unseen"),
    }
    result = evaluate_masked_profiles(rows, candidates, split="validation")
    assert set(result["metrics"]) == set(TARGET_KINDS)
    assert result["metrics"]["phenotype"]["support"] == 2
    assert result["metrics"]["treatment"]["support"] == 2
    assert all(values["effective_hits_k"] == values["candidates"] for values in result["metrics"].values())
    assert all(values["candidate_coverage"] == 1.0 for values in result["metrics"].values())
    with pytest.raises(ValueError, match="incomplete candidate universe"):
        evaluate_masked_profiles(rows, {**candidates, "phenotype": ("HP:A",)}, split="validation")


def _write_group_index(root: Path, groups: list[str]) -> None:
    root.mkdir(parents=True)
    tensor = root / INDEX_FILE
    write_tensor_compressed(tensor, np.arange(len(groups), dtype=np.int64))
    document = ClinicalGroupIndexDocument(
        dataset_id="dataset-1",
        statements=len(groups),
        groups=[ClinicalGroupManifest(id=group, kind="family", split="train", statements=1) for group in groups],
        tensor=TensorRef(
            path=INDEX_FILE,
            dtype="int64",
            shape=[len(groups)],
            sha256=sha256_file(tensor),
        ),
    )
    (root / GROUPS_FILE).write_text(document.model_dump_json(), encoding="utf-8")


def test_frozen_loader_binds_identities_and_guards_test_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tmp_path / "dataset"
    snapshot = tmp_path / "snapshot"
    derived = tmp_path / "derived"
    dataset.mkdir()
    (snapshot / "statements").mkdir(parents=True)
    groups = ["CED:Family_1", "CED:Family_2", "CED:Family_3"]
    assignments = {
        groups[0]: ("cv", 0),
        groups[1]: ("train_only", None),
        groups[2]: ("test", None),
    }
    _write_group_index(derived, groups)
    (dataset / "manifest.json").write_text(
        json.dumps({"dataset_id": "dataset-1", "snapshot_id": "snapshot-1"}), encoding="utf-8"
    )
    (snapshot / "manifest.json").write_text(json.dumps({"snapshot_hash": "snapshot-1"}), encoding="utf-8")
    pq.write_table(
        pa.table(
            {
                "statement_id": ["s-1", "s-2", "s-3"],
                "group_id": [family_group_hash(group) for group in groups],
            }
        ),
        dataset / "topology.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "id": ["s-1", "s-2", "s-3"],
                "subject": groups,
                "predicate": ["biolink:has_phenotype"] * 3,
                "object": ["HP:A", "HP:B", "HP:Secret"],
                "attributes_json": ["{}"] * 3,
                "qualifiers_json": ['{"population_context_qualifier":["CED:Family_1"]}', "{}", "{}"],
            }
        ),
        snapshot / "statements/part.parquet",
    )
    fake = SimpleNamespace(
        dataset_id="dataset-1",
        snapshot_id="snapshot-1",
        dataset_manifest_sha256=sha256_file(dataset / "manifest.json"),
        snapshot_manifest_sha256=sha256_file(snapshot / "manifest.json"),
        groups=[SimpleNamespace(group=group, split=value[0], fold=value[1]) for group, value in assignments.items()],
    )
    guarded: list[str] = []
    monkeypatch.setattr("ced.model.clinical_profile.load_frozen_manifest", lambda _path: fake)
    monkeypatch.setattr(
        "ced.model.clinical_profile.read_test_groups_guarded",
        lambda _path, _manifest, read: (guarded.append("called"), read([groups[2]])),
    )
    manifest = tmp_path / "split.json"
    sentinel = tmp_path / "sentinel.json"
    rows = load_frozen_clinical_statements(dataset, snapshot, derived, manifest, sentinel)
    assert [(value.group_id, value.split, value.fold) for value in rows] == [
        (groups[0], "cv", 0),
        (groups[1], "train_only", None),
    ]
    assert rows[0].qualifiers_json == '{"population_context_qualifier":["CED:Family_1"]}'
    assert guarded == []
    with pytest.raises(ValueError, match="require load_frozen_clinical_statements"):
        load_clinical_statements(
            dataset,
            snapshot,
            derived,
            ("test",),
            split_assignments=assignments,
            protocol="masked_profile",
        )
    test_rows = load_frozen_clinical_statements(dataset, snapshot, derived, manifest, sentinel, splits=("test",))
    assert [(value.group_id, value.object) for value in test_rows] == [(groups[2], "HP:Secret")]
    assert guarded == ["called"]


def test_candidate_loader_reads_registry_endpoints_and_checks_snapshot_identity(tmp_path: Path) -> None:
    (tmp_path / "statements").mkdir()
    pq.write_table(
        pa.table(
            {
                "id": ["s1", "s2", "s3", "s4", "s5", "s6"],
                "subject": ["CED:Family_1", "CED:Family_1", "CED:Family_1", "DRUG:A", "CED:Family_1", "X"],
                "predicate": [
                    "biolink:has_phenotype",
                    "biolink:has_phenotype",
                    "biolink:has_sequence_variant",
                    "biolink:applied_to_treat",
                    "biolink:location_of",
                    "biolink:has_phenotype",
                ],
                "object": ["HP:A", "HP:Unseen", "VAR:A", "MONDO:0007542", "GEO:A", "HP:Ignored"],
                "source_id": ["ced", "ced", "ced", "ced", "ced", "other"],
            }
        ),
        tmp_path / "statements/part.parquet",
    )
    candidates = load_candidate_objects(tmp_path)
    assert candidates["phenotype"] == ("HP:A", "HP:Unseen")
    assert candidates["treatment"] == ("DRUG:A",)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"snapshot_hash": "snapshot-1"}), encoding="utf-8")
    checksum = hashlib.sha256(manifest.read_bytes()).hexdigest()
    bound = load_candidate_objects(tmp_path, expected_snapshot_id="snapshot-1", expected_manifest_sha256=checksum)
    assert bound == candidates
    with pytest.raises(ValueError, match="snapshot id"):
        load_candidate_objects(tmp_path, expected_snapshot_id="wrong", expected_manifest_sha256=checksum)
