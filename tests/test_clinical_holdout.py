"""Whole-family and whole-PMCID holdout contracts.

Why: qualifier-only grouping misses direct phenotype, mutation, location, and
manifestation statements whose subject or object is the clinical population. If
those triples split independently, held-out families leak into training even
when their treatment qualifiers look correctly isolated.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from test_prepare_topology import ATTRIBUTES, NODES, STATEMENTS, prepare

from ced.config.models import SplitSettings
from ced.model.schemas import DatasetManifest
from ced.model.split import group_split, statement_group


def replace_identifiers(monkeypatch: pytest.MonkeyPatch, replacements: dict[str, str]) -> None:
    monkeypatch.setitem(NODES, "id", [replacements.get(value, value) for value in NODES["id"]])
    for field in ("subject", "object"):
        monkeypatch.setitem(STATEMENTS, field, [replacements.get(value, value) for value in STATEMENTS[field]])


def prepare_direct_clinical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clinical_id: str
) -> tuple[list[dict], dict, list[dict]]:
    replace_identifiers(monkeypatch, {"N0": clinical_id})
    _, dataset, _ = prepare(tmp_path, monkeypatch)
    manifest = json.loads((dataset / "manifest.json").read_text())
    topology = pq.read_table(dataset / "topology.parquet").to_pylist()
    entities = pq.read_table(dataset / "entities.parquet", columns=["id", "idx"]).to_pylist()
    return topology, manifest, entities


@pytest.mark.parametrize(
    ("clinical_id", "kind"),
    [("CED:Family_1", "family"), ("CED:Case_Report_PMC123456", "case_report")],
)
def test_direct_clinical_subjects_and_objects_share_one_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clinical_id: str, kind: str
) -> None:
    """Direct subject/object statements share the clinical group's only split.

    Why: s0/s1 start at the clinical entity and s4 ends at it, so all three must
    carry the same group ID and split even though their triple hashes differ.
    """
    topology, manifest, entities = prepare_direct_clinical(tmp_path, monkeypatch, clinical_id)
    clinical = [row for row in topology if row["statement_id"] in {"s0", "s1", "s4"}]
    assert len({row["group_id"] for row in clinical}) == 1
    assert len({row["split"] for row in clinical}) == 1
    assert any(row["id"] == clinical_id for row in entities)
    assert {row["context_id"] for row in clinical} == {-1}

    assert manifest["schema_version"] == 5
    assert manifest["clinical_groups"] == [
        {
            "id": clinical_id,
            "kind": kind,
            "split": {0: "train", 1: "validation", 2: "test", 3: "schema"}[clinical[0]["split"]],
            "statements": 3,
        }
    ]


def test_direct_clinical_endpoints_must_not_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two different clinical endpoints on one statement fail preparation.

    Why: choosing one endpoint by coalesce order would silently assign another
    family's statement to the wrong holdout cohort.
    """
    replace_identifiers(monkeypatch, {"N0": "CED:Family_1", "N2": "CED:Family_2"})
    with pytest.raises(ValueError, match="conflicting clinical contexts"):
        prepare(tmp_path, monkeypatch)


@pytest.mark.parametrize("qualifier_key", ["population_context_qualifier", "custom:population_context_qualifier"])
@pytest.mark.parametrize("clinical_id", ["CED:Family_1", "CED:Case_Report_PMC123456"])
def test_list_qualifier_groups_with_direct_population_without_endpoint_conditioning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qualifier_key: str, clinical_id: str
) -> None:
    """List/scalar and namespaced qualifiers use one group, without target identity.

    Why: a list-only treatment context must not disappear from holdout grouping;
    a direct family endpoint must not also be fed as its own decoder context.
    """
    replace_identifiers(monkeypatch, {"N0": clinical_id})
    qualifiers = list(STATEMENTS["qualifiers_json"])
    qualifiers[2] = json.dumps({qualifier_key: [clinical_id, clinical_id]})
    monkeypatch.setitem(STATEMENTS, "qualifiers_json", qualifiers)
    _, dataset, _ = prepare(tmp_path, monkeypatch)
    rows = pq.read_table(dataset / "topology.parquet").to_pylist()
    entities = pq.read_table(dataset / "entities.parquet").to_pylist()
    family_index = next(row["idx"] for row in entities if row["id"] == clinical_id)
    clinical = [row for row in rows if row["statement_id"] in {"s0", "s1", "s2", "s4"}]
    assert len({row["group_id"] for row in clinical}) == 1
    assert len({row["split"] for row in clinical}) == 1
    assert next(row["context_id"] for row in clinical if row["statement_id"] == "s2") == family_index
    assert all(row["context_id"] == -1 for row in clinical if row["statement_id"] != "s2")


def test_conflicting_list_qualifiers_fail_instead_of_splitting_one_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two distinct list contexts fail instead of silently losing cohort identity.

    Why: accepting the first list member would leak the other family/report into
    an unrelated split and make group-holdout support look falsely complete.
    """
    qualifiers = list(STATEMENTS["qualifiers_json"])
    qualifiers[0] = json.dumps({"other:population_context_qualifier": ["CED:Family_1", "CED:Family_2"]})
    monkeypatch.setitem(STATEMENTS, "qualifiers_json", qualifiers)
    with pytest.raises(ValueError, match="conflicting clinical contexts"):
        prepare(tmp_path, monkeypatch)


@pytest.mark.parametrize("split_id", [1, 2])
def test_heldout_population_never_fits_features_or_enters_training_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split_id: int
) -> None:
    """Complete clinical groups stay out of supervision, messages, and fitted features.

    Why: group IDs alone do not prove leakage isolation. Exercise actual shards
    and the fitted numeric/category vocabulary with held-out-only attributes.
    """
    settings = SplitSettings()
    clinical_id = next(
        f"CED:Family_{number}"
        for number in range(1, 1000)
        if group_split(hashlib.sha256(f"family\0CED:Family_{number}".encode()).hexdigest(), settings) == split_id
    )
    replace_identifiers(monkeypatch, {"N0": clinical_id})
    for field, values in {
        "owner_kind": ["node", "node", "statement", "statement"],
        "owner_id": [clinical_id, clinical_id, "s0", "s1"],
        "source_id": ["bench"] * 4,
        "path": ["heldout_node_category", "heldout_node_numeric", "heldout_statement_category", "heldout_numeric"],
        "value_type": ["string", "float", "string", "float"],
        "ordinal": [0] * 4,
        "raw_json": ['"target-only"', "42.0", '"target-only"', "99.0"],
        "text": ["target-only", None, "target-only", None],
        "numeric": [None, 42.0, None, 99.0],
        "provenance_json": ["{}"] * 4,
    }.items():
        monkeypatch.setitem(ATTRIBUTES, field, values)
    _, dataset, _ = prepare(tmp_path, monkeypatch)
    manifest = DatasetManifest.model_validate_json((dataset / "manifest.json").read_text())
    rows = pq.read_table(dataset / "topology.parquet").to_pylist()
    heldout = {row["index"] for row in rows if row["statement_id"] in {"s0", "s1", "s4"}}
    assert len(heldout) == 3
    assert {row["split"] for row in rows if row["index"] in heldout} == {split_id}
    assert pq.read_table(dataset / "fitted_fields.parquet").num_rows == 0
    assert pq.read_table(dataset / "fitted_categories.parquet").num_rows == 0
    splits = manifest.tensors["split"].load(dataset)
    evaluated: set[int] = set()
    assert any(example.split == "train" for example in manifest.batches)
    for example in manifest.batches:
        messages = example.graph.statement_id.load(dataset)
        positive = example.graph.positive_statement_id.load(dataset)
        assert np.all(splits[messages] == 0)
        assert heldout.isdisjoint(messages.tolist())
        if example.split == "train":
            assert heldout.isdisjoint(positive.tolist())
        elif example.split == ("validation" if split_id == 1 else "test"):
            evaluated.update(positive.tolist())
    assert heldout <= evaluated


@pytest.mark.parametrize("clinical_id", ["CED:Family_1", "CED:Case_Report_PMC123456"])
def test_clinical_split_is_stable_under_statement_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clinical_id: str
) -> None:
    """Clinical cohort membership is independent of input row order.

    Why: canonical merge scheduling must not move a whole report into training
    or change the ordinary triple-hash contract for nonclinical statements.
    """
    first, manifest, _ = prepare_direct_clinical(tmp_path / "first", monkeypatch, clinical_id)
    expected = hashlib.sha256(f"family\0{clinical_id}".encode()).hexdigest()
    clinical = [row for row in first if row["statement_id"] in {"s0", "s1", "s4"}]
    assert {row["group_id"] for row in clinical} == {expected}
    assert {row["split"] for row in clinical} == {group_split(expected, SplitSettings())}
    ordinary = next(row for row in first if row["statement_id"] == "s2")
    assert ordinary["group_id"] == statement_group("N1", "p0", "N2")
    for field, values in list(STATEMENTS.items()):
        monkeypatch.setitem(STATEMENTS, field, list(reversed(values)))
    second, again, _ = prepare_direct_clinical(tmp_path / "second", monkeypatch, clinical_id)
    assert first == second
    assert manifest["clinical_groups"] == again["clinical_groups"]


def test_clinical_schema_rows_share_the_group_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A clinical population's schema annotations cannot split its cohort.

    Why: an early schema override otherwise assigns split 3 to part of a
    validation/test family and records two incompatible manifest memberships.
    """
    replace_identifiers(monkeypatch, {"N0": "CED:Family_5"})
    monkeypatch.setitem(STATEMENTS, "relation_role", ["schema", *STATEMENTS["relation_role"][1:]])
    _, dataset, _ = prepare(tmp_path, monkeypatch)
    rows = pq.read_table(dataset / "topology.parquet").to_pylist()
    clinical = [row for row in rows if row["statement_id"] in {"s0", "s1", "s4"}]
    assert len({row["split"] for row in clinical}) == 1
    manifest = json.loads((dataset / "manifest.json").read_text())
    assert len(manifest["clinical_groups"]) == 1
    assert next(row["split"] for row in rows if row["statement_id"] == "s5") == 3


def test_treatment_free_view_excludes_target_derived_feature_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ablated target statements cannot survive through projected feature stores.

    Why: dropping only message edges still leaks treatment annotations when
    their categorical, numeric, or text features remain attached to other rows.
    """
    monkeypatch.setitem(STATEMENTS, "predicate", ["biolink:applied_to_treat", *STATEMENTS["predicate"][1:]])
    monkeypatch.setitem(ATTRIBUTES, "text", [None, None, "TARGET_TREATMENT " * 32])
    _, dataset, _ = prepare(tmp_path, monkeypatch, treatment_free=True)
    manifest = DatasetManifest.model_validate_json((dataset / "manifest.json").read_text())
    assert manifest.view == "treatment_free"
    assert "s0" not in pq.read_table(dataset / "topology.parquet")["statement_id"].to_pylist()
    assert "biolink:applied_to_treat" not in pq.read_table(dataset / "relations.parquet")["id"].to_pylist()
    for name in ("statement-features.parquet", "fitted_fields.parquet", "fitted_categories.parquet"):
        rows = pq.read_table(dataset / name).to_pylist()
        assert not any("TARGET_TREATMENT" in str(row) or row.get("path") == "note" for row in rows)
    assert all(row["owner_id"] != "s0" for row in pq.read_table(dataset / "statement-features.parquet").to_pylist())


def test_qualifier_and_direct_clinical_context_must_not_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A population qualifier may not contradict its direct clinical subject.

    Why: contradictory source rows otherwise make message-passing isolation and
    family-conditioned scoring depend on which column happens to win.
    """
    replace_identifiers(monkeypatch, {"N0": "CED:Family_1"})
    monkeypatch.setitem(
        STATEMENTS,
        "qualifiers_json",
        ['{"population_context_qualifier":"CED:Family_2"}', *STATEMENTS["qualifiers_json"][1:]],
    )
    with pytest.raises(ValueError, match="conflicting clinical contexts"):
        prepare(tmp_path, monkeypatch)
