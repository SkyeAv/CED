"""Pinned Biolink 4.4.6 topology canonicalization: Python and DuckDB agreement."""

from __future__ import annotations

import hashlib
from importlib.metadata import distribution
from pathlib import Path

import duckdb
import pytest

from ced.config.loader import read_yaml
from ced.config.models import BatchSettings, PreprocessingSettings, SplitSettings
from ced.model.prepare import dataset_identity
from ced.model.split import statement_group
from ced.model.topology import (
    EXPECTED_SCHEMA_VERSION,
    TOPOLOGY_CONFIG_PATH,
    TopologyConfig,
    load_topology_config,
)

FIXTURE_PREDICATES = {
    "symmetric": "biolink:directly_physically_interacts_with",
    "gene_condition": ("biolink:gene_associated_with_condition", "biolink:condition_associated_with_gene"),
    "location": ("biolink:located_in", "biolink:location_of"),
    "treatment": ("biolink:treated_by", "biolink:treats"),
}


def test_pinned_config_version_and_fixture_predicates() -> None:
    config = load_topology_config()
    assert config.schema_version == EXPECTED_SCHEMA_VERSION == "4.4.6"
    assert len(config.symmetric_predicates) == 39
    assert len(config.canonical_predicates) == 208
    assert FIXTURE_PREDICATES["symmetric"] in config.symmetric_predicates
    for pair in (FIXTURE_PREDICATES["gene_condition"], FIXTURE_PREDICATES["location"], FIXTURE_PREDICATES["treatment"]):
        for predicate in pair:
            assert config.canonical_predicates[predicate] == (pair[0] if predicate == pair[1] else pair[1])
    # Symmetric precedence covers any slot declared both symmetric and inverted;
    # treats and applied_to_treat are distinct directional predicates: each may have
    # its own schema inverse, but they are never inverses of each other.
    assert config.canonical_predicates.get("biolink:applied_to_treat") != "biolink:treats"
    assert config.canonical_predicates.get("biolink:treats") != "biolink:applied_to_treat"
    assert "biolink:applied_to_treat" not in config.symmetric_predicates
    assert "biolink:treats" not in config.symmetric_predicates


def test_config_exactly_matches_installed_schema() -> None:
    schema_path = Path(str(distribution("biolink-model").locate_file("biolink_model/schema/biolink_model.yaml")))
    schema = read_yaml(schema_path)

    def curie(name: str) -> str:
        return "biolink:" + name.strip().replace(" ", "_")

    slots = schema["slots"]
    expected_symmetric = {curie(name) for name, slot in slots.items() if slot.get("symmetric") is True}
    expected_pairs = {
        frozenset((curie(name), curie(slot["inverse"])))
        for name, slot in slots.items()
        if slot.get("inverse") is not None
    }
    config = read_yaml(TOPOLOGY_CONFIG_PATH)
    assert set(config["symmetric_predicates"]) == expected_symmetric
    assert {frozenset(pair) for pair in config["inverse_pairs"]} == expected_pairs
    assert config["schema_version"] == distribution("biolink-model").version == EXPECTED_SCHEMA_VERSION


def test_symmetric_predicates_sort_endpoints() -> None:
    predicate = FIXTURE_PREDICATES["symmetric"]
    forward = statement_group("X:1", predicate, "X:2")
    assert forward == statement_group("X:2", predicate, "X:1")
    assert forward == hashlib.sha256(b"X:1\0biolink:directly_physically_interacts_with\0X:2").hexdigest()


@pytest.mark.parametrize(
    ("left", "right"),
    [FIXTURE_PREDICATES["gene_condition"], FIXTURE_PREDICATES["location"], FIXTURE_PREDICATES["treatment"]],
)
def test_inverse_pairs_choose_one_predicate(left: str, right: str) -> None:
    assert statement_group("X:1", left, "X:2") == statement_group("X:2", right, "X:1")
    assert statement_group("X:1", right, "X:2") == statement_group("X:2", left, "X:1")


def test_treats_and_applied_to_treat_are_distinct_directional_predicates() -> None:
    # Both are canonical directional predicates: neither is symmetric nor the
    # inverse of the other, so neither endpoint order nor predicate substitution
    # may share a group id.
    assert statement_group("D", "biolink:applied_to_treat", "P") != statement_group(
        "P", "biolink:applied_to_treat", "D"
    )
    assert statement_group("D", "biolink:treats", "P") != statement_group("P", "biolink:treats", "D")
    assert statement_group("D", "biolink:applied_to_treat", "P") != statement_group("P", "biolink:treats", "D")
    assert statement_group("D", "biolink:treats", "P") != statement_group("P", "biolink:applied_to_treat", "D")
    assert statement_group("D", "biolink:applied_to_treat", "P") != statement_group("D", "biolink:treats", "P")
    parent = "biolink:treats_or_applied_or_studied_to_treat"
    assert statement_group("D", parent, "P") != statement_group("D", "biolink:applied_to_treat", "P")
    assert statement_group("D", parent, "P") != statement_group("D", "biolink:treats", "P")


def test_non_biolink_predicates_keep_plain_digest() -> None:
    assert statement_group("N1", "p0", "N2") == hashlib.sha256(b"N1\0p0\0N2").hexdigest()


def test_sql_group_expression_matches_python_statement_group() -> None:
    config = load_topology_config()
    cases = [
        ("X:1", FIXTURE_PREDICATES["symmetric"], "X:2"),
        ("X:2", FIXTURE_PREDICATES["symmetric"], "X:1"),
        ("GENE:1", FIXTURE_PREDICATES["gene_condition"][0], "MONDO:1"),
        ("MONDO:1", FIXTURE_PREDICATES["gene_condition"][1], "GENE:1"),
        ("MONDO:1", FIXTURE_PREDICATES["location"][0], "UBERON:1"),
        ("UBERON:1", FIXTURE_PREDICATES["location"][1], "MONDO:1"),
        ("DRUG:1", FIXTURE_PREDICATES["treatment"][0], "MONDO:1"),
        ("MONDO:1", FIXTURE_PREDICATES["treatment"][1], "DRUG:1"),
        ("DRUG:1", "biolink:applied_to_treat", "MONDO:1"),
        ("MONDO:1", "biolink:applied_to_treat", "DRUG:1"),
        ("N1", "p0", "N2"),
        ("MONDO:1", "biolink:has_phenotype", "HP:1"),
    ]
    cases += [
        case
        for predicate in sorted(config.symmetric_predicates)
        for case in (("X:1", predicate, "X:2"), ("X:2", predicate, "X:1"))
    ]
    cases += [("X:1", predicate, "X:2") for predicate in sorted(config.canonical_predicates)] + [
        ("X:2", inverse, "X:1") for predicate, inverse in sorted(config.canonical_predicates.items())
    ]
    connection = duckdb.connect()
    try:
        for subject, predicate, object_id in cases:
            row = connection.execute(
                f"SELECT {config.group_sql(repr(subject), repr(predicate), repr(object_id))}"
            ).fetchone()
            assert row is not None
            assert row[0] == statement_group(subject, predicate, object_id), (subject, predicate, object_id)
    finally:
        connection.close()


def test_schema_version_guard_rejects_other_pins(tmp_path) -> None:
    payload = TOPOLOGY_CONFIG_PATH.read_text(encoding="utf-8")
    tampered = tmp_path / "topology.yaml"
    tampered.write_text(payload.replace('schema_version: "4.4.6"', 'schema_version: "4.3.0"'), encoding="utf-8")
    with pytest.raises(ValueError, match=r"4\.4\.6"):
        load_topology_config(str(tampered))


def test_installed_schema_version_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ced.model.topology.version", lambda _distribution: "4.3.0")
    with pytest.raises(ValueError, match="does not match pinned schema"):
        load_topology_config()


def test_dataset_identity_binds_topology_config_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = {
        "snapshot": "snapshot",
        "split": SplitSettings(),
        "preprocessing": PreprocessingSettings(),
        "view": "full",
        "batch": BatchSettings(),
    }
    baseline = dataset_identity(**kwargs)
    changed = load_topology_config().model_copy(update={"config_sha256": "0" * 64})
    monkeypatch.setattr("ced.model.prepare.load_topology_config", lambda: changed)
    assert dataset_identity(**kwargs) != baseline


def test_loader_rejects_duplicate_inverse_pair(tmp_path) -> None:
    payload = TOPOLOGY_CONFIG_PATH.read_text(encoding="utf-8")
    tampered = tmp_path / "duplicate.yaml"
    tampered.write_text(payload + "  - [biolink:located_in, biolink:location_of]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique, non-self pairs"):
        load_topology_config(str(tampered))


def test_group_sql_refuses_unbidirectional_inverse(tmp_path) -> None:
    config = TopologyConfig(
        schema_version=EXPECTED_SCHEMA_VERSION,
        config_sha256="0" * 64,
        symmetric_predicates=frozenset(),
        canonical_predicates={
            "biolink:located_in": "biolink:location_of",
            "biolink:location_of": "biolink:located_in",
        },
    )
    with pytest.raises(ValueError, match="bidirectional"):
        TopologyConfig(
            schema_version=EXPECTED_SCHEMA_VERSION,
            config_sha256="0" * 64,
            symmetric_predicates=frozenset(),
            canonical_predicates={
                "biolink:located_in": "biolink:location_of",
                "biolink:location_of": "biolink:part_of",
            },
        )
    assert config.swap_pairs() == (("biolink:location_of", "biolink:located_in"),)
