from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ced.acquisition.base import sha256_file
from ced.kg.adapters.tablassert import TablassertAdapter
from ced.kg.curation_audit import (
    HpoRecord,
    PhenotypeSlot,
    PhenotypeUse,
    audit_phenotypes,
    curated_phenotype_slots,
    read_cached_hpo_labels,
    read_snapshot_phenotypes,
)

SOURCE = "https://example.org/hpo-release/1/"
SLOT = PhenotypeSlot("tables/phenotypes.yaml", "1", "object")


def test_only_exact_labels_or_explicit_exact_synonyms_are_proposed() -> None:
    evidence = [HpoRecord("HP:0000001", "Narrow example", 2, ("Precise alias",))]
    uses = [
        PhenotypeUse(SLOT, "biolink:has_phenotype", identifier, text, status)
        for identifier, text, status in [
            ("CED:a", " NARROW\tExample  ", "unresolved_local"),
            ("CED:b", "precise alias", "unresolved_local"),
            ("CED:c", "Narrower example", "unresolved_local"),
            ("CED:d", "Precise-alias", "unresolved_local"),
            ("UMLS:1", "Narrow example", "fullmap"),
        ]
    ]
    rows = audit_phenotypes(uses, evidence, source_url=SOURCE)
    by_id = {row["entity_id"]: row for row in rows}
    assert by_id["CED:a"]["proposal"] == {
        "ced_local_id": "CED:a",
        "hp_id": "HP:0000001",
        "match_basis": "label",
        "evidence": {
            "label": "Narrow example",
            "matched_text": "Narrow example",
            "term_url": "https://purl.obolibrary.org/obo/HP_0000001",
            "source_url": SOURCE,
            "record_line": 2,
        },
    }
    alias = by_id["CED:b"]["proposal"]
    assert alias is not None
    assert alias["match_basis"] == "exact_synonym"
    assert alias["evidence"]["matched_text"] == "Precise alias"
    assert by_id["CED:c"]["status"] == by_id["CED:d"]["status"] == "unresolved"
    assert by_id["CED:c"]["proposal"] is by_id["CED:d"]["proposal"] is None
    assert by_id["UMLS:1"]["status"] == "resolved"
    assert by_id["UMLS:1"]["proposal"] is None
    assert by_id["CED:a"]["labels"] == [" NARROW\tExample  "]
    assert audit_phenotypes(list(reversed(uses)), evidence, source_url=SOURCE) == rows


def test_ambiguous_synonym_and_disagreeing_local_labels_remain_unresolved() -> None:
    terms = [
        HpoRecord("HP:0000001", "Shared", 1, ("Other",)),
        HpoRecord("HP:0000002", "Distinct", 2, ("Shared",)),
    ]
    observations = [PhenotypeUse(SLOT, "biolink:has_phenotype", "CED:ambiguous", "shared", "unresolved_local")]
    observations += [
        PhenotypeUse(SLOT, "biolink:has_phenotype", "CED:disagree", label, "unresolved_local")
        for label in ("Distinct", "Unmatched")
    ]
    rows = audit_phenotypes(observations, terms, source_url=SOURCE)
    assert [(row["status"], row["proposal"]) for row in rows] == [("unresolved", None)] * 2
    assert rows[0]["reason"] == "ambiguous_exact_match"
    assert rows[1]["reason"] == "conflicting_or_unmatched_source_labels"
    assert rows[0]["exact_candidate_ids"] == ["HP:0000001", "HP:0000002"]


def test_duplicate_labels_and_invalid_local_mapping_status_fail_closed() -> None:
    terms = [HpoRecord("HP:0000001", "Shared", 1), HpoRecord("HP:0000002", "Shared", 2)]
    observations = [PhenotypeUse(SLOT, "biolink:has_phenotype", "CED:duplicate", "shared", "unresolved_local")]
    rows = audit_phenotypes(observations, terms, source_url=SOURCE)
    assert rows[0]["reason"] == "ambiguous_exact_match"
    assert rows[0]["exact_candidate_ids"] == ["HP:0000001", "HP:0000002"]
    assert rows[0]["proposal"] is None
    invalid = [PhenotypeUse(SLOT, "biolink:has_phenotype", "CED:invalid", "Shared", "fullmap")]
    with pytest.raises(ValueError, match="unexpected local phenotype mapping status"):
        audit_phenotypes(invalid, terms, source_url=SOURCE)


def test_curated_slots_include_has_phenotype_subject_without_category_hint() -> None:
    annotations = [
        SimpleNamespace(annotation=name, encoding=value)
        for name, value in {
            "ced_original_predicate": "has_phenotype",
            "ced_source_config": SLOT.table,
            "ced_section_index": SLOT.section,
        }.items()
    ]
    statement = SimpleNamespace(
        subject=SimpleNamespace(prioritize=[], method="value", encoding="Phenotype subject"),
        object=SimpleNamespace(prioritize=[], method="value", encoding="Disease object"),
    )
    section = SimpleNamespace(tcode=SimpleNamespace(annotations=annotations, statement=statement))
    adapter = cast(TablassertAdapter, SimpleNamespace(sections=lambda: (None, [section])))
    slots = curated_phenotype_slots(adapter)
    subject = PhenotypeSlot(SLOT.table, SLOT.section, "subject")
    object_slot = PhenotypeSlot(SLOT.table, SLOT.section, "object")
    assert slots == {subject: "Phenotype subject", object_slot: "Disease object"}


def test_cached_kgx_does_not_promote_xrefs_or_unscoped_synonyms(tmp_path: Path) -> None:
    data = tmp_path / "nodes.jsonl"
    data.write_text(
        "\n".join(
            map(
                json.dumps,
                [
                    {"id": "MONDO:1", "name": "Cross reference only", "equivalent_identifiers": ["HP:0000003"]},
                    {"id": "HP:0000001", "name": "Direct label", "synonyms": ["Unscoped alias"]},
                    {"id": "HP:0000002", "name": "Obsolete label", "deprecated": True},
                ],
            )
        )
        + "\n",
        encoding="utf-8",
    )
    records = read_cached_hpo_labels(data, sha256_file(data))
    assert records == [HpoRecord("HP:0000001", "Direct label", 2)]
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_cached_hpo_labels(data, "0" * 64)


def _snapshot(path: Path) -> None:
    (path / "nodes").mkdir()
    (path / "statements").mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": "CED:a", "categories": ["biolink:PhenotypicFeature"], "source_ids": ["ced"]},
                {"id": "CED:b", "categories": ["biolink:PhenotypicFeature"], "source_ids": ["ced"]},
                {"id": "CED:other", "categories": ["biolink:PhenotypicFeature"], "source_ids": ["other"]},
            ]
        ),
        path / "nodes/data.parquet",
    )
    rows = []
    for section, predicate, obj, label in [
        ("1", "biolink:has_phenotype", "CED:a", "A label"),
        ("2", "biolink:applied_to_treat", "CED:b", "Treatment indication"),
        ("3", "biolink:location_of", "CED:country", "A place"),
    ]:
        rows.append(
            {
                "source_id": "ced",
                "predicate": predicate,
                "subject": "CED:group",
                "object": obj,
                "attributes_json": json.dumps(
                    {
                        "ced_section_index": section,
                        "ced_source_config": SLOT.table,
                        "original_object": label,
                        "object_mapping_status": "unresolved_local",
                    }
                ),
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), path / "statements/data.parquet")


def test_snapshot_reconciles_curated_sections_and_includes_indications(tmp_path: Path) -> None:
    _snapshot(tmp_path)
    observations = read_snapshot_phenotypes(tmp_path, {SLOT: "A label"})
    assert [use.entity_id for use in observations] == ["CED:a", "CED:b"]
    assert observations[1].predicate == "biolink:applied_to_treat"
    assert observations[1].slot.section == "2"
    with pytest.raises(ValueError, match="missing curated phenotype slots"):
        read_snapshot_phenotypes(tmp_path, {SLOT: "A label", PhenotypeSlot(SLOT.table, "9", "object"): "Missing"})
    with pytest.raises(ValueError, match="label mismatch"):
        read_snapshot_phenotypes(tmp_path, {SLOT: "Different label"})
    subject = PhenotypeSlot(SLOT.table, "1", "subject")
    with pytest.raises(ValueError, match="missing CED phenotype lineage"):
        read_snapshot_phenotypes(tmp_path, {subject: "Missing subject lineage"})
