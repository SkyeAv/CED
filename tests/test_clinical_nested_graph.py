from __future__ import annotations

import importlib
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq
import pytest
from test_clinical_query_graph import _fixture_graph

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.model.clinical_nested import NestedRows, partition_id
from ced.model.clinical_profile import ClinicalStatement
from ced.model.clinical_query_graph import BackgroundSeeds, TargetedGraph, TargetedTriple, build_targeted_graphs


def _row(group_number: int, fold: int | None, *, split: str | None = None, qualifier: str = "{}") -> ClinicalStatement:
    group = f"CED:Family_{group_number}"
    return ClinicalStatement(
        group,
        split or ("cv" if fold is not None else "train_only"),
        group,
        "biolink:has_phenotype",
        f"HP:{group_number}",
        f"statement-{group_number}-{fold}",
        qualifiers_json=qualifier,
        fold=fold,
    )


def test_nested_reference_partitions_hold_out_whole_groups() -> None:
    cv = [_row(fold + 1, fold) for fold in range(5)]
    train_only = _row(6, None)
    rows = NestedRows.from_rows([*reversed(cv), train_only], 5)
    assert len(rows.exclusions) == 15
    assert rows.reference((0, 3)) == (train_only, cv[1], cv[2], cv[4])
    assert rows.reference((2,)) == (train_only, cv[0], cv[1], cv[3], cv[4])
    assert rows.evaluation(3) == (cv[3],)
    assert partition_id((3, 0)) == partition_id((0, 3)) == "0-3"
    for bad in ((), (1, 1), (5,), (0, 1, 2)):
        with pytest.raises(ValueError, match="held-out folds"):
            rows.reference(bad)


def test_nested_reference_rejects_leakage_and_missing_folds() -> None:
    cv = [_row(fold + 1, fold) for fold in range(3)]
    with pytest.raises(ValueError, match="span"):
        NestedRows.from_rows([*cv, _row(1, 1)], 3)
    with pytest.raises(ValueError, match="nonempty"):
        NestedRows.from_rows(cv[:2], 3)
    with pytest.raises(ValueError, match="non-test"):
        NestedRows.from_rows([*cv, _row(4, None, split="test")], 3)
    for key in ("biolink:population_context_qualifier", "biolink:original_population_context_qualifier"):
        with pytest.raises(ValueError, match="qualifier crosses"):
            NestedRows.from_rows([*cv[1:], _row(1, 0, qualifier=json.dumps({key: "CED:Family_2"}))], 3)
    original = _row(1, 0, qualifier='{"original_population_context_qualifier":"Family 2"}')
    assert NestedRows.from_rows([*cv[1:], original], 3).evaluation(0) == (original,)


@pytest.mark.parametrize(("fanout", "leaves"), [(1, ("HP:LEAF",)), (8, ("HP:LEAF", "HP:OTHER"))])
def test_focused_graph_keeps_only_bounded_existing_incidence(
    tmp_path: Path, fanout: int, leaves: tuple[str, ...]
) -> None:
    statements, topology, amalgam, exclusion = _fixture_graph(tmp_path)
    with duckdb.connect(config={"threads": "1"}) as db:
        db.read_parquet(str(amalgam / "vertices/vertices.parquet")).create_view("vertices")
        db.read_parquet(str(amalgam / "relations/subclass-of.parquet")).create_view("subclass")
        db.execute(
            "COPY (SELECT * FROM vertices UNION ALL SELECT 7,unhex(repeat('00',16)),'entity','HP:LEAF','leaf' "
            "UNION ALL SELECT 8,unhex(repeat('00',16)),'entity','HP:OTHER','other' "
            "UNION ALL SELECT 9,unhex(repeat('00',16)),'entity','HP:HUB','hub') TO ? (FORMAT PARQUET)",
            [str(tmp_path / "vertices.parquet")],
        )
        db.execute(
            "COPY (SELECT * FROM subclass UNION ALL SELECT 1,101,7 UNION ALL SELECT 1,101,8 "
            "UNION ALL SELECT 1,101,9 UNION ALL SELECT 7,101,9 UNION ALL SELECT 8,101,9 UNION ALL SELECT 9,101,6) "
            "TO ? (FORMAT PARQUET)",
            [str(tmp_path / "subclass-of.parquet")],
        )
    manifest_path = amalgam / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name in ("vertices/vertices.parquet", "relations/subclass-of.parquet"):
        path = amalgam / name
        (tmp_path / path.name).replace(path)
        manifest["compact"]["sha256"][name] = sha256_file(path)
        manifest["compact"]["row_counts"][name] = pq.read_metadata(path).num_rows
    manifest_path.write_text(json.dumps(manifest))

    base, limited = build_targeted_graphs(
        statements,
        topology,
        exclusion,
        {0: BackgroundSeeds(("CED:MUT", "HP:A", "HP:B"), ("MONDO:Q",), ("DRUG:T",))},
        amalgam_root=amalgam,
        amalgam_manifest_sha256=sha256_file(manifest_path),
        amalgam_relations=("subclass-of", "disease-feature", "treated-by"),
        predicate_overrides={"subclass-of": "biolink:subclass_of"},
        denied_sources=("ced", "clinical-trials"),
        denied_endpoints=("MONDO:CED",),
        denied_resources=("infores:ced",),
        snapshot_predicates=("biolink:related_to", "biolink:treats", "biolink:affects"),
        treatment_ids=("DRUG:T", "DRUG:INACTIVE"),
        mutation_ids=("CED:MUT",),
        curated_exon_table="src/ced/graphs/tables/families/mutation-overview.yaml",
        max_intermediate_degree=3,
        max_triples=100,
        focus_fanout=fanout,
    )[0]
    assert base.seeds == limited.seeds
    assert base.coverage("DRUG:T") == limited.coverage("DRUG:T") == 0
    assert ("HP:A", "biolink:related_to", "HP:B", "external") in base.triples
    assert ("HP:A", "biolink:subclass_of", "HP:PARENT", "amalgam") in base.triples
    assert ("CED:MUT", "biolink:located_in", "CED:EXON1", "ced") in base.triples
    assert "HP:HUB" not in limited.nodes
    assert set(limited.triples) - set(base.triples) == {
        ("HP:A", "biolink:subclass_of", leaf, "amalgam") for leaf in leaves
    }
    assert limited.stats["candidate_leaf_additions"] == len(leaves)


@pytest.mark.parametrize(
    ("additional", "declared_count", "matches"),
    [
        (("HP:A", "biolink:subclass_of", "HP:NEW", "amalgam"), 1, True),
        (("HP:A", "biolink:subclass_of", "HP:NEW", "amalgam"), 2, False),
        (("HP:A", "biolink:subclass_of", "HP:NEW", "snapshot"), 1, False),
        (("HP:A", "AMALGAM:responds-to", "HP:NEW", "amalgam"), 1, False),
    ],
)
def test_verify_rejects_inconsistent_or_forbidden_graph_additions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    additional: TargetedTriple,
    declared_count: int,
    matches: bool,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("build_clinical_nested_graphs")
    partitions = {partition_id(held): held for width in (1, 2) for held in combinations(range(3), width)}
    records: dict[str, Any] = {}
    groups = {key: ["CED:Family_1"] for key in partitions}
    registration = {
        "protocol": module.GRAPH_PROTOCOL,
        "split_id": "split-test",
        "test_consulted": False,
        "config": {"candidate_catalog_sha256": "catalog-test", "candidate_fanout": 1},
        "cv_folds": 3,
        "partitions": partitions,
        "reference_groups": groups,
    }
    atomic_write_json(tmp_path / "registration.json", registration)
    atomic_write_json(tmp_path / "coverage-rows.json", {})
    for key, held in partitions.items():
        views: dict[str, Any] = {}
        records[key] = {"excluded": held, "reference_groups": groups[key], "views": views}
        for name in module.VIEWS:
            graph = TargetedGraph(
                ("HP:A",),
                (additional,) if name == "expanded" else (),
                {"candidate_leaf_additions": declared_count if name == "expanded" else 0},
            )
            path = tmp_path / f"{key}-{name}.json"
            graph.write(path)
            views[name] = {
                "seeds": graph.seeds,
                "sha256": sha256_file(path),
                "graph_sha256": graph.digest,
                "directed_source_triples": len(graph.triples),
            }
    atomic_write_json(
        tmp_path / "coverage.json",
        {
            "protocol": module.GRAPH_PROTOCOL,
            "registration_sha256": sha256_file(tmp_path / "registration.json"),
            "coverage_rows_sha256": sha256_file(tmp_path / "coverage-rows.json"),
            "split_id": "split-test",
            "test_consulted": False,
            "test_statement_rows_read": 0,
            "candidate_catalog_sha256": "catalog-test",
            "candidate_counts": {"phenotype": 1, "mutation": 1},
            "partitions": records,
        },
    )
    if matches:
        assert module.verify(tmp_path)["split_id"] == "split-test"
    else:
        with pytest.raises(ValueError, match="invalid matched graph views"):
            module.verify(tmp_path)
