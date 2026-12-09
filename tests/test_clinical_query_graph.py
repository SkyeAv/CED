from __future__ import annotations

import json
import uuid
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import pytest

from ced.acquisition.base import sha256_file
from ced.model.clinical_background import ClinicalExclusion
from ced.model.clinical_profile import ClinicalStatement, ProfileTarget, reference_rows
from ced.model.clinical_query_graph import (
    BackgroundSeeds,
    EventNormalizer,
    TargetedGraph,
    adjacency,
    build_statement_events,
    build_targeted_graphs,
    fold_seeds,
    treatment_dropout_mask,
    two_hop,
)


def _fixture_graph(tmp_path: Path) -> tuple[Path, Path, Path, ClinicalExclusion]:
    statements = tmp_path / "statements"
    statements.mkdir()
    topology = tmp_path / "topology.parquet"
    with duckdb.connect(config={"threads": "1"}) as db:
        db.execute(
            "CREATE TABLE edges(id VARCHAR, source_id VARCHAR, subject VARCHAR, predicate VARCHAR, object VARCHAR, sources_json VARCHAR DEFAULT '[]')"
        )
        rows = [
            ("clinical", "ced", "CED:Family_1", "biolink:has_phenotype", "HP:A"),
            ("copy", "external", "CED:Family_1", "biolink:has_phenotype", "HP:A"),
            ("copy-external-ends", "external", "HP:A", "biolink:related_to", "GENE:EXCLUDED"),
            ("clinical-external-ends", "ced", "HP:A", "biolink:related_to", "GENE:EXCLUDED"),
            ("dangling", "external", "HP:A", "biolink:related_to", "GENE:DANGLING"),
            ("non-query-drug", "external", "HP:A", "biolink:treats", "DRUG:INACTIVE"),
            ("local-annotation", "ced", "CED:MUT", "biolink:located_in", "CED:EXON1"),
            ("group-annotation-copy", "ced", "CED:MUT", "biolink:located_in", "CED:EXON2"),
            ("direct-a", "external", "HP:A", "biolink:related_to", "GENE:X"),
            ("direct-b", "external", "HP:B", "biolink:related_to", "GENE:X"),
            ("connect", "external", "GENE:X", "biolink:interacts_with", "GENE:Y"),
            ("second", "external", "GENE:Y", "biolink:related_to", "HP:B"),
            ("hub-a", "external", "HP:A", "biolink:related_to", "HUB:1"),
            ("hub-b", "external", "HUB:1", "biolink:related_to", "HP:B"),
            ("hub-c", "external", "HUB:1", "biolink:related_to", "HP:C"),
            ("treatment-context", "external", "DRUG:T", "biolink:treats", "MONDO:Q"),
            ("treatment-expansion", "external", "DRUG:T", "biolink:affects", "GENE:Z"),
            ("seed-seed", "external", "HP:A", "biolink:related_to", "HP:B"),
            ("denied", "external", "HP:A", "biolink:related_to", "MONDO:CED"),
        ]
        db.executemany("INSERT INTO edges VALUES (?, ?, ?, ?, ?, '[]')", rows)
        db.execute("ALTER TABLE edges ADD COLUMN attributes_json VARCHAR DEFAULT '{}'")
        db.execute("ALTER TABLE edges ADD COLUMN qualifiers_json VARCHAR DEFAULT '{}'")
        db.execute(
            "UPDATE edges SET attributes_json=? WHERE id IN ('local-annotation','group-annotation-copy')",
            [json.dumps({"ced_source_config": "src/ced/graphs/tables/families/mutation-overview.yaml"})],
        )
        db.execute(
            "UPDATE edges SET qualifiers_json=? WHERE id='group-annotation-copy'",
            [json.dumps({"population_context_qualifier": "CED:Family_1"})],
        )
        db.execute("COPY edges TO ? (FORMAT PARQUET)", [str(statements / "data.parquet")])
        db.execute(
            "COPY (SELECT 0::BIGINT AS index, 'clinical' AS statement_id UNION ALL SELECT 1, 'clinical-external-ends') TO ? (FORMAT PARQUET)",
            [str(topology)],
        )
    amalgam = tmp_path / "amalgam"
    (amalgam / "relations").mkdir(parents=True)
    (amalgam / "vertices").mkdir()
    entities = ["HP:A", "HP:PARENT", "HP:B", "MONDO:CED", "DRUG:T", "GENE:Q"]
    vertices = [(index, uuid.UUID(int=index).bytes, "entity", key, key) for index, key in enumerate(entities, 1)]
    relations = [
        (1, 101, 2),  # HP:A subclass HP:PARENT
        (2, 101, 3),  # HP:PARENT subclass HP:B
        (1, 116, 4),  # denied direct CED endpoint
        (6, 119, 5),  # treatment expansion to non-seed GENE:Q is forbidden
    ]
    files = {
        "vertices/vertices.parquet": "SELECT * FROM vertices",
        "relations/subclass-of.parquet": "SELECT * FROM relations WHERE PREDICATE_ID=101",
        "relations/disease-feature.parquet": "SELECT * FROM relations WHERE PREDICATE_ID=116",
        "relations/treated-by.parquet": "SELECT * FROM relations WHERE PREDICATE_ID=119",
    }
    with duckdb.connect(config={"threads": "1"}) as db:
        db.execute("CREATE TABLE vertices(ID INTEGER, VERTEX_ID BLOB, KIND VARCHAR, KEY VARCHAR, NAME VARCHAR)")
        db.executemany("INSERT INTO vertices VALUES (?, ?, ?, ?, ?)", vertices)
        db.execute("CREATE TABLE relations(SUBJECT_ID INTEGER, PREDICATE_ID INTEGER, OBJECT_ID INTEGER)")
        db.executemany("INSERT INTO relations VALUES (?, ?, ?)", relations)
        hashes = {}
        counts = {}
        for name, query in files.items():
            path = amalgam / name
            db.execute(f"COPY ({query}) TO ? (FORMAT PARQUET)", [str(path)])
            hashes[name] = sha256_file(path)
            counts[name] = pq.read_metadata(path).num_rows
    manifest = {
        "schema_version": 1,
        "encoding": "global-int32-uuid-binary16-zstd9",
        "lossless": True,
        "compact": {"sha256": hashes, "row_counts": counts},
    }
    (amalgam / "manifest.json").write_text(json.dumps(manifest))
    exclusion = ClinicalExclusion("dataset", "snapshot", 1, sha256_file(topology), "a" * 64, (0, 1))
    return statements / "*.parquet", topology, amalgam, exclusion


def test_targeted_graph_excludes_clinical_copies_and_limits_expansion(tmp_path: Path) -> None:
    statements, topology, amalgam, exclusion = _fixture_graph(tmp_path)
    only_amalgam, graph = build_targeted_graphs(
        statements,
        topology,
        exclusion,
        {0: BackgroundSeeds(("CED:MUT", "HP:A", "HP:B", "HP:C"), ("MONDO:Q", "GENE:EXCLUDED"), ("DRUG:T",))},
        amalgam_root=amalgam,
        amalgam_manifest_sha256=sha256_file(amalgam / "manifest.json"),
        amalgam_relations=("subclass-of", "disease-feature", "treated-by"),
        predicate_overrides={"subclass-of": "biolink:subclass_of"},
        denied_sources=("ced", "clinical-trials"),
        denied_endpoints=("MONDO:CED",),
        denied_resources=("infores:ced",),
        snapshot_predicates=("biolink:related_to", "biolink:treats", "biolink:affects"),
        treatment_ids=("DRUG:T", "DRUG:INACTIVE"),
        mutation_ids=("CED:MUT",),
        curated_exon_table="src/ced/graphs/tables/families/mutation-overview.yaml",
        max_intermediate_degree=2,
        max_triples=100,
    )[0]
    triples = set(graph.triples)
    assert {"CED:Family_1", "GENE:DANGLING", "DRUG:INACTIVE", "CED:EXON2"}.isdisjoint(graph.nodes)
    assert ("HP:A", "biolink:related_to", "GENE:EXCLUDED", "external") not in triples
    assert ("CED:MUT", "biolink:located_in", "CED:EXON1", "ced") in only_amalgam.triples
    assert set(only_amalgam.triples) < triples
    assert two_hop(adjacency(only_amalgam.triples), "HP:A") == {"HP:PARENT", "HP:B"}
    assert ("HP:A", "biolink:related_to", "HP:B", "external") in triples
    assert ("DRUG:T", "biolink:treats", "MONDO:Q", "external") in triples
    assert not any(edge[:3] == ("DRUG:T", "biolink:affects", "GENE:Z") for edge in triples)
    assert not any("HUB:1" in edge[:3] for edge in triples)
    assert ("HP:A", "biolink:subclass_of", "HP:PARENT", "amalgam") in triples
    assert ("HP:PARENT", "biolink:subclass_of", "HP:B", "amalgam") in triples
    assert not any("MONDO:CED" in edge[:3] for edge in triples)
    assert graph.coverage("HP:A") > 0
    assert graph.coverage("HP:MISSING") == 0
    assert graph.stats["clinical_statement_ids_matched"] == 2
    assert graph.stats["source_counts"]["amalgam"] == 2
    path = tmp_path / "graph.json"
    graph.write(path)
    assert TargetedGraph.read(path, expected_seeds=graph.seeds) == graph
    assert all(not seed.startswith("statement:") for seed in graph.seeds)


def test_fold_seeds_and_graph_tamper_guards(tmp_path: Path) -> None:
    rows = [
        ClinicalStatement("CED:Family_1", "cv", "CED:Family_1", "biolink:has_phenotype", "HP:TRAIN", "train", fold=0),
        ClinicalStatement("CED:Family_2", "cv", "CED:Family_2", "biolink:has_phenotype", "HP:HELD", "held", fold=1),
        ClinicalStatement("CED:Family_1", "cv", "MONDO:CED", "biolink:affects", "CED:Family_1", "membership", fold=0),
        ClinicalStatement(
            "",
            "cv",
            "CHEBI:T",
            "biolink:applied_to_treat",
            "MONDO:D",
            "drug",
            qualifiers_json=json.dumps({"population_context_qualifier": "CED:Family_1"}),
            fold=0,
        ),
    ]
    seeds = fold_seeds(
        reference_rows(rows, train_split=None, fold=1), ("HP:TRAIN", "HP:HELD"), ("CHEBI:T",), ("MONDO:D",)
    )
    assert "HP:TRAIN" in seeds.context
    assert "HP:HELD" not in seeds.context
    assert seeds.treatments == ("CHEBI:T",)
    assert "MONDO:D" not in seeds.identifiers
    assert not any(value.startswith("CED:Family_") for value in seeds.identifiers)
    graph = TargetedGraph(("HP:TRAIN",), (), {})
    path = tmp_path / "tamper.json"
    graph.write(path)
    with pytest.raises(ValueError, match="checksum or seeds"):
        TargetedGraph.read(path, expected_seeds=("HP:OTHER",))
    data = json.loads(path.read_text())
    data["graph_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum or seeds"):
        TargetedGraph.read(path, expected_seeds=graph.seeds)


def test_statement_events_are_strictly_masked_and_treatment_aware() -> None:
    target = ProfileTarget("CED:Family_1", "cv", "phenotype", "HP:TARGET", ("biolink:has_phenotype",), 1)
    rows = [
        ClinicalStatement(
            "CED:Family_1",
            "cv",
            "CED:Family_1",
            "biolink:has_phenotype",
            "HP:TARGET",
            "target",
            fold=1,
        ),
        ClinicalStatement(
            "CED:Family_1",
            "cv",
            "HP:TARGET",
            "biolink:located_in",
            "UMLS:X",
            "alternate-target-copy",
            fold=1,
        ),
        ClinicalStatement(
            "CED:Family_1",
            "cv",
            "CED:Family_1",
            "biolink:has_phenotype",
            "HP:ZERO",
            "absence",
            attributes_json=json.dumps({"effect_size": 0, "effect_type": "fraction_of_affected", "study_size": 12}),
            fold=1,
        ),
        ClinicalStatement(
            "CED:Family_1",
            "cv",
            "CED:Family_1",
            "biolink:has_phenotype",
            "HP:VISIBLE",
            "visible",
            attributes_json=json.dumps(
                {
                    "effect_size": 0.5,
                    "effect_type": "odds_ratio",
                    "has_supporting_studies": {
                        "PMCID:PMC1": {"study_size": 12, "has_study_results": [{"description": "number_of_cases=6.0"}]}
                    },
                }
            ),
            fold=1,
        ),
        ClinicalStatement(
            "",
            "cv",
            "CHEBI:T",
            "biolink:applied_to_treat",
            "DOID:4997",
            "treatment",
            qualifiers_json=json.dumps({"population_context_qualifier": "CED:Family_1"}),
            fold=1,
        ),
    ]
    events = build_statement_events(rows, target, feature_width=64)
    assert {event.statement_id for event in events} == {"absence", "visible", "treatment"}
    assert not any("HP:TARGET" in event.endpoints for event in events)
    absence = next(event for event in events if event.statement_id == "absence")
    visible = next(event for event in events if event.statement_id == "visible")
    treatment = next(event for event in events if event.statement_id == "treatment")
    assert absence.absence
    assert not visible.absence
    assert treatment.is_treatment
    assert not visible.is_treatment
    assert visible.reliability > treatment.reliability
    assert visible.numeric[2:] == (6.0, 0.5)
    assert len(visible.features) == 64
    assert visible.features != absence.features
    assert all(event.endpoints for event in events)
    normalizer = EventNormalizer.fit([visible])
    transformed = normalizer.transform(visible.numeric)
    assert len(transformed) == 2 * len(visible.numeric)
    first = treatment_dropout_mask(events, epoch=1, seed=7, probability=0.5)
    assert first == treatment_dropout_mask(events, epoch=1, seed=7, probability=0.5)
    assert all(keep for keep, event in zip(first, events, strict=True) if not event.is_treatment)
    assert treatment_dropout_mask(events, epoch=1, seed=7, probability=1.0) == tuple(
        not event.is_treatment for event in events
    )
    assert treatment_dropout_mask(events, epoch=2, seed=7, probability=0.0) == (True, True, True)


def test_statement_events_reject_test_rows_and_allow_empty_queries() -> None:
    target = ProfileTarget("g", "cv", "phenotype", "HP:T", ("biolink:has_phenotype",), 0)
    with pytest.raises(ValueError, match="final-test"):
        build_statement_events([ClinicalStatement("g", "test", "g", "biolink:has_phenotype", "HP:X", "x")], target)
    assert (
        build_statement_events(
            [ClinicalStatement("g", "cv", "g", "biolink:has_phenotype", "HP:T", "x", fold=0)], target
        )
        == ()
    )
