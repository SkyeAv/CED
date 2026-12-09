"""Source-bound two-hop background and masked statement events for grouped CV."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.models import duckdb_threads
from ced.kg.records import canonical_json
from ced.model.clinical_background import ClinicalExclusion
from ced.model.clinical_census import FRACTION_EFFECT_TYPES, numeric_attribute, statement_study_size
from ced.model.clinical_profile import (
    ABSENCE_PREDICATES,
    CLINICAL_GROUP_PATTERN,
    REFERENCE_SPLITS,
    ClinicalStatement,
    ProfileTarget,
    clinical_group_statements,
    qualifier_items,
    statement_is_masked,
)
from ced.model.topology import load_topology_config

type TargetedTriple = tuple[str, str, str, str]
TREATMENT_PREDICATES = frozenset(
    {"biolink:applied_to_treat", "biolink:treats", "biolink:treated_by", "biolink:contraindicated_in"}
)
_BACKGROUND_BLOCKED_CATEGORIES = (
    "biolink:Drug",
    "biolink:SmallMolecule",
    "biolink:ChemicalEntity",
    "biolink:ChemicalMixture",
    "biolink:Treatment",
    "biolink:Pathway",
)
FOCUS_BLOCKED_PREDICATES = TREATMENT_PREDICATES | {"AMALGAM:treated-by", "AMALGAM:responds-to", "AMALGAM:avoided"}
FOCUS_BLOCKED_PREFIXES = r"^(CHEBI|CHEMBL[.]COMPOUND|DRUGBANK|GO|GTOPDB|KEGG[.]PATHWAY|PUBCHEM[.]COMPOUND|REACT|UNII):"
_EVENT_CASE_COUNT = re.compile(r"(?:^|; )number_of_cases=([0-9]+(?:\.[0-9]+)?)(?:;|$)")


@dataclass(frozen=True)
class TargetedGraph:
    seeds: tuple[str, ...]
    triples: tuple[TargetedTriple, ...]
    stats: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.seeds or tuple(sorted(set(self.seeds))) != self.seeds or not all(self.seeds):
            raise ValueError("targeted graph seeds must be nonempty, sorted, and unique")
        if any(seed.startswith("statement:") or CLINICAL_GROUP_PATTERN.fullmatch(seed) for seed in self.seeds):
            raise ValueError("clinical group identities and statement events cannot be background seeds")
        if self.triples != tuple(sorted(set(self.triples))) or any(
            len(edge) != 4 or not all(edge) or edge[0] == edge[2] for edge in self.triples
        ):
            raise ValueError("targeted graph triples must be unique sorted directed source records")

    @property
    def digest(self) -> str:
        return hashlib.sha256(canonical_json((self.seeds, self.triples)).encode()).hexdigest()

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.seeds) | set(self.degrees)))

    @property
    def degrees(self) -> Counter[str]:
        return Counter(node for s, _, o, _ in self.triples for node in (s, o))

    def coverage(self, identifier: str) -> int:
        return self.degrees[identifier]

    def write(self, path: Path) -> None:
        atomic_write_json(
            path,
            {
                "protocol": "clinical_targeted_query_graph_v1",
                "seeds": self.seeds,
                "triples": self.triples,
                "stats": self.stats,
                "graph_sha256": self.digest,
            },
        )

    @classmethod
    def read(cls, path: Path, *, expected_seeds: Sequence[str]) -> TargetedGraph:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("protocol") != "clinical_targeted_query_graph_v1":
            raise ValueError("unsupported targeted graph protocol")
        graph = cls(tuple(data["seeds"]), tuple(tuple(edge) for edge in data["triples"]), data["stats"])
        if graph.seeds != tuple(expected_seeds) or graph.digest != data.get("graph_sha256"):
            raise ValueError("targeted graph checksum or seeds differ")
        return graph


@dataclass(frozen=True)
class BackgroundSeeds:
    targets: tuple[str, ...]
    context: tuple[str, ...]
    treatments: tuple[str, ...] = ()

    @property
    def identifiers(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.targets) | set(self.context) | set(self.treatments)))


def fold_seeds(
    train: Sequence[ClinicalStatement],
    target_catalog: Collection[str],
    treatments: Collection[str],
    denied: Collection[str],
) -> BackgroundSeeds:
    """Use fold-training endpoints, excluding group identities and disease/administrative anchors."""
    if any(row.split not in REFERENCE_SPLITS for row in train):
        raise ValueError("background seeds require training reference rows")
    context = {
        endpoint
        for row in train
        for endpoint in (row.subject, row.object)
        if row.predicate != "biolink:affects"
        and endpoint not in denied
        and not CLINICAL_GROUP_PATTERN.fullmatch(endpoint)
    }
    active = context & set(treatments)
    return BackgroundSeeds(tuple(sorted(target_catalog)), tuple(sorted(context - active)), tuple(sorted(active)))


def _amalgam_files(root: Path, expected_sha256: str, relations: Sequence[str]) -> dict[str, Path]:
    manifest_path = root / "manifest.json"
    if sha256_file(manifest_path) != expected_sha256:
        raise ValueError("Amalgam manifest checksum differs")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != 1
        or manifest.get("encoding") != "global-int32-uuid-binary16-zstd9"
        or manifest.get("lossless") is not True
    ):
        raise ValueError("Amalgam compact manifest is not validated as lossless")
    hashes, counts = manifest["compact"]["sha256"], manifest["compact"]["row_counts"]
    if set(hashes) != set(counts):
        raise ValueError("Amalgam inventory hashes/counts disagree")
    if (
        not relations
        or len(set(relations)) != len(relations)
        or any(not re.fullmatch(r"[a-z-]+", p) for p in relations)
    ):
        raise ValueError("Amalgam relation names must be explicit and unique")
    files = {
        "vertices": root / "vertices/vertices.parquet",
        **{name: root / f"relations/{name}.parquet" for name in relations},
    }
    for path in files.values():
        key = path.relative_to(root).as_posix()
        if sha256_file(path) != hashes.get(key) or pq.read_metadata(path).num_rows != counts[key]:
            raise ValueError(f"Amalgam artifact checksum or row count differs: {key}")
    return files


def _values(db: duckdb.DuckDBPyConnection, table: str, values: Collection[str]) -> None:
    db.execute(f"CREATE OR REPLACE TEMP TABLE {table} AS SELECT unnest(?::VARCHAR[]) AS id", [sorted(set(values))])


def _materialize_background(
    db: duckdb.DuckDBPyConnection,
    statements: Path,
    topology: Path,
    exclusion: ClinicalExclusion,
    files: Mapping[str, Path],
    overrides: Mapping[str, str],
    snapshot_nodes: Path | None,
    *,
    denied_sources: Sequence[str],
    denied_endpoints: Sequence[str],
    denied_resources: Sequence[str],
    snapshot_predicates: Collection[str],
    treatment_ids: Collection[str],
    mutation_ids: Collection[str],
    curated_exon_table: str | None,
    focus: bool,
) -> tuple[int, int, int]:
    db.read_parquet(str(statements)).create_view("snapshot_edges")
    db.execute(
        "CREATE TEMP TABLE excluded_ids AS SELECT DISTINCT statement_id FROM read_parquet(?) "
        "WHERE index IN (SELECT unnest(?))",
        [str(topology), list(exclusion.statement_ids)],
    )
    resolved = db.execute("SELECT count(*) FROM excluded_ids").fetchone()
    matched = db.execute("SELECT count(*) FROM snapshot_edges SEMI JOIN excluded_ids ON id=statement_id").fetchone()
    if resolved != (exclusion.statement_count,) or matched != resolved:
        raise ValueError("clinical statement indices must resolve to unique snapshot rows")
    key = load_topology_config().group_sql("subject", "predicate", "object")
    db.execute(
        f"CREATE TEMP TABLE forbidden AS SELECT DISTINCT {key} AS key FROM snapshot_edges SEMI JOIN excluded_ids ON id=statement_id"
    )
    _values(db, "denied", denied_endpoints)
    _values(db, "treatments", treatment_ids)
    _values(db, "mutations", mutation_ids)
    if snapshot_nodes is not None:
        # Non-catalog chemicals cannot act as general-purpose bridge nodes either.
        db.read_parquet(str(snapshot_nodes)).create_view("snapshot_nodes")
        db.execute(
            """INSERT INTO treatments SELECT id FROM snapshot_nodes
            WHERE list_has_any(categories, ['biolink:Drug','biolink:SmallMolecule','biolink:ChemicalEntity'])
              AND id NOT IN (SELECT id FROM treatments)"""
        )
    db.execute(
        """CREATE TEMP TABLE source_edges AS
        SELECT subject,predicate,object,source_id FROM snapshot_edges e
        WHERE source_id NOT IN (SELECT unnest(?)) AND predicate IN (SELECT unnest(?))
          AND subject NOT LIKE 'CED:%' AND object NOT LIKE 'CED:%'
          AND NOT EXISTS (SELECT 1 FROM unnest(json_extract(e.sources_json, '$[*].resource_id')) r(value)
                          WHERE json_extract_string(value, '$') IN (SELECT unnest(?)))""",
        [list(denied_sources), sorted(snapshot_predicates), list(denied_resources)],
    )
    exon_count = 0
    if curated_exon_table is not None:
        # Only intrinsic, unqualified variant-to-exon descriptors; never the adjacent disease/variant rows.
        before_row = db.execute("SELECT count(*) FROM source_edges").fetchone()
        if before_row is None:
            raise ValueError("missing source-edge count")
        before = before_row[0]
        db.execute(
            """INSERT INTO source_edges SELECT subject,predicate,object,source_id FROM snapshot_edges
            WHERE source_id='ced' AND predicate='biolink:located_in' AND subject LIKE 'CED:%'
              AND object LIKE 'CED:%' AND NOT regexp_matches(object, '^CED:(Family_|Case_Report_)')
              AND json_extract_string(attributes_json, '$.ced_source_config')=?
              AND NOT regexp_matches(coalesce(qualifiers_json, '{}'), 'population_context|CED:(Family_|Case_Report_)')
              AND id NOT IN (SELECT statement_id FROM excluded_ids)""",
            [curated_exon_table],
        )
        after_row = db.execute("SELECT count(*) FROM source_edges").fetchone()
        if after_row is None:
            raise ValueError("missing intrinsic-exon count")
        exon_count = after_row[0] - before
        if exon_count == 0:
            raise ValueError("curated mutation-to-exon exception matched no snapshot rows")
    db.read_parquet(str(files["vertices"])).create_view("vertices")
    # Data paths are parsed by DuckDB's relation API rather than interpolated into SQL literals.
    for index, (relation, path) in enumerate(sorted(files.items())):
        if relation == "vertices":
            continue
        db.read_parquet(str(path)).create_view(f"links_{index}")
        predicate = overrides.get(relation, f"AMALGAM:{relation}")
        db.execute(
            f"""INSERT INTO source_edges SELECT s.KEY, ?, o.KEY, 'amalgam' FROM links_{index} r
            JOIN vertices s ON r.SUBJECT_ID=s.ID JOIN vertices o ON r.OBJECT_ID=o.ID
            WHERE s.KIND='entity' AND o.KIND='entity' AND s.KEY NOT LIKE 'CED:%' AND o.KEY NOT LIKE 'CED:%'""",
            [predicate],
        )
    if focus:
        if snapshot_nodes is not None:
            db.execute(
                """INSERT INTO denied SELECT id FROM snapshot_nodes
                WHERE list_has_any(categories, ?) AND id NOT IN (SELECT id FROM denied)""",
                [list(_BACKGROUND_BLOCKED_CATEGORIES)],
            )
        db.execute(
            """DELETE FROM source_edges WHERE predicate IN (SELECT unnest(?))
            OR subject IN (SELECT id FROM treatments) OR object IN (SELECT id FROM treatments)
            OR regexp_matches(subject, ?) OR regexp_matches(object, ?)""",
            [
                sorted(FOCUS_BLOCKED_PREDICATES),
                FOCUS_BLOCKED_PREFIXES,
                FOCUS_BLOCKED_PREFIXES,
            ],
        )
    db.execute(
        f"""CREATE TEMP TABLE eligible AS SELECT DISTINCT * FROM source_edges
        WHERE subject<>object AND subject NOT IN (SELECT id FROM denied) AND object NOT IN (SELECT id FROM denied)
          AND {key} NOT IN (SELECT key FROM forbidden)"""
    )
    candidate_exons = db.execute(
        "SELECT count(*) FROM source_edges WHERE source_id='ced' AND subject IN (SELECT id FROM mutations)"
    ).fetchone()
    if candidate_exons is None:
        raise ValueError("missing candidate-exon count")
    return exclusion.statement_count, exon_count, candidate_exons[0]


def _select_paths(
    db: duckdb.DuckDBPyConnection, seeds: BackgroundSeeds, *, include_snapshot: bool, degree_cap: int
) -> tuple[TargetedTriple, ...]:
    _values(db, "seeds", seeds.identifiers)
    _values(db, "targets", seeds.targets)
    _values(db, "active", seeds.treatments)
    scope = "TRUE" if include_snapshot else "source_id IN ('amalgam','ced')"
    # A two-hop connector must touch two distinct non-treatment seeds, at least one a target candidate.
    # Each test of incidence is a hash join; an unrestricted OR join scales poorly on the snapshot.
    db.execute(
        f"""CREATE OR REPLACE TEMP TABLE incident AS
        SELECT e.*, s.id AS seed, e.object AS neighbor FROM eligible e JOIN seeds s ON subject=s.id WHERE {scope}
        UNION ALL
        SELECT e.*, s.id AS seed, e.subject AS neighbor FROM eligible e JOIN seeds s ON object=s.id WHERE {scope}"""
    )
    db.execute(
        """CREATE OR REPLACE TEMP TABLE connectors AS
        WITH proposed AS (
          SELECT neighbor FROM incident i WHERE neighbor NOT IN (SELECT id FROM seeds)
            AND neighbor NOT IN (SELECT id FROM treatments) AND seed NOT IN (SELECT id FROM treatments)
          GROUP BY neighbor HAVING count(DISTINCT seed)>=2 AND count(*) FILTER (WHERE seed IN (SELECT id FROM targets))>0
        ), degree AS (
          SELECT subject AS neighbor, count(*) AS n FROM eligible JOIN proposed ON subject=neighbor GROUP BY subject
          UNION ALL
          SELECT object AS neighbor, count(*) AS n FROM eligible JOIN proposed ON object=neighbor GROUP BY object
        )
        SELECT neighbor FROM degree GROUP BY neighbor HAVING sum(n)<=?""",
        [degree_cap],
    )
    return tuple(
        db.execute(
            """SELECT DISTINCT subject,predicate,object,source_id FROM incident
        WHERE (neighbor IN (SELECT id FROM seeds)
               AND (seed NOT IN (SELECT id FROM treatments) OR seed IN (SELECT id FROM active))
               AND (neighbor NOT IN (SELECT id FROM treatments) OR neighbor IN (SELECT id FROM active))
               AND NOT (seed IN (SELECT id FROM treatments) AND neighbor IN (SELECT id FROM treatments))
               AND (seed IN (SELECT id FROM targets) OR neighbor IN (SELECT id FROM targets)
                    OR seed IN (SELECT id FROM active) OR neighbor IN (SELECT id FROM active)))
           OR (neighbor IN (SELECT neighbor FROM connectors) AND seed NOT IN (SELECT id FROM treatments))
           OR source_id='ced'
        ORDER BY 1,2,3,4"""
        ).fetchall()
    )


def _candidate_leaves(db: duckdb.DuckDBPyConnection, *, fanout: int, degree_cap: int) -> tuple[TargetedTriple, ...]:
    """Retain bounded existing Amalgam incidence at low-degree, non-seed leaves."""
    return tuple(
        db.execute(
            """WITH candidates AS (
              SELECT DISTINCT subject,predicate,object,source_id,seed,neighbor FROM incident
              WHERE source_id='amalgam' AND seed IN (SELECT id FROM targets)
                AND neighbor NOT IN (SELECT id FROM seeds)
                AND neighbor NOT IN (SELECT neighbor FROM connectors)
            ), endpoints AS (SELECT DISTINCT neighbor FROM candidates), degree AS (
              SELECT subject AS neighbor, count(*) AS n FROM eligible JOIN endpoints ON subject=neighbor GROUP BY subject
              UNION ALL
              SELECT object AS neighbor, count(*) AS n FROM eligible JOIN endpoints ON object=neighbor GROUP BY object
            ), bounded AS (SELECT neighbor, sum(n) AS n FROM degree GROUP BY neighbor HAVING sum(n)<=?)
            SELECT DISTINCT subject,predicate,object,source_id FROM (
              SELECT c.* FROM candidates c JOIN bounded USING(neighbor)
              QUALIFY row_number() OVER (PARTITION BY seed ORDER BY n, predicate, neighbor, subject, object)<=?
            ) ORDER BY 1,2,3,4""",
            [degree_cap, fanout],
        ).fetchall()
    )


def adjacency(triples: Sequence[TargetedTriple]) -> dict[str, set[str]]:
    neighbors: dict[str, set[str]] = defaultdict(set)
    for subject, _, object_id, _ in triples:
        neighbors[subject].add(object_id)
        neighbors[object_id].add(subject)
    return dict(neighbors)


def two_hop(neighbors: Mapping[str, set[str]], node: str) -> set[str]:
    direct = neighbors.get(node, set())
    return (direct | {other for mid in direct for other in neighbors[mid]}) - {node}


def build_targeted_graphs(
    statements: Path,
    topology: Path,
    exclusion: ClinicalExclusion,
    folds: Mapping[int, BackgroundSeeds],
    *,
    amalgam_root: Path,
    amalgam_manifest_sha256: str,
    amalgam_relations: Sequence[str],
    predicate_overrides: Mapping[str, str],
    denied_sources: Sequence[str],
    denied_endpoints: Sequence[str],
    denied_resources: Sequence[str],
    snapshot_predicates: Collection[str],
    treatment_ids: Collection[str],
    mutation_ids: Collection[str] = (),
    curated_exon_table: str | None = None,
    snapshot_nodes: Path | None = None,
    max_intermediate_degree: int,
    max_triples: int,
    memory_limit: str = "8GB",
    focus_fanout: int | None = None,
) -> dict[int, tuple[TargetedGraph, TargetedGraph]]:
    """Return legacy source views, or matched treatment-free base/expanded nested views."""
    if focus_fanout is not None and focus_fanout < 1:
        raise ValueError("focused candidate fanout must be positive")
    if not folds or not denied_sources or not denied_endpoints or min(max_intermediate_degree, max_triples) < 1:
        raise ValueError("targeted graph requires explicit exclusions, folds, and positive bounds")
    if any(set(seeds.identifiers) & set(denied_endpoints) for seeds in folds.values()):
        raise ValueError("targeted graph seeds contain a denied endpoint")
    if sha256_file(topology) != exclusion.topology_sha256:
        raise ValueError("targeted graph topology checksum differs from the clinical exclusion")
    files = _amalgam_files(amalgam_root, amalgam_manifest_sha256, amalgam_relations)
    result: dict[int, tuple[TargetedGraph, TargetedGraph]] = {}
    with duckdb.connect(config={"threads": str(duckdb_threads()), "memory_limit": memory_limit}) as db:
        matched, exon_count, candidate_exon_count = _materialize_background(
            db,
            statements,
            topology,
            exclusion,
            files,
            predicate_overrides,
            snapshot_nodes,
            denied_sources=denied_sources,
            denied_endpoints=denied_endpoints,
            denied_resources=denied_resources,
            snapshot_predicates=snapshot_predicates,
            treatment_ids=treatment_ids,
            mutation_ids=mutation_ids,
            curated_exon_table=curated_exon_table,
            focus=focus_fanout is not None,
        )
        for fold, seeds in sorted(folds.items()):
            views: list[TargetedGraph] = []
            for expand in (False, True):
                include = expand or focus_fanout is not None
                leaves: tuple[TargetedTriple, ...] = ()
                if expand and focus_fanout is not None:
                    leaves = _candidate_leaves(db, fanout=focus_fanout, degree_cap=max_intermediate_degree)
                    triples = leaves
                else:
                    triples = _select_paths(db, seeds, include_snapshot=include, degree_cap=max_intermediate_degree)
                if views:
                    triples = tuple(sorted(set(triples) | set(views[0].triples)))
                if len(triples) > max_triples:
                    raise ValueError(f"fold {fold} exceeded the targeted graph edge budget: {len(triples)}")
                views.append(
                    TargetedGraph(
                        seeds.identifiers,
                        triples,
                        {
                            "clinical_statement_ids_matched": matched,
                            "intrinsic_exon_triples": exon_count,
                            "candidate_exon_triples": candidate_exon_count,
                            "source_counts": dict(Counter(e[3] for e in triples)),
                            "directed_source_triples": len(triples),
                            "snapshot_eligible": include,
                            **({"candidate_leaf_additions": len(leaves)} if focus_fanout is not None else {}),
                        },
                    )
                )
            result[fold] = (views[0], views[1])
    return result


@dataclass(frozen=True)
class StatementEvent:
    statement_id: str
    subject: str | None
    predicate: str
    object: str | None
    population: str
    features: tuple[float, ...]
    numeric: tuple[float, ...]
    reliability: float
    is_treatment: bool
    absence: bool

    @property
    def endpoints(self) -> tuple[str, ...]:
        return tuple(value for value in (self.subject, self.object) if value is not None)


def hash_features(tokens: Collection[str], width: int) -> tuple[float, ...]:
    vector = np.zeros(width, dtype=np.float32)
    for token in sorted(set(tokens)):
        digest = hashlib.sha256(token.encode()).digest()
        vector[int.from_bytes(digest[:8], "little") % width] += 1 if digest[8] & 1 else -1
    norm = float(np.linalg.norm(vector))
    return tuple(float(value) for value in (vector / norm if norm else vector))


def _quantities(statement: ClinicalStatement) -> tuple[tuple[float, ...], int]:
    attrs = json.loads(statement.attributes_json or "{}")
    if not isinstance(attrs, dict):
        raise ValueError(f"expected attribute object for {statement.statement_id}")
    ident = statement.statement_id
    effect = numeric_attribute(attrs, "effect_size", ident)
    study = statement_study_size(attrs, ident)
    cases = numeric_attribute(attrs, "number_of_cases", ident)
    studies = attrs.get("has_supporting_studies") or {}
    study_count = len(studies) if isinstance(studies, dict) else 0
    # Tablassert serializes numeric study-result fields as semicolon-delimited key/value pairs.
    counts = {cases} if cases is not None else set()
    if isinstance(studies, dict):
        for record in studies.values():
            if not isinstance(record, dict):
                continue
            for row in record.get("has_study_results", []):
                if (
                    isinstance(row, dict)
                    and isinstance(description := row.get("description"), str)
                    and (match := _EVENT_CASE_COUNT.search(description))
                ):
                    counts.add(float(match[1]))
    if len(counts) > 1:
        raise ValueError(f"conflicting number_of_cases evidence for {ident}")
    cases = next(iter(counts), None)
    if study is not None and study <= 0:
        raise ValueError(f"invalid study_size for {ident}")
    if cases is not None and (not cases.is_integer() or (study is not None and cases > study)):
        raise ValueError(f"invalid number_of_cases for {ident}")
    fraction = None
    if study is not None and cases is not None and statement.predicate in ABSENCE_PREDICATES:
        fraction = cases / study
    elif (
        effect is not None
        and effect <= 1
        and statement.predicate in ABSENCE_PREDICATES
        and (effect == 0 or str(attrs.get("effect_type", "")).casefold() in FRACTION_EFFECT_TYPES)
    ):
        fraction = effect
    numeric = (effect, math.log1p(study) if study is not None else None, cases, fraction)
    return tuple(math.nan if value is None else value for value in numeric), study_count


def build_statement_events(
    statements: Sequence[ClinicalStatement],
    target: ProfileTarget,
    *,
    feature_width: int = 64,
    context_group: str | None = None,
) -> tuple[StatementEvent, ...]:
    """Physically remove target mentions, then encode structured context without study/group IDs or free text."""
    if feature_width < 1:
        raise ValueError("statement event feature width must be positive")
    if target.split not in REFERENCE_SPLITS or any(s.split not in REFERENCE_SPLITS for s in statements):
        raise ValueError("statement events forbid final-test or other non-reference rows")
    group = target.group_id if context_group is None else context_group
    events = []
    # Exact canonical evidence duplicates are one event; statement IDs remain available for traceability.
    unique = {}
    for row in sorted(clinical_group_statements(statements, group), key=lambda row: row.statement_id):
        if (row.split, row.fold) != (target.split, target.fold) or (target.split == "cv") != (row.fold is not None):
            raise ValueError("query event crosses the target split or fold")
        qualifiers = qualifier_items(row)
        if statement_is_masked(row, target) or any(value == target.object for _, value in qualifiers):
            continue
        unique.setdefault(
            (row.subject, row.predicate, row.object, row.attributes_json, row.qualifiers_json), (row, qualifiers)
        )
    for row, qualifiers in unique.values():
        subject = None if row.subject == group or CLINICAL_GROUP_PATTERN.fullmatch(row.subject) else row.subject
        object_id = None if row.object == group or CLINICAL_GROUP_PATTERN.fullmatch(row.object) else row.object
        numeric, study_count = _quantities(row)
        population = next(
            (
                "family" if value.startswith("CED:Family_") else "case_report"
                for key, value in qualifiers
                if key.endswith("population_context_qualifier") and CLINICAL_GROUP_PATTERN.fullmatch(value)
            ),
            "family"
            if group.startswith("CED:Family_")
            else "case_report"
            if group.startswith("CED:Case_Report_")
            else "unspecified",
        )
        absence = row.predicate in ABSENCE_PREDICATES and numeric[0] == 0.0
        tokens = {f"predicate|{row.predicate}", f"source|curated|studies={min(study_count, 3)}"}
        tokens.update(
            f"{role}|{value.partition(':')[0] if value is not None else 'group'}"
            for role, value in (("subject", subject), ("object", object_id))
        )
        for key, value in qualifiers:
            if key.endswith("population_context_qualifier") and CLINICAL_GROUP_PATTERN.fullmatch(value):
                tokens.add("population|family" if value.startswith("CED:Family_") else "population|case_report")
            elif key in {"species_context_qualifier", "anatomical_context_qualifier"} and re.fullmatch(
                r"[A-Za-z][\w.-]*:\S+", value
            ):
                tokens.add(f"{key}|{value}")
        events.append(
            StatementEvent(
                row.statement_id,
                subject,
                row.predicate,
                object_id,
                population,
                hash_features(tokens, feature_width),
                numeric,
                1.0 + numeric[1] if math.isfinite(numeric[1]) else 1.0,
                row.predicate in TREATMENT_PREDICATES,
                absence,
            )
        )
    return tuple(events)


@dataclass(frozen=True)
class EventNormalizer:
    mean: tuple[float, ...]
    scale: tuple[float, ...]

    @classmethod
    def fit(cls, events: Sequence[StatementEvent]) -> EventNormalizer:
        matrix = np.asarray([event.numeric for event in events], dtype=np.float64).reshape(-1, 4)
        present = np.isfinite(matrix)
        count = present.sum(axis=0)
        mean = np.divide(np.where(present, matrix, 0.0).sum(axis=0), count, out=np.zeros(4), where=count > 0)
        centered = np.where(present, matrix - mean, 0.0)
        variance = np.divide((centered**2).sum(axis=0), count, out=np.ones(4), where=count > 0)
        scale = np.sqrt(variance)
        scale[scale < 1e-6] = 1.0
        return cls(tuple(mean.tolist()), tuple(scale.tolist()))

    def transform(self, numeric: Sequence[float]) -> tuple[float, ...]:
        values = np.asarray(numeric, dtype=np.float64)
        if values.shape != (4,):
            raise ValueError("statement numeric values must have four fields")
        present = np.isfinite(values)
        normalized = np.where(present, (values - self.mean) / self.scale, 0.0)
        return tuple(np.concatenate((normalized, present)).tolist())


def treatment_dropout_mask(
    events: Sequence[StatementEvent], *, epoch: int, seed: int, probability: float
) -> tuple[bool, ...]:
    """Sample deterministically by statement and epoch, with no extra RNG state to restore."""
    if epoch < 0 or not 0 <= probability <= 1:
        raise ValueError("invalid treatment dropout epoch or probability")
    return tuple(
        not event.is_treatment
        or int.from_bytes(hashlib.sha256(f"{seed}\0{epoch}\0{event.statement_id}".encode()).digest()[:8], "little")
        >= int(probability * 2**64)
        for event in events
    )
