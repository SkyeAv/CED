"""External candidate-centered graph signatures and train-fitted feature pruning."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import duckdb
import numpy as np
from scipy.sparse import csr_matrix

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.models import duckdb_threads
from ced.kg.records import canonical_json
from ced.model.clinical_background import ClinicalExclusion
from ced.model.clinical_profile import ClinicalStatement, ProfileScores, TargetKind, build_targets, reference_rows
from ced.model.clinical_transfer import profile_similarity_scores
from ced.model.topology import load_topology_config

type DirectedTriple = tuple[str, str, str]
type Feature = tuple[Literal["in", "out"], Literal["predicate", "namespace", "neighbor"], str, str]


@dataclass(frozen=True)
class CandidateGraph:
    edges: tuple[DirectedTriple, ...]
    features: dict[str, Counter[Feature]]
    stats: dict[str, int]
    copy_audit: tuple[tuple[str, int, int], ...] = ()

    @property
    def digest(self) -> str:
        return hashlib.sha256(canonical_json(self.edges).encode()).hexdigest()

    def artifact(self) -> dict[str, Any]:
        return {
            "protocol": "candidate_graph_v1",
            "graph_sha256": self.digest,
            "identifiers": sorted(self.features),
            "edges": self.edges,
            "features": _serialized_features(self.features),
            "stats": self.stats,
            "copy_audit": [
                {"source_id": source, "rows": rows, "source_triples": triples}
                for source, rows, triples in self.copy_audit
            ],
        }

    def write(self, path: Path) -> None:
        atomic_write_json(path, self.artifact())

    @classmethod
    def read(cls, path: Path, *, expected_identifiers: Sequence[str]) -> CandidateGraph:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("protocol") != "candidate_graph_v1":
            raise ValueError("invalid candidate graph protocol")
        identifiers = tuple(document["identifiers"])
        if identifiers != tuple(sorted(set(expected_identifiers))) or not identifiers:
            raise ValueError("candidate graph identifiers differ from the candidate catalog")
        edges = tuple(tuple(edge) for edge in document["edges"])
        if any(
            len(edge) != 3 or any(not isinstance(value, str) or not value for value in edge) or edge[0] == edge[2]
            for edge in edges
        ) or edges != tuple(sorted(set(edges))):
            raise ValueError("candidate graph edges must be sorted unique nonempty directed triples")
        stats = {str(key): value for key, value in document["stats"].items()}
        if any(type(value) is not int or value < 0 for value in stats.values()):
            raise ValueError("candidate graph stats must be nonnegative integers")
        audit = tuple(
            (str(row["source_id"]), int(row["rows"]), int(row["source_triples"])) for row in document["copy_audit"]
        )
        graph = cls(edges, _edge_features(identifiers, edges), stats, audit)
        if graph.digest != document["graph_sha256"] or _serialized_features(graph.features) != document["features"]:
            raise ValueError("candidate graph checksum or feature counts differ")
        if stats["directed_triples"] != len(edges) or stats["covered_candidates"] != sum(
            bool(value) for value in graph.features.values()
        ):
            raise ValueError("candidate graph coverage stats differ")
        return graph


def _serialized_features(features: Mapping[str, Counter[Feature]]) -> list[list[Any]]:
    return [
        [value, *feature, count] for value in sorted(features) for feature, count in sorted(features[value].items())
    ]


def _edge_features(identifiers: Sequence[str], edges: Sequence[DirectedTriple]) -> dict[str, Counter[Feature]]:
    features: dict[str, Counter[Feature]] = {value: Counter() for value in sorted(identifiers)}
    for subject, predicate, target in edges:
        ends: tuple[tuple[str, Literal["in", "out"], str], ...] = ((subject, "out", target), (target, "in", subject))
        for value, direction, neighbor in ends:
            if value in features:
                features[value][direction, "predicate", predicate, ""] += 1
                features[value][direction, "namespace", predicate, neighbor.partition(":")[0]] += 1
                features[value][direction, "neighbor", predicate, neighbor] += 1
    return features


def candidate_graph(
    statements: Path,
    topology: Path,
    exclusion: ClinicalExclusion,
    identifiers: Sequence[str],
    *,
    denied_sources: Sequence[str],
    denied_endpoints: Sequence[str],
    denied_resources: Sequence[str] = (),
) -> CandidateGraph:
    """Keep only allowed incident edges after denying copies of excluded clinical triples."""
    if not identifiers or len(set(identifiers)) != len(identifiers) or any(not v for v in identifiers):
        raise ValueError("candidate graph requires nonempty unique identifiers")
    if not denied_sources or not denied_endpoints or any(not v for v in (*denied_sources, *denied_endpoints)):
        raise ValueError("candidate graph requires explicit source and endpoint exclusions")
    if set(identifiers).intersection(denied_endpoints):
        raise ValueError("candidate graph cannot contain a denied endpoint in the catalog")
    if sha256_file(topology) != exclusion.topology_sha256:
        raise ValueError("candidate graph topology checksum differs from the clinical exclusion")
    biolink = load_topology_config()
    with duckdb.connect(config={"threads": str(duckdb_threads()), "memory_limit": "8GB"}) as db:
        db.read_parquet(str(statements)).create_view("snapshot_edges")
        db.execute(
            """CREATE TEMP TABLE excluded_ids AS
               SELECT DISTINCT statement_id FROM read_parquet(?) WHERE index IN (SELECT unnest(?))""",
            [str(topology), list(exclusion.statement_ids)],
        )
        excluded_ids = db.execute("SELECT count(*) FROM excluded_ids").fetchone()
        if excluded_ids != (exclusion.statement_count,):
            raise ValueError("clinical statement indices do not resolve to unique statement IDs")
        matched = db.execute(
            "SELECT count(*) FROM snapshot_edges WHERE id IN (SELECT statement_id FROM excluded_ids)"
        ).fetchone()
        matched_count = matched[0] if matched is not None else None
        if type(matched_count) is not int or matched_count != exclusion.statement_count:
            raise ValueError("clinical statement IDs do not resolve to unique snapshot rows")
        # Only background endpoints are returned to Python. Clinical triples are used solely
        # inside the query to deny matching copies across every source. Canonical group keys
        # cover raw copies, schema-declared inverses in either direction, and symmetric swaps.
        copy_key = biolink.group_sql("subject", "predicate", "object")
        db.execute(
            f"""CREATE TEMP TABLE forbidden AS
                SELECT DISTINCT {copy_key} AS key FROM snapshot_edges
                WHERE id IN (SELECT statement_id FROM excluded_ids)"""
        )
        db.execute(
            f"""CREATE TEMP TABLE incident AS
                WITH candidates AS (SELECT unnest(?) id),
                     denied_sources AS (SELECT unnest(?) source_id),
                     denied_endpoints AS (SELECT unnest(?) id),
                     denied_resources AS (SELECT unnest(?) id),
                     filtered AS (
                       SELECT subject,predicate,object FROM snapshot_edges e
                       WHERE (subject IN (SELECT id FROM candidates) OR object IN (SELECT id FROM candidates))
                         AND source_id NOT IN (SELECT source_id FROM denied_sources)
                         AND subject <> object
                         AND subject NOT IN (SELECT id FROM denied_endpoints)
                         AND object NOT IN (SELECT id FROM denied_endpoints)
                         AND NOT regexp_full_match(subject, 'CED:.*')
                         AND NOT regexp_full_match(object, 'CED:.*')
                         AND NOT EXISTS (
                           SELECT 1 FROM unnest(json_extract(e.sources_json, '$[*].resource_id')) resource(value)
                           JOIN denied_resources d ON json_extract_string(resource.value, '$') = d.id
                         )
                     )
                SELECT DISTINCT subject,predicate,object,count(*) OVER (PARTITION BY subject,predicate,object) n
                FROM filtered WHERE {copy_key} NOT IN (SELECT key FROM forbidden)""",
            [list(identifiers), list(denied_sources), list(denied_endpoints), list(denied_resources)],
        )
        rows = db.execute("SELECT subject,predicate,object,n FROM incident ORDER BY 1,2,3").fetchall()
        copy_audit = tuple(
            (str(source), int(rows), int(triples))
            for source, rows, triples in db.execute(
                f"""SELECT e.source_id, count(*), count(DISTINCT {copy_key})
                    FROM snapshot_edges e JOIN forbidden f ON {copy_key} = f.key
                    GROUP BY e.source_id ORDER BY e.source_id"""
            ).fetchall()
        )
    edges = tuple((str(subject), str(predicate), str(target)) for subject, predicate, target, _ in rows)
    features = _edge_features(identifiers, edges)
    return CandidateGraph(
        edges,
        features,
        {
            "clinical_statement_ids_matched": matched_count,
            "clinical_group_copy_rows": sum(row[1] for row in copy_audit),
            "clinical_group_copy_source_triples": sum(row[2] for row in copy_audit),
            "eligible_source_rows": sum(int(n) for *_, n in rows),
            "directed_triples": len(edges),
            "covered_candidates": sum(bool(tokens) for tokens in features.values()),
        },
        copy_audit,
    )


@dataclass(frozen=True)
class FeaturePruning:
    columns: tuple[int, ...]
    stats: dict[str, int]


def fit_feature_pruning(
    matrix: np.ndarray | csr_matrix, reference_rows: Sequence[int], *, min_support: int
) -> FeaturePruning:
    """Fit support and exact positive-Pearson redundancy on unique fold-training objects."""
    data = csr_matrix(matrix, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(data.data) & (data.data >= 0) & (data.data == np.floor(data.data))):
        raise ValueError("feature pruning requires finite nonnegative integer counts")
    data.sum_duplicates()
    data.eliminate_zeros()
    if type(min_support) is not int or min_support < 2:
        raise ValueError("feature pruning minimum support must be an integer of at least two")
    rows, columns = cast(tuple[int, int], data.shape)
    indices = sorted(set(reference_rows))
    if len(indices) != len(reference_rows) or (indices and (indices[0] < 0 or indices[-1] >= rows)):
        raise ValueError("invalid feature pruning reference rows")
    training = data[indices].tocsc()
    retained: list[int] = []
    low_support = constant = correlated = 0
    signatures: set[bytes] = set()
    for column in range(columns):
        start, end = training.indptr[column : column + 2]
        if end - start < min_support:
            low_support += 1
            continue
        dense = np.zeros(len(indices), dtype=np.int64)
        dense[training.indices[start:end]] = training.data[start:end]
        dense -= dense.min()
        scale = int(np.gcd.reduce(dense))
        if scale == 0:
            constant += 1
            continue
        # Nonconstant integer columns have Pearson r=1 iff their shifted, primitive vectors agree.
        signature = (dense // scale).tobytes()
        if signature in signatures:
            correlated += 1
        else:
            signatures.add(signature)
            retained.append(column)
    return FeaturePruning(
        tuple(retained),
        {
            "total_columns": columns,
            "retained_columns": len(retained),
            "low_support_columns": low_support,
            "constant_columns": constant,
            "correlated_columns": correlated,
        },
    )


def graph_profile_scores(
    statements: Sequence[ClinicalStatement],
    candidates: Mapping[TargetKind, Sequence[str]],
    features: Mapping[str, Mapping[Feature, int]],
    *,
    fold: int,
    min_support: int | None,
    affinity_floor: float = 0.1,
    count_cap: int = 16,
) -> tuple[ProfileScores, dict[TargetKind, dict[str, int | float]]]:
    """Transfer masked train-profile scores via capped graph cosine, with optional train-only pruning."""
    if count_cap < 1:
        raise ValueError("graph feature count cap must be positive")
    reference_targets = build_targets(reference_rows(statements, train_split=None, fold=fold))
    measurements: dict[TargetKind, dict[str, int | float]] = {}

    def similarity(kind: TargetKind, ids: Sequence[str]) -> np.ndarray:
        if missing := set(ids) - features.keys():
            raise ValueError(f"candidate graph is missing {kind} feature rows: {sorted(missing)[:3]}")
        allowed_directions = {"in", "out"}
        allowed_channels = {"predicate", "namespace", "neighbor"}
        for value in ids:
            for feature in features[value]:
                if len(feature) != 4 or feature[0] not in allowed_directions or feature[1] not in allowed_channels:
                    raise ValueError(f"invalid candidate graph feature for {value}: {feature}")
        # Specific neighbor evidence wins a redundancy tie over the coarser summaries.
        order = {"neighbor": 0, "namespace": 1, "predicate": 2}
        columns = sorted({key for value in ids for key in features[value]}, key=lambda f: (order[f[1]], f))
        lookup = {key: idx for idx, key in enumerate(columns)}
        counts = []
        rows = []
        positions = []
        for index, value in enumerate(ids):
            for key, count in features[value].items():
                counts.append(count)
                rows.append(index)
                positions.append(lookup[key])
        matrix = csr_matrix((counts, (rows, positions)), shape=(len(ids), len(columns)), dtype=np.float64)
        if not np.all(np.isfinite(matrix.data) & (matrix.data > 0) & (matrix.data == np.floor(matrix.data))):
            raise ValueError("candidate graph features must be finite positive integer counts")
        train_objects = {target.object for target in reference_targets if target.kind == kind}
        train = tuple(index for index, value in enumerate(ids) if value in train_objects)
        if min_support is None:
            fit = FeaturePruning(
                tuple(range(len(columns))),
                {
                    "total_columns": len(columns),
                    "retained_columns": len(columns),
                    "low_support_columns": 0,
                    "constant_columns": 0,
                    "correlated_columns": 0,
                },
            )
        else:
            fit = fit_feature_pruning(matrix, train, min_support=min_support)
        reduced = matrix[:, list(fit.columns)] if fit.columns else csr_matrix((len(ids), 0), dtype=np.float64)
        measurements[kind] = fit.stats | {
            "training_objects": len(train),
            "candidate_coverage_before": int(np.count_nonzero(matrix.getnnz(axis=1))),
            "candidate_coverage_after": int(np.count_nonzero(reduced.getnnz(axis=1))),
            "nonzero_before": matrix.nnz,
            "nonzero_after": reduced.nnz,
            "feature_mass_retention": float(reduced.sum() / matrix.sum()) if matrix.nnz else 0.0,
        }
        if not fit.columns:
            return np.zeros((len(ids), len(ids)), dtype=np.float64)
        support = reduced[list(train)].getnnz(axis=0)
        weights = np.log((len(train) + 1) / (support + 1)) + 1
        reduced.data = np.log1p(np.minimum(reduced.data, count_cap))
        weighted = reduced.multiply(weights).tocsr()
        norm = np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)))
        normalized = weighted.multiply(np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)).tocsr()
        return np.clip((normalized @ normalized.T).toarray(), 0.0, 1.0)

    scores = profile_similarity_scores(statements, candidates, similarity, fold=fold, affinity_floor=affinity_floor)
    return scores, measurements


__all__ = [
    "CandidateGraph",
    "DirectedTriple",
    "Feature",
    "FeaturePruning",
    "candidate_graph",
    "fit_feature_pruning",
    "graph_profile_scores",
]
