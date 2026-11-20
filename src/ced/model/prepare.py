from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pyarrow.parquet as pq

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.models import BatchSettings, PreprocessingSettings, RuntimeConfig, SplitSettings
from ced.kg.audit import validate_checksums
from ced.model.contexts import (
    CLINICAL_ID_SQL_PATTERN,
    TREATMENT_FREE_CATEGORIES,
    TREATMENT_FREE_PREDICATES,
    clinical_context_conflict_sql,
    clinical_context_sql,
)
from ced.model.feature_store import prepare_features
from ced.model.pruning import prune_isolated_trees
from ced.model.schemas import ClinicalGroupManifest, DatasetManifest, TensorRef, VocabularyArtifact
from ced.model.shards import _edge_type_ids, write_batch_shards
from ced.model.split import split_bounds
from ced.model.tensors import write_tensor, write_tensor_compressed
from ced.model.topology import load_topology_config
from ced.preflight import require_cpu_worker, require_disk


def dataset_identity(
    snapshot: str,
    *,
    split: SplitSettings,
    preprocessing: PreprocessingSettings,
    view: str,
    batch: BatchSettings | None = None,
) -> str:
    """Hash every preparation input that changes the persisted dataset artifacts.

    ``SplitSettings`` carries ``negatives``, so a different negative-sampling budget
    yields a different dataset id and shard set. Without that, a 32-negative and a
    64-negative run could share one dataset directory and silently mix incompatible
    training batches under a single identity.

    ``BatchSettings`` is hashed too: ``node_limit`` and ``neighbor_fanout`` change the
    persisted neighborhood tensors, and the ``sampling_backend`` choice changes which
    sampler emitted them. Negative outputs are pinned equal across backends, but
    neighborhood outputs are not generally byte-identical (numpy choice versus
    reservoir RNG), so memory-mode and disk-mode shards must never share one id or
    a partial/resume run could mix them.

    The trailing ``topology-v10`` label versions the shard writer itself. It was bumped
    from v9 because statement groups now canonicalize symmetric and inverse biolink
    predicates per the pinned 4.4.6 topology config, moving statements between groups;
    reusing the v9 id for v10 content would mix canonicalization generations under one
    identity. (v9 itself bumped from v8 for family-context neighborhood seeds.) The
    topology config digest is hashed independently so mapping corrections cannot
    reuse a dataset even if the schema version label is unchanged.
    """
    batch = batch or BatchSettings()
    topology = load_topology_config()
    identity = (
        f"{snapshot}\0{split.model_dump_json()}\0{preprocessing.model_dump_json()}\0"
        f"{batch.model_dump_json()}\0{view}\0topology-v10\0{topology.config_sha256}"
    )
    return hashlib.sha256(identity.encode()).hexdigest()


def resolve_sampling_backend(batch: BatchSettings, *, statements: int, entities: int) -> Literal["memory", "disk"]:
    """Pick the shard sampler; an explicit backend overrides the conservative threshold."""
    if batch.sampling_backend != "auto":
        return batch.sampling_backend
    return "memory" if statements <= 100_000 and entities <= 200_000 else "disk"


def save_tensor(
    root: Path, name: str, values: np.ndarray, *, compression: Literal["none", "zstd"] = "none"
) -> TensorRef:
    """Serialize one in-memory tensor to safetensors and return its manifest reference.

    ``compression="zstd"`` writes a checksummed .safetensors.zst frame; the default
    keeps the byte-identical plain safetensors artifacts of the frozen reference.
    """
    array = np.ascontiguousarray(values)
    if compression == "zstd":
        path = root / f"{name}.safetensors.zst"
        write_tensor_compressed(path, array)
    else:
        path = root / f"{name}.safetensors"
        write_tensor(path, array)
    return TensorRef(path=path.name, dtype=str(array.dtype), shape=list(array.shape), sha256=sha256_file(path))


def prepare_dataset(runtime: RuntimeConfig, snapshot: str, *, treatment_free: bool = False) -> Path:
    """Create disk-backed topology and explicit family contexts without collecting the graph."""
    require_cpu_worker(runtime)
    source = runtime.artifact_path("snapshots", snapshot)
    manifest = json.loads((source / "manifest.json").read_text())
    validate_checksums(source, json.loads((source / "checksums.json").read_text()))
    view = "treatment_free" if treatment_free else "full"
    dataset_id = dataset_identity(
        snapshot, split=runtime.split, preprocessing=runtime.preprocessing, view=view, batch=runtime.batch
    )
    target = runtime.artifact_path("datasets", dataset_id)
    if target.exists():
        raise FileExistsError(target)
    root = target.with_name(target.name + ".partial")
    if root.exists():
        raise RuntimeError(f"incomplete dataset requires explicit repair: {root}")
    counts = manifest["counts"]
    require_disk(runtime.artifact_path(), counts["statements"] * 128 + counts["nodes"] * 32, runtime.disk_reserve_gb)
    root.mkdir(parents=True)
    connection = duckdb.connect()
    try:
        connection.execute(f"SET threads={runtime.cpu_workers}")
        connection.execute("SET memory_limit=?", [runtime.memory_limit])
        connection.execute("SET temp_directory=?", [str(root / "spill")])
        connection.read_parquet(str(source / "nodes/*.parquet")).create_view("source_nodes")
        connection.read_parquet(str(source / "statements/*.parquet")).create_view("source_statements")
        if treatment_free:
            predicates = ", ".join(f"'{value}'" for value in sorted(TREATMENT_FREE_PREDICATES))
            categories = ", ".join(f"'{value}'" for value in sorted(TREATMENT_FREE_CATEGORIES))
            connection.execute(
                f"CREATE VIEW nodes AS SELECT * FROM source_nodes WHERE NOT list_has_any(categories, [{categories}])"
            )
            connection.execute(
                f"""CREATE VIEW statements AS SELECT * FROM source_statements
                WHERE predicate NOT IN ({predicates})
                  AND subject IN (SELECT id FROM nodes) AND object IN (SELECT id FROM nodes)"""
            )
        else:
            connection.execute("CREATE VIEW nodes AS SELECT * FROM source_nodes")
            connection.execute("CREATE VIEW statements AS SELECT * FROM source_statements")
        pruning = prune_isolated_trees(connection, runtime.preprocessing.isolated_tree_max_nodes)
        if not treatment_free and (
            pruning.input_nodes != counts["nodes"] or pruning.input_statements != counts["statements"]
        ):
            raise ValueError("snapshot manifest counts do not match pruning inputs")
        entity_count = pruning.input_nodes - pruning.pruned_nodes
        total = pruning.input_statements - pruning.pruned_statements
        if entity_count == 0 or total == 0:
            raise ValueError("isolated-tree pruning must retain at least one node and one statement")
        connection.execute(
            """CREATE TABLE entities AS
            SELECT n.id, CAST(row_number() OVER (ORDER BY n.id) - 1 AS BIGINT) AS idx, n.categories, n.mapping_status
            FROM nodes n LEFT JOIN pruned_nodes p ON n.id = p.id WHERE p.id IS NULL"""
        )
        connection.execute(f"""CREATE TABLE population_contexts AS
            SELECT id, min(context) AS qualifier_context, count(DISTINCT context) > 1 AS qualifier_conflict
            FROM (
                SELECT s.id, json_extract_string(v.value, '$') AS context
                FROM statements s, json_each(s.qualifiers_json) q, json_each(q.value) v
                WHERE (q.key = 'population_context_qualifier' OR ends_with(q.key, ':population_context_qualifier'))
                  AND regexp_matches(json_extract_string(v.value, '$'), '{CLINICAL_ID_SQL_PATTERN}')
            ) GROUP BY id""")
        connection.execute(
            f"""CREATE VIEW retained_statements AS
            SELECT s.*, p.qualifier_context,
                {clinical_context_sql("p.qualifier_context", "s.subject", "s.object")} AS family_context,
                coalesce(p.qualifier_conflict, false) OR
                {clinical_context_conflict_sql("p.qualifier_context", "s.subject", "s.object")}
                    AS clinical_context_conflict
            FROM statements s LEFT JOIN population_contexts p ON s.id = p.id
            LEFT JOIN pruned_nodes h ON s.subject = h.id LEFT JOIN pruned_nodes t ON s.object = t.id
            WHERE h.id IS NULL AND t.id IS NULL"""
        )
        conflict_row = connection.execute(
            "SELECT count(*) FROM retained_statements WHERE clinical_context_conflict"
        ).fetchone()
        assert conflict_row is not None
        if conflict_row[0]:
            raise ValueError(f"conflicting clinical contexts on {conflict_row[0]} statements")
        connection.execute(
            "CREATE TABLE relations AS SELECT predicate AS id, row_number() OVER (ORDER BY predicate)-1 AS idx FROM (SELECT DISTINCT predicate FROM retained_statements)"
        )
        connection.execute(
            "CREATE TABLE types AS SELECT categories, row_number() OVER (ORDER BY categories)-1 AS idx FROM (SELECT DISTINCT list_sort(categories) AS categories FROM entities)"
        )
        connection.execute(
            """COPY (
                SELECT e.id, e.idx, e.categories, e.mapping_status,
                       CAST(coalesce(t.idx, 0) AS BIGINT) AS type_set_id
                FROM entities e LEFT JOIN types t ON list_sort(e.categories) = t.categories
                ORDER BY e.idx)
               TO '{entities}' (FORMAT PARQUET, COMPRESSION ZSTD)""".format(entities=root / "entities.parquet")
        )
        for name in ("relations", "types"):
            connection.execute(f"COPY {name} TO '{root / (name + '.parquet')}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        train_bound, valid_bound = split_bounds(runtime.split)
        seed = str(runtime.split.seed)
        # One streaming COPY replaces the per-row Python loop and its write-mode
        # array files. group_id and split are computed in SQL; the split CASE is
        # pinned to the Python reference by tests/test_prepare_topology.py.
        connection.execute(
            """COPY (
                SELECT row_number() OVER (ORDER BY g.id) - 1 AS index, g.id AS statement_id, g.group_id,
                    CAST(CASE WHEN g.role = 'schema' AND g.family_context IS NULL THEN 3
                        WHEN ('0x' || substr(sha256(? || chr(0) || g.group_id), 1, 16))::UBIGINT
                             < ('0x' || ?)::UBIGINT THEN 0
                        WHEN ('0x' || substr(sha256(? || chr(0) || g.group_id), 1, 16))::UBIGINT
                             < ('0x' || ?)::UBIGINT THEN 1
                        ELSE 2 END AS TINYINT) AS split,
                    CAST(g.context_id AS BIGINT) AS context_id,
                    CAST(g.head AS BIGINT) AS head, CAST(g.relation AS BIGINT) AS relation_id,
                    CAST(g.tail AS BIGINT) AS tail
                FROM (
                    SELECT s.id, s.relation_role AS role, s.family_context,
                        h.idx AS head, r.idx AS relation, t.idx AS tail, coalesce(f.idx, -1) AS context_id,
                        CASE WHEN s.family_context IS NOT NULL THEN sha256('family' || chr(0) || s.family_context)
                             ELSE {group_sql} END AS group_id
                    FROM retained_statements s JOIN entities h ON s.subject = h.id JOIN entities t ON s.object = t.id
                    JOIN relations r ON s.predicate = r.id
                    LEFT JOIN entities f ON s.qualifier_context = f.id AND f.id <> s.subject AND f.id <> s.object) g
                ORDER BY g.id)
               TO '{topology}' (FORMAT PARQUET, COMPRESSION ZSTD)""".format(
                topology=root / "topology.parquet",
                group_sql=load_topology_config().group_sql("s.subject", "s.predicate", "s.object"),
            ),
            [seed, train_bound, seed, valid_bound],
        )
        topology_rows = connection.execute(
            f"SELECT count(*) FROM read_parquet('{root / 'topology.parquet'}')"
        ).fetchone()
        assert topology_rows is not None
        if topology_rows[0] != total:
            raise ValueError("statement topology row count mismatch")
        # Shard sampling needs random access to the topology. It runs from RAM at a
        # documented budget of roughly 26 bytes per statement; see
        # .ralph/specs/performance-and-memory.md.
        topology = pq.read_table(
            root / "topology.parquet", columns=["head", "tail", "relation_id", "split", "context_id"]
        )
        arrays = {
            "head": topology.column("head").to_numpy(zero_copy_only=False),
            "tail": topology.column("tail").to_numpy(zero_copy_only=False),
            "relation_id": topology.column("relation_id").to_numpy(zero_copy_only=False),
            "split": topology.column("split").to_numpy(zero_copy_only=False),
            "context_id": topology.column("context_id").to_numpy(zero_copy_only=False),
            "type_set_id": pq.read_table(root / "entities.parquet", columns=["type_set_id"])
            .column("type_set_id")
            .to_numpy(zero_copy_only=False),
        }
        arrays["edge_type_id"] = _edge_type_ids(
            np.stack((arrays["head"], arrays["tail"])), arrays["relation_id"], arrays["split"], arrays["type_set_id"]
        )
        tensors = {name: save_tensor(root, name, values) for name, values in arrays.items()}
        relation_count = connection.execute("SELECT count(*) FROM relations").fetchone()
        assert relation_count is not None
        fields, feature_artifact = prepare_features(connection, source, root, entity_count, total)
        # An explicit backend overrides the conservative size threshold; production
        # snapshots with a bounded sampler budget force one instead of relying on `auto`.
        backend = resolve_sampling_backend(runtime.batch, statements=total, entities=entity_count)
        in_memory = backend == "memory"
        examples = write_batch_shards(root, arrays, runtime, in_memory=in_memory)
        checksums = {
            str(path.relative_to(root)): sha256_file(path)
            for path in sorted(root.rglob("*"))
            if path.is_file() and "spill" not in path.parts
        }
        vocabularies = {}
        for name in ("entities", "relations", "types"):
            rows = connection.execute(f"SELECT count(*) FROM {name}").fetchone()
            assert rows is not None
            vocabularies[name] = VocabularyArtifact(
                path=f"{name}.parquet", rows=rows[0], sha256=checksums[f"{name}.parquet"]
            )
        unresolved_contexts = connection.execute(
            "SELECT count(*) FROM retained_statements WHERE family_context IS NOT NULL "
            "AND family_context NOT IN (SELECT id FROM entities)"
        ).fetchone()
        assert unresolved_contexts is not None
        clinical_rows = connection.execute(f"""
            SELECT s.family_context, t.split, count(*) AS statements
            FROM retained_statements s
            JOIN read_parquet('{root / "topology.parquet"}') t ON s.id = t.statement_id
            WHERE s.family_context IS NOT NULL
            GROUP BY s.family_context, t.split
            ORDER BY s.family_context
            """).fetchall()
        clinical_groups = [
            ClinicalGroupManifest(
                id=context,
                kind="family" if context.startswith("CED:Family_") else "case_report",
                split=("train", "validation", "test", "schema")[split],
                statements=count,
            )
            for context, split, count in clinical_rows
        ]
        result = DatasetManifest(
            dataset_id=dataset_id,
            snapshot_id=snapshot,
            seed=runtime.split.seed,
            view=view,
            unresolved_family_contexts=unresolved_contexts[0],
            sampling_backend=backend,
            batch=runtime.batch,
            clinical_groups=clinical_groups,
            pruning=pruning,
            entities=entity_count,
            relations=relation_count[0],
            statements=total,
            edge_type_count=1 + int(arrays["edge_type_id"].max()) if total else 0,
            tensors=tensors,
            batches=examples,
            feature_fields=fields,
            features=feature_artifact,
            checksums=checksums,
            vocabularies=vocabularies,
        )
        atomic_write_json(root / "manifest.json", result.model_dump(mode="json"))
    finally:
        connection.close()
    root.rename(target)
    return target
