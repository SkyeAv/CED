from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from ced.acquisition import pipeline as acquisition
from ced.acquisition.pipeline import SourceArtifacts
from ced.config.models import RuntimeConfig
from ced.config.sources import AdapterMapping, ArtifactSpec, LocalAcquisition, ProvenanceConfig, SourceConfig
from ced.kg import pipeline
from ced.model.rebuild import create_rebuild_report
from ced.model.schemas import TextReuse

SNAPSHOT = "a" * 64
DATASET = "b" * 64


def _write_manifests(root: Path) -> tuple[Path, Path, dict[str, int]]:
    snapshot = root / "snapshots" / SNAPSHOT
    dataset = root / "datasets" / DATASET
    snapshot.mkdir(parents=True)
    dataset.mkdir(parents=True)
    (snapshot / "manifest.json").write_text(json.dumps({"snapshot_hash": SNAPSHOT}), encoding="utf-8")
    groups = [f"CED:Family_{index}" for index in range(1, 25)]
    groups += [f"CED:Case_Report_PMC{index}" for index in range(1, 39)]
    tensor = {"path": "unused.safetensors", "dtype": "int64", "shape": [len(groups)], "sha256": "0" * 64}
    document = {
        "dataset_id": DATASET,
        "snapshot_id": SNAPSHOT,
        "seed": 20261110,
        "entities": 1,
        "relations": 1,
        "statements": len(groups),
        "edge_type_count": 1,
        "tensors": {
            **dict.fromkeys(("head", "tail", "relation_id", "split", "context_id", "edge_type_id"), tensor),
            "type_set_id": tensor | {"shape": [1]},
        },
        "clinical_groups": [
            {
                "id": group,
                "kind": "family" if group.startswith("CED:Family_") else "case_report",
                "split": "train",
                "statements": 1,
            }
            for group in groups
        ],
    }
    (dataset / "manifest.json").write_text(json.dumps(document), encoding="utf-8")
    return snapshot / "manifest.json", dataset / "manifest.json", dict.fromkeys(groups, 1)


def test_rebuild_report_is_deterministic_and_reconciles_all_groups(tmp_path: Path) -> None:
    snapshot, dataset, expected = _write_manifests(tmp_path)
    reuse = TextReuse(texts_total=12, texts_reused=10, texts_encoded_new=2)
    first = create_rebuild_report(
        snapshot_manifest=snapshot,
        dataset_manifest=dataset,
        expected_group_statements=expected,
        reuse=reuse,
        encoder_key="encoder",
        text_records=20,
        status="passed",
        gpu_used=True,
    )
    second = create_rebuild_report(
        snapshot_manifest=snapshot,
        dataset_manifest=dataset,
        expected_group_statements=dict(reversed(list(expected.items()))),
        reuse=reuse,
        encoder_key="encoder",
        text_records=20,
        status="passed",
        gpu_used=True,
    )
    assert first == second
    assert (first.clinical_groups, first.families, first.case_reports) == (62, 24, 38)
    assert first.downloads == 0
    assert first.gpu == "wenceslaus_p100"
    assert first.texts_total == first.texts_reused + first.texts_encoded_new
    assert first.phenotype_normalizations_applied == 0
    expected["CED:Family_1"] = 2
    with pytest.raises(ValueError, match="statement counts do not match"):
        create_rebuild_report(
            snapshot_manifest=snapshot,
            dataset_manifest=dataset,
            expected_group_statements=expected,
            reuse=reuse,
            encoder_key="encoder",
            text_records=20,
            status="passed",
            gpu_used=True,
        )


def test_text_reuse_rejects_invalid_partitions_and_bounds() -> None:
    with pytest.raises(ValueError, match="do not partition"):
        TextReuse(texts_total=2, texts_reused=2, texts_encoded_new=1)
    with pytest.raises(ValueError, match="between zero and the unique total"):
        TextReuse.planned(1, 2)
    with pytest.raises(ValueError, match="between zero and the unique total"):
        TextReuse.planned(-1, 0)


def test_blocked_report_preserves_missing_texts_and_requires_a_reason(tmp_path: Path) -> None:
    snapshot, dataset, expected = _write_manifests(tmp_path)
    blocked = create_rebuild_report(
        snapshot_manifest=snapshot,
        dataset_manifest=dataset,
        expected_group_statements=expected,
        reuse=TextReuse.planned(12, 2),
        encoder_key="encoder",
        text_records=20,
        status="blocked",
        gpu_used=False,
        failure_reason="pinned Gemma and Qwen weights are absent from offline caches",
    )
    assert (blocked.texts_reused, blocked.texts_encoded_new, blocked.texts_missing) == (10, 0, 2)
    with pytest.raises(ValueError, match="blocked rebuild requires missing texts, a reason"):
        create_rebuild_report(
            snapshot_manifest=snapshot,
            dataset_manifest=dataset,
            expected_group_statements=expected,
            reuse=TextReuse.planned(12, 0),
            encoder_key="encoder",
            text_records=20,
            status="blocked",
            gpu_used=False,
            failure_reason="no missing texts",
        )


def test_cached_build_is_deterministic_without_fetch_or_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "downloads" / "fixture"
    root.mkdir(parents=True)
    (root / "nodes.ndjson").write_text(
        '{"id":"X:1","name":"One","category":["biolink:Gene"]}\n'
        '{"id":"X:2","name":"Two","category":["biolink:Disease"]}\n',
        encoding="utf-8",
    )
    (root / "edges.ndjson").write_text(
        '{"id":"e1","subject":"X:1","predicate":"biolink:related_to","object":"X:2"}\n', encoding="utf-8"
    )
    source = SourceConfig(
        name="fixture",
        adapter="kgx_ndjson",
        artifacts=[
            ArtifactSpec(path="nodes.ndjson", role="nodes"),
            ArtifactSpec(path="edges.ndjson", role="edges"),
        ],
        acquisition=LocalAcquisition(backend="local", root=root),
        provenance=ProvenanceConfig(title="fixture", license_name="CC0", provided_by="infores:fixture"),
        mapping=AdapterMapping(options={}),
    )
    located = SourceArtifacts(
        source=source,
        files={},
        members={"nodes": [root / "nodes.ndjson"], "edges": [root / "edges.ndjson"]},
    )
    monkeypatch.setattr(pipeline, "require_cpu_worker", lambda config: None)
    monkeypatch.setattr(pipeline, "require_disk", lambda path, required, reserve: None)
    monkeypatch.setattr(pipeline, "load_sources", lambda directory: {"fixture": source})
    monkeypatch.setattr(pipeline, "select_sources", lambda *args, **kwargs: [source])
    monkeypatch.setattr(pipeline, "locate_source", lambda config, selected: located)

    def no_fetch(*args: object, **kwargs: object) -> None:
        raise AssertionError("a cached rebuild must not fetch sources")

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("a cached rebuild must not open network connections")

    monkeypatch.setattr(acquisition, "fetch_sources", no_fetch)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    runtimes = [
        RuntimeConfig(remote_project=tmp_path / name, artifact_root=Path("artifacts"), disk_reserve_gb=0)
        for name in ("first", "second")
    ]
    snapshots = [pipeline.build_graph(runtime, ["fixture"]) for runtime in runtimes]
    assert snapshots[0].name == snapshots[1].name
    assert all(path.is_dir() for path in snapshots)
    assert all(not runtime.artifact_path("downloads").exists() for runtime in runtimes)
