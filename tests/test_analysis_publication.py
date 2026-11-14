from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest
import yaml
from analysis_support import canonical_records, settings
from test_publication import FakeApi

from ced import publication
from ced.analysis.families import build_family_inputs
from ced.analysis.io import finalize_manifest, write_table
from ced.config.models import RuntimeConfig
from ced.kg.writer import NODE_SCHEMA, STATEMENT_SCHEMA


def test_publish_analysis_uses_same_dataset_and_versioned_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = RuntimeConfig(remote_project=tmp_path, artifact_root=Path("artifacts"), download_retries=1)
    monkeypatch.setattr(publication, "require_cpu_worker", lambda runtime: None)
    root = runtime.artifact_path("reports", "ab-test")
    nodes, statements = canonical_records()
    family = build_family_inputs(
        pa.Table.from_pylist(statements, schema=STATEMENT_SCHEMA),
        pa.Table.from_pylist(nodes, schema=NODE_SCHEMA),
        settings(),
    )
    write_table(root, "family_profiles", family.profiles)
    finalize_manifest(root, {"settings": {}}, [{"run_id": "run-a"}])
    api = FakeApi()
    monkeypatch.setattr(publication, "HfApi", lambda: api)
    publication.publish_analysis(runtime, root)
    assert api.folders[0]["repo_id"] == "SkyeAv/ced"
    assert api.folders[0]["path_in_repo"] == "analysis/ab-test"
    card = api.files["README.md"].decode()
    front = yaml.safe_load(card.split("---")[1])
    names = {config["config_name"] for config in front["configs"]}
    assert "analysis-ab-test-family-profiles" in names
    assert "analysis-ab-test-scores" in names
    assert "ab-test" in card
