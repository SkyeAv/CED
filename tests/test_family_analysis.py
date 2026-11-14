from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from analysis_support import canonical_records, settings

from ced.analysis.families import build_family_inputs, wilson_interval
from ced.analysis.io import (
    finalize_manifest,
    hf_configs,
    read_table,
    update_manifest_artifacts,
    validate_analysis,
    write_table,
)
from ced.kg.writer import NODE_SCHEMA, STATEMENT_SCHEMA


def inputs():
    nodes, statements = canonical_records()
    return build_family_inputs(
        pa.Table.from_pylist(statements, schema=STATEMENT_SCHEMA),
        pa.Table.from_pylist(nodes, schema=NODE_SCHEMA),
        settings(),
        model_counts=(2, 1),
    )


def test_family_profiles_preserve_zero_missing_counts_and_provenance() -> None:
    result = inputs()
    assert [row["n_family"] for row in result.profiles] == [4, 8, 12, 16]
    assert result.profiles[0]["verified_variants"] == ["CED:Variant_1"]
    assert result.profiles[0]["full_model_count"] == 2
    features = {(row["family_id"], row["feature_id"]): row for row in result.features}
    zero = features[("CED:Family_1", "HP:P0")]
    assert zero["observed"]
    assert zero["observed_zero"]
    assert zero["affected_fraction"] == 0
    assert zero["affected_count"] == 0
    assert not zero["count_derived"]
    assert zero["statement_id"] == "phenotype-p0-1"
    assert zero["publication_id"] == "PMID:2564495"
    missing = features[("CED:Family_3", "HP:P1")]
    assert not missing["observed"]
    assert not missing["observed_zero"]
    assert missing["affected_fraction"] is None
    assert missing["denominator"] is None
    derived = features[("CED:Family_2", "HP:P1")]
    assert derived["affected_count"] == 4
    assert derived["count_derived"]
    assert derived["derivation"] == "reported_family_fraction_legacy_effect_type_odds_ratio"
    assert derived["uncertainty_low"] < derived["affected_fraction"] < derived["uncertainty_high"]
    assert all(row["sources_json"] == "[]" for row in result.evidence)


def test_family_matrix_distinguishes_observed_zero_and_missing() -> None:
    result = inputs()
    p0 = result.feature_columns.index("phenotype:HP:P0")
    p1 = result.feature_columns.index("phenotype:HP:P1")
    assert result.matrix[0, 2 * p0 : 2 * p0 + 2].tolist() == [0.0, 1.0]
    assert result.matrix[2, 2 * p1 : 2 * p1 + 2].tolist() == [0.0, 0.0]
    assert result.matrix_without_genotype.shape[1] == 2 * sum(
        column.startswith("phenotype:") for column in result.feature_columns
    )


def test_family_input_rejects_missing_family_and_conflicting_sizes() -> None:
    nodes, statements = canonical_records()
    with pytest.raises(ValueError, match="incomplete"):
        build_family_inputs(
            pa.Table.from_pylist(statements, schema=STATEMENT_SCHEMA),
            pa.Table.from_pylist(nodes[1:], schema=NODE_SCHEMA),
            settings(),
        )
    conflict = dict(statements[0])
    conflict.update(id="mutation-conflict", attributes_json=json.dumps({"study_size": 999}))
    with pytest.raises(ValueError, match="one verified family size"):
        build_family_inputs(
            pa.Table.from_pylist([*statements, conflict], schema=STATEMENT_SCHEMA),
            pa.Table.from_pylist(nodes, schema=NODE_SCHEMA),
            settings(),
        )


def test_family_input_rejects_invalid_fraction_and_unrelated_odds_ratio() -> None:
    nodes, statements = canonical_records()
    invalid = next(row for row in statements if row["id"] == "phenotype-p0-1")
    invalid["attributes_json"] = json.dumps(
        {"study_size": 4, "effect_size": 1.5, "effect_type": "odds_ratio", "ced_source_config": "/families/test.yaml"}
    )
    with pytest.raises(ValueError, match="outside"):
        build_family_inputs(
            pa.Table.from_pylist(statements, schema=STATEMENT_SCHEMA),
            pa.Table.from_pylist(nodes, schema=NODE_SCHEMA),
            settings(),
        )


def test_wilson_interval_bounds_and_validation() -> None:
    low, high = wilson_interval(0, 10)
    assert low == 0
    assert 0 < high < 1
    assert wilson_interval(10, 10)[1] == pytest.approx(1)
    for count, denominator in ((-1, 10), (11, 10), (0, 0)):
        with pytest.raises(ValueError, match="Wilson"):
            wilson_interval(count, denominator)


def test_parquet_schema_roundtrip_and_hf_split_layout(tmp_path: Path) -> None:
    result = inputs()
    write_table(tmp_path, "family_profiles", result.profiles)
    write_table(tmp_path, "family_features", result.features)
    assert read_table(tmp_path, "family_profiles").num_rows == 4
    restored = {
        (row["family_id"], row["feature_id"]): row for row in read_table(tmp_path, "family_features").to_pylist()
    }
    assert restored[("CED:Family_1", "HP:P0")]["observed_zero"]
    assert not restored[("CED:Family_3", "HP:P1")]["observed"]
    metadata = pq.read_schema(tmp_path / "families/family-features.parquet").metadata
    assert metadata[b"ced:table"] == b"family_features"
    configs = hf_configs("ab-test")
    features = next(config for config in configs if config["config_name"] == "analysis-ab-test-family-features")
    assert features["data_files"] == [
        {"split": "families", "path": "analysis/ab-test/families/family-features.parquet"}
    ]
    assert any(config["config_name"] == "analysis-ab-test-scores" for config in configs)
    assert all("explanation" not in config["config_name"] for config in configs)


def test_manifest_checksums_and_figure_update_do_not_change_tables(tmp_path: Path) -> None:
    result = inputs()
    write_table(tmp_path, "family_profiles", result.profiles)
    manifest = finalize_manifest(tmp_path, {"settings": {}}, [])
    table_digest = manifest.artifacts["families/family-profiles.parquet"].sha256
    (tmp_path / "paper/figures").mkdir(parents=True)
    (tmp_path / "paper/figures/figure.png").write_bytes(b"figure")
    updated = update_manifest_artifacts(tmp_path)
    assert updated.artifacts["families/family-profiles.parquet"].sha256 == table_digest
    assert "paper/figures/figure.png" in updated.artifacts
    assert validate_analysis(tmp_path).analysis_id == tmp_path.name
    (tmp_path / "paper/figures/figure.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        validate_analysis(tmp_path)
