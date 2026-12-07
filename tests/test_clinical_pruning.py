from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ced.acquisition.base import sha256_file
from ced.model.clinical_profile import TARGET_KINDS, ClinicalStatement
from ced.model.clinical_pruning import (
    PruningConfig,
    PruningViewResult,
    adopt_pruning_views,
    build_pruning_report,
    compare_selected_methods,
    load_pruning_config,
    materialize_pruning_view,
    read_pruning_view,
    write_pruning_view,
)


def row(
    statement_id: str,
    *,
    predicate: str = "biolink:affects",
    group: str = "CED:Family_1",
    subject: str = "MONDO:0007542",
    object_id: str | None = None,
    effect_size: float | None = None,
    source: str = "src/ced/graphs/tables/case-reports/PMC1/clinical-manifestation-x.yaml",
    fold: int | None = 0,
) -> ClinicalStatement:
    attributes: dict[str, object] = {"ced_source_config": source}
    if effect_size is not None:
        attributes["effect_size"] = effect_size
    return ClinicalStatement(
        group,
        "cv",
        subject,
        predicate,
        group if object_id is None else object_id,
        statement_id,
        json.dumps(attributes, sort_keys=True),
        "{}",
        fold,
    )


def source_metadata() -> dict[str, str]:
    return {
        "snapshot_id": "a" * 64,
        "snapshot_manifest_sha256": "b" * 64,
        "dataset_id": "c" * 64,
        "split_id": "d" * 64,
    }


def test_checked_in_preregistration_binds_frozen_evidence_and_tolerances() -> None:
    config = load_pruning_config()
    assert config.preregistration_id == "us018-pruning-v1"
    assert config.selection_mode == "grouped_kfold_cv"
    assert config.cv_folds == 5
    assert config.mrr_tolerance == config.other_kind_hits10_tolerance == 0.02
    assert len(config.views) == 4
    assert {view.rule for view in config.views} == {
        "duplicate_collapse",
        "hub_exclusion",
        "source_scoped_exclusion",
        "nonclinical_exclusion",
    }
    assert len(config.grid_sha256) == 64
    payload = config.canonical_payload()
    payload["views"] = [config.views[0].model_dump(mode="json"), config.views[0].model_dump(mode="json")]
    with pytest.raises(ValueError, match="unique"):
        PruningConfig.model_validate(payload)


def test_views_are_deterministic_and_raw_snapshot_bytes_are_unchanged(tmp_path: Path) -> None:
    raw = tmp_path / "snapshot.parquet"
    raw.write_bytes(b"immutable raw evidence")
    before = sha256_file(raw)
    statements = [row("b"), row("a", group="CED:Family_2")]
    view = load_pruning_config().views[-1]
    first = materialize_pruning_view(statements, view, source=source_metadata())
    second = materialize_pruning_view(list(reversed(statements)), view, source=source_metadata())
    assert first.statements == second.statements
    assert first.document["view_sha256"] == second.document["view_sha256"]
    assert first.document["raw_evidence_deleted"] is False
    path = write_pruning_view(first, tmp_path / "view.json")
    write_pruning_view(second, path)
    loaded, document = read_pruning_view(path)
    assert loaded == first.statements
    assert document["view_sha256"] == first.document["view_sha256"]
    assert sha256_file(raw) == before
    conflicting = PruningViewResult(first.statements, first.document | {"view_sha256": "0" * 64})
    with pytest.raises(ValueError, match="immutable"):
        write_pruning_view(conflicting, path)
    tampered = tmp_path / "tampered-statements.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["statements_sha256"] = "0" * 64
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="statement checksum differs"):
        read_pruning_view(tampered)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["view_sha256"] = "0" * 64
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="identity checksum differs"):
        read_pruning_view(tampered)


def test_duplicate_collapse_preserves_distinct_quantitative_evidence() -> None:
    duplicate_a = row(
        "a", predicate="biolink:has_phenotype", subject="CED:Family_1", object_id="HP:1", effect_size=0.25
    )
    duplicate_b = row(
        "b", predicate="biolink:has_phenotype", subject="CED:Family_1", object_id="HP:1", effect_size=0.25
    )
    distinct = row("c", predicate="biolink:has_phenotype", subject="CED:Family_1", object_id="HP:1", effect_size=0.75)
    result = materialize_pruning_view(
        [duplicate_b, distinct, duplicate_a], load_pruning_config().views[0], source=source_metadata()
    )
    assert [statement.statement_id for statement in result.statements] == ["a", "c"]
    assert result.document["statement_count_before"] == 3
    assert result.document["statement_count_after"] == 2
    assert result.document["semantic_triple_collisions_preserved"] == 1
    assert result.document["target_identity_preserved"] is True


def test_context_prunes_protect_targets_and_validate_background_degrees() -> None:
    target = row("t", predicate="biolink:has_phenotype", subject="CED:Family_1", object_id="HP:1")
    context = row("x")
    hub = load_pruning_config().views[1]
    result = materialize_pruning_view(
        [target, context], hub, source=source_metadata(), background_degrees={"MONDO:0007542": 1000}
    )
    assert result.statements == (target,)
    with pytest.raises(ValueError, match="background degrees are missing"):
        materialize_pruning_view([context], hub, source=source_metadata(), background_degrees={})
    with pytest.raises(ValueError, match="requires background degrees"):
        materialize_pruning_view([context], hub, source=source_metadata())
    scoped = materialize_pruning_view([target, context], load_pruning_config().views[2], source=source_metadata())
    assert scoped.statements == (target,)
    with pytest.raises(ValueError, match="nonempty string"):
        materialize_pruning_view([row("bad", source="")], load_pruning_config().views[2], source=source_metadata())
    nonclinical = load_pruning_config().views[-1].model_dump(mode="json")
    nonclinical["predicates"] = ["biolink:has_phenotype"]
    with pytest.raises(ValueError, match="protected target"):
        type(load_pruning_config().views[-1]).model_validate(nonclinical)


def test_pruning_forbids_test_rows_and_target_identity_changes() -> None:
    with pytest.raises(ValueError, match="forbids final-test"):
        materialize_pruning_view(
            [ClinicalStatement("CED:Family_1", "test", "CED", "biolink:affects", "CED:Family_1", "x")],
            load_pruning_config().views[-1],
            source=source_metadata(),
        )


def selected(method: str, cell_id: str | None = None) -> dict[str, object]:
    return {"selection": {kind: {"method": method, "cell_id": cell_id, "status": "selected"} for kind in TARGET_KINDS}}


def evidence(rank: int, method: str) -> dict[str, object]:
    fold_results = []
    for fold in range(5):
        predictions = [
            {
                "group_id": f"CED:Family_{fold + 1}",
                "kind": kind,
                "object": f"object-{kind}-{fold}",
                "fold": fold,
                "rank": rank,
                "frequency_rank": 20,
                "seen_in_reference": True,
            }
            for kind in TARGET_KINDS
        ]
        fold_results.append({"split": "cv", "fold": fold, "predictions": predictions})
    if method == "frequency":
        return {"baseline_fold_results": {"1.0": {"frequency": fold_results}}, "cell_fold_results": {}}
    return {"baseline_fold_results": {}, "cell_fold_results": {"cell": {"neural": fold_results}}}


def test_direct_selected_method_comparison_has_paired_cluster_cis() -> None:
    comparison = compare_selected_methods(
        selected("frequency"),
        evidence(20, "frequency"),
        selected("neural", "cell"),
        evidence(1, "neural"),
        bootstrap_iterations=100,
        bootstrap_seed=7,
    )
    assert set(comparison) == set(TARGET_KINDS)
    for values in comparison.values():
        assert values["unpruned"]["hits@10"] == 0
        assert values["challenger"]["hits@10"] == 1
        assert values["paired_hits@10"]["difference"] == 1
        assert values["paired_hits@10"]["ci"] == {"lower": 1, "upper": 1}
        assert values["paired_hits@10"]["above_unpruned"] is True
    changed = evidence(1, "neural")
    changed["cell_fold_results"]["cell"]["neural"][0]["predictions"][0]["object"] = "different"  # type: ignore[index]
    with pytest.raises(ValueError, match="target identity differs"):
        compare_selected_methods(selected("frequency"), evidence(20, "frequency"), selected("neural", "cell"), changed)
    with pytest.raises(ValueError, match="must not carry a cell ID"):
        compare_selected_methods(
            selected("frequency", "unexpected"),
            evidence(20, "frequency"),
            selected("frequency"),
            evidence(20, "frequency"),
        )
    with pytest.raises(ValueError, match="evidence is missing"):
        compare_selected_methods(
            selected("frequency"), {"baseline_fold_results": {}}, selected("frequency"), evidence(20, "frequency")
        )


def test_empty_selected_oof_kind_is_unsupported_not_a_crash() -> None:
    empty = evidence(20, "frequency")
    for result in empty["baseline_fold_results"]["1.0"]["frequency"]:  # type: ignore[index]
        result["predictions"] = [prediction for prediction in result["predictions"] if prediction["kind"] != "location"]
    comparison = compare_selected_methods(selected("frequency"), empty, selected("frequency"), empty)
    assert comparison["location"] == {"status": "unsupported", "pooled": False, "reason": "no_oof_targets"}
    assert comparison["phenotype"]["status"] == "supported"


def one_view_config() -> PruningConfig:
    config = load_pruning_config()
    return config.model_copy(update={"views": (config.views[0],)})


def test_adoption_blocks_mrr_and_other_kind_collapse_and_retains_ties() -> None:
    improved = compare_selected_methods(
        selected("frequency"), evidence(20, "frequency"), selected("neural", "cell"), evidence(1, "neural")
    )
    config = one_view_config()
    name = config.views[0].name
    adopted = adopt_pruning_views(config, {name: improved})
    assert all(values["adopted"] for values in adopted.values())
    assert all(values["view"] == name for values in adopted.values())

    collapsed = copy.deepcopy(improved)
    collapsed["treatment"]["paired_mrr"]["difference"] = -0.021
    blocked = adopt_pruning_views(config, {name: collapsed})
    assert not any(values["adopted"] for values in blocked.values())
    assert blocked["treatment"]["reason"] == "mrr_tolerance_exceeded"

    degraded = copy.deepcopy(improved)
    degraded["phenotype"]["paired_hits@10"]["difference"] = -0.021
    blocked = adopt_pruning_views(config, {name: degraded})
    assert blocked["location"]["reason"] == "other_kind_tolerance_exceeded"

    tied = copy.deepcopy(improved)
    for values in tied.values():
        values["paired_hits@10"] |= {
            "difference": 0.0,
            "ci": {"lower": 0.0, "upper": 0.0},
            "above_unpruned": False,
        }
        values["paired_mrr"]["difference"] = 0.0
    retained = adopt_pruning_views(config, {name: tied})
    assert all(values["reason"] == "no_ci_supported_hits10_win" for values in retained.values())
    assert all(values["view"] is None and not values["adopted"] for values in retained.values())


def test_multi_view_adoption_uses_largest_hits10_then_mrr_then_name() -> None:
    improved = compare_selected_methods(
        selected("frequency"), evidence(20, "frequency"), selected("neural", "cell"), evidence(1, "neural")
    )
    config = load_pruning_config()
    names = [view.name for view in config.views]
    comparisons = {name: copy.deepcopy(improved) for name in names}
    for name in names[:2]:
        for values in comparisons[name].values():
            values["paired_hits@10"]["difference"] = 0.5
            values["paired_mrr"]["difference"] = 0.1
    for values in comparisons[names[2]].values():
        values["paired_hits@10"]["difference"] = 0.4
        values["paired_mrr"]["difference"] = 0.9
    for values in comparisons[names[3]].values():
        values["paired_hits@10"]["ci"]["lower"] = 0.0
    adoption = adopt_pruning_views(config, comparisons)
    assert {values["view"] for values in adoption.values()} == {min(names[:2])}
    comparisons[names[1]]["phenotype"]["paired_mrr"]["difference"] = 0.2
    assert adopt_pruning_views(config, comparisons)["phenotype"]["view"] == names[1]
    with pytest.raises(ValueError, match="exactly cover"):
        adopt_pruning_views(config, {names[0]: improved})


def test_report_schema_records_explicit_no_win() -> None:
    config = one_view_config()
    view = materialize_pruning_view([row("a")], config.views[0], source=source_metadata())
    tied = compare_selected_methods(
        selected("frequency"), evidence(20, "frequency"), selected("frequency"), evidence(20, "frequency")
    )
    report = build_pruning_report(config, [view.document], {config.views[0].name: tied})
    assert report["protocol"] == "clinical_pruning_report_v1"
    assert report["raw_evidence_deleted"] is False
    assert report["comparison_mode"] == "grouped_kfold_cv"
    assert report["test_consulted"] is False
    assert report["no_win_outcome"] is True
    assert set(report["adoption"]) == set(TARGET_KINDS)
    assert "statements" not in report["views"][0]
