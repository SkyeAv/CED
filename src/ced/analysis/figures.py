from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from ced.acquisition.base import atomic_write_json
from ced.analysis.io import read_table
from ced.analysis.schemas import TABLE_PATHS


def _save(figure: Any, root: Path, name: str) -> None:
    destination = root / "paper/figures"
    destination.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        path = destination / f"{name}.{extension}"
        temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
        metadata = {"Title": name, "Creator": "CED reproducible analysis", "CreationDate": None}
        figure.savefig(
            temporary, format=extension, dpi=300 if extension == "png" else None, bbox_inches="tight", metadata=metadata
        )
        temporary.replace(path)
    figure.clear()


def _workflow(root: Path, plt: Any) -> None:
    families = read_table(root, "family_profiles").num_rows
    stats = read_table(root, "inference_stats").to_pylist()
    figure, axis = plt.subplots(figsize=(7.2, 2.8))
    axis.axis("off")
    boxes = [
        (0.02, "Canonical CED graph\nand prepared tensors"),
        (0.27, f"Model hidden states\nand scores ({len(stats)} runs)"),
        (0.52, f"{families} families\nweighted stability analysis"),
        (0.77, "Parquet + HF splits\nfigures and scorecards"),
    ]
    for x, text in boxes:
        axis.add_patch(plt.Rectangle((x, 0.3), 0.2, 0.4, facecolor="#E8F1F8", edgecolor="#24506E", linewidth=1.2))
        axis.text(x + 0.1, 0.5, text, ha="center", va="center", fontsize=9)
    for x in (0.22, 0.47, 0.72):
        axis.annotate("", xy=(x + 0.05, 0.5), xytext=(x, 0.5), arrowprops={"arrowstyle": "->", "color": "#24506E"})
    axis.text(0.02, 0.1, "All reported scores are association scores, not clinical-benefit probabilities.", fontsize=8)
    _save(figure, root, "figure-1-workflow")


def _family_atlas(root: Path, plt: Any, primary_weighting: str) -> None:
    from matplotlib import colormaps

    coordinates = read_table(root, "datamap_coordinates").to_pylist()
    features = read_table(root, "family_features").to_pylist()
    stability = read_table(root, "cluster_stability").to_pylist()
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    full = [row for row in coordinates if row["view"] == "full_graph" and row["entity_kind"] == "family"]
    background = [row for row in coordinates if row["view"] == "full_graph" and row["entity_kind"] != "family"]
    if background:
        axes[0].scatter(
            [row["x"] for row in background], [row["y"] for row in background], s=6, c="#C8CDD2", alpha=0.35
        )
    clusters = sorted({row["cluster_id"] for row in full})
    palette = colormaps["Set2"].resampled(max(len(clusters), 3))
    for cluster in clusters:
        selected = [row for row in full if row["cluster_id"] == cluster]
        axes[0].scatter(
            [row["x"] for row in selected],
            [row["y"] for row in selected],
            s=30,
            label=f"Cluster {cluster}",
            color=palette(cluster),
        )
    for row in full:
        axes[0].annotate(
            row["entity_id"].replace("CED:Family_", "F"),
            (row["x"], row["y"]),
            fontsize=6,
            xytext=(2, 2),
            textcoords="offset points",
        )
    axes[0].set(title="A. Full-graph family datamap", xlabel="UMAP 1", ylabel="UMAP 2")
    axes[0].legend(fontsize=7, frameon=False)
    phenotypes = sorted({row["feature_id"] for row in features if row["feature_kind"] == "phenotype"})
    variance = {
        feature: np.nanvar(
            [
                row["affected_fraction"] if row["observed"] else np.nan
                for row in features
                if row["feature_id"] == feature
            ]
        )
        for feature in phenotypes
    }
    selected_features = sorted(phenotypes, key=lambda feature: (-variance[feature], feature))[:25]
    families = sorted({row["family_id"] for row in features}, key=lambda value: int(value.rsplit("_", 1)[1]))
    feature_names = {row["feature_id"]: row["feature_name"] for row in features}
    matrix = np.full((len(families), len(selected_features)), np.nan)
    zeros: list[tuple[int, int]] = []
    family_index = {family: index for index, family in enumerate(families)}
    feature_index = {feature: index for index, feature in enumerate(selected_features)}
    for row in features:
        if row["feature_id"] not in feature_index or row["feature_kind"] != "phenotype":
            continue
        i, j = family_index[row["family_id"]], feature_index[row["feature_id"]]
        if row["observed"]:
            matrix[i, j] = row["affected_fraction"] if row["affected_fraction"] is not None else np.nan
        if row["observed_zero"]:
            zeros.append((i, j))
    image = axes[1].imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    image.cmap.set_bad("#E5E5E5")
    axes[1].scatter(
        [j for i, j in zeros],
        [i for i, j in zeros],
        marker="o",
        facecolors="none",
        edgecolors="black",
        s=12,
        linewidths=0.5,
        label="Observed zero",
    )
    axes[1].set(
        title="B. Direct clinical fractions",
        xticks=np.arange(len(selected_features)),
        xticklabels=[feature_names[feature] for feature in selected_features],
        yticks=np.arange(len(families)),
        yticklabels=[family.replace("CED:Family_", "F") for family in families],
    )
    axes[1].tick_params(axis="x", rotation=90, labelsize=6)
    axes[1].tick_params(axis="y", labelsize=6)
    figure.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04, label="Affected fraction")
    aggregate = [
        row
        for row in stability
        if row["resample_kind"] == "aggregate" and row["view"] == "full_graph" and row["weighting"] == primary_weighting
    ]
    aggregate.sort(key=lambda row: row["k"])
    axes[2].plot([row["k"] for row in aggregate], [row["ari_to_primary"] for row in aggregate], "o-", label="Mean ARI")
    axes[2].plot([row["k"] for row in aggregate], [row["silhouette"] for row in aggregate], "s--", label="Silhouette")
    for row in aggregate:
        if row["selected"]:
            axes[2].axvline(row["k"], color="#777777", linewidth=1, linestyle=":", label="Selected k")
    axes[2].set(
        title="C. Prespecified cluster selection",
        xlabel="k",
        ylabel="Metric",
        xticks=[row["k"] for row in aggregate],
        ylim=(-1.05, 1.05),
    )
    axes[2].legend(fontsize=7, frameon=False)
    figure.tight_layout()
    _save(figure, root, "figure-2-family-atlas")


def _treatment_figure(root: Path, plt: Any) -> None:
    connection = duckdb.connect()
    try:
        top = (
            connection.execute(
                """SELECT family_id, candidate_id, candidate_name, raw_score_mean FROM read_parquet(?)
            WHERE candidate_kind = 'drug' AND association_status LIKE 'new_%' AND unflagged
            ORDER BY raw_score_mean DESC, family_id, candidate_id LIMIT 20""",
                [str(root / TABLE_PATHS["family_treatment_rankings"])],
            )
            .fetch_arrow_table()
            .to_pylist()
        )
    finally:
        connection.close()
    predictions = read_table(root, "calibration_predictions").to_pylist()
    metrics = read_table(root, "calibration_metrics").to_pylist()
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    top.reverse()
    axes[0].barh(
        [f"{row['family_id'].replace('CED:Family_', 'F')}: {row['candidate_name'][:22]}" for row in top],
        [row["raw_score_mean"] for row in top],
        color="#377EB8",
    )
    axes[0].set(title="A. Top unflagged novel associations", xlabel="Raw association score")
    axes[0].tick_params(axis="y", labelsize=6)
    fitted = [row for row in metrics if row["split"] == "test" and row["status"] == "fitted"]
    if fitted:
        predicate, scope = sorted((row["predicate"], row["scope"]) for row in fitted)[0]
        selected = [
            row
            for row in predictions
            if row["split"] == "test"
            and row["predicate"] == predicate
            and row["scope"] == scope
            and row["probability_mean"] is not None
        ]
        axes[1].scatter(
            [row["probability_mean"] for row in selected],
            [row["label"] + (0.02 if index % 2 else -0.02) for index, row in enumerate(selected)],
            s=8,
            alpha=0.4,
        )
        axes[1].set(
            title=f"B. Test calibration: {predicate}",
            xlabel="Calibrated association probability",
            ylabel="Observed label",
            ylim=(-0.1, 1.1),
        )
    else:
        axes[1].text(
            0.5, 0.5, "Insufficient validation support\nfor calibrated probabilities", ha="center", va="center"
        )
        axes[1].set(title="B. Calibration status")
        axes[1].axis("off")
    test = [row for row in predictions if row["split"] == "test"]
    by_predicate: dict[str, list[float]] = {}
    for row in test:
        by_predicate.setdefault(row["predicate"], []).append(row["raw_score_mean"])
    if by_predicate:
        axes[2].boxplot(
            [values for _, values in sorted(by_predicate.items())],
            tick_labels=[key for key, _ in sorted(by_predicate.items())],
        )
    else:
        axes[2].text(0.5, 0.5, "No held-out treatment targets", ha="center", va="center")
        axes[2].axis("off")
    axes[2].set(title="C. Held-out raw score distributions", ylabel="Raw association score")
    axes[2].tick_params(axis="x", rotation=20)
    figure.tight_layout()
    _save(figure, root, "figure-3-treatment-predictions")


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _paper_tables(root: Path, primary_weighting: str) -> None:
    profiles = read_table(root, "family_profiles").to_pylist()
    assignments = read_table(root, "cluster_assignments").to_pylist()
    frequencies = read_table(root, "family_assignment_frequency").to_pylist()
    stability = read_table(root, "cluster_stability").to_pylist()
    selected_k = frequencies[0]["k"] if frequencies else None
    first_run = next(
        row["run_id"]
        for row in stability
        if row["resample_kind"] == "primary"
        and row["view"] == "full_graph"
        and row["weighting"] == primary_weighting
        and row["k"] == selected_k
    )
    primary = {
        row["family_id"]: row["cluster_id"]
        for row in assignments
        if row["view"] == "full_graph"
        and row["weighting"] == primary_weighting
        and row["k"] == selected_k
        and row["run_id"] == first_run
        and row["resample_kind"] == "primary"
    }
    flags = {row["family_id"]: row for row in frequencies if row["cluster_id"] == primary.get(row["family_id"])}
    _csv(
        root / "paper/table-1-family-cluster-characteristics.csv",
        [
            {
                "family_id": row["family_id"],
                "n_family": row["n_family"],
                "cluster_id": primary[row["family_id"]],
                "representative": flags[row["family_id"]]["representative"],
                "boundary": flags[row["family_id"]]["boundary"],
            }
            for row in profiles
        ],
    )
    _csv(
        root / "paper/table-2-family-size-sensitivity.csv",
        [
            {
                field: row[field]
                for field in ("view", "weighting", "k", "ari_to_primary", "silhouette", "selection_score", "selected")
            }
            for row in stability
            if row["resample_kind"] == "aggregate"
        ],
    )
    scorecards = read_table(root, "family_scorecards").to_pylist()
    _csv(root / "paper/table-3-predicted-treatments.csv", scorecards)
    calibrations = read_table(root, "calibration_metrics").to_pylist()
    summary = {
        "analysis_id": root.name.removesuffix(".partial"),
        "selected_k": selected_k,
        "families": len(profiles),
        "model_runs": read_table(root, "inference_stats").num_rows,
        "scorecards": len(scorecards),
        "calibrated_predicates": len(
            {
                row["calibration_id"]
                for row in calibrations
                if row["status"] == "fitted" and row["split"] == "validation"
            }
        ),
        "probability_semantics": "calibrated association probability only; never clinical-benefit probability",
    }
    atomic_write_json(root / "paper/analysis-summary.json", summary)


def generate_figures(root: Path) -> None:
    """Regenerate every figure and paper table exclusively from immutable parquet inputs."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    configuration = json.loads((root / "analysis-configuration.json").read_text())
    primary_weighting = configuration["settings"]["primary_weighting"]
    _workflow(root, plt)
    _family_atlas(root, plt, primary_weighting)
    _treatment_figure(root, plt)
    _paper_tables(root, primary_weighting)
