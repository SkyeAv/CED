from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, silhouette_score

from ced.config.models import AnalysisSettings


@dataclass(frozen=True)
class EmbeddingView:
    view: str
    run_id: str
    matrix: np.ndarray


@dataclass(frozen=True)
class KMeansResult:
    labels: np.ndarray
    centroids: np.ndarray
    inertia: float
    iterations: int


@dataclass(frozen=True)
class ClusterOutputs:
    assignments: list[dict[str, Any]]
    stability: list[dict[str, Any]]
    co_assignment: list[dict[str, Any]]
    frequencies: list[dict[str, Any]]
    selected: dict[str, Any]


def standardize(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError("clustering matrix must be finite and have at least one feature")
    scale = values.std(axis=0)
    return (values - values.mean(axis=0)) / np.where(scale > 1e-12, scale, 1.0)


def _validate(matrix: np.ndarray, weights: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(matrix, dtype=np.float64)
    family_weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != family_weights.shape[0]:
        raise ValueError("family matrix and weights must align")
    if not 1 <= k <= values.shape[0]:
        raise ValueError("k must be between one and the number of families")
    if not np.isfinite(values).all() or not np.isfinite(family_weights).all() or (family_weights <= 0).any():
        raise ValueError("k-means inputs must be finite with positive family weights")
    return values, family_weights


def _distances(matrix: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    return np.maximum(
        np.square(matrix).sum(axis=1)[:, None] + np.square(centroids).sum(axis=1)[None, :] - 2 * matrix @ centroids.T,
        0,
    )


def _initialize(matrix: np.ndarray, weights: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    chosen = [int(rng.choice(matrix.shape[0], p=weights / weights.sum()))]
    while len(chosen) < k:
        distances = _distances(matrix, matrix[chosen]).min(axis=1)
        distances[chosen] = 0
        probabilities = distances * weights
        if probabilities.sum() <= 0:
            chosen.append(next(index for index in range(matrix.shape[0]) if index not in chosen))
        else:
            chosen.append(int(rng.choice(matrix.shape[0], p=probabilities / probabilities.sum())))
    return matrix[chosen].copy()


def _fit_once(
    matrix: np.ndarray, weights: np.ndarray, k: int, rng: np.random.Generator, max_iterations: int
) -> KMeansResult:
    if max_iterations < 1:
        raise ValueError("k-means max_iterations must be positive")
    centroids = _initialize(matrix, weights, k, rng)
    labels = np.zeros(matrix.shape[0], dtype=np.int32)
    _iteration = 0
    for _iteration in range(1, max_iterations + 1):
        distances = _distances(matrix, centroids)
        labels = distances.argmin(axis=1).astype(np.int32)
        updated = centroids.copy()
        for cluster in range(k):
            selected = labels == cluster
            if selected.any():
                updated[cluster] = np.average(matrix[selected], axis=0, weights=weights[selected])
            else:
                updated[cluster] = matrix[int(np.argmax(distances.min(axis=1) * weights))]
        shift = float(np.square(updated - centroids).sum())
        centroids = updated
        if shift <= 1e-12:
            break
    distances = _distances(matrix, centroids)
    labels = distances.argmin(axis=1).astype(np.int32)
    inertia = float((distances[np.arange(len(labels)), labels] * weights).sum())
    return KMeansResult(labels, centroids, inertia, _iteration)


def weighted_kmeans(
    matrix: np.ndarray,
    weights: np.ndarray,
    k: int,
    *,
    seed: int,
    initializations: int = 50,
    max_iterations: int = 300,
) -> KMeansResult:
    """Weighted k-means++ with deterministic multi-start and family-size objective weights."""
    values, family_weights = _validate(matrix, weights, k)
    best: KMeansResult | None = None
    for initialization in range(initializations):
        rng = np.random.default_rng([seed, k, initialization])
        result = _fit_once(values, family_weights, k, rng, max_iterations)
        if best is None or result.inertia < best.inertia - 1e-12:
            best = result
    assert best is not None
    return best


def align_labels(reference: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """Align arbitrary integer cluster IDs by maximum overlap with a reference partition."""
    if reference.shape != labels.shape:
        raise ValueError("cluster label vectors must align")
    overlap = np.zeros((k, k), dtype=np.int64)
    for wanted, observed in zip(reference, labels, strict=True):
        overlap[int(observed), int(wanted)] += 1
    observed_indices, reference_indices = linear_sum_assignment(-overlap)
    mapping = dict(zip(observed_indices, reference_indices, strict=True))
    return np.array([mapping[int(label)] for label in labels], dtype=np.int32)


def _silhouette(matrix: np.ndarray, labels: np.ndarray) -> float | None:
    if len(set(labels.tolist())) < 2 or len(set(labels.tolist())) == len(labels):
        return None
    return float(silhouette_score(matrix, labels))


def _weight(n_family: np.ndarray, name: str) -> np.ndarray:
    if name == "n":
        return n_family.astype(np.float64)
    if name == "sqrt_n":
        return np.sqrt(n_family.astype(np.float64))
    if name == "one":
        return np.ones_like(n_family, dtype=np.float64)
    raise ValueError(f"unknown family weighting: {name}")


def cluster_views(views: list[EmbeddingView], n_family: np.ndarray, settings: AnalysisSettings) -> ClusterOutputs:
    """Cluster every view/k/weight, preserving per-seed and family-resample assignments."""
    if not views:
        raise ValueError("at least one embedding view is required")
    family_count = len(n_family)
    assignments: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    labels_by_group: dict[tuple[str, str, int], list[np.ndarray]] = {}
    primary_labels: dict[tuple[str, str, int], np.ndarray] = {}
    for view in sorted(views, key=lambda item: (item.view, item.run_id)):
        matrix = standardize(view.matrix)
        if matrix.shape[0] != family_count:
            raise ValueError(f"{view.view} embedding rows do not match family count")
        for weighting in ("n", "sqrt_n", "one"):
            base_weights = _weight(n_family, weighting)
            for k in settings.cluster_ks:
                group = (view.view, weighting, k)
                seed_offset = sum(view.run_id.encode()) % 100_000
                primary = weighted_kmeans(
                    matrix,
                    base_weights,
                    k,
                    seed=settings.seed + seed_offset,
                    initializations=settings.cluster_initializations,
                    max_iterations=settings.cluster_max_iterations,
                )
                reference = primary_labels.get(group, primary.labels)
                primary_labels.setdefault(group, primary.labels)
                labels_by_group.setdefault(group, []).append(align_labels(reference, primary.labels, k))
                fits: list[tuple[int, str, KMeansResult, np.ndarray, np.ndarray]] = [
                    (0, "primary", primary, np.ones(family_count, dtype=np.float64), np.arange(family_count))
                ]
                for family in range(family_count):
                    trained = np.arange(family_count) != family
                    result = weighted_kmeans(
                        matrix[trained],
                        base_weights[trained],
                        k,
                        seed=settings.seed + seed_offset + family + 1,
                        initializations=settings.cluster_initializations,
                        max_iterations=settings.cluster_max_iterations,
                    )
                    # Assign the held-out family to its nearest centroid for co-assignment.
                    distances = _distances(matrix, result.centroids)
                    labels = distances.argmin(axis=1).astype(np.int32)
                    labels[trained] = result.labels
                    result = KMeansResult(labels, result.centroids, result.inertia, result.iterations)
                    fits.append(
                        (family + 1, "leave_one_out", result, trained.astype(np.float64), np.flatnonzero(trained))
                    )
                for bootstrap in range(settings.bootstrap_resamples):
                    rng = np.random.default_rng([settings.seed, seed_offset, k, bootstrap])
                    for _attempt in range(100):
                        counts = rng.multinomial(family_count, np.full(family_count, 1 / family_count))
                        trained = counts > 0
                        if int(trained.sum()) >= k:
                            break
                    else:
                        raise ValueError("bootstrap could not sample enough families for k")
                    # Zero-multiplicity families are excluded from fitting, then assigned
                    # to the learned centroids; n remains the family sampling unit.
                    fitted = weighted_kmeans(
                        matrix[trained],
                        base_weights[trained] * counts[trained],
                        k,
                        seed=settings.seed + seed_offset + bootstrap + 101,
                        initializations=settings.cluster_initializations,
                        max_iterations=settings.cluster_max_iterations,
                    )
                    labels = _distances(matrix, fitted.centroids).argmin(axis=1).astype(np.int32)
                    labels[trained] = fitted.labels
                    result = KMeansResult(labels, fitted.centroids, fitted.inertia, fitted.iterations)
                    fits.append((family_count + bootstrap + 1, "bootstrap", result, counts, np.flatnonzero(trained)))
                for resample_id, kind, result, multiplicity, trained_indices in fits:
                    aligned = align_labels(reference, result.labels, k)
                    if kind != "primary":
                        labels_by_group[group].append(aligned)
                    distances = _distances(matrix, result.centroids)
                    for family, cluster in enumerate(aligned):
                        assignments.append(
                            {
                                "view": view.view,
                                "weighting": weighting,
                                "k": k,
                                "run_id": view.run_id,
                                "resample_id": resample_id,
                                "resample_kind": kind,
                                "family_id": f"CED:Family_{family + 1}",
                                "cluster_id": int(cluster),
                                "distance_to_centroid": float(distances[family, cluster]),
                                "in_primary": kind == "primary",
                            }
                        )
                    comparison = adjusted_rand_score(reference[trained_indices], aligned[trained_indices])
                    fit_rows.append(
                        {
                            "view": view.view,
                            "weighting": weighting,
                            "k": k,
                            "run_id": view.run_id,
                            "resample_id": resample_id,
                            "resample_kind": kind,
                            "ari_to_primary": float(comparison),
                            "silhouette": _silhouette(matrix[trained_indices], aligned[trained_indices]),
                            "inertia": float(np.square(distances[np.arange(family_count), aligned]).sum()),
                            "weighted_inertia": float(
                                (distances[np.arange(family_count), aligned] * base_weights * multiplicity).sum()
                            ),
                            "selection_score": None,
                            "min_cluster_size": int(np.bincount(aligned[trained_indices], minlength=k).min()),
                            "selected": False,
                        }
                    )
    # Prespecified selection is applied only to the primary full-graph, n-weighted views.
    summaries: list[dict[str, Any]] = []
    for (view, weighting, k), rows in sorted(_group_rows(fit_rows).items()):
        non_primary = [row for row in rows if row["resample_kind"] != "primary"]
        primary = [row for row in rows if row["resample_kind"] == "primary"]
        stability = float(np.mean([row["ari_to_primary"] for row in non_primary])) if non_primary else 1.0
        silhouettes = [row["silhouette"] for row in primary if row["silhouette"] is not None]
        separation = float(np.mean(silhouettes)) if silhouettes else -1.0
        parsimony = (
            1.0
            if len(settings.cluster_ks) == 1
            else 1 - (k - min(settings.cluster_ks)) / (max(settings.cluster_ks) - min(settings.cluster_ks))
        )
        score = 0.5 * stability + 0.3 * ((separation + 1) / 2) + 0.2 * parsimony
        summaries.append(
            {
                "view": view,
                "weighting": weighting,
                "k": k,
                "run_id": "aggregate",
                "resample_id": -1,
                "resample_kind": "aggregate",
                "ari_to_primary": stability,
                "silhouette": separation,
                "inertia": float(np.mean([row["inertia"] for row in primary])),
                "weighted_inertia": float(np.mean([row["weighted_inertia"] for row in primary])),
                "selection_score": float(score),
                "min_cluster_size": min(row["min_cluster_size"] for row in primary),
                "selected": False,
            }
        )
    eligible = [
        row for row in summaries if row["view"] == "full_graph" and row["weighting"] == settings.primary_weighting
    ]
    if not eligible:
        raise ValueError("primary full_graph embedding view is required for cluster selection")
    selected = max(eligible, key=lambda row: (row["selection_score"], -row["k"]))
    selected_k = int(selected["k"])
    for row in fit_rows + summaries:
        row["selected"] = (
            row["view"] == "full_graph" and row["weighting"] == settings.primary_weighting and row["k"] == selected_k
        )
    co_assignment: list[dict[str, Any]] = []
    for (view, weighting, k), label_sets in sorted(labels_by_group.items()):
        stack = np.stack(label_sets)
        same = (stack[:, :, None] == stack[:, None, :]).mean(axis=0)
        for first in range(family_count):
            for second in range(family_count):
                co_assignment.append(
                    {
                        "view": view,
                        "weighting": weighting,
                        "k": k,
                        "family_id_a": f"CED:Family_{first + 1}",
                        "family_id_b": f"CED:Family_{second + 1}",
                        "coassignment_frequency": float(same[first, second]),
                        "comparisons": len(stack),
                    }
                )
    frequencies: list[dict[str, Any]] = []
    selected_labels = labels_by_group[("full_graph", settings.primary_weighting, selected_k)]
    selected_stack = np.stack(selected_labels)
    primary = selected_stack[0]
    max_frequencies = np.zeros(family_count)
    for family in range(family_count):
        counts = np.bincount(selected_stack[:, family], minlength=selected_k)
        max_frequencies[family] = counts.max() / len(selected_stack)
    representatives: set[int] = set()
    for cluster in range(selected_k):
        members = np.flatnonzero(primary == cluster)
        if members.size:
            representatives.add(int(max(members, key=lambda family: (max_frequencies[family], -int(family)))))
    boundaries = {int(np.argmin(max_frequencies))}
    for family in range(family_count):
        counts = np.bincount(selected_stack[:, family], minlength=selected_k)
        for cluster in range(selected_k):
            frequencies.append(
                {
                    "view": "full_graph",
                    "weighting": settings.primary_weighting,
                    "k": selected_k,
                    "family_id": f"CED:Family_{family + 1}",
                    "cluster_id": cluster,
                    "assignment_frequency": float(counts[cluster] / len(selected_stack)),
                    "assignments": int(counts[cluster]),
                    "representative": family in representatives,
                    "boundary": family in boundaries or max_frequencies[family] < 0.8,
                }
            )
    return ClusterOutputs(assignments, fit_rows + summaries, co_assignment, frequencies, selected)


def _group_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str, int], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["view"], row["weighting"], row["k"]), []).append(row)
    return grouped


def umap_coordinates(
    matrix: np.ndarray,
    metadata: list[dict[str, Any]],
    *,
    view: str,
    run_id: str,
    seed: int,
    neighbors: int,
    cluster_ids: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Deterministic UMAP projection; metadata defines the exact neighborhood selection."""
    from umap.umap_ import UMAP

    values = standardize(matrix)
    if values.shape[0] != len(metadata) or len(metadata) < 3:
        raise ValueError("UMAP requires aligned embeddings and at least three entities")
    projection = np.asarray(
        UMAP(
            n_components=2,
            n_neighbors=min(neighbors, len(metadata) - 1),
            min_dist=0.1,
            random_state=seed,
            transform_seed=seed,
            n_jobs=1,
            compatibility_layout=True,
        ).fit_transform(values),
        dtype=np.float64,
    )
    return [
        {
            "view": view,
            "entity_id": row["entity_id"],
            "entity_name": row.get("entity_name") or row["entity_id"],
            "entity_kind": row["entity_kind"],
            "x": float(projection[index, 0]),
            "y": float(projection[index, 1]),
            "cluster_id": (cluster_ids or {}).get(row["entity_id"]),
            "selection_rule": row["selection_rule"],
            "run_id": run_id,
        }
        for index, row in enumerate(metadata)
    ]
