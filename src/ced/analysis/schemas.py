from __future__ import annotations

import pyarrow as pa

from ced.model.inference import NODE_EMBEDDING_SCHEMA, REQUEST_SCHEMA, RESULT_SCHEMA

FAMILY_PROFILE_SCHEMA = pa.schema(
    [
        ("family_id", pa.string()),
        ("family_number", pa.int32()),
        ("n_family", pa.int32()),
        ("family_size_source", pa.string()),
        ("verified_variants", pa.list_(pa.string())),
        ("full_model_count", pa.int32()),
        ("treatment_free_model_count", pa.int32()),
    ]
)
FAMILY_FEATURE_SCHEMA = pa.schema(
    [
        ("family_id", pa.string()),
        ("feature_id", pa.string()),
        ("feature_name", pa.string()),
        ("feature_kind", pa.string()),
        ("observed", pa.bool_()),
        ("observed_zero", pa.bool_()),
        ("affected_fraction", pa.float64()),
        ("denominator", pa.int32()),
        ("affected_count", pa.int32()),
        ("count_derived", pa.bool_()),
        ("uncertainty_low", pa.float64()),
        ("uncertainty_high", pa.float64()),
        ("statement_id", pa.string()),
        ("source_id", pa.string()),
        ("publication_id", pa.string()),
        ("source_table", pa.string()),
        ("derivation", pa.string()),
    ]
)
CLUSTER_ASSIGNMENT_SCHEMA = pa.schema(
    [
        ("view", pa.string()),
        ("weighting", pa.string()),
        ("k", pa.int32()),
        ("run_id", pa.string()),
        ("resample_id", pa.int32()),
        ("resample_kind", pa.string()),
        ("family_id", pa.string()),
        ("cluster_id", pa.int32()),
        ("distance_to_centroid", pa.float64()),
        ("in_primary", pa.bool_()),
    ]
)
CLUSTER_STABILITY_SCHEMA = pa.schema(
    [
        ("view", pa.string()),
        ("weighting", pa.string()),
        ("k", pa.int32()),
        ("run_id", pa.string()),
        ("resample_id", pa.int32()),
        ("resample_kind", pa.string()),
        ("ari_to_primary", pa.float64()),
        ("silhouette", pa.float64()),
        ("inertia", pa.float64()),
        ("weighted_inertia", pa.float64()),
        ("selection_score", pa.float64()),
        ("min_cluster_size", pa.int32()),
        ("selected", pa.bool_()),
    ]
)
COASSIGNMENT_SCHEMA = pa.schema(
    [
        ("view", pa.string()),
        ("weighting", pa.string()),
        ("k", pa.int32()),
        ("family_id_a", pa.string()),
        ("family_id_b", pa.string()),
        ("coassignment_frequency", pa.float64()),
        ("comparisons", pa.int32()),
    ]
)
FAMILY_ASSIGNMENT_FREQUENCY_SCHEMA = pa.schema(
    [
        ("view", pa.string()),
        ("weighting", pa.string()),
        ("k", pa.int32()),
        ("family_id", pa.string()),
        ("cluster_id", pa.int32()),
        ("assignment_frequency", pa.float64()),
        ("assignments", pa.int32()),
        ("representative", pa.bool_()),
        ("boundary", pa.bool_()),
    ]
)
FAMILY_EVIDENCE_SCHEMA = pa.schema(
    [
        ("family_id", pa.string()),
        ("role", pa.string()),
        ("statement_id", pa.string()),
        ("subject", pa.string()),
        ("predicate", pa.string()),
        ("object", pa.string()),
        ("qualifiers_json", pa.string()),
        ("attributes_json", pa.string()),
        ("publications", pa.list_(pa.string())),
        ("sources_json", pa.string()),
        ("source_table", pa.string()),
    ]
)
DATAMAP_SCHEMA = pa.schema(
    [
        ("view", pa.string()),
        ("entity_id", pa.string()),
        ("entity_name", pa.string()),
        ("entity_kind", pa.string()),
        ("x", pa.float64()),
        ("y", pa.float64()),
        ("cluster_id", pa.int32()),
        ("selection_rule", pa.string()),
        ("run_id", pa.string()),
    ]
)
CANDIDATE_SCHEMA = pa.schema(
    [
        ("candidate_id", pa.string()),
        ("candidate_name", pa.string()),
        ("candidate_kind", pa.string()),
        ("categories", pa.list_(pa.string())),
        ("approval_status", pa.string()),
        ("jurisdiction", pa.string()),
        ("approved_indications", pa.list_(pa.string())),
        ("approval_source_ids", pa.list_(pa.string())),
        ("safety_status", pa.string()),
    ]
)
OBSERVED_ASSOCIATION_SCHEMA = pa.schema(
    [
        ("statement_id", pa.string()),
        ("subject", pa.string()),
        ("predicate", pa.string()),
        ("object", pa.string()),
        ("family_id", pa.string()),
        ("scope", pa.string()),
        ("source_id", pa.string()),
        ("publications", pa.list_(pa.string())),
        ("sources_json", pa.string()),
        ("qualifiers_json", pa.string()),
        ("attributes_json", pa.string()),
        ("source_table", pa.string()),
    ]
)
RANKING_SCHEMA = pa.schema(
    [
        ("family_id", pa.string()),
        ("scope", pa.string()),
        ("predicate", pa.string()),
        ("candidate_id", pa.string()),
        ("candidate_name", pa.string()),
        ("candidate_kind", pa.string()),
        ("association_status", pa.string()),
        ("raw_score_mean", pa.float64()),
        ("raw_score_std", pa.float64()),
        ("calibration_score_mean", pa.float64()),
        ("global_score_mean", pa.float64()),
        ("context_delta_mean", pa.float64()),
        ("context_delta_std", pa.float64()),
        ("rank", pa.int32()),
        ("rank_mean", pa.float64()),
        ("rank_std", pa.float64()),
        ("probability_mean", pa.float64()),
        ("probability_status", pa.string()),
        ("calibration_id", pa.string()),
        ("approval_status", pa.string()),
        ("repurposing_status", pa.string()),
        ("safety_status", pa.string()),
        ("unflagged", pa.bool_()),
        ("supporting_evidence_ids", pa.list_(pa.string())),
    ]
)
CALIBRATION_PREDICTION_SCHEMA = pa.schema(
    [
        ("predicate", pa.string()),
        ("scope", pa.string()),
        ("statement_id", pa.string()),
        ("group_id", pa.string()),
        ("split", pa.string()),
        ("family_id", pa.string()),
        ("label", pa.int8()),
        ("raw_score_mean", pa.float64()),
        ("probability_mean", pa.float64()),
        ("probability_status", pa.string()),
        ("calibration_id", pa.string()),
    ]
)
CALIBRATION_METRICS_SCHEMA = pa.schema(
    [
        ("predicate", pa.string()),
        ("scope", pa.string()),
        ("split", pa.string()),
        ("calibration_id", pa.string()),
        ("status", pa.string()),
        ("positives", pa.int32()),
        ("negatives", pa.int32()),
        ("families", pa.int32()),
        ("brier_score", pa.float64()),
        ("ece", pa.float64()),
        ("log_loss", pa.float64()),
        ("slope", pa.float64()),
        ("intercept", pa.float64()),
        ("slope_se", pa.float64()),
        ("intercept_se", pa.float64()),
        ("cov_00", pa.float64()),
        ("cov_01", pa.float64()),
        ("cov_11", pa.float64()),
    ]
)
CALIBRATION_BIN_SCHEMA = pa.schema(
    [
        ("predicate", pa.string()),
        ("scope", pa.string()),
        ("split", pa.string()),
        ("calibration_id", pa.string()),
        ("bin", pa.int32()),
        ("lower", pa.float64()),
        ("upper", pa.float64()),
        ("count", pa.int32()),
        ("mean_prediction", pa.float64()),
        ("observed_fraction", pa.float64()),
    ]
)
EXCLUSION_SCHEMA = pa.schema(
    [
        ("candidate_id", pa.string()),
        ("predicate", pa.string()),
        ("object", pa.string()),
        ("family_id", pa.string()),
        ("reason", pa.string()),
        ("source_id", pa.string()),
        ("statement_id", pa.string()),
    ]
)
PERSONALIZATION_METRICS_SCHEMA = pa.schema(
    [
        ("family_id", pa.string()),
        ("predicate", pa.string()),
        ("spearman", pa.float64()),
        ("top_k", pa.int32()),
        ("shared_top_k", pa.int32()),
        ("changed_top_k", pa.bool_()),
        ("max_absolute_context_delta", pa.float64()),
        ("model_seeds", pa.int32()),
    ]
)
FAMILY_SCORECARD_SCHEMA = pa.schema(
    [
        ("family_id", pa.string()),
        ("predicate", pa.string()),
        ("section", pa.string()),
        ("item_rank", pa.int32()),
        ("candidate_id", pa.string()),
        ("candidate_name", pa.string()),
        ("raw_score_mean", pa.float64()),
        ("probability_mean", pa.float64()),
        ("association_status", pa.string()),
        ("repurposing_status", pa.string()),
        ("safety_status", pa.string()),
        ("supporting_evidence_ids", pa.list_(pa.string())),
    ]
)
INFERENCE_STATS_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("dataset_id", pa.string()),
        ("checkpoint_sha256", pa.string()),
        ("checkpoint_config_hash", pa.string()),
        ("device", pa.string()),
        ("entities", pa.int64()),
        ("statements", pa.int64()),
        ("dimension", pa.int32()),
        ("score_rows", pa.int64()),
        ("calibration_rows", pa.int64()),
        ("encode_seconds", pa.float64()),
        ("score_seconds", pa.float64()),
        ("remote_wall_seconds", pa.float64()),
        ("local_wall_seconds", pa.float64()),
        ("downloaded_bytes", pa.int64()),
        ("cuda_peak_bytes", pa.int64()),
    ]
)

SCHEMAS = {
    "family_profiles": FAMILY_PROFILE_SCHEMA,
    "family_features": FAMILY_FEATURE_SCHEMA,
    "cluster_assignments": CLUSTER_ASSIGNMENT_SCHEMA,
    "cluster_stability": CLUSTER_STABILITY_SCHEMA,
    "co_assignment": COASSIGNMENT_SCHEMA,
    "family_assignment_frequency": FAMILY_ASSIGNMENT_FREQUENCY_SCHEMA,
    "family_evidence": FAMILY_EVIDENCE_SCHEMA,
    "datamap_coordinates": DATAMAP_SCHEMA,
    "candidates": CANDIDATE_SCHEMA,
    "observed_associations": OBSERVED_ASSOCIATION_SCHEMA,
    "treatment_rankings": RANKING_SCHEMA,
    "calibration_predictions": CALIBRATION_PREDICTION_SCHEMA,
    "calibration_metrics": CALIBRATION_METRICS_SCHEMA,
    "calibration_bins": CALIBRATION_BIN_SCHEMA,
    "exclusions": EXCLUSION_SCHEMA,
    "family_scorecards": FAMILY_SCORECARD_SCHEMA,
    "personalization_metrics": PERSONALIZATION_METRICS_SCHEMA,
    "global_treatment_rankings": RANKING_SCHEMA,
    "family_treatment_rankings": RANKING_SCHEMA,
    "novel_candidates": RANKING_SCHEMA,
    "procedure_rankings": RANKING_SCHEMA,
    "inference_stats": INFERENCE_STATS_SCHEMA,
    "scoring_requests": REQUEST_SCHEMA,
    "scores": RESULT_SCHEMA,
    "node_embeddings": NODE_EMBEDDING_SCHEMA,
}

TABLE_PATHS = {
    "family_profiles": "families/family-profiles.parquet",
    "family_features": "families/family-features.parquet",
    "cluster_assignments": "families/cluster-assignments.parquet",
    "cluster_stability": "families/cluster-stability.parquet",
    "co_assignment": "families/co-assignment.parquet",
    "family_assignment_frequency": "families/family-assignment-frequency.parquet",
    "family_evidence": "families/family-evidence.parquet",
    "datamap_coordinates": "datamap/datamap-coordinates.parquet",
    "candidates": "treatments/candidates.parquet",
    "observed_associations": "treatments/observed-associations.parquet",
    "treatment_rankings": "treatments/treatment-rankings.parquet",
    "calibration_predictions": "evaluation/calibration-predictions.parquet",
    "calibration_metrics": "evaluation/calibration-metrics.parquet",
    "calibration_bins": "evaluation/calibration-bins.parquet",
    "exclusions": "treatments/exclusions.parquet",
    "family_scorecards": "treatments/family-scorecards.parquet",
    "personalization_metrics": "evaluation/personalization-metrics.parquet",
    "global_treatment_rankings": "treatments/global-treatment-rankings.parquet",
    "family_treatment_rankings": "treatments/family-treatment-rankings.parquet",
    "novel_candidates": "treatments/novel-candidates.parquet",
    "procedure_rankings": "treatments/procedure-rankings.parquet",
    "inference_stats": "evaluation/inference-stats.parquet",
}

FIGURE_DEPENDENCIES = {
    "figure-1-workflow": ["family_profiles", "inference_stats"],
    "figure-2-family-atlas": ["datamap_coordinates", "family_features", "cluster_stability"],
    "figure-3-treatment-predictions": [
        "family_treatment_rankings",
        "global_treatment_rankings",
        "calibration_predictions",
        "calibration_metrics",
    ],
}
