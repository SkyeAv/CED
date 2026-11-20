"""Strictly masked numeric, qualifier, graph, exon, and publication context features."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ced.model.clinical_census import (
    FRACTION_EFFECT_TYPES,
    fraction_compatible,
    numeric_attribute,
    statement_study_size,
)
from ced.model.clinical_profile import (
    ABSENCE_PREDICATES,
    REFERENCE_SPLITS,
    ClinicalStatement,
    ProfileTarget,
    TargetKind,
    clinical_group_statements,
    object_side_features,
    profile_features,
    qualifier_items,
    statement_in_group,
    statement_is_masked,
)
from ced.model.publications import normalize_publication_id

_PROVENANCE_KEYS = ("provenance", "publication", "pmcid", "pmid", "wasderivedfrom", "source_id")


@dataclass(frozen=True)
class ContextFeatureConfig:
    context_cap: int = 128
    hash_dimension: int = 256
    seed: int = 20261120
    include_provenance: bool = False
    include_publications: bool = False
    publication_dimension: int = 0

    def __post_init__(self) -> None:
        if self.context_cap < 1 or self.hash_dimension < 1:
            raise ValueError("context and hash dimensions must be positive")
        if self.include_publications and self.publication_dimension < 1:
            raise ValueError("publication_dimension is required when publication features are enabled")


@dataclass(frozen=True)
class ClinicalContextFeatures:
    config: ContextFeatureConfig
    tokens: frozenset[str]
    publication_vector: tuple[float, ...]
    masked_statement_ids: tuple[str, ...]

    @property
    def feature_sha256(self) -> str:
        digest = hashlib.sha256("\0".join(sorted(self.tokens)).encode())
        digest.update(np.asarray(self.publication_vector, dtype="<f4").tobytes())
        return digest.hexdigest()

    def tensor(self) -> np.ndarray:
        """Return a deterministic signed-feature-hashing tensor with pooled publications appended."""
        vector = np.zeros(self.config.hash_dimension, dtype=np.float32)
        for token in sorted(self.tokens):
            digest = hashlib.sha256(f"{self.config.seed}\0{token}".encode()).digest()
            index = int.from_bytes(digest[:8], "little") % self.config.hash_dimension
            vector[index] += 1.0 if digest[8] & 1 else -1.0
        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        if self.config.include_publications:
            vector = np.concatenate((vector, np.asarray(self.publication_vector, dtype=np.float32)))
        return vector


def provenance_grid_entries(kinds: Sequence[TargetKind] = ("location", "treatment")) -> list[dict[str, Any]]:
    """Preregister distinct with/without provenance variants for US-017."""
    if set(kinds) != {"location", "treatment"}:
        raise ValueError("US-016 provenance variants are required for location and treatment")
    return [
        {
            "kind": kind,
            "variant": f"{visibility}_provenance",
            "include_provenance": enabled,
            "include_publications": enabled,
        }
        for kind in kinds
        for visibility, enabled in (("without", False), ("with", True))
    ]


def _attributes(statement: ClinicalStatement) -> dict[str, object]:
    try:
        attributes = json.loads(statement.attributes_json or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid attributes_json for {statement.statement_id}") from error
    if not isinstance(attributes, dict):
        raise ValueError(f"attributes_json must contain an object for {statement.statement_id}")
    return attributes


def _deduplicate(statements: Sequence[ClinicalStatement]) -> list[ClinicalStatement]:
    unique = {
        (
            statement.group_id,
            statement.split,
            statement.subject,
            statement.predicate,
            statement.object,
            statement.attributes_json,
            statement.qualifiers_json,
            statement.fold,
        ): statement
        for statement in statements
    }
    return [unique[key] for key in sorted(unique, key=lambda value: (*value[:7], -1 if value[7] is None else value[7]))]


def _number_token(value: float) -> str:
    return format(value, ".12g")


def _numeric_tokens(statement: ClinicalStatement) -> frozenset[str]:
    attributes = _attributes(statement)
    effect = numeric_attribute(attributes, "effect_size", statement.statement_id)
    study = statement_study_size(attributes, statement.statement_id)
    if study == 0:
        raise ValueError(f"study_size must be positive for {statement.statement_id}")
    cases = numeric_attribute(attributes, "number_of_cases", statement.statement_id)
    tokens: set[str] = set()
    for field, value in (("effect_size", effect), ("study_size", study), ("number_of_cases", cases)):
        if value is None:
            continue
        absence = value == 0 and field != "study_size"
        tokens.add(f"{'absent|' if absence else ''}numeric|{field}|{_number_token(value)}")

    effect_type = attributes.get("effect_type")
    if effect_type is not None and not isinstance(effect_type, str):
        raise ValueError(f"non-string effect_type for {statement.statement_id}")
    normalized_type = (effect_type or "").casefold()
    if effect is not None and study is not None:
        explicit = normalized_type in FRACTION_EFFECT_TYPES
        eligible = explicit or fraction_compatible(effect, study)
        if eligible and effect == 0 and statement.predicate in ABSENCE_PREDICATES:
            tokens.add("absent|derived|effect_fraction|0")
        elif eligible:
            if study <= 0:
                raise ValueError(f"fraction study_size must be positive for {statement.statement_id}")
            if not 0 < effect <= 1:
                if explicit:
                    raise ValueError(f"affected fraction is outside (0, 1] for {statement.statement_id}")
            else:
                tokens.add(f"derived|effect_fraction|{_number_token(effect)}")
    if cases is not None and study is not None:
        if study <= 0 or not 0 <= cases <= study:
            raise ValueError(f"invalid derived affected fraction for {statement.statement_id}")
        fraction = cases / study
        tokens.add(f"{'absent|' if fraction == 0 else ''}derived|affected_fraction|{_number_token(fraction)}")
    return frozenset(tokens)


def _provenance_tokens(statement: ClinicalStatement) -> frozenset[str]:
    attributes = _attributes(statement)
    tokens: set[str] = set()
    for field in ("ced_source_config", "ced_section_index", "repo", "source_id"):
        value = attributes.get(field)
        if isinstance(value, str) and value:
            tokens.add(f"provenance|{field}|{value}")
    for publication in _publication_ids(statement):
        tokens.add(f"provenance|publication|{publication}")
    for key, value in qualifier_items(statement):
        if any(marker in key.casefold() for marker in _PROVENANCE_KEYS):
            tokens.add(f"provenance|qualifier|{key}|{value}")
    return frozenset(tokens)


def _publication_ids(statement: ClinicalStatement) -> frozenset[str]:
    attributes = _attributes(statement)
    values: list[object] = [attributes.get(field) for field in ("publication", "pmcid", "pmid")]
    studies = attributes.get("has_supporting_studies")
    if isinstance(studies, dict):
        values.extend(studies)
        for study in studies.values():
            if isinstance(study, dict):
                values.extend(study.get(field) for field in ("publication", "pmcid", "pmid"))
    values.extend(
        value
        for key, value in qualifier_items(statement)
        if any(marker in key.casefold() for marker in ("publication", "pmcid", "pmid", "wasderivedfrom"))
    )
    return frozenset(
        normalized
        for value in values
        if isinstance(value, str) and (normalized := normalize_publication_id(value)) is not None
    )


def _pool_publications(
    statements: Sequence[ClinicalStatement],
    config: ContextFeatureConfig,
    embeddings: Mapping[str, Sequence[float]] | None,
) -> tuple[float, ...]:
    if not config.include_publications:
        return ()
    identifiers = sorted({identifier for statement in statements for identifier in _publication_ids(statement)})
    if not identifiers:
        return (0.0,) * config.publication_dimension
    if embeddings is None:
        raise ValueError("publication embeddings are required when publication features are enabled")
    vectors = []
    for identifier in identifiers:
        if identifier not in embeddings:
            raise ValueError(f"missing publication embedding for {identifier}")
        vector = np.asarray(embeddings[identifier], dtype=np.float32)
        if vector.shape != (config.publication_dimension,) or not bool(np.isfinite(vector).all()):
            raise ValueError(f"invalid publication embedding for {identifier}")
        vectors.append(vector)
    return tuple(float(value) for value in np.mean(np.stack(vectors), axis=0))


def _graph_token(statement: ClinicalStatement, candidate: str) -> str:
    if statement.subject == candidate:
        return f"out|{statement.predicate}|{statement.object}"
    return f"in|{statement.predicate}|{statement.subject}"


def build_context_features(
    query_statements: Sequence[ClinicalStatement],
    masked: ProfileTarget,
    config: ContextFeatureConfig,
    *,
    reference_statements: Sequence[ClinicalStatement] = (),
    candidate: str | None = None,
    publication_embeddings: Mapping[str, Sequence[float]] | None = None,
) -> ClinicalContextFeatures:
    """Build one target or target/candidate context without reading held-out reference folds."""
    references = _deduplicate(reference_statements)
    for statement in references:
        if statement.split not in REFERENCE_SPLITS:
            raise ValueError(f"reference statement is not train/fold-only: {statement.statement_id}")
        if masked.fold is not None and statement.split == "cv" and statement.fold == masked.fold:
            raise ValueError(f"held-out CV fold used as a feature reference: {statement.statement_id}")
    query = _deduplicate(clinical_group_statements(query_statements, masked.group_id))
    masked_ids = tuple(
        sorted({statement.statement_id for statement in query if statement_is_masked(statement, masked)})
    )
    visible = [statement for statement in query if not statement_is_masked(statement, masked)]
    tokens: set[str] = set()
    group_graph = sorted(profile_features(visible, masked.group_id, masked))[: config.context_cap]
    tokens.update(f"group|{token}" for token in group_graph)
    for statement in visible:
        tokens.update(f"group|{token}" for token in _numeric_tokens(statement))
        for key, value in sorted(qualifier_items(statement)):
            if config.include_provenance or not any(marker in key.casefold() for marker in _PROVENANCE_KEYS):
                tokens.add(f"group|qualifier|{key}|{value}")
            if key == "population_context_qualifier" or key.endswith(":population_context_qualifier"):
                tokens.add(f"group|population_context_qualifier|{value}")
        if config.include_provenance:
            tokens.update(f"group|{token}" for token in _provenance_tokens(statement))

    publication_statements = list(visible)
    if candidate is not None:
        candidate_query = visible
        candidate_references = [
            statement
            for statement in references
            if candidate in {statement.subject, statement.object}
            and not (statement_in_group(statement, masked.group_id) and statement_is_masked(statement, masked))
        ]
        candidate_query = [
            statement for statement in candidate_query if candidate in {statement.subject, statement.object}
        ]
        graph = sorted(
            {
                f"candidate|{_graph_token(statement, candidate)}"
                for statement in [*candidate_references, *candidate_query]
            }
        )[: config.context_cap]
        tokens.update(graph)
        candidate_target = replace(masked, object=candidate)
        exon_rows = (
            statement
            for statement in query
            if statement.predicate == "biolink:located_in"
            and candidate in {statement.subject, statement.object}
            and masked.group_id not in {statement.subject, statement.object}
            and (candidate == masked.object or masked.object not in {statement.subject, statement.object})
        )
        tokens.update(f"candidate|{token}" for token in object_side_features(exon_rows, candidate_target))
        if config.include_provenance:
            for statement in [*candidate_references, *candidate_query]:
                tokens.update(f"candidate|{token}" for token in _provenance_tokens(statement))
        publication_statements.extend([*candidate_references, *candidate_query])

    publications = _pool_publications(publication_statements, config, publication_embeddings)
    return ClinicalContextFeatures(config, frozenset(tokens), publications, masked_ids)


__all__ = [
    "ClinicalContextFeatures",
    "ContextFeatureConfig",
    "build_context_features",
    "provenance_grid_entries",
]
