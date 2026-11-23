"""Pinned Biolink topology configuration for canonical statement grouping.

The checked-in ``src/ced/config/topology.yaml`` is derived from the pinned
Biolink Model schema (version 4.4.6) installed on wenceslaus. It drives both the
Python ``statement_group`` reference and the DuckDB prepare SQL so symmetric and
inverse predicate pairs share one canonical group id. This is split grouping
only: relation ids, raw predicates, and evidence stay unchanged, and
``biolink:treats``/``biolink:applied_to_treat`` are distinct canonical
directional predicates that never canonicalize onto each other.
"""

from __future__ import annotations

import functools
import re
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.parquet as pq
from pydantic import Field, model_validator

from ced.acquisition.base import sha256_file
from ced.config.loader import read_yaml
from ced.config.models import ConfigBase

TOPOLOGY_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "topology.yaml"
EXPECTED_SCHEMA_VERSION = "4.4.6"
PREDICATE_PATTERN = re.compile(r"^biolink:[a-z][a-z0-9_]*$")


class TopologyConfig(ConfigBase):
    """Schema-derived canonicalization rules with a hard schema-version guard."""

    kind: Literal["biolink_topology"] = "biolink_topology"
    schema_version: str
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    symmetric_predicates: frozenset[str]
    canonical_predicates: dict[str, str]

    @model_validator(mode="after")
    def _guard(self) -> TopologyConfig:
        if self.schema_version != EXPECTED_SCHEMA_VERSION:
            raise ValueError(
                f"pinned biolink topology expects schema {EXPECTED_SCHEMA_VERSION}, got {self.schema_version}"
            )
        predicates = (
            self.symmetric_predicates | self.canonical_predicates.keys() | set(self.canonical_predicates.values())
        )
        if any(PREDICATE_PATTERN.fullmatch(predicate) is None for predicate in predicates):
            raise ValueError("topology predicates must be lowercase biolink CURIEs safe for SQL literals")
        for predicate, canonical in self.canonical_predicates.items():
            if self.canonical_predicates.get(canonical) != predicate:
                raise ValueError(f"inverse mapping is not bidirectional: {predicate} -> {canonical}")
        return self

    def swap_pairs(self) -> tuple[tuple[str, str], ...]:
        """Inverse pairs whose canonical predicate is lexicographically smaller."""
        return tuple(
            sorted(
                (predicate, canonical)
                for predicate, canonical in self.canonical_predicates.items()
                if canonical < predicate
            )
        )

    def group_sql(self, subject: str, predicate: str, object_id: str) -> str:
        """DuckDB expression producing the identical group id as ``statement_group``."""
        swapped = self.swap_pairs()
        branches = [
            f"WHEN {predicate} IN ({', '.join(repr(value) for value in sorted(self.symmetric_predicates))}) THEN "
            f"sha256(least({subject}, {object_id}) || chr(0) || {predicate} || chr(0) || greatest({subject}, {object_id}))",
            f"WHEN {predicate} IN ({', '.join(repr(pair[0]) for pair in swapped)}) THEN sha256({object_id} || chr(0) || (CASE "
            + " ".join(f"WHEN {predicate} = '{pair[0]}' THEN '{pair[1]}'" for pair in swapped)
            + f" END) || chr(0) || {subject})",
            f"ELSE sha256({subject} || chr(0) || {predicate} || chr(0) || {object_id}) END",
        ]
        return "CASE " + " ".join(branches)


def biolink_opposite_relation_ids(dataset_root: Path) -> np.ndarray:
    """Map raw relation IDs to available symmetric/inverse opposites; -1 means generic reverse."""
    rows = pq.read_table(dataset_root / "relations.parquet", columns=["id", "idx"]).to_pylist()
    ordered = sorted(rows, key=lambda row: int(row["idx"]))
    if [int(row["idx"]) for row in ordered] != list(range(len(ordered))) or not ordered:
        raise ValueError("relation vocabulary must be nonempty and densely ordered")
    identifiers = [str(row["id"]) for row in ordered]
    positions = {identifier: index for index, identifier in enumerate(identifiers)}
    config = load_topology_config()
    opposite = np.full(len(ordered), -1, dtype=np.int64)
    for index, predicate in enumerate(identifiers):
        if predicate in config.symmetric_predicates:
            opposite[index] = index
            continue
        partner = config.canonical_predicates.get(predicate)
        if partner is not None and partner in positions:
            opposite[index] = positions[partner]
    return opposite


def load_topology_config(path: str | None = None) -> TopologyConfig:
    """Guard the installed schema on every call and load the cached config per path."""
    installed_version = version("biolink-model")
    if installed_version != EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"installed biolink-model {installed_version} does not match pinned schema {EXPECTED_SCHEMA_VERSION}"
        )
    config_path = Path(path) if path is not None else TOPOLOGY_CONFIG_PATH
    return _load_topology_config(str(config_path))


@functools.lru_cache(maxsize=8)
def _load_topology_config(path: str) -> TopologyConfig:
    config_path = Path(path)
    payload = dict(read_yaml(config_path))
    inverse_pairs = [(str(left), str(right)) for left, right in payload["inverse_pairs"]]
    if any(left == right for left, right in inverse_pairs) or len({frozenset(pair) for pair in inverse_pairs}) != len(
        inverse_pairs
    ):
        raise ValueError("inverse pairs must be unique, non-self pairs up to direction")
    return TopologyConfig(
        schema_version=str(payload["schema_version"]),
        config_sha256=sha256_file(config_path),
        symmetric_predicates=frozenset(payload["symmetric_predicates"]),
        canonical_predicates={
            direction: partner for left, right in inverse_pairs for direction, partner in ((left, right), (right, left))
        },
    )
