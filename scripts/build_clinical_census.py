"""Build the US-012 clinical predicate census from a pinned canonical snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ced.acquisition.base import atomic_write_json
from ced.config import load_runtime
from ced.config.sources import load_sources
from ced.kg.adapters.tablassert import TablassertAdapter
from ced.kg.audit import validate_checksums
from ced.model.clinical_census import (
    build_clinical_census,
    curated_predicate_counts,
    curated_tables_digest,
    raw_curated_predicate_counts,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--fullmap-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(".ced/production/clinical-census.json"))
    args = parser.parse_args()
    snapshot = args.snapshot.resolve()
    checksums = json.loads((snapshot / "checksums.json").read_text(encoding="utf-8"))
    statement_checksums = {name: digest for name, digest in checksums.items() if name.startswith("statements/")}
    if not statement_checksums:
        raise ValueError("snapshot has no statement checksums")
    validate_checksums(snapshot, statement_checksums)
    runtime = load_runtime()
    source = load_sources(runtime.source_directory)["ced"]
    adapter = TablassertAdapter(runtime, source, fullmap_path=args.fullmap_path.resolve())
    tables = [Path(path) for path in adapter.graph().tables]
    raw_counts = raw_curated_predicate_counts(iter(tables), adapter.canonical_predicate)
    _, sections = adapter.sections()
    prepared_counts = curated_predicate_counts(sections)
    if raw_counts != prepared_counts:
        mismatch = {
            predicate: [raw_counts[predicate], prepared_counts[predicate]]
            for predicate in sorted(raw_counts.keys() | prepared_counts.keys())
            if raw_counts[predicate] != prepared_counts[predicate]
        }
        raise ValueError(f"raw and prepared curated predicate counts differ: {mismatch}")
    report = build_clinical_census(
        snapshot,
        sections,
        validate_expected_counts=True,
        curated_tables_sha256=curated_tables_digest(tables),
    )
    if report.clinical_groups != 62 or len(report.group_target_kinds) != 4:
        raise ValueError("clinical census does not contain the expected 62 groups and four target kinds")
    if report.unknown_predicates:
        raise ValueError(f"unclassified predicates require registry review: {report.unknown_predicates}")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite clinical census: {args.output}")
    atomic_write_json(args.output, report.model_dump(mode="json"))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "snapshot": report.snapshot_id,
                "clinical_groups": report.clinical_groups,
                "clinical_statements": report.clinical_statements,
                "group_target_kinds": report.group_target_kinds,
                "target_units_by_kind": report.target_units_by_kind,
                "unknown_predicates": report.unknown_predicates,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
