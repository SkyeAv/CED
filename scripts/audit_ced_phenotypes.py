"""Audit phenotype identities against pinned, offline HPO label evidence on wenceslaus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config import load_runtime
from ced.config.sources import load_sources
from ced.kg.adapters.tablassert import TablassertAdapter
from ced.kg.audit import validate_checksums
from ced.kg.curation_audit import (
    audit_counts,
    audit_phenotypes,
    curated_phenotype_slots,
    read_cached_hpo_labels,
    read_snapshot_phenotypes,
)
from ced.preflight import require_cpu_worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Canonical CED source snapshot directory")
    parser.add_argument("output", type=Path, help="Path to the audit JSON (must not already exist)")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    runtime = load_runtime()
    require_cpu_worker(runtime)
    sources = load_sources(runtime.source_directory)
    ontology = sources["ubergraph"]
    archive = next(spec for spec in ontology.artifacts if spec.role == "kgx_archive")
    release = next(spec for spec in ontology.artifacts if spec.role == "release_metadata")
    if archive.sha256 is None or release.sha256 is None or not archive.urls:
        raise ValueError("HPO label evidence requires a pinned archive and release metadata")
    downloads = runtime.artifact_path("downloads", ontology.name)
    if sha256_file(downloads / archive.path) != archive.sha256:
        raise ValueError("cached ontology archive checksum mismatch")
    extracts = downloads / "extracted" / archive.sha256
    metadata = downloads / release.path
    if sha256_file(metadata) != release.sha256:
        raise ValueError("cached ontology release metadata checksum mismatch")
    archive_manifest = json.loads((extracts / ".ced-archive.json").read_text(encoding="utf-8"))
    (member,) = archive_manifest["members"]["nodes"]
    nodes = extracts / member["path"]
    if not nodes.resolve().is_relative_to(extracts.resolve()):
        raise ValueError("ontology nodes are not under their pinned extracted root")
    records = read_cached_hpo_labels(nodes, member["sha256"])
    snapshot = args.snapshot.resolve()
    manifest_path = snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["snapshot_hash"] != snapshot.name or [s["source_id"] for s in manifest["sources"]] != ["ced"]:
        raise ValueError("expected an isolated, content-addressed CED source snapshot")
    checksums = json.loads((snapshot / "checksums.json").read_text(encoding="utf-8"))
    validate_checksums(snapshot, checksums)
    adapter = TablassertAdapter(runtime, sources["ced"], runtime.fullmap)
    slots = curated_phenotype_slots(adapter)
    uses = read_snapshot_phenotypes(snapshot, slots)
    entries = audit_phenotypes(uses, records, source_url=archive.urls[0])
    counts = audit_counts(entries)
    unresolved_has_phenotype = {
        use.entity_id
        for use in uses
        if use.predicate == "biolink:has_phenotype" and use.mapping_status == "unresolved_local"
    }
    report = {
        "protocol": "ced_hpo_exact_evidence_v1",
        "snapshot_id": manifest["snapshot_hash"],
        "snapshot_manifest_sha256": sha256_file(manifest_path),
        "reconciled_curated_slots": len(slots),
        "phenotype_endpoint_uses": len(uses),
        "status_counts": counts,
        "local_ids_in_has_phenotype": len(unresolved_has_phenotype),
        "unresolved_reported": True,
        "downloads": 0,
        "relabeling_applied": False,
        "ontology": {
            "source": ontology.name,
            "release_metadata": json.loads(metadata.read_text(encoding="utf-8")),
            "release_metadata_sha256": release.sha256,
            "archive_sha256": archive.sha256,
            "archive_url": archive.urls[0],
            "nodes_member": member["path"],
            "nodes_member_sha256": member["sha256"],
            "direct_hp_label_records": len(records),
            "explicit_exact_synonyms_available": False,
        },
        "proposals": [entry["proposal"] for entry in entries if entry["proposal"] is not None],
        "entries": entries,
    }
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "snapshot": manifest["snapshot_hash"],
                "counts": counts,
                "local_ids_in_has_phenotype": len(unresolved_has_phenotype),
                "checked_slots": len(slots),
                "hpo_labels": len(records),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
