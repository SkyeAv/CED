"""Run the established inference artifact pipeline on a wenceslaus GPU without Modal."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import torch

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.models import RuntimeConfig
from ced.kg.audit import validate_checksums
from ced.local_training import require_gpu_worker
from ced.modal_plan import validate_checkpoint
from ced.model.clinical_background import ClinicalExclusion
from ced.model.inference import infer_dataset
from ced.model.training import TextStore


def inference_local(
    runtime: RuntimeConfig,
    run: str,
    analysis_root: Path,
    *,
    batch_size: int = 4096,
    score: bool = True,
    device: str = "cuda",
    text_store: TextStore = "host_fp16",
) -> Path:
    """Create or validate the same immutable outputs as ``inference_remote``.

    Dataset and checkpoint files stay in place. The local path has no transfer or paid-run ledger;
    zero downloaded bytes is explicit in the stats rather than pretending a Modal transfer occurred.
    """
    run_root = runtime.artifact_path("runs", run)
    config = json.loads((run_root / "run-config.json").read_text())
    if config.get("dataset") is None or config.get("mode") != "train":
        raise ValueError("inference requires a completed training run")
    checkpoint = run_root / "checkpoint.pt"
    metadata = json.loads((run_root / "checkpoint.json").read_text())
    digest = validate_checkpoint(run_root, metadata["config_hash"])
    if config.get("checkpoint_sha256", digest) != digest:
        raise ValueError("inference checkpoint differs from its registered run configuration")
    root = runtime.artifact_path("datasets", config["dataset"])
    exclusion_path = config.get("clinical_exclusion")
    exclusion = ClinicalExclusion.read(Path(exclusion_path), root) if exclusion_path else None
    if exclusion is not None and config.get("statement_exclusion_sha256") != exclusion.exclusion_sha256:
        raise ValueError("inference clinical exclusion differs from its registered run configuration")
    include_publications = bool(config.get("include_publications", True))
    biolink_opposites = bool(config.get("biolink_opposites", False))
    requests = analysis_root / ("inputs/scoring-requests.parquet" if score else "inputs/empty-requests.parquet")
    calibration = analysis_root / (
        "inputs/calibration-requests.parquet" if score else "inputs/empty-calibration-requests.parquet"
    )
    output = analysis_root / "runs" / run
    staging = output.with_name(f"{output.name}.partial")
    if output.is_dir():
        stats = json.loads((output / "inference-stats.json").read_text())
        if stats.get("checkpoint_sha256") != sha256_file(checkpoint):
            raise ValueError("cached inference belongs to a different checkpoint")
        if stats.get("request_sha256") != sha256_file(requests) or stats.get(
            "calibration_request_sha256"
        ) != sha256_file(calibration):
            raise ValueError("cached inference belongs to different frozen scoring requests")
        if stats.get("text_store") != text_store or stats.get("device") != device:
            raise ValueError("cached inference uses a different device or text-store placement")
        if (
            stats.get("statement_exclusion_sha256") != (exclusion.exclusion_sha256 if exclusion else None)
            or stats.get("include_publications", True) != include_publications
            or bool(stats.get("biolink_opposites", False)) != biolink_opposites
        ):
            raise ValueError("cached inference uses different background-graph features")
        validate_checksums(output, stats["artifact_sha256"])
        return output

    require_gpu_worker(runtime)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    started = time.perf_counter()
    try:
        stats = infer_dataset(
            root,
            requests,
            calibration,
            staging,
            checkpoint,
            run_id=run,
            config_sha256=metadata["config_hash"],
            device=device,
            batch_size=batch_size,
            text_store=text_store,
            excluded_statement_ids=exclusion.statement_ids if exclusion is not None else None,
            include_publications=include_publications,
            biolink_opposites=biolink_opposites,
        )
        checksums = stats["checksums"]
        stats["local_download_seconds"] = 0.0
        stats["local_wall_seconds"] = time.perf_counter() - started
        stats["downloaded_bytes"] = 0
        stats["artifact_sha256"] = checksums
        atomic_write_json(staging / "inference-stats.json", stats)
        validate_checksums(staging, checksums)
        staging.rename(output)
        return output
    finally:
        # Release cached blocks between seeds and on every failure. The calling analysis process
        # remains alive for CPU aggregation, so relying on process exit would retain every seed's
        # allocator cache until the whole report finished.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
