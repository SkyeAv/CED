"""Train on the local workstation GPUs without Modal.

Why this module exists: the production workload fits on the four local P100s, so training needs no
billed container time. This module owns only what is genuinely local -- the workstation guard, the
device choice, the thread budget, and the run directory. The training loop itself is
``ced.model.training.train_batches``, shared with the Modal path.

Delegating rather than reimplementing the loop matters for correctness, not tidiness. A separate
loop drifts: an earlier version here saved ``config_sha256`` and no ``checkpoint.json``, while
``modal_plan.validate_checkpoint`` requires ``config_hash`` plus a checksum sidecar, so its runs
could not be evaluated at all. It also dropped the out-of-memory retry that thins message-passing
edges, which on a 16 GiB card turns one oversized batch into a lost run.

Data parallelism is deliberately unsupported. ``_reduce_gradients`` exists but nothing calls it, so
a multi-rank run trains ``world_size`` independent models and rank 0 saves one of them while
reporting success. See ``docs/local-multi-gpu-plan.md`` items 1 and 2 before enabling it.
"""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from ced.acquisition.base import atomic_write_json
from ced.config import is_remote_worker
from ced.config.models import RuntimeConfig
from ced.modal_plan import prepare_run_directory
from ced.model.clinical_background import ClinicalExclusion
from ced.model.training import (
    DEFAULT_LEARNING_RATE,
    MODEL_DIMENSION,
    TextStore,
    resolve_device,
    train_batches,
)

# Per-rank thread count. Measured on this host: one process scales to about 16 threads and then
# regresses badly (32 threads 0.37 s/batch, 80 threads 1.86 s/batch), because the remaining cost is
# latency-bound Python rather than bandwidth-bound BLAS.
DEFAULT_THREADS_PER_RANK = 16

# Batches between resumable checkpoints. At the measured production rate this is roughly eleven
# minutes, so a crash costs minutes rather than the tens of hours a full epoch takes.
DEFAULT_CHECKPOINT_EVERY = 500


def require_gpu_worker(runtime: RuntimeConfig) -> None:
    """Confirm this is the sanctioned workstation and that an accelerator is actually present.

    Deliberately not ``require_cpu_worker``: preprocessing and GPU ranks are separate axes, and
    each GPU rank sets its own measured intra-op thread count instead.
    """
    if not is_remote_worker() or not socket.gethostname().startswith("wenceslaus"):
        raise RuntimeError("local GPU training must run on wenceslaus through the ced remote worker")
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device is available; local GPU training requires an accelerator")
    unsupported = [
        name
        for name in (torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count()))
        if not _device_supported()
    ]
    if unsupported:
        raise RuntimeError(
            f"torch build does not support {sorted(set(unsupported))}; select a compatible CUDA wheel (cu126/cu128)"
        )


def _device_supported() -> bool:
    """Whether the installed torch ships kernels for the local accelerator."""
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}" in torch.cuda.get_arch_list()


def distributed_state() -> tuple[int, int, bool]:
    """Rank, world size, and whether a distributed launcher started this process."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), True
    return 0, 1, False


def local_rank() -> int:
    """GPU index for this process.

    ``LOCAL_RANK`` is what torchrun and accelerate both set, and it indexes the devices this process
    can actually see. The global ``RANK`` does not: with more than one node, or with a restricted
    ``CUDA_VISIBLE_DEVICES``, global rank would address a device that does not exist locally.
    """
    return int(os.environ.get("LOCAL_RANK", "0"))


def _reduce_gradients(model: torch.nn.Module, world_size: int) -> None:
    """Average every gradient across ranks so all of them apply the same step.

    Currently unreferenced: see the module docstring and ``docs/local-multi-gpu-plan.md``. Kept
    because it is the missing piece, and deleting it would hide why multi-rank is refused below.
    """
    for parameter in model.parameters():
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad /= world_size


def open_train_run(runtime: RuntimeConfig, dataset: str, *, learning_rate: float) -> tuple[Path, dict[str, Any]]:
    """Create the run directory for a dataset and return it with the manifest.

    Split out from ``train_local`` because a launcher must create the run directory before spawning
    ranks: every rank needs the same path up front, and there is no cheap way to broadcast it
    afterwards.

    Checksums are deliberately not validated here. ``prepare_run_directory`` already calls
    ``validate_checksums`` over the whole dataset, and doing it twice costs minutes of single-core
    hashing per run: the production dataset has 995,372 checksum entries.
    """
    root = runtime.artifact_path("datasets", dataset)
    document = json.loads((root / "manifest.json").read_text())
    run_root = prepare_run_directory(runtime, dataset, "train", dimension=MODEL_DIMENSION, learning_rate=learning_rate)
    return run_root, document


def _register_background_options(
    run_root: Path,
    path: Path | None,
    exclusion: ClinicalExclusion | None,
    include_publications: bool,
    biolink_opposites: bool = False,
) -> None:
    """Persist opt-in graph-input changes so inference cannot silently reconstruct a different model."""
    config_path = run_root / "run-config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"training run configuration is missing: {config_path}")
    config = json.loads(config_path.read_text())
    expected = {
        "clinical_exclusion": str(path) if path is not None else None,
        "statement_exclusion_sha256": exclusion.exclusion_sha256 if exclusion is not None else None,
        "include_publications": include_publications,
    }
    if biolink_opposites or config.get("biolink_opposites", False):
        expected["biolink_opposites"] = biolink_opposites
    existing = {key: config.get(key, True if key == "include_publications" else None) for key in expected}
    if config.get("background_options_registered") and existing != expected:
        raise ValueError("resumed run uses different background-graph options")
    if (
        exclusion is None
        and include_publications
        and not biolink_opposites
        and not config.get("background_options_registered")
    ):
        return
    config.update(expected, background_options_registered=True)
    atomic_write_json(config_path, config)


def train_local(
    runtime: RuntimeConfig,
    dataset: str,
    *,
    epochs: int = 1,
    seed: int = 20261110,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    text_store: TextStore = "device_fp16",
    max_batches: int | None = None,
    threads: int | None = None,
    auxiliary_weight: float = 0.1,
    attribute_weight: float = 0.1,
    checkpoint_every: int | None = DEFAULT_CHECKPOINT_EVERY,
    run_root: Path | None = None,
    clinical_exclusion: Path | None = None,
    include_publications: bool = True,
    biolink_opposites: bool = False,
) -> Path:
    """Train one seed on one local GPU and return the run directory.

    Pass ``run_root`` to resume: if it already holds a checkpoint, training continues from that
    checkpoint's epoch and cursor instead of starting over. ``max_batches`` bounds the run for
    measurement.
    """
    require_gpu_worker(runtime)
    _rank, _world_size, distributed = distributed_state()
    if distributed:
        # Refuse rather than silently train world_size independent models. Nothing calls
        # _reduce_gradients, so ranks never agree on a step and rank 0 would save one arbitrary
        # model while reporting success.
        raise RuntimeError(
            "data-parallel local training is not implemented: gradients are never all-reduced, so "
            "each rank would train an independent model. Run one process per GPU on separate "
            "datasets or seeds, or complete docs/local-multi-gpu-plan.md items 1 and 2 first."
        )

    root = runtime.artifact_path("datasets", dataset)
    exclusion = ClinicalExclusion.read(clinical_exclusion, root) if clinical_exclusion is not None else None
    resumed = run_root is not None and (run_root / "checkpoint.pt").is_file()
    if run_root is None:
        run_root, _ = open_train_run(runtime, dataset, learning_rate=learning_rate)
    run_root.mkdir(parents=True, exist_ok=True)
    _register_background_options(run_root, clinical_exclusion, exclusion, include_publications, biolink_opposites)

    resolved = resolve_device("auto")
    if threads is None:
        threads = DEFAULT_THREADS_PER_RANK
    torch.set_num_threads(threads)

    checkpoint_path = run_root / "checkpoint.pt"
    started = time.perf_counter()
    print(
        f"[local] {'resuming' if resumed else 'starting'} {dataset[:12]} seed={seed} device={resolved} "
        f"text_store={text_store} threads={threads} auxiliary_weight={auxiliary_weight} "
        f"checkpoint_every={checkpoint_every} run={run_root}",
        flush=True,
    )
    metrics = train_batches(
        root,
        epochs=epochs,
        learning_rate=learning_rate,
        seed=seed,
        checkpoint_path=checkpoint_path,
        checkpoint_every=checkpoint_every,
        device="auto",
        max_batches=max_batches,
        auxiliary_weight=auxiliary_weight,
        attribute_weight=attribute_weight,
        text_store=text_store,
        excluded_statement_ids=exclusion.statement_ids if exclusion is not None else None,
        include_publications=include_publications,
        biolink_opposites=biolink_opposites,
    )

    elapsed = time.perf_counter() - started
    trained = int(metrics["batches"])
    # Report the training-only rate. Dividing total wall clock by batch count folds in model
    # construction and the 12.75 GiB store load, which measured 275 s against 45 s of training on a
    # 40-batch run and overstated per-batch cost 7x. Setup is amortised over a real epoch, so the
    # wall clock is kept separately rather than discarded.
    train_seconds = float(metrics.get("train_seconds", 0.0))
    summary = {
        "loss": metrics["loss"],
        "batches": trained,
        "reductions": int(metrics["reductions"]),
        "context_required": int(metrics.get("context_required", 0.0)),
        "context_masked": int(metrics.get("context_masked", 0.0)),
        "epochs": epochs,
        "seed": seed,
        "learning_rate": learning_rate,
        "text_store": text_store,
        "world_size": 1,
        "dataset": dataset,
        "auxiliary_weight": auxiliary_weight,
        "attribute_weight": attribute_weight,
        "device": str(resolved),
        "threads": threads,
        "resumed": resumed,
        "train_seconds": round(train_seconds, 3),
        "setup_seconds": round(elapsed - train_seconds, 3),
        "wall_seconds": round(elapsed, 3),
        "ms_per_batch": round(train_seconds / max(trained, 1) * 1000, 3),
        "finished_utc": datetime.now(tz=UTC).isoformat(timespec="seconds"),
    }
    if exclusion is not None:
        summary.update(
            clinical_exclusion=str(clinical_exclusion),
            clinical_groups_excluded=exclusion.clinical_groups,
            clinical_statements_excluded=exclusion.statement_count,
            statement_exclusion_sha256=exclusion.exclusion_sha256,
            excluded_batches=int(metrics.get("excluded_batches", 0)),
        )
    if not include_publications:
        summary["include_publications"] = False
    if biolink_opposites:
        summary["biolink_opposites"] = True
    atomic_write_json(run_root / "metrics.json", summary)
    print(
        f"[local] complete: {trained} batches in {elapsed:.1f}s ({summary['ms_per_batch']} ms/batch) "
        f"loss={metrics['loss']:.6f} reductions={summary['reductions']}\n{json.dumps(summary, indent=1, sort_keys=True)}",
        flush=True,
    )
    return run_root


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point for one single-GPU run."""
    import argparse

    from ced.config.loader import load_runtime

    parser = argparse.ArgumentParser(prog="ced.local_training")
    parser.add_argument("dataset", help="prepared dataset identifier under .ced/datasets")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument(
        "--text-store",
        default="device_fp16",
        choices=("host_fp32", "host_fp16", "device_fp16"),
        help="where the frozen dense text matrix lives; device_fp16 keeps it in VRAM",
    )
    parser.add_argument("--max-batches", type=int, default=None, help="bound the run, for pilots")
    parser.add_argument("--threads", type=int, default=None, help="intra-op threads")
    parser.add_argument("--auxiliary-weight", type=float, default=0.1, help="0 disables the attribute head")
    parser.add_argument("--attribute-weight", type=float, default=0.1)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=DEFAULT_CHECKPOINT_EVERY,
        help="batches between resumable checkpoints; 0 disables periodic saving",
    )
    parser.add_argument("--run-root", default=None, help="run directory; resumes if it holds a checkpoint")
    parser.add_argument("--clinical-exclusion", default=None, help="whole-cohort clinical exclusion artifact")
    parser.add_argument("--without-publications", action="store_true", help="disable publication features")
    parser.add_argument(
        "--biolink-opposites",
        action="store_true",
        help="add missing directed symmetric/inverse messages under pinned Biolink topology",
    )
    arguments = parser.parse_args(argv)

    train_local(
        load_runtime(),
        arguments.dataset,
        epochs=arguments.epochs,
        seed=arguments.seed,
        learning_rate=arguments.learning_rate,
        text_store=arguments.text_store,  # type: ignore[arg-type]
        max_batches=arguments.max_batches,
        threads=arguments.threads,
        auxiliary_weight=arguments.auxiliary_weight,
        attribute_weight=arguments.attribute_weight,
        checkpoint_every=arguments.checkpoint_every or None,
        run_root=Path(arguments.run_root) if arguments.run_root else None,
        clinical_exclusion=Path(arguments.clinical_exclusion) if arguments.clinical_exclusion else None,
        include_publications=not arguments.without_publications,
        biolink_opposites=arguments.biolink_opposites,
    )


if __name__ == "__main__":
    main()
