from __future__ import annotations

import json
import shutil
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

import modal
import pyarrow.parquet as pq

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.config.models import RuntimeConfig
from ced.modal_plan import (
    FunctionRunner,
    TransferPlan,
    VolumeClient,
    append_spend_record,
    dataset_transfer_plan,
    execute_plan,
    prepare_run_directory,
    validate_checkpoint,
    validate_training_resume,
)
from ced.preflight import require_cpu_worker, require_modal_credentials

if TYPE_CHECKING:
    from ced.model.training import TextStore


class TextCache(Protocol):
    def manifest(self) -> dict[str, Any]: ...

    def adopt_parts(
        self, encoded: Path, missing: Path, *, input_row_start: int = 0, rows: int | None = None
    ) -> int: ...


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


class ModalVolumeAdapter(VolumeClient):
    def __init__(self, volume: Any) -> None:
        self.volume = volume

    def upload(self, files: Mapping[str, Path]) -> None:
        # `batch_upload` writes through VolumePutFiles and finalizes on context exit. An explicit
        # commit here is both redundant and fatal: modal>=1.6 restricts commit()/reload() to
        # containers that mount the volume, and this adapter always runs client-side.
        with self.volume.batch_upload(force=True) as batch:
            for remote, local in files.items():
                batch.put_file(str(local), remote)

    def download(self, remote: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        with local.open("wb") as stream:
            self.volume.read_file_into_fileobj(remote, stream)

    def remove(self, remote: str, *, recursive: bool = False) -> None:
        # VolumeRemoveFile is a durable server-side call, so no client-side commit follows.
        with suppress(FileNotFoundError):
            self.volume.remove_file(remote, recursive=recursive)

    def list(self, prefix: str) -> list[str]:
        return [entry.path for entry in self.volume.listdir(prefix, recursive=True)]


class ModalFunctionRunner(FunctionRunner):
    def __init__(self, functions: dict[str, Any], volume: Any) -> None:
        self.functions = functions
        self.volume = volume

    def call(self, function: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self.functions[function].remote(payload, self.volume)

    def stream(self, function: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        yield from self.functions[function].remote_gen(payload, self.volume)


# Container-side runtime requirements, derived from the modules the serialized functions
# import (`ced.model.*`, `ced.config.models`) rather than from the whole pyproject.
#
# Why: installing the full dependency set made every GPU stage die with ImageBuildError.
# `tablassert==22.3.0` publishes no cp313 wheel, so pip fell back to a maturin/Rust build
# that fails inside the CUDA runtime image, and no container imports it anyway: `ced.preflight`
# imports tablassert lazily inside `require_fullmap`, which only ever runs on wenceslaus.
# `tests/test_modal_image_contract.py` re-derives the import graph and fails on drift.
CONTAINER_REQUIREMENTS: tuple[str, ...] = (
    "duckdb>=1.4,<2",
    "numpy>=2.2",
    "pyarrow>=21",
    "pydantic>=2.12,<3",
    "pyyaml>=6.0.2",
    "safetensors>=0.8",
    "zstandard>=0.23",
)
# Extra requirements for the text-encoding image. `hf-transfer` is mandatory there because
# the image sets HF_HUB_ENABLE_HF_TRANSFER=1, which the hub raises on when it is missing.
# `pillow` is not imported by CED code: `google/embeddinggemma-2` is multimodal, so
# transformers resolves an image processor at load time and fails without the pil backend.
TEXT_REQUIREMENTS: tuple[str, ...] = (
    "hf-transfer>=0.1.9",
    "huggingface-hub>=0.36,<2",
    "pillow>=11",
    "sentence-transformers>=6.1,<7",
    "transformers>=5.18,<6",
)


def build_image(runtime: RuntimeConfig, *, text: bool = False) -> Any:
    # Every install runs before the source copy so editing `src` reuses the cached dependency
    # layers instead of reinstalling torch and the encoders on each run.
    #
    # torch and torchvision must resolve from the same CUDA index or pip pairs a cu124 torch with
    # a CPU torchvision. torchvision is never imported by CED code: `google/embeddinggemma-2` is
    # multimodal, so its processor chain raises ImportError without it. A CPU pre-flight caught
    # that, after pillow alone proved insufficient, instead of billing another GPU run.
    image = (
        modal.Image.from_registry(runtime.modal.base_image, add_python=runtime.modal.python_version)
        .pip_install("uv")
        .pip_install("torch>=2.6", "torchvision>=0.21", index_url=runtime.modal.torch_index_url)
        .pip_install(*CONTAINER_REQUIREMENTS)
    )
    if text:
        image = image.pip_install(*TEXT_REQUIREMENTS).env(
            {"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"}
        )
    return image.add_local_dir("src", "/ced/src", copy=True).env({"PYTHONPATH": "/ced/src", "PYTHONUTF8": "1"})


def create_app(
    runtime: RuntimeConfig, volume: Any, run_name: str, *, include_encoding: bool = False
) -> tuple[Any, dict[str, Any]]:
    app = modal.App(run_name)
    common = {
        "image": build_image(runtime),
        "gpu": runtime.modal.gpu,
        "cpu": runtime.modal.cpu,
        "memory": runtime.modal.memory_mb,
        "timeout": runtime.modal.timeout_seconds,
        "single_use_containers": runtime.modal.single_use_containers,
        "serialized": True,
        "volumes": {"/data": volume},
    }

    def _prepare(payload: dict[str, Any], volume: Any) -> Path:
        volume.reload()
        root = Path(payload["root"])
        checkpoint = Path(payload.get("checkpoint_path", "/scratch/checkpoint.pt"))
        checkpoint.unlink(missing_ok=True)
        source = Path("/data/checkpoint.pt")
        if source.exists():
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, checkpoint)
        output = Path(payload["output_prefix"])
        output.mkdir(parents=True, exist_ok=True)
        return root

    @app.function(**common)
    def train_group(payload: dict[str, Any], volume: Any) -> dict[str, Any]:
        from ced.model.training import train_batches

        root = _prepare(payload, volume)
        from ced.model.training import DEFAULT_LEARNING_RATE

        metrics = train_batches(
            root,
            epochs=payload["epochs"],
            learning_rate=payload.get("learning_rate", DEFAULT_LEARNING_RATE),
            seed=payload["seed"],
            checkpoint_path=Path(payload["checkpoint_path"]),
            device=payload.get("device", "cuda"),
            selected_indices=payload["selected_indices"],
            start_epoch=payload["start_epoch"],
            start_cursor=payload["start_cursor"],
            edge_type_count=payload["edge_type_count"],
            global_cursor=payload.get("global_cursor"),
            max_batches=payload["max_batches"],
            auxiliary_weight=payload.get("auxiliary_weight", 0.1),
            attribute_weight=payload.get("attribute_weight", 0.1),
            biolink_opposites=payload.get("biolink_opposites", False),
        )
        checkpoint = Path(payload["checkpoint_path"])
        validate_checkpoint(checkpoint.parent, payload["config_sha256"], metrics)
        output = Path(payload["output_prefix"])
        atomic_write_json(output / "metrics.json", metrics)
        shutil.copy2(checkpoint, output / "checkpoint.pt")
        for name in ("checkpoint.sha256", "checkpoint.json"):
            source = checkpoint.parent / name
            if source.exists():
                shutil.copy2(source, output / name)
        validate_checkpoint(output, payload["config_sha256"], metrics)
        volume.commit()
        return metrics

    @app.function(**common)
    def evaluate(payload: dict[str, Any], volume: Any) -> dict[str, Any]:
        from ced.model.clinical_metrics import STATEMENT_RANKS_NAME
        from ced.model.evaluation import evaluate_dataset

        root = _prepare(payload, volume)
        output = Path(payload["output_prefix"])
        report = evaluate_dataset(
            root,
            split=payload.get("split", "test"),
            checkpoint=Path(payload["checkpoint_path"]) if payload.get("checkpoint_path") else None,
            seed=payload.get("seed", 20261110),
            device=payload.get("device", "cuda"),
            ranking=payload.get("ranking", "exact"),
            # Per-statement ranks return as a sidecar table so clinical-group, per-family and
            # family-size-weighted summaries stay CPU recomputations instead of extra paid runs.
            rank_export_path=output / STATEMENT_RANKS_NAME,
            biolink_opposites=payload.get("biolink_opposites", False),
        )
        atomic_write_json(output / "metrics.json", report)
        volume.commit()
        return report

    @app.function(**common)
    def infer(payload: dict[str, Any], volume: Any) -> dict[str, Any]:
        from ced.model.inference import infer_dataset

        root = _prepare(payload, volume)
        report = infer_dataset(
            root,
            root / "analysis/scoring-requests.parquet",
            root / "analysis/calibration-requests.parquet",
            Path(payload["output_prefix"]),
            Path(payload["checkpoint_path"]),
            run_id=payload["run_id"],
            config_sha256=payload["config_sha256"],
            device=payload.get("device", "cuda"),
            batch_size=payload.get("batch_size", 4096),
            text_store=payload.get("text_store", "host_fp32"),
            biolink_opposites=payload.get("biolink_opposites", False),
        )
        volume.commit()
        return report

    functions: dict[str, Any] = {"train_group": train_group, "evaluate": evaluate, "infer": infer}
    if include_encoding:
        model_volume = modal.Volume.from_name("ced-text-models-v1", create_if_missing=True)
        encoding_common = common | {
            "image": build_image(runtime, text=True),
            "gpu": runtime.text_encoding.ensemble.gpu,
            "volumes": {"/data": volume, "/hf": model_volume},
        }

        @app.function(**encoding_common)
        def encode_text(payload: dict[str, Any], volume: Any) -> Iterator[dict[str, Any]]:
            from ced.config.models import EnsembleTextEncodingSettings
            from ced.model.encoding import iter_encode_missing_parts
            from ced.model.text_models import create_ensemble_encoder

            root = _prepare(payload, volume)
            settings = EnsembleTextEncodingSettings.model_validate(payload["ensemble"])
            encoder = create_ensemble_encoder(settings, device="cuda")
            model_volume.commit()
            staged = Path("/scratch/text-encoded")
            shutil.rmtree(staged, ignore_errors=True)
            output = Path(payload["output_prefix"])
            for descriptor in iter_encode_missing_parts(
                root / "missing.parquet",
                staged,
                encoder,
                start_row=payload["start_row"],
                start_part=payload["start_part"],
            ):
                for name in descriptor["files"]:
                    source = staged / name
                    destination = output / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
                    source.unlink()
                volume.commit()
                yield descriptor

        functions["encode_text"] = encode_text
    return app, functions


def confirm_paid(plan: TransferPlan, runtime: RuntimeConfig, *, assume_yes: bool, gpu: str | None = None) -> None:
    require_modal_credentials()
    message = (
        f"Start a paid Modal GPU {plan.mode} job using {gpu or runtime.modal.gpu}, "
        f"{len(plan.groups)} batch group(s), and {human_size(plan.total_bytes)} of ephemeral transfer storage?"
    )
    if assume_yes:
        print(f"Approved by --yes: {message}")
        return
    if not sys.stdin.isatty():
        raise RuntimeError("paid Modal jobs require an interactive terminal or explicit --yes")
    if input(f"{message}\nType RUN to continue: ").strip() != "RUN":
        raise RuntimeError("Modal job was not approved")


@contextmanager
def paid_run(runtime: RuntimeConfig, plan: TransferPlan, *, gpu: str, run_id: str | None = None) -> Iterator[None]:
    """Time one paid Modal attempt and append it to the spend ledger, success or failure.

    Wall seconds bound billed single-container GPU time from above; the ledger never
    invents a dollar figure. Failed attempts are recorded too, because a crashed job
    still consumes budget.
    """
    started = time.monotonic()
    outcome = "error"
    try:
        yield
        outcome = "ok"
    finally:
        append_spend_record(
            runtime,
            {
                "utc": datetime.now(tz=UTC).isoformat(timespec="seconds"),
                "mode": plan.mode,
                "gpu": gpu,
                "run_id": run_id,
                "outcome": outcome,
                "wall_seconds": round(time.monotonic() - started, 3),
                "groups": len(plan.groups),
                "shared_bytes": plan.shared_bytes,
                "group_bytes": sum(group.bytes for group in plan.groups),
                "total_bytes": plan.total_bytes,
            },
        )


def encode_text_remote(runtime: RuntimeConfig, missing: Path, cache: TextCache, *, assume_yes: bool = False) -> None:
    require_cpu_worker(runtime)
    if pq.ParquetFile(missing).metadata.num_rows == 0:
        return
    settings = runtime.text_encoding.ensemble
    size = missing.stat().st_size
    if size > runtime.modal.max_shared_bytes:
        raise ValueError(f"missing-text input is {size} bytes, exceeding the Modal shared transfer bound")
    plan = TransferPlan(
        mode="encode", root=missing.parent, shared={"missing.parquet": missing}, groups=[], shared_bytes=size
    )
    confirm_paid(plan, runtime, assume_yes=assume_yes, gpu=settings.gpu)
    manifest = cache.manifest()
    run_root = missing.parent / "text-modal.partial"
    if run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir()
    try:
        with (
            paid_run(runtime, plan, gpu=settings.gpu, run_id=missing.parent.name),
            modal.Volume.ephemeral(version=2) as volume,
        ):
            app, functions = create_app(runtime, volume, f"ced-encode-{uuid4().hex[:12]}", include_encoding=True)
            adapter = ModalVolumeAdapter(volume)
            with app.run():
                execute_plan(
                    plan,
                    runtime,
                    adapter,
                    ModalFunctionRunner(functions, volume),
                    run_root,
                    payload_overrides={
                        "ensemble": settings.model_dump(mode="json"),
                        "start_row": manifest["rows"],
                        "start_part": len(manifest["parts"]),
                    },
                    adopt_encoded=lambda root, descriptor: cache.adopt_parts(
                        root,
                        missing,
                        input_row_start=descriptor["input_row_start"],
                        rows=descriptor["rows"],
                    ),
                )
    finally:
        shutil.rmtree(run_root, ignore_errors=True)


def train_remote(
    runtime: RuntimeConfig,
    dataset: str,
    *,
    assume_yes: bool = False,
    epochs: int = 1,
    seed: int = 20261110,
    resume: str | None = None,
) -> Path:
    require_cpu_worker(runtime)
    root = runtime.artifact_path("datasets", dataset)
    plan = dataset_transfer_plan(root, runtime, "train")
    if resume:
        run_root = runtime.artifact_path("runs", resume)
        recorded = json.loads((run_root / "run-config.json").read_text())
        if recorded.get("dataset") != dataset or recorded.get("mode") != "train" or recorded.get("run_id") != resume:
            raise ValueError("resume run identity does not match the requested dataset and mode")
        validate_training_resume(plan, run_root, seed=seed)
    else:
        from ced.model.training import DEFAULT_LEARNING_RATE, MODEL_DIMENSION

        run_root = prepare_run_directory(
            runtime, dataset, "train", dimension=MODEL_DIMENSION, learning_rate=DEFAULT_LEARNING_RATE
        )
    confirm_paid(plan, runtime, assume_yes=assume_yes)
    with (
        paid_run(runtime, plan, gpu=runtime.modal.gpu, run_id=run_root.name),
        modal.Volume.ephemeral(version=2) as volume,
    ):
        app, functions = create_app(runtime, volume, f"ced-train-{run_root.name}")
        adapter = ModalVolumeAdapter(volume)
        with app.run():
            metrics = execute_plan(
                plan, runtime, adapter, ModalFunctionRunner(functions, volume), run_root, epochs=epochs, seed=seed
            )
    atomic_write_json(run_root / "metrics.json", metrics)
    return run_root


def evaluate_remote(
    runtime: RuntimeConfig,
    run: str,
    *,
    assume_yes: bool = False,
    split: str = "test",
    seed: int = 20261110,
    ranking: str = "exact",
) -> Path:
    require_cpu_worker(runtime)
    run_root = runtime.artifact_path("runs", run)
    config = json.loads((run_root / "run-config.json").read_text())
    checkpoint = run_root / "checkpoint.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"run checkpoint is missing: {checkpoint}")
    root = runtime.artifact_path("datasets", config["dataset"])
    plan = dataset_transfer_plan(root, runtime, "evaluate")
    # The plan downloads container metrics into `metrics.json`, so capture the training record
    # first and let the split-scoped writer restore it: validation metrics must survive a later
    # test evaluation for candidate selection and the final report.
    from ced.model.clinical_groups import build_clinical_group_index, load_clinical_group_index
    from ced.model.clinical_metrics import STATEMENT_RANKS_NAME, clinical_group_metrics, read_statement_ranks
    from ced.model.evaluation import preserve_training_metrics, write_evaluation_report

    # Derive the clinical sidecar before paying: a dataset whose per-statement group membership
    # cannot be reproduced must fail on CPU, not after GPU time is billed. It lives outside the
    # checksummed dataset directory, so neither dataset identity nor encoded features change.
    derived = runtime.artifact_path("derived", config["dataset"])
    has_clinical = bool(json.loads((root / "manifest.json").read_text()).get("clinical_groups"))
    if has_clinical:
        build_clinical_group_index(root, derived)

    preserved = preserve_training_metrics(run_root)
    confirm_paid(plan, runtime, assume_yes=assume_yes)
    with (
        paid_run(runtime, plan, gpu=runtime.modal.gpu, run_id=run_root.name),
        modal.Volume.ephemeral(version=2) as volume,
    ):
        app, functions = create_app(runtime, volume, f"ced-evaluate-{run_root.name}")
        adapter = ModalVolumeAdapter(volume)
        with app.run():
            execute_plan(
                plan,
                runtime,
                adapter,
                ModalFunctionRunner(functions, volume),
                run_root,
                seed=seed,
                payload_overrides={"split": split, "ranking": ranking},
            )
    report = json.loads((run_root / "metrics.json").read_text())
    if has_clinical:
        group_index, descriptor = load_clinical_group_index(derived)
        report["clinical_groups"] = clinical_group_metrics(
            read_statement_ranks(run_root / STATEMENT_RANKS_NAME),
            group_index,
            [group.id for group in descriptor.groups],
        )
    else:
        report["clinical_groups"] = {"skipped": "dataset declares no clinical groups"}
    write_evaluation_report(run_root, report, split=split, ranking=ranking, training_metrics=preserved)
    return run_root


def inference_remote(
    runtime: RuntimeConfig,
    run: str,
    analysis_root: Path,
    *,
    assume_yes: bool = False,
    batch_size: int = 4096,
    score: bool = True,
    text_store: TextStore = "host_fp32",
) -> Path:
    """Run one seed on Modal, then leave validated immutable outputs and stats on this machine."""
    from ced.kg.audit import validate_checksums

    require_cpu_worker(runtime)
    run_root = runtime.artifact_path("runs", run)
    config = json.loads((run_root / "run-config.json").read_text())
    if config.get("dataset") is None or config.get("mode") != "train":
        raise ValueError("inference requires a completed training run")
    checkpoint = run_root / "checkpoint.pt"
    metadata = json.loads((run_root / "checkpoint.json").read_text())
    validate_checkpoint(run_root, metadata["config_hash"])
    root = runtime.artifact_path("datasets", config["dataset"])
    requests = analysis_root / ("inputs/scoring-requests.parquet" if score else "inputs/empty-requests.parquet")
    calibration = analysis_root / (
        "inputs/calibration-requests.parquet" if score else "inputs/empty-calibration-requests.parquet"
    )
    plan = dataset_transfer_plan(
        root,
        runtime,
        "infer",
        extra_shared={
            "analysis/scoring-requests.parquet": requests,
            "analysis/calibration-requests.parquet": calibration,
        },
    )
    output = analysis_root / "runs" / run
    staging = output.with_name(f"{output.name}.partial")
    if output.is_dir():
        stats = json.loads((output / "inference-stats.json").read_text())
        if stats.get("checkpoint_sha256") != sha256_file(checkpoint):
            raise ValueError("cached inference belongs to a different checkpoint")
        if stats.get("text_store", "host_fp32") != text_store:
            raise ValueError("cached inference uses a different text-store placement")
        if stats.get("request_sha256") != sha256_file(requests) or stats.get(
            "calibration_request_sha256"
        ) != sha256_file(calibration):
            raise ValueError("cached inference belongs to different frozen scoring requests")
        validate_checksums(output, stats["artifact_sha256"])
        return output
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for name in ("checkpoint.pt", "checkpoint.sha256", "checkpoint.json"):
        shutil.copy2(run_root / name, staging / name)
    confirm_paid(plan, runtime, assume_yes=assume_yes)
    try:
        with (
            paid_run(runtime, plan, gpu=runtime.modal.gpu, run_id=run),
            modal.Volume.ephemeral(version=2) as volume,
        ):
            app, functions = create_app(runtime, volume, f"ced-infer-{run_root.name}")
            adapter = ModalVolumeAdapter(volume)
            with app.run():
                execute_plan(
                    plan,
                    runtime,
                    adapter,
                    ModalFunctionRunner(functions, volume),
                    staging,
                    payload_overrides={
                        "run_id": run,
                        "config_sha256": metadata["config_hash"],
                        "batch_size": batch_size,
                        "text_store": text_store,
                    },
                )
        for name in ("checkpoint.pt", "checkpoint.sha256", "checkpoint.json"):
            (staging / name).unlink()
        staging.rename(output)
        return output
    finally:
        for name in ("checkpoint.pt", "checkpoint.sha256", "checkpoint.json"):
            (staging / name).unlink(missing_ok=True)
