from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from ced.acquisition.base import atomic_write_json, sha256_file
from ced.model.training import train_batches


@pytest.mark.gpu
def test_tiny_gpu_checkpoint_resume(tmp_path: Path, synthetic_dataset: Callable[..., int]) -> None:
    """Explicit local-GPU smoke: interrupt mid-epoch, then resume every remaining batch once."""
    if not torch.cuda.is_available():
        raise RuntimeError("the explicit GPU resume smoke requires CUDA; it must not skip")
    root = tmp_path / "dataset"
    synthetic_dataset(root, batches=6)
    checkpoint = tmp_path / "run/checkpoint.pt"
    try:
        partial = train_batches(
            root,
            epochs=1,
            seed=1,
            checkpoint_path=checkpoint,
            device="cuda",
            max_batches=2,
            checkpoint_every=1,
            auxiliary_weight=0.0,
        )
        interrupted = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert partial["batches"] == 2
        assert (interrupted["epoch"], interrupted["cursor"]) == (0, 2)
        assert interrupted["optimizer"]["state"], "the partial checkpoint must include optimizer state"

        resumed = train_batches(
            root,
            epochs=1,
            seed=1,
            checkpoint_path=checkpoint,
            device="cuda",
            auxiliary_weight=0.0,
        )
        restored = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert resumed["batches"] == 6
        assert (restored["epoch"], restored["cursor"]) == (1, 0)
        assert math.isfinite(resumed["loss"])
        digest = sha256_file(checkpoint)
        assert (checkpoint.parent / "checkpoint.sha256").read_text().split()[0] == digest

        destination = os.environ.get("CED_GPU_SMOKE_REPORT")
        if destination:
            atomic_write_json(
                Path(destination),
                {
                    "status": "passed",
                    "finite": True,
                    "checkpoint_verified": True,
                    "checkpoint_sha256": digest,
                    "resume_executed": True,
                    "partial_batches": partial["batches"],
                    "resumed_batches": resumed["batches"],
                    "interrupted_epoch": interrupted["epoch"],
                    "interrupted_cursor": interrupted["cursor"],
                    "resumed_epoch": restored["epoch"],
                    "resumed_cursor": restored["cursor"],
                    "loss": resumed["loss"],
                    "device": torch.cuda.get_device_name(0),
                    "torch_version": torch.__version__,
                },
            )
    finally:
        torch.cuda.empty_cache()
