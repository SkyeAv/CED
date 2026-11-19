"""Restore only the model subtree used by scoring and inference.

Production checkpoints include one auxiliary linear head per fitted attribute field. Those heads
are trained for regularization but are never read by evaluation or treatment inference. Restoring
them through ``load_state_dict`` is quadratic in the number of heads because PyTorch filters the
remaining state separately for every child module. Replace that unused subtree before a strict
load so every encoder, decoder and feature tensor is still required and checked.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from ced.model.training import RelationalAutoencoder


def load_scoring_state(model: RelationalAutoencoder, state: Mapping[str, torch.Tensor]) -> int:
    """Strictly restore scoring tensors and return their count.

    Only ``attributes.*`` may be absent or dropped. Any missing, unexpected or shape-mismatched
    scoring tensor still raises, so this optimization cannot conceal checkpoint drift.
    """
    scoring = {key: value for key, value in state.items() if not key.startswith("attributes.")}
    model._modules["attributes"] = torch.nn.Module()
    model.load_state_dict(scoring, strict=True)
    return len(scoring)
