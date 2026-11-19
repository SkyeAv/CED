from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from analysis_support import prepared_dataset

from ced.model.losses import AuxiliaryAttributeDecoder
from ced.model.scoring import load_scoring_state
from ced.model.training import build_model


def test_scoring_restore_drops_only_auxiliary_heads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The production fast path must preserve every tensor used by the encoder and decoder."""
    _, dataset = prepared_dataset(tmp_path, monkeypatch)
    document = json.loads((dataset / "manifest.json").read_text())
    reference = build_model(document, dataset, document["edge_type_count"], seed=0)
    reference.attributes = AuxiliaryAttributeDecoder(32, {1: 3}, [5])
    state = reference.state_dict()
    assert any(key.startswith("attributes.") for key in state)
    candidate = build_model(document, dataset, document["edge_type_count"], seed=1)
    candidate.attributes = AuxiliaryAttributeDecoder(32, {1: 3}, [5])

    count = load_scoring_state(candidate, state)

    restored = candidate.state_dict()
    expected = {key: value for key, value in state.items() if not key.startswith("attributes.")}
    assert count == len(expected)
    assert restored.keys() == expected.keys()
    assert all(torch.equal(restored[key], value) for key, value in expected.items())
    assert not any(key.startswith("attributes.") for key in restored)
    # An already compact checkpoint follows the same strict path.
    load_scoring_state(candidate, expected)


def test_scoring_restore_still_rejects_missing_and_unexpected_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, dataset = prepared_dataset(tmp_path, monkeypatch)
    document = json.loads((dataset / "manifest.json").read_text())
    model = build_model(document, dataset, document["edge_type_count"], seed=0)
    state = model.state_dict()
    missing = {key: value for key, value in state.items() if key != "decoder.projection.weight"}
    with pytest.raises(RuntimeError, match="Missing key"):
        load_scoring_state(model, missing)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_scoring_state(model, {**state, "decoder.unexpected": torch.tensor(1.0)})
