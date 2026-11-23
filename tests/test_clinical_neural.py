from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ced.acquisition.base import sha256_file
from ced.model.clinical_context_features import ContextFeatureConfig
from ced.model.clinical_neural import (
    MultitaskProfileScorer,
    NeuralConfig,
    NeuralExample,
    _sampled_allowed,
    neural_score_overrides,
    prepare_neural_examples,
    train_multitask,
)
from ced.model.clinical_profile import ClinicalStatement, ProfileTarget, TargetKind
from ced.model.clinical_representations import ClinicalRepresentations, RepresentationVectors


def example(kind: TargetKind = "phenotype", offset: float = 0.0) -> NeuralExample:
    target = ProfileTarget("CED:Family_1", "train", kind, "HP:A", ("biolink:has_phenotype",))
    return NeuralExample(
        target=target,
        profile=np.asarray([1.0 + offset, 0.5], dtype=np.float32),
        candidates=np.asarray([[1.0, 0.0], [0.0, 1.0], [0.5 + offset, 0.25]], dtype=np.float32),
        candidate_ids=("HP:A", "HP:B", "HP:Unseen"),
        allowed=np.asarray([True, True, True], dtype=np.bool_),
        target_index=0,
    )


def row(identifier: str, object_id: str, *, attributes: dict[str, object] | None = None) -> ClinicalStatement:
    return ClinicalStatement(
        "CED:Family_1",
        "cv",
        "CED:Family_1",
        "biolink:has_phenotype",
        object_id,
        identifier,
        json.dumps(attributes or {}),
        "{}",
        0,
    )


def test_shared_profile_and_optional_candidate_heads_cover_all_kinds() -> None:
    shared = MultitaskProfileScorer(2, 4, "shared")
    separate = MultitaskProfileScorer(2, 4, "separate")
    assert MultitaskProfileScorer.parameter_count(2, 4, "shared") == sum(
        parameter.numel() for parameter in shared.parameters()
    )
    assert MultitaskProfileScorer.parameter_count(2, 4, "separate", 5) == sum(
        parameter.numel() for parameter in MultitaskProfileScorer(2, 4, "separate", 5).parameters()
    )
    assert MultitaskProfileScorer.parameter_count(2, 4, "separate", 5) > MultitaskProfileScorer.parameter_count(
        2, 4, "shared", 5
    )
    assert set(shared.heads) == {"phenotype", "mutation", "treatment", "location"}
    assert shared.shared_candidate_encoder is not None
    assert shared.candidate_encoders is None
    assert separate.shared_candidate_encoder is None
    assert separate.candidate_encoders is not None
    profile = torch.tensor([[1.0, 0.5]])
    candidates = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    loss = shared("phenotype", profile, candidates).sum() + shared("mutation", profile, candidates).sum()
    loss.backward()
    profile_linear = shared.profile_encoder[0]
    candidate_linear = shared.shared_candidate_encoder[0]
    assert isinstance(profile_linear, nn.Linear)
    assert isinstance(candidate_linear, nn.Linear)
    assert profile_linear.weight.grad is not None
    assert bool(torch.isfinite(profile_linear.weight.grad).all())
    assert candidate_linear.weight.grad is not None


def test_unseen_candidates_receive_feature_based_seed_ensemble_scores() -> None:
    first = MultitaskProfileScorer(2, 4, "shared")
    second = MultitaskProfileScorer(2, 4, "shared")
    scores = neural_score_overrides([first, second], [example()])
    values = scores["CED:Family_1", "phenotype", "HP:A"]
    assert set(values) == {"HP:A", "HP:B", "HP:Unseen"}
    assert all(np.isfinite(value) for value in values.values())


def test_neural_preparation_masks_target_from_profile_and_candidate_sources() -> None:
    target = ProfileTarget("CED:Family_1", "cv", "phenotype", "HP:A", ("biolink:has_phenotype",), 0)
    masked = row("target", "HP:A", attributes={"effect_size": "not numeric"})
    visible = row("visible", "HP:B")
    candidates: dict[TargetKind, tuple[str, ...]] = {"phenotype": ("HP:A", "HP:B", "HP:Unseen")}
    with_target = prepare_neural_examples(
        [masked, visible],
        [masked, visible],
        candidates,
        ContextFeatureConfig(hash_dimension=16),
        targets=[target],
        training=True,
    )[0]
    without_target = prepare_neural_examples(
        [visible], [visible], candidates, ContextFeatureConfig(hash_dimension=16), targets=[target], training=True
    )[0]
    assert with_target.masked_statement_ids == ("target",)
    np.testing.assert_array_equal(with_target.context_profile, without_target.context_profile)
    np.testing.assert_array_equal(with_target.profile_query, without_target.profile_query)
    np.testing.assert_array_equal(with_target.candidates, without_target.candidates)


def test_parallel_preparation_matches_serial_and_preserves_known_positive_masks() -> None:
    target = ProfileTarget("CED:Family_1", "cv", "phenotype", "HP:A", ("biolink:has_phenotype",), 0)
    other = ProfileTarget("CED:Family_1", "cv", "phenotype", "HP:B", ("biolink:has_phenotype",), 0)
    rows = [row("target", "HP:A"), row("visible", "HP:B")]
    candidates: dict[TargetKind, tuple[str, ...]] = {"phenotype": ("HP:A", "HP:B", "HP:Unseen")}
    config = ContextFeatureConfig(hash_dimension=16)
    serial = prepare_neural_examples(rows, rows, candidates, config, targets=[target, other], training=True)
    parallel = prepare_neural_examples(
        rows, rows, candidates, config, targets=[target, other], training=True, workers=2
    )
    assert len(parallel) == 2
    for expected, actual in zip(serial, parallel, strict=True):
        assert actual.target == expected.target
        assert actual.masked_statement_ids == expected.masked_statement_ids
        np.testing.assert_array_equal(actual.context_profile, expected.context_profile)
        np.testing.assert_array_equal(actual.profile_query, expected.profile_query)
        np.testing.assert_array_equal(actual.candidates, expected.candidates)
        np.testing.assert_array_equal(actual.allowed, expected.allowed)
    assert not serial[0].allowed[1]
    assert not serial[1].allowed[0]
    with pytest.raises(ValueError, match="workers must be positive"):
        prepare_neural_examples(rows, rows, candidates, config, targets=[target], training=True, workers=0)


def test_external_representations_support_distinct_profile_and_candidate_widths() -> None:
    target = ProfileTarget("CED:Family_1", "cv", "phenotype", "HP:A", ("biolink:has_phenotype",), 0)
    visible = row("visible", "HP:B")
    identifiers = ("CED:Family_1", "HP:A", "HP:B", "HP:Unseen")
    background = RepresentationVectors(
        "background",
        "a" * 64,
        2,
        2,
        {identifier: np.asarray([1.0, 0.0], dtype=np.float32) for identifier in identifiers},
    )
    text = RepresentationVectors(
        "text",
        "b" * 64,
        2,
        2,
        {identifier: np.asarray([0.0, 1.0], dtype=np.float32) for identifier in identifiers},
    )
    prepared = prepare_neural_examples(
        [visible],
        [visible],
        {"phenotype": ("HP:A", "HP:B", "HP:Unseen")},
        ContextFeatureConfig(hash_dimension=16),
        targets=[target],
        training=True,
        representations=ClinicalRepresentations(background=background, text=text),
    )[0]
    assert prepared.for_source("background").profile.shape == (18,)
    assert prepared.for_source("background").candidates.shape == (3, 18)
    assert prepared.for_source("text").profile.shape == (16,)
    assert prepared.for_source("text").candidates.shape == (3, 18)
    combined = prepared.for_source("background_text")
    assert combined.profile.shape == (18,)
    assert combined.candidates.shape == (3, 20)
    model = MultitaskProfileScorer(18, 4, "shared", candidate_input_width=20)
    scores = neural_score_overrides([model], [combined])
    assert len(scores["CED:Family_1", "phenotype", "HP:A"]) == 3


def test_nonfinite_neural_loss_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def nonfinite(
        self: MultitaskProfileScorer, kind: str, profile: torch.Tensor, candidates: torch.Tensor
    ) -> torch.Tensor:
        return torch.full_like(candidates[:, :, 0], float("nan"))

    monkeypatch.setattr(MultitaskProfileScorer, "forward", nonfinite)
    with pytest.raises(ValueError, match="nonfinite neural loss"):
        train_multitask([example()], NeuralConfig(2, 4, "shared", 7, epochs=1))


def test_negative_sampling_is_deterministic_and_preserves_target_and_known_positive_masks() -> None:
    base = example()
    sampled_example = NeuralExample(
        target=base.target,
        profile=base.profile,
        candidates=np.arange(12, dtype=np.float32).reshape(6, 2),
        candidate_ids=("HP:A", "HP:Known", "HP:B", "HP:C", "HP:D", "HP:E"),
        allowed=np.asarray([True, False, True, True, True, True], dtype=np.bool_),
        target_index=0,
    )
    first = _sampled_allowed([sampled_example], 2, seed=7, epoch=1, training_sha256="a" * 64)
    second = _sampled_allowed([sampled_example], 2, seed=7, epoch=1, training_sha256="a" * 64)
    np.testing.assert_array_equal(first, second)
    later = _sampled_allowed([sampled_example], 2, seed=7, epoch=2, training_sha256="a" * 64)
    assert not np.array_equal(first, later)
    assert int(first[0].sum()) == 3
    assert bool(first[0, 0])
    assert not bool(first[0, 1])
    np.testing.assert_array_equal(
        _sampled_allowed([sampled_example], 99, seed=7, epoch=1, training_sha256="a" * 64)[0],
        sampled_example.allowed,
    )
    target_only = replace(
        sampled_example, allowed=np.asarray([True, False, False, False, False, False], dtype=np.bool_)
    )
    np.testing.assert_array_equal(
        _sampled_allowed([target_only], 2, seed=7, epoch=1, training_sha256="a" * 64)[0],
        target_only.allowed,
    )
    with pytest.raises(ValueError, match="negative ratio"):
        NeuralConfig(2, 4, "shared", 7, negative_ratio=0)


def test_concurrent_training_has_seed_deterministic_initialization() -> None:
    configs = [NeuralConfig(2, 4, "shared", seed, epochs=1) for seed in (7, 11, 7, 11)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda config: train_multitask([example()], config), configs))
    for key, value in results[0].model.state_dict().items():
        torch.testing.assert_close(value, results[2].model.state_dict()[key], rtol=0, atol=0)


@pytest.mark.parametrize("negative_ratio", [None, 1])
def test_checkpoint_resume_matches_uninterrupted_training(tmp_path: Path, negative_ratio: int | None) -> None:
    config = NeuralConfig(2, 4, "shared", 7, epochs=2, checkpoint_interval=1, negative_ratio=negative_ratio)
    uninterrupted = train_multitask([example(), example(offset=0.1)], config)
    path = tmp_path / "resume.pt"
    partial = train_multitask([example(), example(offset=0.1)], config, checkpoint_path=path, stop_after_epoch=1)
    assert not partial.complete
    assert path.with_suffix(".pt.sha256").is_file()
    resumed = train_multitask([example(), example(offset=0.1)], config, checkpoint_path=path, resume=True)
    assert resumed.complete
    assert resumed.resumed_epoch == 1
    assert len(resumed.history) == 2
    for key, value in uninterrupted.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[key], rtol=0, atol=0)


def test_checkpoint_checksum_and_configuration_are_enforced(tmp_path: Path) -> None:
    config = NeuralConfig(2, 4, "shared", 7, epochs=1)
    path = tmp_path / "checkpoint.pt"
    train_multitask([example()], config, checkpoint_path=path)
    with pytest.raises(ValueError, match="configuration"):
        train_multitask([example()], NeuralConfig(2, 8, "shared", 7), checkpoint_path=path, resume=True)
    with pytest.raises(ValueError, match="configuration"):
        train_multitask(
            [example()], NeuralConfig(2, 4, "shared", 7, negative_ratio=1), checkpoint_path=path, resume=True
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["training_protocol"] = "stale"
    torch.save(payload, path)
    path.with_suffix(".pt.sha256").write_text(f"{sha256_file(path)}  {path.name}\n")
    with pytest.raises(ValueError, match="protocol"):
        train_multitask([example()], config, checkpoint_path=path, resume=True)
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        train_multitask([example()], config, checkpoint_path=path, resume=True)
