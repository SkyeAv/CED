from __future__ import annotations

import json
from pathlib import Path

import pytest

from ced.acquisition.base import atomic_write_json
from ced.local_training import _register_background_options
from ced.model.clinical_background import ClinicalExclusion


def exclusion() -> ClinicalExclusion:
    return ClinicalExclusion("dataset", "snapshot", 1, "a" * 64, "b" * 64, (2,))


def test_default_background_options_leave_run_config_unchanged(tmp_path: Path) -> None:
    original = {"dataset": "dataset", "mode": "train"}
    atomic_write_json(tmp_path / "run-config.json", original)
    _register_background_options(tmp_path, None, None, True)
    assert json.loads((tmp_path / "run-config.json").read_text()) == original


def test_background_options_are_registered_and_resume_must_match(tmp_path: Path) -> None:
    atomic_write_json(tmp_path / "run-config.json", {"dataset": "dataset", "mode": "train"})
    selected = exclusion()
    path = tmp_path / "clinical-exclusion.json"
    _register_background_options(tmp_path, path, selected, False)
    config = json.loads((tmp_path / "run-config.json").read_text())
    assert config["clinical_exclusion"] == str(path)
    assert config["statement_exclusion_sha256"] == selected.exclusion_sha256
    assert config["include_publications"] is False
    assert config["background_options_registered"] is True

    _register_background_options(tmp_path, path, selected, False)
    with pytest.raises(ValueError, match="different background-graph options"):
        _register_background_options(tmp_path, path, selected, True)
    with pytest.raises(ValueError, match="different background-graph options"):
        _register_background_options(tmp_path, path, selected, False, biolink_opposites=True)
    with pytest.raises(ValueError, match="different background-graph options"):
        _register_background_options(tmp_path, None, None, False)


def test_biolink_opposites_are_registered_and_cannot_be_disabled_on_resume(tmp_path: Path) -> None:
    atomic_write_json(tmp_path / "run-config.json", {"dataset": "dataset", "mode": "train"})
    _register_background_options(tmp_path, None, None, True, biolink_opposites=True)
    config = json.loads((tmp_path / "run-config.json").read_text())
    assert config["biolink_opposites"] is True
    assert config["background_options_registered"] is True

    _register_background_options(tmp_path, None, None, True, biolink_opposites=True)
    with pytest.raises(ValueError, match="different background-graph options"):
        _register_background_options(tmp_path, None, None, True, biolink_opposites=False)
