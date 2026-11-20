from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from ced.acquisition.base import sha256_file
from ced.artifact_cleanup import CleanupError, execute_cleanup


def _write(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _layout(tmp_path: Path) -> SimpleNamespace:
    root = tmp_path / "store"
    sealed = _write(root / "sealed" / "baseline.bin", b"sealed-baseline")
    preserved = _write(root / "keep" / "manifest.json", b'{"keep": true}')
    stale_file = _write(root / "stale" / "checkpoint.pt", b"a" * 1000)
    weights = _write(root / "stale-run" / "run" / "weights.bin", b"b" * 2000)
    meta = _write(root / "stale-run" / "run" / "meta.json", b"c" * 300)
    other = _write(root / "other.txt", b"untouched")
    return SimpleNamespace(
        root=root,
        sealed=sealed,
        sealed_sha=sha256_file(sealed),
        preserved=preserved,
        preserved_sha=sha256_file(preserved),
        stale_file=stale_file,
        stale_dir=root / "stale-run",
        weights=weights,
        meta=meta,
        other=other,
        archive=root / "archive",
    )


def _candidate(path: Path, reason: str, archive_files: list[str] | None = None) -> dict[str, object]:
    return {
        "path": str(path),
        "reason": reason,
        "reference_check": "unreferenced",
        "archive_files": archive_files if archive_files is not None else [],
    }


def _default_candidates(layout: SimpleNamespace) -> list[dict[str, object]]:
    return [
        _candidate(layout.stale_file, "superseded checkpoint"),
        _candidate(layout.stale_dir, "superseded run", ["run/weights.bin", "run/meta.json"]),
    ]


def _write_plan(
    tmp_path: Path,
    layout: SimpleNamespace,
    candidates: list[dict[str, object]] | None = None,
    preserved: list[dict[str, object]] | None = None,
    sealed_sha: str | None = None,
) -> Path:
    plan = {
        "schema_version": 1,
        "created_utc": "2026-11-20T00:00:00+00:00",
        "allowed_roots": [str(layout.root)],
        "archive_root": str(layout.archive),
        "candidates": candidates if candidates is not None else _default_candidates(layout),
        "preserved": preserved
        if preserved is not None
        else [{"path": str(layout.preserved), "sha256": layout.preserved_sha}],
        "sealed_baseline": {"path": str(layout.sealed), "sha256": sealed_sha or layout.sealed_sha},
    }
    plan_path = tmp_path / "cleanup-plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan_path


def test_successful_deletion_archives_and_logs_exact_bytes(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    plan_path = _write_plan(tmp_path, layout)
    log_path = tmp_path / "cleanup-log.json"

    result = execute_cleanup(plan_path, log_path)

    assert result["status"] == "completed"
    assert result["deleted_count"] == 2
    assert result["freed_bytes"] == 1000 + 2000 + 300
    assert result["plan_sha256"] == sha256_file(plan_path)
    assert result["sealed_baseline_intact"] is True
    assert not layout.stale_file.exists()
    assert not layout.stale_dir.exists()
    assert layout.other.read_bytes() == b"untouched"
    assert layout.preserved.read_bytes() == b'{"keep": true}'
    archived = result["archived"]
    assert len(archived) == 2
    assert archived[0]["source"] == str(layout.weights)
    assert archived[0]["destination"] == str(layout.archive / "stale-run" / "run" / "weights.bin")
    assert archived[0]["status"] == "copied"
    assert (layout.archive / "stale-run" / "run" / "weights.bin").read_bytes() == b"b" * 2000
    assert (layout.archive / "stale-run" / "run" / "meta.json").read_bytes() == b"c" * 300
    deleted = result["deleted"]
    assert deleted[0]["sha256"] == hashlib.sha256(b"a" * 1000).hexdigest()
    assert deleted[0]["freed_bytes"] == 1000
    assert deleted[0]["logical_bytes"] == 1000
    assert deleted[1]["sha256"] is None
    assert deleted[1]["freed_bytes"] == 2300
    assert result["preserved"][0]["intact"] is True
    on_disk = json.loads(log_path.read_text(encoding="utf-8"))
    assert on_disk["status"] == "completed"
    assert on_disk["freed_bytes"] == 3300


@pytest.mark.parametrize(
    "case",
    [
        "outside_allowed_root",
        "candidate_is_allowed_root",
        "symlink_candidate",
        "ancestor_of_preserved",
        "preserved_checksum_mismatch",
        "sealed_checksum_mismatch",
        "reference_check_not_unreferenced",
        "archive_traversal",
        "archive_symlink",
        "archive_missing",
        "archive_oversize",
        "archive_inside_candidate",
        "archive_destination_collision",
        "archive_destination_symlink",
        "overlapping_candidates",
        "inside_protected_directory",
        "digest_on_directory",
        "candidate_special_file",
    ],
)
def test_refusals_happen_before_any_deletion(tmp_path: Path, case: str) -> None:
    """Reject an unsafe later entry without deleting any candidate."""
    layout = _layout(tmp_path)
    candidates = _default_candidates(layout)
    preserved: list[dict[str, object]] | None = None
    sealed_sha: str | None = None
    expects_validation_error = False
    if case == "outside_allowed_root":
        outside = _write(tmp_path / "outside" / "x.bin", b"outside-data")
        candidates = [_candidate(outside, "escape attempt")]
    elif case == "candidate_is_allowed_root":
        candidates = [_candidate(layout.root, "root deletion attempt")]
    elif case == "symlink_candidate":
        victim = _write(tmp_path / "victim" / "data.bin", b"victim-data")
        link = layout.root / "danger-link"
        link.symlink_to(victim)
        candidates = [_candidate(link, "symlink attempt")]
    elif case == "ancestor_of_preserved":
        preserved = [{"path": str(layout.weights), "sha256": None}]
        candidates = [_candidate(layout.stale_dir, "ancestor of preserved")]
    elif case == "preserved_checksum_mismatch":
        preserved = [{"path": str(layout.preserved), "sha256": "0" * 64}]
    elif case == "sealed_checksum_mismatch":
        sealed_sha = "1" * 64
    elif case == "reference_check_not_unreferenced":
        candidates = [
            {
                "path": str(layout.stale_file),
                "reason": "referenced",
                "reference_check": "referenced",
                "archive_files": [],
            }
        ]
        expects_validation_error = True
    elif case == "archive_traversal":
        candidates[1]["archive_files"] = ["../../outside.txt"]
    elif case == "archive_symlink":
        (layout.stale_dir / "run" / "link.bin").symlink_to(layout.other)
        candidates[1]["archive_files"] = ["run/link.bin"]
    elif case == "archive_missing":
        candidates[1]["archive_files"] = ["run/missing.bin"]
    elif case == "archive_oversize":
        big = layout.stale_dir / "run" / "big.bin"
        with big.open("wb") as stream:
            stream.truncate(16 * 1024 * 1024 + 1)
        candidates[1]["archive_files"] = ["run/big.bin"]
    elif case == "archive_inside_candidate":
        layout.archive = layout.stale_dir / "archive"
    elif case == "archive_destination_collision":
        other = layout.root / "duplicate-basename" / layout.stale_dir.name
        _write(other / "run" / "meta.json", b"other metadata")
        candidates.append(_candidate(other, "ambiguous archive destination", ["run/meta.json"]))
    elif case == "archive_destination_symlink":
        layout.archive.mkdir()
        (layout.archive / layout.stale_dir.name).symlink_to(tmp_path)
    elif case == "overlapping_candidates":
        candidates.append(_candidate(layout.meta, "overlapping deletion"))
    elif case == "inside_protected_directory":
        preserved = [{"path": str(layout.stale_dir / "run"), "sha256": None}]
        candidates = [_candidate(layout.stale_file, "unreferenced checkpoint"), _candidate(layout.weights, "protected")]
    elif case == "digest_on_directory":
        preserved = [{"path": str(layout.sealed.parent), "sha256": layout.sealed_sha}]
    elif case == "candidate_special_file":
        fifo = layout.root / "named-pipe"
        os.mkfifo(fifo)
        candidates.append(_candidate(fifo, "not an artifact"))

    plan_path = _write_plan(tmp_path, layout, candidates=candidates, preserved=preserved, sealed_sha=sealed_sha)
    log_path = tmp_path / "cleanup-log.json"
    if expects_validation_error:
        with pytest.raises(ValidationError):
            execute_cleanup(plan_path, log_path)
    else:
        with pytest.raises(CleanupError):
            execute_cleanup(plan_path, log_path)

    assert layout.stale_file.exists(), "refusal must happen before any deletion"
    assert layout.stale_dir.exists(), "refusal must happen before any deletion"
    assert layout.other.read_bytes() == b"untouched"
    if log_path.exists():
        assert json.loads(log_path.read_text(encoding="utf-8"))["status"] == "failed"


def test_absent_candidate_does_not_count_as_deleted(tmp_path: Path) -> None:
    """A previously absent artifact needs no archive and does not count as a deletion."""
    layout = _layout(tmp_path)
    candidates = _default_candidates(layout)
    candidates.append(_candidate(layout.root / "already-gone", "expired", ["manifest.json"]))
    log = execute_cleanup(_write_plan(tmp_path, layout, candidates=candidates), tmp_path / "cleanup-log.json")
    assert log["status"] == "completed"
    assert log["deleted_count"] == 2
    assert log["deleted"][-1]["status"] == "already_absent"
    assert log["deleted"][-1]["logical_bytes"] == 0


def test_journal_cannot_overwrite_protected_file(tmp_path: Path) -> None:
    """A misplaced journal must not reserve a missing protected file."""
    layout = _layout(tmp_path)
    layout.preserved.unlink()
    with pytest.raises(CleanupError, match="log collides"):
        execute_cleanup(_write_plan(tmp_path, layout), layout.preserved)
    assert not layout.preserved.exists()
    assert layout.stale_file.exists()


def test_idempotent_completed_rerun_leaves_log_bytes_unchanged(tmp_path: Path) -> None:
    """Repeating a plan must not rewrite its original journal."""
    layout = _layout(tmp_path)
    plan_path = _write_plan(tmp_path, layout)
    log_path = tmp_path / "cleanup-log.json"
    first = execute_cleanup(plan_path, log_path)
    assert first["status"] == "completed"
    log_bytes = log_path.read_bytes()

    second = execute_cleanup(plan_path, log_path)

    assert second["status"] == "idempotent_noop"
    assert log_path.read_bytes() == log_bytes
    assert {**second, "status": "completed"} == first
    assert second["freed_bytes"] == 3300
    assert second["deleted_count"] == 2


def test_incomplete_log_refuses_resume_and_mismatched_plan_errors(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    plan_path = _write_plan(tmp_path, layout)
    log_path = tmp_path / "cleanup-log.json"
    for status in ("started", "failed"):
        log_path.write_text(json.dumps({"status": status, "plan_sha256": sha256_file(plan_path)}), encoding="utf-8")
        with pytest.raises(CleanupError, match="refusing automatic resume"):
            execute_cleanup(plan_path, log_path)
        assert layout.stale_file.exists()
    log_path.write_text(json.dumps({"status": "completed", "plan_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(CleanupError, match="different plan"):
        execute_cleanup(plan_path, log_path)
    assert layout.stale_file.exists()


def test_missing_plan_file_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        execute_cleanup(tmp_path / "missing-plan.json", tmp_path / "cleanup-log.json")


def test_sealed_baseline_postcheck_detects_tamper_after_precheck(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ced.artifact_cleanup as artifact_cleanup

    layout = _layout(tmp_path)
    plan_path = _write_plan(tmp_path, layout)
    log_path = tmp_path / "cleanup-log.json"
    real_sha256_file = artifact_cleanup.sha256_file
    reads: dict[Path, int] = {}

    def tampering_sha256_file(path: Path) -> str:
        digest = real_sha256_file(path)
        reads[path] = reads.get(path, 0) + 1
        if path == layout.sealed and reads[path] == 1:
            layout.sealed.write_bytes(b"tampered-after-precheck")
        return digest

    monkeypatch.setattr(artifact_cleanup, "sha256_file", tampering_sha256_file)
    with pytest.raises(CleanupError, match="post-deletion"):
        execute_cleanup(plan_path, log_path)
    on_disk = json.loads(log_path.read_text(encoding="utf-8"))
    assert on_disk["status"] == "failed"
    assert on_disk["sealed_baseline_intact"] is False
    assert on_disk["error"]
    assert not layout.stale_file.exists(), "deletions already happened before the post-check"


def test_empty_directory_and_duplicate_hardlinks(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    empty_dir = layout.root / "empty-dir"
    empty_dir.mkdir()
    hardlink_source = _write(layout.root / "dup" / "data.bin", b"d" * 500)
    hardlink_copy = layout.root / "dup-copy.bin"
    os.link(hardlink_source, hardlink_copy)
    candidates = [
        _candidate(empty_dir, "empty directory"),
        _candidate(hardlink_source, "hardlink first name"),
        _candidate(hardlink_copy, "hardlink second name"),
    ]
    plan_path = _write_plan(tmp_path, layout, candidates=candidates)

    result = execute_cleanup(plan_path, tmp_path / "cleanup-log.json")

    deleted = result["deleted"]
    assert deleted[0]["logical_bytes"] == 0
    assert deleted[0]["freed_bytes"] == 0
    assert deleted[1]["logical_bytes"] == 500
    assert deleted[1]["freed_bytes"] == 0, "second hardlink name still holds the inode"
    assert deleted[2]["freed_bytes"] == 500
    assert deleted[1]["sha256"] == deleted[2]["sha256"] == hashlib.sha256(b"d" * 500).hexdigest()
    assert result["freed_bytes"] == 500
    assert result["deleted_count"] == 3
    assert not empty_dir.exists()
    assert not hardlink_source.exists()
    assert not hardlink_copy.exists()


def test_archive_refuses_differing_existing_content(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    existing_destination = layout.archive / "stale-run" / "run" / "weights.bin"
    _write(existing_destination, b"different-content")
    plan_path = _write_plan(tmp_path, layout)
    log_path = tmp_path / "cleanup-log.json"

    with pytest.raises(CleanupError, match="differing"):
        execute_cleanup(plan_path, log_path)

    assert layout.stale_dir.exists(), "candidate must not be deleted when archiving fails"
    assert layout.stale_file.exists(), "all archives must be safe before deleting the first candidate"
    assert layout.weights.read_bytes() == b"b" * 2000
    assert existing_destination.read_bytes() == b"different-content"
    assert json.loads(log_path.read_text(encoding="utf-8"))["status"] == "failed"
