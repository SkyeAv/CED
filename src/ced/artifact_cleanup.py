"""US-009 guarded cleanup executor.

Executes an authorized cleanup plan: deletes only exact, plan-listed unreferenced
candidates inside allowed roots, archives requested files first, verifies preserved
and sealed artifacts before and after, and logs every step atomically.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ced.acquisition.base import atomic_write_json, copy_atomic, sha256_file

MAX_ARCHIVE_FILE_BYTES = 16 * 1024 * 1024

_LOG_SCHEMA_VERSION = 1
_PLAN_SCHEMA_VERSION = 1


class CleanupError(ValueError):
    """A plan or filesystem invariant made deletion unsafe; raised before or during guarded deletion."""


class PreservedSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")


class SealedBaselineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str = Field(pattern="^[0-9a-f]{64}$")


class CandidateSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    reason: str = Field(min_length=1)
    reference_check: Literal["unreferenced"]
    archive_files: list[str] = Field(default_factory=list)


class CleanupPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    created_utc: str
    allowed_roots: list[str]
    archive_root: str
    candidates: list[CandidateSpec]
    preserved: list[PreservedSpec]
    sealed_baseline: SealedBaselineSpec


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _absolute_path(raw: str, label: str) -> Path:
    path = Path(raw)
    if not path.is_absolute() or ".." in path.parts:
        raise CleanupError(f"{label} must be an absolute path without traversal: {raw}")
    return path


def _canonical(path: Path, label: str) -> None:
    if path != path.resolve() or path.is_symlink():
        raise CleanupError(f"{label} must not traverse symlinks: {path}")


def _overlap(first: Path, second: Path) -> bool:
    return first.is_relative_to(second) or second.is_relative_to(first)


def _archive_source_size(source: Path) -> int:
    _canonical(source, "archive source")
    try:
        source_stat = source.lstat()
    except FileNotFoundError as error:
        raise CleanupError(f"archive source is missing: {source}") from error
    if not stat.S_ISREG(source_stat.st_mode):
        raise CleanupError(f"archive source must be a regular file: {source}")
    if source_stat.st_size > MAX_ARCHIVE_FILE_BYTES:
        raise CleanupError(f"archive source exceeds {MAX_ARCHIVE_FILE_BYTES} bytes: {source}")
    return source_stat.st_size


def _validate_plan(plan: CleanupPlan, plan_path: Path, log_path: Path) -> list[tuple[Path, Path]]:
    if plan.schema_version != _PLAN_SCHEMA_VERSION:
        raise CleanupError(f"unsupported plan schema_version: {plan.schema_version}")
    if not plan.allowed_roots:
        raise CleanupError("plan must list at least one allowed root")
    roots = [_absolute_path(raw, "allowed root") for raw in plan.allowed_roots]
    for root in roots:
        _canonical(root, "allowed root")
        if not root.is_dir():
            raise CleanupError(f"allowed root is not a directory: {root}")
    archive_root = _absolute_path(plan.archive_root, "archive_root")
    _canonical(archive_root, "archive_root")
    if not any(archive_root.is_relative_to(root) for root in roots):
        raise CleanupError(f"archive_root escapes all allowed roots: {archive_root}")
    protected = {_absolute_path(entry.path, "preserved path") for entry in plan.preserved}
    protected.add(_absolute_path(plan.sealed_baseline.path, "sealed baseline path"))
    protected |= {target.resolve() for target in protected}
    if log_path == plan_path or log_path in protected:
        raise CleanupError(f"log collides with plan or protected path: {log_path}")
    protected.update((plan_path, log_path))
    paths: set[Path] = set()
    archives: list[tuple[Path, Path]] = []
    destinations: set[Path] = set()
    for candidate in plan.candidates:
        path = _absolute_path(candidate.path, "candidate path")
        _canonical(path, "candidate")
        if path in roots or not any(path.is_relative_to(root) for root in roots):
            raise CleanupError(f"candidate must be strictly inside an allowed root: {path}")
        if any(_overlap(path, target) for target in protected | paths) or any(
            root.is_relative_to(path) for root in roots
        ):
            raise CleanupError(f"candidate overlaps a protected path or another candidate: {path}")
        if _overlap(path, archive_root):
            raise CleanupError(f"candidate overlaps archive_root: {path}")
        paths.add(path)
        present = os.path.lexists(path)
        if present and not (path.is_file() or path.is_dir()):
            raise CleanupError(f"candidate is neither a regular file nor a directory: {path}")
        for raw in candidate.archive_files:
            relative = Path(raw)
            if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                raise CleanupError(f"archive file must be a relative path without traversal: {raw!r}")
            source = path / relative
            destination = archive_root / path.name / relative
            _canonical(destination, "archive destination")
            if destination in protected or any(_overlap(destination, other) for other in destinations):
                raise CleanupError(f"archive destination collides with another path: {destination}")
            destinations.add(destination)
            if present:
                _archive_source_size(source)
                archives.append((source, destination))
    return archives


def _verify_protected_before(plan: CleanupPlan) -> None:
    for entry in plan.preserved:
        path = Path(entry.path)
        if not path.exists():
            raise CleanupError(f"preserved path is missing before deletion: {path}")
        if entry.sha256 is not None:
            if not path.is_file():
                raise CleanupError(f"preserved checksum path is not a regular file: {path}")
            if sha256_file(path) != entry.sha256:
                raise CleanupError(f"preserved checksum mismatch before deletion: {path}")
    sealed = Path(plan.sealed_baseline.path)
    if not sealed.is_file():
        raise CleanupError(f"sealed baseline artifact is not a regular file: {sealed}")
    if sha256_file(sealed) != plan.sealed_baseline.sha256:
        raise CleanupError(f"sealed baseline checksum mismatch before deletion: {sealed}")


def _verify_protected_after(plan: CleanupPlan) -> tuple[list[dict[str, object]], bool]:
    preserved_report: list[dict[str, object]] = []
    for entry in plan.preserved:
        path = Path(entry.path)
        exists = path.exists()
        actual = sha256_file(path) if exists and path.is_file() and entry.sha256 is not None else None
        intact = exists and (entry.sha256 is None or actual == entry.sha256)
        preserved_report.append(
            {
                "path": str(path),
                "kind": "directory" if path.is_dir() else "file",
                "exists": exists,
                "expected_sha256": entry.sha256,
                "actual_sha256": actual,
                "intact": intact,
            }
        )
    sealed = Path(plan.sealed_baseline.path)
    sealed_intact = sealed.is_file() and sha256_file(sealed) == plan.sealed_baseline.sha256
    return preserved_report, sealed_intact


def _directory_sizes(root: Path) -> tuple[int, int]:
    logical_bytes = 0
    freed_bytes = 0
    links: dict[tuple[int, int], int] = {}
    device = root.stat().st_dev
    for path in root.rglob("*", recurse_symlinks=False):
        entry_stat = path.lstat()
        if entry_stat.st_dev != device or (stat.S_ISDIR(entry_stat.st_mode) and path.is_mount()):
            raise CleanupError(f"candidate contains a mount point: {path}")
        if stat.S_ISREG(entry_stat.st_mode):
            size = entry_stat.st_size
            logical_bytes += size
            if entry_stat.st_nlink == 1:
                freed_bytes += size
            else:
                inode = (entry_stat.st_dev, entry_stat.st_ino)
                links[inode] = links.get(inode, 0) + 1
                if links[inode] == entry_stat.st_nlink:
                    freed_bytes += size
    return logical_bytes, freed_bytes


def _delete_candidate(candidate: CandidateSpec) -> tuple[dict[str, object], int]:
    path = Path(candidate.path)
    _canonical(path, "candidate")
    if path.is_mount():
        raise CleanupError(f"candidate is a mount point: {path}")
    base = {
        "path": str(path),
        "reason": candidate.reason,
        "reference_check": candidate.reference_check,
        "sha256": None,
    }
    if not os.path.lexists(path):
        return (
            {
                **base,
                "status": "already_absent",
                "logical_bytes": 0,
                "freed_bytes": 0,
                "deleted_utc": _utc_now(),
            },
            0,
        )
    path_stat = path.lstat()
    if stat.S_ISREG(path_stat.st_mode):
        digest = sha256_file(path)
        path.unlink()
        freed = path_stat.st_size if path_stat.st_nlink == 1 else 0
        return (
            {
                **base,
                "status": "deleted",
                "logical_bytes": path_stat.st_size,
                "freed_bytes": freed,
                "sha256": digest,
                "deleted_utc": _utc_now(),
            },
            freed,
        )
    if stat.S_ISDIR(path_stat.st_mode):
        logical_bytes, freed = _directory_sizes(path)
        shutil.rmtree(path)
        return (
            {
                **base,
                "status": "deleted",
                "logical_bytes": logical_bytes,
                "freed_bytes": freed,
                "deleted_utc": _utc_now(),
            },
            freed,
        )
    raise CleanupError(f"candidate is neither a regular file nor a directory: {path}")


def _archive_file(source: Path, destination: Path) -> dict[str, object]:
    size = _archive_source_size(source)
    digest = sha256_file(source)
    _canonical(destination, "archive destination")
    if os.path.lexists(destination):
        if not destination.is_file() or sha256_file(destination) != digest:
            raise CleanupError(f"refusing to overwrite differing existing archive content: {destination}")
        status = "identical"
    else:
        copy_atomic(source, destination)
        if sha256_file(destination) != digest:
            raise CleanupError(f"archive checksum mismatch: {destination}")
        status = "copied"
    return {"source": str(source), "destination": str(destination), "bytes": size, "sha256": digest, "status": status}


def _read_existing_log(log_path: Path, plan_sha256: str) -> dict[str, object] | None:
    if not log_path.exists():
        return None
    try:
        existing = json.loads(log_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CleanupError(f"cleanup log at {log_path} is unreadable: {error}") from error
    if not isinstance(existing, dict) or "status" not in existing:
        raise CleanupError(f"cleanup log at {log_path} has no status field")
    status = existing["status"]
    if status == "completed":
        if existing.get("plan_sha256") != plan_sha256:
            raise CleanupError(
                f"completed cleanup log at {log_path} belongs to a different plan (plan_sha256 mismatch)"
            )
        noop = dict(existing)
        noop["status"] = "idempotent_noop"
        return noop
    raise CleanupError(
        f"cleanup log at {log_path} has status {status!r}; refusing automatic resume; "
        "inspect the log and remove it explicitly before rerunning"
    )


def execute_cleanup(plan_path: Path, log_path: Path) -> dict:
    """Execute a validated cleanup plan with guarded deletion and atomic logging."""
    plan_path, log_path = plan_path.absolute(), log_path.absolute()
    _canonical(plan_path, "plan path")
    _canonical(log_path, "log path")
    plan_bytes = plan_path.read_bytes()
    plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    noop = _read_existing_log(log_path, plan_sha256)
    if noop is not None:
        return noop
    plan = CleanupPlan.model_validate_json(plan_bytes)
    archives = _validate_plan(plan, plan_path, log_path)
    started_utc = _utc_now()
    deleted: list[dict[str, object]] = []
    archived: list[dict[str, object]] = []
    log: dict[str, object] = {
        "schema_version": _LOG_SCHEMA_VERSION,
        "status": "started",
        "plan_path": str(plan_path),
        "plan_sha256": plan_sha256,
        "started_utc": started_utc,
        "updated_utc": started_utc,
        "pending_path": None,
        "deleted": deleted,
        "archived": archived,
        "freed_bytes": 0,
        "deleted_count": 0,
        "preserved": [],
        "sealed_baseline_intact": False,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation fails closed if another executor has reserved this journal.
    with log_path.open("x", encoding="utf-8") as stream:
        json.dump(log, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        _verify_protected_before(plan)
        for source, destination in archives:
            archived.append(_archive_file(source, destination))
        atomic_write_json(log_path, log)
        freed_total = 0
        deleted_count = 0
        for candidate in plan.candidates:
            log["pending_path"] = candidate.path
            log["updated_utc"] = _utc_now()
            atomic_write_json(log_path, log)
            entry, freed = _delete_candidate(candidate)
            deleted.append(entry)
            log["pending_path"] = None
            freed_total += freed
            if entry["status"] == "deleted":
                deleted_count += 1
            log["freed_bytes"] = freed_total
            log["deleted_count"] = deleted_count
            log["updated_utc"] = _utc_now()
            atomic_write_json(log_path, log)
        preserved_report, sealed_intact = _verify_protected_after(plan)
        log["preserved"] = preserved_report
        log["sealed_baseline_intact"] = sealed_intact
        if not sealed_intact or any(not entry["intact"] for entry in preserved_report):
            raise CleanupError("post-deletion integrity check failed: preserved or sealed artifact changed")
        log["status"] = "completed"
        log["completed_utc"] = _utc_now()
        log["updated_utc"] = log["completed_utc"]
        atomic_write_json(log_path, log)
        return dict(log)
    except BaseException as error:
        log["status"] = "failed"
        log["error"] = f"{type(error).__name__}: {error}"
        log["updated_utc"] = _utc_now()
        with contextlib.suppress(OSError):
            atomic_write_json(log_path, log)
        raise
