#!/usr/bin/env python3
"""Run the deliverable-A/B seed sweep across the local GPUs, one independent run per GPU.

Each (view, seed) pair is a separate single-GPU training run. They are independent by design:
data-parallel training over several GPUs is not implemented, because nothing all-reduces gradients
between ranks, so every rank would train its own model while rank 0 saved one of them and reported
success. See ``docs/local-multi-gpu-plan.md`` items 1 and 2. Running one job per GPU gets the same
aggregate throughput without that hazard, and each run stays directly comparable to a
single-process run at the same learning rate.

Jobs are pulled from one shared queue, longest first, so no GPU idles while work remains and the
makespan stays near total_work / gpus. A job that dies is retried in place: ``train_local`` resumes
from the periodic checkpoint in its run directory, so a crash costs at most ``--checkpoint-every``
batches rather than the tens of hours a full epoch takes.

Usage (on wenceslaus, inside the GPU venv):

    python scripts/run_seed_sweep.py \\
        --full-dataset <full-dataset-id> --treatment-free-dataset <tf-dataset-id> \\
        --gpus 0,1,2,3

State lives under ``--out`` (default ``.ced/seed-sweep``): one log per attempt, an exit code, a
``.done`` marker for finished jobs, and ``run_root.txt`` recording the run directory so a retry
resumes the same run instead of starting a new one.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

# A full-view epoch costs roughly 2.5x a treatment-free epoch (66,346 train batches versus 25,886),
# so full-view jobs are queued first. Longest-first is what keeps the makespan near optimal.
RELATIVE_COST = {"full": 2.5, "treatment_free": 1.0}


@dataclass(frozen=True)
class Job:
    """One (view, seed) training run."""

    view: str
    seed: int
    dataset: str

    @property
    def slug(self) -> str:
        return f"{self.view}-seed{self.seed}"

    @property
    def cost(self) -> float:
        return RELATIVE_COST[self.view]


def _now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def _preflight_dense_features(jobs: list[Job], datasets_root: Path) -> None:
    """Refuse to launch unless every dataset carries dense text from one shared encoder.

    ``build_model`` treats absent ``features.dense`` as "no text features" and silently falls back
    to random projections rather than raising. A view whose text encoding never ran would therefore
    train to completion and report healthy metrics while using a different feature space from its
    counterpart, which quietly invalidates the full-versus-treatment-free comparison the sweep
    exists to make. The first sweep on the v8 datasets had exactly this hole: the treatment-free
    dataset had no dense features and nothing checked before launch.

    The shared-encoder requirement matters for the same reason. Two views encoded by different
    encoder keys live in different embedding spaces, so their scores are not comparable even though
    both runs would look individually valid.

    Mirrors the precondition ``.ced/production/run-train.sh`` already enforces on the Modal path.
    """
    keys: dict[str, str] = {}
    for dataset in sorted({job.dataset for job in jobs}):
        manifest_path = datasets_root / dataset / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"dataset manifest is missing, run ced prepare first: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        dense = (manifest.get("features") or {}).get("dense")
        if not dense:
            raise SystemExit(
                f"dataset {dataset} has no encoded dense text features; "
                f"run ced encode-text {dataset} --provider modal_ensemble --no-upload first"
            )
        keys[dataset] = str(dense.get("encoder_key"))
    if len(set(keys.values())) != 1:
        raise SystemExit(f"views were encoded with different encoders, so they are not comparable: {keys}")
    encoder_key = next(iter(keys.values()))
    print(f"[{_now()}] dense text preflight ok: {len(keys)} dataset(s), encoder_key {encoder_key}", flush=True)


def _build_jobs(full_dataset: str, treatment_free_dataset: str | None, seeds: list[int]) -> list[Job]:
    """One job per (view, seed), ordered longest first.

    The analysis pipeline requires every seed of a role to share one immutable prepared dataset and
    to reference distinct checkpoints, so the dataset is fixed per view and only the seed varies.
    """
    jobs: list[Job] = []
    for seed in seeds:
        jobs.append(Job("full", seed, full_dataset))
        if treatment_free_dataset:
            jobs.append(Job("treatment_free", seed, treatment_free_dataset))
    jobs.sort(key=lambda job: (-job.cost, job.seed))
    return jobs


def _run_one(job: Job, gpu: int, state_dir: Path, arguments: argparse.Namespace) -> bool:
    """Run one job to completion on one GPU, retrying from its checkpoint on failure."""
    slug = job.slug
    job_dir = state_dir / slug
    job_dir.mkdir(parents=True, exist_ok=True)
    done_marker = job_dir / ".done"
    if done_marker.is_file():
        print(f"[{_now()}] gpu{gpu} skip {slug} (already complete)", flush=True)
        return True

    # Reuse the run directory from a previous attempt so training resumes rather than restarts.
    run_root_file = job_dir / "run_root.txt"
    run_root = run_root_file.read_text().strip() if run_root_file.is_file() else str(job_dir / "run")

    attempt = len(list(job_dir.glob("attempt-*.log"))) + 1
    while attempt <= arguments.retries:
        log_path = job_dir / f"attempt-{attempt:03d}.log"
        environment = dict(os.environ)
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        # One job per GPU, so each gets the full thread budget that measured optimal for a single
        # process. Going past this regresses badly: the remaining cost is latency-bound Python.
        environment.setdefault("OMP_NUM_THREADS", str(arguments.threads))
        command = [
            sys.executable,
            "-m",
            "ced.local_training",
            job.dataset,
            "--epochs",
            str(arguments.epochs),
            "--seed",
            str(job.seed),
            "--text-store",
            arguments.text_store,
            "--auxiliary-weight",
            str(arguments.auxiliary_weight),
            "--attribute-weight",
            str(arguments.attribute_weight),
            "--checkpoint-every",
            str(arguments.checkpoint_every),
            "--threads",
            str(arguments.threads),
            "--run-root",
            run_root,
        ]
        print(f"[{_now()}] gpu{gpu} start {slug} attempt {attempt}: {' '.join(command)}", flush=True)
        started = time.perf_counter()
        with log_path.open("wb") as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        (job_dir / f"attempt-{attempt:03d}.exit").write_text(f"{code}\n", encoding="utf-8")
        run_root_file.write_text(f"{run_root}\n", encoding="utf-8")
        elapsed = time.perf_counter() - started
        if code == 0:
            done_marker.write_text(f"{_now()} elapsed_s={elapsed:.0f}\n", encoding="utf-8")
            print(f"[{_now()}] gpu{gpu} DONE {slug} in {elapsed / 3600:.2f}h", flush=True)
            return True
        print(
            f"[{_now()}] gpu{gpu} FAILED {slug} attempt {attempt} exit={code} after {elapsed / 60:.1f}min; "
            f"see {log_path}",
            flush=True,
        )
        attempt += 1
    return False


def _worker(
    gpu: int,
    pending: queue.Queue[Job],
    state_dir: Path,
    arguments: argparse.Namespace,
    failures: list[str],
    lock: threading.Lock,
) -> None:
    while True:
        try:
            job = pending.get_nowait()
        except queue.Empty:
            return
        slug = job.slug
        try:
            if not _run_one(job, gpu, state_dir, arguments):
                with lock:
                    failures.append(slug)
        except Exception as error:  # keep the other GPUs working if one job raises
            print(f"[{_now()}] gpu{gpu} ERROR {slug}: {type(error).__name__}: {error}", flush=True)
            with lock:
                failures.append(slug)
        finally:
            pending.task_done()


def main() -> int:
    parser = argparse.ArgumentParser(prog="run_seed_sweep.py", description=__doc__)
    parser.add_argument("--full-dataset", required=True, help="prepared dataset id for the full view")
    parser.add_argument(
        "--treatment-free-dataset", default=None, help="prepared dataset id for the treatment-free view"
    )
    parser.add_argument(
        "--seeds",
        default="20261110,20261111,20261112,20261113,20261114",
        help="comma-separated predeclared model seeds; deliverable A requires at least five",
    )
    parser.add_argument("--gpus", default="0,1,2,3", help="comma-separated CUDA device indices")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--text-store", default="device_fp16", choices=("host_fp32", "host_fp16", "device_fp16"))
    parser.add_argument(
        "--auxiliary-weight",
        type=float,
        default=0.0,
        help="0 disables the auxiliary attribute head; it does not fit beside a device-resident text store",
    )
    parser.add_argument("--attribute-weight", type=float, default=0.1)
    parser.add_argument("--checkpoint-every", type=int, default=500, help="batches between resumable checkpoints")
    parser.add_argument("--threads", type=int, default=16, help="intra-op threads per job")
    parser.add_argument("--retries", type=int, default=3, help="attempts per job; each resumes from its checkpoint")
    parser.add_argument("--out", default=None, help="state directory (default .ced/seed-sweep)")
    parser.add_argument("--dry-run", action="store_true", help="print the schedule and exit")
    arguments = parser.parse_args()

    seeds = [int(value) for value in arguments.seeds.split(",") if value.strip()]
    gpus = [int(value) for value in arguments.gpus.split(",") if value.strip()]
    if len(seeds) < 5:
        parser.error("deliverable A requires at least five predeclared model seeds")
    if len(set(seeds)) != len(seeds):
        parser.error("seeds must be distinct: the analysis pipeline rejects duplicate checkpoints per role")

    state_dir = Path(arguments.out) if arguments.out else Path(".ced") / "seed-sweep"
    state_dir.mkdir(parents=True, exist_ok=True)
    jobs = _build_jobs(arguments.full_dataset, arguments.treatment_free_dataset, seeds)
    _preflight_dense_features(jobs, Path(".ced") / "datasets")

    total_cost = sum(job.cost for job in jobs)
    print(f"[{_now()}] {len(jobs)} jobs over {len(gpus)} GPUs; state in {state_dir}", flush=True)
    for position, job in enumerate(jobs, start=1):
        print(f"  {position:2d}. {job.slug}  {job.dataset}", flush=True)
    print(
        f"[{_now()}] relative work units: {total_cost:.1f} total, {total_cost / len(gpus):.2f} per GPU "
        f"(ideal makespan if perfectly packed)",
        flush=True,
    )
    if arguments.dry_run:
        return 0

    pending: queue.Queue[Job] = queue.Queue()
    for job in jobs:
        pending.put(job)
    failures: list[str] = []
    lock = threading.Lock()
    workers = [
        threading.Thread(target=_worker, args=(gpu, pending, state_dir, arguments, failures, lock), daemon=True)
        for gpu in gpus
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    if failures:
        print(f"[{_now()}] FAILED jobs: {sorted(failures)}", flush=True)
        return 1
    print(f"[{_now()}] all {len(jobs)} jobs complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
