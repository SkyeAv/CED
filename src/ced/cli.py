from __future__ import annotations

import logging
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Annotated, Any, Literal

import cyclopts
from cyclopts import Parameter

from ced.config import is_remote_worker, load_runtime

app = cyclopts.App(name="ced", help="Build biomedical KGs and train relational graph autoencoders on wenceslaus/Modal.")
sources_app = cyclopts.App(name="sources", help="Inspect declarative dataset sources.")
config_app = cyclopts.App(name="config", help="Validate runtime and source configuration.")
analyze_app = cyclopts.App(name="analyze", help="Build and audit deliverable A/B analysis artifacts.")
app.command(sources_app, name="sources")
app.command(config_app, name="config")
app.command(analyze_app, name="analyze")


def _remote_or_run(arguments: list[str], action: Callable[[], Any]) -> Any:
    if is_remote_worker():
        return action()
    _remote_or_run_executor(arguments)
    return None


def _remote_or_run_executor(arguments: list[str]) -> None:
    from ced.remote import RemoteExecutor

    RemoteExecutor(load_runtime()).run(arguments)


def _many(flag: str, values: list[str] | None) -> list[str]:
    return [item for value in values or [] for item in (flag, value)]


@app.command
def sync(install: bool = True) -> None:
    """Synchronize source files and optionally install the remote environment."""
    if is_remote_worker():
        raise RuntimeError("ced sync is a local orchestration command")
    from ced.remote import sync as sync_remote

    sync_remote(load_runtime(), install=install)


@app.command
def check() -> None:
    """Run every test and quality check on wenceslaus."""

    def action() -> None:
        from ced.remote import run_quality_gate

        run_quality_gate(load_runtime())

    _remote_or_run(["check"], action)


@config_app.command(name="validate")
def config_validate() -> None:
    """Validate runtime and every enabled source on wenceslaus."""

    def action() -> None:
        from ced.config.sources import load_sources
        from ced.preflight import require_cpu_worker

        runtime = load_runtime()
        require_cpu_worker(runtime)
        sources = load_sources(runtime.source_directory)
        print(f"validated runtime and {len(sources)} source configs")

    _remote_or_run(["config", "validate"], action)


@sources_app.command(name="list")
def sources_list() -> None:
    """List configured sources without fetching artifacts."""
    from ced.config.sources import load_sources

    for source in load_sources(load_runtime().source_directory).values():
        groups = ",".join(source.groups) or "-"
        print(
            f"{source.name}\t{source.adapter}\t{source.acquisition.backend}\t{groups}"
            f"\t{'enabled' if source.enabled else 'disabled'}"
        )


@app.command
def fetch(
    source: list[str] | None = None,
    group: list[str] | None = None,
    all_enabled: bool = False,
    yes: bool = False,
) -> None:
    """Fetch only explicitly selected, pinned artifacts on wenceslaus."""
    arguments = [
        "fetch",
        *_many("--source", source),
        *_many("--group", group),
        *(["--all-enabled"] if all_enabled else []),
        *(["--yes"] if yes else []),
    ]

    def action() -> None:
        from ced.acquisition.pipeline import fetch_sources

        fetch_sources(load_runtime(), source or [], groups=group, all_enabled=all_enabled, assume_yes=yes)

    _remote_or_run(arguments, action)


@app.command
def build(
    source: list[str] | None = None,
    group: list[str] | None = None,
    fullmap_path: Path | None = None,
    upload: bool = True,
) -> None:
    """Build and merge selected source graphs without implicit downloads."""
    arguments = [
        "build",
        *_many("--source", source),
        *_many("--group", group),
        *_many("--fullmap-path", [str(fullmap_path)] if fullmap_path else []),
        *(["--no-upload"] if not upload else []),
    ]

    def action() -> None:
        from ced.kg.pipeline import build_graph
        from ced.publication import publish_snapshot

        runtime = load_runtime()
        snapshot = build_graph(runtime, source or [], groups=group, fullmap_path=fullmap_path)
        if upload:
            publish_snapshot(runtime, snapshot)

    _remote_or_run(arguments, action)


@app.command
def prepare(snapshot: str, upload: bool = True, treatment_free: bool = False) -> None:
    """Prepare full or treatment-free split and tensor shards on wenceslaus."""
    arguments = [
        "prepare",
        snapshot,
        *(["--no-upload"] if not upload else []),
        *(["--treatment-free"] if treatment_free else []),
    ]

    def action() -> None:
        from ced.publication import publish_dataset

        runtime = load_runtime()
        dataset = import_module("ced.model.prepare").prepare_dataset(runtime, snapshot, treatment_free=treatment_free)
        if upload:
            publish_dataset(runtime, dataset)

    _remote_or_run(arguments, action)


@app.command
def encode_text(
    dataset: str,
    provider: str | None = None,
    model: str | None = None,
    revision: str | None = None,
    dimension: int | None = None,
    gpu: str | None = None,
    yes: bool = False,
    upload: bool = True,
    cache_only: bool = False,
) -> None:
    """Encode node names, qualifiers, and long attributes with the configured backend."""
    arguments = [
        "encode-text",
        dataset,
        *(["--provider", provider] if provider else []),
        *(["--model", model] if model else []),
        *(["--revision", revision] if revision else []),
        *(["--dimension", str(dimension)] if dimension else []),
        *(["--gpu", gpu] if gpu else []),
        *(["--yes"] if yes else []),
        *(["--no-upload"] if not upload else []),
        *(["--cache-only"] if cache_only else []),
    ]

    def action() -> None:
        from ced.config.models import TextEncodingSettings

        runtime = load_runtime()
        updates: dict[str, Any] = {
            name: value
            for name, value in (
                ("provider", provider),
                ("model", model),
                ("revision", revision),
                ("dimension", dimension),
            )
            if value is not None
        }
        if model is not None and model != runtime.text_encoding.model and revision is None:
            updates["revision"] = None
        document: dict[str, Any] = runtime.text_encoding.model_dump() | updates
        if gpu:
            document["ensemble"] = document["ensemble"] | {"gpu": gpu}
        if document["provider"] == "modal_ensemble" and (model is not None or dimension is not None):
            raise ValueError(
                "modal_ensemble dimensions and model revisions are configured under text_encoding.ensemble"
            )
        if updates or gpu:
            runtime.text_encoding = TextEncodingSettings.model_validate(document)
        import_module("ced.model.encoding").encode_dataset_text(runtime, dataset, assume_yes=yes, cache_only=cache_only)
        if upload:
            from ced.publication import publish_dataset

            publish_dataset(runtime, runtime.artifact_path("datasets", dataset))

    _remote_or_run(arguments, action)


@app.command
def encode_publications(dataset: str, download: bool = False, yes: bool = False) -> None:
    """Attach pinned precomputed publication embeddings and evidence strength on wenceslaus."""
    arguments = ["encode-publications", dataset, *(["--download"] if download else []), *(["--yes"] if yes else [])]

    def action() -> None:
        import_module("ced.model.publications").encode_dataset_publications(
            load_runtime(), dataset, download=download, assume_yes=yes
        )

    _remote_or_run(arguments, action)


@app.command
def encode_attributes(
    dataset: str,
    provider: str | None = None,
    model: str | None = None,
    dimension: int | None = None,
    yes: bool = False,
) -> None:
    """Encode statement attributes (category texts and numerics) as per-edge model inputs."""
    arguments = [
        "encode-attributes",
        dataset,
        *(["--provider", provider] if provider else []),
        *(["--model", model] if model else []),
        *(["--dimension", str(dimension)] if dimension else []),
        *(["--yes"] if yes else []),
    ]

    def action() -> None:
        from ced.config.models import TextEncodingSettings

        runtime = load_runtime()
        updates: dict[str, object] = {
            name: value
            for name, value in (("provider", provider), ("model", model), ("dimension", dimension))
            if value is not None
        }
        if updates:
            runtime.text_encoding = TextEncodingSettings.model_validate(runtime.text_encoding.model_dump() | updates)
        import_module("ced.model.statement_encoding").encode_statement_attributes(runtime, dataset, assume_yes=yes)

    _remote_or_run(arguments, action)


@app.command
def spend() -> None:
    """Summarize paid Modal GPU time from the append-only spend ledger."""

    def action() -> None:
        import json

        from ced.modal_plan import read_spend_records, spend_ledger_path, summarize_spend

        runtime = load_runtime()
        summary = summarize_spend(read_spend_records(runtime)) | {"ledger": str(spend_ledger_path(runtime))}
        print(json.dumps(summary, indent=2, sort_keys=True))

    _remote_or_run(["spend"], action)


@app.command
def publish(snapshot: str | None = None, dataset: str | None = None, analysis: str | None = None) -> None:
    """Retry publication of a completed graph snapshot or encoded dataset."""
    arguments = [
        "publish",
        *_many("--snapshot", [snapshot] if snapshot else []),
        *_many("--dataset", [dataset] if dataset else []),
        *_many("--analysis", [analysis] if analysis else []),
    ]

    def action() -> None:
        if not snapshot and not dataset and not analysis:
            raise ValueError("select a snapshot, dataset, or analysis to publish")
        from ced.publication import publish_analysis, publish_dataset, publish_snapshot

        runtime = load_runtime()
        if snapshot:
            publish_snapshot(runtime, runtime.artifact_path("snapshots", snapshot))
        if dataset:
            publish_dataset(runtime, runtime.artifact_path("datasets", dataset))
        if analysis:
            publish_analysis(runtime, runtime.artifact_path("reports", analysis))

    _remote_or_run(arguments, action)


@analyze_app.default
def analyze(
    runs: list[str],
    treatment_free_runs: Annotated[list[str] | None, Parameter(alias="--treatment-free-run")] = None,
    analysis_id: str | None = None,
    yes: bool = False,
) -> None:
    """Build reusable deliverable A/B artifacts with configured local or Modal inference.

    The singular `--treatment-free-run` alias is what local orchestration delegates and
    what the documentation shows; without it cyclopts only accepts the plural name and
    the remote worker rejects the delegated command line.
    """
    treatment_free_runs = treatment_free_runs or []
    arguments = [
        "analyze",
        *runs,
        *_many("--treatment-free-run", treatment_free_runs),
        *(["--analysis-id", analysis_id] if analysis_id else []),
        *(["--yes"] if yes else []),
    ]

    def action() -> None:
        root = import_module("ced.analysis.pipeline").analyze(
            load_runtime(),
            runs,
            treatment_free_runs=treatment_free_runs,
            analysis_id=analysis_id,
            assume_yes=yes,
        )
        print(f"Analysis: {root}")
        print(f"Local inference stats: {root / 'evaluation/inference-stats.parquet'}")

    _remote_or_run(arguments, action)


@analyze_app.command(name="validate")
def analyze_validate(analysis_id: str) -> None:
    """Audit a completed analysis tree: table schemas, artifact checksums, manifest shape."""

    def action() -> None:
        import json

        from ced.analysis.io import validate_analysis

        runtime = load_runtime()
        root = runtime.artifact_path("reports", analysis_id)
        manifest = validate_analysis(root)
        summary = {
            "status": "passed",
            "analysis_id": manifest.analysis_id,
            "created_utc": manifest.created_utc,
            "scope": manifest.scope,
            "runs": manifest.runs,
            "artifact_count": len(manifest.artifacts),
            "root": str(root),
        }
        print(json.dumps(summary, indent=2, sort_keys=True))

    _remote_or_run(["analyze", "validate", analysis_id], action)


@app.command
def figures(analysis_id: str) -> None:
    """Regenerate publication figures from stored parquet without model inference."""

    def action() -> None:
        root = import_module("ced.analysis.pipeline").regenerate_figures(load_runtime(), analysis_id)
        print(f"Figures: {root / 'paper/figures'}")

    _remote_or_run(["figures", analysis_id], action)


@app.command
def train(dataset: str, epochs: int = 1, seed: int = 20261110, resume: str | None = None, yes: bool = False) -> None:
    """Run approved GPU training on Modal from prepared wenceslaus shards."""
    arguments = [
        "train",
        dataset,
        "--epochs",
        str(epochs),
        "--seed",
        str(seed),
        *(["--resume", resume] if resume else []),
        *(["--yes"] if yes else []),
    ]

    def action() -> None:
        import_module("ced.modal_app").train_remote(
            load_runtime(), dataset, assume_yes=yes, epochs=epochs, seed=seed, resume=resume
        )

    _remote_or_run(arguments, action)


@app.command
def evaluate(
    run: str,
    split: str = "test",
    ranking: Literal["exact", "sampled"] = "exact",
    seed: int = 20261110,
    yes: bool = False,
) -> None:
    """Evaluate a recovered run with CPU preparation and GPU inference."""
    arguments = [
        "evaluate",
        run,
        "--split",
        split,
        "--ranking",
        ranking,
        "--seed",
        str(seed),
        *(["--yes"] if yes else []),
    ]

    def action() -> None:
        import_module("ced.modal_app").evaluate_remote(
            load_runtime(), run, assume_yes=yes, split=split, seed=seed, ranking=ranking
        )

    _remote_or_run(arguments, action)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app()
