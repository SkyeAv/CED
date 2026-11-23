from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import pytest

from ced import cli
from ced.config.models import RuntimeConfig
from ced.preflight import require_cpu_worker, require_disk, require_fullmap, require_program
from ced.remote import RemoteExecutor, sync


def runtime(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(remote_project=tmp_path, disk_reserve_gb=0)


def test_remote_executor_builds_ssh_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every `ced` subcommand must reach wenceslaus through one ssh invocation whose
    environment pins the uv cache and worker variables; a drifting command line would
    silently run orchestration on the laptop instead of the CPU worker."""
    calls: list[list[str]] = []

    def record(command: list[str], check: bool = True, env: dict[str, str] | None = None) -> Any:
        calls.append(command)

    monkeypatch.setattr("ced.remote.subprocess.run", record)
    RemoteExecutor(runtime(tmp_path)).run(["check"])
    assert len(calls) == 1
    argv = calls[0]
    assert argv[0] == "ssh"
    assert argv[1] == "wenceslaus"
    assert f"cd {tmp_path}" in argv[2]
    assert "exec uv run --no-sync ced check" in argv[2]


def test_sync_rsyncs_with_excludes_and_optionally_installs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The mirror must exclude credentials, caches and the managed `.ced` artifact root,
    and `--frozen` keeps the remote environment pinned to the committed lockfile."""
    calls: list[list[str]] = []

    def record(command: list[str], check: bool = True, env: dict[str, str] | None = None) -> Any:
        calls.append(command)

    monkeypatch.setattr("ced.remote.subprocess.run", record)
    sync(runtime(tmp_path), install=False)
    assert calls[0][0] == "ssh"
    transfers = [command for command in calls if command[0] == "rsync"]
    assert len(transfers) == 1
    for name in (".git", ".venv", ".ced", ".env", ".tablassert"):
        assert f"--exclude={name}" in transfers[0]
    sync(runtime(tmp_path), install=True)
    installs = [command for command in calls if command[0] == "ssh" and "uv sync" in command[2]]
    assert len(installs) == 1
    assert "uv sync --frozen --group dev --all-extras --no-extra local-gpu" in installs[0][2]


def test_sync_refuses_to_run_as_remote_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A remote worker already sits on the mirror; syncing there would recurse."""
    monkeypatch.setattr(cli, "is_remote_worker", lambda: True)
    with pytest.raises(RuntimeError, match="local orchestration command"):
        cli.sync(install=True)


def test_delegated_analyze_argv_round_trips_through_the_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    """The argv local orchestration delegates must be parseable by the same CLI.

    Why: cyclopts derives `--treatment-free-runs` from the parameter name while
    orchestration and the docs emit the singular `--treatment-free-run`, so the worker
    rejected the delegated command line. Reparsing the emitted argv pins that contract,
    and `analyze validate` must not be swallowed as a positional run id.
    """
    recorded: list[list[str]] = []
    monkeypatch.setattr("ced.remote.RemoteExecutor.run", lambda self, arguments: recorded.append(list(arguments)))
    monkeypatch.setattr(cli, "is_remote_worker", lambda: False)

    cli.analyze(["run-8", "run-9"], treatment_free_runs=["free-8"], analysis_id="ab-test", yes=True)
    # `result_action="return_value"` keeps cyclopts from turning a None return into SystemExit.
    cli.app(recorded[0], exit_on_error=False, result_action="return_value")
    cli.app(["analyze", "validate", "ab-test"], exit_on_error=False, result_action="return_value")

    delegated = ["analyze", "run-8", "run-9", "--treatment-free-run", "free-8", "--analysis-id", "ab-test", "--yes"]
    assert recorded == [delegated, delegated, ["analyze", "validate", "ab-test"]]


def test_spend_summary_delegates_to_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ledger lives in the remote artifact root, so the summary must be read there."""
    recorded: list[list[str]] = []
    monkeypatch.setattr("ced.remote.RemoteExecutor.run", lambda self, arguments: recorded.append(list(arguments)))
    monkeypatch.setattr(cli, "is_remote_worker", lambda: False)

    cli.spend()

    assert recorded == [["spend"]]


def test_encode_attributes_forwards_paid_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Attribute encoding can start a paid Modal job, so `--yes` must reach the worker argv."""
    recorded: list[list[str]] = []
    monkeypatch.setattr("ced.remote.RemoteExecutor.run", lambda self, arguments: recorded.append(list(arguments)))
    monkeypatch.setattr(cli, "is_remote_worker", lambda: False)

    cli.encode_attributes("dataset-1", yes=True)

    assert recorded == [["encode-attributes", "dataset-1", "--yes"]]


def test_cli_subcommands_delegate_exact_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI is a thin argument packer; pinning each argv keeps local and remote
    invocations from drifting apart when a flag is renamed."""
    recorded: list[list[str]] = []
    monkeypatch.setattr("ced.remote.RemoteExecutor.run", lambda self, arguments: recorded.append(list(arguments)))
    monkeypatch.setattr(cli, "is_remote_worker", lambda: False)

    cli.build(source=["chembl"], group=["translator"], fullmap_path=Path("/maps/fullmap"))
    cli.fetch(source=["chembl"], group=["translator"], all_enabled=True, yes=True)
    cli.prepare("snapshot-1")
    cli.encode_text("dataset-1", provider="random", dimension=8)
    cli.encode_attributes("dataset-1", provider="random", dimension=8)
    cli.encode_publications("dataset-1", download=True, yes=True)
    cli.train("dataset-1", epochs=2, seed=7, resume="run-9", yes=True)
    cli.evaluate("run-9", split="validation", ranking="sampled", seed=7, yes=True)
    cli.analyze(["run-8", "run-9"], treatment_free_runs=["free-8"], analysis_id="ab-test", yes=True)
    cli.figures("ab-test")
    cli.config_validate()
    cli.check()

    assert recorded == [
        ["build", "--source", "chembl", "--group", "translator", "--fullmap-path", "/maps/fullmap"],
        ["fetch", "--source", "chembl", "--group", "translator", "--all-enabled", "--yes"],
        ["prepare", "snapshot-1"],
        ["encode-text", "dataset-1", "--provider", "random", "--dimension", "8"],
        ["encode-attributes", "dataset-1", "--provider", "random", "--dimension", "8"],
        ["encode-publications", "dataset-1", "--download", "--yes"],
        ["train", "dataset-1", "--epochs", "2", "--seed", "7", "--resume", "run-9", "--yes"],
        ["evaluate", "run-9", "--split", "validation", "--ranking", "sampled", "--seed", "7", "--yes"],
        [
            "analyze",
            "run-8",
            "run-9",
            "--treatment-free-run",
            "free-8",
            "--analysis-id",
            "ab-test",
            "--yes",
        ],
        ["figures", "ab-test"],
        ["config", "validate"],
        ["check"],
    ]


def test_upload_flags_and_retry_delegate_exact_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[list[str]] = []
    monkeypatch.setattr("ced.remote.RemoteExecutor.run", lambda self, arguments: recorded.append(list(arguments)))
    monkeypatch.setattr(cli, "is_remote_worker", lambda: False)

    cli.build(upload=False)
    cli.prepare("snapshot-1", upload=False)
    cli.encode_text("dataset-1", upload=False)
    cli.prepare("snapshot-2", upload=False, treatment_free=True)
    cli.publish(snapshot="snapshot-1", dataset="dataset-1", analysis="ab-test")

    assert recorded == [
        ["build", "--no-upload"],
        ["prepare", "snapshot-1", "--no-upload"],
        ["encode-text", "dataset-1", "--no-upload"],
        ["prepare", "snapshot-2", "--no-upload", "--treatment-free"],
        ["publish", "--snapshot", "snapshot-1", "--dataset", "dataset-1", "--analysis", "ab-test"],
    ]


def test_remote_workflow_publishes_after_each_producer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    config = runtime(tmp_path)
    snapshot = config.artifact_path("snapshots", "snapshot")
    dataset = config.artifact_path("datasets", "dataset")
    monkeypatch.setattr(cli, "is_remote_worker", lambda: True)
    monkeypatch.setattr(cli, "load_runtime", lambda: config)

    def built(*args: Any, **kwargs: Any) -> Path:
        events.append("build")
        return snapshot

    monkeypatch.setattr("ced.kg.pipeline.build_graph", built)
    monkeypatch.setattr(
        "ced.model.prepare.prepare_dataset", lambda runtime, name, **kwargs: events.append("prepare") or dataset
    )
    monkeypatch.setattr(
        "ced.model.encoding.encode_dataset_text", lambda runtime, name, **kwargs: events.append("encode")
    )
    monkeypatch.setattr("ced.publication.publish_snapshot", lambda runtime, path: events.append(f"graph:{path.name}"))
    monkeypatch.setattr("ced.publication.publish_dataset", lambda runtime, path: events.append(f"encoded:{path.name}"))

    cli.build()
    cli.prepare("snapshot")
    cli.encode_text("dataset")
    cli.publish(snapshot="snapshot", dataset="dataset")
    assert events == [
        "build",
        "graph:snapshot",
        "prepare",
        "encoded:dataset",
        "encode",
        "encoded:dataset",
        "graph:snapshot",
        "encoded:dataset",
    ]


def test_remote_workflow_can_skip_uploads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    config = runtime(tmp_path)
    monkeypatch.setattr(cli, "is_remote_worker", lambda: True)
    monkeypatch.setattr(cli, "load_runtime", lambda: config)
    monkeypatch.setattr("ced.kg.pipeline.build_graph", lambda *args, **kwargs: events.append("build") or Path("graph"))
    monkeypatch.setattr(
        "ced.model.prepare.prepare_dataset", lambda *args, **kwargs: events.append("prepare") or Path("dataset")
    )
    monkeypatch.setattr("ced.model.encoding.encode_dataset_text", lambda *args, **kwargs: events.append("encode"))
    monkeypatch.setattr("ced.publication.publish_snapshot", lambda *args: events.append("unexpected-graph-upload"))
    monkeypatch.setattr("ced.publication.publish_dataset", lambda *args: events.append("unexpected-encoded-upload"))

    cli.build(upload=False)
    cli.prepare("snapshot", upload=False)
    cli.encode_text("dataset", upload=False)
    with pytest.raises(ValueError, match="select a snapshot, dataset, or analysis"):
        cli.publish()
    assert events == ["build", "prepare", "encode"]


def test_remote_worker_executes_quality_gate_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """As a remote worker, `ced check` must call the gate directly instead of ssh-ing
    back into the machine it is already running on."""
    quality: list[RuntimeConfig] = []
    monkeypatch.setattr(cli, "is_remote_worker", lambda: True)
    monkeypatch.setattr("ced.remote.run_quality_gate", lambda runtime: quality.append(runtime))
    cli.check()
    assert len(quality) == 1


def test_sources_list_prints_declarative_rows(capsys: pytest.CaptureFixture[str]) -> None:
    cli.sources_list()
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines
    for line in lines:
        fields = line.split("\t")
        assert len(fields) == 5
        assert fields[-1] in {"enabled", "disabled"}
        assert fields[1]
        assert fields[2]


def test_require_cpu_worker_rejects_foreign_hosts_and_worker_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = runtime(Path("/tmp"))
    monkeypatch.setattr(socket, "gethostname", lambda: "laptop")
    with pytest.raises(RuntimeError, match="CPU stages must run on wenceslaus"):
        require_cpu_worker(config)
    monkeypatch.setattr(socket, "gethostname", lambda: "wenceslaus")
    monkeypatch.setattr("ced.preflight.is_remote_worker", lambda: True)
    require_cpu_worker(config)
    with pytest.raises(RuntimeError, match="may not exceed 80"):
        require_cpu_worker(config.model_copy(update={"cpu_workers": 81}))


def test_require_program_disk_and_fullmap_guards(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="required program is unavailable"):
        require_program("ced-definitely-missing-program")
    require_disk(tmp_path / "artifacts", 1, 0)
    with pytest.raises(RuntimeError, match="insufficient disk"):
        require_disk(tmp_path, 10**18, 1)
    with pytest.raises(RuntimeError, match="fullmap does not exist"):
        require_fullmap(tmp_path / "absent-fullmap")
