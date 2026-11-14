"""Client-side volume transport must respect the installed Modal SDK boundary.

Why: `src/ced/modal_app.py` is omitted from coverage (`pyproject.toml`) because the CPU gate
never executes GPU entry points, so `ModalVolumeAdapter` had no test and shipped a client-side
`Volume.commit()`. modal>=1.6 restricts `commit()`/`reload()` to containers that mount the
volume, which made every real upload fail with a RuntimeError after the anti-join and before
any GPU work. The stub below raises exactly that error, so a regression cannot pass silently.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO

from ced.modal_app import ModalVolumeAdapter

CONTAINER_ONLY = "commit() can only be called on a mounted volume inside a container"


class _Batch:
    def __init__(self, volume: ClientSideVolume, *, force: bool) -> None:
        self.volume = volume
        self.force = force

    def __enter__(self) -> _Batch:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def put_file(self, local: str, remote: str) -> None:
        if not self.force and remote in self.volume.files:
            raise FileExistsError(remote)
        self.volume.files[remote] = Path(local).read_bytes()


class ClientSideVolume:
    """Volume stub that behaves like modal 1.6.3 when driven from a client process."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.removed: list[str] = []

    def commit(self) -> None:
        raise RuntimeError(CONTAINER_ONLY)

    def reload(self) -> None:
        raise RuntimeError(CONTAINER_ONLY)

    def batch_upload(self, *, force: bool = False) -> _Batch:
        return _Batch(self, force=force)

    def read_file_into_fileobj(self, remote: str, stream: BinaryIO) -> None:
        stream.write(self.files[remote])

    def remove_file(self, remote: str, *, recursive: bool = False) -> None:
        if recursive:
            keys = [key for key in self.files if key == remote or key.startswith(f"{remote}/")]
            if not keys:
                raise FileNotFoundError(remote)
            for key in keys:
                del self.files[key]
        else:
            if remote not in self.files:
                raise FileNotFoundError(remote)
            del self.files[remote]
        self.removed.append(remote)

    def listdir(self, prefix: str, *, recursive: bool = False) -> list[SimpleNamespace]:
        return [SimpleNamespace(path=key) for key in sorted(self.files) if key.startswith(prefix)]


def test_adapter_transport_round_trips_without_client_side_commit(tmp_path: Path) -> None:
    volume = ClientSideVolume()
    adapter = ModalVolumeAdapter(volume)
    source = tmp_path / "part-0.safetensors"
    source.write_bytes(b"payload")

    adapter.upload({"dataset/part-0.safetensors": source})
    downloaded = tmp_path / "out" / "part-0.safetensors"
    adapter.download("dataset/part-0.safetensors", downloaded)

    assert downloaded.read_bytes() == b"payload"
    assert adapter.list("dataset") == ["dataset/part-0.safetensors"]

    adapter.remove("dataset", recursive=True)
    assert volume.files == {}
    assert volume.removed == ["dataset"]


def test_adapter_overwrites_stale_remote_files(tmp_path: Path) -> None:
    """Resume re-uploads a part that a failed attempt left behind."""
    volume = ClientSideVolume()
    volume.files["dataset/part-0.safetensors"] = b"stale"
    source = tmp_path / "part-0.safetensors"
    source.write_bytes(b"fresh")

    ModalVolumeAdapter(volume).upload({"dataset/part-0.safetensors": source})

    assert volume.files["dataset/part-0.safetensors"] == b"fresh"


def test_adapter_remove_tolerates_missing_files() -> None:
    volume = ClientSideVolume()

    ModalVolumeAdapter(volume).remove("absent")
    ModalVolumeAdapter(volume).remove("absent", recursive=True)

    assert volume.removed == []
