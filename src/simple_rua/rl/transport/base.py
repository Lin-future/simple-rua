"""Transport interfaces shared by the orchestrator and the trainer (see package docstring)."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence


class ActorDeadError(RuntimeError):
    """Raised when the resident trainer process exits or is OOM-killed mid-run."""


class StepChannel(Protocol):
    """Orchestrator side of the step handshake.

    The orchestrator always writes ``step_NNN_batch.json`` atomically into its local
    ``handshake_dir`` first, then calls :meth:`deliver` so the trainer can see the request and every
    file it references, then :meth:`wait_done` for ``step_NNN_done.json``.
    """

    def read_actor_ready(self, handshake_dir: Path) -> dict[str, Any] | None:
        ...

    def deliver(self, req_path: Path, eps: Sequence[dict[str, Any]], trace_dir: Path) -> float:
        """Make ``req_path`` and the episode files it needs visible to the trainer. Returns seconds spent."""
        ...

    def wait_done(
        self,
        done_path: Path,
        *,
        timeout_s: float,
        stop_event: threading.Event | None,
        actor_pids: Sequence[int] = (),
        dead_grace_s: float = 5.0,
    ) -> dict[str, Any]:
        """Block until ``done_path`` exists on the trainer side and return its JSON payload.

        Raises :class:`ActorDeadError` when the trainer is gone, ``TimeoutError`` after ``timeout_s``.
        """
        ...


class WeightSync(Protocol):
    """Trainer side: make an exported ``<sync_root>/step_NNNNNN`` directory visible to every rollout host.

    Lifecycle used by the trainer's exporter (one object per export):

    ``prepare()`` -> ``submit_shard(path)`` for every safetensors shard as soon as it is written ->
    ``wait_shards()`` -> (trainer renames shards and moves the directory into place) ->
    ``finalize(target_dir, n_shards, keep_n=..., total_bytes=...)`` -> ``close()``.

    :meth:`push` is the one-call form for an already complete directory.
    :meth:`wait_loaded` asks the SGLang servers to load the directory and waits for the result.
    """

    def prepare(self) -> None:
        ...

    def submit_shard(self, local_path: Path) -> None:
        ...

    def wait_shards(self) -> float:
        ...

    def finalize(self, local_target_dir: Path, n_shards: int, *, keep_n: int, total_bytes: int) -> tuple[float, float]:
        ...

    def close(self) -> None:
        ...


class TrainerFileSync(Protocol):
    """Trainer rank 0 -> other trainer nodes: copy trace images that the next step needs."""

    hosts: list[str]

    def push_files(self, parent_dir: Path, names: Sequence[str]) -> None:
        ...


def wait_loaded(
    step_dir: str | Path,
    backends: Sequence[str],
    weight_version: str | int,
    **kwargs: Any,
) -> dict[str, Any]:
    """Ask every SGLang server in ``backends`` to load ``step_dir`` and wait for the result.

    Thin wrapper over :func:`simple_rua.rl.rollout.sglang_sync.sync_weights_to_sglang`; ``kwargs``
    are passed through unchanged (``sync_mode``, ``admin_api_key``, ``proxy_url``, ``timeout_s`` ...).
    """
    from ..rollout.sglang_sync import sync_weights_to_sglang

    return sync_weights_to_sglang(list(backends), str(step_dir), weight_version, **kwargs)


LogFn = Callable[[str], None]
