"""How the orchestrator, the trainer and the rollout servers exchange files.

Three kinds of traffic cross node boundaries during RUPO training:

1. Step requests and results (orchestrator <-> trainer rank 0). The orchestrator writes
   ``<handshake_dir>/step_NNN_batch.json``; the trainer polls for it, trains, and writes
   ``step_NNN_done.json``. The request lists episodes whose trace files (``*.tito.jsonl``,
   image CAS ``images/<sha256>.png``, per-episode ``result.json`` / ``judge_trace.jsonl`` ...)
   must be readable by the trainer.
2. Exported weights (trainer -> every rollout host). After each step the trainer writes
   ``<sync_dir>/step_NNNNNN/`` and asks every SGLang server to load it
   (``update_weights_from_disk``).
3. Trace images (trainer rank 0 -> other trainer nodes), needed by every rank that builds
   multimodal inputs.

Two implementations are provided:

``shared_fs`` (default)
    All run directories (handshake, traces, episodes, weight sync) live on a filesystem that every
    node mounts at the same path. Nothing is copied. Liveness of a trainer on another host is
    tracked through a heartbeat file instead of PIDs.

``ssh``
    The setup the release run used: no shared filesystem between the trainer and rollout nodes.
    Inputs are copied with ``tar | ssh``, the done file is polled over ssh, and exported shards are
    streamed to each rollout host while the trainer is still gathering the next tensors. Requires
    password-less ssh between nodes. Kept for faithfulness and for clusters without shared storage.

Neither choice changes what is trained: both deliver byte-identical files.
"""
from __future__ import annotations

from .base import ActorDeadError, StepChannel, TrainerFileSync, WeightSync
from .shared_fs import SharedFSStepChannel, SharedFSTrainerFileSync, SharedFSWeightSync

TRANSPORT_KINDS = ("shared_fs", "ssh")


def make_step_channel(kind: str, *, remote_actor_host: str = "") -> StepChannel:
    """Orchestrator side. ``remote_actor_host`` is only used by ``ssh``."""
    kind = str(kind or "shared_fs").strip().lower()
    if kind == "shared_fs":
        return SharedFSStepChannel()
    if kind == "ssh":
        from .ssh import SSHStepChannel

        if not remote_actor_host:
            raise ValueError("transport=ssh needs the trainer rank-0 host (--remote-actor-host)")
        return SSHStepChannel(remote_actor_host)
    raise ValueError(f"Unknown transport {kind!r}; expected one of {TRANSPORT_KINDS}")


def make_weight_sync(kind: str, *, sync_root=None, target_dir=None, remote_hosts: list[str] | None = None,
                     streams_per_host: int = 4, log_fn=None) -> WeightSync:
    """Trainer side. ``remote_hosts`` (rollout hosts) and ``streams_per_host`` are only used by ``ssh``;
    ``sync_root``/``target_dir`` name the export being pushed (``<sync_root>/step_NNNNNN``)."""
    kind = str(kind or "shared_fs").strip().lower()
    if kind == "shared_fs":
        return SharedFSWeightSync(log_fn=log_fn)
    if kind == "ssh":
        from .ssh import SSHWeightSync

        return SSHWeightSync(list(remote_hosts or []), sync_root=sync_root, target_dir=target_dir,
                             streams_per_host=streams_per_host, log_fn=log_fn)
    raise ValueError(f"Unknown transport {kind!r}; expected one of {TRANSPORT_KINDS}")


def make_trainer_file_sync(kind: str, *, worker_hosts: list[str] | None = None) -> TrainerFileSync:
    """Trainer side: copies trace images from rank 0 to the other trainer nodes (``ssh`` only)."""
    kind = str(kind or "shared_fs").strip().lower()
    if kind == "shared_fs":
        return SharedFSTrainerFileSync()
    if kind == "ssh":
        from .ssh import SSHTrainerFileSync

        return SSHTrainerFileSync(list(worker_hosts or []))
    raise ValueError(f"Unknown transport {kind!r}; expected one of {TRANSPORT_KINDS}")


__all__ = [
    "ActorDeadError",
    "StepChannel",
    "TrainerFileSync",
    "WeightSync",
    "TRANSPORT_KINDS",
    "make_step_channel",
    "make_trainer_file_sync",
    "make_weight_sync",
]
