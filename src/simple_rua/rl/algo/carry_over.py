"""Carry-over rollout helpers used by the RUPO orchestrator. Pure logic, unit-testable on CPU.

* ``CompletedGroup`` / ``CarryBuffer``: completed-but-untrained groups, staleness filtering, batch selection
  (oldest submission first, groups that would turn stale next step first, suite-stratified in proportion to
  what was submitted), manifest persistence.
* ``supply_budget``: throttles sampling so expected kept supply (buffer + in-flight x kept rate) stays at
  about ``supply_batches`` batches (production ~= consumption, no stale drops).
* ``KeptRate``: running estimate of the fraction of completed groups that are kept for training.
* ``SuiteCounters``: per-suite groups started / completed / trained / stale-dropped.
* ``suite_of`` / ``base_suite_of``: task name -> suite.

Trimmed from our earlier RL code's ``carry_over.py`` to what the orchestrator calls; bodies unchanged.
"""
from __future__ import annotations

import collections
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def atomic_write_json(path: Path, data: Any, *, indent: int | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def suite_of(task: str, suite: str | None = None) -> str:
    """Base suite name, e.g. ``libero_object_swap_t3`` -> ``libero_object_swap``; prefers an explicit suite."""
    if suite:
        return str(suite)
    return str(task).rsplit("_t", 1)[0]


def base_suite_of(task: str) -> str:
    t = str(task)
    for p in ("libero_10", "libero_goal", "libero_object", "libero_spatial"):
        if t.startswith(p):
            return p
    return suite_of(t)


@dataclass
class CompletedGroup:
    gid: str
    unit_id: str
    task: str
    init_state: int
    suite: str
    node_id: str
    category: str
    versions: list[str]
    min_idx: int | None
    max_idx: int | None
    completed_utc: str
    completed_t: float  # epoch seconds
    harvested_step: int
    submit_step: int | None = None
    submit_seq: int | None = None   # feeder-global submission order (2026-11-24); None for imported/old groups
    submit_t: float | None = None   # epoch seconds at submission
    n_episodes: int = 0
    n_pass: int = 0
    payload_path: str | None = None
    proxy_urls: list[str] = field(default_factory=list)
    episodes: list[dict[str, Any]] | None = None  # in memory; None after manifest load until reloaded
    tier: str | None = None  # rewardcur curriculum tier at submission (low | zero | mid | saturated); None = off/old
    replayed: bool = False  # success replay: 1 cached winner injected into an all-fail group
    replay_min_idx: int | None = None  # policy index of replayed episode(s) in this group (checked vs replay_max_lag)
    rescued_all_fail: bool = False  # Stage B turn_credit: all-fail group rescued on discrete milestone
    rescue_rank: list[float] | None = None  # deterministic [has_subpred_sat, phi_spread, max_phi] ranking key

    @property
    def kept(self) -> bool:
        return self.category == "kept"

    def submit_key(self) -> tuple[float, float, float, str]:
        """Oldest SUBMISSION first. Fallbacks (imported v1 / pre-fix manifests): submit step -> oldest policy."""
        st = self.submit_step if self.submit_step is not None else self.min_idx
        return (float(st) if st is not None else -1.0,
                float(self.submit_seq) if self.submit_seq is not None else -1.0,
                float(self.submit_t) if self.submit_t is not None else float(self.completed_t or 0.0),
                self.gid)

    def lag_at(self, train_idx: int) -> int | None:
        return None if self.min_idx is None else int(train_idx) - int(self.min_idx)

    def usable_at(self, train_idx: int, max_lag: int, *, replay_max_lag: int | None = None) -> bool:
        """All requests within [0, max_lag] steps behind the policy being trained (replayed episodes vs replay_max_lag)."""
        if self.min_idx is None or self.max_idx is None:
            return False
        if not ((int(train_idx) - int(self.min_idx) <= int(max_lag)) and (int(train_idx) - int(self.max_idx) >= 0)):
            return False
        if self.replayed and self.replay_min_idx is not None and replay_max_lag is not None:
            rlag = int(train_idx) - int(self.replay_min_idx)
            if rlag < 0 or rlag > int(replay_max_lag):
                return False
        return True

    def stale_at(self, train_idx: int, max_lag: int, *, replay_max_lag: int | None = None) -> bool:
        """Never usable again (some request older than max_lag, or replayed episode older than replay_max_lag)."""
        if self.min_idx is None:
            return True
        if int(train_idx) - int(self.min_idx) > int(max_lag):
            return True
        if self.replayed and self.replay_min_idx is not None and replay_max_lag is not None:
            if int(train_idx) - int(self.replay_min_idx) > int(replay_max_lag):
                return True
        return False

    def to_manifest(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in (
            "gid", "unit_id", "task", "init_state", "suite", "node_id", "category", "versions", "min_idx",
            "max_idx", "completed_utc", "completed_t", "harvested_step", "submit_step", "submit_seq", "submit_t",
            "n_episodes", "n_pass",
            "payload_path", "proxy_urls")}
        if self.tier is not None:
            d["tier"] = self.tier
        if self.replayed:
            d["replayed"] = True
            d["replay_min_idx"] = self.replay_min_idx
        if self.rescued_all_fail:
            d["rescued_all_fail"] = True
            if self.rescue_rank is not None:
                d["rescue_rank"] = list(self.rescue_rank)
        return d

    @classmethod
    def from_manifest(cls, d: dict[str, Any]) -> "CompletedGroup":
        return cls(
            gid=str(d["gid"]), unit_id=str(d.get("unit_id") or d["gid"]), task=str(d["task"]),
            init_state=int(d["init_state"]), suite=str(d.get("suite") or suite_of(d["task"])),
            node_id=str(d.get("node_id") or ""), category=str(d.get("category") or "kept"),
            versions=[str(v) for v in (d.get("versions") or [])],
            min_idx=d.get("min_idx"), max_idx=d.get("max_idx"),
            completed_utc=str(d.get("completed_utc") or ""), completed_t=float(d.get("completed_t") or 0.0),
            harvested_step=int(d.get("harvested_step") or 0), submit_step=d.get("submit_step"),
            submit_seq=d.get("submit_seq"), submit_t=d.get("submit_t"),
            n_episodes=int(d.get("n_episodes") or 0), n_pass=int(d.get("n_pass") or 0),
            payload_path=d.get("payload_path"), proxy_urls=[str(u) for u in (d.get("proxy_urls") or [])],
            episodes=None, tier=d.get("tier"),
            replayed=bool(d.get("replayed", False)), replay_min_idx=d.get("replay_min_idx"),
            rescued_all_fail=bool(d.get("rescued_all_fail", False)),
            rescue_rank=[float(x) for x in d["rescue_rank"]] if d.get("rescue_rank") is not None else None,
        )


class CarryBuffer:
    """Completed non-zero-variance groups waiting for a training batch (thread-safety is the caller's job)."""

    def __init__(self, *, max_lag: int = 2, replay_max_lag: int | None = None) -> None:
        self.max_lag = int(max_lag)
        self.replay_max_lag = int(replay_max_lag) if replay_max_lag is not None else None
        self.groups: "collections.OrderedDict[str, CompletedGroup]" = collections.OrderedDict()

    def __len__(self) -> int:
        return len(self.groups)

    def add(self, g: CompletedGroup) -> bool:
        if g.gid in self.groups:
            return False
        self.groups[g.gid] = g
        return True

    def drop_stale(self, train_idx: int) -> list[CompletedGroup]:
        dropped = [g for g in self.groups.values() if g.stale_at(train_idx, self.max_lag, replay_max_lag=self.replay_max_lag)]
        for g in dropped:
            self.groups.pop(g.gid, None)
        return dropped

    def ready(self, train_idx: int) -> list[CompletedGroup]:
        """Usable kept groups, oldest SUBMISSION first (not first-finished: long episodes keep their place)."""
        rs = [g for g in self.groups.values() if g.kept and g.usable_at(train_idx, self.max_lag, replay_max_lag=self.replay_max_lag)]
        rs.sort(key=CompletedGroup.submit_key)
        return rs

    def n_live_kept(
        self,
        train_idx: int,
        *,
        replay_max_batch_frac: float | None = None,
        max_rescued_groups: int | None = None,
    ) -> int:
        """Kept groups that are not stale (ready now or later): the buffered part of the supply."""
        live = [g for g in self.groups.values() if g.kept and not g.stale_at(train_idx, self.max_lag, replay_max_lag=self.replay_max_lag)]
        has_rep = replay_max_batch_frac is not None and any(g.replayed for g in live)
        has_resc = max_rescued_groups is not None and any(g.rescued_all_fail for g in live)
        if not has_rep and not has_resc:
            return len(live)
        n_resc = sum(1 for g in live if g.rescued_all_fail) if has_resc else 0
        resc_usable = min(n_resc, max(0, int(max_rescued_groups))) if has_resc else 0
        non_resc = [g for g in live if not (has_resc and g.rescued_all_fail)]
        if not has_rep:
            return len(non_resc) + resc_usable
        frac = float(replay_max_batch_frac)
        n_rep = sum(1 for g in non_resc if g.replayed)
        n_real = len(non_resc) - n_rep + resc_usable
        if frac <= 0.0:
            return n_real
        if frac >= 1.0:
            return len(non_resc) + resc_usable
        rep_usable = min(n_rep, int(math.floor(n_real * frac / max(1e-9, 1.0 - frac) + 1e-12)))
        return n_real + rep_usable

    @staticmethod
    def max_selectable_count(
        ready: list[CompletedGroup],
        max_groups: int,
        *,
        replay_max_batch_frac: float | None = None,
        max_rescued_groups: int | None = None,
    ) -> int:
        """Largest batch size ``k <= min(len(ready), max_groups)`` achievable under replay and rescued-group caps."""
        cap = max(0, min(int(max_groups), len(ready)))
        has_rep = replay_max_batch_frac is not None and any(g.replayed for g in ready)
        has_resc = max_rescued_groups is not None and any(g.rescued_all_fail for g in ready)
        if not has_rep and not has_resc:
            return cap
        resc_lim = min(sum(1 for g in ready if g.rescued_all_fail), max(0, int(max_rescued_groups))) if has_resc else 0
        non_resc = [g for g in ready if not (has_resc and g.rescued_all_fail)]
        if not has_rep:
            return min(cap, len(non_resc) + resc_lim)
        frac = float(replay_max_batch_frac)
        n_rep = sum(1 for g in non_resc if g.replayed)
        n_real = (len(non_resc) - n_rep) + resc_lim
        for k in range(cap, -1, -1):
            rep_lim = min(n_rep, int(math.floor(k * frac + 1e-12)))
            if n_real + rep_lim >= k:
                return k
        return 0

    def choose(self, ready: list[CompletedGroup], train_idx: int, n: int,
               suite_weights: dict[str, float] | None = None,
               *, replay_max_batch_frac: float | None = None,
               max_rescued_groups: int | None = None) -> list[CompletedGroup]:
        """Pick ``n`` of ``ready`` (already oldest-submission-first) without popping.

        1. groups that would be stale at ``train_idx + 1`` (lag == max_lag) first -- never drop what can be saved;
        2. remaining slots: per-suite quotas proportional to ``suite_weights`` (what was submitted), each suite
           filled oldest-submission-first; 3. slots a suite cannot fill go to the oldest remaining groups.
        When ``replay_max_batch_frac`` is set, caps replayed groups to ``floor(k * frac)`` (keeping real on-policy
        share >= ``1 - frac``).
        When ``max_rescued_groups`` is set, caps rescued all-fail groups to ``<= max_rescued_groups`` (default 4),
        prioritizing rescued groups deterministically by descending ``rescue_rank`` then ``submit_key``.
        """
        has_rep = replay_max_batch_frac is not None and any(g.replayed for g in ready)
        has_resc = max_rescued_groups is not None and any(g.rescued_all_fail for g in ready)
        if has_rep or has_resc:
            n = self.max_selectable_count(
                ready, int(n), replay_max_batch_frac=replay_max_batch_frac, max_rescued_groups=max_rescued_groups
            )
            rep_cap: int | None = int(math.floor(n * float(replay_max_batch_frac) + 1e-12)) if has_rep else None
            resc_cap: int | None = max(0, int(max_rescued_groups)) if has_resc else None
        else:
            n = max(0, min(int(n), len(ready)))
            rep_cap = None
            resc_cap = None
        if n <= 0:
            return []
        sel: list[CompletedGroup] = []
        chosen: set[str] = set()
        rep_sel = 0
        resc_sel = 0

        # When rescued all-fail cap is active, order rescued candidates deterministically by rescue_rank
        # (non-rescued groups keep exact oldest-submission-first order).
        ordered_ready = ready
        if resc_cap is not None:
            non_resc = [g for g in ready if not g.rescued_all_fail]
            resc_only = sorted(
                [g for g in ready if g.rescued_all_fail],
                key=lambda g: (
                    -(float(g.rescue_rank[0]) if g.rescue_rank and len(g.rescue_rank) > 0 else 0.0),
                    -(float(g.rescue_rank[1]) if g.rescue_rank and len(g.rescue_rank) > 1 else 0.0),
                    -(float(g.rescue_rank[2]) if g.rescue_rank and len(g.rescue_rank) > 2 else 0.0),
                    g.submit_key(),
                ),
            )
            ordered_ready = non_resc + resc_only[:resc_cap]

        def _try_add(g: CompletedGroup) -> bool:
            nonlocal rep_sel, resc_sel
            if g.gid in chosen:
                return False
            if rep_cap is not None and g.replayed and rep_sel >= rep_cap:
                return False
            if resc_cap is not None and g.rescued_all_fail and resc_sel >= resc_cap:
                return False
            sel.append(g)
            chosen.add(g.gid)
            if g.replayed:
                rep_sel += 1
            if g.rescued_all_fail:
                resc_sel += 1
            return True

        for g in ordered_ready:
            if len(sel) >= n:
                break
            at_risk = (g.lag_at(train_idx) or 0) >= self.max_lag
            if not at_risk and g.replayed and g.replay_min_idx is not None and self.replay_max_lag is not None:
                at_risk = (int(train_idx) - int(g.replay_min_idx)) >= self.replay_max_lag
            if at_risk:
                _try_add(g)
        rest = [g for g in ordered_ready if g.gid not in chosen]
        left = n - len(sel)
        if left > 0 and suite_weights and sum(max(0.0, float(w)) for w in suite_weights.values()) > 0:
            quota = stratified_quota(suite_weights, n)
            have = collections.Counter(base_suite_of(g.task) for g in sel)
            for g in rest:
                if left <= 0:
                    break
                s = base_suite_of(g.task)
                if have[s] < quota.get(s, 0) and _try_add(g):
                    have[s] += 1
                    left -= 1
            rest = [g for g in rest if g.gid not in chosen]
        if left > 0:
            for g in rest:
                if left <= 0:
                    break
                if _try_add(g):
                    left -= 1
        sel.sort(key=CompletedGroup.submit_key)
        return sel

    def select(self, train_idx: int, *, target: int, max_groups: int,
               suite_weights: dict[str, float] | None = None,
               replay_max_batch_frac: float | None = None,
               max_rescued_groups: int | None = None) -> list[CompletedGroup] | None:
        """Pop up to ``max_groups`` ready groups if at least ``target`` are ready, else None (buffer untouched)."""
        rs = self.ready(train_idx)
        cap = max(int(target), int(max_groups))
        eff_ready = self.max_selectable_count(
            rs, cap, replay_max_batch_frac=replay_max_batch_frac, max_rescued_groups=max_rescued_groups
        )
        if eff_ready < max(1, int(target)):
            return None
        sel = self.choose(
            rs, train_idx, cap, suite_weights,
            replay_max_batch_frac=replay_max_batch_frac, max_rescued_groups=max_rescued_groups,
        )
        for g in sel:
            self.groups.pop(g.gid, None)
        return sel

    def take_all_ready(self, train_idx: int, *, max_groups: int,
                       suite_weights: dict[str, float] | None = None,
                       replay_max_batch_frac: float | None = None,
                       max_rescued_groups: int | None = None) -> list[CompletedGroup]:
        rs = self.ready(train_idx)
        rs = self.choose(
            rs, train_idx, max(1, int(max_groups)), suite_weights,
            replay_max_batch_frac=replay_max_batch_frac, max_rescued_groups=max_rescued_groups,
        )
        for g in rs:
            self.groups.pop(g.gid, None)
        return rs

    def pairs(self) -> set[tuple[str, int]]:
        return {(g.task, int(g.init_state)) for g in self.groups.values()}

    # ---- persistence
    def to_manifest(self) -> list[dict[str, Any]]:
        return [g.to_manifest() for g in self.groups.values()]

    def save_manifest(self, path: Path, *, extra: dict[str, Any] | None = None) -> Path:
        data = {"schema": "simple_rua.rl_carry_manifest/v1", "updated_utc": now_utc(), "max_lag": self.max_lag,
                "groups": self.to_manifest(), **(extra or {})}
        return atomic_write_json(path, data, indent=1)

    @staticmethod
    def load_manifest(path: Path) -> dict[str, Any] | None:
        p = Path(path)
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None


def stratified_quota(weights: dict[str, float], n: int) -> dict[str, int]:
    """Largest-remainder split of ``n`` slots over suites in proportion to ``weights`` (ties: larger weight, name)."""
    w = {str(k): max(0.0, float(v)) for k, v in (weights or {}).items()}
    tot = sum(w.values())
    n = max(0, int(n))
    if tot <= 0 or n <= 0:
        return {k: 0 for k in w}
    raw = {k: n * v / tot for k, v in w.items()}
    out = {k: int(math.floor(x)) for k, x in raw.items()}
    rem = n - sum(out.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), -w[k], k))[:rem]:
        out[k] += 1
    return out


def supply_budget(
    *,
    live_kept: int,
    outstanding_groups: int,
    kept_rate: float,
    supply_target_groups: int,
    in_flight: float | None = None,
) -> int:
    """New groups we may submit so expected kept supply ~= ``supply_target_groups`` (production ~= consumption).

    expected kept = buffered kept (not stale) + in-flight x kept rate. Lanes may idle when the trainer is
    the bottleneck -- that is the point: idle lanes cost nothing, over-production goes stale and biases the batch.
    ``in_flight`` (harden 2026-11-24, supply mode "work"): in-flight groups weighted by the episodes they still
    have to run (a group waiting for 1 straggler of 8 counts 1/8), instead of ``outstanding_groups`` whole groups.
    """
    p = min(1.0, max(0.05, float(kept_rate)))
    fl = float(outstanding_groups) if in_flight is None else max(0.0, float(in_flight))
    deficit = float(supply_target_groups) - float(live_kept) - fl * p
    if deficit <= 0:
        return 0
    return int(math.ceil(deficit / p))


class KeptRate:
    """Fraction of harvested TRAIN groups that are non-zero variance (kept), windowed, with a pseudo-count prior."""

    def __init__(self, *, prior: float = 0.4, prior_n: float = 20.0, window: int = 200,
                 history: Iterable[int] | None = None) -> None:
        self.prior = float(prior)
        self.prior_n = float(prior_n)
        self.hist: collections.deque[int] = collections.deque((int(bool(x)) for x in (history or [])),
                                                              maxlen=max(1, int(window)))

    def add(self, kept: bool) -> None:
        self.hist.append(int(bool(kept)))

    def rate(self) -> float:
        return (sum(self.hist) + self.prior * self.prior_n) / (len(self.hist) + self.prior_n)


class SuiteCounters:
    FIELDS = ("submitted", "completed", "kept", "zero_var", "insufficient", "trained", "stale_dropped", "lost")

    def __init__(self, raw: dict[str, Any] | None = None) -> None:
        self.c: dict[str, collections.Counter[str]] = {f: collections.Counter() for f in self.FIELDS}
        for f, d in (raw or {}).items():
            if f in self.c and isinstance(d, dict):
                self.c[f].update({str(k): int(v) for k, v in d.items()})

    def add(self, field_name: str, suite: str, n: int = 1) -> None:
        self.c[field_name][base_suite_of(suite)] += int(n)

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {f: dict(sorted(cnt.items())) for f, cnt in self.c.items()}

    def starvation_report(self) -> dict[str, dict[str, float]]:
        """Per base suite: submitted / completed / kept / trained / stale-dropped groups (starvation check)."""
        out: dict[str, dict[str, float]] = {}
        suites = set().union(*[set(cnt) for cnt in self.c.values()]) if self.c else set()
        for s in sorted(suites):
            st, co, tr = self.c["submitted"][s], self.c["completed"][s], self.c["trained"][s]
            out[s] = {"submitted": st, "completed": co, "trained": tr,
                      "kept": self.c["kept"][s], "zero_var": self.c["zero_var"][s],
                      "insufficient": self.c["insufficient"][s], "stale_dropped": self.c["stale_dropped"][s],
                      "lost": self.c["lost"][s],
                      "trained_per_kept": round(tr / max(1, self.c["kept"][s]), 3)}
        return out
