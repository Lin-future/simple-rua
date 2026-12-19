"""The released evaluation's settings (one place; ``simple-rua run`` and ``simple-rua eval`` use them).

Step budget.  Every episode gets ten times a per-suite step limit, as the released runs did
(``step_limit_for(task, 10)``): libero_spatial 2800, libero_object 2800, libero_goal 3000, libero_10 5200
control steps (20 Hz).  LIBERO-PRO and LIBERO-Plus tasks take the limit of their base suite (longest prefix).
Note libero_spatial: the runs used 280 x 10 = 2800, while LIBERO's own limit is 220; the scorer's Settled-10 and
the 1x..10x curves count a success only if it came within 10 x 220 = 2200 steps (see ``simple_rua.eval.scoring``).
"""

from __future__ import annotations

from pathlib import Path

from simple_rua import config

#: per-suite step limits the released runs multiplied by 10 (longest matching prefix wins)
OFFICIAL_LIMITS: dict[str, int] = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_goal_swap": 300,
    "libero_10": 520,
    "libero_90": 400,
}

#: LIBERO's own step limits (220 / 280 / 300 / 520): the "1x" of the scorer's budget curve and of Settled-10
OFFICIAL_STEPS: dict[str, int] = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def step_limit_for(task: str, mult: int = 10) -> int:
    for prefix, base in sorted(OFFICIAL_LIMITS.items(), key=lambda kv: -len(kv[0])):
        if task.startswith(prefix):
            return base * mult
    return 300 * mult


#: model / harness settings shared by every benchmark of the release
RELEASE: dict[str, object] = {
    "sensor_mode": "ideal",  # exact depth; no wrist D405 model
    "render_backend": "mesa",  # CPU rendering through OSMesa
    "gpu": "cpu",
    "strict_mode": True,  # judge after 10 zero-action settle steps
    "effort": "xhigh",
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "max_tokens": 16384,
    "max_images": 220,
    "context_budget": 131072,
    "request_timeout_s": 300,
    "save_pictures": 0,
    "auto_agent_px": 512,  # one 1024 x 544 agentview | wrist collage after each action
    "auto_wrist_px": 512,
}

#: per-benchmark turn cap and wall-clock budget (s) of the released runs
BENCHMARKS: dict[str, dict[str, int]] = {
    "libero2000": {"max_turns": 60, "budget_s": 1800},
    "liberopro1590": {"max_turns": 60, "budget_s": 1800},
    "liberoplus280": {"max_turns": 50, "budget_s": 1770},
    "heldout240": {"max_turns": 60, "budget_s": 1800},
}
DEFAULT_MAX_TURNS = 60
DEFAULT_BUDGET_S = 1800


def release_episode_argv(
    *,
    task: str,
    init_state: int,
    replicate: int,
    out: str | Path,
    vllm_url: str,
    model: str,
    sam3_url: str,
    max_turns: int = DEFAULT_MAX_TURNS,
    budget_s: float = DEFAULT_BUDGET_S,
    step_budget: int | None = None,
    sim_socket: str | None = None,
    save_pictures: int | None = None,
) -> list[str]:
    """Flags for ``python -m simple_rua.harness.episode``, in the order the released evaluation passed them.
    The endpoint's API key is not a flag: the episode reads ``SIMPLE_RUA_LLM_API_KEY`` from its environment."""
    r = RELEASE
    max_tokens = int(r["max_tokens"])
    argv = [
        "--task", str(task),
        "--seed", str(int(init_state)),
        "--replicate", str(int(replicate)),
        "--out", str(out),
        "--gpu", str(r["gpu"]),
        "--sam3-url", str(sam3_url),
        "--api", "chat",
        "--vllm-url", str(vllm_url),
        "--model", str(model),
        "--chat-reasoning-effort", str(r["effort"]),
        "--temperature", str(r["temperature"]),
        "--top-p", str(r["top_p"]),
        "--top-k", str(r["top_k"]),
        "--max-turns", str(int(max_turns)),
        "--max-tokens", str(max_tokens),
        "--max-images", str(r["max_images"]),
        "--context-budget", str(r["context_budget"]),
        "--context-reserve", str(max_tokens),
        "--step-budget", str(int(step_budget) if step_budget else step_limit_for(str(task), 10)),
        "--request-timeout-s", str(r["request_timeout_s"]),
        "--budget-s", str(budget_s),
        "--sensor-mode", str(r["sensor_mode"]),
        "--render-backend", ("mesa-egl" if config.render_mode() == "mesa-egl" else str(r["render_backend"])),
        *(["--egl-env", config.egl_env_file()] if config.render_mode() == "mesa-egl" and config.egl_env_file() else []),
        "--strict-mode",
        "--save-pictures", str(int(r["save_pictures"] if save_pictures is None else save_pictures)),
        "--auto-dual-cam",
        "--auto-agent-px", str(r["auto_agent_px"]),
        "--auto-wrist-px", str(r["auto_wrist_px"]),
        "--auto-dual-collage",
    ]
    if sim_socket:
        argv += ["--sim-socket", str(sim_socket)]
    return argv
