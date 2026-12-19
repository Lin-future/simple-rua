#!/usr/bin/env python3
"""Run one episode: the 9-tool harness on one LIBERO / LIBERO-PRO / LIBERO-Plus task, one model endpoint.

    python -m simple_rua.harness.episode --task libero_goal_t3 --seed 0 --out runs/one [flags]

The flags and their defaults are those of the training rollout's episode script, so the rollout can call this
module with its own command line.  The released evaluation passes more than the defaults (``simple-rua run`` and
``simple-rua eval`` do it for you; see ``simple_rua.presets.release_episode_argv``):

    --strict-mode --sensor-mode ideal --render-backend mesa --gpu cpu --auto-dual-cam --auto-agent-px 512
    --auto-wrist-px 512 --auto-dual-collage --chat-reasoning-effort xhigh --temperature 1.0 --top-p 0.95 --top-k 20
    --max-tokens 16384 --max-turns 60 --max-images 220 --context-budget 131072 --context-reserve 16384
    --request-timeout-s 300 --budget-s 1800 --step-budget <10 x the suite's official step limit> --save-pictures 0

Additions to the plain ``EEFBackend`` (by subclassing):
  - ``table_frame_audit.json`` in the episode folder (``table_z_base_m`` from the measured table plane).
  - ``--auto-dual-cam``: after every executed motion / gripper action (``move_to``, ``move_by``, ``gripper``,
    ``home`` that ended DONE, BLOCKED or SLIPPED) fresh ``agentview`` + ``wrist`` pictures are attached to the
    receipt, taken inside ``forbid_sim_ground_truth()``.  With ``--auto-dual-collage`` they are one picture:
    agentview left, wrist right, each ``--auto-agent-px`` / ``--auto-wrist-px`` square, under a 32 px label bar
    (512 + 512 -> 1024 x 544).

Prints one JSON line at the end: record (episode folder), end, end_reason, success, turns, step, lint, gt_violations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

from simple_rua import config
from simple_rua.envs import sensor_model
from simple_rua.envs.base import downsample_rgb_to_png, encode_rgb_png
from simple_rua.envs.libero import eval_strict as es
from simple_rua.harness import HARNESS_VERSION
from simple_rua.harness.contract import SCHEMA_JSON_PATH as CONTRACT_PATH
from simple_rua.harness.loop.agent_loop import AgentLoop
from simple_rua.harness.loop.llm_client import ChatClient
from simple_rua.harness.loop.writer import LOOP_VERSION, EpisodeWriter
from simple_rua.harness.tools.eef_backend import EEFBackend
from simple_rua.harness.tools.eef_tool_server import EEFToolServer
from simple_rua.harness.tools.tool_server import Contract
from simple_rua.harness.types import OpeningObservation, ToolReceipt

SEED_SCHEME = "sha256('{task}|init{init}|rep{rep}|turn{turn}')[:4] & 0x7fffffff"

_AUTO_CAM_TOOLS = frozenset({"move_to", "move_by", "gripper", "home"})
_AUTO_CAM_CODES = frozenset({"DONE", "BLOCKED", "SLIPPED"})


def per_request_seed(task: str, init_state: int, replicate: int, turn: int) -> int:
    """Frozen per-request seed = hash(task, init state, replicate, turn)."""
    key = f"{task}|init{int(init_state)}|rep{int(replicate)}|turn{int(turn)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") & 0x7FFFFFFF


def _build_dual_cam_collage(
    agent_rgb: Any,
    wrist_rgb: Any,
    *,
    agent_px: int = 512,
    wrist_px: int = 512,
    header_px: int = 32,
) -> Any:
    """Stitch agentview (left) + wrist (right) side-by-side into one HD PNG with a 32px header bar."""
    import cv2
    import numpy as np

    def _resize_sq(rgb: Any, px: int) -> np.ndarray:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        if px > 0 and (h != px or w != px):
            interp = cv2.INTER_AREA if max(h, w) >= px else cv2.INTER_CUBIC
            arr = cv2.resize(arr, (px, px), interpolation=interp)
        return arr

    # Match panel heights cleanly (use max of the two so neither loses detail)
    panel_h = max(int(agent_px), int(wrist_px))
    left = _resize_sq(agent_rgb, panel_h)
    right = _resize_sq(wrist_rgb, panel_h)
    h_l, w_l = left.shape[:2]
    h_r, w_r = right.shape[:2]
    total_w = w_l + w_r
    total_h = header_px + max(h_l, h_r)

    canvas = np.full((total_h, total_w, 3), 24, dtype=np.uint8)
    canvas[header_px : header_px + h_l, 0:w_l] = left
    canvas[header_px : header_px + h_r, w_l : w_l + w_r] = right
    # Crisp 2px vertical divider at the seam (preserves exact multiple-of-32 width 1024 for 512+512)
    if w_l >= 1 and w_l < total_w:
        canvas[:, w_l - 1 : w_l + 1] = 24
    # Crisp header labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, min(0.8, header_px / 44.0))
    baseline_y = int(round(header_px * 0.72))
    cv2.putText(canvas, "LEFT: agentview", (10, baseline_y), font, scale, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(canvas, "RIGHT: wrist", (w_l + 10, baseline_y), font, scale, (245, 245, 245), 2, cv2.LINE_AA)
    return encode_rgb_png(canvas, tag="auto_dual_collage")


class EpisodeBackend(EEFBackend):
    """``EEFBackend`` with the optional automatic dual-camera observation after each action."""

    def __init__(
        self,
        *args: Any,
        auto_dual_cam: bool = False,
        auto_agent_px: int = 256,
        auto_wrist_px: int = 320,
        auto_dual_collage: bool = False,
        audit_out_dir: Path | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.auto_dual_cam = bool(auto_dual_cam)
        self.auto_agent_px = int(auto_agent_px)
        self.auto_wrist_px = int(auto_wrist_px)
        self.auto_dual_collage = bool(auto_dual_collage)
        self._audit_out_dir = Path(audit_out_dir) if audit_out_dir is not None else None

    def reset(self, task: str, seed: int, *, step_budget: int | None = None) -> OpeningObservation:
        obs = super().reset(task, seed, step_budget=step_budget)
        # Save the measured table plane offset (no ground truth) for offline progress computation
        if self._audit_out_dir is not None:
            try:
                T = self._T()
                tz_m = -float(T[2, 3])
                payload = {
                    "table_z_base_m": round(tz_m, 6),
                    "table_z_base_cm": round(100.0 * tz_m, 4),
                    "auto_dual_cam": self.auto_dual_cam,
                    "auto_agent_px": self.auto_agent_px,
                    "auto_wrist_px": self.auto_wrist_px,
                    "auto_dual_collage": self.auto_dual_collage,
                }
                self._audit_out_dir.mkdir(parents=True, exist_ok=True)
                (self._audit_out_dir / "table_frame_audit.json").write_text(
                    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
                )
            except Exception:
                pass
        return obs

    def _act(self, tool: str, mo: Any, arm: str | None, steps_before: int) -> ToolReceipt:
        rc = super()._act(tool, mo, arm, steps_before)
        if (
            self.auto_dual_cam
            and (not rc.done)
            and tool in _AUTO_CAM_TOOLS
            and str(rc.code or "").upper() in _AUTO_CAM_CODES
        ):
            with self.adapter.forbid_sim_ground_truth():
                cams = list(self.profile.cameras)
                frames = self.adapter.observe_cameras(cams)
                imgs = list(rc.images)
                attached_names: list[str] = []
                if self.auto_dual_collage and len(cams) >= 2:
                    ag_cam = next((c for c in cams if "wrist" not in c.lower()), cams[0])
                    wr_cam = next((c for c in cams if "wrist" in c.lower()), cams[1])
                    fr_ag = frames.get(ag_cam)
                    fr_wr = frames.get(wr_cam)
                    if fr_ag is not None and fr_wr is not None:
                        imgs.append(
                            _build_dual_cam_collage(
                                fr_ag.rgb_native,
                                fr_wr.rgb_native,
                                agent_px=self.auto_agent_px,
                                wrist_px=self.auto_wrist_px,
                            )
                        )
                        rc.images = imgs
                        rc.chosen = list(rc.chosen) + [f"views={ag_cam}(left)+{wr_cam}(right)"]
                        return rc
                for cam in cams:
                    fr = frames.get(cam)
                    if fr is None:
                        continue
                    px = self.auto_wrist_px if "wrist" in cam.lower() else self.auto_agent_px
                    imgs.append(downsample_rgb_to_png(fr.rgb_native, max_side=px, tag=f"auto_{cam}"))
                    attached_names.append(cam)
                if attached_names:
                    rc.images = imgs
                    rc.chosen = list(rc.chosen) + [f"views={','.join(attached_names)}"]
        return rc


def _install_d405_wrist() -> None:
    sensor_model.SENSOR_MODES["R"] = sensor_model.SensorMode(
        "R",
        (
            ("agentview", sensor_model.CameraSensorSpec("sensor", sensor_model.D435_LIKE, 0.25, 2.5)),
            ("wrist", sensor_model.CameraSensorSpec("sensor", sensor_model.D405_LIKE, 0.25, 2.5)),
        ),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m simple_rua.harness.episode",
                                 description="Run one episode (see the module docstring for the release flags).")
    add = ap.add_argument
    add("--task", required=True, help="<suite>_t<index>, e.g. libero_goal_t3, libero_10_swap_t1, libero_goal_plus_t7")
    add("--suite", default="libero_10_swap", help="suite used when --task is a bare integer")
    add("--seed", type=int, default=0, help="initial state (seed s starts from init state s %% 50)")
    add("--replicate", type=int, default=0)
    add("--out", type=Path, required=True, help="parent folder; the episode folder <task>_s<seed>-<UTC> is made in it")
    add("--vllm-url", default=None, help="OpenAI-compatible base URL ending in /v1 (default: $SIMPLE_RUA_LLM_URL "
                                         f"or {config.DEFAULT_LLM_URL})")
    add("--model", default=None, help=f"model name sent with each request (default: $SIMPLE_RUA_MODEL or "
                                      f"{config.DEFAULT_MODEL})")
    add("--api", choices=("chat",), default="chat", help="OpenAI Chat Completions (the only API)")
    add("--api-key", default=None, help="bearer token (default: $SIMPLE_RUA_LLM_API_KEY, else none)")
    add("--sam3-url", default=None, help="SAM3 server base URL (default: the first of $SIMPLE_RUA_SAM3_URL or "
                                         f"{config.DEFAULT_SAM3_URL})")
    add("--gpu", default="0", help='GPU index for EGL rendering; "cpu" renders on the CPU')
    add("--render-backend", choices=("auto", "egl", "mesa", "mesa-egl"), default="auto",
        help="mesa: render on the CPU through OSMesa (the released evaluation); mesa-egl: on the CPU through Mesa's "
             "EGL (llvmpipe; Mesa >= 25.1 has no OSMesa); auto: EGL when an NVIDIA GPU is present")
    add("--egl-env", type=Path, default=None, help="JSON of environment variables for EGL rendering (optional)")
    add("--sim-socket", default=None, help="Unix socket of a warm simulator server (envs.libero.warm_sim_server)")
    add("--strict-mode", action="store_true", help="judge after 10 zero-action settle steps (strict / Settled)")
    add("--sensor-mode", choices=("ideal", "R", "stress"), default="R", help="camera depth model (ideal = exact)")
    add("--wrist-d405", action="store_true", help="sensor mode R with a D405-like wrist depth camera")
    add("--anonymous-labels", action="store_true", help="show 'object' instead of detector labels")
    add("--max-turns", type=int, default=30)
    add("--max-tokens", type=int, default=8192, help="per model reply")
    add("--budget-s", type=float, default=10800.0, help="wall-clock budget of the episode (end: timeout)")
    add("--chat-reasoning-effort", default=None, help="low | medium | xhigh (high -> xhigh); default xhigh")
    add("--temperature", type=float, default=1.0)
    add("--top-p", type=float, default=0.95)
    add("--top-k", type=int, default=20)
    add("--step-budget", type=int, default=None, help="control steps of the episode (default: the profile's)")
    add("--context-budget", type=int, default=65536)
    add("--context-reserve", type=int, default=None, help="default: --max-tokens")
    add("--max-images", type=int, default=160)
    add("--logprobs", type=int, choices=(0, 1), default=0)
    add("--reasoning-key", default="reasoning_content", help="assistant field carrying earlier thinking")
    add("--save-pictures", type=int, choices=(0, 1), default=1)
    add("--retries", type=int, default=2)
    add("--request-timeout-s", type=float, default=900.0)
    add("--auto-dual-cam", action="store_true", help="attach fresh camera pictures after each executed action")
    add("--auto-dual-collage", action="store_true", help="... as one agentview|wrist collage")
    add("--auto-agent-px", type=int, default=256)
    add("--auto-wrist-px", type=int, default=320)
    add("--minimal", action="store_true", help=argparse.SUPPRESS)  # accepted, no effect (as before)
    a = ap.parse_args(argv)
    a.vllm_url = a.vllm_url or config.llm_url()
    a.model = a.model or config.model_name()
    a.api_key = a.api_key if a.api_key is not None else (config.llm_api_key() or "EMPTY")
    a.sam3_url = a.sam3_url or config.sam3_urls()[0]
    return a


def _get_json(url: str) -> dict:
    import httpx

    try:
        r = httpx.get(url, timeout=15.0, trust_env=False)
        return r.json() if r.status_code == 200 else {}
    except Exception:  # noqa: BLE001
        return {}


def code_sha(contract_path: Path) -> dict:
    """sha256 of the harness code (simple_rua.harness / envs / perception, *.py) and the contract file."""
    root = Path(__file__).resolve().parents[1]
    files = sorted(p for sub in ("harness", "envs", "perception") for p in (root / sub).rglob("*.py")
                   if "__pycache__" not in p.parts) + [Path(contract_path)]
    h, per = hashlib.sha256(), {}
    for p in files:
        rel, data = (p.relative_to(root).as_posix() if root in p.parents else str(p)), p.read_bytes()
        per[rel] = hashlib.sha256(data).hexdigest()[:16]
        h.update(rel.encode() + b"\0" + data + b"\0")
    return {"combined": h.hexdigest()[:16], "files": per}


def _served_tokens(contract: Contract) -> dict | None:
    try:
        from simple_rua.harness.contract import count_tokens

        return count_tokens(contract.profile, contract.tier, path=contract.path, filled=True)
    except Exception:  # noqa: BLE001  tokenizer not configured: the count is a record, not a requirement
        return None


def _make_backend(
    a: Any,
    out_dir: Path,
    *,
    auto_dual_cam: bool,
    auto_agent_px: int,
    auto_wrist_px: int,
    auto_dual_collage: bool = False,
) -> EpisodeBackend:
    rb = getattr(a, "render_backend", "auto")
    mesa = rb in ("mesa", "mesa-egl")  # CPU rendering
    if rb != "mesa" and a.egl_env and Path(a.egl_env).is_file():
        from simple_rua.envs.libero import adapter as _adapter

        if rb != "mesa-egl":
            _adapter.EGL_ENV_JSON = Path(a.egl_env)
        for key, val in json.loads(Path(a.egl_env).read_text(encoding="utf-8")).items():
            old = os.environ.get(key)
            os.environ[key] = f"{val}:{old}" if key == "LD_LIBRARY_PATH" and old else str(val)
    if rb == "mesa-egl":
        from simple_rua.envs.libero.adapter import MESA_EGL_ENV

        os.environ.update(MESA_EGL_ENV)
        os.environ.setdefault("LP_NUM_THREADS", "1")
    elif not mesa:
        os.environ.update(
            CUDA_VISIBLE_DEVICES=str(a.gpu),
            MUJOCO_EGL_DEVICE_ID=str(a.gpu),
            MUJOCO_GL="egl",
            PYOPENGL_PLATFORM="egl",
            EGL_PLATFORM="device",
        )
    sensor_log = str(Path(out_dir) / "sensor_frames.jsonl") if out_dir is not None else None
    backend = EpisodeBackend(
        gpu=str(a.gpu),
        render_backend=getattr(a, "render_backend", "auto"),
        sim_socket=a.sim_socket,
        sam3_url=a.sam3_url,
        anonymous_labels=bool(a.anonymous_labels),
        episode_dir=out_dir,
        sensor_mode=a.sensor_mode,
        replicate_for_noise=a.replicate,
        sensor_log=sensor_log,
        auto_dual_cam=auto_dual_cam,
        auto_agent_px=auto_agent_px,
        auto_wrist_px=auto_wrist_px,
        auto_dual_collage=auto_dual_collage,
        audit_out_dir=out_dir,
    )
    backend.no_overlay = True
    backend.default_check_pose_render = False
    return backend


def main(argv: list[str] | None = None) -> int:
    a = parse_args(sys.argv[1:] if argv is None else argv)
    wrist_d405 = bool(a.wrist_d405)
    auto_dual_cam = bool(a.auto_dual_cam)
    auto_agent_px = int(a.auto_agent_px)
    auto_wrist_px = int(a.auto_wrist_px)
    auto_dual_collage = bool(a.auto_dual_collage)
    if wrist_d405:
        _install_d405_wrist()

    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(key, None)

    task = f"{a.suite}_t{int(a.task)}" if str(a.task).strip().isdigit() else str(a.task).strip()
    init_state = int(a.seed)
    effort = str(a.chat_reasoning_effort or "xhigh").strip()
    effort = "xhigh" if effort == "high" else effort

    def seed_fn(turn: int) -> int:
        return per_request_seed(task, init_state, a.replicate, turn)

    writer = EpisodeWriter(a.out.resolve(), task, a.seed, save_pictures=bool(a.save_pictures))
    backend = _make_backend(
        a,
        writer.dir,
        auto_dual_cam=auto_dual_cam,
        auto_agent_px=auto_agent_px,
        auto_wrist_px=auto_wrist_px,
        auto_dual_collage=auto_dual_collage,
    )
    contract = Contract.load(backend.profile, path=CONTRACT_PATH, tier="I0")
    server = EEFToolServer(backend, contract, max_turns=a.max_turns, trace=writer.trace)

    llm = ChatClient(
        a.vllm_url,
        a.model,
        api_key=a.api_key,
        effort=effort,
        temperature=a.temperature,
        top_p=a.top_p,
        top_k=a.top_k,
        max_tokens=a.max_tokens,
        seed_fn=seed_fn,
        logprobs=bool(a.logprobs),
        reasoning_key=a.reasoning_key,
        timeout_s=a.request_timeout_s,
        retries=a.retries,
    )
    url = a.vllm_url.rstrip("/")
    root = url[:-3] if url.endswith("/v1") else url
    ver, models = _get_json(root + "/version"), _get_json(url + "/models")

    hashes = contract.hashes()
    prompt_sha = hashlib.sha256(contract.system_prompt.encode("utf-8")).hexdigest()
    shas = code_sha(contract.path)
    run_config = {
        "harness": "simple_rua",
        "harness_version": HARNESS_VERSION,
        "loop_version": LOOP_VERSION,
        "backend": "libero_dualcam" if auto_dual_cam else "libero",
        "auto_dual_cam": auto_dual_cam,
        "auto_agent_px": auto_agent_px,
        "auto_wrist_px": auto_wrist_px,
        "auto_dual_collage": auto_dual_collage,
        "api": a.api,
        "strict_mode": bool(a.strict_mode),
        "task": task,
        "seed": int(a.seed),
        "init_state": init_state,
        "replicate": int(a.replicate),
        "llm_endpoint_url": url,
        "vllm_url": url,
        "vllm_version": ver.get("version") or "unknown",
        "served_models": [m.get("id") for m in models.get("data") or [] if isinstance(m, dict)],
        "model": a.model,
        "sam3_url": a.sam3_url,
        "gpu": str(a.gpu),
        "sim_socket": a.sim_socket,
        "hostname": socket.gethostname(),
        "skills": False,
        "token_caps": {"max_tokens": int(a.max_tokens), "max_turns": int(a.max_turns)},
        "max_turns": a.max_turns,
        "max_tokens": a.max_tokens,
        "budget_s": a.budget_s,
        "context_budget": a.context_budget,
        "context_reserve": a.context_reserve or a.max_tokens,
        "max_images": a.max_images,
        "step_budget": a.step_budget,
        "effective_reasoning_effort": effort,
        "sampling": {
            "temperature": a.temperature,
            "top_p": a.top_p,
            "top_k": a.top_k,
            "enable_thinking": True,
            "reasoning_effort": effort,
            "first_request_seed": seed_fn(1),
        },
        "code_sha": shas["combined"],
        "prompt_sha256": prompt_sha,
        "contract": hashes,
        "contract_path": str(contract.path),
        "llm": llm.describe(),
        "observation": "dualcam" if auto_dual_cam else "minimal",
        "sensor_mode": f"{a.sensor_mode}+D405" if wrist_d405 else a.sensor_mode,
        "served_tokens": _served_tokens(contract),
        "argv": sys.argv,
        "started_unix": time.time(),
    }
    writer.write_json("run_config.json", run_config)
    writer.event(
        {
            "kind": "start",
            "settings": {
                **llm.describe(),
                "max_turns": a.max_turns,
                "context_budget": a.context_budget,
                "budget_s": a.budget_s,
                "auto_dual_cam": auto_dual_cam,
            },
        }
    )

    loop = AgentLoop(
        server,
        llm,
        max_turns=a.max_turns,
        context_budget=a.context_budget,
        context_reserve=a.context_reserve,
        max_images=a.max_images,
        budget_s=a.budget_s,
        event=writer.event,
        on_reply=writer.on_reply,
        strict_settle=bool(a.strict_mode),
    )
    try:
        outcome = loop.run(task, a.seed, step_budget=a.step_budget)
    finally:
        try:
            backend.close()
        except Exception:
            pass
        llm.close()

    strict = es.strict_verdict(outcome.judge) if outcome.judge is not None else None
    meta = {
        "bench": backend.profile.name,
        "task": task,
        "seed": int(a.seed),
        "init_state": init_state,
        "replicate": int(a.replicate),
        "backend": "libero_dualcam" if auto_dual_cam else "libero",
        "tools_sha": hashes["tools_sha16"],
        "contract": hashes,
        "observation": "dualcam" if auto_dual_cam else "minimal",
        "sensor_mode": f"{a.sensor_mode}+D405" if wrist_d405 else a.sensor_mode,
        "settings": {**llm.describe(), "max_turns": a.max_turns, "context_budget": a.context_budget},
    }
    result = writer.finalize(outcome, server, meta, strict)
    run_config.update(finished_unix=time.time())
    writer.write_json("run_config.json", run_config)
    print(
        json.dumps(
            {
                "record": str(writer.dir),
                "end": result["end"],
                "end_reason": result["end_reason"],
                "success": result["success"],
                "turns": result["turns"],
                "step": result["step"],
                "lint": len(server.lint_violations),
                "gt_violations": backend.gt_guard_stats(),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
