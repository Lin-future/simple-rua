"""Settings read from the environment.  Every variable is optional except where a command needs it.

  SIMPLE_RUA_LLM_URL           OpenAI-compatible base URL ending in /v1 (default http://127.0.0.1:30000/v1)
  SIMPLE_RUA_MODEL             model name sent in each request (default OneTN/Simple-RUA)
  SIMPLE_RUA_LLM_API_KEY       bearer token for the model endpoint (no default; most local servers need none)
  SIMPLE_RUA_TOKENIZER         tokenizer.json, or a folder or Hugging Face repo holding one (no default; optional,
                               only counts the served contract tokens in ``simple-rua check-env``; the contract sizes
                               were counted with the Qwen3.8 tokenizer, and the Simple-RUA repo ships tiktoken.model)
  SIMPLE_RUA_SAM3_URL          comma-separated SAM3 server base URLs (default http://127.0.0.1:8100)
  SIMPLE_RUA_HOME              cache and default output folder (default ~/.cache/simple_rua)
  SIMPLE_RUA_LIBERO_PLUS_ROOT  LIBERO-Plus checkout (the folder holding libero/libero/); needed for *_plus tasks
  SIMPLE_RUA_RENDER            CPU renderer of the evaluation: osmesa (default, as in the reported runs) or mesa-egl
                               (Mesa's EGL on the CPU, llvmpipe; for Mesa >= 25.1, which no longer ships OSMesa)
  SIMPLE_RUA_EGL_ENV           optional JSON of environment variables for EGL rendering, e.g. the LD_LIBRARY_PATH
                               and __EGL_VENDOR_LIBRARY_FILENAMES (50_mesa.json) of a Mesa install for mesa-egl
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_LLM_URL = "http://127.0.0.1:30000/v1"
DEFAULT_MODEL = "OneTN/Simple-RUA"
DEFAULT_SAM3_URL = "http://127.0.0.1:8100"


def _env(name: str) -> str:
    return str(os.environ.get(name, "") or "").strip()


def llm_url() -> str:
    return _env("SIMPLE_RUA_LLM_URL") or DEFAULT_LLM_URL


def model_name() -> str:
    return _env("SIMPLE_RUA_MODEL") or DEFAULT_MODEL


def llm_api_key() -> str:
    """The endpoint's bearer token, or "" (the client then sends ``Bearer EMPTY``)."""
    return _env("SIMPLE_RUA_LLM_API_KEY")


def tokenizer_spec() -> str:
    return _env("SIMPLE_RUA_TOKENIZER")


def render_mode() -> str:
    """The evaluation's CPU renderer: "osmesa" (default) or "mesa-egl"."""
    v = _env("SIMPLE_RUA_RENDER").lower()
    return "mesa-egl" if v in ("mesa-egl", "cpu-egl", "egl-cpu") else "osmesa"


def egl_env_file() -> str:
    return _env("SIMPLE_RUA_EGL_ENV")


def apply_cpu_render_env(env: dict[str, str]) -> dict[str, str]:
    """Set CPU rendering in ``env`` (a process environment, changed in place and returned): OSMesa, or Mesa's EGL
    (llvmpipe) with SIMPLE_RUA_RENDER=mesa-egl, whose SIMPLE_RUA_EGL_ENV variables are merged in so that its
    LD_LIBRARY_PATH holds from the start of the process.  Used for episode processes and warm simulator servers."""
    import json

    gl = "egl" if render_mode() == "mesa-egl" else "osmesa"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MUJOCO_GL"] = gl
    env["PYOPENGL_PLATFORM"] = gl
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    if gl == "egl":
        env["GALLIUM_DRIVER"] = "llvmpipe"
        env["MUJOCO_EGL_DEVICE_ID"] = "0"  # Mesa's llvmpipe device (see envs.libero.adapter.MESA_EGL_ENV)
        egl_file = egl_env_file()
        if egl_file and Path(egl_file).is_file():
            for key, val in json.loads(Path(egl_file).read_text(encoding="utf-8")).items():
                old = env.get(key)
                env[key] = f"{val}:{old}" if key == "LD_LIBRARY_PATH" and old else str(val)
    return env


def sam3_urls() -> list[str]:
    raw = _env("SIMPLE_RUA_SAM3_URL") or DEFAULT_SAM3_URL
    return [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]


def home() -> Path:
    return Path(_env("SIMPLE_RUA_HOME") or "~/.cache/simple_rua").expanduser()


def libero_plus_root() -> Path | None:
    raw = _env("SIMPLE_RUA_LIBERO_PLUS_ROOT")
    return Path(raw).expanduser() if raw else None
