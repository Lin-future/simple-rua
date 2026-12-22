#!/usr/bin/env python3
"""High-concurrency stateful sticky TITO rollout proxy for the agent loop -> SGLang Qwen4-35B-A3B.

Usage: ``python -m simple_rua.rl.rollout.tito_proxy --backends http://host:port,... --model-path <hf model dir>
--trace-dir <run>/traces`` (``--model-path`` defaults to ``$TRAIN_MODEL_PATH`` or ``$SIMPLE_RUA_TOKENIZER``).

Accepts standard OpenAI ``POST [/run/<r>/mode/<m>/ep/<ep_id>]/v1/chat/completions``
requests from the unmodified episode runner (``simple_rua.harness.episode``), performs strict
token-in/token-out (TITO) multi-turn splicing via SGLang's native ``POST /generate``
endpoint, parses Qwen4 reasoning + XML tool calls back into OpenAI ChatCompletions
JSON, and writes append-only RL traces + content-addressed PNG images in the format
read by ``simple_rua.rl.dataset``.

Key invariants:
  1. Stateful sticky least-loaded routing per ``ep_id`` (with immediate slot release via
     ``POST /_tito/ep_done``) for maximum RadixAttention / Mamba prefix cache locality.
  2. Strict TITO splicing: for every turn k > 1 with ``tito_exact == True``,
     ``turns[k]["prompt_token_ids"]`` starts with
     ``turns[k-1]["prompt_token_ids"] + turns[k-1]["completion_token_ids"]``.
  3. Default ``--generate-input-mode collapsed_ids`` sends single-pad collapsed
     ``input_ids`` + ``image_data`` + ``return_prompt_token_ids=True`` to SGLang
     ``/generate``, matching SGLang's ``QwenVLImageProcessor`` & ``Qwen4VLProcessor``
     token-space expansion with zero text re-tokenization.
  4. Exact Qwen4 parsing via SGLang's ``ReasoningParser("qwen4")`` and
     ``FunctionCallParser(..., "qwen4")`` (with ``skip_special_tokens=False`` so
     ``</think>`` and ``<tool_call>`` special tokens are preserved).
  5. Thread-safe append-only trace recording to ``<trace_dir>/<ep_id>.tito.jsonl`` and
     deduplicated atomic PNG storage to ``<trace_dir>/images/<sha256>.png``.
"""
from __future__ import annotations

import argparse
import array
import base64
import collections
import concurrent.futures
import hashlib
import io
import json
import logging
import math
import os
import re
import resource
import socket
import struct
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# Prevent OpenMP / BLAS / Rust tokenizers from spawning per-thread pools inside
# ThreadingHTTPServer workers (on 192-core nodes this leaked 20,000+ OS threads!).
for _env_k, _env_v in (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("RAYON_NUM_THREADS", "1"),
    ("TORCH_NUM_THREADS", "1"),
    ("TOKENIZERS_PARALLELISM", "false"),
):
    os.environ.setdefault(_env_k, _env_v)

import httpx

try:
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover - PIL is installed in rollout and test envs
    _PILImage = None

try:
    from sglang.srt.entrypoints.openai.protocol import Tool as _SglangTool
    from sglang.srt.function_call.function_call_parser import (
        FunctionCallParser as _SglangFunctionCallParser,
    )
    from sglang.srt.parser.reasoning_parser import (
        ReasoningParser as _SglangReasoningParser,
    )
except ImportError:
    _SglangTool = None
    _SglangFunctionCallParser = None
    _SglangReasoningParser = None

log = logging.getLogger("sglang_tito_proxy")

EP_RE = re.compile(r"^/run/[^/]+/mode/[^/]+/ep/([^/]+)(/.*)$")
CTX_ERR_RES = (
    re.compile(
        r"maximum context length of (\d+) tokens.*?(\d+) tokens from the input messages",
        re.I | re.S,
    ),
    re.compile(r"input.*?(\d+).*?exceeds.*?context.*?(\d+)", re.I | re.S),
    re.compile(r"max_context_len.*?(\d+).*?input_len.*?(\d+)", re.I | re.S),
)

EFFORT_ALIASES: dict[str, str] = {
    "model_high": "high",
    "qwen4_high": "high",
    "inkling_high": "high",
    "none": "off",
    "no_think": "off",
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "ultra": "xhigh",
    "max": "xhigh",
}
QWEN4_EFFORTS = frozenset({"off", "low", "high", "xhigh"})
ALIAS_MARKERS = tuple(k.encode("ascii") for k in ("model_high", "qwen4_high", "inkling_high"))
_IMAGE_KEYS = ("image", "url", "path", "base64")
_WS = re.compile(r"\s+")
_DATA_URI_RE = re.compile(r"^data:[^;,]+;base64,(.*)$", re.S)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def parse_route_prefix(
    raw_path: str,
    query: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[str | None, str]:
    """Extract ``(ep_id, backend_path)`` from route prefixes and/or headers.

    Supports ``/run/<r>/mode/<m>/ep/<ep_id>/v1/...`` (as well as any order/subset of
    ``/run/<r>``, ``/mode/<m>``, ``/ep/<ep_id>``) and ``X-Episode-Id`` / ``X-RL-Job-Id``.
    """
    m = EP_RE.match(raw_path)
    if m:
        return urllib.parse.unquote(m.group(1)), m.group(2)

    parts = [p for p in (raw_path if raw_path.startswith("/") else "/" + raw_path).split("/") if p]
    idx = 0
    ep_id: str | None = None
    while idx + 1 < len(parts):
        tag, val = parts[idx], urllib.parse.unquote(parts[idx + 1])
        if tag == "mode" and val in ("train", "eval"):
            idx += 2
        elif tag == "run":
            idx += 2
        elif tag == "ep" and ep_id is None:
            ep_id, idx = val, idx + 2
        else:
            break
    rest = "/" + "/".join(parts[idx:]) if idx < len(parts) else "/"
    q = query or {}
    h = {k.lower(): v for k, v in (headers or {}).items()}
    if not ep_id:
        ep_id = (
            h.get("x-episode-id")
            or h.get("x-rl-job-id")
            or q.get("ep_id")
            or q.get("rl_job_id")
            or q.get("job_id")
            or None
        )
    return ep_id, rest


def safe_ep_filename(ep_id: str) -> str:
    """Sanitize ``ep_id`` into a single safe filename stem (no path traversal)."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", ep_id.strip())
    cleaned = cleaned.strip("._") or "episode"
    return cleaned


def normalize_effort_value(raw: Any) -> str:
    """Normalize a reasoning_effort string/number into Qwen4's ``off|low|high|xhigh``."""
    if raw is None:
        return "high"
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if val <= 0.0:
            return "off"
        if val < 1.0 / 3.0:
            return "low"
        if val < 2.0 / 3.0:
            return "high"
        return "xhigh"
    s = str(raw).strip()
    low = s.lower()
    if low in EFFORT_ALIASES:
        return EFFORT_ALIASES[low]
    try:
        val = float(s)
        return normalize_effort_value(val)
    except ValueError:
        pass
    return low if low in QWEN4_EFFORTS else "high"


def resolve_thinking_kwargs(
    body: dict[str, Any],
    *,
    override_effort: str | None = None,
) -> tuple[bool, str, bool]:
    """Return consistent ``(enable_thinking, reasoning_effort, preserve_thinking)``."""
    ctk = body.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    preserve_thinking = bool(ctk.get("preserve_thinking", True))

    raw_enable = ctk.get("enable_thinking")
    raw_effort = (
        override_effort
        if override_effort is not None
        else (
            ctk.get("reasoning_effort")
            if "reasoning_effort" in ctk
            else body.get("reasoning_effort")
        )
    )

    if override_effort is not None:
        effort = normalize_effort_value(override_effort)
        enable_thinking = effort != "off"
        return enable_thinking, effort, preserve_thinking

    if raw_effort is not None:
        effort = normalize_effort_value(raw_effort)
        if raw_enable is False:
            effort = "off"
        enable_thinking = effort != "off"
        return enable_thinking, effort, preserve_thinking

    if raw_enable is False:
        return False, "off", preserve_thinking
    return True, "high", preserve_thinking


def extract_image_refs(
    messages: list[dict[str, Any]],
    *,
    processor: Any = None,
    preserve_thinking: bool = True,
) -> list[str]:
    """Extract all image URIs/refs from ``messages`` in exact template reading order."""
    ordered = messages
    if processor is not None and hasattr(processor, "normalize_messages"):
        try:
            ordered = processor.normalize_messages(
                messages, preserve_thinking=preserve_thinking
            )
        except Exception:
            ordered = messages

    out: list[str] = []
    for m in ordered:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for p in content:
            if not isinstance(p, dict):
                continue
            ptype = p.get("type")
            ref: Any = None
            if ptype == "image_url":
                iu = p.get("image_url")
                ref = iu.get("url") if isinstance(iu, dict) else iu
            elif ptype == "image":
                ref = next((p[k] for k in _IMAGE_KEYS if k in p), None)
            if isinstance(ref, str) and ref:
                out.append(ref)
    return out


def decode_image_ref(ref: str) -> tuple[bytes, str]:
    """Decode an image data URI or raw base64 string into ``(raw_bytes, sglang_uri)``."""
    m = _DATA_URI_RE.match(ref)
    if m:
        raw = base64.b64decode(m.group(1))
        return raw, ref
    if ref.startswith(("http://", "https://", "file://", "/")):
        p = ref[7:] if ref.startswith("file://") else ref
        if os.path.isfile(p):
            return Path(p).read_bytes(), ref
        return ref.encode("utf-8"), ref
    # Assume bare base64 PNG
    raw = base64.b64decode(ref)
    return raw, f"data:image/png;base64,{ref}"


def normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Shallow-normalize messages so ``reasoning`` alias maps to ``reasoning_content``."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        if (
            m.get("role") == "assistant"
            and "reasoning" in m
            and "reasoning_content" not in m
        ):
            nm = dict(m)
            nm["reasoning_content"] = nm.pop("reasoning")
            out.append(nm)
        else:
            out.append(m)
    return out


def fast_msg_hash(
    messages: list[dict[str, Any]],
    url_to_sha: dict[str, str] | None = None,
) -> str:
    """Content hash of ``messages`` replacing large image base64 payloads with sha256."""
    h = hashlib.sha256()

    def _scrub_part(p: Any) -> Any:
        if not isinstance(p, dict):
            return p
        ptype = p.get("type")
        if ptype == "image_url":
            iu = p.get("image_url")
            url = iu.get("url") if isinstance(iu, dict) else iu
            if isinstance(url, str):
                tag = (
                    url_to_sha[url]
                    if url_to_sha and url in url_to_sha
                    else hashlib.sha256(url.encode("utf-8")).hexdigest()
                )
                return {"type": "image_url", "sha": tag}
        elif ptype == "image":
            ref = next((p[k] for k in _IMAGE_KEYS if k in p), None)
            if isinstance(ref, str):
                tag = (
                    url_to_sha[ref]
                    if url_to_sha and ref in url_to_sha
                    else hashlib.sha256(ref.encode("utf-8")).hexdigest()
                )
                return {"type": "image", "sha": tag}
        return p

    scrubbed = []
    for m in messages:
        if not isinstance(m, dict):
            scrubbed.append(m)
            continue
        content = m.get("content")
        if isinstance(content, list):
            nm = dict(m)
            nm["content"] = [_scrub_part(p) for p in content]
            scrubbed.append(nm)
        else:
            scrubbed.append(m)

    h.update(
        json.dumps(
            scrubbed, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    )
    return h.hexdigest()


def last_assistant_index(messages: list[dict[str, Any]]) -> int | None:
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], dict) and messages[i].get("role") == "assistant":
            return i
    return None


def collapse_pads(ids: list[int], pad: int) -> list[int]:
    """Collapse every contiguous run of ``pad`` tokens to a single ``pad``."""
    out: list[int] = []
    for t in ids:
        if t == pad and out and out[-1] == pad:
            continue
        out.append(t)
    return out


def expand_pads(
    collapsed_ids: list[int], pad: int, image_token_counts: list[int]
) -> list[int]:
    """Expand each single ``pad`` token in ``collapsed_ids`` to ``image_token_counts[i]``."""
    if not image_token_counts:
        return list(collapsed_ids)
    out: list[int] = []
    img_idx = 0
    n_imgs = len(image_token_counts)
    for t in collapsed_ids:
        if t == pad:
            if img_idx >= n_imgs:
                raise ValueError(
                    f"More <|image_pad|> tokens than images ({n_imgs})"
                )
            cnt = int(image_token_counts[img_idx])
            out.extend([pad] * cnt)
            img_idx += 1
        else:
            out.append(t)
    if img_idx != n_imgs:
        raise ValueError(
            f"Fewer <|image_pad|> tokens ({img_idx}) than images ({n_imgs})"
        )
    return out


def norm_text(s: str) -> str:
    """Text equality up to whitespace, double quotes, and think/turn-end tags."""
    for tag in ("<think>", "</think>", "<|im_end|>", "<|endoftext|>"):
        s = s.replace(tag, "")
    return _WS.sub("", s).replace('"', "")


def last_index(ids: list[int], value: int) -> int | None:
    try:
        return len(ids) - 1 - ids[::-1].index(value)
    except ValueError:
        return None


def ids_hash(ids: list[int]) -> str:
    return hashlib.sha256(array.array("i", ids).tobytes()).hexdigest()


def assistant_fingerprint(
    content: str | None,
    reasoning: str | None,
    tool_calls: list[dict[str, Any]] | None,
) -> tuple[str, str, tuple[tuple[str, str], ...]]:
    """Canonical fingerprint of an assistant message to verify round-trip identity."""
    norm_calls: list[tuple[str, str]] = []
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args_norm = json.dumps(
                    json.loads(args),
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            except Exception:
                args_norm = args.strip()
        else:
            args_norm = json.dumps(
                args if args is not None else {},
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        norm_calls.append((name, args_norm))
    return (
        (content or "").strip(),
        (reasoning or "").strip(),
        tuple(norm_calls),
    )


class Toks:
    """Special token IDs needed for Qwen4 TITO splicing and stop handling."""

    def __init__(self, tokenizer: Any, model_path: str | None = None) -> None:
        get = tokenizer.convert_tokens_to_ids
        self.im_start: int = int(get("<|im_start|>"))
        self.im_end: int = int(get("<|im_end|>"))
        endoftext = get("<|endoftext|>")
        self.endoftext: int | None = int(endoftext) if endoftext is not None else None
        self.think: int = int(get("<think>"))
        self.think_end: int = int(get("</think>"))
        self.vision_start: int = int(get("<|vision_start|>"))
        vision_end = get("<|vision_end|>")
        self.vision_end: int | None = (
            int(vision_end) if vision_end is not None else None
        )
        self.image_pad: int = int(get("<|image_pad|>"))
        asst = tokenizer.encode("assistant", add_special_tokens=False)
        if not asst:
            raise ValueError("tokenizer failed to encode 'assistant'")
        self.assistant: int = int(asst[0])

        # Stop token IDs: prefer generation_config.json eos_token_id, else [im_end, endoftext]
        stop_ids: list[int] = []
        if model_path:
            gc_path = Path(model_path) / "generation_config.json"
            if gc_path.is_file():
                try:
                    gc = json.loads(gc_path.read_text(encoding="utf-8"))
                    eos = gc.get("eos_token_id")
                    if isinstance(eos, int):
                        stop_ids.append(eos)
                    elif isinstance(eos, list):
                        stop_ids.extend(int(x) for x in eos if isinstance(x, int))
                except Exception:
                    pass
        if not stop_ids:
            eos = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos, int):
                stop_ids.append(eos)
            elif isinstance(eos, list):
                stop_ids.extend(int(x) for x in eos if isinstance(x, int))
        if self.im_end not in stop_ids:
            stop_ids.insert(0, self.im_end)
        if self.endoftext is not None and self.endoftext not in stop_ids:
            stop_ids.append(self.endoftext)
        self.stop_token_ids: list[int] = stop_ids


def canon_mark(canonical_expanded: list[int], T: Toks) -> tuple[int, str] | None:
    """``(start of generation prompt, hash of canonical expanded prefix before it)``."""
    s0 = last_index(canonical_expanded, T.im_start)
    return None if s0 is None else (s0, ids_hash(canonical_expanded[:s0]))


def splice_expanded(
    prev_engine_prompt: list[int],
    prev_comp: list[int],
    prev_mark: tuple[int, str] | None,
    canon_expanded: list[int],
    T: Toks,
    decode_fn: Any,
    *,
    expected_num_images: int,
    assistant_msg: dict[str, Any] | None = None,
    prev_assistant_fp: tuple | None = None,
) -> tuple[list[int] | None, str, dict[str, Any]]:
    """Splice ``prev_engine_prompt + prev_comp (+ im_end) + delta_obs``.

    Safety checks:
      1. Generation prompt exists in ``prev_engine_prompt`` and ``prev_mark`` exists.
      2. Earlier canonical history ``canon_expanded[:cs0]`` matches ``prev_mark`` hash.
      3. Turn header (``<|im_start|> assistant ...``) matches.
      4. Closing ``<|im_end|>`` exists for the re-rendered turn and ``delta_obs`` is non-empty.
      5. No vision tokens inside the assistant turn (neither generated nor re-rendered).
      6. Assistant turn identity check: either exact parsed-reply fingerprint match against
         what this proxy returned on turn k-1, OR ``norm_text`` match of decoded tokens.
      7. Exact image count check on both expanded ``<|vision_start|>`` and collapsed
         ``<|image_pad|>`` counts.
    """
    s0 = last_index(prev_engine_prompt, T.im_start)
    if s0 is None or prev_mark is None:
        return None, "fallback_no_generation_prompt", {}
    cs0, chash = prev_mark
    gp = prev_engine_prompt[s0:]
    info: dict[str, Any] = {"s0": s0, "canon_s0": cs0}
    head = min(len(gp), 4)
    if len(canon_expanded) <= cs0 + head or ids_hash(canon_expanded[:cs0]) != chash:
        return None, "fallback_history_changed", info
    if (
        canon_expanded[cs0 : cs0 + head] != gp[:head]
        or (cs0 + 1 < len(canon_expanded) and canon_expanded[cs0 + 1] != T.assistant)
    ):
        return None, "fallback_turn_header_differs", info
    try:
        end = canon_expanded.index(T.im_end, cs0)
    except ValueError:
        return None, "fallback_no_turn_end", info

    delta_obs = canon_expanded[end + 1 :]
    if not delta_obs:
        return None, "fallback_empty_delta", info

    gen_part = gp[head:] + list(prev_comp)
    ren_part = canon_expanded[cs0 + head : end + 1]
    if (
        T.vision_start in ren_part
        or T.vision_start in gen_part
        or T.image_pad in ren_part
        or T.image_pad in gen_part
    ):
        return None, "fallback_picture_in_turn", info

    # Verify assistant message identity: first try exact parsed fingerprint from our
    # previous response (avoids false prefix breaks on numeric/JSON/malformed-tool-call
    # formatting diffs), else fall back to normalized decoded text comparison.
    fp_matched = False
    if prev_assistant_fp is not None and isinstance(assistant_msg, dict):
        cur_fp = assistant_fingerprint(
            assistant_msg.get("content"),
            assistant_msg.get("reasoning_content") or assistant_msg.get("reasoning"),
            assistant_msg.get("tool_calls"),
        )
        fp_matched = cur_fp == prev_assistant_fp

    if not fp_matched:
        gen_txt = decode_fn(gen_part)
        ren_txt = decode_fn(ren_part)
        if norm_text(gen_txt) != norm_text(ren_txt):
            info["generated"] = gen_txt[-160:]
            info["rendered"] = ren_txt[-160:]
            return None, "fallback_turn_text_differs", info

    comp = list(prev_comp)
    if not comp or comp[-1] != T.im_end:
        comp.append(T.im_end)
        info["im_end_added"] = True

    spliced = list(prev_engine_prompt) + comp + delta_obs

    # Verify exact image count alignment on both vision_start and collapsed image_pad
    n_vs = spliced.count(T.vision_start)
    collapsed = collapse_pads(spliced, T.image_pad)
    n_pads = collapsed.count(T.image_pad)
    if n_vs != expected_num_images or n_pads != expected_num_images:
        info["vision_starts"] = n_vs
        info["collapsed_pads"] = n_pads
        info["expected_images"] = expected_num_images
        return None, "fallback_image_count", info

    info.update(
        end=end,
        rendered_len=len(canon_expanded),
        spliced_len=len(spliced),
        identical=(spliced == canon_expanded),
        fp_matched=fp_matched,
    )
    return spliced, "spliced_exact", info


# ---------------------------------------------------------------------------
# Image CAS + Grid-Token Cache
# ---------------------------------------------------------------------------


class ImageCASStore:
    """Content-addressed PNG store + cached Qwen4 image-pad token count calculator."""

    def __init__(
        self,
        trace_dir: str | Path | None,
        processor: Any,
        *,
        max_url_cache: int = 16384,
    ) -> None:
        self.images_dir: Path | None = (
            Path(trace_dir) / "images" if trace_dir else None
        )
        if self.images_dir is not None:
            self.images_dir.mkdir(parents=True, exist_ok=True)
        self.processor = processor
        self._max_url_cache = max_url_cache
        self._lock = threading.Lock()
        self._img_proc_lock = threading.Lock()
        # url_blake2b -> (raw_sha256, n_tokens, sglang_uri)
        self._url_cache: collections.OrderedDict[str, tuple[str, int, str]] = (
            collections.OrderedDict()
        )
        # raw_sha256 -> n_tokens
        self._sha_tokens: dict[str, int] = {}
        # (width, height) -> n_tokens (Qwen2VLImageProcessor grid_thw depends ONLY on image dimensions!)
        self._dim_tokens: dict[tuple[int, int], int] = {}
        # raw_sha256 -> last monotonic timestamp when target mtime was refreshed
        self._utime_ts: dict[str, float] = {}
        self._saved_shas: set[str] = set()

    @staticmethod
    def _fast_image_size(raw_bytes: bytes) -> tuple[int, int] | None:
        """Extract ``(width, height)`` in <1us from PNG IHDR header (falls back to PIL header read)."""
        if (
            len(raw_bytes) >= 24
            and raw_bytes[:8] == b"\x89PNG\r\n\x1a\n"
            and raw_bytes[12:16] == b"IHDR"
        ):
            w, h = struct.unpack(">II", raw_bytes[16:24])
            if w > 0 and h > 0:
                return int(w), int(h)
        if _PILImage is not None:
            try:
                with _PILImage.open(io.BytesIO(raw_bytes)) as im:
                    w, h = im.size
                if w > 0 and h > 0:
                    return int(w), int(h)
            except Exception:
                return None
        return None

    def _compute_image_tokens(self, raw_bytes: bytes) -> int:
        """Compute exact expanded ``<|image_pad|>`` count for ``raw_bytes``."""
        dims = self._fast_image_size(raw_bytes)
        if dims is not None:
            with self._lock:
                cached = self._dim_tokens.get(dims)
            if cached is not None:
                return cached
        img_proc = getattr(self.processor, "image_processor", None)
        if img_proc is None:
            raise RuntimeError("processor has no image_processor")
        if _PILImage is None:
            raise RuntimeError("Pillow (PIL) is required to process images")
        img = _PILImage.open(io.BytesIO(raw_bytes)).convert("RGB")
        if dims is None:
            dims = (int(img.width), int(img.height))
            with self._lock:
                cached = self._dim_tokens.get(dims)
            if cached is not None:
                return cached
        merge_size = int(getattr(img_proc, "merge_size", 2) or 2)
        with self._img_proc_lock:
            out = img_proc(images=[img])
        grid = out.get("image_grid_thw") if hasattr(out, "get") else getattr(out, "image_grid_thw", None)
        if grid is None:
            raise RuntimeError("image_processor did not return image_grid_thw")
        # Handle torch.Tensor, numpy.ndarray, or nested Python list
        row = grid[0]
        if hasattr(row, "tolist"):
            row = row.tolist()
        t, h, w = int(row[0]), int(row[1]), int(row[2])
        n_toks = (t * h * w) // (merge_size * merge_size)
        if dims is not None:
            with self._lock:
                self._dim_tokens[dims] = n_toks
        return n_toks

    def _save_png_atomic(self, sha: str, raw_bytes: bytes) -> None:
        if self.images_dir is None:
            return
        target = self.images_dir / f"{sha}.png"
        if target.is_file():
            try:
                # Refresh mtime so concurrent DiskGarbageCollector respects png_min_age_s for active images
                os.utime(target, None)
                with self._lock:
                    self._saved_shas.add(sha)
                return
            except OSError:
                # File may have been unlinked concurrently by GC -> fall through to re-materialize
                pass
        tmp = self.images_dir / f".{sha}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp, "wb") as fh:
                fh.write(raw_bytes)
            os.replace(tmp, target)
            with self._lock:
                self._saved_shas.add(sha)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def process_refs(
        self, refs: list[str]
    ) -> tuple[list[str], list[int], list[str], dict[str, str]]:
        """Process image refs in order.

        Returns ``(image_sha256s, token_counts, sglang_image_uris, ref_to_sha)``.
        """
        shas: list[str] = []
        counts: list[int] = []
        sglang_uris: list[str] = []
        ref_to_sha: dict[str, str] = {}

        now_mono = time.monotonic()
        for ref in refs:
            url_key = hashlib.blake2b(ref.encode("utf-8"), digest_size=16).hexdigest()
            with self._lock:
                hit = self._url_cache.get(url_key)
                if hit is not None:
                    self._url_cache.move_to_end(url_key)
                    last_utime = self._utime_ts.get(hit[0], 0.0)
                else:
                    last_utime = 0.0
            if hit is not None:
                raw_sha, n_toks, sgl_uri = hit
                if self.images_dir is not None and (now_mono - last_utime) >= 60.0:
                    target = self.images_dir / f"{raw_sha}.png"
                    need_rewrite = not target.is_file()
                    if not need_rewrite:
                        try:
                            os.utime(target, None)
                        except OSError:
                            need_rewrite = True
                    if need_rewrite:
                        raw_bytes, _ = decode_image_ref(ref)
                        self._save_png_atomic(raw_sha, raw_bytes)
                    with self._lock:
                        self._utime_ts[raw_sha] = now_mono
                shas.append(raw_sha)
                counts.append(n_toks)
                sglang_uris.append(sgl_uri)
                ref_to_sha[ref] = raw_sha
                continue

            raw_bytes, sgl_uri = decode_image_ref(ref)
            raw_sha = hashlib.sha256(raw_bytes).hexdigest()
            self._save_png_atomic(raw_sha, raw_bytes)

            with self._lock:
                n_toks_cached = self._sha_tokens.get(raw_sha)
                self._utime_ts[raw_sha] = now_mono
            if n_toks_cached is None:
                n_toks = self._compute_image_tokens(raw_bytes)
            else:
                n_toks = n_toks_cached

            with self._lock:
                self._sha_tokens[raw_sha] = n_toks
                self._url_cache[url_key] = (raw_sha, n_toks, sgl_uri)
                self._url_cache.move_to_end(url_key)
                while len(self._url_cache) > self._max_url_cache:
                    self._url_cache.popitem(last=False)
                # Bound per-SHA metadata maps for multi-day multi-cam runs
                if len(self._sha_tokens) > 200_000:
                    for k in list(self._sha_tokens.keys())[:25_000]:
                        self._sha_tokens.pop(k, None)
                if len(self._utime_ts) > 200_000:
                    for k in list(self._utime_ts.keys())[:25_000]:
                        self._utime_ts.pop(k, None)
                if len(self._saved_shas) > 200_000:
                    self._saved_shas.clear()

            shas.append(raw_sha)
            counts.append(n_toks)
            sglang_uris.append(sgl_uri)
            ref_to_sha[ref] = raw_sha

        return shas, counts, sglang_uris, ref_to_sha


# ---------------------------------------------------------------------------
# Qwen4 Output Parser (SGLang native + pure-Python fallback for local unit tests)
# ---------------------------------------------------------------------------

_QWEN4_TOOL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_QWEN4_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.S)
_QWEN4_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def _coerce_param_value(raw: str, schema: dict[str, Any] | None) -> Any:
    """Coerce Qwen4 XML parameter text according to JSON schema (fallback parser)."""
    s = raw.strip()
    ptype = (schema or {}).get("type")
    if ptype == "string":
        return raw.strip("\n")
    if ptype in ("integer", "number", "boolean", "array", "object", None):
        try:
            val = json.loads(s)
            if ptype == "integer" and isinstance(val, int) and not isinstance(val, bool):
                return val
            if ptype == "number" and isinstance(val, (int, float)) and not isinstance(val, bool):
                return val
            if ptype == "boolean" and isinstance(val, bool):
                return val
            if ptype in ("array", "object", None):
                return val
        except Exception:
            pass
    return raw.strip("\n")


class Qwen4OutputParser:
    """Parses Qwen4 completion text into ``(reasoning_content, content, tool_calls)``.

    Uses SGLang's ``ReasoningParser("qwen4")`` and ``FunctionCallParser(..., "qwen4")``
    when available (the SGLang environment the proxy runs in), with a faithful
    pure-Python Qwen4 fallback for unit testing without SGLang installed.
    """

    def __init__(self, *, use_sglang: bool = True) -> None:
        self.use_sglang = bool(
            use_sglang
            and _SglangReasoningParser is not None
            and _SglangFunctionCallParser is not None
            and _SglangTool is not None
        )

    def parse(
        self,
        raw_text: str,
        *,
        tools: list[dict[str, Any]] | None,
        enable_thinking: bool,
        tool_choice: Any = "auto",
    ) -> tuple[str | None, str, list[dict[str, Any]]]:
        if self.use_sglang:
            return self._parse_sglang(
                raw_text,
                tools=tools,
                enable_thinking=enable_thinking,
                tool_choice=tool_choice,
            )
        return self._parse_fallback(
            raw_text,
            tools=tools,
            enable_thinking=enable_thinking,
            tool_choice=tool_choice,
        )

    def _parse_sglang(
        self,
        raw_text: str,
        *,
        tools: list[dict[str, Any]] | None,
        enable_thinking: bool,
        tool_choice: Any,
    ) -> tuple[str | None, str, list[dict[str, Any]]]:
        rp = _SglangReasoningParser(
            model_type="qwen4",
            stream_reasoning=False,
            force_reasoning=bool(enable_thinking),
            tool_call_parser_active=bool(tools) and tool_choice != "none",
        )
        reasoning_text, normal_text = rp.parse_non_stream(raw_text)
        reasoning = reasoning_text if reasoning_text else None
        content = normal_text or ""

        tool_calls: list[dict[str, Any]] = []
        if tools and tool_choice != "none":
            tool_objs = [
                _SglangTool.model_validate(t) if isinstance(t, dict) else t
                for t in tools
            ]
            fp = _SglangFunctionCallParser(tool_objs, "qwen4")
            if fp.has_tool_call(content):
                try:
                    content, call_items = fp.parse_non_stream(content)
                    for item in call_items or []:
                        args_str = (
                            item.parameters
                            if isinstance(item.parameters, str)
                            else json.dumps(item.parameters or {}, ensure_ascii=False)
                        )
                        tool_calls.append(
                            {
                                "id": f"call_{uuid.uuid4().hex[:24]}",
                                "type": "function",
                                "function": {
                                    "name": str(item.name or ""),
                                    "arguments": args_str,
                                },
                            }
                        )
                except Exception as exc:
                    log.warning("Qwen4 tool call parsing error: %s", exc)
        return reasoning, content or "", tool_calls

    def _parse_fallback(
        self,
        raw_text: str,
        *,
        tools: list[dict[str, Any]] | None,
        enable_thinking: bool,
        tool_choice: Any,
    ) -> tuple[str | None, str, list[dict[str, Any]]]:
        text = raw_text
        reasoning: str | None = None
        if enable_thinking:
            if text.startswith("<think>"):
                text = text[len("<think>") :]
            r_part, sep, normal = text.partition("</think>")
            if sep:
                reasoning = r_part if r_part else None
                content = normal
            else:
                reasoning = r_part if r_part else None
                content = ""
        else:
            content = text

        tool_calls: list[dict[str, Any]] = []
        if tools and tool_choice != "none" and "<tool_call>" in content:
            tool_schemas: dict[str, dict[str, Any]] = {}
            for t in tools:
                fn = (t.get("function") or {}) if isinstance(t, dict) else {}
                name = fn.get("name")
                if name:
                    tool_schemas[name] = (
                        (fn.get("parameters") or {}).get("properties") or {}
                    )

            kept_chunks: list[str] = []
            pos = 0
            for m in _QWEN4_TOOL_BLOCK_RE.finditer(content):
                kept_chunks.append(content[pos : m.start()])
                pos = m.end()
                fm = _QWEN4_FUNC_RE.search(m.group(1))
                if not fm:
                    continue
                fn_name = fm.group(1).strip()
                props = tool_schemas.get(fn_name, {})
                args: dict[str, Any] = {}
                for pm in _QWEN4_PARAM_RE.finditer(fm.group(2)):
                    k = pm.group(1).strip()
                    args[k] = _coerce_param_value(pm.group(2), props.get(k))
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:24]}",
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                )
            # Drop any trailing unclosed <tool_call> block just like Qwen4Detector
            tail = content[pos:]
            unclosed = tail.find("<tool_call>")
            if unclosed != -1:
                tail = tail[:unclosed]
            kept_chunks.append(tail)
            content = "".join(kept_chunks)
            if tool_calls and content.isspace():
                content = content.lstrip("\n") if content.strip() else ""
        return reasoning, content, tool_calls


# ---------------------------------------------------------------------------
# Sticky Balancer & Per-Episode TITO State Store
# ---------------------------------------------------------------------------


class HighConcThreadingHTTPServer(ThreadingHTTPServer):
    request_queue_size = 512
    allow_reuse_address = True
    daemon_threads = True


class StickyBalancer:
    """Stateful sticky least-loaded backend router with explicit ``ep_done`` release."""

    def __init__(self, backends: list[str], ttl_s: float = 2700.0) -> None:
        if not backends:
            raise ValueError("StickyBalancer requires at least one backend")
        self.backends = [b.rstrip("/") for b in backends]
        self.ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        # ep_id -> (backend_idx, last_seen_monotonic)
        self._ep_map: dict[str, tuple[int, float]] = {}
        self._inflight = [0] * len(self.backends)
        self._total_reqs = [0] * len(self.backends)
        self._total_eps = [0] * len(self.backends)

    def _evict_locked(self, now: float) -> None:
        cutoff = now - self.ttl_s
        stale = [ep for ep, (_, ts) in self._ep_map.items() if ts < cutoff]
        for ep in stale:
            del self._ep_map[ep]

    def _active_ep_counts_locked(self) -> list[int]:
        counts = [0] * len(self.backends)
        for idx, _ in self._ep_map.values():
            counts[idx] += 1
        return counts

    def acquire(self, ep_id: str | None) -> tuple[int, str]:
        now = time.monotonic()
        with self._lock:
            self._evict_locked(now)
            if ep_id is not None:
                hit = self._ep_map.get(ep_id)
                if hit is not None:
                    idx = hit[0]
                    self._ep_map[ep_id] = (idx, now)
                else:
                    active = self._active_ep_counts_locked()
                    idx = min(
                        range(len(self.backends)),
                        key=lambda i: (active[i], self._inflight[i], self._total_eps[i], i),
                    )
                    self._ep_map[ep_id] = (idx, now)
                    self._total_eps[idx] += 1
            else:
                idx = min(
                    range(len(self.backends)),
                    key=lambda i: (self._inflight[i], self._total_reqs[i], i),
                )
            self._inflight[idx] += 1
            self._total_reqs[idx] += 1
            return idx, self.backends[idx]

    def release(self, idx: int) -> None:
        with self._lock:
            self._inflight[idx] = max(0, self._inflight[idx] - 1)

    def ep_done(self, ep_id: str) -> bool:
        """Immediately release ``ep_id``'s sticky backend slot."""
        with self._lock:
            return self._ep_map.pop(ep_id, None) is not None

    def stats(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            self._evict_locked(now)
            active = self._active_ep_counts_locked()
            return {
                "backends": list(self.backends),
                "active_episodes": dict(zip(self.backends, active)),
                "inflight_requests": dict(zip(self.backends, list(self._inflight))),
                "total_episodes": dict(zip(self.backends, list(self._total_eps))),
                "total_requests": dict(zip(self.backends, list(self._total_reqs))),
            }


@dataclass
class TurnState:
    engine_prompt_ids: array.array
    completion_ids: array.array
    canon_mark: tuple[int, str] | None
    num_images: int
    assistant_fp: tuple[str, str, tuple[tuple[str, str], ...]] | None
    ts: float
    approx_bytes: int = 0


class TitoStateStore:
    """Thread-safe LRU + byte-budget store of per-episode turn states + monotonic turn counters."""

    def __init__(
        self,
        max_entries: int = 16384,
        ttl_s: float = 4 * 3600.0,
        max_memory_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.ttl_s = float(ttl_s)
        self.max_memory_bytes = max(0, int(max_memory_bytes))
        self._lock = threading.Lock()
        self._d: collections.OrderedDict[tuple[str, str], TurnState] = (
            collections.OrderedDict()
        )
        self._ep_keys: dict[str, set[tuple[str, str]]] = collections.defaultdict(set)
        self._ep_turns: dict[str, int] = {}
        self._ep_comp_tokens: dict[str, int] = {}
        self._ep_budgets: dict[str, tuple[int, str]] = {}
        self._total_bytes: int = 0
        self._evictions: int = 0

    @staticmethod
    def _estimate_bytes(prompt_arr: array.array, comp_arr: array.array) -> int:
        return len(prompt_arr) * prompt_arr.itemsize + len(comp_arr) * comp_arr.itemsize + 256

    def _remove_key_locked(self, key: tuple[str, str], *, count_eviction: bool = False) -> bool:
        old = self._d.pop(key, None)
        if old is None:
            return False
        self._total_bytes = max(0, self._total_bytes - old.approx_bytes)
        if count_eviction:
            self._evictions += 1
        old_ep = key[0]
        s = self._ep_keys.get(old_ep)
        if s is not None:
            s.discard(key)
            if not s:
                self._ep_keys.pop(old_ep, None)
                if count_eviction:
                    self._ep_budgets.pop(old_ep, None)
        return True

    def _evict_expired_locked(self, now: float) -> None:
        cutoff = now - self.ttl_s
        while self._d:
            oldest_key, oldest_st = next(iter(self._d.items()))
            if oldest_st.ts < cutoff:
                self._remove_key_locked(oldest_key, count_eviction=True)
            else:
                break

    def peek_next_turn(self, ep_id: str | None) -> int:
        if not ep_id:
            return 1
        with self._lock:
            return self._ep_turns.get(ep_id, 0) + 1

    def next_turn(self, ep_id: str | None) -> int:
        if not ep_id:
            return 1
        with self._lock:
            t = self._ep_turns.get(ep_id, 0) + 1
            self._ep_turns[ep_id] = t
            if len(self._ep_turns) > max(8192, self.max_entries):
                oldest = next(iter(self._ep_turns))
                if oldest != ep_id:
                    self._ep_turns.pop(oldest, None)
            return t

    def get_comp_tokens(self, ep_id: str | None) -> int:
        if not ep_id:
            return 0
        with self._lock:
            return int(self._ep_comp_tokens.get(ep_id, 0))

    def add_comp_tokens(self, ep_id: str | None, delta: int) -> int:
        if not ep_id:
            return max(0, int(delta))
        with self._lock:
            total = int(self._ep_comp_tokens.get(ep_id, 0)) + max(0, int(delta))
            self._ep_comp_tokens[ep_id] = total
            if len(self._ep_comp_tokens) > max(8192, self.max_entries):
                oldest = next(iter(self._ep_comp_tokens))
                if oldest != ep_id:
                    self._ep_comp_tokens.pop(oldest, None)
            return total

    def set_episode_budget(
        self, ep_id: str, max_comp_tokens: int, budget_tier: str = ""
    ) -> tuple[int, str]:
        cap = max(0, int(max_comp_tokens))
        tier = str(budget_tier or "").strip() or "custom"
        with self._lock:
            self._ep_budgets[ep_id] = (cap, tier)
            if len(self._ep_budgets) > max(8192, self.max_entries):
                oldest = next(iter(self._ep_budgets))
                if oldest != ep_id:
                    self._ep_budgets.pop(oldest, None)
            return cap, tier

    def get_episode_budget(self, ep_id: str | None) -> tuple[int, str] | None:
        if not ep_id:
            return None
        with self._lock:
            return self._ep_budgets.get(ep_id)

    def active_episode_budgets_count(self) -> int:
        with self._lock:
            return len(self._ep_budgets)

    def put(
        self,
        ep_id: str,
        msg_key: str,
        engine_prompt_ids: list[int],
        completion_ids: list[int],
        mark: tuple[int, str] | None,
        num_images: int,
        assistant_fp: tuple[str, str, tuple[tuple[str, str], ...]] | None,
    ) -> None:
        key = (ep_id, msg_key)
        p_arr = array.array("i", engine_prompt_ids)
        c_arr = array.array("i", completion_ids)
        approx_bytes = self._estimate_bytes(p_arr, c_arr)
        now = time.monotonic()
        st = TurnState(
            engine_prompt_ids=p_arr,
            completion_ids=c_arr,
            canon_mark=mark,
            num_images=int(num_images),
            assistant_fp=assistant_fp,
            ts=now,
            approx_bytes=approx_bytes,
        )
        with self._lock:
            self._evict_expired_locked(now)
            prev = self._d.get(key)
            if prev is not None:
                self._total_bytes = max(0, self._total_bytes - prev.approx_bytes)
            self._d[key] = st
            self._d.move_to_end(key)
            self._ep_keys[ep_id].add(key)
            self._total_bytes += approx_bytes
            while len(self._d) > self.max_entries or (
                self.max_memory_bytes > 0
                and self._total_bytes > self.max_memory_bytes
                and len(self._d) > 1
            ):
                old_key = next(iter(self._d.keys()))
                self._remove_key_locked(old_key, count_eviction=True)

    def get(self, ep_id: str, msg_key: str) -> tuple[list[int], list[int], tuple[int, str] | None, int, Any] | None:
        key = (ep_id, msg_key)
        now = time.monotonic()
        with self._lock:
            st = self._d.get(key)
            if st is None:
                return None
            if now - st.ts > self.ttl_s:
                self._remove_key_locked(key, count_eviction=True)
                return None
            self._d.move_to_end(key)
            return (
                list(st.engine_prompt_ids),
                list(st.completion_ids),
                st.canon_mark,
                st.num_images,
                st.assistant_fp,
            )

    def clear_episode(self, ep_id: str) -> int:
        with self._lock:
            keys = list(self._ep_keys.pop(ep_id, set()))
            for k in keys:
                old = self._d.pop(k, None)
                if old is not None:
                    self._total_bytes = max(0, self._total_bytes - old.approx_bytes)
            self._ep_turns.pop(ep_id, None)
            self._ep_comp_tokens.pop(ep_id, None)
            self._ep_budgets.pop(ep_id, None)
            return len(keys)

    @property
    def memory_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    def __len__(self) -> int:
        with self._lock:
            return len(self._d)


# ---------------------------------------------------------------------------
# Passthrough body helpers (ported from an earlier rollout proxy)
# ---------------------------------------------------------------------------


def _clamp_req_max_tokens(
    req_body: bytes, resp_body: bytes
) -> tuple[bytes, int, int, int] | None:
    msg = resp_body.decode("utf-8", errors="ignore")
    ctx_len = in_toks = 0
    for rx in CTX_ERR_RES:
        m = rx.search(msg)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            ctx_len, in_toks = (a, b) if a > b else (b, a)
            break
    if ctx_len <= 0 or in_toks <= 0:
        return None
    avail = ctx_len - in_toks - 64
    if avail < 1:
        return None
    try:
        obj = json.loads(req_body)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    changed = False
    for key in ("max_tokens", "max_completion_tokens"):
        if key in obj and isinstance(obj[key], int) and obj[key] > avail:
            obj[key] = avail
            changed = True
    if not changed:
        return None
    return (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        avail,
        in_toks,
        ctx_len,
    )


def _normalize_passthrough_body(
    req_body: bytes,
    *,
    override_effort: str | None,
    override_temperature: float | None,
    override_top_p: float | None,
    override_top_k: int | None,
) -> bytes:
    if not req_body:
        return req_body
    needs = (
        override_effort is not None
        or override_temperature is not None
        or override_top_p is not None
        or override_top_k is not None
    )
    if not needs:
        head = req_body[:4096]
        tail = req_body[-4096:] if len(req_body) > 4096 else b""
        if not any(m in head or m in tail for m in ALIAS_MARKERS):
            return req_body
    try:
        obj = json.loads(req_body)
    except Exception:
        return req_body
    if not isinstance(obj, dict):
        return req_body
    changed = False
    enable_thinking, effort, _ = resolve_thinking_kwargs(
        obj, override_effort=override_effort
    )
    ctk = dict(obj.get("chat_template_kwargs") or {})
    if ctk.get("reasoning_effort") != effort or ctk.get("enable_thinking") != enable_thinking:
        ctk["reasoning_effort"] = effort
        ctk["enable_thinking"] = enable_thinking
        obj["chat_template_kwargs"] = ctk
        changed = True
    if override_temperature is not None and obj.get("temperature") != override_temperature:
        obj["temperature"] = float(override_temperature)
        changed = True
    if override_top_p is not None and obj.get("top_p") != override_top_p:
        obj["top_p"] = float(override_top_p)
        changed = True
    if override_top_k is not None and obj.get("top_k") != override_top_k:
        obj["top_k"] = int(override_top_k)
        changed = True
    if not changed:
        return req_body
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# Core TITO Proxy Engine
# ---------------------------------------------------------------------------


class TitoProxyEngine:
    """Stateful TITO + Sticky Routing engine backing the HTTP server."""

    def __init__(
        self,
        backends: list[str],
        *,
        processor: Any = None,
        model_path: str | None = None,
        trace_dir: str | Path | None = None,
        mode: str = "tito",
        generate_input_mode: str = "collapsed_ids",
        context_length: int = 0,
        top_logprobs_num: int = 4,
        override_effort: str | None = None,
        override_temperature: float | None = None,
        override_top_p: float | None = None,
        override_top_k: int | None = None,
        ep_ttl: float = 2700.0,
        max_states: int = 16384,
        max_state_mb: float = 256.0,
        policy_version: int = 0,
        request_timeout: float = 600.0,
        connect_timeout: float = 10.0,
        read_timeout: float | None = None,
        write_timeout: float = 30.0,
        pool_timeout: float = 30.0,
        turn1_max_tokens: int = 16384,
        turn2_max_tokens: int = 8192,
        episode_max_comp_tokens: int = 65536,
        admin_api_key: str | None = None,
        peer_proxies: list[str] | None = None,
        client: httpx.Client | None = None,
        output_parser: Qwen4OutputParser | None = None,
    ) -> None:
        if mode not in ("tito", "passthrough"):
            raise ValueError(f"Unsupported mode: {mode}")
        if generate_input_mode not in (
            "collapsed_ids",
            "expanded_ids",
            "text_turn1_collapsed_ids",
        ):
            raise ValueError(f"Unsupported generate_input_mode: {generate_input_mode}")

        self.mode = mode
        self.generate_input_mode = generate_input_mode
        self.model_path = model_path
        self.trace_dir = Path(trace_dir) if trace_dir else None
        if self.trace_dir is not None:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.top_logprobs_num = int(top_logprobs_num)
        self.override_effort = override_effort
        self.override_temperature = override_temperature
        self.override_top_p = override_top_p
        self.override_top_k = override_top_k
        self.turn1_max_tokens = max(0, int(turn1_max_tokens))
        self.turn2_max_tokens = max(0, int(turn2_max_tokens))
        self.episode_max_comp_tokens = max(0, int(episode_max_comp_tokens))
        self.request_timeout = float(request_timeout)
        self.connect_timeout = max(0.1, float(connect_timeout))
        self.read_timeout = max(0.1, float(read_timeout if read_timeout is not None else request_timeout))
        self.write_timeout = max(0.1, float(write_timeout))
        self.pool_timeout = max(0.1, float(pool_timeout))
        self.upstream_timeout = httpx.Timeout(
            connect=self.connect_timeout,
            read=self.read_timeout,
            write=self.write_timeout,
            pool=self.pool_timeout,
        )
        self.admin_api_key: str = (
            os.environ.get("SGLANG_ADMIN_API_KEY", "")
            if admin_api_key is None
            else str(admin_api_key)
        ).strip()
        self.peer_proxies: list[str] = [
            p.strip().rstrip("/") for p in (peer_proxies or []) if p and p.strip()
        ]
        self._abort_timeout = httpx.Timeout(connect=2.0, read=5.0, write=2.0, pool=2.0)

        self.balancer = StickyBalancer(backends, ttl_s=ep_ttl)
        if client is None:
            limits = httpx.Limits(max_connections=1536, max_keepalive_connections=512)
            self.client = httpx.Client(
                limits=limits,
                timeout=self.upstream_timeout,
                trust_env=False,
            )
            self._owns_client = True
        else:
            self.client = client
            self._owns_client = False

        self.processor = processor
        self.tokenizer: Any = None
        self.toks: Toks | None = None
        self.image_cas: ImageCASStore | None = None
        if self.mode == "tito":
            if self.processor is None:
                if not model_path:
                    raise ValueError("--model-path is required in tito mode")
                from transformers import AutoProcessor

                self.processor = AutoProcessor.from_pretrained(
                    model_path, trust_remote_code=True
                )
            self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
            self.toks = Toks(self.tokenizer, model_path=model_path)
            self.image_cas = ImageCASStore(self.trace_dir, self.processor)

        self.output_parser = output_parser or Qwen4OutputParser()
        max_state_bytes = max(0, int(float(max_state_mb) * 1024 * 1024))
        self.state_store = TitoStateStore(
            max_entries=max_states,
            ttl_s=max(ep_ttl, 3600.0),
            max_memory_bytes=max_state_bytes,
        )

        self._context_length: int | None = int(context_length) if context_length > 0 else None
        self._ctx_checked_at: float = 0.0
        self._ctx_lock = threading.Lock()

        self._ep_locks_guard = threading.Lock()
        self._ep_locks: dict[str, threading.Lock] = {}

        self._inflight_lock = threading.Lock()
        # ep_id -> {rid: (backend_url, fallback_auth_header)}
        self._inflight_rids: dict[str, dict[str, tuple[str, str | None]]] = {}
        self._aborted_rids: set[str] = set()
        self._ep_done_gen: dict[str, int] = {}
        self._closed: bool = False
        self._abort_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=16, thread_name_prefix="tito-abort"
        )

        self._stats_lock = threading.Lock()
        self._policy_version: int = int(policy_version)
        self._tito_exact_count: int = 0
        self._tito_fallback_count: int = 0
        self._tito_reason_counts: collections.Counter[str] = collections.Counter()
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._total_cached_tokens: int = 0
        self._abort_requested_count: int = 0
        self._abort_succeeded_count: int = 0
        self._abort_failed_count: int = 0
        self._turn_cap_clamped_count: int = 0
        self._episode_comp_cap_clamped_count: int = 0
        self._episode_comp_cap_hits: int = 0
        self._episode_budgets_registered: collections.Counter[str] = collections.Counter()
        self._budget_tier_requests: collections.Counter[str] = collections.Counter()
        self._budget_tier_cap_hits: collections.Counter[str] = collections.Counter()

    def close(self) -> None:
        with self._inflight_lock:
            self._closed = True
        self._abort_executor.shutdown(wait=True, cancel_futures=False)
        if self._owns_client:
            self.client.close()

    # -- Active rid tracking & SGLang /abort_request -------------------------

    def _get_ep_done_gen(self, ep_id: str | None) -> int:
        if not ep_id:
            return 0
        with self._inflight_lock:
            return self._ep_done_gen.get(ep_id, 0)

    def _register_inflight_rid(
        self,
        ep_id: str | None,
        rid: str,
        backend: str,
        auth_header: str | None,
        ep_gen: int,
    ) -> bool:
        with self._inflight_lock:
            if ep_id:
                if self._ep_done_gen.get(ep_id, 0) != ep_gen:
                    return False
                self._inflight_rids.setdefault(ep_id, {})[rid] = (backend, auth_header)
            return True

    def _unregister_inflight_rid(
        self, ep_id: str | None, rid: str, ep_gen: int
    ) -> bool:
        with self._inflight_lock:
            if ep_id:
                ep_map = self._inflight_rids.get(ep_id)
                if ep_map is not None:
                    ep_map.pop(rid, None)
                    if not ep_map:
                        self._inflight_rids.pop(ep_id, None)
            was_aborted = (rid in self._aborted_rids) or (
                bool(ep_id) and self._ep_done_gen.get(ep_id, 0) != ep_gen
            )
            self._aborted_rids.discard(rid)
            return was_aborted

    def _submit_abort_request(
        self, backend: str, rid: str, fallback_auth: str | None = None
    ) -> bool:
        # Guard against empty rid: SGLang AbortReq.matches uses rid.startswith(self.rid).
        if not backend or not rid:
            return False
        with self._inflight_lock:
            if self._closed:
                return False
        with self._stats_lock:
            self._abort_requested_count += 1
        try:
            self._abort_executor.submit(
                self._send_abort_request, backend, rid, fallback_auth
            )
            return True
        except RuntimeError:
            with self._stats_lock:
                self._abort_failed_count += 1
            return False

    def _send_abort_request(
        self, backend: str, rid: str, fallback_auth: str | None = None
    ) -> None:
        hdrs = {"Content-Type": "application/json"}
        if self.admin_api_key:
            hdrs["Authorization"] = f"Bearer {self.admin_api_key}"
        elif fallback_auth:
            hdrs["Authorization"] = fallback_auth
        url = backend.rstrip("/") + "/abort_request"
        payload = json.dumps({"rid": rid, "abort_all": False}).encode("utf-8")
        try:
            resp = self.client.post(
                url,
                content=payload,
                headers=hdrs,
                timeout=self._abort_timeout,
            )
            if 200 <= resp.status_code < 300:
                with self._stats_lock:
                    self._abort_succeeded_count += 1
            else:
                with self._stats_lock:
                    self._abort_failed_count += 1
                log.warning(
                    "abort_request non-2xx backend=%s rid=%s status=%d body=%s",
                    backend,
                    rid,
                    resp.status_code,
                    resp.text[:200],
                )
        except Exception as exc:
            with self._stats_lock:
                self._abort_failed_count += 1
            log.warning(
                "abort_request error backend=%s rid=%s: %s",
                backend,
                rid,
                exc,
            )

    # -- Control & telemetry -------------------------------------------------

    def set_policy_version(self, version: int) -> int:
        with self._stats_lock:
            self._policy_version = int(version)
            return self._policy_version

    def set_policy_version_with_peers(
        self, version: int, *, fanout: bool = True
    ) -> tuple[bool, dict[str, Any]]:
        """Update local policy_version and fan out synchronously to peer shards (fail-closed)."""
        new_ver = self.set_policy_version(version)
        if not fanout or not self.peer_proxies:
            return True, {"ok": True, "policy_version": new_ver}
        peer_results: dict[str, Any] = {}
        all_ok = True
        payload = json.dumps({"policy_version": new_ver}).encode("utf-8")
        hdrs = {"Content-Type": "application/json"}
        for peer in self.peer_proxies:
            try:
                r = self.client.post(
                    f"{peer}/_tito/set_policy_version?no_fanout=1",
                    content=payload,
                    headers=hdrs,
                    timeout=self._abort_timeout,
                )
                p_ok = 200 <= r.status_code < 300
                peer_results[peer] = {"ok": p_ok, "status_code": r.status_code}
                if not p_ok:
                    all_ok = False
            except Exception as exc:
                all_ok = False
                peer_results[peer] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return all_ok, {
            "ok": all_ok,
            "policy_version": new_ver,
            "peers": peer_results,
        }

    def get_policy_version(self) -> int:
        with self._stats_lock:
            return self._policy_version

    def set_episode_budget(
        self, ep_id: str, max_comp_tokens: int, budget_tier: str = ""
    ) -> dict[str, Any]:
        ep_s = str(ep_id or "").strip()
        if not ep_s:
            raise ValueError("missing ep_id")
        cap = int(max_comp_tokens)
        if cap < 0:
            raise ValueError(f"max_comp_tokens must be >= 0, got {cap}")
        tier = str(budget_tier or "").strip() or "custom"
        saved_cap, saved_tier = self.state_store.set_episode_budget(ep_s, cap, tier)
        with self._stats_lock:
            self._episode_budgets_registered[saved_tier] += 1
        return {
            "ok": True,
            "ep_id": ep_s,
            "max_comp_tokens": saved_cap,
            "budget_tier": saved_tier,
        }

    def ep_done(self, ep_id: str) -> dict[str, Any]:
        with self._inflight_lock:
            self._ep_done_gen[ep_id] = self._ep_done_gen.get(ep_id, 0) + 1
            if len(self._ep_done_gen) > 8192:
                oldest = next(iter(self._ep_done_gen))
                self._ep_done_gen.pop(oldest, None)
            active = self._inflight_rids.pop(ep_id, {})
            for r_id in active:
                self._aborted_rids.add(r_id)
        released = self.balancer.ep_done(ep_id)
        cleared_states = self.state_store.clear_episode(ep_id)
        with self._ep_locks_guard:
            lock = self._ep_locks.get(ep_id)
            if lock is not None and not lock.locked():
                self._ep_locks.pop(ep_id, None)
        aborted_rids: list[str] = []
        for r_id, (backend_url, fallback_auth) in active.items():
            if self._submit_abort_request(backend_url, r_id, fallback_auth):
                aborted_rids.append(r_id)
        return {
            "ok": True,
            "ep_id": ep_id,
            "released": released,
            "cleared_states": cleared_states,
            "aborted_rids": aborted_rids,
        }

    def stats(self) -> dict[str, Any]:
        bstats = self.balancer.stats()
        with self._inflight_lock:
            inflight_rids = sum(len(v) for v in self._inflight_rids.values())
        with self._stats_lock:
            total_pt = self._total_prompt_tokens
            total_ct = self._total_completion_tokens
            total_cached = self._total_cached_tokens
            hit_rate = (total_cached / total_pt) if total_pt > 0 else 0.0
            return {
                "ok": True,
                "mode": self.mode,
                "generate_input_mode": self.generate_input_mode,
                **bstats,
                "policy_version": self._policy_version,
                "tito_exact_count": self._tito_exact_count,
                "tito_fallback_count": self._tito_fallback_count,
                "tito_reason_counts": dict(self._tito_reason_counts),
                "total_prompt_tokens": total_pt,
                "total_completion_tokens": total_ct,
                "total_cached_tokens": total_cached,
                "prefix_cache_hit_rate": round(hit_rate, 6),
                "active_tito_states": len(self.state_store),
                "tito_state_bytes": self.state_store.memory_bytes,
                "tito_state_evictions": self.state_store.evictions,
                "max_tito_states": self.state_store.max_entries,
                "max_tito_state_bytes": self.state_store.max_memory_bytes,
                "inflight_rids": inflight_rids,
                "abort_requested_count": self._abort_requested_count,
                "abort_succeeded_count": self._abort_succeeded_count,
                "abort_failed_count": self._abort_failed_count,
                "admin_api_key_configured": bool(self.admin_api_key),
                "turn1_max_tokens": self.turn1_max_tokens,
                "turn2_max_tokens": self.turn2_max_tokens,
                "episode_max_comp_tokens": self.episode_max_comp_tokens,
                "turn_cap_clamped_count": self._turn_cap_clamped_count,
                "episode_comp_cap_clamped_count": self._episode_comp_cap_clamped_count,
                "episode_comp_cap_hits": self._episode_comp_cap_hits,
                "active_episode_budgets": self.state_store.active_episode_budgets_count(),
                "episode_budgets_registered": dict(self._episode_budgets_registered),
                "budget_tier_requests": dict(self._budget_tier_requests),
                "budget_tier_cap_hits": dict(self._budget_tier_cap_hits),
                "upstream_timeout": {
                    "connect": self.connect_timeout,
                    "read": self.read_timeout,
                    "write": self.write_timeout,
                    "pool": self.pool_timeout,
                },
                "context_length": self._context_length,
                "top_logprobs_num": self.top_logprobs_num,
            }

    def _get_ep_lock(self, ep_id: str | None) -> threading.Lock | None:
        if not ep_id:
            return None
        with self._ep_locks_guard:
            lock = self._ep_locks.get(ep_id)
            if lock is None:
                lock = threading.Lock()
                self._ep_locks[ep_id] = lock
            return lock

    def get_context_length(self, backend: str) -> int:
        if self._context_length is not None:
            return self._context_length
        now = time.monotonic()
        with self._ctx_lock:
            if self._context_length is not None:
                return self._context_length
            if now - self._ctx_checked_at < 30.0:
                return 65536
            self._ctx_checked_at = now
        detected: int | None = None
        for path in ("/v1/models", "/get_model_info"):
            try:
                r = self.client.get(backend.rstrip("/") + path, timeout=5.0)
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, dict):
                        if path == "/v1/models":
                            vals = [
                                int(m["max_model_len"])
                                for m in (data.get("data") or [])
                                if isinstance(m, dict) and m.get("max_model_len")
                            ]
                            if vals:
                                detected = max(vals)
                                break
                        else:
                            for k in ("max_req_input_len", "context_len", "max_model_len"):
                                if data.get(k):
                                    detected = int(data[k])
                                    break
                            if detected:
                                break
            except Exception:
                continue
        if detected is not None and detected > 0:
            with self._ctx_lock:
                self._context_length = detected
            return detected
        return 65536

    # -- Tokenization & Logprob Extraction -----------------------------------

    def _decode_ids(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def _render_canonical(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        enable_thinking: bool,
        effort: str,
        preserve_thinking: bool,
        add_generation_prompt: bool = True,
    ) -> tuple[list[int], str | None]:
        """Compute canonical collapsed ``input_ids`` (and optional rendered text)."""
        norm_msgs = normalize_messages_for_template(messages)
        tpl_kwargs: dict[str, Any] = {
            "enable_thinking": enable_thinking,
            "reasoning_effort": effort,
            "preserve_thinking": preserve_thinking,
        }
        try:
            collapsed = self.processor.apply_chat_template(
                norm_msgs,
                tools=tools if tools else None,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                return_dict=False,
                **tpl_kwargs,
            )
        except TypeError:
            # Fallback for non-Qwen4 / mock processors that don't accept all kwargs
            collapsed = self.processor.apply_chat_template(
                norm_msgs,
                tools=tools if tools else None,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
        if hasattr(collapsed, "tolist"):
            collapsed = collapsed.tolist()
        if collapsed and isinstance(collapsed[0], list):
            collapsed = collapsed[0]
        collapsed_ids = [int(x) for x in collapsed]

        rendered_text: str | None = None
        if self.generate_input_mode == "text_turn1_collapsed_ids":
            try:
                rendered_text = self.processor.apply_chat_template(
                    norm_msgs,
                    tools=tools if tools else None,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    **tpl_kwargs,
                )
            except TypeError:
                rendered_text = self.processor.apply_chat_template(
                    norm_msgs,
                    tools=tools if tools else None,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
        return collapsed_ids, rendered_text

    @staticmethod
    def _parse_finite_logprob(val: Any) -> float | None:
        """Parse a finite float logprob; return None for missing/None/bool/NaN/Inf (fail-closed)."""
        if val is None or isinstance(val, bool):
            return None
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    @staticmethod
    def _extract_completion_logprobs(
        gen_resp: dict[str, Any],
        *,
        top_logprobs_num: int = 4,
    ) -> tuple[list[int], list[float | None], list[list[int]], list[list[float]], bool]:
        """Extract aligned completion token IDs, logprobs, top-k logprobs, and ``logprobs_valid``.

        FAIL-CLOSED: NEVER silently fill ``0.0`` when a completion token lacks a finite float
        logprob! Instead records ``None`` at missing positions and sets ``logprobs_valid=False``.
        When ``top_logprobs_num <= 0``, skips per-token top-k unpacking and returns ``n`` empty
        ``[]`` rows so ``len(comp_ids) == len(topk_ids)`` holds and
        ``tito_dataset._extract_turn_topk`` cleanly yields ``(None, None)``.
        """
        meta = gen_resp.get("meta_info") or {}
        raw_otl = meta.get("output_token_logprobs")
        if not isinstance(raw_otl, list):
            raw_otl = []
        raw_top = meta.get("output_top_logprobs")
        if not isinstance(raw_top, list):
            raw_top = []

        raw_output_ids = gen_resp.get("output_ids")
        if raw_output_ids is not None:
            comp_ids = [int(x) for x in raw_output_ids]
        elif raw_otl:
            comp_ids = [int(item[1]) for item in raw_otl if isinstance(item, (list, tuple)) and len(item) >= 2]
        else:
            comp_ids = []

        n = len(comp_ids)
        logprobs_valid = (len(raw_otl) == n) if n > 0 else True
        comp_lps: list[float | None] = []
        for i in range(n):
            raw_val: Any = None
            if i < len(raw_otl) and isinstance(raw_otl[i], (list, tuple)) and len(raw_otl[i]) >= 1:
                raw_val = raw_otl[i][0]
            lp = TitoProxyEngine._parse_finite_logprob(raw_val)
            if lp is None:
                logprobs_valid = False
            comp_lps.append(lp)

        if int(top_logprobs_num) <= 0 or not logprobs_valid:
            return comp_ids, comp_lps, [[] for _ in range(n)], [[] for _ in range(n)], logprobs_valid

        topk_ids: list[list[int]] = []
        topk_lps: list[list[float]] = []
        for i in range(n):
            pos = raw_top[i] if i < len(raw_top) else None
            if isinstance(pos, list) and pos:
                ids_row: list[int] = []
                lps_row: list[float] = []
                for entry in pos:
                    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                        k_lp = TitoProxyEngine._parse_finite_logprob(entry[0])
                        if k_lp is not None:
                            lps_row.append(k_lp)
                            ids_row.append(int(entry[1]))
                if ids_row:
                    topk_ids.append(ids_row)
                    topk_lps.append(lps_row)
                else:
                    topk_ids.append([])
                    topk_lps.append([])
            elif comp_lps[i] is not None:
                topk_ids.append([comp_ids[i]])
                topk_lps.append([float(comp_lps[i])])
            else:
                topk_ids.append([])
                topk_lps.append([])

        # Guarantee uniform top-k width across all tokens in the turn (never emit ragged rows)
        if topk_ids:
            w0 = len(topk_ids[0])
            if w0 == 0 or any(len(r) != w0 for r in topk_ids):
                topk_ids = [[] for _ in range(n)]
                topk_lps = [[] for _ in range(n)]

        return comp_ids, comp_lps, topk_ids, topk_lps, logprobs_valid

    def _build_openai_logprobs(
        self,
        comp_ids: list[int],
        comp_lps: list[float | None],
        topk_ids: list[list[int]],
        topk_lps: list[list[float]],
        *,
        req_top_logprobs: int,
    ) -> dict[str, Any]:
        content_items = []
        for i, tid in enumerate(comp_ids):
            tok_str = self._decode_ids([tid], skip_special_tokens=False)
            top_entries = []
            if req_top_logprobs > 0:
                for k_tid, k_lp in zip(
                    topk_ids[i][:req_top_logprobs], topk_lps[i][:req_top_logprobs]
                ):
                    top_entries.append(
                        {
                            "token": self._decode_ids([k_tid], skip_special_tokens=False),
                            "logprob": k_lp,
                            "bytes": None,
                        }
                    )
            content_items.append(
                {
                    "token": tok_str,
                    "logprob": comp_lps[i],
                    "bytes": None,
                    "top_logprobs": top_entries,
                }
            )
        return {"content": content_items}

    def _write_trace(self, ep_id: str | None, record: dict[str, Any]) -> None:
        if self.trace_dir is None or not ep_id:
            return
        path = self.trace_dir / f"{safe_ep_filename(ep_id)}.tito.jsonl"
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()

    def _record_stats(
        self,
        *,
        tito_exact: bool,
        tito_reason: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int,
        budget_tier: str = "default",
    ) -> None:
        with self._stats_lock:
            if tito_exact:
                self._tito_exact_count += 1
            else:
                self._tito_fallback_count += 1
            self._tito_reason_counts[tito_reason] += 1
            self._total_prompt_tokens += int(prompt_tokens)
            self._total_completion_tokens += int(completion_tokens)
            self._total_cached_tokens += int(cached_tokens)
            self._budget_tier_requests[str(budget_tier or "default")] += 1

    # -- Main Chat Handling --------------------------------------------------

    def handle_chat_tito(
        self,
        req_body: bytes,
        *,
        ep_id: str | None,
        backend: str,
        headers: dict[str, str],
    ) -> tuple[int, bytes, str]:
        """Execute a ``/v1/chat/completions`` turn via strict TITO + SGLang ``/generate``."""
        t0 = time.monotonic()
        try:
            body = json.loads(req_body)
        except Exception as exc:
            err = json.dumps({"error": f"invalid_json: {exc}"}).encode("utf-8")
            return 400, err, "application/json"
        if not isinstance(body, dict):
            return 400, b'{"error":"request body must be a JSON object"}', "application/json"

        ep_gen = self._get_ep_done_gen(ep_id)
        ep_lock = self._get_ep_lock(ep_id)
        if ep_lock is not None:
            ep_lock.acquire()
        try:
            return self._handle_chat_tito_locked(
                body,
                ep_id=ep_id,
                backend=backend,
                headers=headers,
                t0=t0,
                ep_gen=ep_gen,
            )
        finally:
            if ep_lock is not None:
                ep_lock.release()
                if ep_id and self._get_ep_done_gen(ep_id) != ep_gen:
                    with self._ep_locks_guard:
                        if self._ep_locks.get(ep_id) is ep_lock and not ep_lock.locked():
                            self._ep_locks.pop(ep_id, None)

    def _handle_chat_tito_locked(
        self,
        body: dict[str, Any],
        *,
        ep_id: str | None,
        backend: str,
        headers: dict[str, str],
        t0: float,
        ep_gen: int = 0,
    ) -> tuple[int, bytes, str]:
        assert self.toks is not None and self.image_cas is not None
        T = self.toks
        policy_version_before = self.get_policy_version()

        messages = body.get("messages") or []
        tools = body.get("tools") or []
        tool_choice = body.get("tool_choice", "auto")
        model = str(body.get("model") or "")
        add_generation_prompt = bool(body.get("add_generation_prompt", True))
        continue_final_message = bool(body.get("continue_final_message", False))

        enable_thinking, effort, preserve_thinking = resolve_thinking_kwargs(
            body, override_effort=self.override_effort
        )

        # 1. Extract images in exact template order, compute sha256, CAS-save PNGs, get grid token counts
        img_refs = extract_image_refs(
            messages, processor=self.processor, preserve_thinking=preserve_thinking
        )
        image_sha256s, image_tok_counts, sglang_image_uris, ref_to_sha = (
            self.image_cas.process_refs(img_refs)
        )

        # 2. Canonical collapsed + expanded tokenization
        canon_collapsed, rendered_text = self._render_canonical(
            messages,
            tools,
            enable_thinking=enable_thinking,
            effort=effort,
            preserve_thinking=preserve_thinking,
            add_generation_prompt=add_generation_prompt and not continue_final_message,
        )
        canon_expanded = expand_pads(canon_collapsed, T.image_pad, image_tok_counts)
        cur_canon_mark = canon_mark(canon_expanded, T)

        # 3. Decide Turn 1 vs Multi-Turn Splice vs Fallback
        last_asst = last_assistant_index(messages)
        tito_exact = True
        tito_reason = "turn1"
        send_expanded = canon_expanded
        prev_expected_prefix: list[int] | None = None

        if continue_final_message or not add_generation_prompt:
            tito_exact = False
            tito_reason = "fallback_continuation"
        elif int(body.get("n") or 1) != 1:
            tito_exact = False
            tito_reason = "fallback_unsupported_n"
        elif last_asst is None:
            tito_exact = True
            tito_reason = "turn1"
        elif not ep_id:
            tito_exact = False
            tito_reason = "fallback_no_ep_id"
        else:
            prev_key = fast_msg_hash(messages[:last_asst], url_to_sha=ref_to_sha)
            prev = self.state_store.get(ep_id, prev_key)
            if prev is None:
                tito_exact = False
                tito_reason = "fallback_no_state"
            else:
                prev_prompt, prev_comp, prev_mark, _prev_n_imgs, prev_fp = prev
                spliced, reason, _info = splice_expanded(
                    prev_prompt,
                    prev_comp,
                    prev_mark,
                    canon_expanded,
                    T,
                    self._decode_ids,
                    expected_num_images=len(image_sha256s),
                    assistant_msg=messages[last_asst],
                    prev_assistant_fp=prev_fp,
                )
                if spliced is not None:
                    send_expanded = spliced
                    tito_exact = True
                    tito_reason = reason
                    prev_expected_prefix = list(prev_prompt) + list(prev_comp)
                else:
                    tito_exact = False
                    tito_reason = reason

        send_collapsed = collapse_pads(send_expanded, T.image_pad)

        # 4. Sampling params + asymmetric per-turn cap + episode completion budget + context clamp
        ctx_len = self.get_context_length(backend)
        req_max_tokens = body.get("max_tokens")
        if req_max_tokens is None:
            req_max_tokens = body.get("max_completion_tokens")
        if req_max_tokens is None:
            req_max_tokens = 8192
        req_max_tokens = int(req_max_tokens)

        # Asymmetric per-turn cap: protect Turn-1 xhigh planning (--turn1-max-tokens)
        # while capping Turn-2+ rambling (--turn2-max-tokens) with ZERO edits to the agent loop.
        # Key solely off `last_asst is None` (no prior assistant message in `messages`) so
        # transient Turn-1 upstream 5xx/timeout retries ALWAYS preserve the 16384 budget.
        is_turn1 = last_asst is None
        turn_cap = self.turn1_max_tokens if is_turn1 else self.turn2_max_tokens
        if turn_cap > 0 and req_max_tokens > turn_cap:
            req_max_tokens = turn_cap
            with self._stats_lock:
                self._turn_cap_clamped_count += 1

        # Deterministic episode cumulative completion-token cap (per-episode override via
        # POST /_tito/set_episode_budget for GRESO tiered 64K/128K exploration, falling back to
        # global --episode-max-comp-tokens if unset).
        ep_budget = self.state_store.get_episode_budget(ep_id) if ep_id else None
        if ep_budget is not None:
            eff_ep_max_comp_tokens, ep_budget_tier = ep_budget
        else:
            eff_ep_max_comp_tokens = int(self.episode_max_comp_tokens)
            ep_budget_tier = "default"

        ep_comp_clamped = False
        if ep_id and eff_ep_max_comp_tokens > 0:
            used_comp = self.state_store.get_comp_tokens(ep_id)
            rem_comp = eff_ep_max_comp_tokens - used_comp
            if rem_comp <= 0:
                with self._stats_lock:
                    self._episode_comp_cap_hits += 1
                    self._budget_tier_cap_hits[ep_budget_tier] += 1
                log.info(
                    "[ep=%s turn=%d tier=%s] episode_max_comp_tokens reached (%d/%d); returning finish_reason=length",
                    ep_id,
                    self.state_store.peek_next_turn(ep_id),
                    ep_budget_tier,
                    used_comp,
                    eff_ep_max_comp_tokens,
                )
                cap_resp = {
                    "id": f"chatcmpl-tito-cap-{uuid.uuid4().hex[:16]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model or "qwen4-35b-a3b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "",
                                "tool_calls": None,
                            },
                            "logprobs": None,
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(send_expanded),
                        "completion_tokens": 0,
                        "total_tokens": len(send_expanded),
                        "prompt_tokens_details": {"cached_tokens": 0},
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                }
                return (
                    200,
                    json.dumps(cap_resp, ensure_ascii=False).encode("utf-8"),
                    "application/json",
                )
            if req_max_tokens > rem_comp:
                req_max_tokens = rem_comp
                ep_comp_clamped = True
                with self._stats_lock:
                    self._episode_comp_cap_clamped_count += 1

        eff_max_tokens = min(req_max_tokens, max(1, ctx_len - len(send_expanded) - 32))

        temperature = (
            float(self.override_temperature)
            if self.override_temperature is not None
            else float(body.get("temperature", 1.0))
        )
        top_p = (
            float(self.override_top_p)
            if self.override_top_p is not None
            else float(body.get("top_p", 1.0))
        )
        top_k = (
            int(self.override_top_k)
            if self.override_top_k is not None
            else int(body.get("top_k", -1))
        )

        stop_token_ids = list(T.stop_token_ids)
        extra_stops = body.get("stop_token_ids")
        if isinstance(extra_stops, list):
            for st in extra_stops:
                if isinstance(st, int) and st not in stop_token_ids:
                    stop_token_ids.append(st)

        sglang_sp: dict[str, Any] = {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_new_tokens": eff_max_tokens,
            "stop_token_ids": stop_token_ids,
            "skip_special_tokens": False,
            "no_stop_trim": False,
        }
        if body.get("stop") is not None:
            sglang_sp["stop"] = body["stop"]
        if body.get("seed") is not None:
            sglang_sp["sampling_seed"] = int(body["seed"])
        for opt_key in ("presence_penalty", "frequency_penalty", "repetition_penalty", "min_p"):
            if body.get(opt_key) is not None:
                sglang_sp[opt_key] = body[opt_key]

        # 5. Build SGLang /generate payload according to --generate-input-mode
        eff_top_logprobs = max(
            0, self.top_logprobs_num, int(body.get("top_logprobs") or 0)
        )
        # Fixed-length UUID rid guarantees unique exact match under SGLang's
        # AbortReq.matches (rid.startswith(self.rid)) with zero prefix collisions.
        rid = f"tito_{uuid.uuid4().hex}"
        gen_payload: dict[str, Any] = {
            "rid": rid,
            "sampling_params": sglang_sp,
            "return_logprob": True,
            "logprob_start_len": -1,
            "top_logprobs_num": eff_top_logprobs,
            "return_text_in_logprobs": False,
            "return_prompt_token_ids": True,
            "stream": False,
        }
        if self.generate_input_mode == "expanded_ids":
            gen_payload["input_ids"] = send_expanded
        elif self.generate_input_mode == "text_turn1_collapsed_ids" and (
            tito_reason == "turn1" or not tito_exact
        ):
            gen_payload["text"] = (
                rendered_text
                if rendered_text is not None
                else self._decode_ids(send_collapsed, skip_special_tokens=False)
            )
        else:
            # Default: collapsed_ids (matches SGLang QwenVLImageProcessor & Qwen4VLProcessor)
            gen_payload["input_ids"] = send_collapsed

        if sglang_image_uris:
            gen_payload["image_data"] = sglang_image_uris

        fwd_hdrs = {"Content-Type": "application/json"}
        if "Authorization" in headers:
            fwd_hdrs["Authorization"] = headers["Authorization"]

        # 6. Call SGLang POST <backend>/generate with active rid tracking
        if not self._register_inflight_rid(
            ep_id, rid, backend, fwd_hdrs.get("Authorization"), ep_gen
        ):
            return (
                499,
                b'{"error":"request_aborted_ep_done"}',
                "application/json",
            )

        gen_url = backend.rstrip("/") + "/generate"
        timed_out = False
        try:
            r = self.client.post(
                gen_url,
                content=json.dumps(gen_payload, ensure_ascii=False, separators=(",", ":")).encode(
                    "utf-8"
                ),
                headers=fwd_hdrs,
                timeout=self.upstream_timeout,
            )
        except httpx.TimeoutException:
            timed_out = True
            raise
        finally:
            was_aborted = self._unregister_inflight_rid(ep_id, rid, ep_gen)
            if timed_out and not was_aborted:
                self._submit_abort_request(backend, rid, fwd_hdrs.get("Authorization"))

        if was_aborted:
            return (
                499,
                b'{"error":"request_aborted_ep_done"}',
                "application/json",
            )
        if r.status_code != 200:
            return r.status_code, r.content, r.headers.get("Content-Type", "application/json")

        gen_resp = r.json()
        # Advance per-episode turn counter ONLY after receiving a valid HTTP 200 response
        # ready to record: transient 5xx/timeout/aborted Turn-1 retries stay turn=1.
        turn_num = self.state_store.next_turn(ep_id)
        policy_version_after = self.get_policy_version()
        meta = gen_resp.get("meta_info") or {}

        # Authoritative expanded prompt token IDs from SGLang if returned
        engine_prompt_raw = gen_resp.get("prompt_token_ids")
        if isinstance(engine_prompt_raw, list) and engine_prompt_raw:
            engine_prompt_ids = [int(x) for x in engine_prompt_raw]
        else:
            engine_prompt_ids = list(send_expanded)

        # Verify strict prefix invariant on multi-turn exact splices
        if prev_expected_prefix is not None and tito_exact:
            if engine_prompt_ids[: len(prev_expected_prefix)] != prev_expected_prefix:
                log.warning(
                    "[ep=%s turn=%d] engine prompt_token_ids diverged from spliced prefix!",
                    ep_id,
                    turn_num,
                )
                tito_exact = False
                tito_reason = "fallback_engine_prefix_mismatch"

        comp_ids, comp_lps, topk_ids, topk_lps, logprobs_valid = self._extract_completion_logprobs(
            gen_resp, top_logprobs_num=eff_top_logprobs
        )
        # Ensure contract invariant len == len == len == len
        assert (
            len(comp_ids) == len(comp_lps) == len(topk_ids) == len(topk_lps)
        ), "completion logprobs length mismatch"
        if not logprobs_valid:
            log.warning(
                "[ep=%s turn=%d] missing or non-finite completion logprob; fail-closed (missing_logprob)",
                ep_id,
                turn_num,
            )
            tito_exact = False
            tito_reason = "missing_logprob"

        # 7. Parse Qwen4 completion text -> reasoning_content, content, tool_calls, finish_reason
        raw_text = gen_resp.get("text")
        if raw_text is None:
            decode_ids = list(comp_ids)
            if decode_ids and decode_ids[-1] in stop_token_ids:
                decode_ids = decode_ids[:-1]
            raw_text = self._decode_ids(decode_ids, skip_special_tokens=False)

        reasoning_text, content_text, tool_calls = self.output_parser.parse(
            raw_text,
            tools=tools,
            enable_thinking=enable_thinking,
            tool_choice=tool_choice,
        )

        raw_fr = meta.get("finish_reason")
        if isinstance(raw_fr, dict):
            raw_fr_type = str(raw_fr.get("type") or "stop")
        elif isinstance(raw_fr, str) and raw_fr:
            raw_fr_type = raw_fr
        else:
            raw_fr_type = "stop"

        finish_reason = (
            "tool_calls" if (tool_calls and raw_fr_type == "stop") else raw_fr_type
        )

        # 8. Store turn state for turn k+1 splicing
        if ep_id and not continue_final_message:
            state_key = fast_msg_hash(messages, url_to_sha=ref_to_sha)
            asst_fp = assistant_fingerprint(content_text, reasoning_text, tool_calls)
            self.state_store.put(
                ep_id,
                state_key,
                engine_prompt_ids,
                comp_ids,
                cur_canon_mark,
                len(image_sha256s),
                asst_fp,
            )

        # 9. Compute usage, telemetry, and write the trace line
        prompt_tokens = len(engine_prompt_ids)
        completion_tokens = len(comp_ids)
        if ep_id and eff_ep_max_comp_tokens > 0:
            new_cum_comp = self.state_store.add_comp_tokens(ep_id, completion_tokens)
            if ep_comp_clamped and new_cum_comp >= eff_ep_max_comp_tokens:
                with self._stats_lock:
                    self._episode_comp_cap_hits += 1
                    self._budget_tier_cap_hits[ep_budget_tier] += 1
        cached_tokens = int(meta.get("cached_tokens") or 0)
        if enable_thinking:
            if T.think_end in comp_ids:
                reasoning_tokens = comp_ids.index(T.think_end) + 1
            else:
                reasoning_tokens = completion_tokens
        else:
            reasoning_tokens = 0
        latency_s = round(time.monotonic() - t0, 4)

        # Raw SGLang weight_versions (list of dicts [{"version":..., "start":..., "end":...}] or strings)
        if "weight_versions" in meta and meta["weight_versions"] is not None:
            raw_wv = meta["weight_versions"]
            if isinstance(raw_wv, list) and not raw_wv and meta.get("weight_version") is not None:
                recorded_weight_versions: Any = [meta["weight_version"]]
            else:
                recorded_weight_versions = raw_wv
        elif meta.get("weight_version") is not None:
            recorded_weight_versions = [meta["weight_version"]]
        else:
            recorded_weight_versions = []

        trace_record = {
            "ep_id": ep_id or "",
            "turn": turn_num,
            "policy_version": policy_version_before,
            "policy_version_before": policy_version_before,
            "policy_version_after": policy_version_after,
            "weight_versions": recorded_weight_versions,
            "backend": backend,
            "tito_exact": bool(tito_exact),
            "tito_reason": tito_reason,
            "logprobs_valid": bool(logprobs_valid),
            "prompt_token_ids": engine_prompt_ids,
            "completion_token_ids": comp_ids,
            "completion_logprobs": comp_lps,
            "completion_topk_ids": topk_ids,
            "completion_topk_logprobs": topk_lps,
            "image_sha256s": image_sha256s,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "ep_max_comp_tokens": eff_ep_max_comp_tokens,
            "budget_tier": ep_budget_tier,
            "latency_s": latency_s,
            "sampling_params": {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "max_tokens": eff_max_tokens,
            },
        }
        self._write_trace(ep_id, trace_record)
        self._record_stats(
            tito_exact=tito_exact,
            tito_reason=tito_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            budget_tier=ep_budget_tier,
        )

        # 10. Format OpenAI ChatCompletions response
        openai_logprobs = None
        if body.get("logprobs"):
            openai_logprobs = self._build_openai_logprobs(
                comp_ids,
                comp_lps,
                topk_ids,
                topk_lps,
                req_top_logprobs=int(body.get("top_logprobs") or 0),
            )

        msg_obj: dict[str, Any] = {
            "role": "assistant",
            "content": content_text,
            "reasoning_content": reasoning_text,
            "tool_calls": tool_calls if tool_calls else None,
        }
        choice_obj: dict[str, Any] = {
            "index": 0,
            "message": msg_obj,
            "logprobs": openai_logprobs,
            "finish_reason": finish_reason,
        }
        resp_obj: dict[str, Any] = {
            "id": f"chatcmpl-tito-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [choice_obj],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        }
        if body.get("return_token_ids") is not False:
            choice_obj["token_ids"] = comp_ids
            resp_obj["prompt_token_ids"] = engine_prompt_ids

        return (
            200,
            json.dumps(resp_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            "application/json",
        )

    def handle_passthrough(
        self,
        method: str,
        new_path: str,
        query: str,
        req_body: bytes,
        *,
        backend: str,
        headers: dict[str, str],
    ) -> tuple[int, bytes, str]:
        """Forward non-TITO requests (and ``--mode passthrough``) to backend."""
        target = backend.rstrip("/") + new_path + (f"?{query}" if query else "")
        is_chat = method == "POST" and new_path.rstrip("/").endswith("/chat/completions")
        if is_chat:
            req_body = _normalize_passthrough_body(
                req_body,
                override_effort=self.override_effort,
                override_temperature=self.override_temperature,
                override_top_p=self.override_top_p,
                override_top_k=self.override_top_k,
            )
        hdrs = {}
        for k in ("Content-Type", "Authorization", "Accept"):
            if k in headers:
                hdrs[k] = headers[k]
        r = self.client.request(
            method,
            target,
            content=req_body,
            headers=hdrs,
            timeout=self.upstream_timeout,
        )
        if r.status_code == 400 and is_chat:
            clamped = _clamp_req_max_tokens(req_body, r.content)
            if clamped is not None:
                new_body, avail, in_toks, ctx_len = clamped
                log.info(
                    "passthrough clamped max_tokens -> %d (in=%d, ctx=%d)",
                    avail,
                    in_toks,
                    ctx_len,
                )
                r = self.client.request(
                    method,
                    target,
                    content=new_body,
                    headers=hdrs,
                    timeout=self.upstream_timeout,
                )
        return r.status_code, r.content, r.headers.get("Content-Type", "application/json")


# ---------------------------------------------------------------------------
# HTTP Server Handler
# ---------------------------------------------------------------------------


def make_handler(engine: TitoProxyEngine):
    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 600.0

        def setup(self) -> None:
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or "0")
            return self.rfile.read(length) if length > 0 else b""

        def _handle(self, method: str) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path

            # Local control / telemetry endpoints
            if method == "GET" and path in ("/health", "/_tito/stats"):
                body = json.dumps(engine.stats(), ensure_ascii=False).encode("utf-8")
                self._send(200, body)
                return

            if method == "POST" and path == "/_tito/set_policy_version":
                raw = self._read_body()
                try:
                    payload = json.loads(raw or b"{}")
                    ver = int(payload["policy_version"])
                except Exception as exc:
                    self._send(400, json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                    return
                q_dict = dict(urllib.parse.parse_qsl(parsed.query))
                fanout = str(q_dict.get("no_fanout", "0")).strip().lower() not in ("1", "true", "yes")
                ok, res_obj = engine.set_policy_version_with_peers(ver, fanout=fanout)
                self._send(
                    200 if ok else 502,
                    json.dumps(res_obj, ensure_ascii=False).encode("utf-8"),
                )
                return

            if method == "POST" and path == "/_tito/set_episode_budget":
                raw = self._read_body()
                try:
                    payload = json.loads(raw or b"{}")
                    if not isinstance(payload, dict) or not str(payload.get("ep_id") or "").strip():
                        raise ValueError("missing ep_id")
                    if "max_comp_tokens" not in payload or payload["max_comp_tokens"] is None:
                        raise ValueError("missing max_comp_tokens")
                    res = engine.set_episode_budget(
                        str(payload["ep_id"]),
                        int(payload["max_comp_tokens"]),
                        str(payload.get("budget_tier") or ""),
                    )
                except Exception as exc:
                    self._send(400, json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                    return
                self._send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"))
                return

            if method == "POST" and path == "/_tito/ep_done":
                raw = self._read_body()
                try:
                    payload = json.loads(raw or b"{}")
                except Exception as exc:
                    self._send(400, json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                    return
                if isinstance(payload, dict) and "ep_id" in payload:
                    res = engine.ep_done(str(payload["ep_id"]))
                    self._send(200, json.dumps(res).encode("utf-8"))
                    return
                if isinstance(payload, dict) and isinstance(payload.get("ep_ids"), list):
                    results = [engine.ep_done(str(e)) for e in payload["ep_ids"]]
                    self._send(
                        200,
                        json.dumps({"ok": True, "results": results}).encode("utf-8"),
                    )
                    return
                self._send(400, b'{"ok":false,"error":"missing ep_id"}')
                return

            # Parse route prefix + headers for sticky routing
            query_dict = dict(urllib.parse.parse_qsl(parsed.query))
            hdr_dict = {k: v for k, v in self.headers.items()}
            ep_id, new_path = parse_route_prefix(path, query_dict, hdr_dict)
            req_body = self._read_body()

            idx, backend = engine.balancer.acquire(ep_id)
            try:
                is_chat = (
                    method == "POST"
                    and new_path.rstrip("/").endswith("/chat/completions")
                )
                if is_chat and engine.mode == "tito":
                    status, resp_body, ctype = engine.handle_chat_tito(
                        req_body,
                        ep_id=ep_id,
                        backend=backend,
                        headers=hdr_dict,
                    )
                else:
                    status, resp_body, ctype = engine.handle_passthrough(
                        method,
                        new_path,
                        parsed.query,
                        req_body,
                        backend=backend,
                        headers=hdr_dict,
                    )
                self._send(status, resp_body, ctype)
            except (BrokenPipeError, ConnectionResetError):
                log.debug("client disconnected during %s %s (ep=%s)", method, path, ep_id)
            except httpx.TimeoutException as exc:
                log.warning("upstream_timeout on %s %s (ep=%s): %s", method, path, ep_id, exc)
                err = json.dumps(
                    {"error": f"upstream_timeout: {type(exc).__name__}: {exc}"}
                ).encode("utf-8")
                try:
                    self._send(504, err)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            except Exception as exc:
                log.exception("proxy_error on %s %s (ep=%s)", method, path, ep_id)
                err = json.dumps(
                    {"error": f"proxy_error: {type(exc).__name__}: {exc}"}
                ).encode("utf-8")
                try:
                    self._send(502, err)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            finally:
                engine.balancer.release(idx)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def do_DELETE(self) -> None:
            self._handle("DELETE")

    return ProxyHandler


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="High-concurrency stateful sticky SGLang TITO rollout proxy"
    )
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18970)
    ap.add_argument(
        "--backends",
        required=True,
        help="comma-separated SGLang backend base URLs (e.g. http://127.0.0.1:18904,...)",
    )
    ap.add_argument(
        "--model-path",
        default=(os.environ.get("TRAIN_MODEL_PATH") or os.environ.get("SIMPLE_RUA_TOKENIZER") or "").strip(),
        help="HF model directory (or repo id) for AutoProcessor, CPU-only "
        "(default: $TRAIN_MODEL_PATH, else $SIMPLE_RUA_TOKENIZER; required)",
    )
    ap.add_argument(
        "--trace-dir",
        default=None,
        help="directory for <ep_id>.tito.jsonl traces and images/<sha256>.png CAS",
    )
    ap.add_argument(
        "--mode",
        choices=("tito", "passthrough"),
        default="tito",
        help="tito: strict token-in/token-out via /generate; passthrough: forward /v1/chat/completions",
    )
    ap.add_argument(
        "--generate-input-mode",
        choices=("collapsed_ids", "expanded_ids", "text_turn1_collapsed_ids"),
        default="collapsed_ids",
        help="how prompt inputs are sent to SGLang /generate (default: collapsed_ids)",
    )
    ap.add_argument(
        "--context-length",
        type=int,
        default=0,
        help="context length for max_new_tokens auto-clamp (0 = query backend /v1/models)",
    )
    ap.add_argument(
        "--top-logprobs-num",
        type=int,
        default=4,
        help="top-k logprobs to request from SGLang /generate (default: 4; pass 0 to disable when PEAR score centering is off)",
    )
    ap.add_argument("--override-effort", default=None)
    ap.add_argument("--override-temperature", type=float, default=None)
    ap.add_argument("--override-top-p", type=float, default=None)
    ap.add_argument("--override-top-k", type=int, default=None)
    ap.add_argument("--ep-ttl", type=float, default=2700.0)
    ap.add_argument("--max-states", type=int, default=16384)
    ap.add_argument("--max-state-mb", type=float, default=256.0, help="byte memory cap for TitoStateStore (MiB)")
    ap.add_argument("--policy-version", type=int, default=0)
    ap.add_argument("--request-timeout", type=float, default=600.0, help="default upstream read timeout (seconds)")
    ap.add_argument("--connect-timeout", type=float, default=10.0, help="upstream TCP connect timeout (seconds)")
    ap.add_argument("--read-timeout", type=float, default=None, help="upstream read timeout (defaults to --request-timeout)")
    ap.add_argument("--write-timeout", type=float, default=30.0, help="upstream write timeout (seconds)")
    ap.add_argument("--pool-timeout", type=float, default=30.0, help="upstream httpx connection pool timeout (seconds)")
    ap.add_argument(
        "--turn1-max-tokens",
        type=int,
        default=16384,
        help="max_tokens cap on Turn 1 (default: 16384; 0 = disabled)",
    )
    ap.add_argument(
        "--turn2-max-tokens",
        type=int,
        default=8192,
        help="max_tokens cap on Turn 2+ (default: 8192; 0 = disabled)",
    )
    ap.add_argument(
        "--episode-max-comp-tokens",
        type=int,
        default=65536,
        help="deterministic cumulative completion-token budget per episode (default: 65536; 0 = disabled)",
    )
    ap.add_argument(
        "--admin-api-key",
        default=os.environ.get("SIMPLE_RUA_SGLANG_ADMIN_KEY") or os.environ.get("SGLANG_ADMIN_API_KEY", ""),
        help="Bearer token for SGLang admin endpoints like /abort_request "
        "(default: $SIMPLE_RUA_SGLANG_ADMIN_KEY, else $SGLANG_ADMIN_API_KEY)",
    )
    ap.add_argument(
        "--peer-proxies",
        default="",
        help="Optional comma-separated sibling proxy shard URLs to fan out /_tito/set_policy_version to",
    )
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    if not str(args.model_path or "").strip():
        ap.error("--model-path is required (or set TRAIN_MODEL_PATH / SIMPLE_RUA_TOKENIZER)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Raise soft open-file limit so high concurrency (inbound + outbound httpx sockets) never hits EMFILE (1024).
    try:
        soft_nofile, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
        target_nofile = min(65536, hard_nofile) if hard_nofile > 0 else 65536
        if soft_nofile < target_nofile:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target_nofile, hard_nofile))
    except Exception:
        pass
    try:
        import torch  # type: ignore

        torch.set_num_threads(1)
        if hasattr(torch, "set_num_interop_threads"):
            torch.set_num_interop_threads(1)
    except Exception:
        pass
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    # Silence per-request httpx/httpcore INFO logging (avoids global logging._lock GIL contention at 60+ req/s)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    backends = [b.strip().rstrip("/") for b in args.backends.split(",") if b.strip()]
    peer_proxies = [p.strip().rstrip("/") for p in str(args.peer_proxies or "").split(",") if p.strip()]
    engine = TitoProxyEngine(
        backends,
        model_path=args.model_path,
        trace_dir=args.trace_dir,
        mode=args.mode,
        generate_input_mode=args.generate_input_mode,
        context_length=args.context_length,
        top_logprobs_num=args.top_logprobs_num,
        override_effort=args.override_effort,
        override_temperature=args.override_temperature,
        override_top_p=args.override_top_p,
        override_top_k=args.override_top_k,
        ep_ttl=args.ep_ttl,
        max_states=args.max_states,
        max_state_mb=args.max_state_mb,
        policy_version=args.policy_version,
        request_timeout=args.request_timeout,
        connect_timeout=args.connect_timeout,
        read_timeout=args.read_timeout,
        write_timeout=args.write_timeout,
        pool_timeout=args.pool_timeout,
        turn1_max_tokens=args.turn1_max_tokens,
        turn2_max_tokens=args.turn2_max_tokens,
        episode_max_comp_tokens=args.episode_max_comp_tokens,
        admin_api_key=args.admin_api_key,
        peer_proxies=peer_proxies,
    )
    srv = HighConcThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"[sglang_tito_proxy] listening on {args.host}:{args.port} -> {len(backends)} backends "
        f"{backends} mode={args.mode} gen_input={args.generate_input_mode} "
        f"trace_dir={args.trace_dir} sglang_parsers={engine.output_parser.use_sglang}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
