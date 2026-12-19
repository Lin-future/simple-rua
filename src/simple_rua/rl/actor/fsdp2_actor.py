#!/usr/bin/env python3
"""FSDP2 trainer ("actor") for Simple-RUA RUPO training: Qwen4-35B-A3B, full-parameter MoE.

Run one process per GPU on every trainer node, e.g.:
  torchrun --nnodes 2 --nproc_per_node 8 --node_rank R --master_addr A --master_port P \
    --module simple_rua.rl.actor.fsdp2_actor --mode resident --model-path <bf16 checkpoint> ...

In ``--mode resident`` rank 0 polls ``<handshake-dir>/step_NNN_batch.json`` written by the orchestrator
(``simple_rua.rl.orchestrator``), every rank trains on its share of the batch, and rank 0 writes
``step_NNN_done.json``. ``cmd: parity`` requests measure trainer-vs-rollout logprob agreement.

Key invariants:
  1. Hopper stability: torch.backends.cuda.enable_cudnn_sdp(False) mandatory (avoids cuDNN SDPA NaN grad
     on head_dim=256); verifies FLA 0.5.2 chunk_gated_delta_rule is active.
  2. CPU PLE Offload: keeps the 41 GB `ple.ple_embedding.ngram_embedding.weight` permanently on CPU RAM
     via FSDP2 `ignored_params` (NEVER moved to CUDA!). With `--ple-shared-cache-dir` (a tmpfs folder)
     the frozen table is shared read-only across the local ranks of a node.
  3. Full-parameter scopes (`--train-scope full_moe` in the release): language model incl. MoE experts,
     router frozen, vision tower with its own LR multiplier; CPU FP32 AdamW master weights.
  4. Memory-efficient chunked LM-head logprob & RL loss (`chunk_size=2048` with bounded FP32 sub-slicing
     keeping peak LM-head VRAM < 1.5 GB even at 128K context): supports IcePop + PEAR Score Centering,
     GSPO sequence geometric-mean clipping [0.8, 1.2], and Dr. GRPO seq_mean_token_sum normalization.
  5. Streaming export of the updated weights (BF16; mid-32 MoE experts as [128,128] block-FP8) to
     `<sync-dir>/step_<N:06d>/`, delivered to the rollout hosts by `simple_rua.rl.transport`
     (shared filesystem or ssh), then hot-loaded into SGLang via `simple_rua.rl.rollout.sglang_sync`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import faulthandler
import gc
import json
import math
import multiprocessing
import os
import re
import shutil
import socket
import statistics
import sys
import threading
import time
import contextlib
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Sequence

# Offline HF loading, NVLS off and expandable CUDA segments; calls to the cluster-local SGLang servers
# and TITO proxy bypass any HTTP proxy. Must run before importing torch.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NO_PROXY", "*")
os.environ.setdefault("no_proxy", "*")
for _pk in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(_pk, None)

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .. import dataset as tito_dataset
from .. import transport as rl_transport
from ..algo import entropy_guard, loss_opts
from ..rollout import sglang_sync as sync_weights_client
from ..transport.shared_fs import HeartbeatWriter

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MINIMAL_CONFIG_SYMLINKS = (
    "config.json",
    "configuration.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer_config.json",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "processing_qwen4.py",
    "qwen4_detector.py",
    "video_preprocessor_config.json",
)

# Cap FP32 logits materialization to ~512 MB (512 * 248320 * 4B = 508.6 MB) so logits + grad < 1.1 GB!
DEFAULT_MAX_FP32_LOGIT_ELEMENTS = 134_217_728  # 128M floats = 512 MiB

_FLA_CAUSAL_CONV1D_PATCHED = False
_CHUNKED_QSA_INDEXER_PATCHED = False


def _pytorch_ref_causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    dilation: int = 1,
    **kwargs: Any,
) -> torch.Tensor:
    """Reference PyTorch depthwise causal conv1d fallback (CPU or unsupported activation)."""
    _, hidden_size, seq_len = hidden_states.shape
    padding = (weight.shape[-1] - 1) * int(dilation)
    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
        dilation=int(dilation),
    )[:, :, :seq_len]
    if activation is not None:
        if activation in ("silu", "swish"):
            out = F.silu(out)
        else:
            from transformers.activations import ACT2FN  # type: ignore

            out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def fla_causal_conv1d_fn_adapter(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    dilation: int = 1,
    **kwargs: Any,
) -> torch.Tensor:
    """Drop-in replacement for `modeling_qwen4_moe.causal_conv1d_fn` backed by FLA 0.5.2 Triton kernel.

    Accepts HF layout `hidden_states: [B, D, T]`, `weight: [D, W]`, optional `bias: [D]`,
    `activation: None | 'silu' | 'swish'`, and arbitrary `dilation >= 1` (e.g. dilation=1 in
    30 GatedDeltaNet layers and dilation=3 in the PLE layer via exact phase de-interleaving).
    Returns `[B, D, T]` matching `hidden_states.dtype`.
    """
    dil = int(dilation)
    if (
        not hidden_states.is_cuda
        or hidden_states.ndim != 3
        or weight.ndim != 2
        or dil < 1
        or activation not in (None, "silu", "swish")
    ):
        return _pytorch_ref_causal_conv1d_fn(
            hidden_states, weight, bias=bias, activation=activation, dilation=dil, **kwargs
        )

    from fla.modules.convolution import causal_conv1d as fla_causal_conv1d  # type: ignore

    in_dtype = hidden_states.dtype
    w_dtype = weight.dtype
    B, D, T = hidden_states.shape
    cu_sl_raw = kwargs.get("cu_seq_lens_q")
    if cu_sl_raw is None:
        cu_sl_raw = kwargs.get("cu_seqlens")
    cu_seqlens = (
        cu_sl_raw.to(device=hidden_states.device, dtype=torch.long).contiguous()
        if (cu_sl_raw is not None and B == 1)
        else None
    )

    # Qwen4 callers transpose [B, T, D] -> [B, D, T] right before calling us, so .transpose(1, 2) is zero-copy!
    x_btd = hidden_states.to(w_dtype).transpose(1, 2).contiguous()
    w_dw = weight.contiguous()
    b_d = bias.to(w_dtype).contiguous() if bias is not None else None

    def _run_dilated_segment(x_seg: torch.Tensor) -> torch.Tensor:
        T_s = x_seg.shape[1]
        if T_s == 0:
            return x_seg
        rem = T_s % dil
        pad = (dil - rem) % dil
        x_pad = F.pad(x_seg, (0, 0, 0, pad)) if pad else x_seg
        T_sub = (T_s + pad) // dil
        x_phase = x_pad.view(B, T_sub, dil, D).permute(0, 2, 1, 3).reshape(B * dil, T_sub, D).contiguous()
        y_phase, _ = fla_causal_conv1d(
            x=x_phase,
            weight=w_dw,
            bias=b_d,
            activation=activation,
            backend="triton",
        )
        return y_phase.view(B, dil, T_sub, D).permute(0, 2, 1, 3).reshape(B, T_sub * dil, D)[:, :T_s, :]

    if dil == 1:
        y_btd, _ = fla_causal_conv1d(
            x=x_btd,
            weight=w_dw,
            bias=b_d,
            activation=activation,
            backend="triton",
            cu_seqlens=cu_seqlens,
        )
    elif cu_seqlens is not None and cu_seqlens.numel() > 2:
        # Packed sequence with dilation > 1 (e.g. PLE Layer 2 dilation=3): isolate each packed segment!
        bounds = cu_seqlens.tolist()
        y_segs = [_run_dilated_segment(x_btd[:, int(bounds[i]) : int(bounds[i + 1]), :]) for i in range(len(bounds) - 1)]
        y_btd = torch.cat(y_segs, dim=1)
    else:
        # Exact phase de-interleaving: stride-d causal conv1d splits into d independent stride-1 phases.
        y_btd = _run_dilated_segment(x_btd)

    # Return transposed view [B, D, T]; callers immediately .transpose(1, 2) back to contiguous [B, T, D].
    return y_btd.to(in_dtype).transpose(1, 2)


def patch_qwen4_causal_conv1d_fla() -> bool:
    """Monkey-patch `modeling_qwen4_moe.causal_conv1d_fn` to use FLA Triton `causal_conv1d`."""
    global _FLA_CAUSAL_CONV1D_PATCHED
    from fla.modules.convolution import causal_conv1d as fla_causal_conv1d  # type: ignore

    if not callable(fla_causal_conv1d):
        raise RuntimeError("fla.modules.convolution.causal_conv1d is not callable")

    import transformers.models.qwen4_moe.modeling_qwen4_moe as mq  # type: ignore

    mq.causal_conv1d_fn = fla_causal_conv1d_fn_adapter
    _FLA_CAUSAL_CONV1D_PATCHED = True
    return True


def patch_qwen4_chunked_qsa_indexer(chunk_size: int = 4096) -> bool:
    """Wrap `Qwen4MoeTextQSAIndexer.forward` with bit-exact no_grad query-chunked scoring.

    `indexer.*` is always frozen and returns non-differentiable `int32` top-k indices.
    Upstream materializes `[B, 4, T, T/4]` FP32 scores under autograd (~32 GiB at 64K, ~128 GiB at 128K).
    Chunking along the query dimension under `torch.no_grad()` produces bit-identical `topk_indices`
    while bounding peak indexer VRAM to < 1 GiB even at 128K context!
    """
    global _CHUNKED_QSA_INDEXER_PATCHED
    if _CHUNKED_QSA_INDEXER_PATCHED:
        return True

    import transformers.models.qwen4_moe.modeling_qwen4_moe as mq  # type: ignore

    orig_forward = mq.Qwen4MoeTextQSAIndexer.forward
    q_chunk = max(256, int(chunk_size))

    def _chunked_indexer_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        if cache is not None or any(p.requires_grad for p in self.parameters()):
            return orig_forward(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

        with torch.no_grad():
            batch_size, seq_length, _ = hidden_states.shape
            if seq_length <= q_chunk:
                return orig_forward(
                    self, hidden_states.detach(), position_embeddings, attention_mask, cache=None, **kwargs
                )

            hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
            group_size = self.compress_ratio
            cos, sin = position_embeddings
            qk = self.index_qk_proj(hidden_states.detach())
            q, k = torch.split(
                qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1
            )
            q = self.q_layernorm(q.reshape(*hidden_shape))
            q = mq.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
            k = k.reshape(*hidden_shape).squeeze(2)

            rope_dim = cos.shape[-1]
            states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
            groups, _ = mq.prepare_compression_groups(states, attention_mask, group_size=group_size, tail=None)
            keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)
            k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
            k = mq.apply_rotary_pos_emb(
                k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
            ).squeeze(2)

            # Precompute attention mask cumulative metadata once (matches mq.select_compression_indices exactly)
            attn_2d = torch.atleast_2d(attention_mask)
            counts = attn_2d[:, -(seq_length + 1) :, None]
            increments = counts.diff(dim=1)
            query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
            sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
            first_group = sequence_starts // group_size
            complete_groups = query_counts // group_size

            num_groups = k.shape[1]
            candidates = torch.arange(num_groups, device=q.device)
            group_budget = self.token_budget // group_size
            offsets = torch.arange(group_size, device=q.device)
            k_t_f32 = k.transpose(-1, -2).float().unsqueeze(1)  # [B, 1, D_idx, G]
            inv_sqrt_d = 1.0 / math.sqrt(self.index_head_dim)
            prefix_offset = int(attn_2d[0, 0].item())
            # Exact bit-identical fast path for unpacked single-sequence masks [0, 1, 2, ..., T]
            is_identity_mask = (
                batch_size == 1
                and attn_2d.shape[1] == seq_length + 1
                and prefix_offset == 0
                and int(attn_2d[0, -1].item()) == seq_length
                and bool((increments == 1).all().item())
            )

            out_chunks: list[torch.Tensor] = []
            for s in range(0, seq_length, q_chunk):
                e = min(seq_length, s + q_chunk)
                scores_c = torch.matmul(q[:, s:e].float(), k_t_f32)
                scores_c = scores_c.relu_().sum(dim=-2) * inv_sqrt_d
                invalid_c = (candidates < first_group[:, s:e]) | (candidates >= complete_groups[:, s:e])
                scores_c.masked_fill_(invalid_c, float("-inf"))
                groups_c = mq.select_topk_indices(scores_c, group_budget)
                indices_c = (groups_c[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
                if indices_c.shape[-1] < self.token_budget:
                    indices_c = F.pad(indices_c, (0, self.token_budget - indices_c.shape[-1]), value=-1)
                tail_c = complete_groups[:, s:e] * group_size + offsets[:-1]
                indices_c = torch.cat((indices_c, tail_c.masked_fill(tail_c >= query_counts[:, s:e], -1)), dim=-1)
                if is_identity_mask:
                    kv_idx_c = indices_c.to(torch.int32)
                else:
                    kv_idx_c = (
                        torch.searchsorted(attn_2d, indices_c.flatten(1), right=True, out_int32=True).reshape_as(
                            indices_c
                        )
                        - 1
                        + prefix_offset
                    )
                out_chunks.append(kv_idx_c)
                del scores_c, invalid_c, groups_c, indices_c

            return torch.cat(out_chunks, dim=1)

    mq.Qwen4MoeTextQSAIndexer.forward = _chunked_indexer_forward
    _CHUNKED_QSA_INDEXER_PATCHED = True
    return True


def apply_hopper_stability_guards(*, chunked_qsa_indexer: bool = True) -> dict[str, Any]:
    """Enforce mandatory Hopper & Qwen4 stability settings before CUDA kernels run."""
    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    fla_ver = None
    fla_chunk_ok = False
    try:
        import fla  # type: ignore
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # type: ignore

        fla_ver = getattr(fla, "__version__", "unknown")
        fla_chunk_ok = callable(chunk_gated_delta_rule)
    except Exception as exc:
        raise RuntimeError(f"Mandatory FLA (flash-linear-attention) import failed: {exc}") from exc

    if not fla_chunk_ok:
        raise RuntimeError("fla.ops.gated_delta_rule.chunk_gated_delta_rule is not callable")

    fla_conv_patched = patch_qwen4_causal_conv1d_fla()
    qsa_indexer_patched = patch_qwen4_chunked_qsa_indexer() if chunked_qsa_indexer else False

    return {
        "cudnn_sdp_enabled": bool(torch.backends.cuda.cudnn_sdp_enabled()) if torch.cuda.is_available() else False,
        "fla_version": fla_ver,
        "fla_chunk_gated_delta_rule": fla_chunk_ok,
        "fla_causal_conv1d_patched": fla_conv_patched,
        "chunked_qsa_indexer_patched": qsa_indexer_patched,
    }


def _atomic_write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _safe_round(val: float | None, ndigits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    return round(f, ndigits) if math.isfinite(f) else None


def should_enable_slot_offload(
    rank_stats: Sequence[tuple[int, float]],
    *,
    offload_seq_thresh: int = 40960,
    offload_free_mem_gb: float = 18.0,
) -> tuple[bool, str]:
    """Legacy cross-rank offload helper retained for backwards compatibility.

    Production FSDP2 training uses `should_enable_local_offload` (strictly per-rank) so a single
    long sequence on one rank never forces unrelated ranks to copy activations to CPU host RAM.
    """
    max_seq = max((int(sl) for sl, _ in rank_stats), default=0)
    min_free = min((float(fg) for _, fg in rank_stats), default=float("inf"))
    if max_seq > int(offload_seq_thresh):
        return True, f"max_seq={max_seq}>{int(offload_seq_thresh)}"
    if min_free < float(offload_free_mem_gb):
        return True, f"min_free_gb={min_free:.2f}<{float(offload_free_mem_gb):.2f}"
    return False, "gpu_resident"


def should_enable_local_offload(
    local_seq_len: int,
    local_free_mem_gb: float,
    *,
    offload_seq_thresh: int = 58000,
    offload_free_mem_gb: float = 18.0,
) -> tuple[bool, str]:
    """Strictly per-rank local CPU activation-offload decision (ZERO collectives, ZERO cross-rank RAM amplification!).

    In FSDP2, `saved_tensors_hooks` / CPU activation offloading is 100% local to each rank's autograd graph
    and executes zero NCCL/Gloo collectives. Deciding per-rank prevents a single long episode on Rank 0 from
    tripling host RAM across Ranks 1..N-1.
    """
    sl = int(local_seq_len)
    fg = float(local_free_mem_gb)
    if sl > int(offload_seq_thresh):
        return True, f"local_seq={sl}>{int(offload_seq_thresh)}"
    if fg < float(offload_free_mem_gb):
        return True, f"local_free_gb={fg:.2f}<{float(offload_free_mem_gb):.2f}"
    return False, "gpu_resident"


def _pageable_activation_offload_ctx(min_bytes: int = 16 * 1024 * 1024):
    """Pageable (`pin_memory=False`) selective large-tensor CPU offload context via `saved_tensors_hooks`.

    Avoids PyTorch's `save_on_cpu(pin_memory=True)` `CachingHostAllocator` which rounds ~1.1 GiB
    layer-input tensors up to 2.0 GiB power-of-2 pinned slabs and permanently retains them in `shared` RAM!
    Only offloads CUDA tensors >= `min_bytes` (e.g. `[1, T, 8192]` decoder checkpoint inputs), keeping small
    metadata tensors (`cos`, `sin`, masks) resident on GPU, and immediately frees pageable CPU slabs after bwd.
    """
    thresh = int(min_bytes)

    def _pack(t: torch.Tensor) -> Any:
        if (
            isinstance(t, torch.Tensor)
            and not isinstance(t, nn.Parameter)
            and not hasattr(t, "_local_tensor")
            and t.is_cuda
            and (t.numel() * t.element_size()) >= thresh
        ):
            # Contiguous pageable copy (pin_memory=False): exact byte footprint, zero CachingHostAllocator retention
            return (t.device, t.contiguous().to("cpu", non_blocking=False))
        return t

    def _unpack(packed: Any) -> torch.Tensor:
        if isinstance(packed, tuple) and len(packed) == 2 and isinstance(packed[1], torch.Tensor):
            dev, cpu_t = packed
            return cpu_t.to(dev, non_blocking=False)
        return packed

    return torch.autograd.graph.saved_tensors_hooks(_pack, _unpack)


_MODEL_INPUT_TENSOR_KEYS = (
    "input_ids",
    "attention_mask",
    "mm_token_type_ids",
    "pixel_values",
    "image_grid_thw",
    "assistant_mask",
    "rollout_logprobs",
    "rollout_topk_ids",
    "rollout_topk_logprobs",
    "token_advantages",
    "token_weight_mults",
    "turn_indices",
)


def _move_prepared_inputs_to_device(cpu_inputs: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = dict(cpu_inputs)
    for k in _MODEL_INPUT_TENSOR_KEYS:
        val = out.get(k)
        if isinstance(val, torch.Tensor):
            out[k] = val.to(device, non_blocking=True)
    return out


_IMG_PROC_LOCK = threading.Lock()


class _SlotInputPrefetcher:
    """Single-worker serialized CPU image/tensor prefetcher overlapped with GPU work.

    Uses max_workers=1 + _IMG_PROC_LOCK to prevent concurrent HF Qwen2VLImageProcessorFast /
    OpenMP futex deadlocks across 6 FSDP2 ranks while still 100% overlapping ~0.4s CPU prep
    behind ~30s GPU slots.
    """

    def __init__(
        self,
        items: Sequence[tito_dataset.ChainItem | None],
        processor: Any,
        *,
        require_nonzero_weight: bool = True,
        max_workers: int = 1,
        window_size: int = 2,
    ) -> None:
        self._items = list(items)
        self._processor = processor
        self._require_nonzero_weight = bool(require_nonzero_weight)
        self._max_workers = max(1, int(max_workers))
        self._window = max(1, int(window_size))
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._futs: dict[int, concurrent.futures.Future] = {}
        self._next_submit = 0

    def _is_active_chain(self, item: tito_dataset.ChainItem | None) -> bool:
        if item is None or item.n_asst_tokens == 0:
            return False
        if self._require_nonzero_weight and float(item.token_weight) == 0.0:
            return False
        return True

    def _is_active(self, item: Any) -> bool:
        if isinstance(item, list):
            return any(self._is_active_chain(c) for c in item)
        return self._is_active_chain(item)

    def _prepare_slot_cpu(self, item: Any) -> Any:
        with _IMG_PROC_LOCK:
            if isinstance(item, list):
                return [
                    tito_dataset.prepare_chain_model_inputs(c, self._processor, device=None)
                    for c in item
                    if self._is_active_chain(c)
                ]
            return tito_dataset.prepare_chain_model_inputs(item, self._processor, device=None)

    def _fill_window(self) -> None:
        if self._pool is None:
            return
        while self._next_submit < len(self._items) and len(self._futs) < self._window:
            idx = self._next_submit
            self._next_submit += 1
            item = self._items[idx]
            if self._is_active(item):
                # Pure CPU PNG decode + image_processor; NEVER touches CUDA from worker threads!
                self._futs[idx] = self._pool.submit(self._prepare_slot_cpu, item)

    def __enter__(self) -> "_SlotInputPrefetcher":
        n_active = sum(1 for it in self._items if self._is_active(it))
        if n_active > 0:
            self._pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=min(self._max_workers, max(1, n_active)),
                thread_name_prefix="img_prep",
            )
            self._fill_window()
        return self

    def pop_for_device(self, slot_idx: int, device: torch.device) -> Any:
        fut = self._futs.pop(slot_idx, None)
        self._fill_window()
        if fut is not None:
            try:
                cpu_inputs = fut.result(timeout=300.0)
            except concurrent.futures.TimeoutError:
                print(
                    f"[FSDP2-ACTOR] FATAL: _SlotInputPrefetcher timed out (>300s) waiting for slot {slot_idx}! "
                    "Dumping all thread tracebacks:",
                    file=sys.stderr,
                    flush=True,
                )
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                raise
        else:
            item = self._items[slot_idx]
            assert item is not None
            cpu_inputs = self._prepare_slot_cpu(item)
        if isinstance(cpu_inputs, list):
            return [_move_prepared_inputs_to_device(ci, device) for ci in cpu_inputs]
        return _move_prepared_inputs_to_device(cpu_inputs, device)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for fut in self._futs.values():
            fut.cancel()
        self._futs.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None


def _build_advantage_config(**kwargs: Any) -> tito_dataset.AdvantageConfig:
    """Instantiate tito_dataset.AdvantageConfig forwarding all fields supported by its dataclass."""
    valid_names = {f.name for f in dataclasses.fields(tito_dataset.AdvantageConfig)}
    filtered = {k: v for k, v in kwargs.items() if k in valid_names}
    return tito_dataset.AdvantageConfig(**filtered)


def resolve_effective_score_centering(
    requested_sc: str,
    *,
    loss_mode: str,
    chains: Sequence[tito_dataset.ChainItem],
    explicit: bool = False,
) -> tuple[str, bool, str]:
    """Resolve effective PEAR score_centering mode with automatic fallback to 'off' when top-k is absent.

    - Defaults to 'icepop' when top-k logprobs exist on active chains under loss_mode='icepop'.
    - Auto-falls back to 'off' when top-k logprobs are absent.
    - Under loss_mode='gspo', raises ValueError if score_centering != 'off' was explicitly requested,
      or auto-falls back to 'off' when inherited from the CLI default.
    """
    req_sc = str(requested_sc or "off").strip().lower()
    mode = str(loss_mode or "icepop").strip().lower()
    if req_sc == "off":
        return "off", False, "requested_off"
    if mode != "icepop":
        if explicit:
            raise ValueError(f"score_centering={req_sc!r} requires loss_mode='icepop' (got loss_mode={mode!r})")
        return "off", True, f"auto_fallback_loss_mode_{mode}"
    has_topk = any(
        c.n_asst_tokens > 0
        and float(c.token_weight) != 0.0
        and c.rollout_topk_ids is not None
        and c.rollout_topk_logprobs is not None
        for c in chains
    )
    if has_topk:
        return req_sc, False, "topk_present"
    return "off", True, "auto_fallback_no_topk_logprobs"


def resolve_step_advantage_opts(req: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Resolve per-step advantage/aggregation options with strict precedence: top-level req > loss_opts > CLI args."""
    lo_ov = req.get("loss_opts") if isinstance(req.get("loss_opts"), dict) else {}
    agg = str(req.get("agg") or lo_ov.get("agg") or getattr(args, "agg", "group_balanced_token_sum"))
    if req.get("agg_norm_tokens") is not None:
        agg_norm_tokens = float(req["agg_norm_tokens"])
    elif lo_ov.get("agg_norm_tokens") is not None:
        agg_norm_tokens = float(lo_ov["agg_norm_tokens"])
    else:
        agg_norm_tokens = float(getattr(args, "agg_norm_tokens", 16384.0))
    adv_center = str(req.get("adv_center") or lo_ov.get("adv_center") or getattr(args, "adv_center", "group_loo"))
    if req.get("score_centering") is not None:
        requested_sc = str(req["score_centering"]).strip().lower()
        sc_explicit = True
    elif "score_centering" in lo_ov and lo_ov.get("score_centering") is not None:
        requested_sc = str(lo_ov["score_centering"]).strip().lower()
        sc_explicit = True
    else:
        requested_sc = str(getattr(args, "score_centering", "icepop")).strip().lower()
        sc_explicit = bool(getattr(args, "_score_centering_explicit", False))
    return {
        "agg": agg,
        "agg_norm_tokens": agg_norm_tokens,
        "adv_center": adv_center,
        "score_centering": requested_sc,
        "score_centering_explicit": sc_explicit,
    }


def check_gspo_mixed_weight_versions(
    chains: Sequence[tito_dataset.ChainItem],
    *,
    allow_mixed: bool = False,
) -> list[dict[str, Any]]:
    """Guard `--loss-mode gspo` against chains with mixed SGLang weight_versions from `retract`.

    GSPO computes a single sequence-level geometric-mean IS ratio assuming one behavior policy per
    chain. Under `retract` hot-sync, a chain with `min_policy_version != max_policy_version` mixes
    multiple behavior policies, invalidating sequence-level GSPO unless explicitly opted in.
    """
    mixed: list[dict[str, Any]] = []
    for c in chains:
        if c.overbudget_masked or c.n_asst_tokens == 0:
            continue
        min_pv = getattr(c, "min_policy_version", None)
        max_pv = getattr(c, "max_policy_version", None)
        if min_pv is None and isinstance(c.meta, dict):
            min_pv = c.meta.get("min_policy_version")
        if max_pv is None and isinstance(c.meta, dict):
            max_pv = c.meta.get("max_policy_version")
        if min_pv is not None and max_pv is not None and int(min_pv) != int(max_pv):
            mixed.append({
                "ep_id": c.ep_id,
                "chain_id": c.chain_id,
                "min_policy_version": int(min_pv),
                "max_policy_version": int(max_pv),
            })
    if mixed and not allow_mixed:
        preview = ", ".join(
            f"{m['chain_id']}[v{m['min_policy_version']}..v{m['max_policy_version']}]"
            for m in mixed[:5]
        )
        raise ValueError(
            f"loss_mode='gspo' detected {len(mixed)} mixed-weight-version chain(s) from retract hot-sync "
            f"({preview}); use --loss-mode icepop or pass --allow-gspo-mixed-versions to warn instead of raising"
        )
    return mixed


# ---------------------------------------------------------------------------
# Memory-efficient Chunked LM-Head Logprob & RL Loss (Pure PyTorch, unit-testable)
# ---------------------------------------------------------------------------


def _effective_sub_chunk(chunk_size: int, vocab_size: int, max_fp32_elements: int) -> int:
    sub = max(1, int(chunk_size))
    if max_fp32_elements > 0 and vocab_size > 0:
        cap = max(1, int(max_fp32_elements) // int(vocab_size))
        sub = min(sub, cap)
    return sub


def _chunk_logp_and_entropy_from_logits(
    logits_f32: torch.Tensor,
    target_ids: torch.Tensor,
    topk_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute exact log_p, exact detached entropy, and optional top-k log_probs from FP32 logits.

    Uses logsumexp directly without materializing a full second [C, V] log_softmax tensor!
    """
    lse = torch.logsumexp(logits_f32, dim=-1)  # [C]
    target_logits = logits_f32.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)  # [C]
    log_p = target_logits - lse  # [C], exact F.log_softmax(...)[target]

    head_lp = None
    if topk_ids is not None:
        head_logits = logits_f32.gather(-1, topk_ids)  # [C, K]
        head_lp = head_logits - lse.unsqueeze(-1)  # [C, K]

    with torch.no_grad():
        # Exact H(p) = logsumexp(z) - E_p[z]; computed in small slices to avoid doubling VRAM
        n_rows = logits_f32.shape[0]
        ent_parts: list[torch.Tensor] = []
        ent_slice = max(1, min(n_rows, 256))
        for i in range(0, n_rows, ent_slice):
            z = logits_f32[i : i + ent_slice]
            l_i = lse[i : i + ent_slice]
            p = torch.exp(z - l_i.unsqueeze(-1))
            ez = (p * z).sum(dim=-1)
            ent_parts.append((l_i - ez).clamp_min(0.0))
        entropy = torch.cat(ent_parts, dim=0)
    return log_p, entropy, head_lp


def compute_chunked_logprobs(
    hidden_states_sel: torch.Tensor,
    lm_head: nn.Module,
    target_ids: torch.Tensor,
    *,
    chunk_size: int = 2048,
    topk_ids: torch.Tensor | None = None,
    max_fp32_elements: int = DEFAULT_MAX_FP32_LOGIT_ELEMENTS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Forward-only chunked exact log-probs and entropy over selected hidden states [T, H].

    Returns (log_p [T], entropy [T], head_lp [T, K] or None) all float32.
    """
    n_tok = int(hidden_states_sel.shape[0])
    device = hidden_states_sel.device
    if n_tok == 0:
        empty = torch.empty(0, dtype=torch.float32, device=device)
        empty_k = torch.empty((0, topk_ids.shape[1]), dtype=torch.float32, device=device) if topk_ids is not None else None
        return empty, empty, empty_k

    vocab_size = int(getattr(lm_head, "out_features", 0) or lm_head.weight.shape[0])
    step = _effective_sub_chunk(chunk_size, vocab_size, max_fp32_elements)

    lp_list: list[torch.Tensor] = []
    ent_list: list[torch.Tensor] = []
    hlp_list: list[torch.Tensor] = []

    with torch.no_grad():
        for s in range(0, n_tok, step):
            e = min(n_tok, s + step)
            h_c = hidden_states_sel[s:e]
            logits = lm_head(h_c).float()
            tk_c = topk_ids[s:e] if topk_ids is not None else None
            lp_c, ent_c, hlp_c = _chunk_logp_and_entropy_from_logits(logits, target_ids[s:e], tk_c)
            lp_list.append(lp_c)
            ent_list.append(ent_c)
            if hlp_c is not None:
                hlp_list.append(hlp_c)
            del logits

    log_p = torch.cat(lp_list, dim=0)
    entropy = torch.cat(ent_list, dim=0)
    head_lp = torch.cat(hlp_list, dim=0) if topk_ids is not None else None
    return log_p, entropy, head_lp


def compute_chunked_rl_loss_and_grad(
    hidden_states_sel: torch.Tensor,
    lm_head: nn.Module,
    target_ids: torch.Tensor,
    rollout_logprobs: torch.Tensor,
    token_advantages: torch.Tensor,
    token_weight: float,
    *,
    loss_mode: str = "icepop",
    score_centering: str = "off",
    rollout_topk_ids: torch.Tensor | None = None,
    rollout_topk_logprobs: torch.Tensor | None = None,
    icepop_low: float = 0.5,
    icepop_high: float = 5.0,
    gspo_clip_low: float = 0.8,
    gspo_clip_high: float = 1.2,
    chunk_size: int = 2048,
    max_fp32_elements: int = DEFAULT_MAX_FP32_LOGIT_ELEMENTS,
    grad_scale: float = 1.0,
    ref_logprobs: torch.Tensor | None = None,
    kl_ref_coef: float = 0.0,
    token_weight_mults: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute exact RL loss + gradient wrt `hidden_states_sel` in bounded-VRAM chunks.

    Peak LM-head VRAM is bounded to ~2 * max_fp32_elements * 4B (~1.0 GB for 128M elements)
    regardless of sequence length (even at 128K context!).

    Supports:
      - `loss_mode="icepop"`: IcePop clipped IS ratio [icepop_low, icepop_high] + optional PEAR
        `score_centering` ("off" | "icepop" | "no_is") via `loss_opts.sc_correction`.
      - `loss_mode="gspo"`: sequence-level geometric-mean IS ratio exp(mean_t(log_p - old_log_p))
        clipped to [gspo_clip_low, gspo_clip_high] (default [0.8, 1.2]).

    Returns `(grad_hidden_states_sel, metrics_dict)`.
    Caller backprops into backbone with `hidden_states_sel.backward(grad_hidden_states_sel)`.
    """
    n_tok = int(hidden_states_sel.shape[0])
    device = hidden_states_sel.device
    grad_h = torch.zeros_like(hidden_states_sel)
    if n_tok == 0 or token_weight == 0.0:
        return grad_h, {
            "loss": 0.0,
            "n_tokens": n_tok,
            "entropy_sum": 0.0,
            "kl_approx_sum": 0.0,
            "kl_ref_sum": 0.0,
            "abs_lp_diff_sum": 0.0,
            "is_ratio_sum": 0.0,
            "is_ratio_max": 0.0,
            "n_clipped": 0,
            "sc_active_tokens": 0,
            "sc_q_mass_sum": 0.0,
            "sc_p_mass_sum": 0.0,
            "gspo_seq_ratio": None,
        }

    mode = str(loss_mode).strip().lower()
    sc_mode = str(score_centering).strip().lower()
    if mode not in ("icepop", "gspo"):
        raise ValueError(f"Unsupported loss_mode={loss_mode!r}; expected 'icepop' or 'gspo'")
    if sc_mode != "off" and mode != "icepop":
        raise ValueError(f"score_centering={sc_mode!r} requires loss_mode='icepop'")

    vocab_size = int(getattr(lm_head, "out_features", 0) or lm_head.weight.shape[0])
    step = _effective_sub_chunk(chunk_size, vocab_size, max_fp32_elements)

    # For GSPO, first obtain exact sequence-level geometric mean ratio via chunked no_grad pass
    gspo_seq_ratio: torch.Tensor | None = None
    gspo_seq_ratio_val: float | None = None
    if mode == "gspo":
        lp_all, _, _ = compute_chunked_logprobs(
            hidden_states_sel.detach(),
            lm_head,
            target_ids,
            chunk_size=chunk_size,
            topk_ids=None,
            max_fp32_elements=max_fp32_elements,
        )
        mean_delta = (lp_all - rollout_logprobs.float()).mean().clamp(-20.0, 20.0)
        gspo_seq_ratio = torch.exp(mean_delta).detach()
        gspo_seq_ratio_val = float(gspo_seq_ratio.item())
        del lp_all

    use_sc = bool(
        mode == "icepop"
        and sc_mode in ("icepop", "no_is")
        and rollout_topk_ids is not None
        and rollout_topk_logprobs is not None
    )
    weight_fn = loss_opts.sc_weight_fn("no_is" if sc_mode == "no_is" else "icepop", icepop_low, icepop_high)

    total_loss_t = torch.zeros((), dtype=torch.float64, device=device)
    entropy_sum_t = torch.zeros((), dtype=torch.float64, device=device)
    kl_sum_t = torch.zeros((), dtype=torch.float64, device=device)
    kl_ref_sum_t = torch.zeros((), dtype=torch.float64, device=device)
    abs_diff_sum_t = torch.zeros((), dtype=torch.float64, device=device)
    ratio_sum_t = torch.zeros((), dtype=torch.float64, device=device)
    ratio_max_t = torch.zeros((), dtype=torch.float64, device=device)
    n_clipped_t = torch.zeros((), dtype=torch.float64, device=device)
    sc_active_tokens = 0
    sc_q_mass_t = torch.zeros((), dtype=torch.float64, device=device)
    sc_p_mass_t = torch.zeros((), dtype=torch.float64, device=device)

    tw = float(token_weight)
    gs = float(grad_scale)
    kl_ref_c_coef = float(kl_ref_coef)
    use_kl_ref = bool(ref_logprobs is not None and kl_ref_c_coef > 0.0)

    for s in range(0, n_tok, step):
        e = min(n_tok, s + step)
        h_c = hidden_states_sel[s:e].detach().requires_grad_(True)
        tgt_c = target_ids[s:e]
        old_lp_c = rollout_logprobs[s:e].float()
        adv_c = token_advantages[s:e].float()
        tw_c: float | torch.Tensor = (tw * token_weight_mults[s:e].float()) if token_weight_mults is not None else tw
        tk_ids_c = rollout_topk_ids[s:e] if use_sc else None
        tk_lps_c = rollout_topk_logprobs[s:e].float() if use_sc else None

        logits = lm_head(h_c).float()
        log_p_c, ent_c, head_lp_c = _chunk_logp_and_entropy_from_logits(logits, tgt_c, tk_ids_c)

        delta_c = (log_p_c.detach() - old_lp_c).clamp(-20.0, 20.0)
        ratio_c = torch.exp(delta_c)

        if mode == "icepop":
            is_w_c = weight_fn(ratio_c)
            if use_sc and head_lp_c is not None and tk_lps_c is not None:
                corr_c, q_mass_c, p_mass_c = loss_opts.sc_correction(head_lp_c, tk_lps_c, weight_fn)
                per_tok_loss = -tw_c * adv_c * (is_w_c * log_p_c - corr_c)
                sc_active_tokens += int(e - s)
                with torch.no_grad():
                    sc_q_mass_t.add_(q_mass_c.detach().sum(dtype=torch.float64))
                    sc_p_mass_t.add_(p_mass_c.detach().sum(dtype=torch.float64))
            else:
                per_tok_loss = -tw_c * adv_c * (is_w_c * log_p_c)
            if sc_mode != "no_is":
                with torch.no_grad():
                    n_clipped_t.add_(((ratio_c < icepop_low) | (ratio_c > icepop_high)).sum(dtype=torch.float64))
        else:
            # GSPO: sequence-level geometric-mean ratio s_seq clipped to [gspo_clip_low, gspo_clip_high]
            assert gspo_seq_ratio is not None
            # Value = s_seq, grad wrt log_p_c = s_seq (standard GSPO / verl stop-grad formulation)
            s_t = gspo_seq_ratio * torch.exp(log_p_c - log_p_c.detach())
            surr1 = s_t * adv_c
            surr2 = torch.clamp(s_t, gspo_clip_low, gspo_clip_high) * adv_c
            per_tok_loss = -tw_c * torch.minimum(surr1, surr2)
            with torch.no_grad():
                clipped_mask = (
                    ((gspo_seq_ratio > gspo_clip_high) & (adv_c > 0.0))
                    | ((gspo_seq_ratio < gspo_clip_low) & (adv_c < 0.0))
                )
                n_clipped_t.add_(clipped_mask.sum(dtype=torch.float64))

        if use_kl_ref:
            assert ref_logprobs is not None
            ref_lp_c = ref_logprobs[s:e].float()
            # Schulman k3 non-negative KL(pi_theta || pi_ref) with outlier clamp for scaling stability
            diff_ref_c = (ref_lp_c - log_p_c).clamp(-10.0, 10.0)
            kl_ref_c = (torch.exp(diff_ref_c) - diff_ref_c - 1.0).clamp(max=20.0)
            per_tok_loss = per_tok_loss + (tw_c * kl_ref_c_coef) * kl_ref_c
            with torch.no_grad():
                kl_ref_sum_t.add_(kl_ref_c.detach().sum(dtype=torch.float64))

        chunk_loss = per_tok_loss.sum()
        scaled_loss = chunk_loss * gs
        (g_h_c,) = torch.autograd.grad(scaled_loss, (h_c,), retain_graph=False, create_graph=False)
        grad_h[s:e] = g_h_c.to(grad_h.dtype)

        with torch.no_grad():
            total_loss_t.add_(chunk_loss.detach().to(torch.float64))
            entropy_sum_t.add_(ent_c.sum(dtype=torch.float64))
            # Schulman k3 non-negative approx KL(q || p) = exp(log_p - old_lp) - (log_p - old_lp) - 1
            kl_c = ratio_c - delta_c - 1.0
            kl_sum_t.add_(kl_c.sum(dtype=torch.float64))
            abs_diff_sum_t.add_((log_p_c.detach() - old_lp_c).abs().sum(dtype=torch.float64))
            ratio_sum_t.add_(ratio_c.sum(dtype=torch.float64))
            torch.maximum(ratio_max_t, ratio_c.max().to(torch.float64), out=ratio_max_t)

        del logits, log_p_c, ent_c, head_lp_c, per_tok_loss, chunk_loss, scaled_loss, g_h_c, h_c

    (
        total_loss,
        entropy_sum,
        kl_sum,
        kl_ref_sum,
        abs_diff_sum,
        ratio_sum,
        ratio_max,
        n_clipped_f,
        sc_q_mass_sum,
        sc_p_mass_sum,
    ) = torch.stack(
        [
            total_loss_t,
            entropy_sum_t,
            kl_sum_t,
            kl_ref_sum_t,
            abs_diff_sum_t,
            ratio_sum_t,
            ratio_max_t,
            n_clipped_t,
            sc_q_mass_t,
            sc_p_mass_t,
        ]
    ).cpu().tolist()
    n_clipped = int(round(n_clipped_f))

    return grad_h, {
        "loss": float(total_loss),
        "n_tokens": n_tok,
        "entropy_sum": float(entropy_sum),
        "kl_approx_sum": float(kl_sum),
        "kl_ref_sum": float(kl_ref_sum),
        "abs_lp_diff_sum": float(abs_diff_sum),
        "is_ratio_sum": float(ratio_sum),
        "is_ratio_max": float(ratio_max),
        "n_clipped": n_clipped,
        "sc_active_tokens": sc_active_tokens,
        "sc_q_mass_sum": float(sc_q_mass_sum),
        "sc_p_mass_sum": float(sc_p_mass_sum),
        "gspo_seq_ratio": gspo_seq_ratio_val,
    }


def compute_chunked_rl_loss_checkpointed(
    hidden_states_sel: torch.Tensor,
    lm_head: nn.Module,
    target_ids: torch.Tensor,
    rollout_logprobs: torch.Tensor,
    token_advantages: torch.Tensor,
    token_weight: float,
    *,
    loss_mode: str = "icepop",
    score_centering: str = "off",
    rollout_topk_ids: torch.Tensor | None = None,
    rollout_topk_logprobs: torch.Tensor | None = None,
    icepop_low: float = 0.5,
    icepop_high: float = 5.0,
    gspo_clip_low: float = 0.8,
    gspo_clip_high: float = 1.2,
    chunk_size: int = 2048,
    max_fp32_elements: int = DEFAULT_MAX_FP32_LOGIT_ELEMENTS,
) -> torch.Tensor:
    """Alternative checkpoint-based differentiable scalar loss (uses torch.utils.checkpoint per chunk)."""
    n_tok = int(hidden_states_sel.shape[0])
    device = hidden_states_sel.device
    if n_tok == 0 or token_weight == 0.0:
        return hidden_states_sel.sum() * 0.0

    mode = str(loss_mode).strip().lower()
    sc_mode = str(score_centering).strip().lower()
    vocab_size = int(getattr(lm_head, "out_features", 0) or lm_head.weight.shape[0])
    step = _effective_sub_chunk(chunk_size, vocab_size, max_fp32_elements)
    weight_fn = loss_opts.sc_weight_fn("no_is" if sc_mode == "no_is" else "icepop", icepop_low, icepop_high)
    use_sc = bool(
        mode == "icepop"
        and sc_mode in ("icepop", "no_is")
        and rollout_topk_ids is not None
        and rollout_topk_logprobs is not None
    )

    gspo_seq_ratio: torch.Tensor | None = None
    if mode == "gspo":
        lp_all, _, _ = compute_chunked_logprobs(
            hidden_states_sel.detach(),
            lm_head,
            target_ids,
            chunk_size=chunk_size,
            max_fp32_elements=max_fp32_elements,
        )
        gspo_seq_ratio = torch.exp((lp_all - rollout_logprobs.float()).mean().clamp(-20.0, 20.0)).detach()

    tw = float(token_weight)

    def _chunk_fn(
        h_c: torch.Tensor,
        tgt_c: torch.Tensor,
        old_lp_c: torch.Tensor,
        adv_c: torch.Tensor,
        tk_ids_c: torch.Tensor | None,
        tk_lps_c: torch.Tensor | None,
    ) -> torch.Tensor:
        logits = lm_head(h_c).float()
        lse = torch.logsumexp(logits, dim=-1)
        log_p_c = logits.gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1) - lse
        if mode == "icepop":
            ratio_c = torch.exp((log_p_c.detach() - old_lp_c).clamp(-20.0, 20.0))
            is_w_c = weight_fn(ratio_c)
            if use_sc and tk_ids_c is not None and tk_lps_c is not None:
                head_lp_c = logits.gather(-1, tk_ids_c) - lse.unsqueeze(-1)
                corr_c, _, _ = loss_opts.sc_correction(head_lp_c, tk_lps_c, weight_fn)
                return (-tw * adv_c * (is_w_c * log_p_c - corr_c)).sum()
            return (-tw * adv_c * (is_w_c * log_p_c)).sum()
        assert gspo_seq_ratio is not None
        s_t = gspo_seq_ratio * torch.exp(log_p_c - log_p_c.detach())
        surr1 = s_t * adv_c
        surr2 = torch.clamp(s_t, gspo_clip_low, gspo_clip_high) * adv_c
        return (-tw * torch.minimum(surr1, surr2)).sum()

    total = torch.zeros((), dtype=torch.float32, device=device)
    for s in range(0, n_tok, step):
        e = min(n_tok, s + step)
        tk_ids_c = rollout_topk_ids[s:e] if use_sc else None
        tk_lps_c = rollout_topk_logprobs[s:e].float() if use_sc else None
        c_loss = torch_checkpoint(
            _chunk_fn,
            hidden_states_sel[s:e],
            target_ids[s:e],
            rollout_logprobs[s:e].float(),
            token_advantages[s:e].float(),
            tk_ids_c,
            tk_lps_c,
            use_reentrant=False,
        )
        total = total + c_loss
    return total


def serialize_entropy_guard_state(eg: Any) -> dict[str, Any]:
    """Extract JSON-serializable state from `EntropyGuard` for lossless checkpoint resume."""
    return {
        "base_lr": float(getattr(eg, "base_lr", 0.0)),
        "current_lr": float(getattr(eg, "current_lr", 0.0)),
        "baseline_samples": [float(x) for x in (getattr(eg, "baseline_samples", None) or [])],
        "base_entropy": getattr(eg, "base_entropy", None),
        "streak": int(getattr(eg, "streak", 0)),
        "raw_streak": int(getattr(eg, "raw_streak", 0)),
        "lr_multiplier": float(getattr(eg, "lr_multiplier", 1.0)),
        "lr_reductions": int(getattr(eg, "lr_reductions", 0)),
        "lag_override": getattr(eg, "lag_override", None),
        "lag_reductions": int(getattr(eg, "lag_reductions", 0)),
        "last_trigger_step": getattr(eg, "last_trigger_step", None),
        "last_step": getattr(eg, "last_step", None),
        "trigger_history": list(getattr(eg, "trigger_history", None) or []),
    }


def restore_entropy_guard_state(eg: Any, state: dict[str, Any]) -> None:
    """Restore `EntropyGuard` runtime state from `trainer_state.json`."""
    if not isinstance(state, dict):
        return
    for k in (
        "baseline_samples",
        "base_entropy",
        "streak",
        "raw_streak",
        "lr_multiplier",
        "lr_reductions",
        "lag_override",
        "lag_reductions",
        "last_trigger_step",
        "last_step",
        "trigger_history",
    ):
        if k in state and hasattr(eg, k):
            setattr(eg, k, state[k])


def compute_resume_lr_multiplier(
    global_step: int,
    resume_base_step: int,
    resume_warmup_steps: int,
    resumed_optimizer: bool,
) -> float:
    """Smooth LR ramp-in multiplier after resuming weights WITHOUT AdamW optimizer state."""
    if resumed_optimizer or resume_warmup_steps <= 0:
        return 1.0
    steps_since_resume = (int(global_step) - int(resume_base_step)) + 1
    if steps_since_resume <= 0:
        return 1.0 / float(resume_warmup_steps)
    if steps_since_resume < int(resume_warmup_steps):
        return float(steps_since_resume) / float(resume_warmup_steps)
    return 1.0


# ---------------------------------------------------------------------------
# Full-Param MoE Helpers: Scope Classifier, Block-FP8 [128,128], CPU FP32 AdamW
# ---------------------------------------------------------------------------

VALID_TRAIN_SCOPES = ("non_expert_bf16", "bf16_plus_ends8", "full_moe")
_EDGE8_EXPERT_LAYERS = frozenset({0, 1, 2, 3, 36, 37, 38, 39})
_LAYER_EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$"
)


def is_mid32_fp8_expert_name(name: str) -> bool:
    """True iff `name` is one of the 64 mid-32 (layers 4..35) block-FP8 MoE expert tensors."""
    m = _LAYER_EXPERT_RE.match(name)
    if not m:
        return False
    lid = int(m.group(1))
    return 4 <= lid <= 35


def quantize_block_fp8_128x128(
    w: torch.Tensor,
    *,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact `[128, 128]` block-wise `float8_e4m3fn` quantization for 3D MoE expert weights `[E, M, K]`.

    Matches the released mid-32 block-FP8 rollout checkpoint (`scale_max_diff <= 1e-10`) on GPU in ~1.5 ms/layer.
    Returns `(w_fp8 [E, M, K] float8_e4m3fn, scale_inv [E, M//128, K//128] float32)`.
    """
    if w.ndim != 3:
        raise ValueError(f"Expected 3D MoE expert tensor [E, M, K], got shape={tuple(w.shape)}")
    e, m, k = w.shape
    if m % block_size != 0 or k % block_size != 0:
        raise ValueError(f"Expert weight shape {tuple(w.shape)} not divisible by block_size={block_size}")
    fp8_max = 448.0
    blocks = w.float().view(e, m // block_size, block_size, k // block_size, block_size)
    amax = blocks.abs().amax(dim=(2, 4))
    scale_inv = (amax / fp8_max).clamp(min=1e-12)
    q = (blocks / scale_inv.unsqueeze(2).unsqueeze(4)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q.view(e, m, k).contiguous(), scale_inv.to(torch.float32).contiguous()


def dequantize_block_fp8_128x128(
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Inverse of `quantize_block_fp8_128x128`: reconstruct BF16 `[E, M, K]` from FP8 + `scale_inv`."""
    e, m, k = w_fp8.shape
    blocks = w_fp8.float().view(e, m // block_size, block_size, k // block_size, block_size)
    out = (blocks * scale_inv.float().unsqueeze(2).unsqueeze(4)).view(e, m, k)
    return out.to(dtype=dtype).contiguous()


_VISUAL_BLOCK_RE = re.compile(r"^model\.visual\.blocks\.(\d+)\.")


def classify_full_param_scope(
    name: str,
    *,
    train_scope: str,
    freeze_router: bool,
    freeze_visual: bool,
    unfreeze_hyper_connection: bool = False,
    split_visual_groups: bool = False,
) -> str | None:
    """Classify a `Qwen4MoeForConditionalGeneration` parameter name into an optimizer group or `None` (frozen).

    Always frozen:
      - `ngram_embedding` / `.ple.` (20.5B CPU PLE table)
      - `embed_tokens` (0.51B) & `lm_head` (0.51B)
      - `rotary_emb` & `self_attn.indexer` (discrete top-k index selector under `torch.no_grad()`)
      - `hyper_connection` (unless `unfreeze_hyper_connection=True`; freezing keeps Tier-2A fused Triton HC active!)
    """
    if train_scope not in VALID_TRAIN_SCOPES:
        raise ValueError(f"classify_full_param_scope called with invalid train_scope={train_scope!r}")
    if (
        "ngram_embedding" in name
        or ".ple." in name
        or "embed_tokens" in name
        or name.startswith("lm_head")
        or "rotary_emb" in name
        or ".indexer." in name
    ):
        return None
    if not unfreeze_hyper_connection and "hyper_connection" in name:
        return None
    if name.startswith("model.visual."):
        if freeze_visual:
            return None
        if not split_visual_groups:
            return "visual"
        if name.startswith("model.visual.patch_embed.") or name.startswith("model.visual.pos_embed"):
            return "visual_patch"
        m_vb = _VISUAL_BLOCK_RE.match(name)
        if m_vb is not None:
            return "visual_early" if int(m_vb.group(1)) <= 12 else "visual_upper"
        return "visual_upper"
    if ".mlp.gate." in name:
        return None if freeze_router else "router"
    m_exp = _LAYER_EXPERT_RE.match(name)
    if m_exp is not None:
        lid = int(m_exp.group(1))
        if train_scope == "non_expert_bf16":
            return None
        if train_scope == "bf16_plus_ends8":
            return "main" if lid in _EDGE8_EXPERT_LAYERS else None
        if train_scope == "full_moe":
            return "main"
        return None
    if name.startswith("model.language_model."):
        return "main"
    return None


class CPUOffloadAdamW(torch.optim.Optimizer):
    """Zero-dependency bit-exact FP32 CPU-offloaded AdamW for FSDP2 BF16 sharded GPU parameters.

    Keeps sharded BF16 parameters & BF16 gradients on GPU (`~10.8 GiB/GPU` for 35.3B on 16 GPUs,
    leaving `~85 GiB/GPU` for 128K single-sequence context!) while storing sharded FP32
    `master_weight`, `exp_avg`, and `exp_avg_sq` on host CPU RAM (`~212 GB/node` on 2-node 16-GPU).
    Zero forward/backward PCIe slowdown; exact FP32 updates even at `LR = 1.2e-6`.
    """

    def __init__(
        self,
        params: Any,
        *,
        lr: float = 1e-6,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        cpu_threads: int = 12,
    ) -> None:
        defaults = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        super().__init__(params, defaults)
        self.cpu_threads = max(1, int(cpu_threads))
        # Eagerly initialize FP32 CPU master weights from initial GPU shards so precision starts exact
        for group in self.param_groups:
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                p_local = p.to_local() if hasattr(p, "to_local") else p
                if p_local.numel() == 0:
                    continue
                st = self.state[p]
                st["step"] = 0
                st["master"] = p_local.detach().to(device="cpu", dtype=torch.float32).contiguous()
                st["exp_avg"] = torch.zeros_like(st["master"])
                st["exp_avg_sq"] = torch.zeros_like(st["master"])

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        prev_threads = torch.get_num_threads()
        if self.cpu_threads > prev_threads:
            try:
                torch.set_num_threads(self.cpu_threads)
            except Exception:
                pass
        try:
            for group in self.param_groups:
                lr = float(group["lr"])
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                wd = float(group["weight_decay"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g_local = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                    p_local = p.to_local() if hasattr(p, "to_local") else p
                    if g_local.numel() == 0 or p_local.numel() == 0:
                        continue
                    st = self.state[p]
                    if "master" not in st:
                        st["step"] = 0
                        st["master"] = p_local.detach().to(device="cpu", dtype=torch.float32).contiguous()
                        st["exp_avg"] = torch.zeros_like(st["master"])
                        st["exp_avg_sq"] = torch.zeros_like(st["master"])

                    st["step"] += 1
                    t = st["step"]
                    master = st["master"]
                    exp_avg = st["exp_avg"]
                    exp_avg_sq = st["exp_avg_sq"]

                    g_cpu = g_local.detach().to(device="cpu", non_blocking=False).float()
                    if wd != 0.0:
                        master.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(g_cpu, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_cpu, g_cpu, value=1.0 - beta2)
                    bc1 = 1.0 - (beta1 ** t)
                    bc2 = 1.0 - (beta2 ** t)
                    step_size = lr / bc1
                    denom = exp_avg_sq.sqrt().div_(math.sqrt(bc2)).add_(eps)
                    master.addcdiv_(exp_avg, denom, value=-step_size)

                    p_local.data.copy_(master.to(dtype=p_local.dtype), non_blocking=False)
                    del g_cpu, denom
        finally:
            if torch.get_num_threads() != prev_threads:
                try:
                    torch.set_num_threads(prev_threads)
                except Exception:
                    pass
        return loss


def _malloc_trim_best_effort() -> None:
    """Return freed glibc heap arenas back to the OS kernel (prevents cgroup RSS creep during boot)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def resolve_ple_cache_dir(args: argparse.Namespace) -> Path | None:
    """`--ple-shared-cache-dir` (or `SIMPLE_RUA_PLE_CACHE_DIR`); None disables the shared PLE mmap."""
    raw = str(getattr(args, "ple_shared_cache_dir", "") or "").strip()
    return Path(raw) if raw else None


def _dedup_model_ple_shm(
    base_model: nn.Module,
    model_path: str | Path,
    *,
    allow_write: bool,
    cache_dir: Path | None,
) -> float:
    """Deduplicate frozen 41 GiB CPU PLE `ngram_embedding` across local ranks via a shared read-only mmap.

    `cache_dir` should live on a RAM-backed filesystem (tmpfs). Returns total deduplicated GiB on this
    rank (0.0 if `cache_dir` is None or has insufficient space). Memory-only: the values are unchanged.
    """
    import hashlib as _hashlib

    if cache_dir is None:
        return 0.0
    ngram_named: list[tuple[str, nn.Parameter]] = []
    for name, p in base_model.named_parameters():
        if "ngram_embedding" in name:
            p.requires_grad_(False)
            assert p.device.type == "cpu", f"Expected {name} on CPU, got {p.device}"
            ngram_named.append((name, p))
    if not ngram_named:
        return 0.0

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    shm_free_b = shutil.disk_usage(cache_dir).free
    need_b = sum(p.numel() * p.element_size() for _, p in ngram_named)
    saved_gb = 0.0
    resolved_mp = Path(model_path).resolve()
    for p_name, p in ngram_named:
        nbytes = p.numel() * p.element_size()
        head_bytes = p.detach().reshape(-1)[:16].contiguous().view(torch.uint8).numpy().tobytes()
        sig = _hashlib.sha256(
            f"{resolved_mp}|{p_name}|{tuple(p.shape)}|{p.dtype}|".encode() + head_bytes
        ).hexdigest()[:16]
        cache_file = cache_dir / f"ple_{sig}.bin"
        cache_ready = cache_file.is_file() and cache_file.stat().st_size == nbytes
        if not cache_ready and allow_write and shm_free_b > need_b + 32 * (1024**3):
            tmp_f = cache_dir / f".ple_{sig}.tmp.{os.getpid()}"
            flat_u8 = p.detach().contiguous().view(-1).view(torch.uint8)
            chunk_b = 64 * 1024 * 1024
            with open(tmp_f, "wb") as fh:
                for off in range(0, nbytes, chunk_b):
                    fh.write(memoryview(flat_u8[off : off + chunk_b].numpy()))
            os.replace(tmp_f, cache_file)
            cache_ready = cache_file.is_file() and cache_file.stat().st_size == nbytes
        if cache_ready:
            shared_view = (
                torch.from_file(str(cache_file), shared=True, size=nbytes, dtype=torch.uint8)
                .view(p.dtype)
                .view(p.shape)
            )
            p.data = shared_view
            saved_gb += nbytes / (1024**3)
    gc.collect()
    _malloc_trim_best_effort()
    return saved_gb


def load_full_param_weights_into_model(
    base_model: nn.Module,
    ckpt_dir: str | Path,
    *,
    dequant_device: torch.device | None = None,
) -> dict[str, Any]:
    """Stream safetensors shards (BF16 and/or `[128,128]` block-FP8 + `_scale_inv`) into `base_model` on CPU.

    Streams one tensor at a time (peak extra host RAM < 1 GiB/rank instead of 40 GiB/rank!) and optionally
    runs block-FP8 dequantization on `dequant_device` (GPU) for ~25x faster resume loading.
    """
    from safetensors import safe_open  # type: ignore

    cdir = Path(ckpt_dir)
    if cdir.is_file():
        sf_files = [cdir]
    else:
        sf_files = sorted(cdir.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors files found in --resume-weights-dir: {ckpt_dir}")

    named_params = dict(base_model.named_parameters())
    scale_tensors: dict[str, torch.Tensor] = {}
    for sf_p in sf_files:
        with safe_open(str(sf_p), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith("_scale_inv"):
                    scale_tensors[k[:-len("_scale_inv")]] = f.get_tensor(k)

    n_bf16 = 0
    n_fp8_deq = 0
    n_skipped_ngram = 0
    dq_dev = dequant_device if (dequant_device is not None and dequant_device.type == "cuda" and torch.cuda.is_available()) else None
    with torch.no_grad():
        for sf_p in sf_files:
            with safe_open(str(sf_p), framework="pt", device="cpu") as f:
                for name in f.keys():
                    if name.endswith("_scale_inv") or name not in named_params:
                        continue
                    if "ngram_embedding" in name:
                        # CPU PLE table is always frozen & may already be backed by the shared PLE mmap!
                        n_skipped_ngram += 1
                        continue
                    p = named_params[name]
                    t = f.get_tensor(name)
                    if t.dtype == torch.float8_e4m3fn and name in scale_tensors:
                        s_inv = scale_tensors[name]
                        if dq_dev is not None:
                            t_val = dequantize_block_fp8_128x128(
                                t.to(dq_dev), s_inv.to(dq_dev), dtype=p.dtype
                            ).to(device=p.device)
                        else:
                            t_val = dequantize_block_fp8_128x128(t, s_inv, dtype=p.dtype)
                        n_fp8_deq += 1
                    else:
                        t_val = t.to(dtype=p.dtype)
                        n_bf16 += 1
                    if tuple(t_val.shape) != tuple(p.shape):
                        raise ValueError(
                            f"Resume shape mismatch for {name}: ckpt={tuple(t_val.shape)} vs model={tuple(p.shape)}"
                        )
                    p.data.copy_(t_val)
                    del t, t_val
    if dq_dev is not None:
        torch.cuda.empty_cache()
    gc.collect()
    _malloc_trim_best_effort()
    return {
        "ckpt_dir": str(cdir),
        "n_files": len(sf_files),
        "n_loaded_bf16": n_bf16,
        "n_loaded_fp8_dequant": n_fp8_deq,
        "n_skipped_ngram": n_skipped_ngram,
        "n_total_loaded": n_bf16 + n_fp8_deq,
    }


def _sum_tensors_zero(obj: Any) -> torch.Tensor | None:
    """Extract a `0.0 * sum(all_tensors)` scalar from any tensor/tuple/list/dict/ModelOutput for FSDP2 lockstep."""
    found: list[torch.Tensor] = []

    def _walk(x: Any) -> None:
        if isinstance(x, torch.Tensor):
            found.append(x)
        elif isinstance(x, (tuple, list)):
            for it in x:
                _walk(it)
        elif isinstance(x, dict):
            for v in x.values():
                _walk(v)
        elif hasattr(x, "values") and callable(x.values):
            for v in x.values():
                _walk(v)

    _walk(obj)
    if not found:
        return None
    acc = found[0].sum() * 0.0
    for t in found[1:]:
        acc = acc + (t.sum() * 0.0).to(dtype=acc.dtype)
    return acc


def _attach_visual_block_checkpointing(blocks: nn.ModuleList, ckpt_state: dict[str, Any]) -> None:
    """Wrap each Qwen4MoeVisionBlock.forward with non-reentrant activation checkpointing + CPU offload for multi-image slots."""
    for blk in blocks:
        orig_forward = blk.forward

        def _make_wrapped(fn):
            def _wrapped(hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
                if not ckpt_state.get("enabled", False) or not torch.is_grad_enabled():
                    return fn(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings, **kwargs)
                vis_bytes = int(hidden_states.numel() * hidden_states.element_size()) if isinstance(hidden_states, torch.Tensor) else 0
                use_vis_offload = bool(ckpt_state.get("offload", False) or vis_bytes >= 32 * 1024 * 1024)
                off_ctx = _pageable_activation_offload_ctx(min_bytes=8 * 1024 * 1024) if use_vis_offload else nullcontext()
                if position_embeddings is not None:
                    cos, sin = position_embeddings

                    def _custom(hs, cu, c, s):
                        return fn(hs, cu_seqlens=cu, position_embeddings=(c, s), **dict(kwargs))

                    with off_ctx:
                        return torch_checkpoint(_custom, hidden_states, cu_seqlens, cos, sin, use_reentrant=False)

                def _custom_no_pos(hs, cu):
                    return fn(hs, cu_seqlens=cu, position_embeddings=None, **dict(kwargs))

                with off_ctx:
                    return torch_checkpoint(_custom_no_pos, hidden_states, cu_seqlens, use_reentrant=False)

            return _wrapped

        blk.forward = _make_wrapped(orig_forward)


def _move_module_except(module: nn.Module, device: torch.device, ignored_params: set[nn.Parameter]) -> None:
    """Move all non-ignored, non-DTensor params and all buffers of `module` to `device`."""
    from torch.distributed.tensor import DTensor

    for sub in module.modules():
        for pname, p in list(sub._parameters.items()):
            if p is None or p in ignored_params or isinstance(p, DTensor):
                continue
            if p.device != device:
                sub._parameters[pname] = nn.Parameter(p.data.to(device), requires_grad=p.requires_grad)
        for bname, b in list(sub._buffers.items()):
            if b is None or isinstance(b, DTensor):
                continue
            if b.device != device:
                sub._buffers[bname] = b.to(device)


def _attach_decoder_layer_checkpointing(layers: nn.ModuleList, ckpt_state: dict[str, Any]) -> None:
    """Wrap each Qwen4MoeTextDecoderLayer.forward with non-reentrant activation checkpointing + strided pageable CPU offload."""
    for layer_idx, layer in enumerate(layers):
        orig_forward = layer.forward

        def _make_wrapped(l_idx: int, fn):
            def _wrapped(
                hidden_states,
                position_embeddings,
                attention_mask=None,
                conv_mask=None,
                cache=None,
                ple_input_ids=None,
                **kwargs,
            ):
                if not ckpt_state.get("enabled", False) or not torch.is_grad_enabled():
                    return fn(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=attention_mask,
                        conv_mask=conv_mask,
                        cache=cache,
                        ple_input_ids=ple_input_ids,
                        **kwargs,
                    )

                is_offload = bool(ckpt_state.get("offload", False))
                if not is_offload and ckpt_state.get("slot_allow_ckpt_skip", False):
                    skip_every = int(ckpt_state.get("ckpt_skip_every", 0) or 0)
                    if skip_every > 0 and (l_idx % skip_every) == 0:
                        return fn(
                            hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=attention_mask,
                            conv_mask=conv_mask,
                            cache=None,
                            ple_input_ids=ple_input_ids,
                            **kwargs,
                        )

                def _custom(hs, cos, sin, am, cm, pids):
                    # Shallow-copy kwargs so upstream `kwargs.pop("cu_seq_lens_q", None)` cannot drop keys on recompute!
                    return fn(
                        hs,
                        position_embeddings=(cos, sin),
                        attention_mask=am,
                        conv_mask=cm,
                        cache=None,
                        ple_input_ids=pids,
                        **dict(kwargs),
                    )

                use_layer_offload = False
                if is_offload:
                    stride = max(1, int(ckpt_state.get("offload_layer_stride", 2)))
                    mid_thresh = int(ckpt_state.get("offload_mid_seq_thresh", 82000))
                    mid_stride = max(1, int(ckpt_state.get("offload_mid_stride", 4)))
                    full_thresh = int(ckpt_state.get("offload_full_seq_thresh", 90000))
                    seq_len = int(hidden_states.shape[1]) if hidden_states.ndim >= 2 else 0
                    if full_thresh > 0 and seq_len >= full_thresh:
                        eff_stride = 1
                    elif stride >= 2 and mid_thresh > 0 and seq_len < mid_thresh and mid_stride > stride:
                        eff_stride = mid_stride
                    else:
                        eff_stride = stride
                    use_layer_offload = (l_idx % eff_stride) == 0

                cos, sin = position_embeddings
                off_ctx = _pageable_activation_offload_ctx() if use_layer_offload else nullcontext()
                with off_ctx:
                    return torch_checkpoint(
                        _custom,
                        hidden_states,
                        cos,
                        sin,
                        attention_mask,
                        conv_mask,
                        ple_input_ids,
                        use_reentrant=False,
                    )

            return _wrapped

        layer.forward = _make_wrapped(layer_idx, orig_forward)


def _assign_items_to_slots_with_heavy_cap(
    items: Sequence[Any],
    world_size: int,
    *,
    item_len_fn: Callable[[Any], int],
    item_cost_fn: Callable[[Any], float],
    item_key_fn: Callable[[Any], str],
    heavy_seq_thresh: int = 85000,
    offload_seq_thresh: int = 60000,
    max_heavy_per_slot: int = 0,
) -> tuple[list[list[Any | None]], list[float], int, int, int]:
    """Assign scheduled items (chains or packed bins) into synchronized FSDP2 slots across `world_size` ranks.

    When `0 < max_heavy_per_slot < world_size` and `heavy_seq_thresh > 0` and any item has
    `item_len_fn(x) >= heavy_seq_thresh`:
      - Guarantees EVERY synchronized FSDP2 slot contains AT MOST `max_heavy_per_slot` heavy items
        (bounding peak concurrent stride-1 pageable host RAM across all ranks!).
      - Pairs heavy items (on Ranks 0..k-1) preferentially with zero-offload `< offload_seq_thresh`
        companions (longest first to keep companion GPUs busy at 0 host RAM), falling back to
        `offload_seq_thresh <= len < heavy_seq_thresh` (shortest first) and then `None` dummy slots.
      - Schedules all remaining `< heavy_seq_thresh` items via standard cost-balanced LPT.
    Otherwise runs standard cost-balanced LPT identically.

    Returns: `(slots, rank_costs, n_dummy, n_heavy_items, max_heavy_in_any_slot)`.
    """
    w = max(1, int(world_size))
    h_thresh = int(heavy_seq_thresh)
    o_thresh = max(0, min(int(offload_seq_thresh), h_thresh)) if h_thresh > 0 else max(0, int(offload_seq_thresh))
    k_cap = int(max_heavy_per_slot)

    def _run_lpt(pool: Sequence[Any]) -> list[list[Any | None]]:
        if not pool:
            return []
        ordered_p = sorted(pool, key=lambda x: (-item_cost_fn(x), -item_len_fn(x), item_key_fn(x)))
        r_buckets: list[list[Any | None]] = [[] for _ in range(w)]
        r_costs = [0.0] * w
        for x in ordered_p:
            r = min(range(w), key=lambda idx: (r_costs[idx], len(r_buckets[idx]), idx))
            r_buckets[r].append(x)
            r_costs[r] += item_cost_fn(x)
        n_s = max(1, max(len(rb) for rb in r_buckets))
        for rb in r_buckets:
            while len(rb) < n_s:
                rb.append(None)
        return [[r_buckets[r][s] for r in range(w)] for s in range(n_s)]

    heavy_items = [x for x in items if h_thresh > 0 and item_len_fn(x) >= h_thresh]
    n_heavy = len(heavy_items)

    if k_cap <= 0 or k_cap >= w or h_thresh <= 0 or n_heavy == 0:
        slots = _run_lpt(items)
    else:
        heavy_sorted = sorted(heavy_items, key=lambda x: (-item_cost_fn(x), -item_len_fn(x), item_key_fn(x)))
        zero_off = sorted(
            [x for x in items if item_len_fn(x) < o_thresh],
            key=lambda x: (-item_len_fn(x), item_key_fn(x)),
        )
        mid_off = sorted(
            [x for x in items if o_thresh <= item_len_fn(x) < h_thresh],
            key=lambda x: (item_len_fn(x), item_key_fn(x)),
        )

        heavy_slots: list[list[Any | None]] = []
        z_idx = 0
        m_idx = 0
        # Spread heavy offload bins round-robin across multi-node hosts (8 ranks/node)
        # so Node 0 never absorbs all k_cap heavy CPU-offload ranks alone!
        local_w = 8 if (w > 8 and w % 8 == 0) else w
        nnodes = max(1, w // local_w)
        heavy_rank_order = [
            ((j % nnodes) * local_w) + (j // nnodes)
            for j in range(w)
        ]
        for i in range(0, len(heavy_sorted), k_cap):
            chunk = heavy_sorted[i : i + k_cap]
            slot: list[Any | None] = [None] * w
            for j, h_item in enumerate(chunk):
                slot[heavy_rank_order[j]] = h_item
            for j in range(len(chunk), w):
                r_pos = heavy_rank_order[j]
                if z_idx < len(zero_off):
                    slot[r_pos] = zero_off[z_idx]
                    z_idx += 1
                elif m_idx < len(mid_off):
                    slot[r_pos] = mid_off[m_idx]
                    m_idx += 1
            heavy_slots.append(slot)

        remaining = zero_off[z_idx:] + mid_off[m_idx:]
        normal_slots = _run_lpt(remaining)
        slots = heavy_slots + normal_slots

    rank_costs = [0.0] * w
    n_dummy = 0
    max_heavy_in_slot = 0
    for s in slots:
        h_in_s = 0
        for r, x in enumerate(s):
            if x is None:
                n_dummy += 1
            else:
                rank_costs[r] += item_cost_fn(x)
                if h_thresh > 0 and item_len_fn(x) >= h_thresh:
                    h_in_s += 1
        if h_in_s > max_heavy_in_slot:
            max_heavy_in_slot = h_in_s

    return slots, rank_costs, n_dummy, n_heavy, max_heavy_in_slot


def schedule_lpt_slots(
    chains: Sequence[tito_dataset.ChainItem],
    world_size: int,
    *,
    filter_inactive: bool = False,
    require_nonzero_weight: bool = True,
    cost_exponent: float = 1.3,
    heavy_seq_thresh: int = 85000,
    offload_seq_thresh: int = 60000,
    max_heavy_per_slot: int = 0,
) -> tuple[list[list[tito_dataset.ChainItem | None]], dict[str, Any]]:
    """Greedy Longest-Processing-Time (LPT) sequence length balancing across `world_size` FSDP2 ranks.

    Uses `seq_len ** cost_exponent` (default 1.3 for hybrid QSA+GDN compute/activation cost) to assign
    active chains greedily to the rank with smallest cumulative cost (tie-breaking by fewest items).
    When `max_heavy_per_slot > 0`, enforces a strict per-slot concurrency cap on `>= heavy_seq_thresh`
    episodes so concurrent stride-1 pageable CPU offload never breaches host cgroup RAM.
    """
    w = max(1, int(world_size))
    n_in = len(chains)
    if filter_inactive:
        active = [
            c
            for c in chains
            if c.n_asst_tokens > 0 and (not require_nonzero_weight or float(c.token_weight) != 0.0)
        ]
    else:
        active = list(chains)
    n_skipped = n_in - len(active)

    if not active:
        stats = {
            "sequence_packing": False,
            "n_chains_in": n_in,
            "n_active_chains": 0,
            "n_skipped_inactive_chains": n_skipped,
            "n_bins": 0,
            "n_slots": 0,
            "n_dummy_slots": 0,
            "heavy_seq_thresh": int(heavy_seq_thresh),
            "max_heavy_offload_ranks_per_slot": int(max_heavy_per_slot),
            "n_heavy_bins": 0,
            "max_heavy_in_any_slot": 0,
            "cost_exponent": float(cost_exponent),
            "rank_seq_tokens": [0] * w,
            "rank_max_seq_len": [0] * w,
            "rank_cost_imbalance": 1.0,
        }
        return [], stats

    exp = float(cost_exponent)

    def _chain_cost(c: tito_dataset.ChainItem) -> float:
        return float(max(1, c.expanded_len)) ** exp

    slots, rank_costs, n_dummy, n_heavy, max_heavy_in_slot = _assign_items_to_slots_with_heavy_cap(
        active,
        w,
        item_len_fn=lambda c: int(c.expanded_len),
        item_cost_fn=_chain_cost,
        item_key_fn=lambda c: str(c.chain_id),
        heavy_seq_thresh=int(heavy_seq_thresh),
        offload_seq_thresh=int(offload_seq_thresh),
        max_heavy_per_slot=int(max_heavy_per_slot),
    )
    max_slots = len(slots)
    rank_seq_tokens = [sum(s[r].expanded_len for s in slots if s[r] is not None) for r in range(w)]
    rank_max_seq_len = [max((s[r].expanded_len for s in slots if s[r] is not None), default=0) for r in range(w)]
    min_c = min(rank_costs)
    max_c = max(rank_costs)
    imbalance = round(max_c / min_c, 4) if min_c > 0.0 else float("inf")

    stats = {
        "sequence_packing": False,
        "n_chains_in": n_in,
        "n_active_chains": len(active),
        "n_skipped_inactive_chains": n_skipped,
        "n_bins": len(active),
        "n_slots": max_slots,
        "n_dummy_slots": n_dummy,
        "heavy_seq_thresh": int(heavy_seq_thresh),
        "max_heavy_offload_ranks_per_slot": int(max_heavy_per_slot),
        "n_heavy_bins": n_heavy,
        "max_heavy_in_any_slot": max_heavy_in_slot,
        "cost_exponent": exp,
        "rank_seq_tokens": rank_seq_tokens,
        "rank_max_seq_len": rank_max_seq_len,
        "rank_cost_imbalance": imbalance,
    }
    return slots, stats


def schedule_packed_lpt_slots(
    chains: Sequence[tito_dataset.ChainItem],
    world_size: int,
    *,
    pack_max_tokens: int = 58000,
    filter_inactive: bool = False,
    require_nonzero_weight: bool = True,
    cost_exponent: float = 1.3,
    heavy_seq_thresh: int = 85000,
    offload_seq_thresh: int = 60000,
    max_heavy_per_slot: int = 0,
) -> tuple[list[list[list[tito_dataset.ChainItem] | None]], dict[str, Any]]:
    """Zero-leakage bin-packing + LPT rank-balanced scheduler (`--sequence-packing`).

    1. Long chains (`expanded_len >= pack_max_tokens`) stay singleton bins (preserving per-rank pageable
       stride-2/stride-1 offload without inflating peak VRAM).
    2. Seeds at least `min(n_active, world_size)` bins from the longest chains so packing never leaves
       an FSDP2 rank idle on a dummy slot while another rank runs a packed bin.
    3. Greedily packs remaining chains (descending length) into the least-loaded open bin where
       `bin_tokens + chain.expanded_len <= pack_max_tokens` (opening a new bin if none fits).
    4. Assigns bins across `world_size` ranks via LPT (`bin_cost = sum(len)^cost_exponent`), enforcing
       `max_heavy_per_slot` per synchronized FSDP2 slot when enabled.
    """
    w = max(1, int(world_size))
    cap = max(1, int(pack_max_tokens))
    n_in = len(chains)
    if filter_inactive:
        active = [
            c
            for c in chains
            if c.n_asst_tokens > 0 and (not require_nonzero_weight or float(c.token_weight) != 0.0)
        ]
    else:
        active = list(chains)
    n_skipped = n_in - len(active)

    if not active:
        stats = {
            "sequence_packing": True,
            "pack_max_tokens": cap,
            "n_chains_in": n_in,
            "n_active_chains": 0,
            "n_skipped_inactive_chains": n_skipped,
            "n_bins": 0,
            "avg_chains_per_bin": 0.0,
            "n_slots": 0,
            "n_dummy_slots": 0,
            "heavy_seq_thresh": int(heavy_seq_thresh),
            "max_heavy_offload_ranks_per_slot": int(max_heavy_per_slot),
            "n_heavy_bins": 0,
            "max_heavy_in_any_slot": 0,
            "cost_exponent": float(cost_exponent),
            "rank_seq_tokens": [0] * w,
            "rank_max_seq_len": [0] * w,
            "rank_cost_imbalance": 1.0,
        }
        return [], stats

    exp = float(cost_exponent)
    ordered = sorted(active, key=lambda c: (-c.expanded_len, c.chain_id))

    bins: list[list[tito_dataset.ChainItem]] = []
    bin_lens: list[int] = []
    bin_imgs: list[int] = []
    img_cap = 128

    # Seed `min(len(ordered), w)` bins so we never under-utilize FSDP2 ranks!
    n_seed = min(len(ordered), w)
    for c in ordered[:n_seed]:
        bins.append([c])
        bin_lens.append(int(c.expanded_len))
        bin_imgs.append(len(c.image_sha256s or ()))

    # Pack remaining chains into the least-loaded eligible bin (keeping >= cap chains as singletons,
    # and respecting img_cap so multi-cam episodes never stack >128 images into one ViT SDPA call)
    for c in ordered[n_seed:]:
        cl = int(c.expanded_len)
        ci = len(c.image_sha256s or ())
        best_idx = -1
        if cl < cap and ci < img_cap:
            best_len = cap + 1
            for bi, bl in enumerate(bin_lens):
                if bl < cap and (bl + cl) <= cap and (bin_imgs[bi] + ci) <= img_cap and bl < best_len:
                    best_len = bl
                    best_idx = bi
        if best_idx >= 0:
            bins[best_idx].append(c)
            bin_lens[best_idx] += cl
            bin_imgs[best_idx] += ci
        else:
            bins.append([c])
            bin_lens.append(cl)
            bin_imgs.append(ci)

    def _bin_len(b: list[tito_dataset.ChainItem]) -> int:
        return sum(int(c.expanded_len) for c in b)

    def _bin_cost(b: list[tito_dataset.ChainItem]) -> float:
        return float(max(1, _bin_len(b))) ** exp

    slots, rank_costs, n_dummy, n_heavy, max_heavy_in_slot = _assign_items_to_slots_with_heavy_cap(
        bins,
        w,
        item_len_fn=_bin_len,
        item_cost_fn=_bin_cost,
        item_key_fn=lambda b: str(b[0].chain_id),
        heavy_seq_thresh=int(heavy_seq_thresh),
        offload_seq_thresh=int(offload_seq_thresh),
        max_heavy_per_slot=int(max_heavy_per_slot),
    )
    max_slots = len(slots)
    rank_seq_tokens = [
        sum(_bin_len(s[r]) for s in slots if s[r] is not None) for r in range(w)
    ]
    rank_max_seq_len = [
        max((_bin_len(s[r]) for s in slots if s[r] is not None), default=0) for r in range(w)
    ]
    min_c = min(rank_costs)
    max_c = max(rank_costs)
    imbalance = round(max_c / min_c, 4) if min_c > 0.0 else float("inf")

    stats = {
        "sequence_packing": True,
        "pack_max_tokens": cap,
        "n_chains_in": n_in,
        "n_active_chains": len(active),
        "n_skipped_inactive_chains": n_skipped,
        "n_bins": len(bins),
        "avg_chains_per_bin": round(len(active) / max(1, len(bins)), 3),
        "n_slots": max_slots,
        "n_dummy_slots": n_dummy,
        "heavy_seq_thresh": int(heavy_seq_thresh),
        "max_heavy_offload_ranks_per_slot": int(max_heavy_per_slot),
        "n_heavy_bins": n_heavy,
        "max_heavy_in_any_slot": max_heavy_in_slot,
        "cost_exponent": exp,
        "rank_seq_tokens": rank_seq_tokens,
        "rank_max_seq_len": rank_max_seq_len,
        "rank_cost_imbalance": imbalance,
    }
    return slots, stats


class _AllRankSyncedError(RuntimeError):
    """Exception raised symmetrically on ALL ranks (e.g. Rank-0 prep_error broadcast) before NCCL collectives."""


class Qwen4FSDP2RLActor:
    """Resident multi-GPU FSDP2 Qwen4-35B-A3B full-parameter RL trainer."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        if not str(getattr(args, "model_path", "") or "").strip():
            raise ValueError("--model-path is required (BF16 Hugging Face checkpoint of the policy)")
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.local_rank = int(os.environ.get("LOCAL_RANK", str(self.rank)))
        self.device = torch.device(f"cuda:{self.local_rank}")
        torch.cuda.set_device(self.device)

        # Lightweight CPU Gloo process group for polling / control-plane broadcasts (ZERO GPU spin while idle!)
        self.cpu_group = None
        if dist.is_initialized():
            self.cpu_group = dist.new_group(backend="gloo", timeout=timedelta(hours=12))

        self.stability_info = apply_hopper_stability_guards(
            chunked_qsa_indexer=not bool(getattr(args, "no_chunked_qsa_indexer", False))
        )
        self.fast_kernels_enabled = bool(getattr(args, "fast_kernels", False))
        self._fast_kernels_mod: Any = None
        if self.fast_kernels_enabled:
            from . import fast_kernels as _qfk

            self._fast_kernels_mod = _qfk
            fk_status = _qfk.apply_qwen4_fast_kernels(
                fast_qsa_indexer=True,
                fast_hyper_connection=True,
                fast_moe_experts=True,
                fast_gdn=True,
            )
            self.stability_info["fast_kernels"] = fk_status
            self._log(f"Enabled Tier-1.5 + Tier-2 fast kernels (`--fast-kernels`): {fk_status}")
        else:
            self.stability_info["fast_kernels"] = False

        offload_stride = max(1, int(getattr(args, "offload_layer_stride", 2)))
        offload_mid_thresh = int(getattr(args, "offload_mid_seq_thresh", 82000))
        offload_mid_stride = max(1, int(getattr(args, "offload_mid_stride", 4)))
        offload_full_thresh = int(getattr(args, "offload_full_seq_thresh", 90000))
        ckpt_skip_every = max(0, int(getattr(args, "ckpt_skip_every", 0) or 0))
        ckpt_skip_max_seq = max(0, int(getattr(args, "ckpt_skip_max_seq", 50000) or 0))
        self.ckpt_state: dict[str, Any] = {
            "enabled": True,
            "offload": False,
            "offload_layer_stride": offload_stride,
            "offload_mid_seq_thresh": offload_mid_thresh,
            "offload_mid_stride": offload_mid_stride,
            "offload_full_seq_thresh": offload_full_thresh,
            "ckpt_skip_every": ckpt_skip_every,
            "slot_allow_ckpt_skip": False,
        }
        self.stability_info["offload_mode"] = (
            f"per_rank_pageable_mid{offload_mid_stride}_stride{offload_stride}"
        )
        self.stability_info["offload_pin_memory"] = False
        self.stability_info["offload_mid_seq_thresh"] = offload_mid_thresh
        self.stability_info["offload_mid_stride"] = offload_mid_stride
        self.stability_info["offload_full_seq_thresh"] = offload_full_thresh
        self.stability_info["ckpt_skip_every"] = ckpt_skip_every
        self.stability_info["ckpt_skip_max_seq"] = ckpt_skip_max_seq
        self.stability_info["max_heavy_offload_ranks_per_slot"] = int(
            getattr(args, "max_heavy_offload_ranks_per_slot", 1)
        )
        self.stability_info["sequence_packing"] = bool(getattr(args, "sequence_packing", False))
        self.stability_info["pack_max_tokens"] = int(getattr(args, "pack_max_tokens", 58000))

        t_load0 = time.monotonic()
        experts_impl = str(getattr(args, "experts_implementation", "grouped_mm"))
        self._log(
            f"Loading Qwen4-35B-A3B from {args.model_path} on rank {self.rank}/{self.world_size} "
            f"(experts_implementation={experts_impl})..."
        )

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration  # type: ignore

        self.processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

        # Load onto CPU in BF16 (keeps 41 GB ngram_embedding on CPU RAM; local fla 0.5.2 handles GatedDeltaNet + conv1d).
        # Wave-stagger local ranks (0 -> 1..3 -> 4..7) with immediate shared-PLE deduplication after each wave so peak
        # host cgroup RSS stays ~455 GiB (then ~303 GiB before resume) instead of spiking >864 GiB with 8x duplicate PLE!
        load_kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "attn_implementation": "sdpa",
            "low_cpu_mem_usage": True,
            "use_kernels": False,
        }

        def _load_one_base_model() -> nn.Module:
            try:
                return Qwen4MoeForConditionalGeneration.from_pretrained(
                    args.model_path,
                    experts_implementation=experts_impl,
                    **load_kwargs,
                )
            except TypeError:
                return Qwen4MoeForConditionalGeneration.from_pretrained(args.model_path, **load_kwargs)

        ple_cache_dir = resolve_ple_cache_dir(args)
        use_early_shm_ple = (
            self.world_size > 1
            and dist.is_initialized()
            and ple_cache_dir is not None
        )
        shm_ple_saved_gb = 0.0
        if use_early_shm_ple:
            # 5 waves (max 2 local ranks concurrently): [0], [1,2], [3,4], [5,6], [7].
            # Each rank transiently needs ~108 GiB (70 GiB non-PLE + 38.15 GiB PLE) before shared-PLE dedup drops
            # it to 70 GiB. Capping concurrency to 2 ranks bounds peak cgroup RSS to ~637 GiB (< 864 GiB limit!)
            # instead of 8x108 + 39 = 903 GiB OOM. Every rank hits all 5 CPU barriers in lockstep.
            wave_id = 0 if self.local_rank == 0 else min(4, (self.local_rank + 1) // 2)
            base_model = None
            for w in range(5):
                if wave_id == w:
                    base_model = _load_one_base_model()
                    shm_ple_saved_gb = _dedup_model_ple_shm(
                        base_model,
                        args.model_path,
                        allow_write=(self.local_rank == 0),
                        cache_dir=ple_cache_dir,
                    )
                dist.barrier(group=self.cpu_group)
            assert base_model is not None
            if shm_ple_saved_gb > 0.0:
                self.stability_info["shared_ple_shm_gb"] = round(shm_ple_saved_gb, 2)
                self._log(
                    f"Wave-loaded CPU model + early shared PLE mmap dedup "
                    f"({shm_ple_saved_gb:.2f} GiB shared across local ranks, saves ~7x RAM/node!)"
                )
        else:
            base_model = _load_one_base_model()
        base_model.config.use_cache = False
        base_model.config._experts_implementation = experts_impl
        if hasattr(base_model.config, "text_config"):
            base_model.config.text_config.use_cache = False
            base_model.config.text_config._experts_implementation = experts_impl

        attn_impl = str(getattr(args, "attn_implementation", "sdpa") or "sdpa").strip()
        n_qsa_triton = 0
        if attn_impl == "qsa_sparse_triton":
            from . import qsa_sparse_attn

            n_qsa_triton = qsa_sparse_attn.enable_qsa_sparse_triton_on_model(base_model)
            if n_qsa_triton <= 0:
                raise RuntimeError("Requested --attn-implementation qsa_sparse_triton but found 0 QSA attention layers")
            self._log(f"Enabled Tier-1 Triton Sparse-QSA (`qsa_sparse_triton`) on {n_qsa_triton} QSA layers")
        self.train_scope = str(getattr(args, "train_scope", "full_moe") or "full_moe").strip().lower()
        if self.train_scope not in VALID_TRAIN_SCOPES:
            raise ValueError(f"Unsupported --train-scope={self.train_scope!r}; expected one of {VALID_TRAIN_SCOPES}")
        self.optimizer_mode = str(getattr(args, "optimizer_mode", "adamw_fp32") or "adamw_fp32").strip().lower()
        if self.optimizer_mode not in ("adamw_fp32", "adamw_cpu_fp32"):
            raise ValueError(f"Unsupported --optimizer-mode={self.optimizer_mode!r}")

        self.stability_info["train_scope"] = self.train_scope
        self.stability_info["optimizer_mode"] = self.optimizer_mode
        self.stability_info["attn_implementation"] = attn_impl
        self.stability_info["qsa_sparse_triton_layers"] = n_qsa_triton
        self.stability_info["experts_implementation"] = experts_impl
        self.stability_info["cpu_gloo_group"] = self.cpu_group is not None

        self._resumed_from_weights: str = str(getattr(args, "resume_weights_dir", "") or "").strip()
        self._resumed_weights_info: dict[str, Any] | None = None
        self.visual_trainable: bool = False
        self._dummy_vis_pv: torch.Tensor | None = None
        self._dummy_vis_grid: torch.Tensor | None = None
        self._full_param_group_map: dict[str, str] = {}
        self.full_param_export_specs: list[tuple[str, nn.Parameter, bool]] = []

        # Full-parameter path
        self.base_model = base_model
        text_cfg = self.base_model.config.text_config

        # Explicitly disable MoE auxiliary load-balancing loss (standard RL best practice)
        for cfg_obj in (self.base_model.config, text_cfg):
            if hasattr(cfg_obj, "output_router_logits"):
                cfg_obj.output_router_logits = False
            if hasattr(cfg_obj, "router_aux_loss_coef"):
                cfg_obj.router_aux_loss_coef = 0.0

        if self._resumed_from_weights:
            # PLE is already deduplicated via the shared mmap (~305 GiB saved), and load_full_param_weights_into_model
            # streams 1 tensor at a time (<0.5 GiB/rank extra), so all 8 local ranks load in parallel (~2 min vs 8 min)!
            t_res0 = time.monotonic()
            self._log(f"Resuming Full-Param weights from {self._resumed_from_weights} (all ranks parallel)...")
            self._resumed_weights_info = load_full_param_weights_into_model(
                self.base_model, self._resumed_from_weights, dequant_device=self.device
            )
            if self.world_size > 1 and dist.is_initialized():
                dist.barrier(group=self.cpu_group)
            self._log(
                f"Resumed Full-Param weights in {time.monotonic() - t_res0:.1f}s: "
                f"{json.dumps(self._resumed_weights_info)}"
            )

        # Default router policy: frozen in full_moe (prevent Routing Drift), trainable in bf16 scopes
        if getattr(args, "unfreeze_router", False):
            freeze_router = False
        elif getattr(args, "freeze_router", False):
            freeze_router = True
        else:
            freeze_router = self.train_scope == "full_moe"
        freeze_visual = bool(getattr(args, "freeze_visual", False))
        unfreeze_hc = bool(getattr(args, "unfreeze_hyper_connection", False))
        split_visual_groups = (
            float(getattr(args, "visual_patch_lr_mult", -1.0)) >= 0.0
            or float(getattr(args, "visual_early_lr_mult", -1.0)) >= 0.0
            or float(getattr(args, "visual_upper_lr_mult", -1.0)) >= 0.0
        )

        group_counts: dict[str, int] = {
            "main": 0,
            "router": 0,
            "visual": 0,
            "visual_patch": 0,
            "visual_early": 0,
            "visual_upper": 0,
        }
        group_tensors: dict[str, int] = {k: 0 for k in group_counts}
        # Storage dtype on GPU: FP32 for GPU AdamW, BF16 for CPUOffloadAdamW (saves 50% GPU param+grad VRAM!)
        trainable_gpu_dtype = torch.float32 if self.optimizer_mode == "adamw_fp32" else torch.bfloat16
        for name, p in self.base_model.named_parameters():
            grp = classify_full_param_scope(
                name,
                train_scope=self.train_scope,
                freeze_router=freeze_router,
                freeze_visual=freeze_visual,
                unfreeze_hyper_connection=unfreeze_hc,
                split_visual_groups=split_visual_groups,
            )
            if grp is not None:
                p.requires_grad_(True)
                if p.dtype != trainable_gpu_dtype:
                    p.data = p.data.to(trainable_gpu_dtype)
                self._full_param_group_map[name] = grp
                group_counts[grp] += p.numel()
                group_tensors[grp] += 1
            else:
                p.requires_grad_(False)

        vis_total = (
            group_counts["visual"]
            + group_counts["visual_patch"]
            + group_counts["visual_early"]
            + group_counts["visual_upper"]
        )
        self.visual_trainable = vis_total > 0
        total_tr = sum(group_counts.values())
        self.stability_info["freeze_router"] = freeze_router
        self.stability_info["freeze_visual"] = freeze_visual
        self.stability_info["unfreeze_hyper_connection"] = unfreeze_hc
        self.stability_info["visual_trainable"] = self.visual_trainable
        self.stability_info["split_visual_groups"] = split_visual_groups
        self.stability_info["trainable_params_total"] = total_tr
        self.stability_info["trainable_params_by_group"] = group_counts
        vis_detail = (
            f"visual={vis_total/1e9:.3f}B(patch={group_counts['visual_patch']/1e6:.1f}M,"
            f"early={group_counts['visual_early']/1e6:.1f}M,upper={group_counts['visual_upper']/1e6:.1f}M)"
            if split_visual_groups
            else f"visual={group_counts['visual']/1e9:.3f}B"
        )
        self._log(
            f"Full-Param scope={self.train_scope} opt={self.optimizer_mode} gpu_dtype={trainable_gpu_dtype}: "
            f"total={total_tr/1e9:.3f}B ({sum(group_tensors.values())} tensors) | "
            f"main={group_counts['main']/1e9:.3f}B router={group_counts['router']/1e9:.3f}B "
            f"{vis_detail} | freeze_router={freeze_router} freeze_hc={not unfreeze_hc}"
        )

        # Identify the 41 GB CPU PLE ngram_embedding.weight to keep permanently on CPU!
        self.ngram_params: set[nn.Parameter] = set()
        for name, p in self.base_model.named_parameters():
            if "ngram_embedding" in name:
                p.requires_grad_(False)
                assert p.device.type == "cpu", f"Expected {name} on CPU, got {p.device}"
                self.ngram_params.add(p)
        if not self.ngram_params:
            raise RuntimeError("Did not find PLE ngram_embedding.weight parameter in Qwen4!")

        # Fallback shared-PLE dedup only if early wave dedup did not run (e.g. non-distributed test path)
        if (
            shm_ple_saved_gb == 0.0
            and self.world_size > 1
            and ple_cache_dir is not None
        ):
            if self.local_rank == 0:
                shm_ple_saved_gb = _dedup_model_ple_shm(
                    self.base_model, args.model_path, allow_write=True, cache_dir=ple_cache_dir
                )
            if dist.is_initialized():
                dist.barrier(group=self.cpu_group)
            if self.local_rank != 0:
                shm_ple_saved_gb = _dedup_model_ple_shm(
                    self.base_model, args.model_path, allow_write=False, cache_dir=ple_cache_dir
                )
            if shm_ple_saved_gb > 0.0:
                self.stability_info["shared_ple_shm_gb"] = round(shm_ple_saved_gb, 2)
                self._log(
                    f"Deduplicated CPU PLE ngram_embedding via shared mmap "
                    f"({shm_ple_saved_gb:.2f} GiB shared across all local ranks -> saves ~7x RAM/node!)"
                )

        # Ensure inputs entering layer 0 require grad during training so activation checkpointing always backprops
        def _embed_require_grad_hook(_mod, _inp, out):
            if self.ckpt_state.get("enabled", False) and torch.is_grad_enabled() and isinstance(out, torch.Tensor):
                return out.requires_grad_(True)
            return out

        self.base_model.model.language_model.embed_tokens.register_forward_hook(_embed_require_grad_hook)

        # Wrap every decoder layer with non-reentrant activation checkpointing
        self.decoder_layers = self.base_model.model.language_model.layers
        _attach_decoder_layer_checkpointing(self.decoder_layers, self.ckpt_state)

        # FSDP2 layer-by-layer transfer & sharding (peak VRAM during load ~20 GB/GPU!)
        mesh = init_device_mesh("cuda", (self.world_size,))
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )
        self.fsdp_modules: list[nn.Module] = []

        # 1. Shard each Qwen4MoeTextDecoderLayer individually, ignoring CPU ngram_embedding!
        for layer in self.decoder_layers:
            _move_module_except(layer, self.device, self.ngram_params)
            layer_ignored = {p for p in layer.parameters() if p in self.ngram_params}
            fully_shard(
                layer,
                mesh=mesh,
                mp_policy=mp_policy,
                ignored_params=layer_ignored if layer_ignored else None,
            )
            self.fsdp_modules.append(layer)

        # Configure explicit 1-layer FSDP2 forward/backward prefetching to overlap all-gather with compute
        fsdp_prefetch_enabled = False
        if self.world_size > 1 and len(self.decoder_layers) > 1 and not bool(getattr(args, "no_fsdp_prefetch", False)):
            for idx in range(len(self.decoder_layers) - 1):
                cur_l = self.decoder_layers[idx]
                nxt_l = self.decoder_layers[idx + 1]
                if hasattr(cur_l, "set_modules_to_forward_prefetch"):
                    cur_l.set_modules_to_forward_prefetch([nxt_l])
                    fsdp_prefetch_enabled = True
                if hasattr(nxt_l, "set_modules_to_backward_prefetch"):
                    nxt_l.set_modules_to_backward_prefetch([cur_l])
        self.stability_info["fsdp_prefetch_enabled"] = fsdp_prefetch_enabled

        # 2. Keep frozen embed_tokens (~1.01 GB) unsharded on GPU (Qwen4MoeModel.forward calls
        #    get_input_embeddings()(input_ids) BEFORE entering language_model.forward!), and shard
        #    root language_model (40 decoder layers + hyper_connection_mixer) ignoring CPU ngram + embed_tokens.
        lang_model = self.base_model.model.language_model
        _move_module_except(lang_model, self.device, self.ngram_params)
        embed_weight = lang_model.embed_tokens.weight
        embed_weight.requires_grad_(False)
        lang_ignored = set(self.ngram_params) | {embed_weight}
        fully_shard(
            lang_model,
            mesh=mesh,
            mp_policy=mp_policy,
            ignored_params=lang_ignored,
        )
        self.fsdp_modules.append(lang_model)

        # 3. Visual encoder: shard + activation-checkpoint when trainable; keep replicated when frozen!
        if self.visual_trainable:
            vis_mod = self.base_model.model.visual
            _attach_visual_block_checkpointing(vis_mod.blocks, self.ckpt_state)
            for vblk in vis_mod.blocks:
                _move_module_except(vblk, self.device, self.ngram_params)
                fully_shard(vblk, mesh=mesh, mp_policy=mp_policy)
                self.fsdp_modules.append(vblk)
            if self.world_size > 1 and len(vis_mod.blocks) > 1 and not bool(getattr(args, "no_fsdp_prefetch", False)):
                for v_idx in range(len(vis_mod.blocks) - 1):
                    cur_v = vis_mod.blocks[v_idx]
                    nxt_v = vis_mod.blocks[v_idx + 1]
                    if hasattr(cur_v, "set_modules_to_forward_prefetch"):
                        cur_v.set_modules_to_forward_prefetch([nxt_v])
                    if hasattr(nxt_v, "set_modules_to_backward_prefetch"):
                        nxt_v.set_modules_to_backward_prefetch([cur_v])
                self.stability_info["visual_fsdp_prefetch_enabled"] = True
            _move_module_except(vis_mod, self.device, self.ngram_params)
            fully_shard(vis_mod, mesh=mesh, mp_policy=mp_policy)
            self.fsdp_modules.append(vis_mod)
            # Pre-cache tiny 1-image dummy input (128x128 RGB) for 100% deadlock-proof FSDP2 visual lockstep!
            from PIL import Image as _PILImage

            _dummy_pil = _PILImage.new("RGB", (128, 128), (64, 64, 64))
            _dummy_vis = self.processor.image_processor(images=[_dummy_pil], return_tensors="pt")
            self._dummy_vis_pv = _dummy_vis["pixel_values"].to(self.device)
            self._dummy_vis_grid = _dummy_vis["image_grid_thw"].long().to(self.device)
        else:
            _move_module_except(self.base_model.model.visual, self.device, self.ngram_params)

        # Keep frozen lm_head (~1.0 GB) replicated on GPU (matches HF `_fsdp_plan={"lm_head": "keep_full_weight"}`)
        _move_module_except(self.base_model.lm_head, self.device, self.ngram_params)

        # Verify ngram_embedding stayed on CPU RAM!
        for p in self.ngram_params:
            assert p.device.type == "cpu", f"BUG: ngram_embedding moved to {p.device}!"

        gc.collect()
        torch.cuda.empty_cache()

        # Re-bind trainable params & optimizer groups AFTER parameter replacement by _move_module_except / fully_shard
        beta2 = float(getattr(args, "adam_beta2", 0.95))
        grp_buckets: dict[str, list[nn.Parameter]] = {
            "main": [],
            "router": [],
            "visual": [],
            "visual_patch": [],
            "visual_early": [],
            "visual_upper": [],
        }
        export_specs: list[tuple[str, nn.Parameter, bool]] = []
        for name, p in sorted(self.base_model.named_parameters(), key=lambda kv: kv[0]):
            if not p.requires_grad:
                continue
            grp = self._full_param_group_map.get(name, "main")
            grp_buckets[grp].append(p)
            export_specs.append((name, p, is_mid32_fp8_expert_name(name)))
        self.full_param_export_specs = export_specs
        self.trainable_params = [p for _, p, _ in export_specs]
        if not self.trainable_params:
            raise RuntimeError(f"train_scope={self.train_scope} matched 0 trainable parameters!")

        opt_groups: list[dict[str, Any]] = []
        router_lr_mult = float(getattr(args, "router_lr_mult", 0.3))
        visual_lr_mult = float(getattr(args, "visual_lr_mult", 0.5))
        v_patch_m = float(getattr(args, "visual_patch_lr_mult", -1.0))
        v_early_m = float(getattr(args, "visual_early_lr_mult", -1.0))
        v_upper_m = float(getattr(args, "visual_upper_lr_mult", -1.0))
        v_patch_eff = v_patch_m if v_patch_m >= 0.0 else visual_lr_mult
        v_early_eff = v_early_m if v_early_m >= 0.0 else visual_lr_mult
        v_upper_eff = v_upper_m if v_upper_m >= 0.0 else visual_lr_mult
        if grp_buckets["main"]:
            opt_groups.append({"params": grp_buckets["main"], "lr_mult": 1.0, "name": "main"})
        if grp_buckets["router"]:
            opt_groups.append({"params": grp_buckets["router"], "lr_mult": router_lr_mult, "name": "router"})
        if grp_buckets["visual"]:
            opt_groups.append({"params": grp_buckets["visual"], "lr_mult": visual_lr_mult, "name": "visual"})
        if grp_buckets["visual_patch"]:
            opt_groups.append({"params": grp_buckets["visual_patch"], "lr_mult": v_patch_eff, "name": "visual_patch"})
        if grp_buckets["visual_early"]:
            opt_groups.append({"params": grp_buckets["visual_early"], "lr_mult": v_early_eff, "name": "visual_early"})
        if grp_buckets["visual_upper"]:
            opt_groups.append({"params": grp_buckets["visual_upper"], "lr_mult": v_upper_eff, "name": "visual_upper"})
        self._log(
            "Optimizer param groups: "
            + ", ".join(f"{g['name']}(n={len(g['params'])},mult={g['lr_mult']})" for g in opt_groups)
        )

        if self.optimizer_mode == "adamw_cpu_fp32":
            self.optimizer = CPUOffloadAdamW(
                opt_groups,
                lr=float(args.lr),
                betas=(0.9, beta2),
                weight_decay=float(args.weight_decay),
                cpu_threads=int(getattr(args, "cpu_opt_threads", 12)),
            )
        else:
            self.optimizer = torch.optim.AdamW(
                opt_groups,
                lr=float(args.lr),
                betas=(0.9, beta2),
                weight_decay=float(args.weight_decay),
            )

        eb_ov_raw = float(getattr(args, "entropy_baseline_override", 0.0) or 0.0)
        self.entropy_guard = entropy_guard.EntropyGuard(
            config=entropy_guard.EntropyGuardConfig(
                enabled=not bool(args.disable_entropy_guard),
                baseline_override=(eb_ov_raw if eb_ov_raw > 0.0 else None),
                abs_threshold=float(args.entropy_abs_thresh),
                rel_multiplier=float(args.entropy_rel_mult),
                consecutive_steps=int(getattr(args, "entropy_consecutive_steps", 3)),
                lr_decay_factor=float(getattr(args, "entropy_lr_decay_factor", 0.5)),
                lr_min=float(args.lr_min),
            ),
            base_lr=float(args.lr),
        )

        self.global_step = max(0, int(getattr(args, "resume_step", 0) or 0))
        self._resumed_optimizer: bool = False
        self._resume_base_step: int = self.global_step
        resume_meta_dir = self._resumed_from_weights
        if resume_meta_dir:
            rdir = Path(resume_meta_dir)
            if rdir.is_file():
                rdir = rdir.parent
            tstate_p = rdir / "trainer_state.json"
            if tstate_p.is_file():
                try:
                    tstate = json.loads(tstate_p.read_text(encoding="utf-8"))
                    if isinstance(tstate, dict):
                        if self.global_step == 0 and tstate.get("global_step") is not None:
                            self.global_step = max(0, int(tstate["global_step"]))
                        if isinstance(tstate.get("entropy_guard"), dict):
                            restore_entropy_guard_state(self.entropy_guard, tstate["entropy_guard"])
                        self._log(
                            f"Restored trainer_state.json from {tstate_p}: global_step={self.global_step} "
                            f"eg_base={self.entropy_guard.base_entropy} eg_lr_mult={self.entropy_guard.lr_multiplier}"
                        )
                except Exception as exc:
                    self._log(f"WARNING: Failed reading {tstate_p}: {exc}")
            self._resume_base_step = self.global_step
            self.stability_info["resumed_from"] = str(rdir)
            self.stability_info["resumed_global_step"] = self.global_step
            self.stability_info["resumed_optimizer"] = self._resumed_optimizer

        self._vis_tok_size_cache: dict[tuple[int, int], int] = {}
        self._vis_img_size_by_path_cache: dict[str, tuple[int, int]] = {}
        self._load_pool: concurrent.futures.ProcessPoolExecutor | None = None
        self._async_ckpt_thread: threading.Thread | None = None
        self._async_ckpt_err: str | None = None
        self._synced_worker_images: set[str] = set()
        self._synced_worker_images_ts: dict[str, float] = {}
        # Transport (see simple_rua.rl.transport): with `shared_fs` every node already sees the traces and the
        # exported weights, so no remote hosts are pushed to (identical to the ssh code path with empty host lists).
        self.transport_kind = str(getattr(args, "transport", "shared_fs") or "shared_fs").strip().lower()
        if self.transport_kind not in rl_transport.TRANSPORT_KINDS:
            raise ValueError(f"Unsupported --transport={self.transport_kind!r}; expected one of {rl_transport.TRANSPORT_KINDS}")
        _use_ssh = self.transport_kind == "ssh"
        self.train_worker_hosts: list[str] = [
            h.strip() for h in str(getattr(args, "train_worker_hosts", "") or "").split(",") if h.strip()
        ] if _use_ssh else []
        self.remote_sync_hosts: list[str] = [
            h.strip() for h in str(getattr(args, "remote_sync_hosts", "") or "").split(",") if h.strip()
        ] if _use_ssh else []
        if not _use_ssh and (getattr(args, "train_worker_hosts", "") or getattr(args, "remote_sync_hosts", "")):
            self._log("NOTE: --train-worker-hosts/--remote-sync-hosts are ignored with --transport shared_fs")
        self.stability_info["transport"] = self.transport_kind
        self.stability_info["ple_shared_cache_dir"] = str(ple_cache_dir) if ple_cache_dir is not None else None
        self._heartbeat: HeartbeatWriter | None = None
        if (
            str(getattr(args, "sglang_backends", "") or "").strip()
            and not bool(getattr(args, "skip_sync", False))
            and not str(getattr(args, "admin_api_key", "") or "").strip()
        ):
            raise ValueError(
                "SGLang weight sync needs the servers' admin key: pass --admin-api-key or set SIMPLE_RUA_SGLANG_ADMIN_KEY"
            )
        self.load_wall_s = round(time.monotonic() - t_load0, 2)
        mem_gb = torch.cuda.memory_allocated(self.device) / (1024**3)
        self._log(
            f"FSDP2 Actor READY in {self.load_wall_s}s | allocated={mem_gb:.2f} GiB | "
            f"ngram_cpu={all(p.device.type == 'cpu' for p in self.ngram_params)} | "
            f"stability={self.stability_info}"
        )

    def _model_for_mode(self) -> nn.Module:
        return self.base_model

    def _require_admin_key(self) -> str:
        key = str(getattr(self.args, "admin_api_key", "") or "").strip()
        if not key:
            raise _AllRankSyncedError(
                "SGLang weight sync needs the servers' admin key: pass --admin-api-key or set SIMPLE_RUA_SGLANG_ADMIN_KEY"
            )
        return key

    def _assert_visual_frozen(self) -> None:
        """Assert base_model.model.visual has 0 trainable params (required for text-only dummy backward safety)."""
        vis_trainable = [n for n, p in self.base_model.model.visual.named_parameters() if p.requires_grad]
        if vis_trainable:
            raise AssertionError(
                "32-token text-only dummy backward slot is UNSAFE when base_model.model.visual has "
                f"trainable params (would hang FSDP2 reduce-scatter on visual!): {vis_trainable[:5]}"
            )

    def _get_load_pool(self) -> concurrent.futures.ProcessPoolExecutor | None:
        """Lazily create Rank-0 persistent `spawn` ProcessPoolExecutor for multi-core trace JSONL loading.

        Strictly uses `spawn` (NEVER `fork()`) so initialized CUDA/NCCL contexts are never inherited.
        """
        if self.rank != 0:
            return None
        n_workers = int(getattr(self.args, "load_workers", 12) or 0)
        if n_workers <= 1:
            return None
        if self._load_pool is None:
            ctx = multiprocessing.get_context("spawn")
            self._load_pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=ctx,
            )
            self._log(f"Initialized Rank-0 spawn trace-loader ProcessPoolExecutor (max_workers={n_workers})")
        return self._load_pool

    def _join_async_ckpt(self) -> None:
        """Join any in-flight Rank-0 background checkpoint copy before pruning the sync dir or shutting down."""
        t = getattr(self, "_async_ckpt_thread", None)
        if t is not None:
            t.join()
            self._async_ckpt_thread = None
            err = getattr(self, "_async_ckpt_err", None)
            self._async_ckpt_err = None
            if err:
                self._log(f"WARNING: previous background full-ckpt save failed: {err}")

    def close(self) -> None:
        """Ensure any background checkpoint task finishes and clean up the Rank-0 spawn pool before exit."""
        self._join_async_ckpt()
        if getattr(self, "_heartbeat", None) is not None:
            self._heartbeat.stop()
            self._heartbeat = None
        if self._load_pool is not None:
            try:
                self._load_pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
            self._load_pool = None

    def _prefilter_visual_integrity_chains(
        self, chains: list[tito_dataset.ChainItem], ds_stats: dict[str, Any]
    ) -> list[tito_dataset.ChainItem]:
        """Rank-0 pre-validation before LPT scatter: guarantees no non-zero rank crashes mid-FSDP2 on bad visual chains."""
        kept: list[tito_dataset.ChainItem] = []
        dropped: list[dict[str, Any]] = []
        n_sanitized_chains = 0
        n_sanitized_tokens = 0
        size_cache = getattr(self, "_vis_tok_size_cache", None)
        path_cache = getattr(self, "_vis_img_size_by_path_cache", None)
        for c in chains:
            ok, reason, n_san = tito_dataset.validate_chain_visual_integrity(
                c,
                self.processor,
                size_cache=size_cache,
                img_size_by_path_cache=path_cache,
            )
            if n_san > 0:
                n_sanitized_chains += 1
                n_sanitized_tokens += n_san
            if ok:
                kept.append(c)
            else:
                dropped.append({"ep_id": c.ep_id, "chain_id": c.chain_id, "reason": reason})
        ds_stats["sanitized_stray_mm_chains"] = n_sanitized_chains
        ds_stats["sanitized_stray_mm_tokens"] = n_sanitized_tokens
        ds_stats["dropped_visual_integrity_chains"] = len(dropped)
        if n_sanitized_chains > 0:
            self._log(
                f"Sanitized stray multimodal placeholder token(s) in {n_sanitized_chains} chain(s) "
                f"(tokens={n_sanitized_tokens}, zeroed policy+KL weight at stray positions)"
            )
        if dropped:
            self._log(
                f"WARNING: Dropped {len(dropped)} unrecoverable visual-integrity chain(s) on Rank 0 "
                f"before LPT scatter: {dropped[:3]}"
            )
        return kept

    def _sync_images_to_train_workers(self, chains: Sequence[tito_dataset.ChainItem]) -> float:
        """Push newly referenced CAS image PNGs from trainer rank 0 to the other trainer nodes (ssh transport only)."""
        worker_hosts = getattr(self, "train_worker_hosts", None)
        if self.rank != 0 or not worker_hosts or not chains:
            return 0.0
        from ..transport.ssh import push_files_to_hosts

        # Group missing or TTL-expired image files by parent directory (typically single `<trace_dir>/images`)
        # TTL (20m) is strictly < 90m train-node CAS prune & 25m emergency guard so recurring t=0 PNGs refresh cleanly.
        now_sync = time.monotonic()
        sync_ttl_s = 1200.0
        ts_map = getattr(self, "_synced_worker_images_ts", None)
        if ts_map is None:
            ts_map = {}
            self._synced_worker_images_ts = ts_map
        by_dir: dict[Path, list[str]] = {}
        for c in chains:
            if not c.image_sha256s:
                continue
            img_dir = Path(c.trace_dir) / "images"
            for sha in c.image_sha256s:
                fname = f"{sha}.png"
                full_p = str(img_dir / fname)
                if full_p in self._synced_worker_images and (now_sync - ts_map.get(full_p, 0.0)) < sync_ttl_s:
                    continue
                if (img_dir / fname).is_file():
                    by_dir.setdefault(img_dir, []).append(fname)
        if not by_dir:
            return 0.0

        t0 = time.monotonic()
        total_files = 0
        for parent_dir, names in by_dir.items():
            uniq_names = sorted(set(names))
            total_files += len(uniq_names)
            push_files_to_hosts(parent_dir, uniq_names, self.train_worker_hosts)
            ts_done = time.monotonic()
            for fn in uniq_names:
                fp_str = str(parent_dir / fn)
                self._synced_worker_images.add(fp_str)
                ts_map[fp_str] = ts_done

        dt = time.monotonic() - t0
        self._log(
            f"Synced {total_files} new CAS image(s) to {len(self.train_worker_hosts)} train worker host(s) "
            f"{self.train_worker_hosts} in {dt:.2f}s"
        )
        return dt

    def _prune_train_node_cas_images(
        self,
        trace_dir: str | Path,
        *,
        max_age_s: float = 5400.0,
        now_ts: float | None = None,
    ) -> int:
        """Age-prune `<trace_dir>/images/*.png` older than `max_age_s` (90m) on train nodes
        and keep `self._synced_worker_images` bounded by removing deleted/missing paths."""
        img_dir = Path(trace_dir) / "images"
        cutoff = (time.time() if now_ts is None else float(now_ts)) - float(max_age_s)
        pruned = 0
        removed_paths: set[str] = set()
        if img_dir.is_dir():
            try:
                with os.scandir(img_dir) as it:
                    for entry in it:
                        if not entry.name.endswith(".png"):
                            continue
                        try:
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            if entry.stat(follow_symlinks=False).st_mtime < cutoff:
                                os.unlink(entry.path)
                                removed_paths.add(entry.path)
                                pruned += 1
                        except OSError:
                            continue
            except OSError:
                pass
        synced = getattr(self, "_synced_worker_images", None)
        ts_map = getattr(self, "_synced_worker_images_ts", None)
        if isinstance(synced, set):
            if removed_paths:
                synced.difference_update(removed_paths)
                if isinstance(ts_map, dict):
                    for rp in removed_paths:
                        ts_map.pop(rp, None)
            # Also drop stale entries deleted externally (e.g. disk_redline_guard) so memory stays bounded
            stale_missing = [fp for fp in synced if not os.path.exists(fp)]
            if stale_missing:
                synced.difference_update(stale_missing)
                if isinstance(ts_map, dict):
                    for fp in stale_missing:
                        ts_map.pop(fp, None)
        return pruned

    def _log(self, msg: str) -> None:
        if self.rank == 0:
            print(f"[FSDP2-ACTOR r0] {msg}", flush=True)

    def _set_grad_sync(self, enabled: bool) -> None:
        for mod in self.fsdp_modules:
            if hasattr(mod, "set_requires_gradient_sync"):
                mod.set_requires_gradient_sync(enabled)

    def _collate_packed_bin_on_device(self, bin_inputs: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Collate `M >= 1` per-episode prepared GPU input dicts into one zero-leakage packed slot dict.

        For `M == 1` (singleton): returns `(bin_inputs[0], [segment_0])` with ZERO packing overhead
        (`cu_seq_lens_q=None, seq_idx=None, position_ids=None`) — 100% bit-identical to unpacked!
        For `M >= 2`:
          - Computes exact per-episode 3D M-RoPE `position_ids` (`[3, 1, L_i]`, starting from 0!) via
            `get_rope_index(...)` (or `0..L_i-1` for text-only) and concatenates along dim=2.
          - Concatenates `input_ids`, `pixel_values`, `image_grid_thw`, and `mm_token_type_ids` in exact order.
          - Builds `cu_seq_lens_q: [M+1]` (int32) and `seq_idx: [1, T_pack]` (int32) for zero-leakage
            PLE n-grams, PLE dilated conv1d, GDN conv1d/GDR, and HF varlen QSA compression masks.
        """
        if len(bin_inputs) == 1:
            inp0 = bin_inputs[0]
            L0 = int(inp0["input_ids"].shape[1])
            seg0 = {
                "offset": 0,
                "length": L0,
                "input_ids": inp0["input_ids"],
                "assistant_mask": inp0["assistant_mask"],
                "rollout_logprobs": inp0["rollout_logprobs"],
                "rollout_topk_ids": inp0["rollout_topk_ids"],
                "rollout_topk_logprobs": inp0["rollout_topk_logprobs"],
                "token_advantages": inp0["token_advantages"],
                "token_weight_mults": inp0.get("token_weight_mults"),
                "token_weight": float(inp0["token_weight"]),
            }
            return inp0, [seg0]

        dev = self.device
        pos_list: list[torch.Tensor] = []
        ids_list: list[torch.Tensor] = []
        pv_list: list[torch.Tensor] = []
        grid_list: list[torch.Tensor] = []
        mm_list: list[torch.Tensor] = []
        seq_idx_list: list[torch.Tensor] = []
        cu_vals = [0]
        segments: list[dict[str, Any]] = []
        any_mm = any(inp.get("mm_token_type_ids") is not None or inp.get("image_grid_thw") is not None for inp in bin_inputs)

        offset = 0
        for seg_id, inp in enumerate(bin_inputs):
            in_ids = inp["input_ids"]
            L_i = int(in_ids.shape[1])
            att_i = inp["attention_mask"]
            mm_i = inp.get("mm_token_type_ids")
            pv_i = inp.get("pixel_values")
            grid_i = inp.get("image_grid_thw")

            if grid_i is not None and mm_i is not None:
                pos_i, _ = self.base_model.model.get_rope_index(
                    in_ids,
                    mm_token_type_ids=mm_i,
                    image_grid_thw=grid_i,
                    attention_mask=att_i,
                )
                if pos_i.shape[0] == 4:
                    pos_i = pos_i[1:]
                elif pos_i.shape[0] == 1:
                    pos_i = pos_i.expand(3, -1, -1)
            else:
                pos_i = torch.arange(L_i, device=dev, dtype=torch.long).view(1, 1, L_i).expand(3, 1, L_i)
            pos_list.append(pos_i)
            ids_list.append(in_ids)
            if pv_i is not None:
                pv_list.append(pv_i)
            if grid_i is not None:
                grid_list.append(grid_i)
            if any_mm:
                mm_list.append(
                    mm_i if mm_i is not None else torch.zeros((1, L_i), device=dev, dtype=torch.int32)
                )
            seq_idx_list.append(torch.full((1, L_i), seg_id, device=dev, dtype=torch.int32))
            segments.append({
                "offset": offset,
                "length": L_i,
                "input_ids": in_ids,
                "assistant_mask": inp["assistant_mask"],
                "rollout_logprobs": inp["rollout_logprobs"],
                "rollout_topk_ids": inp["rollout_topk_ids"],
                "rollout_topk_logprobs": inp["rollout_topk_logprobs"],
                "token_advantages": inp["token_advantages"],
                "token_weight_mults": inp.get("token_weight_mults"),
                "token_weight": float(inp["token_weight"]),
            })
            offset += L_i
            cu_vals.append(offset)

        packed_ids = torch.cat(ids_list, dim=1)
        packed_inputs: dict[str, Any] = {
            "input_ids": packed_ids,
            "attention_mask": torch.ones_like(packed_ids),
            "position_ids": torch.cat(pos_list, dim=2).contiguous(),
            "pixel_values": torch.cat(pv_list, dim=0) if pv_list else None,
            "image_grid_thw": torch.cat(grid_list, dim=0) if grid_list else None,
            "mm_token_type_ids": torch.cat(mm_list, dim=1) if any_mm else None,
            "cu_seq_lens_q": torch.tensor(cu_vals, device=dev, dtype=torch.int32),
            "seq_idx": torch.cat(seq_idx_list, dim=1),
        }
        return packed_inputs, segments

    def _run_backbone(self, inputs: dict[str, Any], *, offload_activations: bool = False) -> torch.Tensor:
        """Run Qwen4MoeModel backbone directly (bypassing full [B, T, V] lm_head logits!)."""
        do_offload = bool(offload_activations and torch.is_grad_enabled())
        if self._fast_kernels_mod is not None:
            cache_on = bool(self.ckpt_state.get("enabled", False) and torch.is_grad_enabled())
            self._fast_kernels_mod.set_qsa_indexer_cache_enabled(cache_on)
            self._fast_kernels_mod.clear_qsa_indexer_cache()

        cu_seq_lens_q = inputs.get("cu_seq_lens_q")
        seq_idx = inputs.get("seq_idx")
        position_ids = inputs.get("position_ids")
        extra_kwargs: dict[str, Any] = {}
        if cu_seq_lens_q is not None:
            extra_kwargs["cu_seq_lens_q"] = cu_seq_lens_q
        if seq_idx is not None:
            extra_kwargs["seq_idx"] = seq_idx

        # Guard: when packing (`cu_seq_lens_q` present), precompute visual encoder features WITHOUT
        # passing text `cu_seq_lens_q`/`seq_idx` into `self.visual` (which uses its own vision cu_seqlens!).
        # Also, when `visual` is FSDP2-sharded & trainable (`self.visual_trainable`), ANY rank with
        # `pixel_values is None` (dummy or text-only slot) MUST run a 1-image zero-weighted visual pass
        # BEFORE entering `language_model` so forward & backward collectives stay in 100% lockstep!
        pixel_values = inputs["pixel_values"]
        image_grid_thw = inputs["image_grid_thw"]
        mm_encoder_outputs = None
        dummy_vis_zero: torch.Tensor | None = None
        # Set `ckpt_state["offload"]` BEFORE `get_image_features` so 27 ViT blocks also offload
        # checkpoints to CPU RAM on long multi-image slots instead of holding 10-20 GiB during LLM bwd!
        use_outer_offload = do_offload and not bool(self.ckpt_state.get("enabled", False))
        self.ckpt_state["offload"] = do_offload
        ctx = _pageable_activation_offload_ctx() if use_outer_offload else nullcontext()
        try:
            if pixel_values is None and self.visual_trainable:
                assert self._dummy_vis_pv is not None and self._dummy_vis_grid is not None
                dv_out = self.base_model.model.get_image_features(
                    self._dummy_vis_pv, self._dummy_vis_grid, return_dict=True
                )
                if torch.is_grad_enabled():
                    dummy_vis_zero = _sum_tensors_zero(dv_out)
            elif extra_kwargs and pixel_values is not None:
                mm_encoder_outputs = {
                    "image": self.base_model.model.get_image_features(
                        pixel_values, image_grid_thw, return_dict=True
                    )
                }
                pixel_values = None

            with ctx:
                outputs = self.base_model.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    position_ids=position_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    mm_token_type_ids=inputs["mm_token_type_ids"],
                    mm_encoder_outputs=mm_encoder_outputs,
                    use_cache=False,
                    **extra_kwargs,
                )
        finally:
            self.ckpt_state["offload"] = False
        lhs = outputs.last_hidden_state  # [1, L, H]
        if dummy_vis_zero is not None:
            lhs = lhs + dummy_vis_zero.to(dtype=lhs.dtype)
        return lhs

    def _make_dummy_inputs(self, seq_len: int = 32) -> dict[str, Any]:
        input_ids = torch.full((1, seq_len), 100, dtype=torch.long, device=self.device)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "mm_token_type_ids": None,
            "pixel_values": None,
            "image_grid_thw": None,
            "assistant_mask": torch.zeros(seq_len, dtype=torch.bool, device=self.device),
            "rollout_logprobs": torch.empty(0, dtype=torch.float32, device=self.device),
            "rollout_topk_ids": None,
            "rollout_topk_logprobs": None,
            "token_advantages": torch.empty(0, dtype=torch.float32, device=self.device),
            "turn_indices": torch.empty(0, dtype=torch.long, device=self.device),
            "token_weight": 0.0,
        }

    def _schedule_slots_across_ranks(
        self,
        chains: list[tito_dataset.ChainItem],
        *,
        filter_inactive: bool = False,
        require_nonzero_weight: bool = True,
        sequence_packing: bool = False,
        pack_max_tokens: int = 58000,
        max_heavy_per_slot: int | None = None,
        offload_seq_thresh: int | None = None,
        offload_full_seq_thresh: int | None = None,
    ) -> tuple[list[list[Any]], dict[str, Any]]:
        """Greedy LPT (or zero-leakage bin-packed LPT) length-balanced slot assignment across `world_size` ranks."""
        heavy_thresh = (
            int(offload_full_seq_thresh)
            if offload_full_seq_thresh is not None
            else int(getattr(self.args, "offload_full_seq_thresh", 85000))
        )
        off_thresh = (
            int(offload_seq_thresh)
            if offload_seq_thresh is not None
            else int(getattr(self.args, "offload_seq_thresh", 60000))
        )
        k_heavy = (
            int(max_heavy_per_slot)
            if max_heavy_per_slot is not None
            else int(getattr(self.args, "max_heavy_offload_ranks_per_slot", 1))
        )
        if sequence_packing:
            return schedule_packed_lpt_slots(
                chains,
                self.world_size,
                pack_max_tokens=int(pack_max_tokens),
                filter_inactive=filter_inactive,
                require_nonzero_weight=require_nonzero_weight,
                cost_exponent=float(getattr(self.args, "lpt_cost_exponent", 1.3)),
                heavy_seq_thresh=heavy_thresh,
                offload_seq_thresh=off_thresh,
                max_heavy_per_slot=k_heavy,
            )
        return schedule_lpt_slots(
            chains,
            self.world_size,
            filter_inactive=filter_inactive,
            require_nonzero_weight=require_nonzero_weight,
            cost_exponent=float(getattr(self.args, "lpt_cost_exponent", 1.3)),
            heavy_seq_thresh=heavy_thresh,
            offload_seq_thresh=off_thresh,
            max_heavy_per_slot=k_heavy,
        )

    # ------------------------------------------------------------------
    # Mode 1: Forward-only Logprob Parity Gate
    # ------------------------------------------------------------------

    def run_parity(self, req: dict[str, Any]) -> dict[str, Any]:
        """Compute exact per-token |log pi_actor - log pi_sglang| over TITO episodes on FSDP2 ranks."""
        t0 = time.monotonic()
        trace_dir = req.get("trace_dir") or self.args.trace_dir
        episodes = req.get("episodes") or []
        allow_nonunit = bool(
            req.get("allow_nonunit_sampling")
            if req.get("allow_nonunit_sampling") is not None
            else getattr(self.args, "allow_nonunit_sampling", False)
        )
        use_seq_pack = bool(
            req["sequence_packing"]
            if req.get("sequence_packing") is not None
            else getattr(self.args, "sequence_packing", False)
        )
        pack_cap = int(
            req["pack_max_tokens"]
            if req.get("pack_max_tokens") is not None
            else getattr(self.args, "pack_max_tokens", 58000)
        )

        # Build dataset & LPT schedule on Rank 0, then scatter per-rank slots via CPU Gloo
        prep_error: tuple[str, str] | None = None
        ds_stats: dict[str, Any] = {}
        lpt_stats: dict[str, Any] = {}
        n_chains_total = 0
        rank_slots: list[list[Any]] | None = None

        if self.rank == 0:
            try:
                # Parity evaluates arbitrary 1..N episodes (often singletons without win+loss pairs),
                # so disable both-signed group filtering and overbudget/truncation masking.
                cfg = _build_advantage_config(
                    loss_mask_overbudget=False,
                    mask_timeout_losers=False,
                    loss_mask_truncated_turns=False,
                    drop_zero_var_groups=False,
                    require_both_signed_trainable=False,
                    allow_nonunit_sampling=allow_nonunit,
                    max_seq_len=int(req.get("max_seq_len") or self.args.max_seq_len),
                )
                chains, ds_stats = tito_dataset.build_training_batch(episodes, trace_dir=trace_dir, cfg=cfg)
                chains = self._prefilter_visual_integrity_chains(chains, ds_stats)
                self._sync_images_to_train_workers(chains)
                ds_stats.pop("critic_update_episodes", None)
                ds_stats.pop("kept_ep_records", None)
                n_chains_total = len(chains)
                slots, lpt_stats = self._schedule_slots_across_ranks(
                    chains,
                    filter_inactive=True,
                    require_nonzero_weight=False,
                    sequence_packing=use_seq_pack,
                    pack_max_tokens=pack_cap,
                    max_heavy_per_slot=0,  # forward-only parity uses torch.no_grad() (zero CPU activation offload)
                )
                if not slots:
                    slots = [[None] * self.world_size]
                rank_slots = [[slot[r] for slot in slots] for r in range(self.world_size)]
            except Exception as exc:
                prep_error = (type(exc).__name__, str(exc))

        meta_box = [prep_error, ds_stats, lpt_stats, n_chains_total]
        if dist.is_initialized():
            dist.broadcast_object_list(meta_box, src=0, group=self.cpu_group)
        prep_error, ds_stats, lpt_stats, n_chains_total = meta_box
        if prep_error is not None:
            raise _AllRankSyncedError(f"{prep_error[0]}: {prep_error[1]}")

        local_slots_box: list[Any] = [None]
        if dist.is_initialized():
            dist.scatter_object_list(local_slots_box, rank_slots if self.rank == 0 else None, src=0, group=self.cpu_group)
            local_slots: list[Any] = local_slots_box[0]
        else:
            assert rank_slots is not None
            local_slots = rank_slots[0]

        self._model_for_mode().eval()
        self.ckpt_state["enabled"] = False
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        local_diffs: list[float] = []
        local_ep_reports: list[dict[str, Any]] = []

        with torch.no_grad(), _SlotInputPrefetcher(
            local_slots, self.processor, require_nonzero_weight=False, max_workers=1, window_size=2
        ) as prefetcher:
            for slot_idx, item in enumerate(local_slots):
                if isinstance(item, list):
                    bin_chains = [c for c in item if c is not None and c.n_asst_tokens > 0]
                elif item is not None and item.n_asst_tokens > 0:
                    bin_chains = [item]
                else:
                    bin_chains = []

                if not bin_chains:
                    dummy = self._make_dummy_inputs(32)
                    _ = self._run_backbone(dummy, offload_activations=False)
                    continue

                popped = prefetcher.pop_for_device(slot_idx, self.device)
                bin_inputs = popped if isinstance(popped, list) else [popped]
                packed_inputs, segments = self._collate_packed_bin_on_device(bin_inputs)
                hidden = self._run_backbone(packed_inputs, offload_activations=False)  # [1, T_pack, H]

                for c_item, seg in zip(bin_chains, segments):
                    target_pos = seg["assistant_mask"].nonzero(as_tuple=False).squeeze(-1)
                    if target_pos.numel() == 0:
                        continue
                    if int(target_pos[0].item()) < 1:
                        raise ValueError(
                            f"Packed parity segment boundary violation: target_pos[0]={int(target_pos[0].item())} < 1"
                        )
                    hidden_pos = int(seg["offset"]) + (target_pos - 1)
                    h_sel = hidden[0, hidden_pos, :]
                    target_ids = seg["input_ids"][0, target_pos]

                    actor_lp, ent, _ = compute_chunked_logprobs(
                        h_sel,
                        self.base_model.lm_head,
                        target_ids,
                        chunk_size=int(self.args.lm_head_chunk_size),
                    )
                    rollout_lp = seg["rollout_logprobs"].float()
                    diffs = (actor_lp - rollout_lp).abs().cpu().tolist()
                    local_diffs.extend(diffs)

                    s_diffs = sorted(diffs)
                    n_d = len(s_diffs)
                    local_ep_reports.append({
                        "ep_id": c_item.ep_id,
                        "chain_id": c_item.chain_id,
                        "tito_exact_episode": c_item.tito_exact_episode,
                        "seq_len": c_item.expanded_len,
                        "packed_bin_size": len(bin_chains),
                        "n_images": len(c_item.image_sha256s),
                        "n_tokens": n_d,
                        "mean_abs_diff": round(sum(s_diffs) / max(1, n_d), 6),
                        "p50": round(s_diffs[int(0.50 * (n_d - 1))], 6) if n_d else 0.0,
                        "p95": round(s_diffs[int(0.95 * (n_d - 1))], 6) if n_d else 0.0,
                        "max": round(s_diffs[-1], 6) if n_d else 0.0,
                        "mean_entropy": round(float(ent.mean().item()), 6) if n_d else 0.0,
                    })
                    del h_sel, actor_lp, ent
                del hidden, packed_inputs, segments, bin_inputs, popped

        # Gather all diffs & per-episode reports onto Rank 0
        gathered_diffs: list[list[float]] = [None] * self.world_size  # type: ignore
        gathered_eps: list[list[dict[str, Any]]] = [None] * self.world_size  # type: ignore
        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 3)
            if self.device.type == "cuda"
            else 0.0
        )
        gathered_vram: list[float] = [0.0] * self.world_size
        if dist.is_initialized():
            dist.all_gather_object(gathered_diffs, local_diffs, group=self.cpu_group)
            dist.all_gather_object(gathered_eps, local_ep_reports, group=self.cpu_group)
            dist.all_gather_object(gathered_vram, peak_vram_gb, group=self.cpu_group)
        else:
            gathered_diffs = [local_diffs]
            gathered_eps = [local_ep_reports]
            gathered_vram = [peak_vram_gb]

        all_diffs = sorted(x for sub in gathered_diffs for x in sub)
        all_ep_reports = [r for sub in gathered_eps for r in sub]
        all_ep_reports.sort(key=lambda r: r["chain_id"])
        n_tok = len(all_diffs)

        def _q(p: float) -> float:
            if not all_diffs:
                return 0.0
            idx = min(n_tok - 1, max(0, int(round(p * (n_tok - 1)))))
            return round(all_diffs[idx], 6)

        wall_s = round(time.monotonic() - t0, 3)
        report = {
            "ok": True,
            "cmd": "parity",
            "step": int(req.get("step", 0)),
            "n_episodes": ds_stats.get("n_episodes_kept", 0),
            "n_chains": n_chains_total,
            "n_tokens": n_tok,
            "mean": round(sum(all_diffs) / max(1, n_tok), 6) if n_tok else 0.0,
            "p50": _q(0.50),
            "p95": _q(0.95),
            "p99": _q(0.99),
            "max": round(all_diffs[-1], 6) if n_tok else 0.0,
            "wall_s": wall_s,
            "peak_vram_gb_per_rank": gathered_vram,
            "peak_vram_gb_max": max(gathered_vram) if gathered_vram else 0.0,
            "sequence_packing": use_seq_pack,
            "pack_max_tokens": pack_cap if use_seq_pack else None,
            "lpt_schedule": lpt_stats,
            "episodes": all_ep_reports,
            "dataset_stats": ds_stats,
        }
        return report

    def export_full_param_weights(
        self,
        step_num: int,
        sync_root: str | Path,
        *,
        full_ckpt_root: str | Path | None = None,
        force_save_ckpt: bool = False,
    ) -> dict[str, Any]:
        """Streaming multi-rank full-param export to `--sync-dir` with GPU `[128,128]` block-FP8 quantization for mid-32 experts.

        Peak extra GPU VRAM during export is bounded to ONE gathered tensor (`~1.0 GiB`).
        On Rank 0, completed `~2.5 GiB` shards are written concurrently in a background thread pool
        overlapped with NCCL gathers, then delivered to the SGLang hosts by the configured transport.
        """
        from safetensors.torch import save_file  # type: ignore
        from torch.distributed.tensor import DTensor

        t0 = time.monotonic()
        sync_root_p = Path(sync_root)
        target_dir = sync_root_p / f"step_{step_num:06d}"
        tmp_dir = sync_root_p / f".step_{step_num:06d}.tmp_{os.getpid()}"
        export_mid32_fp8 = not bool(getattr(self.args, "no_export_mid32_fp8", False))
        shard_target_bytes = int(2.5 * (1024**3))
        remote_hosts = list(self.remote_sync_hosts)  # empty unless --transport ssh

        # Multi-node 2x egress split push (ssh transport): every train node's local_rank==0 already receives every
        # `param.full_tensor()` AllGather for free! Writing local shards on every train node
        # lets each node push a disjoint subset of rollout hosts simultaneously over independent NICs!
        local_world_size = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", str(self.world_size))))
        nnodes = max(1, self.world_size // local_world_size)
        node_rank = self.rank // local_world_size
        use_multinode_push = bool(
            dist.is_initialized()
            and nnodes >= 2
            and len(remote_hosts) >= 2
            and not bool(getattr(self.args, "no_multinode_remote_push", False))
        )
        is_export_writer = (self.local_rank == 0) if use_multinode_push else (self.rank == 0)
        my_remote_hosts = (
            [h for idx_h, h in enumerate(remote_hosts) if (idx_h % nnodes) == node_rank]
            if (use_multinode_push and is_export_writer)
            else (remote_hosts if self.rank == 0 else [])
        )

        if is_export_writer:
            sync_root_p.mkdir(parents=True, exist_ok=True)
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)

        total_bytes = 0
        n_exported_keys = 0
        n_fp8_quantized = 0
        quant_s = 0.0
        write_futs: list[concurrent.futures.Future[None]] = []
        shard_paths: list[Path] = []
        shard_buf: dict[str, torch.Tensor] = {}
        shard_buf_bytes = 0
        write_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8) if is_export_writer else None

        # Overlapped streaming shard push: each 2.5 GiB shard is pushed to this node's assigned
        # rollout host(s) immediately upon local shard write, hiding ~16s of NIC transfer behind AllGather!
        node_log_fn = (
            self._log
            if self.rank == 0
            else (lambda m: print(f"[FSDP2-ACTOR r{self.rank}/n{node_rank}] {m}", flush=True))
        )
        streamer: Any = None
        local_push_err: str | None = None
        if is_export_writer and my_remote_hosts:
            streamer = rl_transport.make_weight_sync(
                self.transport_kind,
                sync_root=sync_root_p,
                target_dir=target_dir,
                remote_hosts=my_remote_hosts,
                streams_per_host=max(1, int(getattr(self.args, "remote_push_streams", 4))),
                log_fn=node_log_fn,
            )
            try:
                streamer.prepare()
            except Exception as exc:
                local_push_err = f"rank{self.rank}/n{node_rank} prepare {type(exc).__name__}: {exc}"
                streamer = None

        def _flush_shard(force: bool = False) -> None:
            nonlocal shard_buf, shard_buf_bytes
            if not is_export_writer or not shard_buf:
                return
            if not force and shard_buf_bytes < shard_target_bytes:
                return
            idx = len(shard_paths) + 1
            p_out = tmp_dir / f"model-{idx:05d}.safetensors"
            shard_paths.append(p_out)
            to_write = shard_buf
            shard_buf = {}
            shard_buf_bytes = 0
            assert write_pool is not None

            def _do_save(d: dict[str, torch.Tensor], dst: Path) -> None:
                save_file(d, str(dst))
                d.clear()
                if streamer is not None:
                    streamer.submit_shard(dst)

            write_futs.append(write_pool.submit(_do_save, to_write, p_out))

        t_gather0 = time.monotonic()
        try:
            with torch.no_grad():
                for hf_name, param, is_mid32 in self.full_param_export_specs:
                    w_full = param.full_tensor() if isinstance(param, DTensor) else param
                    if is_export_writer:
                        if is_mid32 and export_mid32_fp8:
                            t_q0 = time.monotonic()
                            w_q, s_inv = quantize_block_fp8_128x128(w_full)
                            quant_s += time.monotonic() - t_q0
                            w_cpu = w_q.cpu().contiguous()
                            s_cpu = s_inv.cpu().contiguous()
                            del w_q, s_inv
                            shard_buf[hf_name] = w_cpu
                            shard_buf[f"{hf_name}_scale_inv"] = s_cpu
                            nb = w_cpu.numel() * w_cpu.element_size() + s_cpu.numel() * s_cpu.element_size()
                            shard_buf_bytes += nb
                            total_bytes += nb
                            n_exported_keys += 2
                            n_fp8_quantized += 1
                        else:
                            w_cpu = w_full.to(torch.bfloat16).cpu().contiguous()
                            shard_buf[hf_name] = w_cpu
                            nb = w_cpu.numel() * w_cpu.element_size()
                            shard_buf_bytes += nb
                            total_bytes += nb
                            n_exported_keys += 1
                        _flush_shard(force=False)
                    del w_full

            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            gather_s = time.monotonic() - t_gather0

            t_w_drain0 = time.monotonic()
            local_push_s = 0.0
            full_ckpt_dir_saved: str | None = None
            full_ckpt_write_s = 0.0
            if is_export_writer:
                _flush_shard(force=True)
                for fut in write_futs:
                    fut.result()
                write_futs.clear()
                write_drain_s = time.monotonic() - t_w_drain0

                # Wait for all overlapped shard uploads BEFORE renaming local files!
                shard_drain_s = 0.0
                if streamer is not None and local_push_err is None:
                    try:
                        shard_drain_s = streamer.wait_shards()
                    except Exception as exc:
                        local_push_err = f"rank{self.rank}/n{node_rank} push {type(exc).__name__}: {exc}"

                # Rename shard files to canonical model-00001-of-NNNNN.safetensors
                n_sh = len(shard_paths)
                for idx, old_p in enumerate(shard_paths, start=1):
                    new_p = tmp_dir / f"model-{idx:05d}-of-{n_sh:05d}.safetensors"
                    os.replace(old_p, new_p)

                src_model_dir = Path(self.args.model_path)
                for fname in MINIMAL_CONFIG_SYMLINKS:
                    src = src_model_dir / fname
                    if src.exists():
                        os.symlink(str(src), str(tmp_dir / fname))

                if target_dir.exists():
                    shutil.rmtree(target_dir)
                os.replace(tmp_dir, target_dir)

                # Join any prior background ckpt copy on Rank 0 BEFORE pruning local sync dirs!
                if self.rank == 0:
                    self._join_async_ckpt()

                keep_n = max(1, int(self.args.keep_sync_dirs))
                existing = sorted(
                    [p for p in sync_root_p.glob("step_*") if p.is_dir() and not p.name.startswith(".")],
                    key=lambda p: p.name,
                )
                for old_p in existing[:-keep_n]:
                    try:
                        shutil.rmtree(old_p)
                    except OSError:
                        pass

                # Finalize remote hosts: stream tiny config symlinks + rename shards + atomic mv + prune
                # Rollout nodes never perform Rank-0 async disk ckpt copy, so strictly keep only 1 dir in
                # the rollout hosts' sync dir (saves 40-80 GiB host RAM per rollout node when it is tmpfs).
                if streamer is not None and local_push_err is None:
                    try:
                        fin_s, _span_s = streamer.finalize(
                            target_dir, n_sh, keep_n=1, total_bytes=total_bytes
                        )
                        local_push_s = shard_drain_s + fin_s
                    except Exception as exc:
                        local_push_err = f"rank{self.rank}/n{node_rank} finalize {type(exc).__name__}: {exc}"

                # Periodic persistent full-param checkpoint saving strictly on Rank 0
                # When keep_sync_dirs >= 2 and not force_save_ckpt, copy asynchronously in background
                # so Step 10/20/30... incurs 0.0s stall (joined safely before next sync-dir prune or shutdown).
                if self.rank == 0 and local_push_err is None:
                    ckpt_root_str = str(full_ckpt_root or "").strip()
                    save_every = max(0, int(getattr(self.args, "save_ckpt_every", 10)))
                    should_save_ckpt = bool(
                        ckpt_root_str
                        and (force_save_ckpt or (save_every > 0 and step_num > 0 and (step_num % save_every == 0)))
                    )
                    if should_save_ckpt:
                        ck_root_p = Path(ckpt_root_str)
                        ck_dst = ck_root_p / f"step_{step_num:06d}"
                        keep_ck = max(1, int(getattr(self.args, "keep_full_ckpts", 3)))
                        trainer_state_snap = {
                            "global_step": int(self.global_step),
                            "export_step_num": int(step_num),
                            "train_scope": self.train_scope,
                            "optimizer_mode": self.optimizer_mode,
                            "lr_base": float(getattr(self.args, "lr", 0.0)),
                            "n_exported_keys": n_exported_keys,
                            "n_fp8_quantized": n_fp8_quantized,
                            "entropy_guard": serialize_entropy_guard_state(self.entropy_guard),
                        }
                        src_dir_snap = Path(target_dir)

                        def _do_full_ckpt_copy() -> None:
                            t_ck0 = time.monotonic()
                            ck_root_p.mkdir(parents=True, exist_ok=True)
                            ck_tmp = ck_root_p / f".step_{step_num:06d}.tmp_{os.getpid()}"
                            if ck_tmp.exists():
                                shutil.rmtree(ck_tmp)
                            ck_tmp.mkdir(parents=True, exist_ok=True)
                            for sf_p in sorted(src_dir_snap.glob("*.safetensors")):
                                shutil.copy2(str(sf_p), str(ck_tmp / sf_p.name))
                            _atomic_write_json(ck_tmp / "trainer_state.json", trainer_state_snap)
                            if ck_dst.exists():
                                shutil.rmtree(ck_dst)
                            os.replace(ck_tmp, ck_dst)
                            existing_ck = sorted(
                                [p for p in ck_root_p.glob("step_*") if p.is_dir() and not p.name.startswith(".")],
                                key=lambda p: p.name,
                            )
                            for old_ck in existing_ck[:-keep_ck]:
                                try:
                                    shutil.rmtree(old_ck)
                                except OSError:
                                    pass
                            self._log(
                                f"Saved full-param checkpoint {ck_dst} in {time.monotonic() - t_ck0:.2f}s"
                            )

                        full_ckpt_dir_saved = str(ck_dst)
                        if keep_n >= 2 and not force_save_ckpt:
                            def _bg_wrapper() -> None:
                                try:
                                    _do_full_ckpt_copy()
                                except Exception as exc:
                                    self._async_ckpt_err = f"{type(exc).__name__}: {exc}"

                            self._async_ckpt_err = None
                            t_ck = threading.Thread(
                                target=_bg_wrapper,
                                name=f"async-ckpt-s{step_num}",
                                daemon=False,
                            )
                            t_ck.start()
                            self._async_ckpt_thread = t_ck
                            full_ckpt_write_s = 0.0
                        else:
                            t_ck_sync0 = time.monotonic()
                            _do_full_ckpt_copy()
                            full_ckpt_write_s = time.monotonic() - t_ck_sync0
            else:
                write_drain_s = 0.0
        finally:
            if write_pool is not None:
                write_pool.shutdown(wait=True)
            if streamer is not None:
                streamer.close()

        remote_push_s = local_push_s
        push_times_by_node: list[float] = [round(local_push_s, 3)] if is_export_writer else []
        if dist.is_initialized():
            push_results: list[tuple[float, str | None, bool]] = [(0.0, None, False)] * self.world_size
            dist.all_gather_object(push_results, (local_push_s, local_push_err, bool(my_remote_hosts)), group=self.cpu_group)
            push_errs = [err for _, err, _ in push_results if err is not None]
            if push_errs:
                raise RuntimeError(f"Remote weight-sync push failed across train nodes: {push_errs}")
            active_push_times = [round(float(t_p), 3) for t_p, _, active in push_results if active]
            remote_push_s = max(active_push_times) if active_push_times else 0.0
            push_times_by_node = active_push_times
            if use_multinode_push and self.rank == 0 and active_push_times:
                self._log(
                    f"2-node split remote push complete: max={remote_push_s:.2f}s per_node={active_push_times} "
                    f"({len(remote_hosts)} hosts across {len(active_push_times)} train nodes)"
                )
        elif local_push_err is not None:
            raise RuntimeError(local_push_err)

        total_s = time.monotonic() - t0
        return {
            "export_dir": str(target_dir),
            "train_scope": self.train_scope,
            "lora_adapter_dir": full_ckpt_dir_saved if self.rank == 0 else None,
            "full_ckpt_dir": full_ckpt_dir_saved if self.rank == 0 else None,
            "full_ckpt_write_s": round(full_ckpt_write_s, 3) if self.rank == 0 else 0.0,
            "n_tensors": len(self.full_param_export_specs),
            "n_exported_keys": n_exported_keys if self.rank == 0 else 0,
            "n_fp8_quantized": n_fp8_quantized if self.rank == 0 else 0,
            "n_shards": len(shard_paths) if self.rank == 0 else 0,
            "total_gb": round(total_bytes / (1024**3), 4) if self.rank == 0 else 0.0,
            "gather_merge_s": round(gather_s, 3),
            "fp8_quant_s": round(quant_s, 3) if self.rank == 0 else 0.0,
            "write_safetensors_s": round(write_drain_s, 3) if self.rank == 0 else 0.0,
            "remote_push_s": round(remote_push_s, 3) if self.rank == 0 else 0.0,
            "remote_push_nodes": len(push_times_by_node) if self.rank == 0 else 0,
            "remote_push_per_node_s": push_times_by_node if self.rank == 0 else [],
            "total_export_s": round(total_s, 3),
        }

    def export_weights(
        self,
        step_num: int,
        sync_root: str | Path,
        *,
        full_ckpt_root: str | Path | None = None,
        force_save_ckpt: bool = False,
    ) -> dict[str, Any]:
        """Export the current full-parameter weights to `<sync_root>/step_<step_num:06d>/`."""
        if not str(sync_root or "").strip():
            raise _AllRankSyncedError("--sync-dir is required to export weights")
        return self.export_full_param_weights(
            step_num,
            sync_root,
            full_ckpt_root=full_ckpt_root,
            force_save_ckpt=force_save_ckpt,
        )

    # ------------------------------------------------------------------
    # Mode 2: Single RL Optimization Step + Export + Optional Hot-Sync
    # ------------------------------------------------------------------

    def _pre_slot_offload_consensus(
        self,
        local_seq_len: int,
        *,
        offload_seq_thresh_override: int | None = None,
    ) -> tuple[bool, str]:
        """Strictly per-rank local CPU activation-offload decision BEFORE `_run_backbone`.

        Uses `pin_memory=False` + `--offload-layer-stride 2` ONLY on ranks whose own slot exceeds
        `offload_seq_thresh` or has `< offload_free_mem_gb` free VRAM. Zero NCCL/Gloo collectives
        depend on `saved_tensors_hooks`, eliminating 3x cross-rank host RAM amplification!
        """
        free_thresh = float(getattr(self.args, "offload_free_mem_gb", 18.0))
        seq_thresh = (
            int(offload_seq_thresh_override)
            if offload_seq_thresh_override is not None
            else int(getattr(self.args, "offload_seq_thresh", 58000))
        )
        local_free_gb = 999.0
        if torch.cuda.is_available() and self.device.type == "cuda":
            free_b, _ = torch.cuda.mem_get_info(self.device)
            local_free_gb = float(free_b) / (1024**3)
            if local_free_gb < free_thresh:
                torch.cuda.empty_cache()
                free_b, _ = torch.cuda.mem_get_info(self.device)
                local_free_gb = float(free_b) / (1024**3)

        return should_enable_local_offload(
            local_seq_len,
            local_free_gb,
            offload_seq_thresh=seq_thresh,
            offload_free_mem_gb=free_thresh,
        )

    def _run_fwd_bwd_slots(
        self,
        local_slots: Sequence[tito_dataset.ChainItem | None],
        *,
        loss_mode: str,
        effective_sc: str,
        icepop_low: float | None = None,
        icepop_high: float | None = None,
        kl_ref_coef: float = 0.0,
        offload_seq_thresh: int | None = None,
        offload_mid_seq_thresh: int | None = None,
        offload_mid_stride: int | None = None,
        offload_layer_stride: int | None = None,
        offload_full_seq_thresh: int | None = None,
        ckpt_skip_every: int | None = None,
        ckpt_skip_max_seq: int | None = None,
    ) -> dict[str, Any]:
        """Execute fwd+bwd across `local_slots` with proactive pre-slot CPU Gloo offload consensus.

        Uses ThreadPoolExecutor(8) sliding-window CPU image/tensor prefetching overlapped with GPU compute.
        NEVER catches single-rank OOM mid-FSDP2 (eliminating AB-BA NCCL/Gloo deadlock risk!).
        """
        self._model_for_mode().train()
        self.ckpt_state["enabled"] = True
        self.optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        t_fb0 = time.monotonic()
        loss_sum = 0.0
        n_tok_local = 0
        ent_sum = 0.0
        kl_sum = 0.0
        kl_ref_sum = 0.0
        ref_fwd_s = 0.0
        abs_diff_sum = 0.0
        ratio_sum = 0.0
        ratio_max = 0.0
        n_clipped = 0
        sc_active = 0
        offload_slots = 0
        offload_reasons: list[str] = []

        prev_stride = self.ckpt_state.get("offload_layer_stride", 2)
        prev_mid_thresh = self.ckpt_state.get("offload_mid_seq_thresh", 82000)
        prev_mid_stride = self.ckpt_state.get("offload_mid_stride", 4)
        prev_full_thresh = self.ckpt_state.get("offload_full_seq_thresh", 90000)
        prev_skip_every = self.ckpt_state.get("ckpt_skip_every", 0)
        if offload_layer_stride is not None:
            self.ckpt_state["offload_layer_stride"] = max(1, int(offload_layer_stride))
        if offload_mid_seq_thresh is not None:
            self.ckpt_state["offload_mid_seq_thresh"] = int(offload_mid_seq_thresh)
        if offload_mid_stride is not None:
            self.ckpt_state["offload_mid_stride"] = max(1, int(offload_mid_stride))
        if offload_full_seq_thresh is not None:
            self.ckpt_state["offload_full_seq_thresh"] = int(offload_full_seq_thresh)
        eff_ckpt_skip_every = max(
            0, int(prev_skip_every if ckpt_skip_every is None else ckpt_skip_every)
        )
        eff_ckpt_skip_max_seq = max(
            0,
            int(
                getattr(self.args, "ckpt_skip_max_seq", 50000)
                if ckpt_skip_max_seq is None
                else ckpt_skip_max_seq
            ),
        )
        self.ckpt_state["ckpt_skip_every"] = eff_ckpt_skip_every
        self.ckpt_state["slot_allow_ckpt_skip"] = False
        eff_full_gc_thresh = int(self.ckpt_state.get("offload_full_seq_thresh", 90000))

        try:
          with _SlotInputPrefetcher(
              local_slots, self.processor, require_nonzero_weight=True, max_workers=1, window_size=2
          ) as prefetcher:
              for slot_idx, item in enumerate(local_slots):
                faulthandler.dump_traceback_later(600, repeat=True, file=sys.stderr)
                try:
                    # CRITICAL for full-param MoE (34.1B -> 68.14 GiB unsharded BF16 grads!):
                    # `set_requires_gradient_sync(False)` retains ALL 40 layers' unsharded grads on every GPU
                    # (`unsharded_accumulated_grad`), causing instant 93 GiB OOM on slot 0!
                    # Keeping grad sync enabled reduce-scatters each layer immediately into
                    # 4.26 GiB sharded grads and accumulates (`+=`) across slots (mathematically identical,
                    # saves 63.88 GiB VRAM/GPU!).
                    self._set_grad_sync(True)

                    if isinstance(item, list):
                        active_in_bin = [
                            c for c in item if c is not None and c.n_asst_tokens > 0 and float(c.token_weight) != 0.0
                        ]
                        is_dummy = len(active_in_bin) == 0
                        local_seq_len = sum(int(c.expanded_len) for c in active_in_bin)
                    else:
                        is_dummy = item is None or item.n_asst_tokens == 0 or float(item.token_weight) == 0.0
                        local_seq_len = 0 if is_dummy else int(item.expanded_len)

                    # Per-rank local CPU activation-offload decision BEFORE entering `_run_backbone`!
                    slot_offload, off_reason = self._pre_slot_offload_consensus(
                        local_seq_len,
                        offload_seq_thresh_override=offload_seq_thresh,
                    )

                    if is_dummy:
                        # When `visual` is frozen, verify it has 0 trainable params.
                        # When `self.visual_trainable` is True, `_run_backbone(dummy)` automatically runs a
                        # cached 1-image zero-weighted visual pass BEFORE `language_model` for 100% FSDP2 lockstep!
                        if not self.visual_trainable:
                            self._assert_visual_frozen()
                        dummy = self._make_dummy_inputs(32)
                        try:
                            hidden = self._run_backbone(dummy, offload_activations=False)
                            (hidden.sum() * 0.0).backward()
                        finally:
                            if self._fast_kernels_mod is not None:
                                self._fast_kernels_mod.clear_qsa_indexer_cache()
                        del hidden, dummy
                        continue

                    assert item is not None
                    if slot_offload:
                        offload_slots += 1
                        offload_reasons.append(f"slot{slot_idx}:{off_reason}")

                    popped = prefetcher.pop_for_device(slot_idx, self.device)
                    bin_inputs = popped if isinstance(popped, list) else [popped]
                    packed_inputs, segments = self._collate_packed_bin_on_device(bin_inputs)

                    eff_icepop_low = float(self.args.icepop_low if icepop_low is None else icepop_low)
                    eff_icepop_high = float(self.args.icepop_high if icepop_high is None else icepop_high)
                    h_sels: list[torch.Tensor] = []
                    grad_h_sels: list[torch.Tensor] = []
                    allow_skip_this_slot = False
                    if (
                        eff_ckpt_skip_every > 0
                        and not slot_offload
                        and local_seq_len <= eff_ckpt_skip_max_seq
                    ):
                        if torch.cuda.is_available() and self.device.type == "cuda":
                            free_b_sk, _ = torch.cuda.mem_get_info(self.device)
                            allow_skip_this_slot = (float(free_b_sk) / (1024**3)) >= 26.0
                        else:
                            allow_skip_this_slot = True
                    self.ckpt_state["slot_allow_ckpt_skip"] = allow_skip_this_slot
                    try:
                        hidden = self._run_backbone(packed_inputs, offload_activations=slot_offload)
                        for seg_i, seg in enumerate(segments):
                            off_i = int(seg["offset"])
                            len_i = int(seg["length"])
                            target_pos = seg["assistant_mask"].nonzero(as_tuple=False).squeeze(-1)
                            if target_pos.numel() == 0:
                                continue
                            # Strict cross-episode shift guard: token 0 of an episode can never predict from ep_{i-1}!
                            if int(target_pos[0].item()) < 1:
                                raise ValueError(
                                    f"Assistant token at local position 0 in packed segment (offset={off_i}, len={len_i}); "
                                    "refusing cross-episode hidden_pos shift!"
                                )
                            h_seg = hidden[0, off_i : off_i + len_i, :]
                            h_sel_i = h_seg[target_pos - 1, :]
                            target_ids_i = seg["input_ids"][0, target_pos]

                            # Multiply by world_size so FSDP2's AVG reduce-scatter yields the exact global batch sum!
                            grad_i, m = compute_chunked_rl_loss_and_grad(
                                h_sel_i,
                                self.base_model.lm_head,
                                target_ids_i,
                                seg["rollout_logprobs"],
                                seg["token_advantages"],
                                seg["token_weight"],
                                loss_mode=loss_mode,
                                score_centering=effective_sc,
                                rollout_topk_ids=seg["rollout_topk_ids"],
                                rollout_topk_logprobs=seg["rollout_topk_logprobs"],
                                icepop_low=eff_icepop_low,
                                icepop_high=eff_icepop_high,
                                gspo_clip_low=float(self.args.gspo_clip_low),
                                gspo_clip_high=float(self.args.gspo_clip_high),
                                chunk_size=int(self.args.lm_head_chunk_size),
                                grad_scale=float(self.world_size),
                                ref_logprobs=None,
                                kl_ref_coef=float(kl_ref_coef),
                                token_weight_mults=seg.get("token_weight_mults"),
                            )
                            h_sels.append(h_sel_i)
                            grad_h_sels.append(grad_i)

                            loss_sum += m["loss"]
                            n_tok_local += m["n_tokens"]
                            ent_sum += m["entropy_sum"]
                            kl_sum += m["kl_approx_sum"]
                            kl_ref_sum += m.get("kl_ref_sum", 0.0)
                            abs_diff_sum += m["abs_lp_diff_sum"]
                            ratio_sum += m["is_ratio_sum"]
                            ratio_max = max(ratio_max, m["is_ratio_max"])
                            n_clipped += m["n_clipped"]
                            sc_active += m["sc_active_tokens"]

                        if len(h_sels) == 1:
                            h_sels[0].backward(grad_h_sels[0])
                        elif len(h_sels) > 1:
                            torch.autograd.backward(h_sels, grad_h_sels)
                        else:
                            (hidden.sum() * 0.0).backward()
                    finally:
                        self.ckpt_state["slot_allow_ckpt_skip"] = False
                        if self._fast_kernels_mod is not None:
                            self._fast_kernels_mod.clear_qsa_indexer_cache()

                    del grad_h_sels, h_sels, hidden, packed_inputs, segments, bin_inputs, popped
                    if slot_offload and eff_full_gc_thresh > 0 and local_seq_len >= eff_full_gc_thresh:
                        gc.collect()
                finally:
                    faulthandler.cancel_dump_traceback_later()
        finally:
            self.ckpt_state["offload_layer_stride"] = prev_stride
            self.ckpt_state["offload_mid_seq_thresh"] = prev_mid_thresh
            self.ckpt_state["offload_mid_stride"] = prev_mid_stride
            self.ckpt_state["offload_full_seq_thresh"] = prev_full_thresh
            self.ckpt_state["ckpt_skip_every"] = prev_skip_every
            self.ckpt_state["slot_allow_ckpt_skip"] = False

        self._set_grad_sync(True)
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        fwd_bwd_s = time.monotonic() - t_fb0
        return {
            "fwd_bwd_s": fwd_bwd_s,
            "ref_fwd_s": ref_fwd_s,
            "loss_sum": loss_sum,
            "n_tok_local": n_tok_local,
            "ent_sum": ent_sum,
            "kl_sum": kl_sum,
            "kl_ref_sum": kl_ref_sum,
            "abs_diff_sum": abs_diff_sum,
            "ratio_sum": ratio_sum,
            "ratio_max": ratio_max,
            "n_clipped": n_clipped,
            "sc_active": sc_active,
            "offload_slots": offload_slots,
            "offload_reasons": offload_reasons,
        }

    def run_step(self, req: dict[str, Any]) -> dict[str, Any]:
        """Run ONE full FSDP2 RL step (load/score -> LPT -> fwd+bwd -> AdamW -> export -> sync)."""
        t_step0 = time.monotonic()
        step_num = int(req.get("step", self.global_step + 1))
        trace_dir = req.get("trace_dir") or self.args.trace_dir
        episodes = req.get("episodes") or []

        lo_ov = req.get("loss_opts") if isinstance(req.get("loss_opts"), dict) else {}
        loss_mode = str(req.get("loss_mode") or self.args.loss_mode).strip().lower()
        adv_opts = resolve_step_advantage_opts(req, self.args)
        agg = str(adv_opts["agg"])
        agg_norm_tokens = float(adv_opts["agg_norm_tokens"])
        adv_center = str(adv_opts["adv_center"])
        requested_sc = str(adv_opts["score_centering"])
        sc_explicit = bool(adv_opts["score_centering_explicit"])
        drop_zero_var = bool(
            req.get("drop_zero_var_groups")
            if req.get("drop_zero_var_groups") is not None
            else self.args.drop_zero_var_groups
        )
        require_both_signed = bool(
            req.get("require_both_signed_trainable")
            if req.get("require_both_signed_trainable") is not None
            else (not bool(getattr(self.args, "no_require_both_signed_trainable", False)))
        )
        allow_nonunit = bool(
            req.get("allow_nonunit_sampling")
            if req.get("allow_nonunit_sampling") is not None
            else getattr(self.args, "allow_nonunit_sampling", False)
        )
        allow_gspo_mixed = bool(
            req.get("allow_gspo_mixed_versions")
            if req.get("allow_gspo_mixed_versions") is not None
            else getattr(self.args, "allow_gspo_mixed_versions", False)
        )
        loss_mask_ob = bool(
            req.get("loss_mask_overbudget")
            if req.get("loss_mask_overbudget") is not None
            else (not bool(self.args.no_loss_mask_overbudget))
        )
        mask_timeout_losers = bool(
            req.get("mask_timeout_losers")
            if req.get("mask_timeout_losers") is not None
            else bool(getattr(self.args, "mask_timeout_losers", False))
        )
        loss_mask_trunc = bool(
            req.get("loss_mask_truncated_turns")
            if req.get("loss_mask_truncated_turns") is not None
            else (not bool(self.args.no_loss_mask_truncated_turns))
        )
        eff_penalty_coef = float(
            req.get("eff_penalty_coef")
            if req.get("eff_penalty_coef") is not None
            else self.args.eff_penalty_coef
        )
        kl_ref_coef = float(
            req["kl_ref_coef"]
            if req.get("kl_ref_coef") is not None
            else getattr(self.args, "kl_ref_coef", 0.0)
        )
        if kl_ref_coef > 0.0:
            # The KL-to-reference forward pass is not shipped: every release stage trained with kl_ref_coef = 0.
            raise _AllRankSyncedError(f"kl_ref_coef={kl_ref_coef} > 0 is not supported (release recipe: 0.0)")
        rupo_variant = str(
            req["rupo_variant"]
            if req.get("rupo_variant") is not None
            else getattr(self.args, "rupo_variant", "stage_c")
        ).strip().lower()
        concise_win_bonus = float(
            req["concise_win_bonus"]
            if req.get("concise_win_bonus") is not None
            else getattr(self.args, "concise_win_bonus", 0.0)
        )
        clean_grasp_win_bonus = float(
            req["clean_grasp_win_bonus"]
            if req.get("clean_grasp_win_bonus") is not None
            else getattr(self.args, "clean_grasp_win_bonus", 0.0)
        )
        failure_len_weight_cap_ratio = float(
            req["failure_len_weight_cap_ratio"]
            if req.get("failure_len_weight_cap_ratio") is not None
            else getattr(self.args, "failure_len_weight_cap_ratio", 0.0)
        )
        strict_zero_center_tokens = bool(
            req["strict_zero_center_tokens"]
            if req.get("strict_zero_center_tokens") is not None
            else getattr(self.args, "strict_zero_center_tokens", False)
        )
        explore_dv_protect_frac = float(
            req["explore_dv_protect_frac"]
            if req.get("explore_dv_protect_frac") is not None
            else getattr(self.args, "explore_dv_protect_frac", 0.0)
        )
        explore_dv_threshold = float(
            req["explore_dv_threshold"]
            if req.get("explore_dv_threshold") is not None
            else getattr(self.args, "explore_dv_threshold", 0.02)
        )
        repeat_turn_penalty = float(
            req["repeat_turn_penalty"]
            if req.get("repeat_turn_penalty") is not None
            else getattr(self.args, "repeat_turn_penalty", 0.0)
        )
        action_token_weight = float(
            req["action_token_weight"]
            if req.get("action_token_weight") is not None
            else getattr(self.args, "action_token_weight", 1.0)
        )
        think_token_weight = float(
            req["think_token_weight"]
            if req.get("think_token_weight") is not None
            else getattr(self.args, "think_token_weight", 1.0)
        )
        think_end_token_id = int(
            req["think_end_token_id"]
            if req.get("think_end_token_id") is not None
            else getattr(self.args, "think_end_token_id", tito_dataset.DEFAULT_THINK_END_TOKEN_ID)
        )
        icepop_low = float(
            req["icepop_low"]
            if req.get("icepop_low") is not None
            else (lo_ov["icepop_low"] if lo_ov.get("icepop_low") is not None else self.args.icepop_low)
        )
        icepop_high = float(
            req["icepop_high"]
            if req.get("icepop_high") is not None
            else (lo_ov["icepop_high"] if lo_ov.get("icepop_high") is not None else self.args.icepop_high)
        )
        eff_offload_seq_thresh = int(
            req["offload_seq_thresh"]
            if req.get("offload_seq_thresh") is not None
            else getattr(self.args, "offload_seq_thresh", 58000)
        )
        eff_offload_layer_stride = max(
            1,
            int(
                req["offload_layer_stride"]
                if req.get("offload_layer_stride") is not None
                else getattr(self.args, "offload_layer_stride", 2)
            ),
        )
        eff_offload_full_seq_thresh = int(
            req["offload_full_seq_thresh"]
            if req.get("offload_full_seq_thresh") is not None
            else getattr(self.args, "offload_full_seq_thresh", 90000)
        )
        eff_offload_mid_seq_thresh = int(
            req["offload_mid_seq_thresh"]
            if req.get("offload_mid_seq_thresh") is not None
            else getattr(self.args, "offload_mid_seq_thresh", 82000)
        )
        eff_offload_mid_stride = max(
            1,
            int(
                req["offload_mid_stride"]
                if req.get("offload_mid_stride") is not None
                else getattr(self.args, "offload_mid_stride", 4)
            ),
        )
        eff_ckpt_skip_every = max(
            0,
            int(
                req["ckpt_skip_every"]
                if req.get("ckpt_skip_every") is not None
                else getattr(self.args, "ckpt_skip_every", 0)
            ),
        )
        eff_ckpt_skip_max_seq = max(
            0,
            int(
                req["ckpt_skip_max_seq"]
                if req.get("ckpt_skip_max_seq") is not None
                else getattr(self.args, "ckpt_skip_max_seq", 50000)
            ),
        )

        # Rank 0 exclusively loads and scores the batch,
        # validates GSPO/score-centering/sampling contracts, schedules LPT slots, and distributes per-rank slots
        # over CPU Gloo so every rank gets exact identical advantages & zero race conditions.
        prep_error: tuple[str, str] | None = None
        skip_reason: str | None = None
        ds_stats: dict[str, Any] = {}
        lpt_stats: dict[str, Any] = {}
        effective_sc = "off"
        sc_fallback = False
        sc_reason = "off"
        gspo_mixed: list[dict[str, Any]] = []
        n_chains_total = 0
        n_slots = 0
        rank_slots: list[list[tito_dataset.ChainItem | None]] | None = None
        prep_load_s = 0.0
        prep_vis_check_s = 0.0
        prep_img_sync_s = 0.0
        prep_schedule_s = 0.0

        if self.rank == 0:
            try:
                cfg_sc_for_ds = "off" if (loss_mode != "icepop" and not sc_explicit) else requested_sc
                acfg = _build_advantage_config(
                    agg=agg,
                    agg_norm_tokens=agg_norm_tokens,
                    adv_center=adv_center,
                    score_centering=cfg_sc_for_ds,
                    drop_zero_var_groups=drop_zero_var,
                    require_both_signed_trainable=require_both_signed,
                    allow_nonunit_sampling=allow_nonunit,
                    loss_mask_overbudget=loss_mask_ob,
                    mask_timeout_losers=mask_timeout_losers,
                    loss_mask_truncated_turns=loss_mask_trunc,
                    max_seq_len=int(req.get("max_seq_len") or self.args.max_seq_len),
                    disturbance_enabled=not bool(self.args.disable_disturbance),
                    eff_penalty_coef=eff_penalty_coef,
                    eff_turn_min_tokens=int(getattr(self.args, "eff_turn_min_tokens", 10240)),
                    eff_t2_turn_min_tokens=(
                        int(getattr(self.args, "eff_t2_turn_min_tokens", 0))
                        if int(getattr(self.args, "eff_t2_turn_min_tokens", 0)) > 0
                        else None
                    ),
                    concise_win_bonus=concise_win_bonus,
                    clean_grasp_win_bonus=clean_grasp_win_bonus,
                    failure_len_weight_cap_ratio=failure_len_weight_cap_ratio,
                    strict_zero_center_tokens=strict_zero_center_tokens,
                    explore_dv_protect_frac=explore_dv_protect_frac,
                    explore_dv_threshold=explore_dv_threshold,
                    repeat_turn_penalty=repeat_turn_penalty,
                    action_token_weight=action_token_weight,
                    think_token_weight=think_token_weight,
                    think_end_token_id=think_end_token_id,
                    graded_reward=bool(
                        req["graded_reward"]
                        if req.get("graded_reward") is not None
                        else getattr(self.args, "graded_reward", False)
                    ),
                    partial_native_reward=float(
                        req["partial_native_reward"]
                        if req.get("partial_native_reward") is not None
                        else getattr(self.args, "partial_native_reward", 0.60)
                    ),
                    partial_subgoal_scale=float(
                        req["partial_subgoal_scale"]
                        if req.get("partial_subgoal_scale") is not None
                        else getattr(self.args, "partial_subgoal_scale", 0.35)
                    ),
                    partial_held_reward=float(
                        req["partial_held_reward"]
                        if req.get("partial_held_reward") is not None
                        else getattr(self.args, "partial_held_reward", 0.10)
                    ),
                    finish_fp_penalty=float(
                        req["finish_fp_penalty"]
                        if req.get("finish_fp_penalty") is not None
                        else getattr(self.args, "finish_fp_penalty", -0.10)
                    ),
                    no_held_reward_on_turn_limit=bool(
                        req["no_held_reward_on_turn_limit"]
                        if req.get("no_held_reward_on_turn_limit") is not None
                        else getattr(self.args, "no_held_reward_on_turn_limit", False)
                    ),
                    zero_win_len_cap_tokens=int(
                        req["zero_win_len_cap_tokens"]
                        if req.get("zero_win_len_cap_tokens") is not None
                        else getattr(self.args, "zero_win_len_cap_tokens", 0)
                    ),
                    finish_fp_turn_penalty=float(
                        req["finish_fp_turn_penalty"]
                        if req.get("finish_fp_turn_penalty") is not None
                        else getattr(self.args, "finish_fp_turn_penalty", 0.0)
                    ),
                    empty_grasp_turn_penalty=float(
                        req["empty_grasp_turn_penalty"]
                        if req.get("empty_grasp_turn_penalty") is not None
                        else getattr(self.args, "empty_grasp_turn_penalty", 0.0)
                    ),
                    grasp_slip_turn_penalty=float(
                        req["grasp_slip_turn_penalty"]
                        if req.get("grasp_slip_turn_penalty") is not None
                        else getattr(self.args, "grasp_slip_turn_penalty", 0.0)
                    ),
                    wrong_grasp_turn_penalty=float(
                        req["wrong_grasp_turn_penalty"]
                        if req.get("wrong_grasp_turn_penalty") is not None
                        else getattr(self.args, "wrong_grasp_turn_penalty", 0.0)
                    ),
                    first_grasp_clean_bonus=float(
                        req["first_grasp_clean_bonus"]
                        if req.get("first_grasp_clean_bonus") is not None
                        else getattr(self.args, "first_grasp_clean_bonus", 0.0)
                    ),
                    short_circuit_turn_penalty=float(
                        req["short_circuit_turn_penalty"]
                        if req.get("short_circuit_turn_penalty") is not None
                        else getattr(self.args, "short_circuit_turn_penalty", 0.0)
                    ),
                    causal_prev_turn_frac=float(
                        req["causal_prev_turn_frac"]
                        if req.get("causal_prev_turn_frac") is not None
                        else getattr(self.args, "causal_prev_turn_frac", 0.0)
                    ),
                    progress_reward=bool(
                        req["progress_reward"]
                        if req.get("progress_reward") is not None
                        else getattr(self.args, "progress_reward", False)
                    ),
                    progress_alpha_p=float(
                        req["progress_alpha_p"]
                        if req.get("progress_alpha_p") is not None
                        else getattr(self.args, "progress_alpha_p", 0.45)
                    ),
                    progress_alpha_e=float(
                        req["progress_alpha_e"]
                        if req.get("progress_alpha_e") is not None
                        else getattr(self.args, "progress_alpha_e", 0.05)
                    ),
                    progress_turn_budget=int(
                        req["progress_turn_budget"]
                        if req.get("progress_turn_budget") is not None
                        else getattr(self.args, "progress_turn_budget", 45)
                    ),
                    progress_turn_lambda=float(
                        req["progress_turn_lambda"]
                        if req.get("progress_turn_lambda") is not None
                        else getattr(self.args, "progress_turn_lambda", 0.30)
                    ),
                    progress_turn_clip=float(
                        req["progress_turn_clip"]
                        if req.get("progress_turn_clip") is not None
                        else getattr(self.args, "progress_turn_clip", 2.0)
                    ),
                    compact_arrays=bool(not getattr(self.args, "no_compact_arrays", False)),
                    rupo_variant=rupo_variant,
                )
                t_pl0 = time.monotonic()
                chains, ds_stats = tito_dataset.build_training_batch(
                    episodes,
                    trace_dir=trace_dir,
                    cfg=acfg,
                    process_pool=self._get_load_pool(),
                )
                prep_load_s = time.monotonic() - t_pl0
                # Strip bulky per-episode records before JSON reporting
                ds_stats.pop("critic_update_episodes", None)
                ds_stats.pop("kept_ep_records", None)

                t_pv0 = time.monotonic()
                chains = self._prefilter_visual_integrity_chains(chains, ds_stats)
                prep_vis_check_s = time.monotonic() - t_pv0
                prep_img_sync_s = float(self._sync_images_to_train_workers(chains))
                n_chains_total = len(chains)
                if not chains:
                    skip_reason = "no_trainable_chains"
                else:
                    effective_sc, sc_fallback, sc_reason = resolve_effective_score_centering(
                        requested_sc,
                        loss_mode=loss_mode,
                        chains=chains,
                        explicit=sc_explicit,
                    )
                    if loss_mode == "gspo":
                        active_for_gspo = [
                            c for c in chains if not c.overbudget_masked and c.n_asst_tokens > 0 and float(c.token_weight) != 0.0
                        ]
                        gspo_mixed = check_gspo_mixed_weight_versions(active_for_gspo, allow_mixed=allow_gspo_mixed)
                        if gspo_mixed:
                            self._log(
                                f"WARNING: loss_mode='gspo' running with {len(gspo_mixed)} mixed-version chain(s) "
                                f"(--allow-gspo-mixed-versions): {gspo_mixed[:3]}"
                            )

                    t_ps0 = time.monotonic()
                    use_seq_pack = bool(
                        req["sequence_packing"]
                        if req.get("sequence_packing") is not None
                        else getattr(self.args, "sequence_packing", False)
                    )
                    pack_cap = int(
                        req["pack_max_tokens"]
                        if req.get("pack_max_tokens") is not None
                        else getattr(self.args, "pack_max_tokens", 58000)
                    )
                    max_heavy_per_slot = int(
                        req["max_heavy_offload_ranks_per_slot"]
                        if req.get("max_heavy_offload_ranks_per_slot") is not None
                        else getattr(self.args, "max_heavy_offload_ranks_per_slot", 1)
                    )
                    slots, lpt_stats = self._schedule_slots_across_ranks(
                        chains,
                        filter_inactive=True,
                        require_nonzero_weight=True,
                        sequence_packing=use_seq_pack,
                        pack_max_tokens=pack_cap,
                        max_heavy_per_slot=max_heavy_per_slot,
                        offload_seq_thresh=eff_offload_seq_thresh,
                        offload_full_seq_thresh=eff_offload_full_seq_thresh,
                    )
                    prep_schedule_s = time.monotonic() - t_ps0
                    if not slots:
                        skip_reason = "no_active_trainable_chains"
                    else:
                        n_slots = len(slots)
                        rank_slots = [[slot[r] for slot in slots] for r in range(self.world_size)]
            except Exception as exc:
                prep_error = (type(exc).__name__, str(exc))

        prep_meta = [
            prep_error,
            skip_reason,
            lpt_stats,
            ds_stats,
            effective_sc,
            sc_fallback,
            sc_reason,
            gspo_mixed,
            n_chains_total,
            n_slots,
        ]
        if dist.is_initialized():
            dist.broadcast_object_list(prep_meta, src=0, group=self.cpu_group)
        (
            prep_error,
            skip_reason,
            lpt_stats,
            ds_stats,
            effective_sc,
            sc_fallback,
            sc_reason,
            gspo_mixed,
            n_chains_total,
            n_slots,
        ) = prep_meta

        if prep_error is not None:
            raise _AllRankSyncedError(f"{prep_error[0]}: {prep_error[1]}")

        if skip_reason is not None:
            return {
                "ok": True,
                "skipped": True,
                "skip_reason": skip_reason,
                "reason": skip_reason,
                "cmd": "step",
                "step": step_num,
                "global_step": self.global_step,
                "world_size": self.world_size,
                "lpt_schedule": lpt_stats or None,
                "dataset_stats": ds_stats,
                "wall_s": round(time.monotonic() - t_step0, 3),
            }

        t_sc0 = time.monotonic()
        local_slots_box: list[Any] = [None]
        if dist.is_initialized():
            dist.scatter_object_list(local_slots_box, rank_slots if self.rank == 0 else None, src=0, group=self.cpu_group)
            local_slots: list[tito_dataset.ChainItem | None] = local_slots_box[0]
        else:
            assert rank_slots is not None
            local_slots = rank_slots[0]
        prep_scatter_s = time.monotonic() - t_sc0
        prep_total_s = time.monotonic() - t_step0

        pack_tag = f"pack={lpt_stats.get('pack_max_tokens')}" if lpt_stats.get("sequence_packing") else "pack=off"
        heavy_tag = (
            f" heavy={lpt_stats.get('n_heavy_bins', 0)}"
            f"(max/slot={lpt_stats.get('max_heavy_in_any_slot', 0)},cap={lpt_stats.get('max_heavy_offload_ranks_per_slot', 0)})"
            if lpt_stats.get("n_heavy_bins", 0) > 0
            else ""
        )
        self._log(
            f"Step {step_num} prep={prep_total_s:.2f}s (load={prep_load_s:.2f}s vis={prep_vis_check_s:.2f}s "
            f"img_sync={prep_img_sync_s:.2f}s sched={prep_schedule_s:.2f}s scatter={prep_scatter_s:.2f}s) | "
            f"LPT ({pack_tag} off_thresh={eff_offload_seq_thresh} mid={eff_offload_mid_seq_thresh}/s{eff_offload_mid_stride} stride={eff_offload_layer_stride}): "
            f"active={lpt_stats['n_active_chains']}/{lpt_stats['n_chains_in']} "
            f"(skipped_inactive={lpt_stats['n_skipped_inactive_chains']}) bins={lpt_stats.get('n_bins', lpt_stats['n_active_chains'])} "
            f"slots={n_slots} dummies={lpt_stats['n_dummy_slots']}{heavy_tag} rank_seq_tokens={lpt_stats['rank_seq_tokens']} "
            f"rank_max_seq={lpt_stats['rank_max_seq_len']} cost_imb={lpt_stats['rank_cost_imbalance']} "
            f"loss_mode={loss_mode} sc={effective_sc}({sc_reason})"
        )

        # Scheduled LR combined with EntropyGuard multiplier + optional resume soft warmup + live lr_scale override
        step_lr = self.entropy_guard.effective_lr(
            step=self.global_step,
            base_lr=float(self.args.lr),
            mode=str(self.args.lr_schedule),
            schedule_lr_min=float(self.args.lr_min),
            decay_steps=int(self.args.lr_decay_steps),
            warmup_steps=int(self.args.lr_warmup_steps),
        )
        resume_mult = compute_resume_lr_multiplier(
            global_step=self.global_step,
            resume_base_step=self._resume_base_step,
            resume_warmup_steps=int(getattr(self.args, "resume_warmup_steps", 0) or 0),
            resumed_optimizer=self._resumed_optimizer,
        )
        live_lr_scale = float(req["lr_scale"]) if req.get("lr_scale") is not None else 1.0
        step_lr = float(step_lr) * resume_mult * live_lr_scale
        for pg in self.optimizer.param_groups:
            pg["lr"] = step_lr * float(pg.get("lr_mult", 1.0))

        # P0-A: Execute fwd+bwd with proactive pre-slot CPU Gloo offload consensus (zero AB-BA deadlock risk!)
        fb_metrics = self._run_fwd_bwd_slots(
            local_slots,
            loss_mode=loss_mode,
            effective_sc=effective_sc,
            icepop_low=icepop_low,
            icepop_high=icepop_high,
            kl_ref_coef=kl_ref_coef,
            offload_seq_thresh=eff_offload_seq_thresh,
            offload_mid_seq_thresh=eff_offload_mid_seq_thresh,
            offload_mid_stride=eff_offload_mid_stride,
            offload_layer_stride=eff_offload_layer_stride,
            offload_full_seq_thresh=eff_offload_full_seq_thresh,
            ckpt_skip_every=eff_ckpt_skip_every,
            ckpt_skip_max_seq=eff_ckpt_skip_max_seq,
        )
        total_active_seq_tokens = int(sum(lpt_stats["rank_seq_tokens"]))
        fwd_bwd_s = float(fb_metrics["fwd_bwd_s"])
        ref_fwd_s = float(fb_metrics.get("ref_fwd_s", 0.0))
        loss_sum = float(fb_metrics["loss_sum"])
        n_tok_local = int(fb_metrics["n_tok_local"])
        ent_sum = float(fb_metrics["ent_sum"])
        kl_sum = float(fb_metrics["kl_sum"])
        kl_ref_sum = float(fb_metrics.get("kl_ref_sum", 0.0))
        abs_diff_sum = float(fb_metrics["abs_diff_sum"])
        ratio_sum = float(fb_metrics["ratio_sum"])
        ratio_max = float(fb_metrics["ratio_max"])
        n_clipped = int(fb_metrics["n_clipped"])
        sc_active = int(fb_metrics["sc_active"])
        offload_slots = int(fb_metrics["offload_slots"])
        offload_reasons = list(fb_metrics.get("offload_reasons") or [])

        # Optimizer step with gradient clipping & cross-rank grad_finite consensus
        t_opt0 = time.monotonic()
        # Read-only per-group grad-norm & LR telemetry (visual vs main; zero DTensor collectives, single GPU sync)
        vis_gn_sq_t = torch.zeros((), dtype=torch.float64, device=self.device)
        main_gn_sq_t = torch.zeros((), dtype=torch.float64, device=self.device)
        visual_lr_cur = 0.0
        main_lr_cur = step_lr
        for pg in self.optimizer.param_groups:
            pg_name = str(pg.get("name") or "main")
            if pg_name == "visual" or pg_name == "visual_upper":
                visual_lr_cur = float(pg.get("lr", 0.0))
            elif pg_name == "main":
                main_lr_cur = float(pg.get("lr", step_lr))
            target_t = vis_gn_sq_t if pg_name.startswith("visual") else main_gn_sq_t
            for p in pg["params"]:
                if p.grad is None:
                    continue
                gl = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                if gl.numel() > 0:
                    target_t.add_(gl.detach().float().pow(2).sum(dtype=torch.float64))
        gn_grp_vec = torch.stack([vis_gn_sq_t, main_gn_sq_t])
        if dist.is_initialized():
            dist.all_reduce(gn_grp_vec, op=dist.ReduceOp.SUM)
        visual_grad_norm = math.sqrt(max(0.0, float(gn_grp_vec[0].item())))
        main_grad_norm = math.sqrt(max(0.0, float(gn_grp_vec[1].item())))

        grad_norm_t = torch.nn.utils.clip_grad_norm_(self.trainable_params, float(self.args.max_grad_norm))
        grad_norm = float(grad_norm_t.full_tensor().item() if hasattr(grad_norm_t, "full_tensor") else grad_norm_t.item())
        local_grad_finite = bool(math.isfinite(grad_norm))
        if dist.is_initialized():
            fin_flags = [False] * self.world_size
            dist.all_gather_object(fin_flags, local_grad_finite, group=self.cpu_group)
            grad_finite = all(fin_flags)
        else:
            grad_finite = local_grad_finite

        if grad_finite:
            self.optimizer.step()
            self.global_step += 1
        else:
            self._log(
                f"WARNING: non-finite grad_norm={grad_norm} at step {step_num}; "
                "skipping optimizer.step(), weight export, and SGLang hot-sync (global_step unchanged)"
            )
        self.optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        opt_s = time.monotonic() - t_opt0

        # Reduce scalar telemetry across all ranks
        stats_vec = torch.tensor(
            [loss_sum, float(n_tok_local), ent_sum, kl_sum, kl_ref_sum, abs_diff_sum, ratio_sum, float(n_clipped), float(sc_active)],
            dtype=torch.float64,
            device=self.device,
        )
        max_vec = torch.tensor([ratio_max], dtype=torch.float64, device=self.device)
        if dist.is_initialized():
            dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)
            dist.all_reduce(max_vec, op=dist.ReduceOp.MAX)

        g_loss, g_ntok, g_ent, g_kl, g_kl_ref, g_abs_diff, g_ratio_sum, g_clipped, g_sc_act = stats_vec.tolist()
        g_ntok_i = max(1, int(round(g_ntok))) if math.isfinite(g_ntok) else 1
        mean_entropy = g_ent / g_ntok_i
        mean_kl = g_kl / g_ntok_i
        mean_kl_ref = g_kl_ref / g_ntok_i
        mean_abs_lp_diff = g_abs_diff / g_ntok_i
        mean_is_ratio = g_ratio_sum / g_ntok_i
        clipped_frac = g_clipped / g_ntok_i

        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 3)
            if self.device.type == "cuda"
            else 0.0
        )
        peak_reserved_gb = round(torch.cuda.max_memory_reserved(self.device) / (1024**3), 3)
        gathered_vram: list[float] = [0.0] * self.world_size
        gathered_reserved: list[float] = [0.0] * self.world_size
        gathered_offload: list[int] = [0] * self.world_size
        if dist.is_initialized():
            dist.all_gather_object(gathered_vram, peak_vram_gb, group=self.cpu_group)
            dist.all_gather_object(gathered_reserved, peak_reserved_gb, group=self.cpu_group)
            dist.all_gather_object(gathered_offload, offload_slots, group=self.cpu_group)
        else:
            gathered_vram = [peak_vram_gb]
            gathered_reserved = [peak_reserved_gb]
            gathered_offload = [offload_slots]

        # When not grad_finite, skip BOTH weight export AND SGLang hot-sync, do NOT bump global_step,
        # and return ok=True, skipped=True, skip_reason="non_finite_grad", grad_finite=False!
        if not grad_finite:
            total_wall_s = round(time.monotonic() - t_step0, 3)
            return {
                "ok": True,
                "skipped": True,
                "skip_reason": "non_finite_grad",
                "reason": "non_finite_grad",
                "lora_adapter_dir": None,
                "cmd": "step",
                "step": step_num,
                "global_step": self.global_step,
                "world_size": self.world_size,
                "n_slots": n_slots,
                "n_chains": n_chains_total,
                "n_active_chains": lpt_stats["n_active_chains"],
                "total_active_seq_tokens": total_active_seq_tokens,
                "n_asst_tokens": int(round(g_ntok)) if math.isfinite(g_ntok) else 0,
                "loss": _safe_round(g_loss, 6),
                "grad_norm": None,
                "grad_finite": False,
                "lr": step_lr,
                "loss_mode": loss_mode,
                "score_centering_requested": requested_sc,
                "score_centering_effective": effective_sc,
                "score_centering_fallback": sc_fallback,
                "gspo_mixed_version_chains": gspo_mixed,
                "entropy": _safe_round(mean_entropy, 6),
                "kl_approx": _safe_round(mean_kl, 6),
                "kl_ref": _safe_round(mean_kl_ref, 6),
                "kl_ref_coef": float(kl_ref_coef),
                "ref_fwd_s": round(ref_fwd_s, 3),
                "mean_abs_lp_diff": _safe_round(mean_abs_lp_diff, 6),
                "is_ratio_mean": _safe_round(mean_is_ratio, 6),
                "is_ratio_max": _safe_round(float(max_vec.item()), 6),
                "clipped_frac": _safe_round(clipped_frac, 6),
                "sc_active_tokens": int(round(g_sc_act)) if math.isfinite(g_sc_act) else 0,
                "offload_slots_local": offload_slots,
                "fwd_bwd_s": round(fwd_bwd_s, 3),
                "tok_per_s_active": round(total_active_seq_tokens / max(1e-6, fwd_bwd_s), 1),
                "opt_step_s": round(opt_s, 3),
                "export": None,
                "sync": None,
                "entropy_guard": {"skipped": True, "reason": "non_finite_grad"},
                "lpt_schedule": lpt_stats,
                "peak_vram_gb_per_rank": gathered_vram,
                "peak_vram_gb_max": max(gathered_vram) if gathered_vram else 0.0,
                "peak_vram_reserved_gb_per_rank": gathered_reserved,
                "peak_vram_reserved_gb_max": max(gathered_reserved) if gathered_reserved else 0.0,
                "wall_s": total_wall_s,
                "dataset_stats": ds_stats,
            }

        # Update EntropyGuard (finite grad & finite entropy only; keyed by true optimizer global_step)
        if math.isfinite(mean_entropy):
            eg_res = self.entropy_guard.observe(step=self.global_step, entropy=mean_entropy, current_lr=step_lr)
        else:
            eg_res = {"skipped": True, "reason": "non_finite_entropy"}

        # Immunity to skipped-step dispatch numbering: tag exported weights & SGLang sync with
        # `self.global_step` (or explicit `req["policy_version"]`), NEVER the raw dispatch `step_num`!
        export_ver = (
            int(req["policy_version"])
            if req.get("policy_version") is not None
            else int(self.global_step)
        )

        # Fail on every rank BEFORE exporting if the weight sync below cannot authenticate
        sglang_backends = req.get("sglang_backends")
        if sglang_backends is None and self.args.sglang_backends:
            sglang_backends = [b.strip() for b in self.args.sglang_backends.split(",") if b.strip()]
        if sglang_backends and not self.args.skip_sync:
            self._require_admin_key()

        # Export updated weights to the sync dir (streaming BF16/block-FP8 full-param)
        full_ckpt_root = req.get("full_ckpt_dir") if "full_ckpt_dir" in req else getattr(self.args, "full_ckpt_dir", "")
        export_info = self.export_weights(
            export_ver,
            self.args.sync_dir,
            full_ckpt_root=full_ckpt_root or None,
        )

        # Optional hot-sync to SGLang backends + proxy policy version bump (Rank 0 only!)
        proxy_url = req.get("proxy_url") if "proxy_url" in req else self.args.proxy_url
        sync_mode = str(req.get("sync_mode") or getattr(self.args, "sync_mode", "retract"))
        fp8_session = bool(
            req.get("fp8_weight_update_session")
            if "fp8_weight_update_session" in req
            else getattr(self.args, "fp8_weight_update_session", False)
        )

        sync_info: dict[str, Any] | None = None
        if sglang_backends and not self.args.skip_sync:
            if self.rank == 0:
                sync_info = sync_weights_client.sync_weights_to_sglang(
                    backends=sglang_backends,
                    model_path=export_info["export_dir"],
                    weight_version=f"step_{export_ver}",
                    policy_version=export_ver,
                    admin_api_key=self._require_admin_key(),
                    proxy_url=proxy_url or None,
                    flush_cache=True,
                    sync_mode=sync_mode,
                    fp8_weight_update_session=fp8_session,
                    timeout_s=300.0,
                )
            sync_box = [sync_info]
            if dist.is_initialized():
                dist.broadcast_object_list(sync_box, src=0, group=self.cpu_group)
            sync_info = sync_box[0]

        # Train-node GC (ssh transport only: the trainer holds private copies of the inputs): prune consumed
        # .tito.jsonl from steps <= N-2 on Rank 0 AND age-prune `<trace_dir>/images/*.png` (>90m) on every train
        # node's local_rank 0 so multi-day runs never hit ENOSPC or unbounded `_synced_worker_images` memory growth.
        if self.remote_sync_hosts:
            if self.rank == 0:
                hist = getattr(self, "_remote_step_tito_hist", None)
                if hist is None:
                    hist = []
                    self._remote_step_tito_hist = hist
                cur_tito_paths: list[Path] = []
                for ep in episodes:
                    tp_s = str(ep.get("tito_path") or "").strip()
                    if tp_s:
                        cur_tito_paths.append(Path(tp_s))
                    elif ep.get("ep_id"):
                        cur_tito_paths.append(Path(trace_dir) / f"{ep['ep_id']}.tito.jsonl")
                hist.append(cur_tito_paths)
                while len(hist) > 2:
                    old_paths = hist.pop(0)
                    for op in old_paths:
                        with contextlib.suppress(OSError):
                            if op.is_file():
                                op.unlink()
            if self.local_rank == 0:
                n_img_pruned = self._prune_train_node_cas_images(trace_dir, max_age_s=5400.0)
                if n_img_pruned > 0 and self.rank == 0:
                    self._log(
                        f"Pruned {n_img_pruned} aged CAS PNG(s) (>90m) from {Path(trace_dir) / 'images'} "
                        f"(tracked_worker_imgs={len(self._synced_worker_images)})"
                    )
        total_wall_s = round(time.monotonic() - t_step0, 3)
        return {
            "ok": bool(sync_info is None or sync_info.get("ok", False)),
            "skipped": False,
            "skip_reason": None,
            "cmd": "step",
            "step": step_num,
            "global_step": self.global_step,
            "policy_version": export_ver,
            "train_scope": self.train_scope,
            "optimizer_mode": self.optimizer_mode,
            "lora_adapter_dir": export_info.get("lora_adapter_dir"),
            "world_size": self.world_size,
            "n_slots": n_slots,
            "n_chains": n_chains_total,
            "n_active_chains": lpt_stats["n_active_chains"],
            "total_active_seq_tokens": total_active_seq_tokens,
            "n_asst_tokens": int(round(g_ntok)),
            "loss": _safe_round(g_loss, 6),
            "grad_norm": _safe_round(grad_norm, 6),
            "visual_grad_norm": _safe_round(visual_grad_norm, 6),
            "main_grad_norm": _safe_round(main_grad_norm, 6),
            "grad_finite": True,
            "lr": step_lr,
            "visual_lr": visual_lr_cur,
            "main_lr": main_lr_cur,
            "loss_mode": loss_mode,
            "agg": agg,
            "adv_center": adv_center,
            "agg_norm_tokens": agg_norm_tokens,
            "icepop_low": icepop_low,
            "icepop_high": icepop_high,
            "mask_timeout_losers": mask_timeout_losers,
            "score_centering_requested": requested_sc,
            "score_centering_effective": effective_sc,
            "score_centering_fallback": sc_fallback,
            "gspo_mixed_version_chains": gspo_mixed,
            "entropy": _safe_round(mean_entropy, 6),
            "kl_approx": _safe_round(mean_kl, 6),
            "kl_ref": _safe_round(mean_kl_ref, 6),
            "kl_ref_coef": float(kl_ref_coef),
            "ref_fwd_s": round(ref_fwd_s, 3),
            "mean_abs_lp_diff": _safe_round(mean_abs_lp_diff, 6),
            "is_ratio_mean": _safe_round(mean_is_ratio, 6),
            "is_ratio_max": _safe_round(float(max_vec.item()), 6),
            "clipped_frac": _safe_round(clipped_frac, 6),
            "sc_active_tokens": int(round(g_sc_act)),
            "offload_seq_thresh": eff_offload_seq_thresh,
            "offload_mid_seq_thresh": eff_offload_mid_seq_thresh,
            "offload_mid_stride": eff_offload_mid_stride,
            "offload_layer_stride": eff_offload_layer_stride,
            "offload_full_seq_thresh": eff_offload_full_seq_thresh,
            "ckpt_skip_every": eff_ckpt_skip_every,
            "ckpt_skip_max_seq": eff_ckpt_skip_max_seq,
            "offload_slots_local": offload_slots,
            "offload_slots_per_rank": gathered_offload,
            "offload_slots_total": int(sum(gathered_offload)),
            "offload_reasons": offload_reasons,
            "prep_load_s": round(prep_load_s, 3),
            "prep_vis_check_s": round(prep_vis_check_s, 3),
            "prep_img_sync_s": round(prep_img_sync_s, 3),
            "prep_schedule_s": round(prep_schedule_s, 3),
            "prep_scatter_s": round(prep_scatter_s, 3),
            "prep_total_s": round(prep_total_s, 3),
            "fwd_bwd_s": round(fwd_bwd_s, 3),
            "tok_per_s_active": round(total_active_seq_tokens / max(1e-6, fwd_bwd_s), 1),
            "opt_step_s": round(opt_s, 3),
            "export": export_info,
            "sync": sync_info,
            "entropy_guard": eg_res,
            "rupo_variant": rupo_variant,
            "lpt_schedule": lpt_stats,
            "peak_vram_gb_per_rank": gathered_vram,
            "peak_vram_gb_max": max(gathered_vram) if gathered_vram else 0.0,
            "peak_vram_reserved_gb_per_rank": gathered_reserved,
            "peak_vram_reserved_gb_max": max(gathered_reserved) if gathered_reserved else 0.0,
            "wall_s": total_wall_s,
            "dataset_stats": ds_stats,
        }

    # ------------------------------------------------------------------
    # Mode 3: Resident Handshake Loop
    # ------------------------------------------------------------------

    def run_resident(self) -> int:
        if not str(self.args.handshake_dir or "").strip():
            raise ValueError("--handshake-dir is required for --mode resident")
        handshake_dir = Path(self.args.handshake_dir)
        handshake_dir.mkdir(parents=True, exist_ok=True)
        heartbeat_s = max(1.0, float(getattr(self.args, "resident_heartbeat_s", 30.0)))
        my_host = socket.gethostname()
        my_pid = int(os.getpid())
        rank_host_pids: list[tuple[str, int]] = [(my_host, my_pid)] * self.world_size
        if dist.is_initialized():
            dist.all_gather_object(rank_host_pids, (my_host, my_pid), group=self.cpu_group)
        rank_pids: list[int] = [int(pid) for _h, pid in rank_host_pids]
        rank0_host = rank_host_pids[0][0] if rank_host_pids else my_host
        local_rank_pids: list[int] = [int(pid) for h, pid in rank_host_pids if h == rank0_host] or [my_pid]
        startup_sync_info: dict[str, Any] | None = None
        if self._resumed_from_weights:
            # Push resumed weights to ALL SGLang backends + Proxy BEFORE writing actor_ready.json
            # so M0 parity and Step N+1 rollouts execute on exact resumed weights (fail-closed!).
            sglang_backends = [b.strip() for b in str(self.args.sglang_backends or "").split(",") if b.strip()]
            if sglang_backends and not self.args.skip_sync and not bool(getattr(self.args, "skip_startup_sync", False)):
                self._require_admin_key()
                self._log(
                    f"Startup resume sync (scope={self.train_scope}): exporting weights at step={self.global_step} "
                    f"and syncing {len(sglang_backends)} SGLang backend(s)..."
                )
                exp_res = self.export_weights(
                    self.global_step,
                    self.args.sync_dir,
                    full_ckpt_root=None,
                )
                if self.rank == 0:
                    startup_sync_info = sync_weights_client.sync_weights_to_sglang(
                        backends=sglang_backends,
                        model_path=exp_res["export_dir"],
                        weight_version=f"step_{self.global_step}",
                        policy_version=int(self.global_step),
                        admin_api_key=self._require_admin_key(),
                        proxy_url=self.args.proxy_url or None,
                        flush_cache=True,
                        sync_mode=str(getattr(self.args, "sync_mode", "retract")),
                        fp8_weight_update_session=bool(getattr(self.args, "fp8_weight_update_session", False)),
                        timeout_s=300.0,
                    )
                sbox = [startup_sync_info]
                if dist.is_initialized():
                    dist.broadcast_object_list(sbox, src=0, group=self.cpu_group)
                startup_sync_info = sbox[0]
                if not isinstance(startup_sync_info, dict) or not startup_sync_info.get("ok"):
                    raise RuntimeError(f"Startup resume SGLang sync FAILED (fail-closed): {startup_sync_info}")
                self._log(
                    f"Startup resume sync OK: pv={self.global_step} "
                    f"backends={startup_sync_info.get('n_backends_ok')}/{startup_sync_info.get('n_backends')}"
                )

        if self.rank == 0:
            # Cross-host liveness signal for the orchestrator (used by the shared_fs transport)
            self._heartbeat = HeartbeatWriter(handshake_dir).start()
            _atomic_write_json(
                handshake_dir / "actor_ready.json",
                {
                    "ok": True,
                    "pid": int(os.getpid()),
                    "rank0_pid": int(os.getpid()),
                    "pids": local_rank_pids,
                    "local_pids": local_rank_pids,
                    "all_pids": rank_pids,
                    "world_size": self.world_size,
                    "load_wall_s": self.load_wall_s,
                    "stability": self.stability_info,
                    "train_scope": self.train_scope,
                    "optimizer_mode": self.optimizer_mode,
                    "n_full_param_tensors": len(self.full_param_export_specs),
                    "resident_heartbeat_s": heartbeat_s,
                    "critic_active": False,
                    "host": socket.gethostname(),
                    "transport": self.transport_kind,
                    "resumed_from": self._resumed_from_weights or None,
                    "resumed_global_step": int(self.global_step),
                    "resumed_optimizer": bool(self._resumed_optimizer),
                    "startup_sync_ok": (bool(startup_sync_info.get("ok")) if isinstance(startup_sync_info, dict) else None),
                    "ts": round(time.time(), 2),
                },
            )
            self._log(
                f"Resident loop polling {handshake_dir} for step_*_batch.json "
                f"(CPU Gloo PG, heartbeat={heartbeat_s:.1f}s) ..."
            )

        batch_re = re.compile(r"^step_(\d+)_batch\.json$")
        while True:
            task_payload: dict[str, Any] | None = None
            done_path_str = ""

            if self.rank == 0:
                t_wait0 = time.monotonic()
                while task_payload is None:
                    cands: list[tuple[int, Path]] = []
                    for p in handshake_dir.glob("step_*_batch.json"):
                        m = batch_re.match(p.name)
                        if not m:
                            continue
                        step_id = int(m.group(1))
                        done_p = handshake_dir / f"step_{m.group(1)}_done.json"
                        if done_p.is_file():
                            continue
                        cands.append((step_id, p))
                    if cands:
                        cands.sort(key=lambda kv: kv[0])
                        step_id, batch_p = cands[0]
                        m = batch_re.match(batch_p.name)
                        assert m is not None
                        done_p = handshake_dir / f"step_{m.group(1)}_done.json"
                        try:
                            task_payload = json.loads(batch_p.read_text(encoding="utf-8"))
                            done_path_str = str(done_p)
                            break
                        except Exception as exc:
                            self._log(f"Waiting for complete JSON in {batch_p}: {exc}")
                    elapsed = time.monotonic() - t_wait0
                    if elapsed >= heartbeat_s:
                        # Periodic 30s CPU-Gloo heartbeat keeps control-plane PG responsive without
                        # touching NCCL or waking GPUs 1..W-1 (0% GPU util, zero 600s NCCL watchdog risk!)
                        task_payload = {"cmd": "__heartbeat__", "ts": round(time.time(), 2)}
                        done_path_str = ""
                        break
                    time.sleep(min(float(self.args.poll_interval_s), max(0.05, heartbeat_s - elapsed)))

            box = [task_payload, done_path_str]
            if dist.is_initialized():
                # Use CPU Gloo process group so GPUs 1..W-1 stay 0% idle while Rank 0 polls!
                dist.broadcast_object_list(box, src=0, group=self.cpu_group)
            task_payload, done_path_str = box[0], box[1]
            assert isinstance(task_payload, dict)

            cmd = str(task_payload.get("cmd") or "step").strip().lower()
            if cmd == "__heartbeat__":
                continue

            self._log(f"Received cmd={cmd} step={task_payload.get('step')} -> {done_path_str}")
            if cmd == "shutdown":
                self.close()
                if self.rank == 0:
                    _atomic_write_json(Path(done_path_str), {"ok": True, "cmd": "shutdown"})
                break

            try:
                if cmd == "parity":
                    res = self.run_parity(task_payload)
                elif cmd == "step":
                    res = self.run_step(task_payload)
                else:
                    res = {"ok": False, "error": f"Unknown cmd: {cmd!r}"}
            except _AllRankSyncedError as exc:
                import traceback

                res = {
                    "ok": False,
                    "cmd": cmd,
                    "step": task_payload.get("step"),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-1500:],
                }
                self._log(f"Synced error executing cmd={cmd}: {res['error']}")
            except Exception as exc:
                import traceback

                tb_str = traceback.format_exc()
                # ALWAYS log on ALL ranks (never mute ranks 1..W-1!) so single-rank failures are visible immediately.
                print(
                    f"[FSDP2-ACTOR r{self.rank}] FATAL ERROR executing cmd={cmd} step={task_payload.get('step')}: "
                    f"{type(exc).__name__}: {exc}\n{tb_str}",
                    file=sys.stderr,
                    flush=True,
                )
                res = {
                    "ok": False,
                    "cmd": cmd,
                    "step": task_payload.get("step"),
                    "error": f"rank{self.rank} {type(exc).__name__}: {exc}",
                    "traceback": tb_str[-1500:],
                }
                if self.rank == 0:
                    _atomic_write_json(Path(done_path_str), res)
                if dist.is_initialized() and self.world_size > 1:
                    # NEVER march a failed rank into cpu_group barrier while sibling ranks are inside NCCL collectives!
                    # Fail-fast so torchrun exits in ~2s with full traceback instead of a silent 20-minute NCCL watchdog hang.
                    raise

            if self.rank == 0:
                _atomic_write_json(Path(done_path_str), res)
            if dist.is_initialized():
                dist.barrier(group=self.cpu_group)

        return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Simple-RUA FSDP2 RUPO trainer (Qwen4-35B-A3B, full-parameter MoE)")
    ap.add_argument("--mode", choices=["parity", "step", "resident"], required=True)
    ap.add_argument("--model-path", default="", help="BF16 Hugging Face checkpoint of the policy (required)")
    ap.add_argument("--trace-dir", default="", help="Fallback TITO trace dir when a request carries none")
    ap.add_argument("--batch-json", default="", help="Input JSON manifest for --mode parity or --mode step")
    ap.add_argument("--out-json", default="", help="Output JSON report path for --mode parity/step")
    ap.add_argument("--handshake-dir", default="", help="Orchestrator <-> trainer request/done files (required for resident)")
    ap.add_argument("--poll-interval-s", type=float, default=1.0)
    ap.add_argument("--resident-heartbeat-s", type=float, default=30.0)
    ap.add_argument(
        "--sync-dir",
        default="",
        help="Export dir for updated weights (step_NNNNNN/), read by every SGLang server; a tmpfs path is fastest",
    )
    ap.add_argument("--keep-sync-dirs", type=int, default=2)
    ap.add_argument("--keep-full-ckpts", type=int, default=3, help="Full-param checkpoints kept in --full-ckpt-dir")
    ap.add_argument(
        "--resume-step",
        type=int,
        default=0,
        help="Starting global_step when resuming from --resume-weights-dir without trainer_state.json (default: 0)",
    )
    ap.add_argument(
        "--resume-warmup-steps",
        type=int,
        default=0,
        help="Soft LR ramp-in steps when resuming without optimizer_state.pt (ignored if optimizer_state.pt is loaded)",
    )
    ap.add_argument("--sglang-backends", default="")
    ap.add_argument(
        "--transport",
        choices=list(rl_transport.TRANSPORT_KINDS),
        default="shared_fs",
        help="shared_fs: all nodes mount the run dirs at the same path; ssh: push exports/images over ssh",
    )
    ap.add_argument(
        "--remote-sync-hosts",
        default="",
        help="(--transport ssh) comma-separated rollout hosts that receive each exported sync dir before SGLang hot-sync",
    )
    ap.add_argument(
        "--train-worker-hosts",
        default="",
        help="(--transport ssh) comma-separated other trainer nodes that receive referenced CAS image PNGs before LPT scatter",
    )
    ap.add_argument("--proxy-url", default="http://127.0.0.1:18970")
    ap.add_argument(
        "--admin-api-key",
        default=os.environ.get("SIMPLE_RUA_SGLANG_ADMIN_KEY", ""),
        help="Admin key of the SGLang servers (default: $SIMPLE_RUA_SGLANG_ADMIN_KEY; required for weight sync)",
    )
    ap.add_argument("--sync-mode", choices=["retract", "drain"], default="retract")
    ap.add_argument("--fp8-weight-update-session", action="store_true")
    ap.add_argument("--skip-sync", action="store_true")
    ap.add_argument(
        "--skip-startup-sync",
        action="store_true",
        help="Skip startup weight export+SGLang sync when resuming from weights already live on all SGLang backends",
    )
    ap.add_argument(
        "--no-multinode-remote-push",
        action="store_true",
        help="(--transport ssh) disable multi-node split push (Rank 0 alone pushes exported shards to all rollout hosts)",
    )
    ap.add_argument(
        "--load-workers",
        type=int,
        default=12,
        help="Rank-0 spawn ProcessPoolExecutor workers for multi-core trace JSONL loading (<=1 uses ThreadPool; default 12)",
    )
    ap.add_argument(
        "--no-compact-arrays",
        action="store_true",
        help="Disable NumPy compact array storage on ChainItem before scatter_object_list",
    )

    # Full-Param MoE Scope & Optimizer
    ap.add_argument(
        "--train-scope",
        choices=list(VALID_TRAIN_SCOPES),
        default="full_moe",
        help="Parameter training scope: full_moe (~34.9B, release), non_expert_bf16 (~1.9B), bf16_plus_ends8 (~8.5B)",
    )
    ap.add_argument(
        "--optimizer-mode",
        choices=["adamw_fp32", "adamw_cpu_fp32"],
        default="adamw_fp32",
        help="Optimizer backend: adamw_fp32 (GPU FP32, small scopes) or adamw_cpu_fp32 (GPU BF16 params + CPU FP32 sharded master/m/v, release for 35B full_moe)",
    )
    ap.add_argument("--adam-beta2", type=float, default=0.95, help="AdamW beta2 (release: 0.98)")
    ap.add_argument("--cpu-opt-threads", type=int, default=12, help="Per-rank CPU threads during CPUOffloadAdamW.step() (default: 12)")
    ap.add_argument("--router-lr-mult", type=float, default=0.3, help="LR multiplier for mlp.gate router when unfrozen (default: 0.3)")
    ap.add_argument("--visual-lr-mult", type=float, default=0.5, help="LR multiplier for model.visual ViT+Merger when unfrozen (default: 0.5)")
    ap.add_argument("--visual-patch-lr-mult", type=float, default=-1.0, help="Optional surgical LR mult for model.visual.patch_embed/pos_embed (<0 inherits --visual-lr-mult)")
    ap.add_argument("--visual-early-lr-mult", type=float, default=-1.0, help="Optional surgical LR mult for model.visual.blocks.0..12 (<0 inherits --visual-lr-mult)")
    ap.add_argument("--visual-upper-lr-mult", type=float, default=-1.0, help="Optional surgical LR mult for model.visual.blocks.13..26 + merger (<0 inherits --visual-lr-mult)")
    ap.add_argument("--freeze-router", action="store_true", help="Explicitly freeze mlp.gate router in full-param modes")
    ap.add_argument("--unfreeze-router", action="store_true", help="Explicitly unfreeze mlp.gate router even in full_moe mode")
    ap.add_argument("--freeze-visual", action="store_true", help="Freeze model.visual encoder in full-param modes")
    ap.add_argument("--unfreeze-hyper-connection", action="store_true", help="Unfreeze hyper_connection weights (default frozen to keep Tier-2A Triton HC active)")
    ap.add_argument("--full-ckpt-dir", default="", help="Optional local dir to save periodic full-param safetensors checkpoints")
    ap.add_argument("--save-ckpt-every", type=int, default=10, help="Save full-param checkpoint every N steps when --full-ckpt-dir is set (default: 10)")
    ap.add_argument("--resume-weights-dir", default="", help="Optional dir of safetensors (BF16 and/or block-FP8) to load into base_model before FSDP2 sharding")
    ap.add_argument("--no-export-mid32-fp8", action="store_true", help="Export mid-32 experts as BF16 instead of online [128,128] block-FP8 (for BF16 SGLang targets)")
    ap.add_argument(
        "--ple-shared-cache-dir",
        default=os.environ.get("SIMPLE_RUA_PLE_CACHE_DIR", ""),
        help="tmpfs folder for a read-only shared mmap of the frozen 41 GiB CPU PLE table across local ranks "
        "(default: $SIMPLE_RUA_PLE_CACHE_DIR; empty = off, each rank keeps its own copy)",
    )
    ap.add_argument("--remote-push-streams", type=int, default=4, help="(--transport ssh) parallel ssh streams per rollout host for weight pushes (default: 4)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--lr-schedule", choices=["constant", "linear", "cosine"], default="constant")
    ap.add_argument("--lr-warmup-steps", type=int, default=0)
    ap.add_argument("--lr-decay-steps", type=int, default=0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)

    # RL Loss & Algorithm options
    ap.add_argument("--loss-mode", choices=["icepop", "gspo"], default="icepop")
    ap.add_argument("--score-centering", choices=["off", "icepop", "no_is"], default="icepop")
    ap.add_argument("--allow-gspo-mixed-versions", action="store_true")
    ap.add_argument("--icepop-low", type=float, default=0.5)
    ap.add_argument("--icepop-high", type=float, default=5.0)
    ap.add_argument("--gspo-clip-low", type=float, default=0.8)
    ap.add_argument("--gspo-clip-high", type=float, default=1.2)
    ap.add_argument(
        "--agg",
        choices=["off", "seq_mean_token_mean", "seq_mean_token_sum", "group_balanced_token_sum"],
        default="group_balanced_token_sum",
    )
    ap.add_argument("--agg-norm-tokens", type=float, default=16384.0)
    ap.add_argument("--adv-center", choices=["off", "group", "group_loo", "batch"], default="group_loo")
    ap.add_argument("--drop-zero-var-groups", action="store_true")
    ap.add_argument("--no-require-both-signed-trainable", action="store_true")
    ap.add_argument("--allow-nonunit-sampling", action="store_true")
    ap.add_argument("--no-loss-mask-overbudget", action="store_true")
    ap.add_argument(
        "--mask-timeout-losers",
        action="store_true",
        help="Mask wall-clock timeout losers (default False: keep clean timeout turns trainable, mask only context_budget/budget_exhausted and length-truncated turns)",
    )
    ap.add_argument("--no-loss-mask-truncated-turns", action="store_true")
    ap.add_argument("--disable-disturbance", action="store_true")
    ap.add_argument("--eff-penalty-coef", type=float, default=0.0)
    ap.add_argument("--eff-turn-min-tokens", type=int, default=10240)
    ap.add_argument("--eff-t2-turn-min-tokens", type=int, default=0)
    ap.add_argument("--kl-ref-coef", type=float, default=0.0, help="Must stay 0 (KL-to-reference pass not shipped)")
    ap.add_argument("--concise-win-bonus", type=float, default=0.0)
    ap.add_argument("--failure-len-weight-cap-ratio", type=float, default=0.0)
    ap.add_argument("--strict-zero-center-tokens", action="store_true")
    ap.add_argument("--explore-dv-protect-frac", type=float, default=0.0)
    ap.add_argument("--explore-dv-threshold", type=float, default=0.02)
    ap.add_argument("--repeat-turn-penalty", type=float, default=0.0)
    ap.add_argument("--action-token-weight", type=float, default=1.0)
    ap.add_argument("--think-token-weight", type=float, default=1.0)
    ap.add_argument("--think-end-token-id", type=int, default=tito_dataset.DEFAULT_THINK_END_TOKEN_ID)
    ap.add_argument("--graded-reward", action="store_true")
    ap.add_argument("--partial-native-reward", type=float, default=0.60)
    ap.add_argument("--partial-subgoal-scale", type=float, default=0.35)
    ap.add_argument("--partial-held-reward", type=float, default=0.10)
    ap.add_argument("--finish-fp-penalty", type=float, default=-0.10)
    ap.add_argument("--no-held-reward-on-turn-limit", action="store_true")
    ap.add_argument("--zero-win-len-cap-tokens", type=int, default=0)
    ap.add_argument("--finish-fp-turn-penalty", type=float, default=0.0)
    ap.add_argument("--empty-grasp-turn-penalty", type=float, default=0.0)
    ap.add_argument("--grasp-slip-turn-penalty", type=float, default=0.0)
    ap.add_argument("--wrong-grasp-turn-penalty", type=float, default=0.0)
    ap.add_argument("--first-grasp-clean-bonus", type=float, default=0.0)
    ap.add_argument("--short-circuit-turn-penalty", type=float, default=0.0)
    ap.add_argument("--causal-prev-turn-frac", type=float, default=0.0)
    ap.add_argument("--clean-grasp-win-bonus", type=float, default=0.0, help="v21 pure positive episode-level clean-grasp bonus on strict wins (0=OFF)")

    # Entropy guard
    ap.add_argument("--disable-entropy-guard", action="store_true")
    ap.add_argument("--entropy-abs-thresh", type=float, default=1.2)
    ap.add_argument("--entropy-rel-mult", type=float, default=2.0)
    ap.add_argument("--entropy-consecutive-steps", type=int, default=3)
    ap.add_argument("--entropy-lr-decay-factor", type=float, default=0.5)
    ap.add_argument("--progress-reward", action="store_true", help="Enable the verifiable physical progress reward + telescoping turn returns")
    ap.add_argument(
        "--rupo-variant",
        choices=["stage_ab", "stage_c"],
        default="stage_c",
        help="Reward/admission/turn-credit rule set: stage_ab = release stages A/B, stage_c = release stage C",
    )
    ap.add_argument("--progress-alpha-p", type=float, default=0.45)
    ap.add_argument("--progress-alpha-e", type=float, default=0.05)
    ap.add_argument("--progress-turn-budget", type=int, default=45)
    ap.add_argument("--progress-turn-lambda", type=float, default=0.30)
    ap.add_argument("--progress-turn-clip", type=float, default=2.0)
    ap.add_argument(
        "--entropy-baseline-override",
        type=float,
        default=0.0,
        help="Optional fixed baseline entropy for EntropyGuard when resuming mid-run (0 = auto from first 3 steps)",
    )

    # Memory / chunking / offloading / kernels
    ap.add_argument("--lm-head-chunk-size", type=int, default=2048)
    ap.add_argument("--max-seq-len", type=int, default=131072)
    ap.add_argument("--cpu-offload-activations", action="store_true")
    ap.add_argument("--offload-seq-thresh", type=int, default=72000)
    ap.add_argument("--offload-mid-seq-thresh", type=int, default=82000)
    ap.add_argument(
        "--offload-mid-stride",
        type=int,
        default=4,
        help="Lighter offload stride for seq_len in (offload_seq_thresh, offload_mid_seq_thresh) (default 4 = 10/40 layers)",
    )
    ap.add_argument("--offload-free-mem-gb", type=float, default=18.0)
    ap.add_argument(
        "--offload-layer-stride",
        type=int,
        default=2,
        help="Offload every N-th decoder layer checkpoint input using pageable CPU RAM (pin_memory=False; default 2 = 20/40 layers)",
    )
    ap.add_argument(
        "--offload-full-seq-thresh",
        type=int,
        default=90000,
        help="Auto-escalate to stride=1 (all 40 layers pageable CPU offload) above this sequence length",
    )
    ap.add_argument(
        "--ckpt-skip-every",
        type=int,
        default=0,
        help="Optional VRAM-safe selective checkpoint skip: bypass checkpointing every N-th decoder layer on short non-offloaded slots (0=disabled)",
    )
    ap.add_argument(
        "--ckpt-skip-max-seq",
        type=int,
        default=50000,
        help="Max local_seq_len eligible for --ckpt-skip-every (default 50000)",
    )
    ap.add_argument(
        "--max-heavy-offload-ranks-per-slot",
        type=int,
        default=1,
        help="Max ranks allowed to run >= --offload-full-seq-thresh in the same FSDP2 slot (default 1 bounds transient 128K host RSS to <=81 GiB; 0=unlimited)",
    )
    ap.add_argument(
        "--attn-implementation",
        choices=["sdpa", "qsa_sparse_triton"],
        default="sdpa",
        help="QSA text attention backend (`qsa_sparse_triton` uses O(T*K) Triton Sparse-QSA fwd+bwd, skipping 4D mask)",
    )
    ap.add_argument(
        "--fast-kernels",
        action="store_true",
        help="Enable Tier-1.5+Tier-2 fused Triton/compile kernels (actor/fast_kernels.py: QSA indexer, HyperConn, MoE, GDN)",
    )
    ap.add_argument(
        "--sequence-packing",
        action="store_true",
        help="Enable zero-leakage multimodal sequence packing (cu_seqlens + seq_idx + per-episode 3D M-RoPE)",
    )
    ap.add_argument(
        "--pack-max-tokens",
        type=int,
        default=58000,
        help="Max tokens per packed bin when --sequence-packing is enabled (longer episodes stay singletons)",
    )
    ap.add_argument("--experts-implementation", choices=["grouped_mm", "eager", "batched_mm"], default="grouped_mm")
    ap.add_argument("--no-chunked-qsa-indexer", action="store_true")
    ap.add_argument("--no-fsdp-prefetch", action="store_true")
    ap.add_argument("--lpt-cost-exponent", type=float, default=1.3)
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    args = ap.parse_args(raw_argv)
    args._score_centering_explicit = any(
        tok == "--score-centering" or tok.startswith("--score-centering=") for tok in raw_argv
    )
    return args


def main(argv: Sequence[str] | None = None) -> int:
    faulthandler.enable(file=sys.stderr, all_threads=True)
    try:
        _nt = int(os.environ.get("TORCH_NUM_THREADS", "4"))
        if _nt > 0:
            torch.set_num_threads(_nt)
    except Exception:
        pass
    args = parse_args(argv)
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        dev = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(dev)
        # P0-A: Keep NCCL timeout bounded at 20 min (CPU Gloo PG handles 12h idle polling with 30s heartbeat!)
        try:
            dist.init_process_group(backend="nccl", timeout=timedelta(minutes=20), device_id=dev)
        except TypeError:
            dist.init_process_group(backend="nccl", timeout=timedelta(minutes=20))

    actor: Qwen4FSDP2RLActor | None = None
    try:
        actor = Qwen4FSDP2RLActor(args)

        if args.mode == "resident":
            return actor.run_resident()

        if not args.batch_json:
            raise ValueError(f"--batch-json is required for --mode {args.mode}")
        raw = json.loads(Path(args.batch_json).read_text(encoding="utf-8"))
        req = raw if isinstance(raw, dict) else {"episodes": raw, "trace_dir": args.trace_dir}
        if args.mode == "parity":
            res = actor.run_parity(req)
        else:
            res = actor.run_step(req)

        if actor.rank == 0:
            if args.out_json:
                _atomic_write_json(Path(args.out_json), res)
            print(json.dumps(res, indent=2), flush=True)
        return 0 if res.get("ok", False) else 1
    finally:
        if actor is not None:
            actor.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
