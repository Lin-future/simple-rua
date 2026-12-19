#!/usr/bin/env python3
"""Tier-1 Triton Sparse-QSA Forward + Backward Kernel for Qwen4-35B-A3B RL Training.

Replaces O(T^2) dense PyTorch SDPA + `build_attention_mask_from_topk` (which allocates
up to 16 GiB int32 + 4 GiB bool 4D masks per layer at T=64K!) with an O(T * K) sparse
Triton FlashAttention forward + backward kernel matching SGLang's `_sparse_gqa_prefill`
(H_q=16, H_kv=2, D=256, K=2051 = budget 2048 + tail 3).

Contract & Mathematical Invariants:
  - Input tensors:
      query:   [B, H_q,  T_q,  D]  (BF16 / FP16)
      key:     [B, H_kv, T_kv, D]  (BF16 / FP16)
      value:   [B, H_kv, T_kv, D]  (BF16 / FP16)
      indices: [B, T_q, K] or [B, H_kv, T_q, K] (int32/int64; -1 = invalid slot)
  - Output tensor:
      attn_output: [B, T_q, H_q, D] (matches `transformers` `sdpa_attention_forward`!)
  - All valid indices (>= 0 and < T_kv) per (b, kv_head, q) row are assumed distinct
    (guaranteed by Qwen4's `select_compression_indices`: distinct top-k complete groups
    expanded to disjoint 4-token spans + disjoint tail tokens < query_counts).
  - Empty rows (all indices invalid) produce exact 0.0 output and 0.0 gradients (zero NaN).
  - Non-QSA callers (e.g. `Qwen4MoeVisionAttention` with `indices=None`, or `dropout > 0`,
    or CPU tensors) transparently fall back to `sdpa_attention_forward`.
"""
from __future__ import annotations

import math
from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only unit-test hosts without Triton
    triton = None  # type: ignore
    tl = None  # type: ignore

_LOG2E = 1.4426950408889634
_QSA_REGISTERED = False


if triton is not None:

    @triton.jit
    def _qsa_sparse_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Out_ptr,
        Lse_ptr,
        Idx_ptr,
        scale,
        T_q,
        T_kv,
        K_topk,
        sq_b,
        sq_h,
        sq_m,
        sk_b,
        sk_h,
        sk_n,
        sv_b,
        sv_h,
        sv_n,
        so_b,
        so_m,
        so_h,
        sl_b,
        sl_h,
        sl_m,
        si_b,
        si_h,
        si_m,
        si_k,
        NUM_KV_HEADS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        kv_head = bh % NUM_KV_HEADS
        batch = bh // NUM_KV_HEADS

        if q_idx >= T_q:
            return

        offs_h = tl.arange(0, BLOCK_M)
        offs_h_i64 = offs_h.to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        offs_n = tl.arange(0, BLOCK_N)
        head_mask = offs_h < GROUP_SIZE
        head_start = kv_head * GROUP_SIZE

        q_ptrs = (
            Q_ptr
            + batch * sq_b
            + (head_start + offs_h_i64[:, None]) * sq_h
            + q_idx * sq_m
            + offs_d[None, :]
        )
        q_val = tl.load(q_ptrs, mask=head_mask[:, None], other=0.0)

        k_base = K_ptr + batch * sk_b + kv_head * sk_h
        v_base = V_ptr + batch * sv_b + kv_head * sv_h
        idx_base = Idx_ptr + batch * si_b + kv_head * si_h + q_idx * si_m

        scale_log2 = scale * 1.4426950408889634
        max_val = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        norm_val = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start in range(0, K_topk, BLOCK_N):
            cur = start + offs_n
            in_k = cur < K_topk
            tok = tl.load(idx_base + cur.to(tl.int64) * si_k, mask=in_k, other=-1)
            valid = in_k & (tok >= 0) & (tok < T_kv)

            # Skip fully-masked (-1) blocks without touching K/V HBM or tensor cores
            if tl.max(valid.to(tl.int32), axis=0) > 0:
                tok_i64 = tl.where(valid, tok, 0).to(tl.int64)
                k_blk = tl.load(
                    k_base + tok_i64[None, :] * sk_n + offs_d[:, None],
                    mask=valid[None, :],
                    other=0.0,
                )
                v_blk = tl.load(
                    v_base + tok_i64[:, None] * sv_n + offs_d[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
                scores = tl.dot(q_val, k_blk) * scale_log2
                scores = tl.where(valid[None, :], scores, -float("inf"))

                blk_max = tl.max(scores, axis=1)
                next_max = tl.maximum(max_val, blk_max)
                # Guard -inf - (-inf) -> NaN when row has no valid tokens yet
                alpha = tl.where(
                    max_val > -float("inf"),
                    tl.math.exp2(max_val - next_max),
                    0.0,
                )
                probs = tl.where(
                    valid[None, :] & (next_max[:, None] > -float("inf")),
                    tl.math.exp2(scores - next_max[:, None]),
                    0.0,
                )
                acc = tl.dot(probs.to(v_blk.dtype), v_blk, acc * alpha[:, None])
                norm_val = norm_val * alpha + tl.sum(probs, axis=1)
                max_val = next_max

        has_mass = norm_val > 0.0
        safe_norm = tl.where(has_mass, norm_val, 1.0)
        out_val = tl.where(has_mass[:, None], acc / safe_norm[:, None], 0.0)
        lse_val = tl.where(has_mass, max_val + tl.math.log2(safe_norm), -float("inf"))

        o_ptrs = (
            Out_ptr
            + batch * so_b
            + q_idx * so_m
            + (head_start + offs_h_i64[:, None]) * so_h
            + offs_d[None, :]
        )
        tl.store(o_ptrs, out_val.to(Out_ptr.dtype.element_ty), mask=head_mask[:, None])

        l_ptrs = Lse_ptr + batch * sl_b + (head_start + offs_h_i64) * sl_h + q_idx * sl_m
        tl.store(l_ptrs, lse_val, mask=head_mask)

    @triton.jit
    def _qsa_sparse_bwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        DO_ptr,
        Lse_ptr,
        Delta_ptr,
        Idx_ptr,
        DQ_ptr,
        DK_ptr,
        DV_ptr,
        scale,
        T_q,
        T_kv,
        K_topk,
        sq_b,
        sq_h,
        sq_m,
        sk_b,
        sk_h,
        sk_n,
        sv_b,
        sv_h,
        sv_n,
        sdo_b,
        sdo_m,
        sdo_h,
        sl_b,
        sl_h,
        sl_m,
        sd_b,
        sd_m,
        sd_h,
        si_b,
        si_h,
        si_m,
        si_k,
        sdq_b,
        sdq_h,
        sdq_m,
        sdk_b,
        sdk_h,
        sdk_n,
        sdv_b,
        sdv_h,
        sdv_n,
        NUM_KV_HEADS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        q_idx = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        kv_head = bh % NUM_KV_HEADS
        batch = bh // NUM_KV_HEADS

        if q_idx >= T_q:
            return

        offs_h = tl.arange(0, BLOCK_M)
        offs_h_i64 = offs_h.to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        offs_n = tl.arange(0, BLOCK_N)
        head_mask = offs_h < GROUP_SIZE
        head_start = kv_head * GROUP_SIZE

        q_val = tl.load(
            Q_ptr
            + batch * sq_b
            + (head_start + offs_h_i64[:, None]) * sq_h
            + q_idx * sq_m
            + offs_d[None, :],
            mask=head_mask[:, None],
            other=0.0,
        )
        do_val = tl.load(
            DO_ptr
            + batch * sdo_b
            + q_idx * sdo_m
            + (head_start + offs_h_i64[:, None]) * sdo_h
            + offs_d[None, :],
            mask=head_mask[:, None],
            other=0.0,
        )
        lse_val = tl.load(
            Lse_ptr + batch * sl_b + (head_start + offs_h_i64) * sl_h + q_idx * sl_m,
            mask=head_mask,
            other=-float("inf"),
        )
        delta_val = tl.load(
            Delta_ptr + batch * sd_b + q_idx * sd_m + (head_start + offs_h_i64) * sd_h,
            mask=head_mask,
            other=0.0,
        )

        k_base = K_ptr + batch * sk_b + kv_head * sk_h
        v_base = V_ptr + batch * sv_b + kv_head * sv_h
        dk_base = DK_ptr + batch * sdk_b + kv_head * sdk_h
        dv_base = DV_ptr + batch * sdv_b + kv_head * sdv_h
        idx_base = Idx_ptr + batch * si_b + kv_head * si_h + q_idx * si_m

        scale_log2 = scale * 1.4426950408889634
        dq_acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        row_active = head_mask & (lse_val > -float("inf"))

        for start in range(0, K_topk, BLOCK_N):
            cur = start + offs_n
            in_k = cur < K_topk
            tok = tl.load(idx_base + cur.to(tl.int64) * si_k, mask=in_k, other=-1)
            valid = in_k & (tok >= 0) & (tok < T_kv)

            if tl.max(valid.to(tl.int32), axis=0) > 0:
                tok_i64 = tl.where(valid, tok, 0).to(tl.int64)
                k_blk = tl.load(
                    k_base + tok_i64[None, :] * sk_n + offs_d[:, None],
                    mask=valid[None, :],
                    other=0.0,
                )
                v_blk = tl.load(
                    v_base + tok_i64[:, None] * sv_n + offs_d[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
                scores = tl.dot(q_val, k_blk) * scale_log2
                pair_valid = row_active[:, None] & valid[None, :]
                p = tl.where(pair_valid, tl.math.exp2(scores - lse_val[:, None]), 0.0)

                dp = tl.dot(do_val, tl.trans(v_blk))
                ds = tl.where(pair_valid, p * (dp - delta_val[:, None]), 0.0)

                # Accumulate dQ in FP32 SRAM (scale applied once after loop)
                dq_acc = tl.dot(ds.to(k_blk.dtype), tl.trans(k_blk), dq_acc)

                # Accumulate dV and dK into FP32 global buffers via relaxed L2 atomics
                dv_blk = tl.dot(tl.trans(p.to(do_val.dtype)), do_val)
                dk_blk = tl.dot(tl.trans(ds.to(q_val.dtype)), q_val) * scale

                tl.atomic_add(
                    dv_base + tok_i64[:, None] * sdv_n + offs_d[None, :],
                    dv_blk,
                    mask=valid[:, None],
                    sem="relaxed",
                )
                tl.atomic_add(
                    dk_base + tok_i64[:, None] * sdk_n + offs_d[None, :],
                    dk_blk,
                    mask=valid[:, None],
                    sem="relaxed",
                )

        dq_ptrs = (
            DQ_ptr
            + batch * sdq_b
            + (head_start + offs_h_i64[:, None]) * sdq_h
            + q_idx * sdq_m
            + offs_d[None, :]
        )
        tl.store(
            dq_ptrs,
            (dq_acc * scale).to(DQ_ptr.dtype.element_ty),
            mask=head_mask[:, None],
        )


def _normalize_indices(
    indices: torch.Tensor,
    *,
    batch_size: int,
    num_kv_heads: int,
    t_q: int,
) -> tuple[torch.Tensor, int, int, int, int]:
    """Return (indices_contig, si_b, si_h, si_m, si_k) supporting [B, T_q, K] & [B, H_kv, T_q, K]."""
    if indices.ndim == 3:
        if indices.shape[0] != batch_size or indices.shape[1] != t_q:
            raise ValueError(
                f"Expected 3D indices [B={batch_size}, T_q={t_q}, K], got {tuple(indices.shape)}"
            )
        idx = indices.contiguous()
        return idx, idx.stride(0), 0, idx.stride(1), idx.stride(2)
    if indices.ndim == 4:
        if indices.shape[0] == batch_size and indices.shape[1] == num_kv_heads and indices.shape[2] == t_q:
            idx = indices.contiguous()
            return idx, idx.stride(0), idx.stride(1), idx.stride(2), idx.stride(3)
        if indices.shape[0] == batch_size and indices.shape[1] == t_q and indices.shape[2] == num_kv_heads:
            idx = indices.contiguous()
            return idx, idx.stride(0), idx.stride(2), idx.stride(1), idx.stride(3)
        if indices.shape[0] == batch_size and indices.shape[1] == 1 and indices.shape[2] == t_q:
            idx = indices.contiguous()
            return idx, idx.stride(0), 0, idx.stride(2), idx.stride(3)
    raise ValueError(
        f"Unsupported QSA indices shape {tuple(indices.shape)} for B={batch_size}, H_kv={num_kv_heads}, T_q={t_q}"
    )


def _select_launch_cfg(head_dim: int, group_size: int, *, is_bwd: bool = False) -> tuple[int, int, int, int]:
    """Select (BLOCK_M, BLOCK_N, num_warps, num_stages) empirically tuned on SM90 (Hopper) D=256.

    Live SM90 sweep (T=32K/64K, H_q=16, H_kv=2, D=256, K=2051):
      - Forward : BN=16, warps=1, stages=2 -> 42.5ms @ 32K / 89.1ms @ 64K (matches the SGLang SM90 table)
      - Backward: BN=16, warps=2, stages=2 -> 167.1ms @ 32K / 378.1ms @ 64K (16.0x vs dense SDPA!)
    """
    block_m = max(16, triton.next_power_of_2(group_size))
    if head_dim >= 256:
        if is_bwd:
            return block_m, 16, 2, 2
        return block_m, 16, 1, 2
    if is_bwd:
        return block_m, 32, 4, 2
    return block_m, 64, 4, 2


def qsa_sparse_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    *,
    block_n_override: int | None = None,
    num_warps_override: int | None = None,
    num_stages_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Triton Sparse-QSA forward pass -> (out [B, T_q, H_q, D], lse [B, H_q, T_q] fp32)."""
    if triton is None:
        raise RuntimeError("Triton is required for qsa_sparse_attn_fwd")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D Q/K/V, got {q.shape}, {k.shape}, {v.shape}")

    B, H_q, T_q, D = q.shape
    B_k, H_kv, T_kv, D_k = k.shape
    if B_k != B or D_k != D or v.shape != k.shape:
        raise ValueError(f"Shape mismatch: Q={q.shape}, K={k.shape}, V={v.shape}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    if D & (D - 1) != 0:
        raise ValueError(f"HEAD_DIM={D} must be a power of 2")
    if k.dtype != q.dtype:
        k = k.to(q.dtype)
    if v.dtype != q.dtype:
        v = v.to(q.dtype)

    out = torch.empty((B, T_q, H_q, D), device=q.device, dtype=q.dtype)
    lse = torch.empty((B, H_q, T_q), device=q.device, dtype=torch.float32)
    if B == 0 or T_q == 0:
        return out, lse

    # Ensure last dimension (HEAD_DIM) is contiguous for coalesced 512B loads
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()

    idx, si_b, si_h, si_m, si_k = _normalize_indices(
        indices, batch_size=B, num_kv_heads=H_kv, t_q=T_q
    )
    K_topk = idx.shape[-1]
    group_size = H_q // H_kv
    block_m, block_n, num_warps, num_stages = _select_launch_cfg(D, group_size, is_bwd=False)
    if block_n_override is not None:
        block_n = int(block_n_override)
    if num_warps_override is not None:
        num_warps = int(num_warps_override)
    if num_stages_override is not None:
        num_stages = int(num_stages_override)

    grid = (T_q, B * H_kv)
    _qsa_sparse_fwd_kernel[grid](
        q,
        k,
        v,
        out,
        lse,
        idx,
        float(scale),
        T_q,
        T_kv,
        K_topk,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        si_b,
        si_h,
        si_m,
        si_k,
        NUM_KV_HEADS=H_kv,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=D,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, lse


def qsa_sparse_attn_bwd(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    *,
    block_n_override: int | None = None,
    num_warps_override: int | None = None,
    num_stages_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Triton Sparse-QSA backward pass -> (dq, dk, dv) matching Q/K/V shapes & dtypes."""
    if triton is None:
        raise RuntimeError("Triton is required for qsa_sparse_attn_bwd")

    B, H_q, T_q, D = q.shape
    _, H_kv, T_kv, _ = k.shape
    if B == 0 or T_q == 0:
        return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)

    if grad_out.dtype != q.dtype:
        grad_out = grad_out.to(q.dtype)
    if k.dtype != q.dtype:
        k = k.to(q.dtype)
    if v.dtype != q.dtype:
        v = v.to(q.dtype)

    if grad_out.stride(-1) != 1:
        grad_out = grad_out.contiguous()
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()

    idx, si_b, si_h, si_m, si_k = _normalize_indices(
        indices, batch_size=B, num_kv_heads=H_kv, t_q=T_q
    )
    K_topk = idx.shape[-1]
    group_size = H_q // H_kv
    block_m, block_n, num_warps, num_stages = _select_launch_cfg(D, group_size, is_bwd=True)
    if block_n_override is not None:
        block_n = int(block_n_override)
    if num_warps_override is not None:
        num_warps = int(num_warps_override)
    if num_stages_override is not None:
        num_stages = int(num_stages_override)

    # Precompute D_i = sum_d(out_i * grad_out_i) in FP32 [B, T_q, H_q]
    delta = (out.float() * grad_out.float()).sum(dim=-1).contiguous()

    dq = torch.empty_like(q)
    dk_fp32 = torch.zeros((B, H_kv, T_kv, D), device=k.device, dtype=torch.float32)
    dv_fp32 = torch.zeros((B, H_kv, T_kv, D), device=v.device, dtype=torch.float32)

    grid = (T_q, B * H_kv)
    _qsa_sparse_bwd_kernel[grid](
        q,
        k,
        v,
        grad_out,
        lse,
        delta,
        idx,
        dq,
        dk_fp32,
        dv_fp32,
        float(scale),
        T_q,
        T_kv,
        K_topk,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        grad_out.stride(0),
        grad_out.stride(1),
        grad_out.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        delta.stride(0),
        delta.stride(1),
        delta.stride(2),
        si_b,
        si_h,
        si_m,
        si_k,
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        dk_fp32.stride(0),
        dk_fp32.stride(1),
        dk_fp32.stride(2),
        dv_fp32.stride(0),
        dv_fp32.stride(1),
        dv_fp32.stride(2),
        NUM_KV_HEADS=H_kv,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=D,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return dq, dk_fp32.to(k.dtype), dv_fp32.to(v.dtype)


class _QSASparseAttentionFn(torch.autograd.Function):
    """Autograd bridge for Triton Sparse-QSA forward + backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        indices: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        out, lse = qsa_sparse_attn_fwd(q, k, v, indices, scale)
        ctx.save_for_backward(q, k, v, out, lse, indices)
        ctx.scale = float(scale)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        q, k, v, out, lse, indices = ctx.saved_tensors
        dq, dk, dv = qsa_sparse_attn_bwd(grad_out, q, k, v, out, lse, indices, ctx.scale)
        return dq, dk, dv, None, None


def qsa_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    *,
    scaling: float | None = None,
) -> torch.Tensor:
    """Differentiable Triton Sparse-QSA attention returning [B, T_q, H_q, D]."""
    scale = float(scaling) if scaling is not None else (float(q.shape[-1]) ** -0.5)
    return _QSASparseAttentionFn.apply(q, k, v, indices, scale)


def qsa_sparse_triton_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    indices: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Transformers `ALL_ATTENTION_FUNCTIONS` backend for `qsa_sparse_triton`.

    Transparently falls back to `sdpa_attention_forward` for non-QSA layers (e.g. visual
    encoder where `indices is None`), non-CUDA tensors, or non-zero dropout.
    """
    if (
        indices is None
        or triton is None
        or query.device.type != "cuda"
        or float(dropout or 0.0) != 0.0
        or query.dtype not in (torch.bfloat16, torch.float16)
    ):
        from transformers.integrations.sdpa_attention import sdpa_attention_forward  # type: ignore

        if indices is not None and attention_mask is None:
            kv_len = key.shape[-2]
            topk_valid = indices.ge(0) & indices.lt(kv_len)
            safe_idx = indices.clamp(0, max(0, kv_len - 1)).long()
            counts = torch.zeros((*indices.shape[:-1], kv_len), dtype=torch.int32, device=indices.device)
            if kv_len > 0:
                counts.scatter_add_(-1, safe_idx, topk_valid.int())
            mask = counts.ne(0)
            if mask.ndim == 3:
                attention_mask = mask.unsqueeze(1)
            elif (
                mask.ndim == 4
                and mask.shape[1] != query.shape[1]
                and mask.shape[1] > 1
                and query.shape[1] % mask.shape[1] == 0
            ):
                attention_mask = mask.repeat_interleave(query.shape[1] // mask.shape[1], dim=1)
            else:
                attention_mask = mask

        return sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            **kwargs,
        )

    scale = float(scaling) if scaling is not None else getattr(module, "scaling", query.shape[-1] ** -0.5)
    out = qsa_sparse_attention(query, key, value, indices, scaling=scale)
    return out, None


def register_qsa_sparse_triton() -> bool:
    """Register `qsa_sparse_triton` in `ALL_ATTENTION_FUNCTIONS` and skip 4D mask materialization."""
    global _QSA_REGISTERED
    if triton is None:
        raise RuntimeError("Cannot register qsa_sparse_triton without Triton installed")

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # type: ignore
    import transformers.masking_utils as mu  # type: ignore

    ALL_ATTENTION_FUNCTIONS.register("qsa_sparse_triton", qsa_sparse_triton_attention_forward)

    # Patch build_attention_mask_from_topk so qsa_sparse_triton NEVER allocates the O(T^2) 4D mask!
    orig_build_mask = getattr(mu, "_orig_build_attention_mask_from_topk", None) or mu.build_attention_mask_from_topk
    mu._orig_build_attention_mask_from_topk = orig_build_mask

    def _sparse_aware_build_attention_mask_from_topk(
        config: Any,
        topk_indices: torch.Tensor,
        query_states: torch.Tensor,
        kv_length: int,
    ) -> torch.Tensor | None:
        if getattr(config, "_attn_implementation", None) == "qsa_sparse_triton":
            return None
        return orig_build_mask(
            config,
            topk_indices=topk_indices,
            query_states=query_states,
            kv_length=kv_length,
        )

    mu.build_attention_mask_from_topk = _sparse_aware_build_attention_mask_from_topk

    for mod_name in (
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        "transformers.models.qwen4.modeling_qwen4",
    ):
        try:
            mod = __import__(mod_name, fromlist=["build_attention_mask_from_topk"])
            if hasattr(mod, "build_attention_mask_from_topk"):
                mod.build_attention_mask_from_topk = _sparse_aware_build_attention_mask_from_topk
        except ImportError:
            pass

    _QSA_REGISTERED = True
    return True


def enable_qsa_sparse_triton_on_model(model: torch.nn.Module) -> int:
    """Register backend and switch all Qwen4 QSA text attention layers to `qsa_sparse_triton`.

    Returns the number of attention modules switched. Vision attention stays on SDPA.
    """
    register_qsa_sparse_triton()
    n_switched = 0
    for mod in model.modules():
        if hasattr(mod, "indexer") and hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            mod.config._attn_implementation = "qsa_sparse_triton"
            n_switched += 1
    return n_switched
