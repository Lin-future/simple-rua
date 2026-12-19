#!/usr/bin/env python3
"""Offline converter: Simple-RUA (Qwen4-35B-A3B) BF16 + MTP checkpoint -> "mid-32" block-FP8 + MTP.

Uses the same `[128, 128]` block-wise `float8_e4m3fn` quantization as Simple-RUA's RL trainer used
for its rollout servers, and the same choice of layers:

  - Quantizes ONLY the 64 fused 3D MoE expert tensors:
      `model.language_model.layers.{4..35}.mlp.experts.{gate_up_proj,down_proj}`
    producing `float8_e4m3fn` weight + `float32` `{name}_scale_inv` (`[E, M//128, K//128]`).
  - Keeps ALL other tensors untouched in their original dtype (BF16/FP32):
      * Edge layers 0..3 and 36..39 (including their MoE experts — avoids 4.3x KL spikes)
      * All attention, linear_attn, shared_expert, mlp.gate, indexer, hyper_connection, norms
      * `lm_head`, `embed_tokens`, `visual`, CPU-offloaded `ple_ngram` / `ngram_embedding`
      * All 31/31 `mtp.*` BF16 tensors (strictly validated unless `--allow-no-mtp`)
  - Streams shard-by-shard with bounded worker pool and copies/hardlinks unchanged shards
    directly without loading them (keeping peak RAM low even with the 38 GiB PLE shard).
  - Writes SGLang-compatible `config.json` (`quantization_config` with `fmt="e4m3"`,
    `weight_block_size=[128, 128]`, exact `modules_to_not_convert`) and updates
    `model.safetensors.index.json`.

Usage:
  python convert_bf16_to_fp8_mtp.py --src-dir <BF16 folder, e.g. a download of OneTN/Simple-RUA> \
                                    --dst-dir <new folder> [--hardlink-unchanged] [--workers 4]
  python convert_bf16_to_fp8_mtp.py --self-test     # synthetic check of the maths, no checkpoint needed

Needs torch and safetensors, CPU only by default; peak memory is about one shard. See README.md in
this folder, in particular the note on SGLang and the PLE table: with an FP8 checkpoint, SGLang
(v1.0.0 and main as of 2026-12-18) also stores the 38 GiB CPU-side PLE table in FP8 unless patched,
which changes the model's outputs measurably.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_LAYER_EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$"
)
_LAYER_PREFIX_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")

EXPECTED_MID32_EXPERT_COUNT = 64  # layers 4..35 (32 layers) * 2 (gate_up_proj, down_proj)
EXPECTED_MTP_KEY_COUNT = 31
FP8_BLOCK_SIZE = 128
FP8_E4M3_MAX = 448.0


def is_mid32_fp8_expert_name(name: str, *, layer_lo: int = 4, layer_hi: int = 35) -> bool:
    """True iff `name` is one of the 64 mid-32 (layers 4..35) block-FP8 MoE expert tensors."""
    m = _LAYER_EXPERT_RE.match(name)
    if not m:
        return False
    lid = int(m.group(1))
    return layer_lo <= lid <= layer_hi


def quantize_block_fp8_128x128(
    w: torch.Tensor,
    *,
    block_size: int = FP8_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact `[128, 128]` block-wise `float8_e4m3fn` quantization for 3D MoE expert weights `[E, M, K]`.

    Same formula as the RL trainer's export (scales agree to <= 1e-10).
    Returns `(w_fp8 [E, M, K] float8_e4m3fn, scale_inv [E, M//128, K//128] float32)`.
    """
    if w.ndim != 3:
        raise ValueError(f"Expected 3D MoE expert tensor [E, M, K], got shape={tuple(w.shape)}")
    e, m, k = w.shape
    if m % block_size != 0 or k % block_size != 0:
        raise ValueError(
            f"Expert weight shape {tuple(w.shape)} not divisible by block_size={block_size}"
        )
    blocks = w.float().view(e, m // block_size, block_size, k // block_size, block_size)
    amax = blocks.abs().amax(dim=(2, 4))
    scale_inv = (amax / FP8_E4M3_MAX).clamp(min=1e-12)
    q = (
        (blocks / scale_inv.unsqueeze(2).unsqueeze(4))
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    return q.view(e, m, k).contiguous(), scale_inv.to(torch.float32).contiguous()


def dequantize_block_fp8_128x128(
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: int = FP8_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Inverse of `quantize_block_fp8_128x128`: reconstruct BF16 `[E, M, K]` from FP8 + `scale_inv`."""
    e, m, k = w_fp8.shape
    blocks = w_fp8.float().view(e, m // block_size, block_size, k // block_size, block_size)
    out = (blocks * scale_inv.float().unsqueeze(2).unsqueeze(4)).view(e, m, k)
    return out.to(dtype=dtype).contiguous()


def build_modules_to_not_convert(
    all_tensor_names: list[str],
    *,
    layer_lo: int = 4,
    layer_hi: int = 35,
    num_layers: int = 40,
) -> list[str]:
    """Construct exact `modules_to_not_convert` list so ONLY layers `layer_lo..layer_hi` `mlp.experts` use FP8.

    Covers:
      - Top-level non-expert modules (`lm_head`, `model.visual`, `visual`, `mtp`,
        `model.language_model.embed_tokens`, `ple_ngram` / `ngram_embedding`)
      - All edge layers `0..(layer_lo-1)` and `(layer_hi+1)..(num_layers-1)`
      - Every non-expert submodule inside layers `layer_lo..layer_hi` (`self_attn`,
        `linear_attn`, `mlp.gate`, `mlp.shared_expert`, `mlp.shared_expert_gate`,
        plus any other non-expert submodule discovered in `all_tensor_names`)
    Never matches `model.language_model.layers.{layer_lo..layer_hi}.mlp.experts`!
    """
    skip: set[str] = {
        "lm_head",
        "model.visual",
        "visual",
        "mtp",
        "model.language_model.embed_tokens",
        "model.language_model.norm",
        "model.language_model.ple_ngram",
        "model.language_model.ngram_embedding",
    }

    # Protect all edge layers completely (including their MoE experts!)
    for lid in range(num_layers):
        if lid < layer_lo or lid > layer_hi:
            skip.add(f"model.language_model.layers.{lid}")
            skip.add(f"model.language_model.layers.{lid}.mlp.experts")

    # Inside mid layers, protect standard non-expert parent blocks (handles fused qkv_proj / gate_up_proj)
    for lid in range(layer_lo, layer_hi + 1):
        prefix = f"model.language_model.layers.{lid}"
        skip.add(f"{prefix}.self_attn")
        skip.add(f"{prefix}.linear_attn")
        skip.add(f"{prefix}.mlp.gate")
        skip.add(f"{prefix}.mlp.shared_expert")
        skip.add(f"{prefix}.mlp.shared_expert_gate")

    # Dynamically include any additional non-expert module prefixes present in the checkpoint
    for name in all_tensor_names:
        if name.endswith("_scale_inv") or is_mid32_fp8_expert_name(
            name, layer_lo=layer_lo, layer_hi=layer_hi
        ):
            continue
        if name.startswith(("model.visual.", "visual.", "mtp.")):
            continue
        m = _LAYER_PREFIX_RE.match(name)
        if m:
            lid = int(m.group(1))
            rest = m.group(2)
            if lid < layer_lo or lid > layer_hi:
                continue
            # Never add bare `layers.{lid}` or `layers.{lid}.mlp` or `layers.{lid}.mlp.experts`
            if rest.startswith("mlp.experts."):
                continue
            if rest.startswith(("self_attn.", "linear_attn.", "mlp.gate.", "mlp.shared_expert.", "mlp.shared_expert_gate.")):
                continue
            mod_prefix = name.rsplit(".", 1)[0]
            if mod_prefix not in (
                f"model.language_model.layers.{lid}",
                f"model.language_model.layers.{lid}.mlp",
                f"model.language_model.layers.{lid}.mlp.experts",
            ):
                skip.add(mod_prefix)
        elif "." in name:
            top = name.rsplit(".", 1)[0]
            if top not in ("model", "model.language_model", "model.language_model.layers"):
                skip.add(top)

    # Safety assertion: ensure zero mid-32 expert prefixes are accidentally matched!
    out = sorted(skip)
    for lid in range(layer_lo, layer_hi + 1):
        ep = f"model.language_model.layers.{lid}.mlp.experts"
        for s in out:
            if ep == s or ep.startswith(s + "."):
                raise RuntimeError(
                    f"BUG: modules_to_not_convert entry {s!r} would accidentally exclude {ep!r}"
                )
    return out


def build_quantization_config(modules_to_not_convert: list[str]) -> dict[str, Any]:
    return {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE],
        "modules_to_not_convert": modules_to_not_convert,
    }


def _discover_shards(src_dir: Path) -> tuple[dict[str, str], list[str], bool]:
    """Return `(weight_map, ordered_shard_names, has_index)` from `src_dir`."""
    index_path = src_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        wm = dict(idx.get("weight_map") or {})
        shards = sorted(set(wm.values()))
        return wm, shards, True

    sf_files = sorted(p.name for p in src_dir.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir}")
    wm = {}
    for sf in sf_files:
        with safe_open(str(src_dir / sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                wm[k] = sf
    return wm, sf_files, False


def _validate_source_keys(
    weight_map: dict[str, str],
    *,
    layer_lo: int = 4,
    layer_hi: int = 35,
    allow_no_mtp: bool = False,
    allow_partial: bool = False,
) -> tuple[list[str], list[str]]:
    keys = sorted(weight_map.keys())
    mtp_keys = [k for k in keys if k.startswith("mtp.") or ".mtp." in k]
    if not allow_no_mtp:
        if len(mtp_keys) < EXPECTED_MTP_KEY_COUNT:
            raise ValueError(
                f"Expected >= {EXPECTED_MTP_KEY_COUNT} mtp.* keys in source checkpoint, "
                f"found {len(mtp_keys)} (pass --allow-no-mtp to override). Sample: {mtp_keys[:10]}"
            )
    mid32_keys = [
        k for k in keys if is_mid32_fp8_expert_name(k, layer_lo=layer_lo, layer_hi=layer_hi)
    ]
    if not allow_partial and len(mid32_keys) != EXPECTED_MID32_EXPERT_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_MID32_EXPERT_COUNT} mid-32 expert tensors "
            f"(layers {layer_lo}..{layer_hi} gate_up_proj/down_proj), found {len(mid32_keys)} "
            f"(pass --allow-partial for synthetic/partial checkpoints)"
        )
    if not mid32_keys:
        raise ValueError(
            f"No mid-32 expert tensors matching layers {layer_lo}..{layer_hi} found in source checkpoint"
        )
    return mid32_keys, mtp_keys


def _process_single_shard(
    shard_name: str,
    src_dir: Path,
    dst_dir: Path,
    shard_keys: list[str],
    *,
    layer_lo: int,
    layer_hi: int,
    device: str,
    hardlink_unchanged: bool,
) -> dict[str, Any]:
    src_path = src_dir / shard_name
    dst_path = dst_dir / shard_name
    quant_keys = [
        k for k in shard_keys if is_mid32_fp8_expert_name(k, layer_lo=layer_lo, layer_hi=layer_hi)
    ]

    if not quant_keys:
        # Fast zero-RAM path for unchanged shards (including the 38.19 GiB CPU PLE shard!)
        if dst_path.exists() or dst_path.is_symlink():
            dst_path.unlink()
        if hardlink_unchanged:
            os.link(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)
        # Recompute exact tensor bytes from safetensors header only (zero tensor load)
        nbytes = 0
        out_keys: list[str] = []
        with safe_open(str(src_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                shape = sl.get_shape()
                dtype_str = sl.get_dtype()
                elem_sz = _safetensors_dtype_size(dtype_str)
                numel = 1
                for d in shape:
                    numel *= int(d)
                nbytes += numel * elem_sz
                out_keys.append(k)
        return {
            "shard": shard_name,
            "mode": "hardlink" if hardlink_unchanged else "copy",
            "n_quantized": 0,
            "keys": out_keys,
            "tensor_bytes": nbytes,
            "file_bytes": dst_path.stat().st_size,
        }

    # Quantize shard: stream tensors, quantize ONLY mid-32 experts to FP8 + `_scale_inv`
    out_tensors: dict[str, torch.Tensor] = {}
    out_keys = []
    nbytes = 0
    n_quant = 0
    dev = torch.device(device)
    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        metadata = f.metadata()
        for k in f.keys():
            if k.endswith("_scale_inv") and is_mid32_fp8_expert_name(
                k[: -len("_scale_inv")], layer_lo=layer_lo, layer_hi=layer_hi
            ):
                # Drop any stale scale tensor if re-converting an already-FP8 shard
                continue
            t = f.get_tensor(k)
            if is_mid32_fp8_expert_name(k, layer_lo=layer_lo, layer_hi=layer_hi):
                if t.dtype == torch.float8_e4m3fn:
                    raise ValueError(
                        f"Tensor {k!r} in {shard_name} is already float8_e4m3fn; expected BF16/FP32 source"
                    )
                t_dev = t.to(dev) if dev.type != "cpu" else t
                q_fp8, s_inv = quantize_block_fp8_128x128(t_dev)
                q_cpu = q_fp8.cpu().contiguous()
                s_cpu = s_inv.cpu().contiguous()
                del t_dev, q_fp8, s_inv
                out_tensors[k] = q_cpu
                out_tensors[f"{k}_scale_inv"] = s_cpu
                out_keys.append(k)
                out_keys.append(f"{k}_scale_inv")
                nbytes += q_cpu.numel() * q_cpu.element_size() + s_cpu.numel() * s_cpu.element_size()
                n_quant += 1
            else:
                t_c = t.contiguous()
                out_tensors[k] = t_c
                out_keys.append(k)
                nbytes += t_c.numel() * t_c.element_size()
            del t

    tmp_out = dst_dir / f".{shard_name}.tmp.{os.getpid()}"
    save_file(out_tensors, str(tmp_out), metadata=metadata or {"format": "pt"})
    os.replace(tmp_out, dst_path)
    out_tensors.clear()
    return {
        "shard": shard_name,
        "mode": "quantized",
        "n_quantized": n_quant,
        "keys": out_keys,
        "tensor_bytes": nbytes,
        "file_bytes": dst_path.stat().st_size,
    }


def _safetensors_dtype_size(dtype_str: str) -> int:
    table = {
        "BOOL": 1,
        "U8": 1,
        "I8": 1,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "F16": 2,
        "BF16": 2,
        "I16": 2,
        "U16": 2,
        "F32": 4,
        "I32": 4,
        "U32": 4,
        "F64": 8,
        "I64": 8,
        "U64": 8,
    }
    return table.get(dtype_str.upper(), 2)


def convert_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    layer_lo: int = 4,
    layer_hi: int = 35,
    workers: int = 4,
    device: str = "cpu",
    hardlink_unchanged: bool = False,
    allow_no_mtp: bool = False,
    allow_partial: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    src_dir = Path(src_dir).resolve()
    dst_dir = Path(dst_dir).resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")
    if src_dir == dst_dir:
        raise ValueError("--dst-dir must be different from --src-dir")
    config_path = src_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {src_dir}")

    weight_map, shards, has_index = _discover_shards(src_dir)
    mid32_keys, mtp_keys = _validate_source_keys(
        weight_map,
        layer_lo=layer_lo,
        layer_hi=layer_hi,
        allow_no_mtp=allow_no_mtp,
        allow_partial=allow_partial,
    )

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    num_layers = int(tc.get("num_hidden_layers") or cfg.get("num_hidden_layers") or 40)

    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy all non-safetensors metadata/tokenizer/processor/script files (except index & config, written below)
    copied_meta: list[str] = []
    for item in sorted(src_dir.iterdir()):
        if item.name.endswith(".safetensors") or item.name in (
            "config.json",
            "model.safetensors.index.json",
        ):
            continue
        if item.name.startswith("."):
            continue
        dst_item = dst_dir / item.name
        if item.is_file():
            shutil.copy2(item, dst_item)
            copied_meta.append(item.name)
        elif item.is_dir():
            if dst_item.exists():
                shutil.rmtree(dst_item)
            shutil.copytree(item, dst_item)
            copied_meta.append(item.name + "/")

    # Group source keys by shard
    by_shard: dict[str, list[str]] = {s: [] for s in shards}
    for k, s in weight_map.items():
        by_shard[s].append(k)

    # Process shards with bounded concurrency (serialize GPU if cuda, parallel on CPU)
    eff_workers = 1 if device.startswith("cuda") else max(1, int(workers))
    results: list[dict[str, Any]] = []
    if eff_workers == 1:
        for s in shards:
            res = _process_single_shard(
                s,
                src_dir,
                dst_dir,
                by_shard[s],
                layer_lo=layer_lo,
                layer_hi=layer_hi,
                device=device,
                hardlink_unchanged=hardlink_unchanged,
            )
            results.append(res)
            if not quiet:
                print(
                    f"[convert] {s}: mode={res['mode']} quant={res['n_quantized']} "
                    f"size={res['file_bytes'] / (1024**3):.2f} GiB",
                    flush=True,
                )
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {
                pool.submit(
                    _process_single_shard,
                    s,
                    src_dir,
                    dst_dir,
                    by_shard[s],
                    layer_lo=layer_lo,
                    layer_hi=layer_hi,
                    device=device,
                    hardlink_unchanged=hardlink_unchanged,
                ): s
                for s in shards
            }
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                if not quiet:
                    print(
                        f"[convert] {res['shard']}: mode={res['mode']} quant={res['n_quantized']} "
                        f"size={res['file_bytes'] / (1024**3):.2f} GiB",
                        flush=True,
                    )

    results.sort(key=lambda r: r["shard"])
    new_weight_map: dict[str, str] = {}
    total_tensor_bytes = 0
    total_file_bytes = 0
    total_quantized = 0
    for res in results:
        for k in res["keys"]:
            new_weight_map[k] = res["shard"]
        total_tensor_bytes += int(res["tensor_bytes"])
        total_file_bytes += int(res["file_bytes"])
        total_quantized += int(res["n_quantized"])

    if total_quantized != len(mid32_keys):
        raise RuntimeError(
            f"Quantized count mismatch: quantized={total_quantized} != expected={len(mid32_keys)}"
        )

    # Write updated model.safetensors.index.json (when sharded or index existed)
    if has_index or len(shards) > 1:
        new_index = {
            "metadata": {"total_size": total_tensor_bytes},
            "weight_map": dict(sorted(new_weight_map.items())),
        }
        (dst_dir / "model.safetensors.index.json").write_text(
            json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
        )

    # Update config.json with exact SGLang blockwise FP8 quantization_config
    modules_to_not_convert = build_modules_to_not_convert(
        list(new_weight_map.keys()),
        layer_lo=layer_lo,
        layer_hi=layer_hi,
        num_layers=num_layers,
    )
    qcfg = build_quantization_config(modules_to_not_convert)
    cfg["quantization_config"] = qcfg
    # Explicitly guarantee PLE table is NOT marked FP8
    if cfg.get("ple_embedding_dtype") == "float8_e4m3fn":
        cfg["ple_embedding_dtype"] = "bfloat16"
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    elapsed = time.monotonic() - t0
    summary = {
        "ok": True,
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "shards_total": len(shards),
        "shards_quantized": sum(1 for r in results if r["mode"] == "quantized"),
        "shards_unchanged": sum(1 for r in results if r["mode"] != "quantized"),
        "tensors_quantized": total_quantized,
        "mtp_keys_verified": len(mtp_keys),
        "modules_to_not_convert_count": len(modules_to_not_convert),
        "total_tensor_gib": round(total_tensor_bytes / (1024**3), 3),
        "total_file_gib": round(total_file_bytes / (1024**3), 3),
        "elapsed_s": round(elapsed, 2),
    }
    if not quiet:
        print(f"[convert] DONE: {json.dumps(summary)}", flush=True)
    return summary


def run_self_test() -> dict[str, Any]:
    """Synthetic end-to-end test: exact block-FP8 parity, FP8->BF16->FP8 idempotence, MTP guard."""
    torch.manual_seed(42)

    # 1. Exact block-FP8 math & round-trip idempotence (FP8 -> BF16 -> FP8)
    w_orig = (torch.randn(4, 256, 256, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    q1, s1 = quantize_block_fp8_128x128(w_orig)
    assert q1.dtype == torch.float8_e4m3fn and q1.shape == (4, 256, 256)
    assert s1.dtype == torch.float32 and s1.shape == (4, 2, 2)

    # Reference manual calculation (independent of view order)
    ref_s = torch.empty((4, 2, 2), dtype=torch.float32)
    for e in range(4):
        for bi in range(2):
            for bj in range(2):
                blk = w_orig[e, bi * 128 : (bi + 1) * 128, bj * 128 : (bj + 1) * 128].float()
                ref_s[e, bi, bj] = max(float(blk.abs().max()) / 448.0, 1e-12)
    scale_max_diff = float((s1 - ref_s).abs().max().item())
    assert scale_max_diff <= 1e-10, f"scale_max_diff={scale_max_diff} > 1e-10"

    # Round trip FP8+MTP -> BF16 -> FP8+MTP must give back the same FP8 values
    w_bf16_roundtrip = dequantize_block_fp8_128x128(q1, s1, dtype=torch.bfloat16)
    q2, s2 = quantize_block_fp8_128x128(w_bf16_roundtrip)
    fp8_roundtrip_max_diff = float((q2.float() - q1.float()).abs().max().item())
    scale_roundtrip_rel = float(((s2 - s1).abs() / s1.clamp(min=1e-12)).max().item())
    # Note: BF16 has 7-bit mantissa vs FP8 E4M3 3-bit mantissa, so BF16 rounding of
    # `q1 * s1` can differ by <= 0.5 ULP_bf16 (~0.39%), keeping q2 bit-identical to q1!
    assert fp8_roundtrip_max_diff == 0.0, f"FP8->BF16->FP8 max diff={fp8_roundtrip_max_diff} != 0.0"

    # 2. Full synthetic checkpoint conversion (with 31 fake mtp.* keys, edge layer 0, mid layer 4)
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src_bf16"
        dst = Path(td) / "dst_fp8"
        src.mkdir()

        cfg = {
            "model_type": "qwen4_vl",
            "torch_dtype": "bfloat16",
            "text_config": {"num_hidden_layers": 40, "num_experts": 4},
        }
        (src / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        (src / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen2Tokenizer"}\n', encoding="utf-8")

        mid_k = "model.language_model.layers.4.mlp.experts.gate_up_proj"
        edge_k = "model.language_model.layers.0.mlp.experts.gate_up_proj"
        attn_k = "model.language_model.layers.4.self_attn.o_proj.weight"
        ple_k = "model.language_model.ple_ngram.weight"

        shard1 = {
            mid_k: w_bf16_roundtrip.clone(),
            edge_k: w_orig.clone(),
            attn_k: torch.randn(128, 128, dtype=torch.bfloat16),
        }
        shard2 = {ple_k: torch.randn(32, 64, dtype=torch.bfloat16)}
        for i in range(EXPECTED_MTP_KEY_COUNT):
            shard2[f"mtp.layers.0.dummy_{i}.weight"] = torch.randn(16, 16, dtype=torch.bfloat16)

        save_file(shard1, str(src / "model-00001-of-00002.safetensors"))
        save_file(shard2, str(src / "model-00002-of-00002.safetensors"))
        wm = {k: "model-00001-of-00002.safetensors" for k in shard1}
        wm.update({k: "model-00002-of-00002.safetensors" for k in shard2})
        (src / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}, indent=2),
            encoding="utf-8",
        )

        # Verify missing-MTP guard fails loudly
        src_nomtp = Path(td) / "src_nomtp"
        src_nomtp.mkdir()
        (src_nomtp / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        save_file(shard1, str(src_nomtp / "model-00001-of-00001.safetensors"))
        try:
            convert_checkpoint(src_nomtp, Path(td) / "dst_fail", allow_partial=True, quiet=True)
            raise AssertionError("Expected ValueError for missing mtp.* keys")
        except ValueError as exc:
            assert "mtp.* keys" in str(exc)

        # Run full conversion with 31/31 MTP keys
        summary = convert_checkpoint(src, dst, workers=2, allow_partial=True, quiet=True)
        assert summary["tensors_quantized"] == 1
        assert summary["mtp_keys_verified"] == EXPECTED_MTP_KEY_COUNT
        assert summary["shards_quantized"] == 1 and summary["shards_unchanged"] == 1
        assert (dst / "tokenizer_config.json").is_file()

        out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
        qc = out_cfg["quantization_config"]
        assert qc["quant_method"] == "fp8" and qc["fmt"] == "e4m3"
        assert qc["weight_block_size"] == [128, 128]
        skip_list = qc["modules_to_not_convert"]
        assert "model.language_model.layers.0" in skip_list
        assert "model.language_model.layers.4.self_attn" in skip_list
        assert "mtp" in skip_list
        assert "model.language_model.layers.4.mlp.experts" not in skip_list

        out_idx = json.loads((dst / "model.safetensors.index.json").read_text(encoding="utf-8"))
        assert f"{mid_k}_scale_inv" in out_idx["weight_map"]
        assert f"{edge_k}_scale_inv" not in out_idx["weight_map"]

        with safe_open(str(dst / "model-00001-of-00002.safetensors"), framework="pt", device="cpu") as f:
            got_q = f.get_tensor(mid_k)
            got_s = f.get_tensor(f"{mid_k}_scale_inv")
            got_edge = f.get_tensor(edge_k)
            got_attn = f.get_tensor(attn_k)
            assert got_q.dtype == torch.float8_e4m3fn
            assert got_s.dtype == torch.float32
            assert float((got_q.float() - q1.float()).abs().max().item()) == 0.0
            assert got_edge.dtype == torch.bfloat16 and torch.equal(got_edge, w_orig)
            assert got_attn.dtype == torch.bfloat16

        with safe_open(str(dst / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as f:
            assert f.get_tensor(ple_k).dtype == torch.bfloat16
            assert sum(1 for k in f.keys() if k.startswith("mtp.")) == EXPECTED_MTP_KEY_COUNT

    res = {
        "self_test": "PASS",
        "scale_max_diff": scale_max_diff,
        "fp8_bf16_fp8_max_diff": fp8_roundtrip_max_diff,
        "scale_roundtrip_max_rel_diff": round(scale_roundtrip_rel, 6),
        "mtp_guard_tested": True,
        "checkpoint_conversion_tested": True,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert Qwen4-35B-A3B BF16+MTP checkpoint to mid-32 blockwise [128,128] FP8+MTP."
    )
    ap.add_argument("--src-dir", type=Path, help="Input BF16+MTP checkpoint directory")
    ap.add_argument("--dst-dir", type=Path, help="Output mid32-fp8-mtp directory")
    ap.add_argument("--layer-lo", type=int, default=4, help="First quantized MoE layer (default: 4)")
    ap.add_argument("--layer-hi", type=int, default=35, help="Last quantized MoE layer (default: 35)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel CPU shard workers (default: 4)")
    ap.add_argument("--device", default="cpu", help="Quantization device: cpu or cuda:0 (default: cpu)")
    ap.add_argument(
        "--hardlink-unchanged",
        action="store_true",
        help="Hardlink unchanged shards (e.g. 38 GiB PLE shard) instead of copying",
    )
    ap.add_argument(
        "--allow-no-mtp",
        action="store_true",
        help="Allow conversion even if fewer than 31 mtp.* keys exist",
    )
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow checkpoints with != 64 mid-32 expert tensors (e.g. synthetic tests)",
    )
    ap.add_argument("--self-test", action="store_true", help="Run synthetic verification tests and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0
    if not args.src_dir or not args.dst_dir:
        ap.error("--src-dir and --dst-dir are required unless --self-test is set")

    convert_checkpoint(
        args.src_dir,
        args.dst_dir,
        layer_lo=args.layer_lo,
        layer_hi=args.layer_hi,
        workers=args.workers,
        device=args.device,
        hardlink_unchanged=args.hardlink_unchanged,
        allow_no_mtp=args.allow_no_mtp,
        allow_partial=args.allow_partial,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
