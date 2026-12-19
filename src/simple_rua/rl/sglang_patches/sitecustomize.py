"""SGLang patches for rollouts and evaluation, loaded through Python's ``sitecustomize`` hook.

``scripts/train/rollout_node.sh`` and ``serving/sglang/launch.sh`` put this folder first on
``PYTHONPATH`` of every SGLang server process, so Python imports this module at start-up. Each patch is opt-in through an environment
variable and does nothing when the variable is unset or the patched SGLang symbol does not exist.

Switches read here (the rollout launcher sets all three to ``1``, as in the release run):

``SIMPLE_RUA_MM_PREFIX_SHARE=1``
    Safe multimodal prefix-cache sharing for multi-turn VLM rollouts.
    SGLang's ``Req.bind_multimodal_cache_namespace()`` hashes ALL mm_items in a request into
    ``self.cache_salt`` to protect hypothetical 1-token media spans whose single pad sentinel
    cannot hold a full 248-bit digest. For Qwen4-VL (where every image span is 64..1024
    tokens and ``padding_sequence()`` embeds all 4 x 62-bit = 248-bit SHA256 sentinels
    directly into ``origin_input_ids`` / ``fill_ids``), binding ``cache_salt`` to the full image
    tuple destroys cross-turn Radix+Mamba KV caching whenever a new observation image is
    appended (``[img1]`` -> ``[img1, img2]``, dropping cache hit rate from ~95% to 0%).
    When EVERY mm_item carries a full 4-sentinel 248-bit ``pad_values`` digest AND every
    offset span has length >= 4 (so all 248 bits are embedded verbatim in the Radix keys),
    this patch preserves ``self._user_cache_salt`` instead of isolating by full tuple.

``SIMPLE_RUA_KEEP_PLE_BF16=1``
    Keep the per-layer-embedding (PLE) table in BF16 on hybrid FP8-MoE checkpoints whose PLE
    table is BF16 (SGLang's ``qwen4_exp`` would otherwise quantize it to FP8, which raised the
    rollout/trainer KL).

``SIMPLE_RUA_FP8_RELOAD_SAFE=1``
    Make FP8 post-load processing idempotent so repeated ``/update_weights_from_disk`` hot-syncs
    into a block-FP8 rollout checkpoint do not re-quantize already-FP8 layers.

Switches the rollout launcher also sets but that are read by the Qwen4-capable SGLang build itself
(not by this module): ``SGLANG_H6_SHARED_PLE_SHM`` (share the frozen PLE table between the servers of
one node through shared memory), ``SGLANG_H6_CPU_MM_PREPROCESS`` (image preprocessing on CPU workers),
``SGLANG_H6_PLE_MODEL_PATH`` (checkpoint the shared PLE table is read from), ``SGLANG_VLM_CACHE_SIZE_MB``.
"""
from __future__ import annotations

import os


def _safe_bind_mm_namespace_impl(req, orig) -> None:
    """Skip tuple-level cache_salt binding ONLY when every mm_item's >=4-token pad_values
    are verified verbatim inside `req.origin_input_ids` at every recorded offset span."""
    mm = getattr(req, "multimodal_inputs", None)
    mm_items = getattr(mm, "mm_items", None) if mm is not None else None
    if mm_items and hasattr(req, "_user_cache_salt"):
        origin_ids = getattr(req, "origin_input_ids", None)
        all_wide = origin_ids is not None
        if all_wide:
            try:
                n_origin = len(origin_ids)
                for item in mm_items:
                    pvals = getattr(item, "pad_values", None)
                    offs = getattr(item, "offsets", None)
                    if pvals is None or offs is None:
                        all_wide = False
                        break
                    pvals_list = [int(x) for x in pvals]
                    plen = len(pvals_list)
                    offs_list = list(offs)
                    if plen < 4 or not offs_list:
                        all_wide = False
                        break
                    for start, end in offs_list:
                        s_i = int(start)
                        e_i = int(end)
                        # SGLang item.offsets are inclusive (start, end), so span length is (end - start + 1).
                        if (
                            s_i < 0
                            or e_i < s_i
                            or e_i > n_origin
                            or (e_i - s_i + 1) < plen
                            or (s_i + plen) > n_origin
                            or [int(x) for x in origin_ids[s_i : s_i + plen]] != pvals_list
                        ):
                            all_wide = False
                            break
                    if not all_wide:
                        break
            except Exception:
                all_wide = False
        if all_wide:
            # Preserve user cache_salt (None by default) so multi-turn image-appending
            # prefixes share Radix+Mamba KV entries via embedded 248-bit wide pad tokens.
            req.cache_salt = req._user_cache_salt
            return
    orig(req)


def _install() -> None:
    try:
        from sglang.srt.managers.schedule_batch import Req
    except Exception:
        return
    orig = getattr(Req, "bind_multimodal_cache_namespace", None)
    if orig is None or getattr(orig, "_srua_mm_prefix_patched", False):
        return

    def _safe_bind_multimodal_cache_namespace(self) -> None:
        _safe_bind_mm_namespace_impl(self, orig)

    _safe_bind_multimodal_cache_namespace._srua_mm_prefix_patched = True  # type: ignore[attr-defined]
    Req.bind_multimodal_cache_namespace = _safe_bind_multimodal_cache_namespace


def _install_keep_ple_bf16() -> None:
    """Prevent SGLang qwen4_exp from quantizing PLE embedding table to FP8 on
    hybrid FP8-MoE checkpoints whose PLE table is BF16 (avoids a large rollout/trainer KL regression).

    Activated ONLY when SIMPLE_RUA_KEEP_PLE_BF16=1.
    """
    try:
        import sglang.srt.models.qwen4_exp as _q4
    except Exception:
        return
    orig = getattr(_q4, "_ple_table_is_fp8", None)
    if orig is not None and getattr(orig, "_srua_ple_bf16_patched", False):
        return

    def _ple_keep_bf16(config, quant_config, prefix):
        return getattr(config, "ple_embedding_dtype", None) == "float8_e4m3fn"

    _ple_keep_bf16._srua_ple_bf16_patched = True  # type: ignore[attr-defined]
    _q4._ple_table_is_fp8 = _ple_keep_bf16


def _install_fp8_reload_safe() -> None:
    """Make FP8 post-load idempotent for frozen FP8 layers during partial BF16 hot-sync.

    Activated ONLY when SIMPLE_RUA_FP8_RELOAD_SAFE=1.
    Handles BOTH:
      1. Pre-quantized block-quant FP8 MoE checkpoints (e.g. the mid-32-expert FP8 rollout checkpoint):
         makes `Fp8MoEMethod.process_weights_after_loading_block_quant` idempotent across
         repeated `/update_weights_from_disk` calls.
      2. Online (non-block-quant) FP8 mode (`--quantization fp8` + ignored layers):
         skips re-quantizing already-FP8 `Fp8LinearMethod` / `Fp8MoEMethod` weights.
    """
    try:
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod, Fp8MoEMethod
    except Exception:
        return

    orig_bq = getattr(Fp8MoEMethod, "process_weights_after_loading_block_quant", None)
    if orig_bq is not None and not getattr(orig_bq, "_srua_bq_idem", False):
        def _safe_bq(self, layer):
            if getattr(layer, "_srua_bq_postprocessed", False):
                return
            res = orig_bq(self, layer)
            layer._srua_bq_postprocessed = True
            return res

        _safe_bq._srua_bq_idem = True  # type: ignore[attr-defined]
        Fp8MoEMethod.process_weights_after_loading_block_quant = _safe_bq

    try:
        from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
    except Exception:
        return

    orig_lin = getattr(Fp8LinearMethod, "process_weights_after_loading", None)
    if orig_lin is not None and not getattr(orig_lin, "_srua_fp8_reload_patched", False):
        def _safe_fp8_linear_postprocess(self, layer):
            if (
                not self.block_quant
                and not self.is_checkpoint_fp8_serialized
                and getattr(layer, "weight", None) is not None
                and layer.weight.dtype == fp8_dtype
            ):
                return
            return orig_lin(self, layer)

        _safe_fp8_linear_postprocess._srua_fp8_reload_patched = True  # type: ignore[attr-defined]
        Fp8LinearMethod.process_weights_after_loading = _safe_fp8_linear_postprocess

    orig_moe = getattr(Fp8MoEMethod, "process_weights_after_loading", None)
    if orig_moe is not None and not getattr(orig_moe, "_srua_fp8_reload_patched", False):
        def _safe_fp8_moe_postprocess(self, layer):
            if (
                not self.block_quant
                and not self.quant_config.is_checkpoint_fp8_serialized
                and getattr(layer, "w13_weight", None) is not None
                and layer.w13_weight.dtype == fp8_dtype
            ):
                return
            return orig_moe(self, layer)

        _safe_fp8_moe_postprocess._srua_fp8_reload_patched = True  # type: ignore[attr-defined]
        Fp8MoEMethod.process_weights_after_loading = _safe_fp8_moe_postprocess


if os.environ.get("SIMPLE_RUA_MM_PREFIX_SHARE") == "1":
    _install()

if os.environ.get("SIMPLE_RUA_KEEP_PLE_BF16") == "1":
    _install_keep_ple_bf16()

if os.environ.get("SIMPLE_RUA_FP8_RELOAD_SAFE") == "1":
    _install_fp8_reload_safe()
