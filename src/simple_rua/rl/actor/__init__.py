"""RUPO trainer: FSDP2 full-parameter actor for Qwen4-35B-A3B and its custom kernels.

  fsdp2_actor      resident trainer process (``torchrun --module simple_rua.rl.actor.fsdp2_actor``)
  qsa_sparse_attn  Triton sparse-QSA attention forward + backward (``--attn-implementation qsa_sparse_triton``)
  fast_kernels     fused Triton / compile kernels for the QSA indexer, hyper-connections, MoE and GDN (``--fast-kernels``)

Submodules import torch, Triton and transformers; nothing is imported here.
"""
