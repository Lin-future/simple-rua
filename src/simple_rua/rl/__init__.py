"""RUPO: the reinforcement-learning recipe that trained Simple-RUA.

Modules:
  orchestrator   rollout scheduling (GRESO curriculum, carry-over buffer) and step dispatch
  dataset        episode loading, rewards and per-token advantages for one training step
  reward         progress-potential reward (``progress`` = stage C rules, ``progress_stage_ab`` = stages A/B) and the
                 index of every reward / advantage term
  algo           carry-over buffer, entropy guard, loss options, judge-snapshot helpers
  actor          resident FSDP2 trainer (Qwen4-35B-A3B, full MoE, CPU AdamW)
  rollout        TITO proxy in front of SGLang, weight sync client, remote episode worker
  transport      how the orchestrator, trainer and rollout servers exchange files
  sglang_patches training-time SGLang shim
  config         recipe YAML -> per-stage, per-role environment for scripts/train/*.sh
  ckpt           checkpoint listing and weights-only hand-off between stages
"""
