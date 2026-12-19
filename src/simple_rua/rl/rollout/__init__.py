"""Rollout-side services of RUPO training.

  tito_proxy        OpenAI-compatible proxy in front of the SGLang servers: token-in/token-out multi-turn
                    splicing, Qwen4 reasoning/tool-call parsing, RL trace + image recording, per-episode
                    completion budgets (``python -m simple_rua.rl.rollout.tito_proxy``)
  ep_worker_daemon  HTTP daemon that runs episodes on extra nodes next to a warm simulator pool
                    (``python -m simple_rua.rl.rollout.ep_worker_daemon``)
  sglang_sync       hot-loads exported weights into every SGLang server and bumps the proxy's policy
                    version (``python -m simple_rua.rl.rollout.sglang_sync``)
"""
