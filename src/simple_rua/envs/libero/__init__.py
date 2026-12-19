"""LIBERO, LIBERO-PRO and LIBERO-Plus.

  adapter          ``LiberoAdapter``: simulator, cameras, guarded arm motion, judge-only audit
  warm_sim_server  a simulator kept alive in its own process, served over a Unix socket
  warm_sim_pool    starts and hands out warm simulator servers (optional; episodes run in-process without it)
  strict_probe     judge-side physics probe and the 10-step settle
  eval_strict      the frozen strict verdict and episode validity
  judge_trace      per-call judge rows (judge_trace.jsonl), never shown to the model
  libero_plus      LIBERO-Plus import, task metadata, sensor noise and robot-init perturbation
  hexashell        vendored subset of HexaShell (Apache-2.0): LIBERO simulator wrapper and arm control
"""
