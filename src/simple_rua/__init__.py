"""Simple-RUA: a robot-use agent, a vision-language model that operates a robot through tool calls.

Packages:
  harness     the tools: tool contract, tool server, geometry, agent loop, one-episode runner
  perception  SAM3 HTTP client, depth cleaning, set-of-mark pictures
  envs        simulator adapters (LIBERO, LIBERO-PRO, LIBERO-Plus) and the judge-side success check
  eval        manifest runner and scorers (native = Flag, strict, Settled)
  rl          RUPO (Robot-Use Policy Optimization), the training code
"""

__version__ = "0.1.0"
