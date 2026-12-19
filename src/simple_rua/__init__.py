"""Simple-RUA: a robot-use agent (a vision-language model driving a 9-tool harness) for LIBERO benchmarks.

Packages:
  harness     the 9-tool harness: tool contract, tool server, agent loop, geometry, one-episode runner
  perception  SAM3 HTTP client, depth cleaning, set-of-mark pictures
  envs        simulator adapters (LIBERO, LIBERO-PRO, LIBERO-Plus) and the judge-side strict probe
  eval        manifest runner and scorers (native, strict, Settled)
"""

__version__ = "0.1.0"
