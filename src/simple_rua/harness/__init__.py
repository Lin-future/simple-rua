"""The Simple-RUA harness: nine tools (perceive, zoom, locate, move_to, move_by, gripper, home, wait, finish) served to a
vision-language model, one OpenAI-style chat request per turn.

Layers: ``simple_rua.envs`` (simulator adapter) -> ``simple_rua.perception`` / ``harness.geom`` (what the tools
measure and how the arm moves) -> ``harness.tools`` (tool server and backends) -> ``harness.loop`` (agent loop,
model client, episode writer).  ``harness.episode`` runs one episode.
"""

#: version of the 9-tool harness (recorded in run_config.json as ``harness_version``)
HARNESS_VERSION = "1.0"
__version__ = HARNESS_VERSION
