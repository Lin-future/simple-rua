"""Tools report facts. The model decides.

The tools a vision-language model operates the robot with, one OpenAI-style chat request per turn: observe (perceive,
locate, zoom), act (move_to, move_by, gripper, home, wait) and stop (finish).  They only measure and execute, with
signals a real robot has, and hold no skill, planner or success check; every action returns a receipt.

Layers: ``simple_rua.envs`` (simulator adapter) -> ``simple_rua.perception`` / ``harness.geom`` (what the tools
measure and how the arm moves) -> ``harness.tools`` (tool server and backends) -> ``harness.loop`` (agent loop,
model client, episode writer).  ``harness.episode`` runs one episode.
"""

#: version of the tools (recorded in run_config.json as ``harness_version``)
HARNESS_VERSION = "1.0"
__version__ = HARNESS_VERSION
