<div align="center">

<img src="assets/readme/hero.webp" alt="Simple-RUA. Tools report facts, the model decides. No demonstrations, no scripted skills. A humanoid robot opens a drawer." width="100%">

<p>
<b>Yuhuai Li</b><sup>1</sup> · <b>Mingxiao Li</b><sup>2</sup> · <b>Haoyuan Li</b><sup>3</sup> · <b>Wei Huang</b><sup>1</sup> · <b>Jiehong Lin</b><sup>1</sup> · <b>Yuxi Wei</b><sup>1</sup> · <b>Xiaojuan Qi</b><sup>1,✉</sup><br>
<sup>1</sup>The University of Hong Kong &nbsp; <sup>2</sup>Horizon Robotics &nbsp; <sup>3</sup>Zhejiang University &nbsp; <sup>✉</sup>Corresponding author
</p>

<a href="https://lin-future.github.io/simple-rua/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-f2c14e?style=flat"></a>
<a href="https://huggingface.co/OneTN/Simple-RUA"><img alt="Weights" src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-OneTN%2FSimple--RUA-ffd21e?style=flat"></a>
<img alt="Report: coming soon" src="https://img.shields.io/badge/Report-coming_soon-9a948a?style=flat">
<a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-4c8a3f?style=flat"></a>

</div>

**Simple-RUA** turns a general vision-language model into a robot-use agent with reinforcement learning alone. We trained [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on 40 simulated LIBERO tasks for 82 H100-hours, with no SFT, no demonstrations and no robot data. The model looks through two cameras, thinks in plain text and calls one of nine general tools per turn. It now drives a real humanoid it has never seen, thinks half as much as before, and keeps its general skills.

This repository holds everything behind those numbers: the agent harness, RU-Harness (system prompt, tools, perception, settled-success check), the LIBERO, LIBERO-PRO and LIBERO-Plus evaluation with the exact episode lists, and the RUPO training code with the three-stage recipe that produced the released weights.

<div align="center">

| **82** | **0** | **−50%** | **3 / 3** |
|:---:|:---:|:---:|:---:|
| H100-hours of RL, end to end | SFT samples or demonstrations | thinking tokens on robot tasks | real-robot tasks solved zero-shot |

</div>

<p align="center">
<img src="assets/readme/drawer.webp" alt="Animation: Simple-RUA on a real Unitree G1-D opens a drawer, puts a green block in and closes it, in 84 turns. The tools' measurements are drawn on the video, next to the model's calls and its own words" width="100%">
<br><sub>One 11-minute run on a real Unitree G1-D, zero-shot, as a time-lapse without the thinking pauses. The clock shows real time; calls, tool replies and quotes come from the run's log.</sub>
</p>

<p align="center">
<img src="assets/readme/tasks.webp" alt="Three more real-robot runs: stacking two blocks on a plate, sorting two blocks into bins, writing CVMI on a whiteboard" width="100%">
<br><sub>Three more zero-shot runs on the same robot. Time-lapse; the speed-up is shown on each clip.</sub>
</p>

## News

- **2026-12-18**: weights ([OneTN/Simple-RUA](https://huggingface.co/OneTN/Simple-RUA)), RU-Harness, evaluation and RUPO training code released. Technical report coming soon.

## Highlights

- **Zero-shot sim-to-real.** Trained only on a simulated Franka arm, Simple-RUA drives a real Unitree G1-D it has never seen. In a head-to-head on three real tasks (drawer, stacking, two bins) it completes all three; Fast-RUA completes one and PEAR none.
- **RU-Harness: tools report facts, the model decides.** Nine tools in one plain chat with standard tool calls, one action a turn, one line of facts back. The same calls drive a Franka arm, a two-arm robot and a real G1-D, and with this harness alone the base model already succeeds in 47.5% of LIBERO episodes.
- **Half the thinking.** RL halves the base model's tokens per episode on all three LIBERO suites while success rises 22 to 30 points. It uses 41 to 53% fewer tokens than PEAR and succeeds 14 to 17 points more often.
- **Successes that hold.** A win counts only if the goal still holds after the hand lets go and the scene stays still for 10 steps, and saying "done" too early costs reward. The model learns to check before it stops: 97% of its flagged LIBERO successes still hold after 10 still steps, against 72% for PEAR.
- **Cheap.** The whole RL run took 32 H20 GPUs for 17.2 hours (≈ 82 H100-hours), 8× to 610× less than other robot-use agents report.
- **General skills kept.** Math, spatial and agent benchmarks stay at the base model's level, and math and spatial answers use 27% fewer tokens.

## Results

<p align="center"><img src="assets/readme/results.png" alt="Success on LIBERO, the only training suite, and on five suites outside training, for Qwen4-35B-A3B, PEAR, Fast-RUA and Simple-RUA; general, spatial and agentic scores before and after RL" width="100%">
<br><sub>Simple-RUA is trained on LIBERO only; the other five suites are zero-shot. Success is Settled, except RoboTwin 2.0 (flag). *Fast-RUA here is its SFT recipe on our base model; its own 27B release, trained with SFT and RL, is compared on the project page.</sub></p>

Each agent runs in its own interface on the same tasks. LIBERO suites use 10× the official step limit, and the simulator is paused while the model thinks. **Flag** is the simulator's success flag; **Settled** also requires the goal to still hold after 10 still steps at the end of the episode.

| Benchmark | Qwen4-35B-A3B (before RL) | **Simple-RUA** |
|---|:---:|:---:|
| ***Training simulator*** | | |
| LIBERO, 2,000 episodes · flag / Settled | 47.5 / 45.6 | **70.4 / 68.1** |
| ***Perturbed, never trained on*** | | |
| LIBERO-PRO, 1,590 episodes · flag / Settled | 44.1 / 42.2 | **67.2 / 64.2** |
| LIBERO-Plus, 280 episodes · flag / Settled | 34.6 / 33.9 | **65.7 / 63.9** |
| ***New simulators, official step limit*** | | |
| RoboTwin 2.0, 500 episodes · flag / Settled | 31.2 / 28.0 | **35.8 / 28.8** |
| RoboLab, 120 tasks · flag / Settled | 24.2 / 20.8 | **49.2 / 35.8** |
| RoboDojo, 42 two-arm tasks · flag / Settled | 4.8 / 4.8 | **11.9 / 11.9** |
| ***New robot, zero-shot*** | | |
| G1-D humanoid digital twin, 40 trials · flag / Settled | 0.0 / 0.0 | **50.0 / 32.5** |
| ***General ability, thinking on*** | | |
| General (GSM8K, IFEval) | 89.4 | **90.7** |
| Spatial understanding (7 benchmarks) | **78.4** | 78.1 |
| Agent (ALFWorld, BFCL-v4 ×2, WebShop, τ²-bench) | 71.6 | **73.2** |

| Thinking per episode | Qwen4-35B-A3B | **Simple-RUA** |
|---|:---:|:---:|
| LIBERO | 46.6K | **23.1K** (−50%) |
| LIBERO-PRO | 48.3K | **23.4K** (−52%) |
| LIBERO-Plus | 49.5K | **23.3K** (−53%) |
| 8 math and spatial benchmarks, per answer | 3,373 | **2,464** (−27%) |

**Not memorized.** LIBERO-2000 covers all 50 start states of each task, and RL practiced on 44 of them. On the 6 it never saw (240 episodes, [`episodes/heldout240.jsonl`](episodes/heldout240.jsonl)), Simple-RUA settles 68.3% of episodes, as often as on the start states it practiced on (68.1%); the base model settles 42.9%.

The [project page](https://lin-future.github.io/simple-rua/) compares Simple-RUA with Fast-RUA, PEAR and Neso on every benchmark.

## How it works

Two pieces: **RU-Harness** lets a vision-language model act through nine tools, and **RUPO** teaches it to use them, in simulation only.

<p align="center"><img src="assets/readme/loop.webp" alt="The same call, gripper(close), with two readings. At 0.0 cm the model reasons that it missed the handle and reopens; at 3.1 cm it reasons that the grip likely holds and pulls" width="100%">
<br><sub>The same call, two readings, two decisions (turns 46 and 53 of the drawer run).</sub></p>

### RU-Harness (Robot-Use Harness)

> **Tools report facts. The model decides.**

| Accurate information | Reliable actions | Honest failure | *The rest is learned* |
|---|---|---|---|
| measured, with ± error; never guessed | IK and the robot's own controller | fails fast, says why, status first | *the plan, the checks, when to stop* |

Because it stays this small, one set of calls drives three different robots, and RUPO learns the strategy. Positions are in centimeters, degrees and image points; there are no joint angles, robot-specific code, skills or task rules, and no tool says whether the task is done.

| Observe | Act | Stop |
|---|---|---|
| `perceive` · `locate` · `zoom` | `move_to` · `move_by` · `home` · `wait` · `gripper` | `finish` |

**Made for how LLMs call tools.** One plain chat with standard tool calls: serve a model with SGLang or vLLM and it plugs in.

- **One plain chat.** An episode is one standard chat-completions conversation with the nine tool schemas. There are no helper models, repair calls or hidden prompts: `transcript.json` is everything the model saw.
- **Append-only.** Nothing is edited, trimmed or reordered, and the model's thinking stays where it was written. Each request repeats the last one exactly and adds to it, so the server can reuse its prefix cache and RL trains on the exact tokens that were served.
- **Lenient in, strict out.** Arguments are read by type: `[1, 2, 3]`, `"[1, 2, 3]"` and `"1, 2, 3"` are the same list. A wrong call gets `BAD_ARGS`, which names the argument and the valid choices, and the robot does not move.
- **One action a turn.** Observe calls are free; at most one Act call runs per turn, so the model sees the result of every action before the next one. `finish` goes in a turn of its own.
- **Facts back, status first.** Every reply starts with a status (`DONE`, `BLOCKED`, `STOPPED`, `SLIPPED`, `IK_FAIL`, ...) and gives measured values with error estimates. Tool messages are text; the turn's images follow in one user message.
- **Honest by construction.** Tools see only what a real robot has: cameras, depth and its own joints. In simulation, a runtime guard raises an error if a tool reads object poses or the success check, and the judge runs only after the episode ends.

```python
# the loop, in short (src/simple_rua/harness/loop/agent_loop.py)
chat = [system(CONTRACT), user(task, camera_views, perceive())]
for turn in range(max_turns):
    reply = llm.chat(chat, tools=CONTRACT.tools)   # one request per turn
    chat.append(reply)                             # verbatim, thinking included
    if not reply.tool_calls:                       # allowed once, to plan
        chat.append(user("No action was taken.")); continue
    receipts = server.run_turn(reply.tool_calls)   # observe: any number; act: at most one
    chat += tool_messages(receipts) + [user(images)]
    if server.done: break                          # finish, or a budget ran out
reward = judge(scene)                              # simulation only; never enters the chat
```

The system prompt, the opening message and the nine schemas live in one frozen file, [`tool_contract.json`](src/simple_rua/harness/contract/tool_contract.json), and every episode records its hashes in `result.json`. To try another model, point RU-Harness at its server:

```bash
simple-rua run --task libero_goal_t3 --seed 11 --llm-url http://<host>:<port>/v1 --model <served model name>
```

### RUPO (Robot-Use Policy Optimization)

> **Wins must hold. Shorter wins score higher.**

Each RL step samples a group of tries on one scene. A try wins only if the goal still holds after the hand lets go and 10 still steps pass; saying "done" too early costs −0.30. Among wins, shorter ones score higher, and the update uses every token of every try, so a long failure is not averaged away.

<p align="center"><img src="assets/readme/rupo.webp" alt="RUPO at three levels. Trajectory: rarely solved problems get 12 rollouts, often solved ones 3. Turn: a slip costs the pulling turn 0.12 and the grasp before it 0.06. Token: tool-call tokens weigh three times as much as reasoning tokens" width="100%">
<br><sub>RUPO focuses training at three levels: the problems worth practicing, the turns that caused the outcome, and the tokens that move the robot.</sub></p>

<p align="center"><img src="assets/readme/training.png" alt="Left: LIBERO success against training time, 82 H100-equivalent GPU-hours for Simple-RUA and about 50,000 for PEAR. Right: over 120 RL steps, tokens per episode fall from 46.8K to 22.7K and the share of episodes cut off by a token limit falls from 44.5% to 0" width="100%">
<br><sub>Left: success on 400 LIBERO episodes (flag); PEAR's hours are the ones its paper reports, its curve is read from Fast-RUA's Figure 5a, and the evaluation settings differ. Right: the same 400 episodes at nine checkpoints.</sub></p>

## Getting started

A LIBERO evaluation needs three things running: the model behind an OpenAI-compatible endpoint, a SAM 3 segmentation service, and the simulators (CPU only).

### 1. Install

```bash
git clone https://github.com/Lin-future/simple-rua.git && cd simple-rua
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[libero]"
install/libero_pro/install.sh            # LIBERO + LIBERO-PRO at pinned commits, with assets and checks
install/libero_plus/install.sh           # optional: LIBERO-Plus (~10 GB of assets)
source ~/.cache/simple_rua/sim_env.sh    # written by the installers
```

Rendering is headless and runs on the CPU: OSMesa, as in our evaluations, or Mesa's EGL where Mesa is 25.1 or later (`SIMPLE_RUA_RENDER=mesa-egl`). [`install/README.md`](install/README.md) lists the system packages and what each `--check` tests.

### 2. Serve the model

The model server and the SAM 3 service stay in the foreground: start each in its own terminal.

```bash
serving/sglang/launch.sh --tp 2 --gpus 0,1      # BF16 on two 80 GB GPUs; --docker uses lmsysorg/sglang:qwen4
# with PyPI sglang 1.0.0 (the setup we re-ran heldout240 with), add: --qwen4exp --model <downloaded folder>
curl -s http://127.0.0.1:30000/v1/models         # -> "OneTN/Simple-RUA"
```

Simple-RUA has the architecture of Qwen4-35B-A3B. Engines with full Qwen4 support serve it as it is; PyPI SGLang 1.0.0 knows the architecture under an older name, and `--qwen4exp` serves a renamed view of the downloaded folder. [`serving/README.md`](serving/README.md) lists the engine versions, the settings of our runs, the vLLM alternative and an optional FP8 conversion.

### 3. Start SAM 3

```bash
services/sam3/install.sh
services/sam3/download_checkpoint.sh --accept-sam-license   # gated: needs HF access to facebook/sam3
services/sam3/launch.sh --gpus 2 --workers-per-gpu 2         # a GPU the model server does not use; prints SIMPLE_RUA_SAM3_URL
```

### 4. Run an episode

```bash
simple-rua check-env                                   # packages, simulator, model endpoint, SAM 3
simple-rua run --task libero_goal_t3 --seed 11         # one episode with the released settings
```

Each episode folder holds `result.json` (outcome, turns, tokens), `strict_audit.json` (the settled check), `transcript.json` (everything the model saw and said) and the pictures it was shown.

## Reproducing the LIBERO results

The episode lists are in [`episodes/`](episodes/), and every run uses the released settings in [`src/simple_rua/presets.py`](src/simple_rua/presets.py): thinking on, temperature 1.0, top_p 0.95, top_k 20, up to 16,384 tokens per reply, 10× the official step limit.

```bash
simple-rua eval episodes/libero2000.jsonl --out runs/libero2000 --workers 15   # resumable; ~15 per model server
simple-rua score episodes/libero2000.jsonl runs/libero2000                    # Native (= flag) / Settled, tokens
```

| Manifest | Episodes | Simple-RUA flag / Settled | Base model flag / Settled |
|---|:---:|:---:|:---:|
| `libero2000.jsonl`: LIBERO Spatial, Object, Goal, Long × 50 start states | 2,000 | 70.4 / 68.1 | 47.5 / 45.6 |
| `liberopro1590.jsonl`: LIBERO-PRO perturbations | 1,590 | 67.2 / 64.2 | 44.1 / 42.2 |
| `liberoplus280.jsonl`: LIBERO-Plus perturbations | 280 | 65.7 / 63.9 | 34.6 / 33.9 |
| `heldout240.jsonl`: the 6 start states RL never practiced on | 240 | 71.3 / 68.3 | 45.0 / 42.9 |

Episodes are sampled at temperature 1.0, so a rerun lands within a few points of these numbers. We checked this with the code in this repository: a fresh run of `heldout240.jsonl` on two H100s (BF16 weights from the Hub, PyPI SGLang 1.0.0 with `--qwen4exp`, CPU rendering) scored **72.1 / 69.6**, all 240 episodes valid. The simulator is paused while the model thinks, so serving speed matters only through the 30-minute wall-clock budget per episode: keep about 15 episodes per model server, and give `--llm-url` several times to spread them over more servers.

## Training (RUPO)

The released weights come from 120 RL steps in three stages, all from the base model, with no SFT. [`configs/rupo.yaml`](configs/rupo.yaml) holds every value of every stage; `python -m simple_rua.rl.config diff` prints what changes between them.

| Stage | Steps | What changes |
|---|:---:|---|
| A | 1–90 | constant LR 1.5e-6, progress shaping over 45 turns, false-finish penalty |
| B | 91–100 | cosine LR from 1e-6, tighter entropy guard and gradient clip |
| C | 101–120 | grasp-quality terms (clean, empty, slipped, wrong object), larger camera views, longer budgets |

```bash
# on every node of a 4-node x 8-GPU cluster (2 train + 2 rollout nodes), rollout nodes first
scripts/train/run_release_recipe.sh --role rollout --node-rank 0 --hosts hosts.txt --root /shared/rupo
scripts/train/run_release_recipe.sh --role train   --node-rank 0 --hosts hosts.txt --root /shared/rupo
```

Training needs a Qwen4-capable SGLang build for the rollouts (`SGLANG_PYTHON`), `pip install -e ".[train]"` on the train nodes, a directory every node mounts, and in the environment `TRAIN_MODEL_PATH` (the BF16 base model) and `ROLLOUT_MODEL_PATH` (the checkpoint SGLang serves for rollouts; we used its FP8 conversion, [`serving/fp8`](serving/fp8)), `SIMPLE_RUA_SGLANG_ADMIN_KEY` (any secret, for weight updates) and on the rollout master `EXTERNAL_SAM3_URLS`. The trainer is FSDP2 with full-parameter updates and a CPU optimizer; the scripts' headers and [`configs/topology/`](configs/topology/) document the roles, hosts file and memory needs. The reward and advantage code was checked against the original training code: on synthetic batches of stages A and C it gives the same rewards, advantages, token weights and loss masks, value for value ([`tests/rl/test_rupo_parity.py`](tests/rl/test_rupo_parity.py)).

## Repository layout

```
src/simple_rua/
  harness/        system prompt and tool contract, the nine tools, geometry, the agent loop, one-episode entry point
  perception/     SAM 3 masks to cleaned 3-D object points, numbered mask overlays for perceive
  envs/libero/    LIBERO / LIBERO-PRO / LIBERO-Plus adapter, warm simulator pool, settled-success check
  eval/           manifest runner, scoring (flag / Settled), aggregation
  rl/             RUPO: orchestrator, rollout proxy, FSDP2 actor, rewards, advantage and loss options
configs/          RUPO recipe (three stages), cluster topologies, the 40-task training pool
episodes/         evaluation manifests (LIBERO-2000, LIBERO-PRO-1590, LIBERO-Plus-280, held-out-240)
serving/          SGLang and vLLM launchers, BF16 to FP8 conversion
services/sam3/    SAM 3 segmentation service, installer, checkpoint download
install/          simulator installers and checks
third_party/      upstream pins and our patches (LIBERO, LIBERO-Plus and SAM 3 are downloaded, not included)
scripts/train/    multi-node training launchers
tests/            CPU tests for the harness, scoring and RUPO
```

```bash
pip install -e ".[dev]" && pytest -q --ignore=tests/rl                          # harness, evaluation, scoring
pip install torch safetensors orjson && OMP_NUM_THREADS=1 pytest -q tests/rl     # RUPO (CPU torch is enough)
```

## Citation

```bibtex
@misc{li2026simplerua,
  title  = {{Simple-RUA}: Efficiently Adapting Generalist Models for Robot-Use via {RL}},
  author = {Li, Yuhuai and Li, Mingxiao and Li, Haoyuan and Huang, Wei and Lin, Jiehong and Wei, Yuxi and Qi, Xiaojuan},
  year   = {2026},
  url    = {https://lin-future.github.io/simple-rua}
}
```

## License and acknowledgements

The code is released under the [Apache 2.0 license](LICENSE); the weights follow the license of their base model, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Third-party code and services, and their licences, are listed in [NOTICE](NOTICE). SAM 3 is used under Meta's SAM License and is downloaded separately.

We thank the Qwen team for the base model, the authors of [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) for the benchmarks, [RLinf](https://github.com/RLinf) for the robosuite 1.5 ports, Meta for [SAM 3](https://github.com/facebookresearch/sam3), and [HexaShell](https://github.com/HexaFuture/HexaShell), whose LIBERO simulator wrapper and arm controller (vendored in `src/simple_rua/envs/libero/hexashell/`) and SAM 3 server we reuse.
