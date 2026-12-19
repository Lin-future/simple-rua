# Installing the simulators

Simple-RUA is evaluated in LIBERO, LIBERO-PRO and LIBERO-Plus, all on robosuite 1.5.2 and MuJoCo
3.3.0, at pinned upstream commits. Nothing from those projects is copied into this repository: the
scripts below clone them, apply the patches in `third_party/<name>/patches/` and download their
assets. Each script works in the active Python venv (or creates `<repo>/.venv`; `--venv DIR` picks
another), takes `--dry-run` and `--help`, and ends with its `--check`.

| target | command | installs | disk | check |
|---|---|---|---|---|
| LIBERO | `install/libero/install.sh` | the same as LIBERO-PRO below: Simple-RUA loads the four LIBERO suites through the LIBERO-PRO package, whose copies of their BDDL and init files are byte-identical to LIBERO's | as below | `install/libero/install.sh --check` |
| LIBERO-PRO | `install/libero_pro/install.sh` | simulator stack (`constraints-sim.txt`), torch 2.7.1 CPU, `RLinf/LIBERO` @ `a8323074` (import `libero`), `RLinf/LIBERO-PRO` @ `d1e11fb1` (import `liberopro`) with its assets and three task fixes | ~3 GB: checkouts 0.95 GB (617 MB of it assets) + venv ~2 GB | `install/libero_pro/install.sh --check` |
| LIBERO-Plus | `install/libero_plus/install.sh` (after LIBERO-PRO, same venv) | `sylvestf/LIBERO-plus` @ `4976dc30` as a patched checkout (not pip-installed: its package is also named `libero`), assets.zip from `Sylvest/LIBERO-plus` @ `dd2bd61b` | ~10 GB (9.5 GB of assets in 457k files); 16 GB free while unpacking | `install/libero_plus/install.sh --check` |
| SAM 3 service | `services/sam3/install.sh` | its own venv with CUDA torch; see `services/sam3/README.md` | ~6 GB venv + 3.5 GB checkpoint | `services/sam3/install.sh --check` |

Checkouts go to `$SIMPLE_RUA_HOME/src` (default `~/.cache/simple_rua/src`). The scripts write
`$SIMPLE_RUA_HOME/sim_env.sh`, which sets `LIBERO_CONFIG_PATH` (LIBERO-PRO's path file, kept out of
`~/.liberopro`) and `SIMPLE_RUA_LIBERO_PLUS_ROOT`; `source` it before running the evaluation.
Pins, licences and the reasons for each patch are in `third_party/*/UPSTREAM`.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[libero]"                  # the Simple-RUA package (see the top-level README)
install/libero_pro/install.sh               # LIBERO + LIBERO-PRO
install/libero_plus/install.sh              # optional: LIBERO-Plus
source ~/.cache/simple_rua/sim_env.sh
```

## What `--check` does

`install/lib/check_sim.py` prints the versions of Python, MuJoCo, robosuite, numpy, torch, gym,
bddl, PyOpenGL and the LIBERO packages; imports `libero` and `liberopro`; lists the suites and
checks that every task has init states (for LIBERO-PRO: the 4 LIBERO and 16 LIBERO-PRO suites,
where only `libero_10_object` task 4 is empty upstream and is left out of the evaluation); then
builds `libero_spatial` task 0 and renders one 256x256 frame headless, in a child process per
backend: EGL (GPU) first, then OSMesa (CPU). It passes when one backend gives a non-blank frame.
`--backend egl|osmesa` tests one backend; `python install/lib/check_sim.py --save frame.png`
keeps the picture.

## System packages for headless rendering

MuJoCo renders without a display through EGL (NVIDIA GPU) or OSMesa (CPU, slower; the reported
evaluations used OSMesa so that rendering needed no GPU). On Ubuntu 22.04 / 24.04:

```bash
sudo apt-get install -y git curl unzip libgl1 libglvnd0 libegl1 libgles2 \
    libosmesa6 libgl1-mesa-dri libglx-mesa0 libexpat1 libfontconfig1
```

- **EGL** also needs the NVIDIA driver's EGL library (`libEGL_nvidia.so.0`, part of the driver).
  In Docker, start the container with `--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all` (the default
  `compute,utility` leaves out the graphics libraries). `MUJOCO_EGL_DEVICE_ID` picks the GPU.
- **OSMesa** needs only `libosmesa6`; set `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` and keep
  `OMP_NUM_THREADS=1` for many parallel simulators.
- **Mesa EGL on the CPU** replaces OSMesa where Mesa is 25.1 or later (those releases no longer ship
  OSMesa; the rasterizer is the same llvmpipe). Tell the evaluation to use it and where Mesa is:

  ```bash
  export SIMPLE_RUA_RENDER=mesa-egl
  export SIMPLE_RUA_EGL_ENV=$PWD/mesa-egl.json   # optional with a system Mesa and no NVIDIA EGL vendor file
  # mesa-egl.json: {"LD_LIBRARY_PATH": "/opt/mesa/lib",
  #                 "__EGL_VENDOR_LIBRARY_FILENAMES": "/opt/mesa/share/glvnd/egl_vendor.d/50_mesa.json"}
  ```

  `simple-rua run`, `simple-rua eval` and the warm simulator pool (`warm_sim_pool`, which RL
  training's rollouts use) then render with `MUJOCO_GL=egl` on Mesa's llvmpipe device.
  `install/lib/check_sim.py --backend egl` tests the same setup. We ran the 240 held-out episodes
  this way.
- Other distributions: the Mesa OSMesa package (`mesa-libOSMesa` on RHEL/Fedora) and the glvnd
  EGL loader (`libglvnd-egl`).

## Notes

- Python 3.11 is what the reported runs used; the installers were also run end to end with 3.12 (imports, all suites, one rendered frame). 3.10 should work; 3.13 does not (numpy 1.26.4).
- The LIBERO-PRO task fixes (`third_party/libero_pro/patches/`) give three task-perturbation tasks
  the goal syntax and init states they lack upstream; without them (`--no-task-fixes`) those 30 of
  the 1590 LIBERO-PRO episodes cannot start.
- LIBERO-Plus's code has no licence file (its asset dataset says MIT); it is therefore only
  downloaded from its authors, never redistributed here.
- robosuite pulls in `opencv-python`; if your environment also has `opencv-python-headless`,
  both provide `cv2` and the one installed last wins (either works for Simple-RUA).
