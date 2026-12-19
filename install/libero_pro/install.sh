#!/usr/bin/env bash
# Install LIBERO-PRO (import name `liberopro`) and LIBERO (import name `libero`) on robosuite 1.5,
# at the commits Simple-RUA was evaluated with, into a Python venv. See install/README.md.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source-path=SCRIPTDIR source=../lib/common.sh
source "$HERE/../lib/common.sh"
TP="$SR_REPO_ROOT/third_party"

LIBERO_URL="https://github.com/RLinf/LIBERO.git"
LIBERO_COMMIT="a8323074d93a09e32bd898630a70531b1f51bc77"
LIBERO_PRO_URL="https://github.com/RLinf/LIBERO-PRO.git"
LIBERO_PRO_COMMIT="d1e11fb181b8544487d27742c0caa3a4d46452ad"
TORCH_CPU_INDEX="https://download.pytorch.org/whl/cpu"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Installs, into a venv:
  - the simulator stack pinned in install/constraints-sim.txt (mujoco 3.3.0, robosuite 1.5.2, ...)
  - torch 2.7.1 (CPU build; only used to read init-state files)
  - LIBERO     RLinf/LIBERO     @ ${LIBERO_COMMIT:0:12}  (package rpent-libero, import libero)
  - LIBERO-PRO RLinf/LIBERO-PRO @ ${LIBERO_PRO_COMMIT:0:12}  (package rpent-liberopro, import liberopro)
    with its assets (in the repo, 617 MB) and the task fixes in third_party/libero_pro/patches
Simple-RUA loads the four LIBERO suites through liberopro as well, so this one install serves both.

Options:
  --venv DIR        venv to use or create (default: the active venv, else <repo>/.venv)
  --python BIN      interpreter for a new venv (default: python3.11)
  --src-dir DIR     where the pinned checkouts go (default: \$SIMPLE_RUA_HOME/src = $SIMPLE_RUA_HOME/src)
  --torch-index URL pip index for torch (default: $TORCH_CPU_INDEX; "pypi" = the default index)
  --skip-torch      keep the torch already in the venv
  --no-task-fixes   leave LIBERO-PRO exactly as upstream (3 task-perturbation tasks then cannot run)
  --check           only check an existing install (imports, suites, one headless frame, versions)
  --check-target T  what --check covers: libero | libero_pro (default: libero_pro)
  --backend B       render backend for the check: auto (EGL, then OSMesa) | egl | osmesa
  --dry-run         print the steps without running them
  -h, --help        this help

Writes \$SIMPLE_RUA_HOME/sim_env.sh (LIBERO_CONFIG_PATH); source it before running the evaluation.
EOF
}

VENV="" PYTHON_BIN="python3.11" SRC_DIR="$SIMPLE_RUA_HOME/src" TORCH_INDEX="$TORCH_CPU_INDEX"
SKIP_TORCH=0 TASK_FIXES=1 CHECK_ONLY=0 CHECK_TARGET="libero_pro" BACKEND="auto"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv) VENV="$2"; shift 2;;
        --python) PYTHON_BIN="$2"; shift 2;;
        --src-dir) SRC_DIR="$2"; shift 2;;
        --torch-index) TORCH_INDEX="$2"; shift 2;;
        --skip-torch) SKIP_TORCH=1; shift;;
        --no-task-fixes) TASK_FIXES=0; shift;;
        --check) CHECK_ONLY=1; shift;;
        --check-target) CHECK_TARGET="$2"; shift 2;;
        --backend) BACKEND="$2"; shift 2;;
        --dry-run) SR_DRY_RUN=1; shift;;
        -h|--help) usage; exit 0;;
        *) usage >&2; sr_die "unknown option: $1";;
    esac
done
case "$CHECK_TARGET" in libero|libero_pro) ;; *) sr_die "--check-target must be libero or libero_pro";; esac

CONFIG_DIR="$SIMPLE_RUA_HOME/liberopro_config"

run_check() {
    export LIBERO_CONFIG_PATH="$CONFIG_DIR"
    sr_run "$SR_PY" "$SR_REPO_ROOT/install/lib/check_sim.py" --target "$CHECK_TARGET" --backend "$BACKEND"
}

sr_use_venv "$VENV" "$PYTHON_BIN"
if [[ "$CHECK_ONLY" == "1" ]]; then
    run_check
    exit $?
fi

sr_need_cmds git sha256sum
LIBERO_SRC="$SRC_DIR/LIBERO"
LIBERO_PRO_SRC="$SRC_DIR/LIBERO-PRO"

# 1. simulator stack + torch
CONSTRAINTS="$SR_REPO_ROOT/install/constraints-sim.txt"
if [[ "$SKIP_TORCH" == "0" ]]; then
    if [[ "$TORCH_INDEX" == "pypi" ]]; then
        sr_pip install -c "$CONSTRAINTS" torch
    else
        sr_pip install -c "$CONSTRAINTS" torch --index-url "$TORCH_INDEX"
    fi
fi
sr_pip install -c "$CONSTRAINTS" \
    mujoco robosuite numpy gym bddl scipy h5py easydict cloudpickle imageio matplotlib \
    opencv-python termcolor tqdm PyYAML filelock huggingface_hub pillow PyOpenGL

# 2. LIBERO (a dependency of LIBERO-PRO), from the pinned commit
sr_git_checkout "$LIBERO_URL" "$LIBERO_COMMIT" "$LIBERO_SRC"
sr_pip install --no-deps --force-reinstall "$LIBERO_SRC"

# 3. LIBERO-PRO, pinned commit + task fixes, then its assets (they come with the checkout)
sr_git_checkout "$LIBERO_PRO_URL" "$LIBERO_PRO_COMMIT" "$LIBERO_PRO_SRC"
if [[ "$TASK_FIXES" == "1" ]]; then
    sr_git_apply "$LIBERO_PRO_SRC" "$TP/libero_pro/patches/0001-task-suites-goal-and.patch"
    sr_run "$SR_PY" "$TP/libero_pro/patches/apply_task_fixes.py" "$LIBERO_PRO_SRC"
else
    sr_log "--no-task-fixes: LIBERO-PRO left as upstream"
fi
sr_pip install --no-deps --force-reinstall "$LIBERO_PRO_SRC"
ASSETS="$LIBERO_PRO_SRC/liberopro/liberopro/assets"
if [[ "$SR_DRY_RUN" != "1" ]]; then
    [[ -d "$ASSETS/scenes" ]] || sr_die "no assets in $ASSETS (incomplete checkout?)"
fi

# 4. config.yaml in a folder of our own, and the package's assets dir -> the checkout's assets
sr_run mkdir -p "$CONFIG_DIR"
sr_run rm -f "$CONFIG_DIR/config.yaml"   # liberopro writes a fresh one on first import
sr_run env LIBERO_CONFIG_PATH="$CONFIG_DIR" "$SR_PY" -c \
    "import liberopro.liberopro as lp; print('liberopro config:', lp.config_file)"
sr_run env LIBERO_CONFIG_PATH="$CONFIG_DIR" "$(dirname "$SR_PY")/liberopro-download-assets" --link "$ASSETS"
sr_env_set LIBERO_CONFIG_PATH "$CONFIG_DIR"
if [[ -f "$HOME/.liberopro/config.yaml" ]]; then
    sr_log "note: $HOME/.liberopro/config.yaml exists; it is used whenever LIBERO_CONFIG_PATH is unset"
fi

sr_log "installed. Checking ..."
run_check
sr_log "done. Before running the evaluation: source $SIMPLE_RUA_HOME/sim_env.sh"
