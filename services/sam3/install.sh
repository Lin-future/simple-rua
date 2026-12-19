#!/usr/bin/env bash
# Install the SAM 3 service's Python packages into a venv (its own; it needs CUDA torch).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source-path=SCRIPTDIR source=../../install/lib/common.sh
source "$HERE/../../install/lib/common.sh"

SAM3_URL="https://github.com/facebookresearch/sam3.git"
SAM3_COMMIT="660a5e9e1b8b4c02c0ad97229b88a09a6e4ff5b7"
PATCH="$SR_REPO_ROOT/third_party/sam3/patches/0001-model_builder-find-bpe-vocab-without-pkg_resources.patch"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Installs into a venv: torch 2.7.1 + torchvision 0.22.1 (CUDA build), services/sam3/requirements.txt,
and the sam3 package from $SAM3_URL @ ${SAM3_COMMIT:0:12}
with third_party/sam3/patches applied. The checkpoint is separate: download_checkpoint.sh.

Options:
  --venv DIR        venv to use or create (default: \$SIMPLE_RUA_HOME/venvs/sam3)
  --python BIN      interpreter for a new venv (default: python3.11)
  --src-dir DIR     where the sam3 checkout goes (default: \$SIMPLE_RUA_HOME/src = $SIMPLE_RUA_HOME/src)
  --cuda TAG        PyTorch wheel index tag: cu128 (default), cu126, cu118, ... ; or "pypi"
  --skip-torch      keep the torch already in the venv
  --check           only check: import sam3 and torch, report CUDA devices
  --dry-run         print the steps without running them
  -h, --help        this help
EOF
}

VENV="" PYTHON_BIN="python3.11" SRC_DIR="$SIMPLE_RUA_HOME/src" CUDA_TAG="cu128" SKIP_TORCH=0 CHECK_ONLY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv) VENV="$2"; shift 2;;
        --python) PYTHON_BIN="$2"; shift 2;;
        --src-dir) SRC_DIR="$2"; shift 2;;
        --cuda) CUDA_TAG="$2"; shift 2;;
        --skip-torch) SKIP_TORCH=1; shift;;
        --check) CHECK_ONLY=1; shift;;
        --dry-run) SR_DRY_RUN=1; shift;;
        -h|--help) usage; exit 0;;
        *) usage >&2; sr_die "unknown option: $1";;
    esac
done
# always a venv of its own unless --venv says otherwise: an active simulator venv has CPU torch
if [[ -z "$VENV" ]]; then VENV="$SIMPLE_RUA_HOME/venvs/sam3"; fi

check() {
    sr_run "$SR_PY" - <<'PY'
import importlib.metadata as md, torch, sam3
from sam3.model_builder import build_sam3_image_model  # noqa: F401
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401
print("torch", torch.__version__, "cuda", torch.version.cuda, "devices", torch.cuda.device_count())
print("sam3", md.version("sam3"), "at", sam3.__file__)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available to torch: the service needs a GPU")
print("sam3 install: ok")
PY
}

sr_use_venv "$VENV" "$PYTHON_BIN"
if [[ "$CHECK_ONLY" == "1" ]]; then check; exit $?; fi
sr_need_cmds git

if [[ "$SKIP_TORCH" == "0" ]]; then
    if [[ "$CUDA_TAG" == "pypi" ]]; then
        sr_pip install torch==2.7.1 torchvision==0.22.1
    else
        sr_pip install torch==2.7.1 torchvision==0.22.1 --index-url "https://download.pytorch.org/whl/$CUDA_TAG"
    fi
fi
sr_pip install -r "$HERE/requirements.txt"

SAM3_SRC="$SRC_DIR/sam3"
sr_git_checkout "$SAM3_URL" "$SAM3_COMMIT" "$SAM3_SRC"
sr_git_apply "$SAM3_SRC" "$PATCH"
sr_pip install --no-deps --force-reinstall "$SAM3_SRC"

sr_log "installed. Checking ..."
check
sr_log "next: $HERE/download_checkpoint.sh --accept-sam-license, then $HERE/launch.sh --gpus 0"
