#!/usr/bin/env bash
# Install LIBERO-Plus for Simple-RUA: a patched checkout + its assets, NOT pip-installed (its package
# is also called `libero`). The evaluation imports it from SIMPLE_RUA_LIBERO_PLUS_ROOT, only for
# *_plus tasks. Needs the simulator venv from install/libero_pro/install.sh. See install/README.md.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source-path=SCRIPTDIR source=../lib/common.sh
source "$HERE/../lib/common.sh"
TP="$SR_REPO_ROOT/third_party/libero_plus"

PLUS_URL="https://github.com/sylvestf/LIBERO-plus.git"
PLUS_COMMIT="4976dc30028e805ff8094b55501d532c48fec182"
ASSETS_REPO="Sylvest/LIBERO-plus"
ASSETS_REV="dd2bd61b7d9a6fef1abc52d606e983b41886a149"
ASSETS_SHA256="96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf"
ASSETS_BYTES=6395849578

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

  - clones sylvestf/LIBERO-plus @ ${PLUS_COMMIT:0:12} into --dest
  - patches it for robosuite 1.5.2 / PyTorch 2.7 (third_party/libero_plus/patches) and checks the
    nine patched files against patches/patched_files.sha256
  - downloads assets.zip (6.4 GB, Hugging Face dataset $ASSETS_REPO @ ${ASSETS_REV:0:12}),
    checks its sha256 and unpacks it (457k files, 9.5 GB) into <dest>/libero/libero/assets
  - records SIMPLE_RUA_LIBERO_PLUS_ROOT=<dest> in \$SIMPLE_RUA_HOME/sim_env.sh
Disk: about 16 GB while installing (zip + unpacked), 10 GB after (zip deleted unless --keep-zip).

Options:
  --venv DIR        simulator venv (default: the active venv, else <repo>/.venv); it must already
                    have the stack from install/libero_pro/install.sh
  --python BIN      interpreter if the venv must be created (default: python3.11)
  --dest DIR        checkout folder (default: \$SIMPLE_RUA_HOME/src/LIBERO-plus = $SIMPLE_RUA_HOME/src/LIBERO-plus)
  --assets-zip FILE use this already-downloaded assets.zip (its sha256 is checked)
  --keep-zip        keep the downloaded assets.zip
  --skip-assets     do not download or unpack the assets
  --check           only check an existing install (imports, suites, one headless frame, versions)
  --backend B       render backend for the check: auto (EGL, then OSMesa) | egl | osmesa
  --dry-run         print the steps; for the download, only a HEAD request
  -h, --help        this help
Environment: HF_ENDPOINT (Hugging Face mirror, default https://huggingface.co), HF_TOKEN (optional).
EOF
}

VENV="" PYTHON_BIN="python3.11" DEST="$SIMPLE_RUA_HOME/src/LIBERO-plus" ZIP="" KEEP_ZIP=0
SKIP_ASSETS=0 CHECK_ONLY=0 BACKEND="auto"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv) VENV="$2"; shift 2;;
        --python) PYTHON_BIN="$2"; shift 2;;
        --dest) DEST="$2"; shift 2;;
        --assets-zip) ZIP="$2"; shift 2;;
        --keep-zip) KEEP_ZIP=1; shift;;
        --skip-assets) SKIP_ASSETS=1; shift;;
        --check) CHECK_ONLY=1; shift;;
        --backend) BACKEND="$2"; shift 2;;
        --dry-run) SR_DRY_RUN=1; shift;;
        -h|--help) usage; exit 0;;
        *) usage >&2; sr_die "unknown option: $1";;
    esac
done
DEST="$(realpath -m "$DEST")"
ASSETS_DIR="$DEST/libero/libero/assets"
HF="${HF_ENDPOINT:-https://huggingface.co}"
ZIP_URL="$HF/datasets/$ASSETS_REPO/resolve/$ASSETS_REV/assets.zip"

run_check() {
    sr_run "$SR_PY" "$SR_REPO_ROOT/install/lib/check_sim.py" --target libero_plus --plus-root "$DEST" --backend "$BACKEND"
}

sr_use_venv "$VENV" "$PYTHON_BIN"
if [[ "$CHECK_ONLY" == "1" ]]; then
    run_check
    exit $?
fi
sr_need_cmds git curl sha256sum
if [[ "$SR_DRY_RUN" != "1" ]]; then
    "$SR_PY" -c "import robosuite, mujoco, torch" 2>/dev/null \
        || sr_die "the venv lacks the simulator stack; run install/libero_pro/install.sh first"
fi

# 1. checkout + patch
sr_git_checkout "$PLUS_URL" "$PLUS_COMMIT" "$DEST"
sr_run "$SR_PY" "$TP/patches/patch_libero_plus_robosuite15.py" "$DEST"
if [[ "$SR_DRY_RUN" != "1" ]]; then
    (cd "$DEST" && sha256sum --quiet -c "$TP/patches/patched_files.sha256") \
        || sr_die "patched files differ from third_party/libero_plus/patches/patched_files.sha256"
    n_bddl="$(find "$DEST/libero/libero/bddl_files" -name '*.bddl' | wc -l)"
    n_init="$(find "$DEST/libero/libero/init_files" -type f | wc -l)"
    (( n_bddl >= 16000 && n_init >= 4300 )) || sr_die "checkout looks incomplete: $n_bddl BDDL, $n_init init files"
    sr_log "checkout ok: 9 patched files match, $n_bddl BDDL files, $n_init init files"
fi

# 2. assets
if [[ "$SKIP_ASSETS" == "1" ]]; then
    sr_log "--skip-assets: not touching $ASSETS_DIR"
elif [[ -d "$ASSETS_DIR/new_objects" && -d "$ASSETS_DIR/scenes" && -f "$ASSETS_DIR/.simple_rua_assets_ok" ]]; then
    sr_log "assets already unpacked in $ASSETS_DIR"
else
    AUTH=()
    [[ -n "${HF_TOKEN:-}" ]] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")
    if [[ -z "$ZIP" ]]; then
        ZIP="$SIMPLE_RUA_HOME/downloads/libero_plus_assets_${ASSETS_REV:0:8}.zip"
        if [[ "$SR_DRY_RUN" == "1" ]]; then
            sr_log "dry run: HEAD $ZIP_URL"
            curl -sSIL ${AUTH[@]+"${AUTH[@]}"} "$ZIP_URL" | grep -iE '^HTTP/|^content-length|^x-linked-size|^x-linked-etag' || true
            sr_log "would download $ASSETS_BYTES bytes to $ZIP, check sha256 $ASSETS_SHA256, unpack into $ASSETS_DIR"
        else
            mkdir -p "$(dirname "$ZIP")"
            if ! sr_sha256_ok "$ZIP" "$ASSETS_SHA256"; then
                # a full-size file with the wrong hash cannot be resumed: start over
                if [[ -f "$ZIP" && "$(stat -c %s "$ZIP")" -ge "$ASSETS_BYTES" ]]; then rm -f "$ZIP"; fi
                sr_log "downloading $ZIP_URL (6.4 GB; resumable)"
                sr_retry curl -fL --retry 5 -C - ${AUTH[@]+"${AUTH[@]}"} -o "$ZIP" "$ZIP_URL" || sr_die "download failed"
            fi
        fi
    fi
    if [[ "$SR_DRY_RUN" != "1" ]]; then
        sr_log "checking sha256 of $ZIP"
        sr_sha256_ok "$ZIP" "$ASSETS_SHA256" || sr_die "sha256 mismatch for $ZIP (expected $ASSETS_SHA256)"
        rm -rf "$ASSETS_DIR"
        "$SR_PY" "$HERE/extract_assets.py" "$ZIP" "$ASSETS_DIR"
        touch "$ASSETS_DIR/.simple_rua_assets_ok"
        if [[ "$KEEP_ZIP" == "0" && "$ZIP" == "$SIMPLE_RUA_HOME/downloads/"* ]]; then rm -f "$ZIP"; fi
    fi
fi

sr_env_set SIMPLE_RUA_LIBERO_PLUS_ROOT "$DEST"
sr_log "installed. Checking ..."
run_check
sr_log "done. Before running the evaluation: source $SIMPLE_RUA_HOME/sim_env.sh"
