# shellcheck shell=bash
# Helpers shared by install/*/install.sh and services/sam3/install.sh. Source it; do not run it.
#
# Conventions:
#   SIMPLE_RUA_HOME   cache and data folder (default ~/.cache/simple_rua)
#   $SR_PY            the venv's python, set by sr_use_venv
#   SR_DRY_RUN=1      print commands instead of running them (sr_run)

SR_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SIMPLE_RUA_HOME="${SIMPLE_RUA_HOME:-$HOME/.cache/simple_rua}"
SR_DRY_RUN="${SR_DRY_RUN:-0}"
SR_PY="${SR_PY:-}"

sr_log() { printf '[simple-rua %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
sr_die() { printf '[simple-rua] ERROR: %s\n' "$*" >&2; exit 1; }

# Run a command, or only print it under --dry-run.
sr_run() {
    if [[ "$SR_DRY_RUN" == "1" ]]; then
        printf '  +'; printf ' %q' "$@"; printf '\n'
    else
        "$@"
    fi
}

# Retry a command a few times (network steps).
sr_retry() {
    local n=1 max=4
    until "$@"; do
        (( n >= max )) && return 1
        sr_log "attempt $n failed, retrying in $((n * 5)) s: $*"
        sleep $((n * 5)); n=$((n + 1))
    done
}

# sr_use_venv VENV_DIR PYTHON
#   VENV_DIR empty: use the active venv ($VIRTUAL_ENV) if there is one, else <repo>/.venv.
#   Creates the venv with PYTHON if it does not exist. Sets SR_PY.
sr_use_venv() {
    local venv="${1:-}" python="${2:-python3.11}"
    if [[ -z "$venv" ]]; then
        if [[ -n "${VIRTUAL_ENV:-}" ]]; then venv="$VIRTUAL_ENV"; else venv="$SR_REPO_ROOT/.venv"; fi
    fi
    if [[ ! -x "$venv/bin/python" ]]; then
        if [[ "$SR_DRY_RUN" != "1" ]]; then
            command -v "$python" >/dev/null 2>&1 || sr_die "no venv at $venv and no '$python' to create one (pass --python)"
        fi
        sr_log "creating venv $venv with $python"
        sr_run "$python" -m venv "$venv"
        if [[ "$SR_DRY_RUN" != "1" ]]; then
            "$venv/bin/python" -m pip install --quiet --upgrade pip
        fi
    fi
    SR_PY="$venv/bin/python"
    if [[ "$SR_DRY_RUN" != "1" ]]; then
        local v; v="$("$SR_PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
        case "$v" in
            3.10|3.11|3.12) ;;
            *) sr_die "venv python is $v; use 3.10-3.12 (3.11 is the tested one; numpy 1.26.4 has no 3.13 wheels)";;
        esac
        sr_log "venv: $venv (python $v)"
    fi
}

sr_pip() { sr_run "$SR_PY" -m pip "$@"; }

# sr_git_checkout URL COMMIT DEST
#   Shallow-fetch exactly COMMIT into DEST and reset tracked files to it (local edits to tracked
#   files are discarded; untracked files are kept). Reuses DEST if it is already that repo.
sr_git_checkout() {
    local url="$1" commit="$2" dest="$3"
    command -v git >/dev/null 2>&1 || sr_die "git is required"
    if [[ "$SR_DRY_RUN" == "1" ]]; then
        sr_log "would fetch $url @ $commit into $dest"; return 0
    fi
    if [[ -d "$dest/.git" ]] && git -C "$dest" cat-file -e "${commit}^{commit}" 2>/dev/null; then
        sr_log "reusing $dest ($url @ ${commit:0:12})"
    else
        if [[ -e "$dest" && ! -d "$dest/.git" ]]; then
            sr_die "$dest exists and is not a git checkout; move it away or pass another --src-dir"
        fi
        mkdir -p "$dest"
        git -C "$dest" init -q
        git -C "$dest" remote remove origin 2>/dev/null || true
        git -C "$dest" remote add origin "$url"
        sr_log "fetching $url @ ${commit:0:12} into $dest"
        sr_retry git -C "$dest" fetch -q --depth 1 origin "$commit" || sr_die "could not fetch $url @ $commit"
    fi
    git -C "$dest" -c advice.detachedHead=false checkout -q --force "$commit"
    git -C "$dest" reset -q --hard "$commit"
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$commit" ]] || sr_die "$dest is not at $commit"
}

# sr_git_apply DEST PATCH: apply a patch once (skipped if it is already applied).
sr_git_apply() {
    local dest="$1" patch="$2"
    if [[ "$SR_DRY_RUN" == "1" ]]; then sr_log "would apply $(basename "$patch") in $dest"; return 0; fi
    if git -C "$dest" apply --reverse --check "$patch" 2>/dev/null; then
        sr_log "already applied: $(basename "$patch")"
    else
        git -C "$dest" apply "$patch" || sr_die "patch does not apply: $patch"
        sr_log "applied: $(basename "$patch")"
    fi
}

# sr_sha256_ok FILE SHA256
sr_sha256_ok() {
    [[ -f "$1" ]] || return 1
    [[ "$(sha256sum "$1" | awk '{print $1}')" == "$2" ]]
}

# sr_env_set KEY VALUE: record `export KEY=VALUE` in $SIMPLE_RUA_HOME/sim_env.sh (one line per key).
sr_env_set() {
    local key="$1" val="$2" f="$SIMPLE_RUA_HOME/sim_env.sh"
    [[ "$SR_DRY_RUN" == "1" ]] && { sr_log "would record export $key=$val in $f"; return 0; }
    mkdir -p "$SIMPLE_RUA_HOME"
    [[ -f "$f" ]] || printf '# Written by Simple-RUA install scripts. Source it before running the evaluation.\n' > "$f"
    local tmp; tmp="$(mktemp)"
    grep -v "^export ${key}=" "$f" > "$tmp" || true
    printf 'export %s=%q\n' "$key" "$val" >> "$tmp"
    mv "$tmp" "$f"
}

# sr_need_cmds CMD...: fail early if a system tool is missing.
sr_need_cmds() {
    local c missing=()
    for c in "$@"; do command -v "$c" >/dev/null 2>&1 || missing+=("$c"); done
    (( ${#missing[@]} == 0 )) || sr_die "missing system tools: ${missing[*]}"
}
