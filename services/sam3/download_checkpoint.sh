#!/usr/bin/env bash
# Download Meta's official SAM 3 checkpoint (sam3.pt) from upstream. Simple-RUA does not ship or
# mirror it. The file is a "SAM Material" under the SAM License: you must accept that licence
# (https://huggingface.co/facebook/sam3 and LICENSE in https://github.com/facebookresearch/sam3).
set -euo pipefail

REVISION="3c879f39826c281e95690f02c7821c4de09afae7"
SHA256="9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
BYTES=3450062241
SIMPLE_RUA_HOME="${SIMPLE_RUA_HOME:-$HOME/.cache/simple_rua}"

usage() {
    cat <<EOF
Usage: $(basename "$0") --accept-sam-license [options]

Fetches sam3.pt ($BYTES bytes, sha256 ${SHA256:0:16}...) into
\$SIMPLE_RUA_HOME/sam3/sam3.pt (= $SIMPLE_RUA_HOME/sam3/sam3.pt) and checks its sha256.
This is the file the reported Simple-RUA runs used.

Sources:
  hf          https://huggingface.co/facebook/sam3 @ ${REVISION:0:12} (default). The repo is gated:
              request access on that page with your account, then export HF_TOKEN=<your token>.
              HF_ENDPOINT selects a mirror.
  modelscope  https://modelscope.cn/models/facebook/sam3 (same file; checked by the same sha256)

Options:
  --accept-sam-license  required: confirms you have read and accept the SAM License
                        (or export SAM3_ACCEPT_LICENSE=1)
  --source S            hf | modelscope (default: hf)
  --out FILE            target file (default: \$SIMPLE_RUA_HOME/sam3/sam3.pt)
  --dry-run             only a HEAD request: shows that the file is reachable and its size
  -h, --help            this help
EOF
}

SOURCE="hf" OUT="$SIMPLE_RUA_HOME/sam3/sam3.pt" DRY=0 ACCEPT="${SAM3_ACCEPT_LICENSE:-0}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --accept-sam-license) ACCEPT=1; shift;;
        --source) SOURCE="$2"; shift 2;;
        --out) OUT="$2"; shift 2;;
        --dry-run) DRY=1; shift;;
        -h|--help) usage; exit 0;;
        *) usage >&2; echo "unknown option: $1" >&2; exit 2;;
    esac
done

case "$SOURCE" in
    hf) URL="${HF_ENDPOINT:-https://huggingface.co}/facebook/sam3/resolve/$REVISION/sam3.pt";;
    modelscope) URL="https://modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt";;
    *) echo "--source must be hf or modelscope" >&2; exit 2;;
esac
AUTH=()
if [[ "$SOURCE" == "hf" && -n "${HF_TOKEN:-}" ]]; then AUTH=(-H "Authorization: Bearer $HF_TOKEN"); fi

if [[ "$ACCEPT" != "1" ]]; then
    cat >&2 <<EOF
SAM 3's weights are licensed by Meta under the SAM License, not under Simple-RUA's licence.
Read it (https://github.com/facebookresearch/sam3/blob/main/LICENSE), accept it on
https://huggingface.co/facebook/sam3, then re-run with --accept-sam-license.
EOF
    exit 2
fi

if [[ "$DRY" == "1" ]]; then
    echo "HEAD $URL"
    curl -sSIL ${AUTH[@]+"${AUTH[@]}"} "$URL" | grep -iE '^HTTP/|^content-length|^x-linked-size|^x-linked-etag' || true
    echo "would write $OUT and require sha256 $SHA256"
    exit 0
fi

command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
sha_ok() { [[ -f "$1" && "$(sha256sum "$1" | awk '{print $1}')" == "$SHA256" ]]; }
if sha_ok "$OUT"; then echo "already there: $OUT (sha256 ok)"; exit 0; fi
if [[ "$SOURCE" == "hf" && -z "${HF_TOKEN:-}" ]]; then
    echo "note: HF_TOKEN is not set; the gated download will fail unless your mirror does not need it" >&2
fi
mkdir -p "$(dirname "$OUT")"
PART="$OUT.part"
if [[ -f "$PART" && "$(stat -c %s "$PART")" -ge "$BYTES" ]]; then rm -f "$PART"; fi
echo "downloading $URL"
curl -fL --retry 5 -C - ${AUTH[@]+"${AUTH[@]}"} -o "$PART" "$URL"
if ! sha_ok "$PART"; then
    echo "sha256 mismatch for $PART (expected $SHA256); delete it and retry" >&2
    exit 1
fi
mv "$PART" "$OUT"
echo "ok: $OUT"
