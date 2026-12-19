# SAM 3 service

Simple-RUA's perception tools ask a local HTTP service for SAM 3 masks. This folder holds that
service (`sam3_server.py`), its installer, a launcher for several workers, and a downloader for
Meta's checkpoint. Neither SAM 3's code nor its weights are part of this repository.

```bash
services/sam3/install.sh                                  # venv at $SIMPLE_RUA_HOME/venvs/sam3 (CUDA torch)
services/sam3/download_checkpoint.sh --accept-sam-license # needs HF_TOKEN with access to facebook/sam3
services/sam3/launch.sh --gpus 0 --workers-per-gpu 2      # ports 8100, 8101
export SIMPLE_RUA_SAM3_URL=http://127.0.0.1:8100,http://127.0.0.1:8101   # printed by launch.sh
```

`launch.sh` gives worker *i* the port `8100 + i` and spreads workers over the GPUs in turn. It waits
for every worker's `/health`, prints the `SIMPLE_RUA_SAM3_URL` line, then restarts any worker that
dies until you stop it (Ctrl-C); `--detach` leaves the workers running instead. Each worker needs
about 4-7 GB of GPU memory with the defaults (model in bf16, ~650 MB of working memory, up to 16
cached feature states of ~170 MB); the evaluation sends one picture at a time per episode, so a few
workers serve many parallel episodes. Run `launch.sh --help` for all options.

## What is pinned

| piece | pin | note |
|---|---|---|
| code | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) @ `660a5e9e1b8b` | + `third_party/sam3/patches/0001-…patch` (finds the BPE vocabulary without `pkg_resources`; no model change). Same bytes as `RLinf/sam3` @ `c1f6b1e83967`, which the reported runs used. |
| checkpoint | [facebook/sam3](https://huggingface.co/facebook/sam3) `sam3.pt` @ `3c879f39826c` | sha256 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`, 3,450,062,241 bytes; the exact file of the reported runs (it was labelled `sam3_f8ee5d16` there). ModelScope `facebook/sam3` serves the same file. |
| runtime | Python 3.11, torch 2.7.1 + torchvision 0.22.1 (cu128) | other packages in `requirements.txt` |

## Licence

SAM 3's code and weights are "SAM Materials" under Meta's **SAM License** (last updated
2025-11-19), not under Simple-RUA's licence. `download_checkpoint.sh` refuses to run until you pass
`--accept-sam-license`; the Hugging Face repository is gated and asks you to accept the licence
there too. If you redistribute SAM Materials you must include a copy of the SAM License, and
publications using them must acknowledge SAM. `sam3_server.py` itself is derived from
[HexaShell](https://github.com/HexaFuture/HexaShell)'s `services/sam3_server.py` (Apache-2.0).

## HTTP API

JSON bodies; one model per process; requests run one at a time on the GPU in arrival order.

| request | body | answer |
|---|---|---|
| `POST /image` | `{"png_b64"}` or `{"jpeg_b64"}` or `{"rgb_b64", "shape": [h, w]}` | `{"image_id", "cached", "h", "w", "ms"}` |
| `POST /segment` | `{"image_id", "text", "max_masks", "min_score"}`, or `{"image_id", "points": [[x, y]…], "labels": [1, 0…]}`, or `{"image_id", "box": [x0, y0, x1, y1]}` | `{"masks": [{"score", "box", "area", "png_b64"}…], "kind", "h", "w", "ms", "wait_ms"}` |
| `GET /health` | | `{"ok": true, "gpu", "mem_mb", "images_cached", …}` (503 when broken) |

`image_id` is `sha256(b"<h>x<w>:" + RGB bytes)`, so a client can compute it before uploading. A
`/segment` on a picture that has left the cache returns 404 `unknown image`; the client uploads the
picture again and retries. Pixels are `(x, y)` from the top-left corner; each mask is a 1-bit PNG
of the whole picture. Image and text encoders run in bf16 under autocast, which gives masks and
scores bit-identical to fp32 weights (`--fp32-weights` keeps fp32 anyway). The service has no
authentication: keep it on 127.0.0.1 unless the network is trusted.
