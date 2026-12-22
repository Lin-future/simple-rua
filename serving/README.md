# Serving Simple-RUA

The evaluation talks to an OpenAI-compatible chat endpoint (`SIMPLE_RUA_LLM_URL`, default
`http://127.0.0.1:30000/v1`) that serves the model under the name `OneTN/Simple-RUA`
(`SIMPLE_RUA_MODEL`). The server must split the thinking into `message.reasoning_content` and the
Qwen4 XML tool calls into `message.tool_calls`, so it needs the `qwen4` reasoning and tool-call
parsers.

```bash
serving/sglang/launch.sh --tp 2 --gpus 0,1          # or: --docker (lmsysorg/sglang:qwen4)
curl -s http://127.0.0.1:30000/v1/models            # -> "OneTN/Simple-RUA"
```

`serving/vllm/launch.sh` takes the same main options. Both scripts accept `--dry-run` (print the
command), `--help`, and extra engine arguments after `--`.

## Which engine versions work (checked 2026-12-18)

Simple-RUA is Qwen4-35B-A3B fine-tuned; its `config.json` is the public Qwen4 one
(`Qwen4MoeForConditionalGeneration`, `model_type: qwen4_moe`). Loading it needs
`--trust-remote-code` and an engine that knows that architecture name and has the `qwen4` parsers.
No released wheel does yet, but PyPI SGLang 1.0.0 serves it through `launch.sh --qwen4exp`, and
that is the setup we re-ran the held-out episodes with (below):

| engine | works | does not work |
|---|---|---|
| SGLang | PyPI `sglang` 1.0.0 with `launch.sh --qwen4exp` (**run by us**, see below); Docker `lmsysorg/sglang:qwen4` (SGLang's own Qwen4 recipe); or a source build of `main` at or after `5a035f770d05` (has the `qwen4` parsers and maps `Qwen4MoeForConditionalGeneration` onto its Qwen4 model), or of the Qwen4 PR #55182 | PyPI `sglang` up to 1.0.0 without `--qwen4exp` (1.0.0 knows the model only as `Qwen4ExpForConditionalGeneration`, has no `qwen4_moe` config alias and no `qwen4` parsers) |
| vLLM | nightly wheels (`>= 0.36.0.dev`, `uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly`) or Docker `vllm/vllm-openai:qwen4`, per vLLM's Qwen4 recipe ("requires vLLM >= 0.36.0") | PyPI `vllm` up to 0.35.0 (0.35.0 knows only `Qwen4ExpForConditionalGeneration` and has no `qwen4` parsers) |
| transformers (tokenizer / processor only) | >= 5.26.0 (first with `qwen4_moe`) | <= 5.25 |

Evidence: the parser registries and model registries of `sglang` v1.0.0 and `main` @ `5a035f770d05`
(`srt/parser/reasoning_parser_names.py`, `srt/function_call/parser_names.py`,
`srt/configs/qwen4_exp.py`), `vllm` v0.35.0 and `main` (`model_executor/models/registry.py`,
`reasoning/__init__.py`, `tool_parsers/__init__.py`), the SGLang cookbook page for Qwen4-35B-A3B
and vLLM's recipe page. We have not run the public images or the vLLM path ourselves.

**SGLang 1.0.0 with `--qwen4exp` (run by us, 2026-12-18).** `--qwen4exp` writes a view of the
downloaded folder (weights symlinked) whose `config.json` names the architecture
`Qwen4ExpForConditionalGeneration` (`qwen4exp_view.py`), and serves it with the `qwen3-thinking`
reasoning parser and the `qwen3_coder` tool parser, because 1.0.0 has no `qwen4` parsers. SGLang's
recipe warns against these parsers because `</think>` is a special token in Qwen4's tokenizer.
With tools in the request, which the evaluation always sends, they split the thinking into
`reasoning_content` and the tool calls into `tool_calls` correctly; a reply without tools lands
wholly in `reasoning_content`. We served the BF16 weights from the Hub this way on two H100s
(`--tp 2 --mem-fraction 0.80`, the repo's SGLang patches on) and ran `episodes/heldout240.jsonl`
with `simple-rua eval` at 16 episodes in parallel: **native 72.1 / Settled 69.6**, all 240 episodes
valid, against 71.3 / 68.3 reported. Where an engine has the `qwen4` parsers, use them.

The reported LIBERO-family numbers were served by SGLang inside the `lmsysorg/sglang:qwen4` image
as it was in late 2026 (it reported SGLang 0.5.24.dev1), one server per GPU (`--tp 1`), from the
FP8 conversion below, with `--kv-cache-dtype fp8_e4m3`, MTP (NEXTN, 1 step, 2 draft tokens),
`--enable-deterministic-inference`, `--mem-fraction-static 0.87`, `--mamba-full-memory-ratio 0.75`
and the numerics listed under Settings: `serving/sglang/launch.sh --as-evaluated --model <FP8
folder>` reproduces that command line. Those servers also loaded the repo's SGLang patches
(`src/simple_rua/rl/sglang_patches/`), and `launch.sh` loads them too unless you pass
`--no-patches`: one matters for fidelity (the PLE table, see FP8 below) and one for speed.
SGLang salts the prefix cache with all images of a request, so every turn, which appends a new
image, would miss the cache. `SIMPLE_RUA_MM_PREFIX_SHARE=1` keeps the cache when every image is
fully hashed into the prompt tokens. On our BF16 server it raised the share of prompt tokens served
from the cache from 1.3% to 95% and made episodes several times faster. The vLLM path has not been
compared with those runs.

## Settings

`launch.sh` (SGLang) always passes the numerics the reported runs used: `--mamba-ssm-dtype float32`,
Triton GDN kernels (`--linear-attn-{prefill,decode}-backend triton`), `--qsa-indexer-dtype bfloat16`.
SGLang's own recipe uses faster settings (bf16 recurrent state, FlashInfer GDN, FP8 QSA indexer);
pass them after `--` if you prefer speed, but they were not used for the reported numbers.

- **Memory.** BF16 weights are about 106 GiB, of which the 38 GiB n-gram (PLE) table stays in CPU
  memory by default: about 68 GiB go to the GPUs, so one 80 GB GPU leaves almost nothing for the
  KV cache. Use `--tp 2` there, or a 96 GB+ GPU, or the FP8 conversion. `--mem-fraction 0.92`
  ran out of memory in our FP8 runs; 0.87 worked. With BF16 and `--tp 2` on two 80 GB GPUs, 0.86
  crashed after two hours of 20 parallel episodes (image preprocessing ran out of GPU memory);
  0.80, the `launch.sh` default, ran the 240 held-out episodes without an out-of-memory error.
- **Decoding used by the evaluation** (set by the client, not the server): temperature 1.0,
  top_p 0.95, top_k 20, `chat_template_kwargs = {"enable_thinking": true, "reasoning_effort":
  "xhigh"}`, max_tokens 16384, `return_token_ids: true`.

## FP8 (optional)

`serving/fp8/convert_bf16_to_fp8_mtp.py` turns the BF16 download into the "mid-32" FP8 checkpoint
the reported runs were served from: block-FP8 MoE experts in layers 4-35, everything else
(including the MTP head) unchanged. See `serving/fp8/README.md`.

**Fidelity issue with FP8 in SGLang.** For any checkpoint whose quantisation method is `fp8`,
SGLang (v1.0.0 and `main` @ `5a035f770d05`, `_ple_table_is_fp8` in `srt/models/qwen4_exp.py`)
also stores the 38 GiB PLE table in FP8, although the mid-32 checkpoint keeps it in BF16. We
measured this as a real change of the model's outputs: against the BF16 model's token
log-probabilities, the KL estimate rose from 0.019 to 0.035 (+84%) and the largest per-token
difference from 1.40 to 3.56 nats. Our runs patched that function to return true only
when `config.ple_embedding_dtype == "float8_e4m3fn"`. `launch.sh` applies the same patch by default
(`SIMPLE_RUA_KEEP_PLE_BF16=1`, `src/simple_rua/rl/sglang_patches/sitecustomize.py`); with
`--no-patches` or another launcher, serve the BF16 weights if you need outputs that match ours.
BF16 serving is not affected. We have not checked how vLLM stores the PLE table for this
checkpoint.
