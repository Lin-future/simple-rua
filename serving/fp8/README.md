# FP8 conversion (optional)

`convert_bf16_to_fp8_mtp.py` turns the BF16 checkpoint (`OneTN/Simple-RUA`) into the "mid-32" FP8
checkpoint that Simple-RUA's RL rollouts and reported evaluations were served from. Only the 64
fused MoE expert tensors of layers 4-35 (`mlp.experts.{gate_up_proj,down_proj}`) become
`float8_e4m3fn` with one float32 scale per 128x128 block (`*_scale_inv`); the first four and last
four layers, attention, the GDN and QSA parts, shared experts, router, embeddings, `lm_head`,
vision tower, PLE table and the 31 `mtp.*` tensors stay as they are, so MTP speculative decoding
still works. Keeping the edge layers in BF16 matters: quantising them as well raised the mismatch
to the BF16 model about four-fold in our tests. The quantisation formula is the one the RL trainer
used to export rollout weights. The output `config.json` gets a SGLang-style `quantization_config`
(`quant_method: fp8`, `fmt: e4m3`, `activation_scheme: dynamic`, `weight_block_size: [128, 128]`,
and a `modules_to_not_convert` list); everything else in the folder is copied.

```bash
pip install torch safetensors
python serving/fp8/convert_bf16_to_fp8_mtp.py --self-test       # maths check, a few seconds
python serving/fp8/convert_bf16_to_fp8_mtp.py \
    --src-dir /path/to/Simple-RUA-bf16 --dst-dir /path/to/Simple-RUA-fp8 --hardlink-unchanged
serving/sglang/launch.sh --model /path/to/Simple-RUA-fp8 --as-evaluated
```

It runs on CPU shard by shard (`--workers` shards at a time, default 4; `--device cuda:0` is
faster), so memory stays near `--workers` times the size of a shard (shards are up to 6 GB). `--hardlink-unchanged` hard-links the shards that need no
change instead of copying them (same filesystem only). The FP8 folder holds about 82 GiB of
weights instead of 106 GiB; 38 GiB of it is the BF16 PLE table, which stays in CPU memory, so about
44 GiB go to the GPU.

Before serving it with SGLang, read "Fidelity issue with FP8 in SGLang" in `serving/README.md`:
without a fix, SGLang also stores the PLE table in FP8 for this checkpoint, which changes the
model's outputs.
