---
name: bitnet-embeddings
description: Convert and run Microsoft BitNet embedding models (0.6B / 270M) with I2_S GGUF. Use when converting bitnet-embedding checkpoints, comparing F16 vs I2_S, or following docs/bitnet-embeddings-i2s-guide.md.
---

# BitNet embeddings (I2_S)

1-bit embedding models: [bitnet-embedding-0.6b](https://huggingface.co/microsoft/bitnet-embedding-0.6b) and [bitnet-embedding-270m](https://huggingface.co/microsoft/bitnet-embedding-270m). Full guide: `docs/bitnet-embeddings-i2s-guide.md`.

## Convert safetensors → GGUF

Unified converter: `utils/convert-bitnet-embedding-to-gguf.py` (auto-detects `qwen3` vs `gemma3_text` from `config.json`).

```bash
huggingface-cli download microsoft/bitnet-embedding-0.6b --local-dir models/bitnet-embedding-0.6b

python3 utils/convert-bitnet-embedding-to-gguf.py \
  models/bitnet-embedding-0.6b \
  --outtype i2_s \
  --outfile models/bitnet-embeddings-0.6b-i2_s.gguf
```

270M:

```bash
huggingface-cli download microsoft/bitnet-embedding-270m --local-dir models/bitnet-embedding-270m

python3 utils/convert-bitnet-embedding-to-gguf.py \
  models/bitnet-embedding-270m \
  --outtype i2_s \
  --outfile models/bitnet-embeddings-270m-i2_s.gguf
```

| Flag | Values | Notes |
|------|--------|-------|
| `model` | path | Model directory (positional, required) |
| `--outtype` | `f32`, `f16`, `i2_s` | Default `f16`; use `i2_s` for ternary BitNet weights |
| `--outfile` | path | Output GGUF (optional) |
| `--verbose` | flag | Extra logging |

F16 conversion is for baselines / teacher models; it does not require ternary BitNet weights. I2_S packing is for natively trained BitNet embedding checkpoints.

## Via setup_env (optional)

`setup_env.py` also lists embedding HF ids (`microsoft/bitnet-embedding-0.6b`, `microsoft/bitnet-embedding-270m`). Prefer the dedicated converter above for embedding I2_S layouts described in the guide.

```bash
python setup_env.py -hr microsoft/bitnet-embedding-0.6b -md models -q i2_s
```

## Related tooling

- Embedding quantization helpers: `utils/quantize_embeddings.py` (`-i` input, `-o` output-dir, `-q` quantize-bin, `-t` types, … — see `python utils/quantize_embeddings.py -h`).
- CPU kernel / embedding quantization notes: `src/README.md`.

## Do not confuse

- Chat LLM path (`run_inference.py`) is for generative BitNet models — use `bitnet-cpp`.
- GPU W2A8 kernels under `gpu/` are for the 2B generative model — use `bitnet-gpu`.
