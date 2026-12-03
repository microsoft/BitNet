---
name: bitnet-cpp
description: Build and run microsoft/BitNet (bitnet.cpp) CPU inference for 1-bit LLMs. Use when setting up the environment, converting GGUF models, running run_inference.py / run_inference_server.py, benchmarking, or converting safetensors checkpoints with the repo scripts.
---

# bitnet.cpp (CPU)

Official 1-bit LLM inference on CPU. Work from the BitNet repo root (`git clone --recursive`). Requires Python >= 3.10, CMake >= 3.22, clang >= 18; conda is recommended. On Windows, use a VS2022 Developer Command Prompt / PowerShell.

## Install deps

```bash
conda create -n bitnet-cpp python=3.10
conda activate bitnet-cpp
pip install -r requirements.txt
```

## Build + prepare a model

`setup_env.py` installs `3rdparty/llama.cpp/gguf-py`, generates TL kernels, runs CMake (clang), then downloads/converts the model.

Manual GGUF already on disk (README path):

```bash
huggingface-cli download microsoft/BitNet-b1.58-2B-4T-gguf --local-dir models/BitNet-b1.58-2B-4T
python setup_env.py -md models/BitNet-b1.58-2B-4T -q i2_s
```

Or let the script download a supported HF repo (`-hr` choices come from `SUPPORTED_HF_MODELS` in `setup_env.py`):

```bash
python setup_env.py -hr microsoft/BitNet-b1.58-2B-4T -md models -q i2_s
```

Useful flags (verify with `python setup_env.py -h`; quant choices depend on host arch):

| Flag | Meaning |
|------|---------|
| `-hr` / `--hf-repo` | Download one of the supported HF model ids |
| `-md` / `--model-dir` | Model directory (default `models`) |
| `-q` / `--quant-type` | `i2_s` (default); also `tl1` on arm64, `tl2` on x86_64 |
| `--quant-embd` | Quantize token embeddings (f16 path in setup; see `src/README.md` for Q6_K) |
| `-p` / `--use-pretuned` | Copy pretuned kernels from `preset_kernels/<model>/` |

Logs go under `--log-dir` (default `logs/`). Build output is `build/` (`build/bin/llama-cli`, `llama-server`, `llama-quantize`; Windows Release binaries under `build/bin/Release/`).

## Run inference

```bash
python run_inference.py \
  -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf \
  -p "You are a helpful assistant" \
  -cnv
```

| Flag | Default | Notes |
|------|---------|-------|
| `-m` | `models/bitnet_b1_58-3B/ggml-model-i2_s.gguf` | GGUF path |
| `-p` | (required) | Prompt; with `-cnv` this is the system prompt |
| `-n` | `128` | Tokens to predict |
| `-t` | `2` | Threads |
| `-c` | `2048` | Context size |
| `-temp` | `0.8` | Temperature |
| `-cnv` | off | Chat / conversation mode |

The script invokes `build/bin/llama-cli` (or `build/bin/Release/llama-cli.exe` on Windows) with `-ngl 0`.

## Inference server

```bash
python run_inference_server.py \
  -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf \
  --host 127.0.0.1 --port 8080
```

| Flag | Default | Notes |
|------|---------|-------|
| `-m` | same default GGUF as above | Model path |
| `-p` | none | Optional system prompt |
| `-n` | `4096` | Max tokens |
| `-t` | `2` | Threads |
| `-c` | `2048` | Context |
| `--temperature` | `0.8` | Sampling temp |
| `--host` / `--port` | `127.0.0.1` / `8080` | Listen address |

Runs `llama-server` with continuous batching (`-cb`). There is no `-cnv` flag on the server wrapper.

## Benchmark

```bash
python utils/e2e_benchmark.py -m /path/to/model.gguf -n 200 -p 256 -t 4
```

`-m` required; `-n` tokens (default 128), `-p` prompt tokens (default 512), `-t` threads (default 2).

Dummy model for unsupported layouts:

```bash
python utils/generate-dummy-bitnet-model.py models/bitnet_b1_58-large \
  --outfile models/dummy-bitnet-125m.tl1.gguf --outtype tl1 --model-size 125M
python utils/e2e_benchmark.py -m models/dummy-bitnet-125m.tl1.gguf -p 512 -n 128
```

## Convert `.safetensors` → GGUF (helper)

Needs a completed build (`build/bin/llama-quantize`):

```bash
huggingface-cli download microsoft/bitnet-b1.58-2B-4T-bf16 --local-dir ./models/bitnet-b1.58-2B-4T-bf16
python ./utils/convert-helper-bitnet.py ./models/bitnet-b1.58-2B-4T-bf16
```

## TL kernel codegen (advanced)

See `docs/codegen.md`. Examples:

```bash
python utils/codegen_tl1.py --model bitnet_b1_58-large --BM 256,128,256 --BK 128,64,128 --bm 32,64,32
python utils/codegen_tl2.py --model bitnet_b1_58-large --BM 256,128,256 --BK 96,192,96 --bm 32,32,32
```

## Notes

- Prefer official model `microsoft/BitNet-b1.58-2B-4T` / its GGUF sibling for first runs.
- Kernel matrix (I2_S / TL1 / TL2 × arch) is in the root README supported-models table.
- GPU path: use the `bitnet-gpu` skill. Embedding I2_S: use `bitnet-embeddings`.
- Demo: https://demo-bitnet-h0h8hcfqeqhrf5gf.canadacentral-01.azurewebsites.net/
