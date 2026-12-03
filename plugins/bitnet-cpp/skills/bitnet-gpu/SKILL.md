---
name: bitnet-gpu
description: Run Microsoft BitNet official GPU W2A8 inference kernels under gpu/. Use when building CUDA kernels, converting BitNet-b1.58-2B checkpoints for GPU, or running gpu/generate.py interactive or batch generation.
---

# bitnet.cpp GPU kernels

GPU work lives under `gpu/` (see `gpu/README.md`). It targets W2A8 (2-bit weights × 8-bit activations) for BitNet-b1.58-2B-4T. Run commands from `gpu/` unless noted.

## Environment

```bash
conda create --name bitnet-gpu "python<3.13"
conda activate bitnet-gpu
pip install -r requirements.txt
```

Use `gpu/requirements.txt` when working inside `gpu/`.

## Build kernels + smoke test

```bash
cd bitnet_kernels
bash compile.sh
cd ..
python test.py
```

## Convert checkpoint for GPU inference

```bash
mkdir -p checkpoints
huggingface-cli download microsoft/bitnet-b1.58-2B-4T-bf16 \
  --local-dir ./checkpoints/bitnet-b1.58-2B-4T-bf16

python ./convert_safetensors.py \
  --safetensors_file ./checkpoints/bitnet-b1.58-2B-4T-bf16/model.safetensors \
  --output checkpoints/model_state.pt \
  --model_name 2B

python ./convert_checkpoint.py --input ./checkpoints/model_state.pt
rm ./checkpoints/model_state.pt
```

`convert_safetensors.py`: `--safetensors_file` (required), `--output` (default `./checkpoints/model_state.pt`), `--model_name` (default `2B`).

`convert_checkpoint.py`: `--input` path to the torch checkpoint; writes packed GPU weights (including `model_state_fp16.pt` / `model_state_int2.pt` under the checkpoint dir used by `generate.py`).

## Generate

```bash
python3 ./generate.py ./checkpoints/ --interactive --chat_format
```

`generate.py` uses Python Fire. Signature:

```text
main(ckpt_dir: str, interactive: bool = False, chat_format: bool = False, sampling: bool = False)
```

| Arg | Role |
|-----|------|
| `ckpt_dir` | Directory with `model_state_fp16.pt` and `model_state_int2.pt` |
| `--interactive` | Read prompts from stdin |
| `--chat_format` | Wrap prompts with the chat template |
| `--sampling` | Enable sampling (temperature / top-p from `GenArgs`) |

Needs a CUDA device. Optional: set `NO_CUDA_GRAPHS` in the environment to disable CUDA graphs.

## Scope

- This skill is GPU-only. For CPU `setup_env.py` / `run_inference.py`, use `bitnet-cpp`.
- Tokenizer expects `./tokenizer.model` relative to the working directory used by `generate.py` (see `gpu/generate.py`).
