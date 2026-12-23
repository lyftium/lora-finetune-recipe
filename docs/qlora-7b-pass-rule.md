# QLoRA 7B pass rule

Frozen before any QLoRA 7B model output.

## Why this run needs a GPU

`src/lora_recipe/model.py` refuses QLoRA unless CUDA is available. The published
config is `configs/qlora-7b-gpu.yaml`. CPU LoRA on Qwen2.5-0.5B-Instruct is already
published and is a different measurement.

## Hardware

One Kaggle GPU session, machine shape `NvidiaTeslaT4`. Record `nvidia-smi`,
`torch.cuda.is_available()`, device name, and `torch.cuda.is_bf16_supported()`.

The published loader uses 4-bit NF4 and `bnb_4bit_compute_dtype=torch.bfloat16`.
If CUDA is missing, or that published loader cannot run on the assigned GPU, stop
and publish the blocker. Do not switch compute dtype after any model score.

## Data and config

- Config: `configs/qlora-7b-gpu.yaml`, unchanged
- Unspecified `RunConfig` defaults that therefore apply: `seed=0`, `max_len=96`,
  `max_new_tokens=48`, `revision=main`
- Splits: `make_splits(2000, 300, seed=0)` from the public generator in this repo
- No private drawings and no employer data

## Protocol

1. One scored run. No retry after scores exist.
2. Score the 4-bit base on the 300 held-out rows under `unprompted`, `schema`,
   and `fewshot`.
3. Train the QLoRA adapter with the published config (500 steps, unprompted
   instruction).
4. Score the adapter on the same held-out hash under the same three prompt modes.
5. Greedy decoding, at most 48 new tokens.
6. Metrics already implemented in `evaluate()`: `json_valid`, `exact_match`,
   `exact_match_by_kind`. `n=300`.

## Decision rule

There is no numeric release gate. Publish the measured scores and the recorded
hashes. Do not add a target after seeing results.

A scored run is complete only when base and adapter scores exist for all three
prompt modes on the same `test_data_hash`.

## Limits that travel with any published score

Synthetic annotation-to-JSON task, one seed, one run, QLoRA 7B. Not the published
0.5B CPU table. Not a real-drawing score. Adapter weights are not required in the
repository. Schema-mode adapter scores are a prompt-shift measurement because
training used the unprompted instruction.
