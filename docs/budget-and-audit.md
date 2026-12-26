# LoRA parameter budget & matched-prompt audit

Two lightweight, CPU-only CLI commands validate configs and published evaluation pairs without downloading weights or allocating a GPU:

## 1. Analytical parameter & VRAM budget (`lora-recipe budget`)

```bash
lora-recipe budget --config configs/qwen-0.5b-lora.yaml
lora-recipe budget --config configs/qlora-7b-gpu.yaml
```

- Computes exact LoRA trainable parameters per layer for GQA architectures (`Qwen2.5-0.5B`, `Qwen2.5-7B`, `Mistral-7B-v0.3`). On `configs/qwen-0.5b-lora.yaml`, this reproduces the published `train_run.json` count (`2,162,688` trainable of `496,195,456` total) to the exact parameter.
- Validates `RunConfig` invariants (`r > 0`, `alpha > 0`, `0 <= dropout < 1`, known `target_modules`, `lr > 0`, `max_len >= 16`) before any checkpoint download.
- Reports an analytical memory breakdown (base weights in NF4/bf16/fp32, fp32 adapter weights/grads, AdamW states, coarse activations). These figures are analytical estimates, not measured GPU peak VRAM readings.

## 2. Lineage parity & significance audit (`lora-recipe audit`)

```bash
lora-recipe audit \
  --base results/matched-prompt-qwen/eval-base-modes.json \
  --adapter results/matched-prompt-qwen/eval-lora-modes.json
```

- Fails non-zero if `model`, `test_data_hash`, `prompt_modes`, or sample size `n` differ between base and adapter reports, or if either report was produced with `git_dirty: true`.
- Reports Wilson 95% confidence intervals and two-proportion z-test p-values per matched prompt mode.

## 3. Strict JSON scoring (`lora_recipe.scoring`)

`evaluate.py` delegates scoring to `lora_recipe.scoring` (no `torch` import), keeping legacy `exact_match` intact while adding:
- `strict_exact_match`: exact key set (rejects extra hallucinated keys) and strict JSON types (rejects Python's `True == 1` / `False == 0` coercion and `NaN`/`Inf`).
- `exact_match_ci95`, `strict_exact_match_ci95`, and `failure_breakdown` (`invalid_json`, `missing_key`, `extra_key`, `type_mismatch`, `value_mismatch`).
