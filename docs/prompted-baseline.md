# Prompted vs unprompted baseline

The published Qwen-0.5B scores in `results/matched-prompt-qwen/` put the base
model and the LoRA adapter on the same held-out split and the same prompt mode.
Training still uses the unprompted instruction.

Three eval instruction modes share the **same** held-out split (`test_data_hash`):

| Mode | What the model sees |
|------|---------------------|
| `unprompted` | Format hint only |
| `schema` | Field names and types for each annotation kind |
| `fewshot` | One fixed example per kind, then the query |

```bash
# Compare all three on the base model (or + adapter)
lora-recipe eval --config configs/tiny-cpu.yaml --all-prompt-modes \
  --out results/prompted-baseline-tiny/eval-base-modes.json

lora-recipe eval --config configs/qwen-0.5b-lora.yaml --all-prompt-modes \
  --out results/matched-prompt-qwen/eval-base-modes.json

lora-recipe eval --config configs/qwen-0.5b-lora.yaml \
  --adapter outputs/qwen-0.5b-lora-matched/adapter --all-prompt-modes \
  --out results/matched-prompt-qwen/eval-lora-modes.json
```

Numbers below are measured artefacts — do not invent digits beyond the JSON files.

## Measured (Qwen2.5-0.5B-Instruct, n=100, same `test_data_hash`)

Sources: [`results/matched-prompt-qwen/eval-base-modes.json`](../results/matched-prompt-qwen/eval-base-modes.json) and [`results/matched-prompt-qwen/eval-lora-modes.json`](../results/matched-prompt-qwen/eval-lora-modes.json) — `test_data_hash` `b89f85e0adae4406`.

| Mode | Base json_valid | Base exact_match | Adapter json_valid | Adapter exact_match |
|------|----------------:|-----------------:|-------------------:|--------------------:|
| unprompted | 0.66 | 0.0 | 0.97 | 0.97 |
| schema | 0.78 | 0.03 | 0.96 | 0.04 |
| fewshot | 1.0 | 0.8 | 1.0 | 0.96 |

Reading: under the same prompt, the adapter is higher on unprompted and three-shot exact match. Schema-only exact match stays near the base. Tiny-random model artefacts under `results/prompted-baseline-tiny/` are mechanics-only (all zeros). The adapter from the matched run is not published.
