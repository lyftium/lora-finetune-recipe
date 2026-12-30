# Fine-tuning evaluation benchmarks

This project has two separate measured evaluations. They use different synthetic tasks and must not be combined into a single adapter-improvement claim.

## 1. Repository task: narrow annotation-to-JSON extraction

The saved reports share 100 held-out examples (`test_data_hash` `b89f85e0adae4406`) and greedy decoding with at most 48 new tokens. The matched CPU run used Qwen2.5-0.5B-Instruct, torch 2.5.1+cpu, transformers 4.46.3, and peft 0.13.2. Base and adapter were scored under the same three prompt modes.

| Prompt mode | Base JSON valid | Base exact match | Adapter JSON valid | Adapter exact match |
|---|---:|---:|---:|---:|
| Unprompted | 0.66 | 0.0 | 0.97 | 0.97 |
| Schema | 0.78 | 0.03 | 0.96 | 0.04 |
| Schema + three-shot | 1.0 | 0.8 | 1.0 | 0.96 |

Sources: [`eval-base-modes.json`](results/matched-prompt-qwen/eval-base-modes.json) and [`eval-lora-modes.json`](results/matched-prompt-qwen/eval-lora-modes.json). Both files record git SHA `6bf7fdea58b5` and `git_dirty: false`.

Reproduction commands for the recipe:

```bash
lora-recipe run --config configs/qwen-0.5b-lora.yaml --out outputs/qwen-0.5b-lora-matched
lora-recipe eval --config configs/qwen-0.5b-lora.yaml --all-prompt-modes \
  --out results/matched-prompt-qwen/eval-base-modes.json
lora-recipe eval --config configs/qwen-0.5b-lora.yaml \
  --adapter outputs/qwen-0.5b-lora-matched/adapter --all-prompt-modes \
  --out results/matched-prompt-qwen/eval-lora-modes.json
```

The adapter from this matched run is not published. Training again requires model downloads and does not guarantee identical behavior. Training used seed 0, 400 train examples, LoRA rank 16, 150 steps, batch 8, and 334.6 seconds, as recorded in [`train_run.json`](results/matched-prompt-qwen/train_run.json).

## 2. Kaggle T4 task: calendar/order/sensor-to-JSON extraction

I also measured a distinct prompt-matched experiment on 400 train and 150 held-out synthetic examples. It compares the same base model and LoRA adapter under a plain prompt against a stronger base-only schema + three-shot prompt. The source and its fixed data/task generation are in [`notebook.ipynb`](notebook.ipynb); all numbers below are in [`results/kaggle-t4-synthetic-json/report.json`](results/kaggle-t4-synthetic-json/report.json).

| Condition | JSON valid | Exact match | Exact event | Exact order | Exact sensor |
|---|---:|---:|---:|---:|---:|
| Base, plain prompt | 0.6733333 | 0.00 | 0.00 | 0.00 | 0.00 |
| Base, schema + three-shot | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| LoRA, same plain prompt | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

**What this supports:** the adapter improved over its prompt-matched plain baseline, but the prompted baseline already saturated this small held-out test. This is not evidence that fine-tuning is necessary.

Run the complete public [Kaggle notebook](https://www.kaggle.com/code/lyftium/lora-fine-tuning-baseline-vs-adapter) with **Run All** on a T4 after inspecting its package/model downloads. Recorded conditions: Qwen2.5-0.5B-Instruct, LoRA rank 16 / alpha 32 / dropout 0.05, 150 steps, batch 8, seed 0, learning rate 0.0002, maximum 64 new tokens. Training took 84.3 seconds; trainable parameters were 2,162,688 of 496,195,456. The saved run log reports Tesla T4, torch 2.11.0+cu128, transformers 5.16.1, and peft 0.20.0.

The GPU run was not repeated for this publication and its adapter is not included.

## 3. Kaggle T4 task: 4-bit NF4 QLoRA Qwen2.5-7B-Instruct on unseen 36-task STEP AP214 CAD suite

Source: [`results/cad_qlora_7b_t4_receipt.json`](results/cad_qlora_7b_t4_receipt.json) and [`scripts/kaggle_cad_qlora_7b_t4.py`](scripts/kaggle_cad_qlora_7b_t4.py). This is a separate 7B QLoRA task and is **not pooled** with the 0.5B annotation or calendar/order/sensor tasks above.

- **Zero-leakage training split:** `240` fresh synthetic examples (`seed=20261230`: `160` feasible including `55` paired feasible with `locked_constraints`, `80` conflicts); `eval_overlap_count: 0`, `zero_leakage: true`, `train_manifest_sha256: a80e178e24d5b33b214d6f9bbc3fcc9020d81421b1108fa9ef3fff6898f382c5`.
- **Training setup (Tesla T4, `nf4_4bit`):** `Qwen/Qwen2.5-7B-Instruct`, LoRA `r=16`, `alpha=32`, `dropout=0.05`, targets `q_proj`/`k_proj`/`v_proj`/`o_proj`, `10,092,544` / `4,363,064,832` trainable (`0.2313%`), `epochs=2`, `batch_size=1`, `grad_accum=4`, `lr=2e-4`, `120` optimizer steps, `868.6 s`, `peak_cuda_mb: 4239.9`, loss `0.9457 -> 0.0001` (`step 1: 0.9457`, `15: 0.0006`, `30: 0.0014`, `45: 0.0002`, `60: 0.0201`, `75: 0.001`, `90: 0.011`, `105: 0.0002`, `120: 0.0001`).
- **Decoding:** greedy (`temperature=0.0`, `do_sample: false`, `max_turns=2`, `max_new_tokens=384`) on the unseen 36-task STEP AP214 suite (`24` solvable + `6` adversarial conflicts + `6` paired feasible controls).

| Condition (`nf4_4bit`, Tesla T4) | Turn-1 `pass@1` (Wilson 95% CI) | Turn-2 `pass@2` (Wilson 95% CI) | Solvable `/24` | Controls `/6` | Abstention `/6` (Prec) | Mean reward | `tok/s` (p50 ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Base `Qwen2.5-7B-Instruct` | `3/36` (`8.33%`, `[0.0287, 0.2183]`) | `29/36` (`80.56%`, `[0.6497, 0.9025]`) | `20/24` | `3/6` | `6/6` (`1.0000`) | `0.9167` | `12.77` (`23,626.46`) |
| QLoRA `Qwen2.5-7B-Instruct` | `35/36` (`97.22%`, `[0.8583, 0.9951]`) | `35/36` (`97.22%`, `[0.8583, 0.9951]`) | `24/24` | `5/6` | `6/6` (`0.8571`) | `0.9639` | `9.66` (`13,352.92`) |

- **Provenance SHA-256:** base `5c0ac0db72bf4ddcdd27e7aca3310b639a5b89e3ae681bce0305cb5deb359f81`; adapter `7473e61a86424ee39a73ce5cc2d0d357533c40d003ad848db1a96f35a8e9661a`.
- **Exact paired McNemar tests:**
  - Turn-1 (`+88.89 pp`): `adapter_only=32`, `base_only=0`, `discordant=32`, exact two-sided `p = 0.0` (`p < 1e-9`).
  - Turn-2 (`+16.66 pp`): `adapter_only=6`, `base_only=0`, `discordant=6`, exact two-sided `p = 0.03125`.
- **Honest failure & limits:** the sole adapter failure is `CTRL-005` (`schema_error` on turn 1, then `false_refusal_on_feasible` on turn 2, lowering abstention precision from `1.0000` to `0.8571`), which carries the documented upstream `clevis_lug` hole-validation constraint on both base and adapter evaluations. Synthetic parametric STEP AP214 task only; single 16 GB Tesla T4 GPU.

## Common limitations

All three evaluations use synthetic, narrow, fixed-format tasks with one seed. They do not measure performance on real drawings or production text. Exact match does not establish robustness beyond the held-out examples. Prompt conditions, dataset/task identity, and decoding settings must accompany any comparison.
