# A LoRA recipe with a prompted baseline

![CI](https://github.com/lyftium/lora-finetune-recipe/actions/workflows/ci.yml/badge.svg)

**Abstract.** Fine-tuning reports often score an adapter against a base model that was given no examples. This repository is a small command-line recipe that scores a base model, trains a LoRA adapter, scores the same held-out set again, and stores the git commit, config hash, and data hash with the report. On one synthetic annotation-to-JSON task (100 held-out examples, `test_data_hash` `b89f85e0adae4406`), few-shot prompting of Qwen2.5-0.5B-Instruct reached exact match 0.80. A LoRA adapter reached exact match 0.97 and JSON validity 1.00, but that adapter was scored unprompted, where the base model scored exact match 0.00. The two scores share a test hash and greedy decoding with at most 48 new tokens; they do not share a prompt. They do not establish a controlled adapter gain. A separate prompt-matched synthetic task, recorded on a Kaggle T4, is reported on its own and is not pooled with these figures.

**Keywords:** LoRA, QLoRA, parameter-efficient fine-tuning, prompted baseline, exact match, synthetic annotation

[Demo](docs/DEMO.md) · [Benchmark](BENCHMARK.md) · [Kaggle notebook](https://www.kaggle.com/code/lyftium/lora-fine-tuning-baseline-vs-adapter) · [Prompted baseline](docs/prompted-baseline.md)

## Method

The task is synthetic drawing-annotation text mapped to a fixed JSON schema. Three closed formats are used: a feature-control frame, a symmetric dimension, and a bill-of-materials row. Train and test rows are drawn from different seeds and de-duplicated. Decoding is greedy. Scores are `json_valid` and `exact_match`, including exact match by annotation kind.

The published CPU run uses `configs/qwen-0.5b-lora.yaml`: Qwen2.5-0.5B-Instruct, 400 train examples, 100 test examples, seed 0, learning rate 0.0002, batch size 8, 150 steps, maximum length 96, and at most 48 new tokens. LoRA rank 16, alpha 32, and dropout 0.05 are applied to `q_proj`, `k_proj`, `v_proj`, and `o_proj`. The training loop is a plain PyTorch loop; the loss is computed on answer tokens only. The recorded stack is torch 2.5.1+cpu, transformers 4.46.3, and peft 0.13.2, on 8 CPU cores.

The base model is also scored on the same held-out hash under three prompt modes: unprompted, schema, and schema plus one fixed example per annotation kind (three-shot). QLoRA (4-bit NF4, bf16 compute) is implemented and refused on CPU rather than silently rewritten as LoRA. `configs/qlora-7b-gpu.yaml` is present and has not been run. `configs/tiny-ddp.yaml` is a two-process CPU check of the training loop, not a quality experiment.

A second, distinct task (calendar, order, and sensor lines to JSON) was measured in [`notebook.ipynb`](notebook.ipynb) and [`results/kaggle-t4-synthetic-json/report.json`](results/kaggle-t4-synthetic-json/report.json). It uses 400 train and 150 held-out examples, the same base model and LoRA rank, alpha 32, dropout 0.05, 150 steps, batch 8, seed 0, learning rate 0.0002, and at most 64 new tokens. The recorded device is a Tesla T4 (torch 2.11.0+cu128, transformers 5.16.1, peft 0.20.0). That run compares a plain-prompt base, a schema-plus-three-shot base, and a LoRA adapter under the plain prompt. It is not the annotation task above.

## Results

Tables below are the published measurements. They are not recomputed here. Full notes are in [BENCHMARK.md](BENCHMARK.md).

### Annotation task (CPU)

Same 100 held-out examples (`test_data_hash` `b89f85e0adae4406`). Prompt-mode scores are from [`results/prompted-baseline-qwen/eval-base-modes.json`](results/prompted-baseline-qwen/eval-base-modes.json). The adapter row is from [`results/qwen-0.5b-lora/eval-lora.json`](results/qwen-0.5b-lora/eval-lora.json).

| Condition | JSON valid | Exact match |
|---|---:|---:|
| Base, unprompted | 0.66 | 0.00 |
| Base, schema | 0.78 | 0.03 |
| Base, schema + three-shot | 1.00 | 0.80 |
| LoRA, unprompted | 1.00 | 0.97 |

On that adapter report, exact match by kind is 0.9 for feature-control frames, 1.0 for dimensions, and 1.0 for bill-of-materials rows. Published kind counts on this test hash are n=30, n=33, and n=37. The unprompted base is 0.00 on each kind. Three adapter errors remain, all feature-control frames.

Training, from [`results/qwen-0.5b-lora/train_run.json`](results/qwen-0.5b-lora/train_run.json): 2,162,688 trainable parameters of 496,195,456 (recorded fraction 0.004359), 150 steps, 558.9 seconds, first-step loss 2.2335 and last-step loss 0.0003. The training record has `git_sha: unknown` and config hash `96afd7dff9cf`. Adapter evaluation is from commit `26853b1ded16`. The prompted-baseline file records git SHA `8a5ea34bb350` and `git_dirty: true`. No pretrained adapter from the 0.97 run is published.

### Separate T4 task (not pooled)

From [`results/kaggle-t4-synthetic-json/report.json`](results/kaggle-t4-synthetic-json/report.json), 150 held-out examples:

| Condition | JSON valid | Exact match | Exact event | Exact order | Exact sensor |
|---|---:|---:|---:|---:|---:|
| Base, plain prompt | 0.6733333 | 0.00 | 0.00 | 0.00 | 0.00 |
| Base, schema + three-shot | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| LoRA, same plain prompt | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Recorded training time is 84.3 seconds, with the same trainable count 2,162,688 of 496,195,456. The adapter improved on the plain-prompt base. The schema-plus-three-shot base already scored exact match 1.00, so the held-out set does not show that fine-tuning was required. The GPU run was not repeated for this publication, and its adapter is not in the repository. Public notebook: [Baseline vs Adapter](https://www.kaggle.com/code/lyftium/lora-fine-tuning-baseline-vs-adapter).

## Limits

- The 0.80 few-shot score and the 0.97 adapter score use different prompt modes. Same data hash and the same decoding cap do not make the comparison matched.
- Both tasks are synthetic, narrow, and fixed-format, each with one seed. They are not measurements on real drawings or production text.
- Exact match is only the published held-out set.
- The QLoRA 7B config has not been run. Two-process `tiny-ddp` checks loop mechanics only.
- Training provenance for the CPU adapter is `git_sha: unknown`. The prompted-baseline report was written from a dirty worktree.
- Reproducing the 0.97 row requires training again. The original adapter is not published, and a new run is not guaranteed to match these files.

## Reproduction

Python 3.11+. The CPU smoke path does not download Qwen. Expected output and the published run conditions are in [`docs/DEMO.md`](docs/DEMO.md).

```bash
python -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
pip install -r requirements.lock -r requirements-dev.txt && pip install --no-deps -e .
pytest
lora-recipe run --config configs/tiny-cpu.yaml
```

The measured Qwen path, which downloads weights:

```bash
lora-recipe run --config configs/qwen-0.5b-lora.yaml
lora-recipe eval --config configs/qwen-0.5b-lora.yaml --adapter outputs/qwen-0.5b-lora/adapter
lora-recipe eval --config configs/qwen-0.5b-lora.yaml --all-prompt-modes \
  --out results/prompted-baseline-qwen/eval-base-modes.json
```

Optional two-process CPU check, not a quality run:

```bash
torchrun --nproc_per_node=2 -m lora_recipe.cli run --config configs/tiny-ddp.yaml --distributed --skip-baseline
```

| Path | Role |
|---|---|
| `src/lora_recipe/` | data, model, train, evaluate, lineage |
| `configs/` | `tiny-cpu`, `tiny-ddp`, `qwen-0.5b-lora`, `qlora-7b-gpu` |
| `docs/resume.md` | `checkpoint.pt` and `--resume-from` |
| `docs/model-ingest.md` | no casual `trust_remote_code` |
| `docs/distributed-training.md` | what the DDP path does and does not show |
| `labs/ddp-token-weighting/` | CPU NumPy note on mean-of-means versus token-weighted loss |

Still open, and not claimed as done: rescore base and adapter under one prompt and one decoding setup with clean commit provenance; run `qlora-7b-gpu` and add its report; serve the adapter and compare served outputs to the offline file.

[Demo](docs/DEMO.md) · [Benchmark](BENCHMARK.md) · [MIT license](LICENSE)
