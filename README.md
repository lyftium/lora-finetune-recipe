# A LoRA recipe with a prompted baseline

![CI](https://github.com/lyftium/lora-finetune-recipe/actions/workflows/ci.yml/badge.svg)

**Abstract.** Fine-tuning reports often score an adapter against a base model that was given a different prompt. This repository is a small command-line recipe that scores a base model, trains a LoRA adapter, scores the same held-out set again, and stores the git commit, config hash, and data hash with the report. On one synthetic annotation-to-JSON task (100 held-out examples, `test_data_hash` `b89f85e0adae4406`), base and adapter were rescored under the same three prompt modes, greedy decoding, and at most 48 new tokens. Under the unprompted instruction, Qwen2.5-0.5B-Instruct reached exact match 0.0 and the LoRA adapter reached 0.97. Under schema plus three-shot, the base reached 0.8 and the adapter 0.96. Under the schema-only prompt, the base reached 0.03 and the adapter 0.04. These pairs share the test hash, the prompt mode, and the decoding cap. A separate prompt-matched synthetic task, recorded on a Kaggle T4, is reported on its own and is not pooled with these figures.

**Keywords:** LoRA, QLoRA, parameter-efficient fine-tuning, prompted baseline, exact match, synthetic annotation

[Run explorer](docs/explorer/index.html) · [Demo](docs/DEMO.md) · [Benchmark](BENCHMARK.md) · [Kaggle notebook](https://www.kaggle.com/code/lyftium/lora-fine-tuning-baseline-vs-adapter) · [Prompted baseline](docs/prompted-baseline.md)

## Try it in one minute: the run explorer

[`docs/explorer/index.html`](docs/explorer/index.html) is a single offline page (no network requests, no JavaScript dependencies) generated from the committed result files. Download it and open it in a browser. It shows:

- **One-minute summary:** the question, base vs adapter exact match under the unprompted and three-shot prompts, parameter cost, and the lineage audit verdict.
- **Prompt modes:** base vs adapter per prompt mode with Wilson 95% intervals and two-proportion p-values from `lora-recipe audit`, plus exact match by annotation kind.
- **Try the task:** the exact prompt each mode sends for nine synthetic held-out rows, the gold JSON, and a box to type an answer and score it with a browser port of the strict scorer. On load the page re-scores nine recorded cases and shows whether it agrees with the Python scorer.
- **Training, lineage and budget:** the 150-step loss curve, git SHA, config and data hashes for each file, and the analytical LoRA/QLoRA memory estimate for the committed configs.

Rebuild or check it without torch (Python 3.11+ and PyYAML only):

```bash
PYTHONPATH=src python -m lora_recipe.cli explorer          # writes docs/explorer/index.html
PYTHONPATH=src python -m lora_recipe.cli explorer --check  # CI: fails if the page is stale
```

Design decisions: the page reads only committed JSON and pure-Python code (data generator, scorer, audit, budget), so it cannot show a number that is not in the repository. The held-out split is regenerated and its hash is compared with the published `test_data_hash`. The output is byte-for-byte deterministic, and CI fails when results change without the page being rebuilt. Nothing in the page is a new model measurement.

```mermaid
flowchart LR
  G[data.py synthetic generator] --> T[train.py LoRA, answer-token loss]
  G --> E[evaluate.py 3 prompt modes]
  T --> E
  E --> R[results/*.json with git SHA, config and data hashes]
  R --> A[audit.py lineage + Wilson CI + p-value]
  R --> X[explorer.py offline HTML]
  A --> X
  B[budget.py analytical VRAM] --> X
```

## Method

The task is synthetic drawing-annotation text mapped to a fixed JSON schema. Three closed formats are used: a feature-control frame, a symmetric dimension, and a bill-of-materials row. Train and test rows are drawn from different seeds and de-duplicated. Decoding is greedy. Scores are `json_valid` and `exact_match`, including exact match by annotation kind.

The matched CPU run uses `configs/qwen-0.5b-lora.yaml`: Qwen2.5-0.5B-Instruct, 400 train examples, 100 test examples, seed 0, learning rate 0.0002, batch size 8, 150 steps, maximum length 96, and at most 48 new tokens. LoRA rank 16, alpha 32, and dropout 0.05 are applied to `q_proj`, `k_proj`, `v_proj`, and `o_proj`. The training loop is a plain PyTorch loop; the loss is computed on answer tokens only. Training used the unprompted instruction. The recorded stack is torch 2.5.1+cpu, transformers 4.46.3, and peft 0.13.2.

After training, the base model and the adapter were each scored on the same held-out hash under three prompt modes: unprompted, schema, and schema plus one fixed example per annotation kind (three-shot). QLoRA (4-bit NF4, bf16 compute) is implemented and refused on CPU rather than silently rewritten as LoRA. `configs/qlora-7b-gpu.yaml` is present and has not been run. `configs/tiny-ddp.yaml` is a two-process CPU check of the training loop, not a quality experiment.

A second, distinct task (calendar, order, and sensor lines to JSON) was measured in [`notebook.ipynb`](notebook.ipynb) and [`results/kaggle-t4-synthetic-json/report.json`](results/kaggle-t4-synthetic-json/report.json). It uses 400 train and 150 held-out examples, the same base model and LoRA rank, alpha 32, dropout 0.05, 150 steps, batch 8, seed 0, learning rate 0.0002, and at most 64 new tokens. The recorded device is a Tesla T4 (torch 2.11.0+cu128, transformers 5.16.1, peft 0.20.0). That run compares a plain-prompt base, a schema-plus-three-shot base, and a LoRA adapter under the plain prompt. It is not the annotation task above.

## Results

Tables below are the published measurements. They are not recomputed here. Full notes are in [BENCHMARK.md](BENCHMARK.md).

### Annotation task (CPU, prompt-matched)

Same 100 held-out examples (`test_data_hash` `b89f85e0adae4406`). Base scores are from [`results/matched-prompt-qwen/eval-base-modes.json`](results/matched-prompt-qwen/eval-base-modes.json). Adapter scores are from [`results/matched-prompt-qwen/eval-lora-modes.json`](results/matched-prompt-qwen/eval-lora-modes.json). Both files record git SHA `6bf7fdea58b5` and `git_dirty: false`.

| Prompt mode | Base JSON valid | Base exact match | Adapter JSON valid | Adapter exact match |
|---|---:|---:|---:|---:|
| Unprompted | 0.66 | 0.0 | 0.97 | 0.97 |
| Schema | 0.78 | 0.03 | 0.96 | 0.04 |
| Schema + three-shot | 1.0 | 0.8 | 1.0 | 0.96 |

On the unprompted adapter report, exact match by kind is 0.9 for feature-control frames, 1.0 for dimensions, and 1.0 for bill-of-materials rows. Kind counts on this test hash are n=30, n=33, and n=37. The unprompted base is 0.0 on each kind. On the three-shot adapter report, exact match by kind is 0.9, 0.9697, and 1.0. Three-shot base exact match by kind is 0.3333, 1.0, and 1.0.

Training, from [`results/matched-prompt-qwen/train_run.json`](results/matched-prompt-qwen/train_run.json): 2,162,688 trainable parameters of 496,195,456 (recorded fraction 0.004359), 150 steps, 334.6 seconds, first-step loss 2.2335 and last-step loss 0.0002. The training record has git SHA `6bf7fdea58b5`, `git_dirty: false`, data hash `4b4a9767563592d1`, and config hash `f86d405df833` (the fingerprint includes `output_dir`). Eval files use config hash `96afd7dff9cf` from the unmodified YAML. No pretrained adapter from this run is published.

### Separate T4 task (not pooled)

From [`results/kaggle-t4-synthetic-json/report.json`](results/kaggle-t4-synthetic-json/report.json), 150 held-out examples:

| Condition | JSON valid | Exact match | Exact event | Exact order | Exact sensor |
|---|---:|---:|---:|---:|---:|
| Base, plain prompt | 0.6733333 | 0.00 | 0.00 | 0.00 | 0.00 |
| Base, schema + three-shot | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| LoRA, same plain prompt | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Recorded training time is 84.3 seconds, with the same trainable count 2,162,688 of 496,195,456. The adapter improved on the plain-prompt base. The schema-plus-three-shot base already scored exact match 1.00, so the held-out set does not show that fine-tuning was required. The GPU run was not repeated for this publication, and its adapter is not in the repository. Public notebook: [Baseline vs Adapter](https://www.kaggle.com/code/lyftium/lora-fine-tuning-baseline-vs-adapter).

### Separate 7B QLoRA CAD task (Kaggle T4, not pooled)

From [`results/cad_qlora_7b_t4_receipt.json`](results/cad_qlora_7b_t4_receipt.json) and [`scripts/kaggle_cad_qlora_7b_t4.py`](scripts/kaggle_cad_qlora_7b_t4.py), `Qwen/Qwen2.5-7B-Instruct` quantized to 4-bit NF4 (`r=16`, `alpha=32`, `dropout=0.05`, `q_proj`/`k_proj`/`v_proj`/`o_proj`, `10,092,544` / `4,363,064,832` trainable = `0.2313%`, `epochs=2`, `120` optimizer steps, `868.6s`, `peak_cuda_mb: 4239.9`, loss `0.9457 -> 0.0001`) trained on `240` fresh synthetic STEP AP214 examples (`eval_overlap_count: 0`, `zero_leakage: true`) and evaluated on the unseen 36-task suite (`24` solvable + `6` conflicts + `6` paired controls, greedy `temperature=0.0`, 2-turn verifier feedback):

| Model (`nf4_4bit`, Tesla T4) | Turn-1 `pass@1` (Wilson 95% CI) | Turn-2 `pass@2` (Wilson 95% CI) | Solvable `/24` | Controls `/6` | Abstention `/6` (Prec) | Mean reward |
|---|---:|---:|---:|---:|---:|---:|
| Base `Qwen2.5-7B-Instruct` | `3/36` (`8.33%`, `[0.0287, 0.2183]`) | `29/36` (`80.56%`, `[0.6497, 0.9025]`) | `20/24` | `3/6` | `6/6` (`1.0000`) | `0.9167` |
| **QLoRA `Qwen2.5-7B-Instruct`** | **`35/36` (`97.22%`, `[0.8583, 0.9951]`)** | **`35/36` (`97.22%`, `[0.8583, 0.9951]`)** | **`24/24`** | **`5/6`** | **`6/6` (`0.8571`)** | **`0.9639`** |

Exact paired McNemar tests: turn-1 `+88.89 pp` (`adapter_only=32`, `base_only=0`, exact two-sided `p = 0.0`, `< 1e-9`); turn-2 `+16.66 pp` (`adapter_only=6`, `base_only=0`, `p = 0.03125`). Full notes and the single `CTRL-005` failure are in [BENCHMARK.md](BENCHMARK.md).

## Limits

- Both annotation-task models were scored under the same prompt modes. The adapter was trained on the unprompted instruction, so the schema-only adapter score is a prompt-shift measurement, not a second training run.
- Both tasks are synthetic, narrow, and fixed-format, each with one seed. They are not measurements on real drawings or production text.
- Exact match is only the published held-out set.
- The QLoRA 7B config has not been run. Two-process `tiny-ddp` checks loop mechanics only.
- Reproducing the adapter rows requires training again. The adapter from this matched run is not published, and a new run is not guaranteed to match these files.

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
lora-recipe run --config configs/qwen-0.5b-lora.yaml --out outputs/qwen-0.5b-lora-matched
lora-recipe eval --config configs/qwen-0.5b-lora.yaml --all-prompt-modes \
  --out results/matched-prompt-qwen/eval-base-modes.json
lora-recipe eval --config configs/qwen-0.5b-lora.yaml \
  --adapter outputs/qwen-0.5b-lora-matched/adapter --all-prompt-modes \
  --out results/matched-prompt-qwen/eval-lora-modes.json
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
| `docs/budget-and-audit.md` | `lora-recipe budget` (exact GQA param/VRAM estimator) and `lora-recipe audit` (lineage parity + CI95) |

Still open, and not claimed as done: serve the trained 7B QLoRA adapter behind vLLM and compare served outputs to the offline receipt; `configs/qlora-7b-gpu.yaml` itself has not been run on the 0.5B annotation task.

[Demo](docs/DEMO.md) · [Benchmark](BENCHMARK.md) · [MIT license](LICENSE)
