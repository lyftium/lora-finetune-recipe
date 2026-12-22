# Demo — LoRA recipe

Run tests and inspect baseline / adapter artefacts. Quote numbers only from the JSON under `results/`.

## Prerequisites

- Python 3.11+
- CPU is enough for the published path

## Quickstart

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
pip install -r requirements.lock -r requirements-dev.txt
pip install --no-deps -e .
pytest -q
bash scripts/demo_resume.sh
```

**Expected:** tests pass; resume script completes.

## Prompt-matched rescore (same held-out set)

```bash
lora-recipe run --config configs/qwen-0.5b-lora.yaml --out outputs/qwen-0.5b-lora-matched
lora-recipe eval --config configs/qwen-0.5b-lora.yaml --all-prompt-modes \
  --out results/matched-prompt-qwen/eval-base-modes.json
lora-recipe eval --config configs/qwen-0.5b-lora.yaml \
  --adapter outputs/qwen-0.5b-lora-matched/adapter --all-prompt-modes \
  --out results/matched-prompt-qwen/eval-lora-modes.json
```

Compare with published [`eval-base-modes.json`](../results/matched-prompt-qwen/eval-base-modes.json) and [`eval-lora-modes.json`](../results/matched-prompt-qwen/eval-lora-modes.json). A new training run is not guaranteed to match those files. The adapter is not published.

## Limitations

- Published annotation-task scores are prompt-matched: unprompted exact match 0.0 vs 0.97, schema 0.03 vs 0.04, three-shot 0.8 vs 0.96
- Python 3.11+ is required; the CPU torch install is separate from the locked dependencies
- `tiny-ddp` is two-process mechanics, not multi-GPU quality
- QLoRA 7B config is written but not run here
