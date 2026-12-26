"""Evaluation: the same held-out set for the base model and the adapter.

Three scores, because they fail differently:
- json_valid: the output parses as a JSON object (format compliance)
- exact_match: every expected field has the expected value (legacy metric)
- strict_exact_match: exact key set + strict types (no bool-as-int, no extra keys)

Prompt modes (same rows, different instructions):
- unprompted: format hint only (published baseline)
- schema: field names/types shown, no worked examples
- fewshot: one fixed example per annotation kind
"""

from __future__ import annotations

import torch

from .data import render_prompt
from .scoring import first_json as _first_json
from .scoring import summarize_predictions

__all__ = ["_first_json", "evaluate"]


@torch.no_grad()
def evaluate(
    model,
    tok,
    rows: list[dict],
    max_new_tokens: int = 48,
    batch_size: int = 16,
    prompt_mode: str = "unprompted",
) -> dict:
    model.eval()
    decoded: list[str] = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        prompts = [render_prompt(r["text"], prompt_mode) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id
        )
        decoded.extend(
            tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        )
    return summarize_predictions(rows, decoded, prompt_mode=prompt_mode)
