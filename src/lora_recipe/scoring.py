"""Pure-Python scoring for structured JSON extraction outputs.

Keeps scoring testable without importing torch and separates:
- json_valid: output contains a parseable JSON object
- exact_match: every expected key equals the gold value (legacy metric)
- strict_exact_match: exact key set (no extra hallucinated keys), strict JSON
  types (rejects Python's ``True == 1`` / ``False == 0`` trap and NaN/Inf)
- failure_breakdown: counts of invalid_json, missing_key, extra_key,
  type_mismatch, and value_mismatch
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any


def first_json(text: str) -> dict[str, Any] | None:
    """Parse the first JSON object in ``text`` (code fences and trailing text allowed)."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _strict_value_equal(pred_val: Any, gold_val: Any) -> tuple[bool, bool]:
    """Return ``(type_ok, value_ok)`` without Python's bool-as-int equality trap."""
    if isinstance(gold_val, bool):
        if not isinstance(pred_val, bool):
            return False, False
        return True, pred_val is gold_val
    if isinstance(pred_val, bool):
        return False, False

    if isinstance(gold_val, int):
        if isinstance(pred_val, int):
            return True, pred_val == gold_val
        return False, False

    if isinstance(gold_val, float):
        if isinstance(pred_val, (int, float)):
            if not math.isfinite(float(pred_val)):
                return False, False
            return True, math.isclose(float(pred_val), gold_val, rel_tol=0.0, abs_tol=1e-9)
        return False, False

    if isinstance(gold_val, str):
        if not isinstance(pred_val, str):
            return False, False
        return True, pred_val == gold_val

    if isinstance(gold_val, list):
        if not isinstance(pred_val, list):
            return False, False
        if len(pred_val) != len(gold_val):
            return True, False
        for pv, gv in zip(pred_val, gold_val, strict=True):
            t_ok, v_ok = _strict_value_equal(pv, gv)
            if not t_ok:
                return False, False
            if not v_ok:
                return True, False
        return True, True

    if isinstance(gold_val, dict):
        if not isinstance(pred_val, dict):
            return False, False
        if set(pred_val.keys()) != set(gold_val.keys()):
            return True, False
        for k, gv in gold_val.items():
            t_ok, v_ok = _strict_value_equal(pred_val[k], gv)
            if not t_ok:
                return False, False
            if not v_ok:
                return True, False
        return True, True

    return type(pred_val) is type(gold_val), pred_val == gold_val


@dataclass(frozen=True)
class PredictionScore:
    json_valid: bool
    exact_match: bool
    strict_exact_match: bool
    failure_mode: str


def score_prediction(text: str, gold: dict[str, Any]) -> PredictionScore:
    """Score one model output string against a parsed gold JSON dictionary."""
    pred = first_json(text)
    if pred is None:
        return PredictionScore(False, False, False, "invalid_json")

    legacy_ok = all(pred.get(k) == v for k, v in gold.items())

    missing = set(gold.keys()) - set(pred.keys())
    if missing:
        return PredictionScore(True, legacy_ok, False, "missing_key")

    extra = set(pred.keys()) - set(gold.keys())
    if extra:
        return PredictionScore(True, legacy_ok, False, "extra_key")

    for k, gv in gold.items():
        type_ok, val_ok = _strict_value_equal(pred[k], gv)
        if not type_ok:
            return PredictionScore(True, legacy_ok, False, "type_mismatch")
        if not val_ok:
            return PredictionScore(True, legacy_ok, False, "value_mismatch")

    return PredictionScore(True, legacy_ok, True, "ok")


def wilson_ci95(successes: int, total: int) -> tuple[float, float]:
    """Return a 95% Wilson score interval ``(low, high)`` rounded to 4 decimals."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z * z) / (4.0 * total * total))
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def summarize_predictions(
    rows: list[dict[str, Any]],
    texts: list[str],
    *,
    prompt_mode: str = "unprompted",
) -> dict[str, Any]:
    """Aggregate scores over a held-out split."""
    if len(rows) != len(texts):
        raise ValueError(f"row/text length mismatch: {len(rows)} != {len(texts)}")
    n = len(rows)
    if n == 0:
        raise ValueError("cannot summarize an empty evaluation split")

    valid = exact = strict = 0
    by_kind: dict[str, list[int]] = {}
    strict_by_kind: dict[str, list[int]] = {}
    failures: dict[str, int] = {
        "invalid_json": 0,
        "missing_key": 0,
        "extra_key": 0,
        "type_mismatch": 0,
        "value_mismatch": 0,
    }

    for r, t in zip(rows, texts, strict=True):
        gold = json.loads(r["target"]) if isinstance(r["target"], str) else r["target"]
        sc = score_prediction(t, gold)
        valid += int(sc.json_valid)
        exact += int(sc.exact_match)
        strict += int(sc.strict_exact_match)
        if sc.failure_mode != "ok":
            failures[sc.failure_mode] += 1
        by_kind.setdefault(r["kind"], []).append(int(sc.exact_match))
        strict_by_kind.setdefault(r["kind"], []).append(int(sc.strict_exact_match))

    return {
        "n": n,
        "prompt_mode": prompt_mode,
        "json_valid": round(valid / n, 4),
        "exact_match": round(exact / n, 4),
        "strict_exact_match": round(strict / n, 4),
        "exact_match_ci95": list(wilson_ci95(exact, n)),
        "strict_exact_match_ci95": list(wilson_ci95(strict, n)),
        "exact_match_by_kind": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_kind.items())},
        "strict_exact_match_by_kind": {
            k: round(sum(v) / len(v), 4) for k, v in sorted(strict_by_kind.items())
        },
        "failure_breakdown": failures,
    }
