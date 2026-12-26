"""Lineage parity and statistical audit for matched-prompt LoRA vs base reports.

Enforces the repository's core discipline automatically:
1. Base and adapter reports must share the same ``test_data_hash`` and ``model``.
2. Neither report may be produced from a dirty working tree (unless explicitly allowed).
3. Prompt modes being compared must match on both sides.
4. Reports Wilson 95% confidence intervals and two-proportion z-test p-values
   for each matched prompt mode.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .scoring import wilson_ci95


def _two_proportion_p_value(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided pooled z-test p-value for difference between two proportions."""
    if n1 <= 0 or n2 <= 0:
        return 1.0
    p1 = k1 / n1
    p2 = k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(0.0, pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2)))
    if se == 0.0:
        return 1.0 if p1 == p2 else 0.0
    z = abs(p2 - p1) / se
    # Two-sided normal tail via erfc.
    return round(math.erfc(z / math.sqrt(2.0)), 6)


def _extract_mode_scores(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if "scores_by_mode" in report and isinstance(report["scores_by_mode"], dict):
        return report["scores_by_mode"]
    if "scores" in report and isinstance(report["scores"], dict):
        mode = str(report["scores"].get("prompt_mode", "unprompted"))
        return {mode: report["scores"]}
    raise ValueError("report missing 'scores' or 'scores_by_mode'")


def audit_report_pair(
    base_report: dict[str, Any],
    adapter_report: dict[str, Any],
    *,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Verify lineage parity and compute statistical deltas for a base/adapter pair."""
    failures: list[str] = []

    if base_report.get("model") != adapter_report.get("model"):
        failures.append(
            f"model mismatch: base={base_report.get('model')!r} "
            f"adapter={adapter_report.get('model')!r}"
        )
    if base_report.get("test_data_hash") != adapter_report.get("test_data_hash"):
        failures.append(
            f"test_data_hash mismatch: base={base_report.get('test_data_hash')!r} "
            f"adapter={adapter_report.get('test_data_hash')!r}"
        )
    if not allow_dirty:
        if base_report.get("git_dirty") is not False:
            failures.append(f"base report git_dirty={base_report.get('git_dirty')!r}")
        if adapter_report.get("git_dirty") is not False:
            failures.append(f"adapter report git_dirty={adapter_report.get('git_dirty')!r}")

    base_modes = _extract_mode_scores(base_report)
    adapter_modes = _extract_mode_scores(adapter_report)
    if set(base_modes.keys()) != set(adapter_modes.keys()):
        failures.append(
            f"prompt_modes mismatch: base={sorted(base_modes)} adapter={sorted(adapter_modes)}"
        )

    comparisons: dict[str, Any] = {}
    for mode in sorted(set(base_modes.keys()) & set(adapter_modes.keys())):
        bm = base_modes[mode]
        am = adapter_modes[mode]
        n_base = int(bm["n"])
        n_adp = int(am["n"])
        if n_base != n_adp:
            failures.append(f"mode {mode!r}: sample size mismatch ({n_base} != {n_adp})")
        k_base = round(float(bm["exact_match"]) * n_base)
        k_adp = round(float(am["exact_match"]) * n_adp)
        delta = round(float(am["exact_match"]) - float(bm["exact_match"]), 4)
        comparisons[mode] = {
            "n": n_base,
            "base_exact_match": float(bm["exact_match"]),
            "base_ci95": list(wilson_ci95(k_base, n_base)),
            "adapter_exact_match": float(am["exact_match"]),
            "adapter_ci95": list(wilson_ci95(k_adp, n_adp)),
            "delta_exact_match": delta,
            "two_prop_p_value": _two_proportion_p_value(k_base, n_base, k_adp, n_adp),
        }

    return {
        "schema_version": "lora_recipe.audit.v1",
        "ok": len(failures) == 0,
        "model": base_report.get("model"),
        "test_data_hash": base_report.get("test_data_hash"),
        "git_sha_base": base_report.get("git_sha"),
        "git_sha_adapter": adapter_report.get("git_sha"),
        "failures": failures,
        "comparisons": comparisons,
    }


def audit_report_files(
    base_path: Path,
    adapter_path: Path,
    *,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    base_report = json.loads(base_path.read_text(encoding="utf-8"))
    adapter_report = json.loads(adapter_path.read_text(encoding="utf-8"))
    return audit_report_pair(base_report, adapter_report, allow_dirty=allow_dirty)
