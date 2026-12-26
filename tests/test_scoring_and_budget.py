from __future__ import annotations

import json
from pathlib import Path

import pytest

from lora_recipe.audit import audit_report_files, audit_report_pair
from lora_recipe.budget import estimate_lora_budget, validate_config
from lora_recipe.config import LoraSettings, RunConfig
from lora_recipe.scoring import first_json, score_prediction, summarize_predictions, wilson_ci95

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_strict_scoring_catches_bool_as_int_and_extra_keys():
    gold = {"item": 1, "part_number": "PRT-417", "quantity": 1}

    # Python's True == 1 passes legacy exact_match but must fail strict_exact_match.
    bool_trap = score_prediction(
        '{"item": true, "part_number": "PRT-417", "quantity": true}',
        gold,
    )
    assert bool_trap.json_valid is True
    assert bool_trap.exact_match is True
    assert bool_trap.strict_exact_match is False
    assert bool_trap.failure_mode == "type_mismatch"

    # Extra hallucinated keys must fail strict_exact_match.
    extra = score_prediction(
        '{"item": 1, "part_number": "PRT-417", "quantity": 1, "extra": "leak"}',
        gold,
    )
    assert extra.exact_match is True
    assert extra.strict_exact_match is False
    assert extra.failure_mode == "extra_key"

    # Code-fenced exact match succeeds on both metrics.
    clean = score_prediction(
        '```json\n{"item": 1, "part_number": "PRT-417", "quantity": 1}\n```',
        gold,
    )
    assert clean.strict_exact_match is True
    assert clean.failure_mode == "ok"


def test_strict_scoring_rejects_nan_and_missing_keys():
    gold = {"nominal": 42.5, "upper": 0.02, "lower": -0.02}
    nan_res = score_prediction('{"nominal": NaN, "upper": 0.02, "lower": -0.02}', gold)
    assert nan_res.strict_exact_match is False
    assert nan_res.failure_mode == "type_mismatch"

    missing = score_prediction('{"nominal": 42.5, "upper": 0.02}', gold)
    assert missing.strict_exact_match is False
    assert missing.failure_mode == "missing_key"

    assert first_json("no braces here") is None


def test_summarize_predictions_tracks_ci_and_failures():
    rows = [
        {"kind": "bom_row", "target": '{"item":1,"part_number":"PRT-100","quantity":2}'},
        {"kind": "bom_row", "target": '{"item":2,"part_number":"PRT-200","quantity":3}'},
        {"kind": "dimension", "target": '{"nominal":10.0,"upper":0.05,"lower":-0.05}'},
    ]
    texts = [
        '{"item":1,"part_number":"PRT-100","quantity":2}',
        '{"item":2,"part_number":"PRT-200","quantity":3,"extra":1}',
        "not json",
    ]
    summary = summarize_predictions(rows, texts, prompt_mode="unprompted")
    assert summary["n"] == 3
    assert summary["json_valid"] == round(2 / 3, 4)
    assert summary["exact_match"] == round(2 / 3, 4)
    assert summary["strict_exact_match"] == round(1 / 3, 4)
    assert summary["failure_breakdown"] == {
        "invalid_json": 1,
        "missing_key": 0,
        "extra_key": 1,
        "type_mismatch": 0,
        "value_mismatch": 0,
    }
    lo, hi = wilson_ci95(96, 100)
    assert 0.90 <= lo < 0.96 < hi <= 0.99


def test_budget_matches_published_qwen_05b_trainable_params_exactly():
    cfg = RunConfig.load(REPO_ROOT / "configs/qwen-0.5b-lora.yaml")
    published = json.loads(
        (REPO_ROOT / "results/matched-prompt-qwen/train_run.json").read_text(encoding="utf-8")
    )
    est = estimate_lora_budget(cfg)
    assert est["params"]["trainable"] == published["params"]["trainable"] == 2_162_688
    assert est["params"]["total_with_lora"] == published["params"]["total"] == 496_195_456
    assert est["params"]["trainable_fraction"] == published["params"]["fraction"]


def test_budget_supports_qlora_7b_and_mistral_7b_gqa():
    cfg_qwen7b = RunConfig.load(REPO_ROOT / "configs/qlora-7b-gpu.yaml")
    est_qwen7b = estimate_lora_budget(cfg_qwen7b)
    assert est_qwen7b["qlora"] is True
    assert est_qwen7b["base_dtype"] == "nf4"
    assert est_qwen7b["device_fit_estimate"]["fits_16gb_t4"] is True
    assert est_qwen7b["params"]["trainable"] == 40_370_176

    cfg_mistral = RunConfig(
        base_model="mistralai/Mistral-7B-Instruct-v0.3",
        qlora=True,
        lora=LoraSettings(r=16, alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
    )
    est_mistral = estimate_lora_budget(cfg_mistral)
    # 32 layers * 16 * ((4096+4096)*2 + (4096+1024)*2) = 13,631,488
    assert est_mistral["params"]["trainable"] == 13_631_488
    assert est_mistral["device_fit_estimate"]["fits_16gb_t4"] is True


def test_validate_config_rejects_bad_hyperparameters():
    bad = RunConfig(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        lora=LoraSettings(r=0, alpha=-1, dropout=1.2, target_modules=["unknown_proj"]),
        lr=0.0,
        max_len=8,
    )
    errs = validate_config(bad)
    assert len(errs) >= 5
    with pytest.raises(ValueError, match="invalid RunConfig"):
        estimate_lora_budget(bad)


def test_audit_passes_published_matched_prompt_reports_and_rejects_drift():
    base_path = REPO_ROOT / "results/matched-prompt-qwen/eval-base-modes.json"
    adp_path = REPO_ROOT / "results/matched-prompt-qwen/eval-lora-modes.json"
    report = audit_report_files(base_path, adp_path)
    assert report["ok"] is True
    assert report["test_data_hash"] == "b89f85e0adae4406"
    assert report["comparisons"]["unprompted"]["delta_exact_match"] == 0.97
    assert report["comparisons"]["unprompted"]["two_prop_p_value"] < 1e-6
    assert report["comparisons"]["fewshot"]["delta_exact_match"] == 0.16
    assert report["comparisons"]["fewshot"]["two_prop_p_value"] < 0.001

    base_obj = json.loads(base_path.read_text(encoding="utf-8"))
    adp_obj = json.loads(adp_path.read_text(encoding="utf-8"))
    adp_obj["test_data_hash"] = "0000000000000000"
    adp_obj["git_dirty"] = True
    failed = audit_report_pair(base_obj, adp_obj)
    assert failed["ok"] is False
    assert any("test_data_hash mismatch" in f for f in failed["failures"])
    assert any("git_dirty" in f for f in failed["failures"])
