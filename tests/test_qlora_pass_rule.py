from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_qlora_pass_rule_is_frozen_before_scores():
    text = (ROOT / "docs" / "qlora-7b-pass-rule.md").read_text()
    assert "Frozen before any QLoRA 7B model output." in text
    assert "configs/qlora-7b-gpu.yaml" in text
    assert "n=300" in text
    assert "no numeric release gate" in text.lower()
    assert "unprompted" in text and "schema" in text and "fewshot" in text
