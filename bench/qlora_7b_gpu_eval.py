"""Score QLoRA 7B under the frozen pass rule in docs/qlora-7b-pass-rule.md.

This driver calls the published CLI. It does not change metrics, prompts, or the
QLoRA loader. CUDA is required.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "qlora-7b-gpu.yaml"
MODES = ("unprompted", "schema", "fewshot")


def _run(args: list[str]) -> None:
    subprocess.run(args, check=True, cwd=ROOT)


def hardware_record() -> dict:
    smi = subprocess.run(
        ["nvidia-smi", "-L"],
        capture_output=True,
        text=True,
        check=False,
    )
    cuda = bool(torch.cuda.is_available())
    name = torch.cuda.get_device_name(0) if cuda else None
    bf16 = bool(torch.cuda.is_bf16_supported()) if cuda else False
    return {
        "cuda_available": cuda,
        "device_name": name,
        "bf16_supported": bf16,
        "nvidia_smi_L": smi.stdout.strip() or smi.stderr.strip(),
        "torch": torch.__version__,
    }


def complete(base: dict, adapter: dict) -> bool:
    if base.get("test_data_hash") != adapter.get("test_data_hash"):
        return False
    for report in (base, adapter):
        scores = report.get("scores_by_mode") or {}
        if set(scores) != set(MODES):
            return False
        if any(scores[m].get("n") != 300 for m in MODES):
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    hw = hardware_record()
    (out / "hardware.json").write_text(json.dumps(hw, indent=2))
    if not hw["cuda_available"]:
        blocker = {"status": "blocked", "reason": "CUDA is required for QLoRA", "hardware": hw}
        (out / "blocker.json").write_text(json.dumps(blocker, indent=2))
        print(json.dumps(blocker, indent=2))
        return 2

    py = sys.executable
    base_path = out / "eval-base-modes.json"
    adapter_path = out / "eval-qlora-modes.json"
    train_dir = out / "train"
    _run(
        [
            py,
            "-m",
            "lora_recipe.cli",
            "eval",
            "--config",
            str(CONFIG),
            "--all-prompt-modes",
            "--out",
            str(base_path),
        ]
    )
    _run(
        [
            py,
            "-m",
            "lora_recipe.cli",
            "run",
            "--config",
            str(CONFIG),
            "--out",
            str(train_dir),
            "--skip-baseline",
        ]
    )
    _run(
        [
            py,
            "-m",
            "lora_recipe.cli",
            "eval",
            "--config",
            str(CONFIG),
            "--adapter",
            str(train_dir / "adapter"),
            "--all-prompt-modes",
            "--out",
            str(adapter_path),
        ]
    )

    base = json.loads(base_path.read_text())
    adapter = json.loads(adapter_path.read_text())
    summary = {
        "status": "complete" if complete(base, adapter) else "incomplete",
        "hardware": hw,
        "test_data_hash": base.get("test_data_hash"),
        "base_git_sha": base.get("git_sha"),
        "adapter_git_sha": adapter.get("git_sha"),
        "base_scores_by_mode": base.get("scores_by_mode"),
        "adapter_scores_by_mode": adapter.get("scores_by_mode"),
        "pass_rule": "docs/qlora-7b-pass-rule.md",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
