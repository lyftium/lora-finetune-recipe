"""Build a self-contained, offline HTML explorer for the published LoRA runs.

``lora-recipe explorer`` reads only the committed result files under ``results/``
and the synthetic task generator, then writes one HTML file with no network
requests, no build step and no JavaScript dependencies. A reviewer can open it
straight from disk to see, in about a minute:

* what the task is (synthetic drawing annotations mapped to JSON),
* the exact prompt each prompt mode sends,
* base vs adapter scores per prompt mode and per annotation kind, with the
  Wilson 95% intervals and p-values recomputed by ``lora_recipe.audit``,
* the training loss curve and the lineage hashes that tie the files together,
* the analytical LoRA budget for the committed configs,
* a browser port of the strict scorer to try an answer by hand.

Nothing is recomputed from a model. Every number comes from a committed JSON file
or from pure-Python code in this package, and the page states which. The output is
byte-for-byte deterministic so CI can check that the committed page is current.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .audit import audit_report_files
from .budget import estimate_lora_budget
from .config import RunConfig
from .data import PROMPTS, data_hash, make_splits, render_prompt
from .scoring import score_prediction

SCHEMA_VERSION = "lora_recipe.explorer.v1"
MATCHED = Path("matched-prompt-qwen")
T4 = Path("kaggle-t4-synthetic-json") / "report.json"
BUDGET_CONFIGS = ("qwen-0.5b-lora.yaml", "qlora-7b-gpu.yaml")
SAMPLES_PER_KIND = 3

_DIM = '{"nominal":81.7,"upper":0.01,"lower":-0.01}'
_FCF = '{"characteristic":"PROF","tolerance":0.2,"datums":["A"]}'
# Hand-written answers for the in-page scorer self-check. Each is scored here by the
# authoritative Python scorer; the page re-scores them in JavaScript on load and shows
# whether both agree. Values are synthetic.
SCORER_FIXTURES: tuple[tuple[str, str], ...] = (
    (_DIM, _DIM),
    ("JSON: " + _DIM + " done", _DIM),
    ('{"nominal":81.7,"upper":0.01}', _DIM),
    ('{"nominal":81.7,"upper":0.01,"lower":-0.01,"unit":"mm"}', _DIM),
    (_FCF, _FCF),
    (_FCF.replace('"A"', '"B"'), _FCF),
    (
        '{"item":true,"part_number":"PRT-417","quantity":true}',
        '{"item":1,"part_number":"PRT-417","quantity":1}',
    ),
    (
        '{"item":3,"part_number":"PRT-417","quantity":"2"}',
        '{"item":3,"part_number":"PRT-417","quantity":2}',
    ),
    ("POS 0.05 A B", '{"characteristic":"POS","tolerance":0.05,"datums":["A","B"]}'),
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _modes(base: dict[str, Any], lora: dict[str, Any], audit: dict[str, Any]) -> list[dict]:
    keys = ("json_valid", "exact_match", "exact_match_by_kind")
    out = []
    for mode in base["prompt_modes"]:
        b = base["scores_by_mode"][mode]
        a = lora["scores_by_mode"][mode]
        cmp_ = audit["comparisons"].get(mode, {})
        out.append(
            {
                "mode": mode,
                "n": b["n"],
                "base": {k: b[k] for k in keys},
                "adapter": {k: a[k] for k in keys},
                "base_ci95": cmp_.get("base_ci95"),
                "adapter_ci95": cmp_.get("adapter_ci95"),
                "p_value": cmp_.get("two_prop_p_value"),
            }
        )
    return out


def _task(cfg: dict[str, Any], published_hash: str) -> dict[str, Any]:
    _, test_rows = make_splits(cfg["n_train"], cfg["n_test"], cfg["seed"])
    kinds: dict[str, int] = {}
    for row in test_rows:
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    samples: list[dict[str, Any]] = []
    taken: dict[str, int] = {}
    for row in test_rows:
        if taken.get(row["kind"], 0) >= SAMPLES_PER_KIND:
            continue
        taken[row["kind"]] = taken.get(row["kind"], 0) + 1
        prompts = {m: render_prompt(row["text"], m) for m in PROMPTS}
        samples.append({**row, "prompts": prompts})
    return {
        "description": "Synthetic drawing-annotation text mapped to a fixed JSON schema.",
        "kinds": kinds,
        "n_train": cfg["n_train"],
        "n_test": cfg["n_test"],
        "seed": cfg["seed"],
        "test_data_hash_published": published_hash,
        "test_data_hash_regenerated": data_hash(test_rows),
        "samples": samples,
    }


def _fixtures() -> list[dict[str, Any]]:
    out = []
    for text, gold in SCORER_FIXTURES:
        sc = score_prediction(text, json.loads(gold))
        out.append(
            {
                "text": text,
                "gold": gold,
                "json_valid": sc.json_valid,
                "exact_match": sc.exact_match,
                "strict_exact_match": sc.strict_exact_match,
                "failure_mode": sc.failure_mode,
            }
        )
    return out


def build_explorer_data(repo_root: Path) -> dict[str, Any]:
    """Collect everything the page shows from committed files and pure-Python code."""
    results = repo_root / "results"
    base_path = results / MATCHED / "eval-base-modes.json"
    lora_path = results / MATCHED / "eval-lora-modes.json"
    train_path = results / MATCHED / "train_run.json"
    base, lora, train = _load(base_path), _load(lora_path), _load(train_path)
    audit = audit_report_files(base_path, lora_path)
    cfg = train["config"]

    budgets = []
    for name in BUDGET_CONFIGS:
        path = repo_root / "configs" / name
        if path.exists():
            estimate = estimate_lora_budget(RunConfig.load(path))
            budgets.append({"config": f"configs/{name}", **estimate})

    t4_path = results / T4
    return {
        "schema_version": SCHEMA_VERSION,
        "model": base["model"],
        "task": _task(cfg, base["test_data_hash"]),
        "modes": _modes(base, lora, audit),
        "training": {
            "file": _rel(train_path, repo_root),
            "lora": cfg["lora"],
            "lr": cfg["lr"],
            "batch_size": cfg["batch_size"],
            "steps": train["steps"],
            "seconds": train["seconds"],
            "params": train["params"],
            "libs": train["libs"],
            "device": train.get("distributed", {}).get("device", "unknown"),
            "losses": train["losses"],
        },
        "lineage": {
            "base_file": _rel(base_path, repo_root),
            "adapter_file": _rel(lora_path, repo_root),
            "git_sha": {
                "base": base["git_sha"],
                "adapter": lora["git_sha"],
                "train": train["git_sha"],
            },
            "git_dirty": {
                "base": base.get("git_dirty"),
                "adapter": lora.get("git_dirty"),
                "train": train.get("git_dirty"),
            },
            "config_hash": {
                "eval": base["config_hash"],
                "train": train["config_hash"],
                "note": "The training fingerprint includes output_dir; "
                "eval files use the unmodified YAML.",
            },
            "data_hash_train": train["data_hash"],
            "audit_ok": audit["ok"],
            "audit_failures": audit["failures"],
        },
        "budgets": budgets,
        "separate_t4_task": _load(t4_path) if t4_path.exists() else None,
        "scorer_fixtures": _fixtures(),
    }


def _asset(name: str) -> str:
    return (Path(__file__).with_name("explorer_assets") / name).read_text(encoding="utf-8")


def render_explorer_html(data: dict[str, Any]) -> str:
    """Render the page. Data is embedded as inert JSON with `</` escaped."""
    blob = json.dumps(data, sort_keys=True, separators=(",", ":")).replace("</", "<\\/")
    return (
        _asset("page.html")
        .replace("__SCORER__", _asset("scorer.js").strip())
        .replace("__APP__", _asset("app.js").strip())
        .replace("__SCHEMA__", SCHEMA_VERSION)
        .replace("__MODEL__", html.escape(str(data["model"])))
        .replace("__DATA__", blob)
    )


def write_explorer(repo_root: Path, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_explorer_html(build_explorer_data(repo_root)), encoding="utf-8")
    return out
