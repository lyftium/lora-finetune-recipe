from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from lora_recipe.cli import main
from lora_recipe.explorer import (
    SCHEMA_VERSION,
    build_explorer_data,
    render_explorer_html,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMITTED = REPO_ROOT / "docs" / "explorer" / "index.html"
ASSETS = REPO_ROOT / "src" / "lora_recipe" / "explorer_assets"


@pytest.fixture(scope="module")
def data() -> dict:
    return build_explorer_data(REPO_ROOT)


def test_numbers_come_from_committed_reports(data):
    base = json.loads((REPO_ROOT / "results/matched-prompt-qwen/eval-base-modes.json").read_text())
    lora = json.loads((REPO_ROOT / "results/matched-prompt-qwen/eval-lora-modes.json").read_text())
    assert data["schema_version"] == SCHEMA_VERSION
    assert [m["mode"] for m in data["modes"]] == base["prompt_modes"]
    for m in data["modes"]:
        assert m["base"]["exact_match"] == base["scores_by_mode"][m["mode"]]["exact_match"]
        assert m["adapter"]["exact_match"] == lora["scores_by_mode"][m["mode"]]["exact_match"]
        lo, hi = m["adapter_ci95"]
        assert lo <= m["adapter"]["exact_match"] <= hi
    assert data["lineage"]["audit_ok"] is True


def test_regenerated_test_split_matches_published_hash(data):
    task = data["task"]
    assert task["test_data_hash_regenerated"] == task["test_data_hash_published"]
    assert sum(task["kinds"].values()) == task["n_test"]
    assert len(task["samples"]) == 3 * len(task["kinds"])
    for s in task["samples"]:
        assert s["text"] in s["prompts"]["unprompted"]
        json.loads(s["target"])


def test_page_is_offline_deterministic_and_escaped(data):
    page = render_explorer_html(data)
    assert page == render_explorer_html(build_explorer_data(REPO_ROOT))
    assert not re.search(r"(src|href)=[\"']?https?:", page)
    assert "fetch(" not in page and "XMLHttpRequest" not in page
    for marker in ("__DATA__", "__APP__", "__SCORER__", "__MODEL__", "__SCHEMA__"):
        assert marker not in page
    blob = page.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(blob) == json.loads(json.dumps(data))


def test_committed_page_is_current():
    assert COMMITTED.exists(), "run: lora-recipe explorer"
    args = ["explorer", "--repo-root", str(REPO_ROOT), "--check", "--out", str(COMMITTED)]
    assert main(args) == 0


def test_check_flags_a_stale_page(tmp_path):
    stale = tmp_path / "index.html"
    stale.write_text("<html>stale</html>")
    root = ["--repo-root", str(REPO_ROOT)]
    assert main(["explorer", *root, "--check", "--out", str(stale)]) == 1
    assert main(["explorer", *root, "--out", str(stale)]) == 0
    assert main(["explorer", *root, "--check", "--out", str(stale)]) == 0


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_scorer_agrees_with_python_scorer(data, tmp_path):
    script = tmp_path / "check.js"
    script.write_text(
        "const {scorePrediction}=require("
        + json.dumps(str(ASSETS / "scorer.js"))
        + ");\n"
        + "const fx="
        + json.dumps(data["scorer_fixtures"])
        + ";\n"
        "const keys=['json_valid','exact_match','strict_exact_match','failure_mode'];\n"
        "const bad=fx.filter(f=>{const r=scorePrediction(f.text,JSON.parse(f.gold));"
        "return !keys.every(k=>r[k]===f[k]);});\n"
        "console.log(JSON.stringify(bad));process.exit(bad.length?1:0);\n"
    )
    proc = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    modes = {f["failure_mode"] for f in data["scorer_fixtures"]}
    expected = {"ok", "missing_key", "extra_key", "type_mismatch", "value_mismatch", "invalid_json"}
    assert expected <= modes
