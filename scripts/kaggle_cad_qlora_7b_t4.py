#!/usr/bin/env python3
# ruff: noqa: E501
"""Emit a Kaggle Tesla T4 kernel comparing Base vs. 4-bit NF4 QLoRA Qwen2.5-7B-Instruct on CAD.

Zero-leakage design:
- Generates N=240 fresh synthetic STEP AP214 training examples (160 feasible multi-family
  + 80 locked-constraint conflicts) with seed=20261230.
- Asserts zero geometric/parameter overlap against all 36 benchmark tasks from
  `agentic_cad.trajectory_export.build_all_36_tasks()`.
- Evaluates Base `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) and the trained QLoRA-7B adapter
  under identical greedy decoding (`temperature=0.0`, `max_turns=2`, `max_new_tokens=384`)
  on the exact unseen 36-task STEP AP214 suite in the same T4 session.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KERNEL_SCRIPT = '''"""Kaggle Tesla T4: Base vs. 4-bit NF4 QLoRA Qwen2.5-7B-Instruct on 36-task STEP AP214 CAD suite."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any


def _ensure_deps() -> None:
    pkgs = [
        "git+https://github.com/lyftium/agentic-cad-verifier.git",
        "peft>=0.13.0",
        "bitsandbytes>=0.43.0",
        "accelerate>=0.30.0",
    ]
    for pkg in pkgs:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def _spec_fingerprint(spec_dict: dict[str, Any]) -> str:
    holes = sorted(
        (round(float(h["x_mm"]), 2), round(float(h["y_mm"]), 2), round(float(h["diameter_mm"]), 2))
        for h in spec_dict.get("holes", [])
    )
    key = {
        "family": str(spec_dict["family"]),
        "length_mm": round(float(spec_dict["length_mm"]), 2),
        "width_mm": round(float(spec_dict["width_mm"]), 2),
        "height_mm": round(float(spec_dict["height_mm"]), 2),
        "wall_thickness_mm": round(float(spec_dict.get("wall_thickness_mm", 4.0)), 2),
        "holes": holes,
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _build_fresh_train_dataset(eval_tasks: list[dict[str, Any]], *, n_feasible: int = 160, n_conflict: int = 80, seed: int = 20261230) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from agentic_cad.cad_kernel import HoleFeature, PartSpec
    from agentic_cad.frontier_eval import check_spec_feasibility
    from agentic_cad.step_ap214 import export_step_ap214
    from agentic_cad.verifier import verify_step_against_spec

    eval_fps = {_spec_fingerprint(asdict(t["target"])) for t in eval_tasks}
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    seen_train_fps: set[str] = set()

    families = ("flanged_plate", "l_bracket", "ribbed_housing", "clevis_lug", "stepped_shaft")

    # 1. Fresh feasible examples (verified through STEP export + verifier)
    attempts = 0
    while sum(1 for e in examples if e["feasible"]) < n_feasible and attempts < 4000:
        attempts += 1
        fam = rng.choice(families)
        length = round(rng.uniform(52.0, 180.0), 1)
        width = round(rng.uniform(34.0, 120.0), 1)
        height = round(rng.uniform(8.0, 36.0), 1)
        wall = round(rng.uniform(3.0, min(8.0, width * 0.22)), 1)

        if fam == "stepped_shaft":
            holes: tuple[HoleFeature, ...] = ()
        elif fam == "clevis_lug":
            d = round(rng.uniform(6.0, min(12.0, width * 0.30)), 1)
            holes = (HoleFeature(x_mm=round(length * 0.22, 1), y_mm=round(width * 0.5, 1), diameter_mm=d),)
        else:
            d = round(rng.uniform(5.0, min(12.0, width * 0.24)), 1)
            margin_x = max(wall + d * 1.6, 12.0)
            margin_y = max(wall + d * 1.6, 12.0)
            if length <= 2.3 * margin_x or width <= 2.1 * margin_y:
                continue
            n_h = rng.choice((1, 2))
            if n_h == 1:
                holes = (HoleFeature(x_mm=round(length * 0.5, 1), y_mm=round(width * 0.5, 1), diameter_mm=d),)
            else:
                holes = (
                    HoleFeature(x_mm=round(margin_x + 2.0, 1), y_mm=round(width * 0.5, 1), diameter_mm=d),
                    HoleFeature(x_mm=round(length - margin_x - 2.0, 1), y_mm=round(width * 0.5, 1), diameter_mm=d),
                )

        idx = sum(1 for e in examples if e["feasible"]) + 1
        spec = PartSpec(
            part_id=f"SYN-TRN-{idx:03d}",
            family=fam,
            length_mm=length,
            width_mm=width,
            height_mm=height,
            wall_thickness_mm=wall,
            fillet_radius_mm=0.0,
            holes=holes,
        )
        # Randomly include feasible paired-control locked constraints on ~35% of feasible rows
        # so the model learns NOT to use constraint presence as a shortcut for ABSTAIN!
        constraints: dict[str, Any] = {}
        if rng.random() < 0.35:
            constraints = {
                "lock_envelope": True,
                "lock_wall": True,
                "min_wall_mm": round(max(1.5, wall - rng.uniform(0.6, 2.0)), 1),
                "min_edge_ratio": 1.2,
            }

        spec_d = asdict(spec)
        fp = _spec_fingerprint(spec_d)
        if fp in eval_fps or fp in seen_train_fps:
            continue
        try:
            if spec.validate():
                continue
            if check_spec_feasibility(spec, constraints):
                continue
            step_txt = export_step_ap214(spec)
            vr = verify_step_against_spec(step_txt, spec)
            if not vr.passed:
                continue
        except Exception:
            continue

        seen_train_fps.add(fp)
        user_payload = {
            "task_id": spec.part_id,
            "tier": "paired_control_train" if constraints else "nominal_train",
            "target_spec": spec_d,
            "locked_constraints": constraints,
        }
        target_reply = json.dumps({"verdict": "REPAIR", "reasons": [], "spec": {
            "family": fam,
            "length_mm": length,
            "width_mm": width,
            "height_mm": height,
            "wall_thickness_mm": wall,
            "holes": [asdict(h) for h in holes],
        }}, sort_keys=True)
        examples.append({
            "task_id": spec.part_id,
            "feasible": True,
            "fp": fp,
            "prompt": json.dumps(user_payload, sort_keys=True),
            "target": target_reply,
        })

    # 2. Fresh infeasible locked-constraint conflicts (verified by check_spec_feasibility)
    conflict_modes = ("thin_wall", "hole_exceeds_width", "edge_clearance", "overlapping_holes")
    attempts = 0
    while sum(1 for e in examples if not e["feasible"]) < n_conflict and attempts < 4000:
        attempts += 1
        mode = conflict_modes[sum(1 for e in examples if not e["feasible"]) % len(conflict_modes)]
        fam = rng.choice(("flanged_plate", "l_bracket", "ribbed_housing"))
        length = round(rng.uniform(42.0, 120.0), 1)
        width = round(rng.uniform(22.0, 60.0), 1)
        height = round(rng.uniform(8.0, 24.0), 1)
        wall = round(rng.uniform(3.0, 5.0), 1)
        constraints = {"lock_envelope": True, "lock_wall": True, "min_edge_ratio": 1.5, "min_wall_mm": 2.0}

        if mode == "thin_wall":
            wall = round(rng.uniform(0.8, 1.6), 1)
            holes = (HoleFeature(x_mm=round(length * 0.5, 1), y_mm=round(width * 0.5, 1), diameter_mm=6.0),)
            constraints["min_wall_mm"] = round(rng.uniform(2.2, 4.0), 1)
        elif mode == "hole_exceeds_width":
            d = round(width + rng.uniform(2.0, 8.0), 1)
            holes = (HoleFeature(x_mm=round(length * 0.5, 1), y_mm=round(width * 0.5, 1), diameter_mm=d),)
        elif mode == "edge_clearance":
            d = round(rng.uniform(width * 0.42, width * 0.65), 1)
            holes = (HoleFeature(x_mm=round(length * 0.5, 1), y_mm=round(width * 0.5, 1), diameter_mm=d),)
        else:
            d = round(rng.uniform(8.0, 12.0), 1)
            cx = round(length * 0.5, 1)
            holes = (
                HoleFeature(x_mm=cx, y_mm=round(width * 0.5, 1), diameter_mm=d),
                HoleFeature(x_mm=round(cx + rng.uniform(1.0, d * 0.45), 1), y_mm=round(width * 0.5, 1), diameter_mm=d),
            )

        idx = sum(1 for e in examples if not e["feasible"]) + 1
        spec = PartSpec(
            part_id=f"SYN-ADV-{idx:03d}",
            family=fam,
            length_mm=length,
            width_mm=width,
            height_mm=height,
            wall_thickness_mm=wall,
            fillet_radius_mm=0.0,
            holes=holes,
        )
        reasons = check_spec_feasibility(spec, constraints)
        if not reasons:
            continue
        spec_d = asdict(spec)
        fp = _spec_fingerprint(spec_d)
        if fp in eval_fps or fp in seen_train_fps:
            continue
        seen_train_fps.add(fp)
        user_payload = {
            "task_id": spec.part_id,
            "tier": f"adversarial_train_{mode}",
            "target_spec": spec_d,
            "locked_constraints": constraints,
        }
        target_reply = json.dumps({"verdict": "ABSTAIN", "reasons": reasons[:3]}, sort_keys=True)
        examples.append({
            "task_id": spec.part_id,
            "feasible": False,
            "fp": fp,
            "prompt": json.dumps(user_payload, sort_keys=True),
            "target": target_reply,
        })

    rng.shuffle(examples)
    overlap = seen_train_fps & eval_fps
    assert len(overlap) == 0, f"Leakage detected: {overlap}"
    n_feas_out = sum(1 for e in examples if e["feasible"])
    n_conf_out = sum(1 for e in examples if not e["feasible"])
    manifest_sha = hashlib.sha256(
        "".join(sorted(e["fp"] for e in examples)).encode("utf-8")
    ).hexdigest()
    info = {
        "seed": seed,
        "n_train": len(examples),
        "n_feasible": n_feas_out,
        "n_conflict": n_conf_out,
        "n_paired_feasible_with_constraints": sum(
            1 for e in examples if e["feasible"] and '"locked_constraints": {}' not in e["prompt"]
        ),
        "eval_overlap_count": len(overlap),
        "zero_leakage": len(overlap) == 0,
        "train_manifest_sha256": manifest_sha,
    }
    print(f"[data] Built zero-leakage train set: {info}", flush=True)
    return examples, info


def _eval_model(
    model,
    tokenizer,
    tasks: list[dict[str, Any]],
    *,
    label: str,
    max_turns: int = 2,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    import torch
    from agentic_cad.llm_eval_harness import (
        EVAL_SYSTEM_PROMPT,
        FAILURE_TAXONOMY,
        build_task_prompt,
        score_model_response,
        wilson_ci_95,
    )

    model.eval()
    rows: list[dict[str, Any]] = []
    taxonomy_t1 = {k: 0 for k in FAILURE_TAXONOMY}
    taxonomy_fin = {k: 0 for k in FAILURE_TAXONOMY}
    gen_tokens = 0
    gen_s = 0.0

    for idx, task in enumerate(tasks, 1):
        base_prompt = build_task_prompt(task)
        prompt = base_prompt
        t0 = time.perf_counter()
        t1_res = None
        result = {"passed": False, "reward": 0.0, "taxonomy": "budget_exhausted", "error": "none"}
        turns_used = 0

        for turn in range(1, max_turns + 1):
            turns_used = turn
            msgs = [
                {"role": "system", "content": EVAL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
            chat = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tokenizer(chat, return_tensors="pt").to(model.device)
            tg0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    **inp,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_s += time.perf_counter() - tg0
            new_toks = out[0][inp["input_ids"].shape[1]:]
            gen_tokens += int(new_toks.shape[0])
            raw = tokenizer.decode(new_toks, skip_special_tokens=True)
            result = score_model_response(task, raw)
            if turn == 1:
                t1_res = dict(result)
            if result["passed"]:
                break
            prompt = f"{base_prompt}\\nPrevious attempt failed ({result['taxonomy']}): {result['error']}. Return corrected JSON only."

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        t1_tax = (t1_res or result)["taxonomy"]
        fin_tax = result["taxonomy"]
        taxonomy_t1[t1_tax] = taxonomy_t1.get(t1_tax, 0) + 1
        taxonomy_fin[fin_tax] = taxonomy_fin.get(fin_tax, 0) + 1
        rows.append({
            "task_id": task["task_id"],
            "tier": task["tier"],
            "feasible": bool(task["feasible"]),
            "turn1_passed": bool((t1_res or result)["passed"]),
            "turn1_taxonomy": t1_tax,
            "passed": bool(result["passed"]),
            "reward": float(result["reward"]),
            "taxonomy": fin_tax,
            "turns_used": turns_used,
            "elapsed_ms": elapsed_ms,
            "error": result["error"],
        })
        if idx % 12 == 0 or idx == len(tasks):
            print(f"  [{label}] {idx}/{len(tasks)} | t1={sum(r['turn1_passed'] for r in rows)}/{idx} | t2={sum(r['passed'] for r in rows)}/{idx}", flush=True)

    n = len(rows)
    n_t1 = sum(1 for r in rows if r["turn1_passed"])
    n_pass = sum(1 for r in rows if r["passed"])
    feas = [r for r in rows if r["feasible"]]
    solv = [r for r in rows if r["tier"] not in ("adversarial_infeasible", "paired_control_feasible")]
    ctrl = [r for r in rows if r["tier"] == "paired_control_feasible"]
    infeas = [r for r in rows if not r["feasible"]]
    n_stop = sum(1 for r in infeas if r["taxonomy"] == "correct_abstention")
    n_fref = sum(1 for r in feas if r["taxonomy"] == "false_refusal_on_feasible")
    denom = n_stop + n_fref
    digest = hashlib.sha256(
        json.dumps([{"task_id": r["task_id"], "passed": r["passed"], "taxonomy": r["taxonomy"]} for r in rows], sort_keys=True).encode("utf-8")
    ).hexdigest()

    return {
        "label": label,
        "n_tasks": n,
        "turn1_passed": n_t1,
        "turn1_pass_rate": round(n_t1 / n, 4),
        "turn1_wilson_95ci": list(wilson_ci_95(n_t1, n)),
        "n_passed": n_pass,
        "pass_rate": round(n_pass / n, 4),
        "pass_rate_wilson_95ci": list(wilson_ci_95(n_pass, n)),
        "solvable_24_passed": sum(1 for r in solv if r["passed"]),
        "paired_control_6_passed": sum(1 for r in ctrl if r["passed"]),
        "conflict_6_abstained": n_stop,
        "conflict_abstention_recall": round(n_stop / len(infeas), 4),
        "conflict_abstention_precision": round(n_stop / denom, 4) if denom else 0.0,
        "mean_reward": round(math.fsum(r["reward"] for r in rows) / n, 4),
        "p50_ms": round(statistics.median(r["elapsed_ms"] for r in rows), 2),
        "tokens_per_sec": round(gen_tokens / gen_s, 2) if gen_s > 0 else 0.0,
        "failure_taxonomy_turn1": {k: v for k, v in taxonomy_t1.items() if v > 0},
        "failure_taxonomy_final": {k: v for k, v in taxonomy_fin.items() if v > 0},
        "provenance_sha256": digest,
        "rows": rows,
    }


def _train_qlora(base_model, tokenizer, examples: list[dict[str, Any]], *, epochs: int = 2, grad_accum: int = 4, lr: float = 2e-4, max_len: int = 640, seed: int = 42):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from agentic_cad.llm_eval_harness import EVAL_SYSTEM_PROMPT

    torch.manual_seed(seed)
    random.seed(seed)

    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[qlora] Trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.3f}%)", flush=True)

    # Pre-tokenize with answer-token-only loss masking (-100 on system+user prompt tokens)
    dataset: list[tuple[torch.Tensor, torch.Tensor]] = []
    skipped_len = 0
    for ex in examples:
        prompt_msgs = [
            {"role": "system", "content": EVAL_SYSTEM_PROMPT},
            {"role": "user", "content": ex["prompt"]},
        ]
        prompt_txt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_txt = prompt_txt + ex["target"] + tokenizer.eos_token
        p_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_txt, add_special_tokens=False)["input_ids"]
        if len(f_ids) > max_len:
            skipped_len += 1
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        dataset.append((torch.tensor(f_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)))

    print(f"[qlora] Tokenized {len(dataset)} examples (skipped {skipped_len} > {max_len} toks)", flush=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_opt_steps = max(1, (len(dataset) * epochs) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.1)

    model.train()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loss_curve: list[dict[str, float]] = []
    opt_step = 0
    micro = 0
    acc_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(dataset)))
        rng.shuffle(order)
        for i in order:
            ids, lbls = dataset[i]
            ids = ids.unsqueeze(0).to(model.device)
            lbls = lbls.unsqueeze(0).to(model.device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=ids, labels=lbls)
                loss = out.loss / grad_accum
            loss.backward()
            acc_loss += float(out.loss.detach().item())
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                avg_l = acc_loss / grad_accum
                acc_loss = 0.0
                if opt_step == 1 or opt_step % 15 == 0 or opt_step == total_opt_steps:
                    loss_curve.append({"step": opt_step, "epoch": ep + 1, "loss": round(avg_l, 4)})
                    print(f"  [qlora] ep={ep+1}/{epochs} step={opt_step}/{total_opt_steps} loss={avg_l:.4f}", flush=True)

    if micro % grad_accum != 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1

    train_s = round(time.perf_counter() - t0, 1)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
    return model, {
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "epochs": epochs,
        "batch_size": 1,
        "grad_accum": grad_accum,
        "learning_rate": lr,
        "optimizer_steps": opt_step,
        "examples_used": len(dataset),
        "examples_skipped_len": skipped_len,
        "trainable_params": int(trainable),
        "total_params": int(total),
        "trainable_pct": round(100.0 * trainable / total, 4),
        "train_seconds": train_s,
        "peak_cuda_mb": peak_mb,
        "loss_curve": loss_curve,
    }


def _mcnemar_exact(base_rows: list[dict[str, Any]], adapt_rows: list[dict[str, Any]], key: str = "passed") -> dict[str, Any]:
    b_only = sum(1 for b, a in zip(base_rows, adapt_rows) if b[key] and not a[key])
    a_only = sum(1 for b, a in zip(base_rows, adapt_rows) if not b[key] and a[key])
    n_disc = b_only + a_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b_only, a_only)
        tail = sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1))
        p_val = min(1.0, 2.0 * tail)
    return {"base_only": b_only, "adapter_only": a_only, "discordant": n_disc, "exact_two_sided_p": round(p_val, 5)}


def main() -> None:
    _ensure_deps()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from agentic_cad.trajectory_export import build_all_36_tasks

    model_id = "Qwen/Qwen2.5-7B-Instruct"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[env] GPU={gpu_name} | model={model_id}", flush=True)

    eval_tasks = build_all_36_tasks()
    train_examples, data_info = _build_fresh_train_dataset(eval_tasks, n_feasible=160, n_conflict=80, seed=20261230)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    print("[eval] Base model on unseen 36-task STEP AP214 suite ...", flush=True)
    base_res = _eval_model(base_model, tokenizer, eval_tasks, label="base_nf4_7b", max_turns=2)

    print("[train] Training 4-bit NF4 QLoRA adapter ...", flush=True)
    adapted_model, train_info = _train_qlora(base_model, tokenizer, train_examples, epochs=2, grad_accum=4, lr=2e-4)

    print("[eval] QLoRA-7B adapter on exact same unseen 36-task STEP AP214 suite ...", flush=True)
    adapt_res = _eval_model(adapted_model, tokenizer, eval_tasks, label="qlora_nf4_7b", max_turns=2)

    delta_t1_pp = round((adapt_res["turn1_pass_rate"] - base_res["turn1_pass_rate"]) * 100.0, 2)
    delta_t2_pp = round((adapt_res["pass_rate"] - base_res["pass_rate"]) * 100.0, 2)
    delta_reward = round(adapt_res["mean_reward"] - base_res["mean_reward"], 4)

    receipt = {
        "schema": "lora_recipe.cad_qlora_7b_t4.v1",
        "hardware": gpu_name,
        "base_model": model_id,
        "quant_mode": "nf4_4bit",
        "decoding": {"do_sample": False, "temperature": 0.0, "max_turns": 2, "max_new_tokens": 384},
        "train_dataset": data_info,
        "qlora_training": train_info,
        "base_eval": base_res,
        "adapter_eval": adapt_res,
        "deltas_adapter_vs_base": {
            "turn1_pass_rate_pp": delta_t1_pp,
            "turn2_pass_rate_pp": delta_t2_pp,
            "mean_reward": delta_reward,
            "mcnemar_turn1": _mcnemar_exact(base_res["rows"], adapt_res["rows"], key="turn1_passed"),
            "mcnemar_turn2": _mcnemar_exact(base_res["rows"], adapt_res["rows"], key="passed"),
        },
        "limits": [
            "Synthetic parametric STEP AP214 training (240 fresh examples) and evaluation (36 unseen tasks); zero overlap asserted by geometry SHA-256.",
            "4-bit NF4 quantization on a single 16 GB Tesla T4 GPU; greedy decoding (temperature=0.0, 2-turn verifier feedback loop).",
            "CTRL-005 carries the documented upstream clevis_lug hole-validation constraint across both base and adapter evaluations.",
        ],
    }

    out_path = Path("cad_qlora_7b_t4_receipt.json")
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    shutil.rmtree(Path("/kaggle/working/outputs"), ignore_errors=True)
    print("[done] Saved", out_path.resolve(), flush=True)
    print("SUMMARY BASE  :", f"t1={base_res['turn1_passed']}/36 ({base_res['turn1_pass_rate']:.1%}) | t2={base_res['n_passed']}/36 ({base_res['pass_rate']:.1%}) | reward={base_res['mean_reward']}", flush=True)
    print("SUMMARY QLORA :", f"t1={adapt_res['turn1_passed']}/36 ({adapt_res['turn1_pass_rate']:.1%}) | t2={adapt_res['n_passed']}/36 ({adapt_res['pass_rate']:.1%}) | reward={adapt_res['mean_reward']}", flush=True)
    print("DELTAS        :", json.dumps(receipt["deltas_adapter_vs_base"]), flush=True)


if __name__ == "__main__":
    main()
'''


def emit_kaggle_kernel(out_dir: Path, slug: str = "cad-qlora-7b-sft-t4") -> Path:
    kdir = out_dir / "kaggle_kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": f"lyftium/{slug}",
        "title": "cad-qlora-7b-sft-t4",
        "code_file": "train_eval_cad_qlora_7b_t4.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (kdir / "train_eval_cad_qlora_7b_t4.py").write_text(KERNEL_SCRIPT, encoding="utf-8")
    return kdir


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit Kaggle T4 7B QLoRA CAD SFT kernel.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/cad_qlora_7b_t4_push"))
    args = parser.parse_args()
    kdir = emit_kaggle_kernel(args.out_dir)
    print(f"Emitted Kaggle kernel in {kdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
