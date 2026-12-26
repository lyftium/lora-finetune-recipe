"""Deterministic LoRA / QLoRA parameter and VRAM budget estimator (pure stdlib).

Computes exact trainable parameter counts for GQA transformer architectures
(Qwen2.5-0.5B, Qwen2.5-7B, Mistral-7B-v0.3) and validates RunConfig invariants
before any model download or GPU allocation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import RunConfig

ALLOWED_TARGET_MODULES = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)


@dataclass(frozen=True)
class ArchSpec:
    name: str
    total_params: int
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    def projection_dims(self, module: str) -> tuple[int, int]:
        """Return ``(in_features, out_features)`` for one linear projection."""
        d = self.hidden_size
        kv = self.kv_dim
        ff = self.intermediate_size
        mapping = {
            "q_proj": (d, d),
            "k_proj": (d, kv),
            "v_proj": (d, kv),
            "o_proj": (d, d),
            "gate_proj": (d, ff),
            "up_proj": (d, ff),
            "down_proj": (ff, d),
        }
        if module not in mapping:
            raise ValueError(
                f"unknown target module {module!r}; expected one of {sorted(mapping)}"
            )
        return mapping[module]


KNOWN_ARCHS: dict[str, ArchSpec] = {
    "qwen2.5-0.5b": ArchSpec(
        name="Qwen/Qwen2.5-0.5B-Instruct",
        total_params=494_032_768,
        num_layers=24,
        hidden_size=896,
        intermediate_size=4864,
        num_attention_heads=14,
        num_key_value_heads=2,
    ),
    "qwen2.5-7b": ArchSpec(
        name="Qwen/Qwen2.5-7B-Instruct",
        total_params=7_615_616_512,
        num_layers=28,
        hidden_size=3584,
        intermediate_size=18944,
        num_attention_heads=28,
        num_key_value_heads=4,
    ),
    "mistral-7b-v0.3": ArchSpec(
        name="mistralai/Mistral-7B-Instruct-v0.3",
        total_params=7_248_023_552,
        num_layers=32,
        hidden_size=4096,
        intermediate_size=14336,
        num_attention_heads=32,
        num_key_value_heads=8,
    ),
}


def resolve_arch(base_model: str, arch_override: str | None = None) -> ArchSpec:
    """Resolve an ``ArchSpec`` from an explicit key or a ``base_model`` identifier."""
    if arch_override:
        key = arch_override.strip().lower()
        if key not in KNOWN_ARCHS:
            raise ValueError(f"unknown arch {arch_override!r}; expected {sorted(KNOWN_ARCHS)}")
        return KNOWN_ARCHS[key]

    low = base_model.lower()
    if "qwen2.5-0.5b" in low:
        return KNOWN_ARCHS["qwen2.5-0.5b"]
    if "qwen2.5-7b" in low:
        return KNOWN_ARCHS["qwen2.5-7b"]
    if "mistral-7b" in low:
        return KNOWN_ARCHS["mistral-7b-v0.3"]
    raise ValueError(
        f"cannot infer architecture from base_model={base_model!r}; pass --arch from "
        f"{sorted(KNOWN_ARCHS)}"
    )


def validate_config(cfg: RunConfig) -> list[str]:
    """Return a list of configuration errors (empty list means valid)."""
    errors: list[str] = []
    if not cfg.base_model or not cfg.base_model.strip():
        errors.append("base_model must be non-empty")
    if cfg.lora.r <= 0:
        errors.append(f"lora.r must be > 0 (got {cfg.lora.r})")
    if cfg.lora.alpha <= 0:
        errors.append(f"lora.alpha must be > 0 (got {cfg.lora.alpha})")
    if not (0.0 <= cfg.lora.dropout < 1.0):
        errors.append(f"lora.dropout must be in [0, 1) (got {cfg.lora.dropout})")
    if not cfg.lora.target_modules:
        errors.append("lora.target_modules must be non-empty")
    else:
        unknown = sorted(set(cfg.lora.target_modules) - ALLOWED_TARGET_MODULES)
        if unknown:
            errors.append(f"unknown lora.target_modules: {unknown}")
        if len(set(cfg.lora.target_modules)) != len(cfg.lora.target_modules):
            errors.append("lora.target_modules contains duplicate entries")
    if cfg.n_train <= 0 or cfg.n_test <= 0:
        errors.append(f"n_train and n_test must be > 0 (got {cfg.n_train}, {cfg.n_test})")
    if cfg.lr <= 0:
        errors.append(f"lr must be > 0 (got {cfg.lr})")
    if cfg.batch_size <= 0:
        errors.append(f"batch_size must be > 0 (got {cfg.batch_size})")
    if cfg.max_steps <= 0:
        errors.append(f"max_steps must be > 0 (got {cfg.max_steps})")
    if cfg.max_len < 16:
        errors.append(f"max_len must be >= 16 (got {cfg.max_len})")
    if cfg.max_new_tokens <= 0:
        errors.append(f"max_new_tokens must be > 0 (got {cfg.max_new_tokens})")
    return errors


def estimate_lora_budget(
    cfg: RunConfig,
    *,
    arch_override: str | None = None,
    base_dtype: str | None = None,
) -> dict[str, Any]:
    """Compute exact LoRA trainable parameter count and analytical memory budget."""
    errors = validate_config(cfg)
    if errors:
        raise ValueError("invalid RunConfig: " + "; ".join(errors))

    spec = resolve_arch(cfg.base_model, arch_override)
    per_layer = 0
    per_module_layer: dict[str, int] = {}
    for mod in cfg.lora.target_modules:
        in_f, out_f = spec.projection_dims(mod)
        # LoRA adds A (r x in_f) and B (out_f x r) with bias="none".
        count = cfg.lora.r * (in_f + out_f)
        per_module_layer[mod] = count
        per_layer += count

    trainable = per_layer * spec.num_layers
    total_with_lora = spec.total_params + trainable

    # Analytical memory breakdown (MiB):
    # - NF4 4-bit double-quant: ~0.55 B/param (0.5 B weights + quantization scales)
    # - bf16/fp16: 2.0 B/param; fp32: 4.0 B/param
    dtype = base_dtype or ("nf4" if cfg.qlora else "fp32")
    bytes_per_base = {"nf4": 0.55, "bf16": 2.0, "fp16": 2.0, "fp32": 4.0}
    if dtype not in bytes_per_base:
        raise ValueError(f"unknown base_dtype {dtype!r}; expected {sorted(bytes_per_base)}")

    mib = 1024 * 1024
    base_mib = (spec.total_params * bytes_per_base[dtype]) / mib
    # Trainable adapters kept in fp32 (4 B), grads in fp32 (4 B), AdamW m+v in fp32 (8 B).
    adapter_weights_mib = (trainable * 4.0) / mib
    adapter_grads_mib = (trainable * 4.0) / mib
    optimizer_states_mib = (trainable * 8.0) / mib
    # Coarse activation + CUDA runtime headroom estimate (bf16/fp32 activations).
    act_bytes = 2.0 if cfg.qlora else 4.0
    activations_mib = (
        cfg.batch_size * cfg.max_len * spec.hidden_size * spec.num_layers * 4.0 * act_bytes
    ) / mib
    runtime_overhead_mib = 512.0 if cfg.qlora else 256.0
    total_mib = (
        base_mib
        + adapter_weights_mib
        + adapter_grads_mib
        + optimizer_states_mib
        + activations_mib
        + runtime_overhead_mib
    )
    total_gib = round(total_mib / 1024.0, 2)

    return {
        "schema_version": "lora_recipe.budget.v1",
        "arch": spec.name,
        "qlora": cfg.qlora,
        "base_dtype": dtype,
        "lora": {
            "r": cfg.lora.r,
            "alpha": cfg.lora.alpha,
            "scale": round(cfg.lora.alpha / cfg.lora.r, 4),
            "target_modules": list(cfg.lora.target_modules),
            "params_per_layer_by_module": per_module_layer,
        },
        "params": {
            "base": spec.total_params,
            "trainable": trainable,
            "total_with_lora": total_with_lora,
            "trainable_fraction": round(trainable / total_with_lora, 6),
        },
        "memory_mib_estimate": {
            "base_weights": round(base_mib, 1),
            "adapter_weights": round(adapter_weights_mib, 1),
            "adapter_grads": round(adapter_grads_mib, 1),
            "adamw_states": round(optimizer_states_mib, 1),
            "activations_coarse": round(activations_mib, 1),
            "runtime_overhead": runtime_overhead_mib,
            "total_mib": round(total_mib, 1),
            "total_gib": total_gib,
        },
        "device_fit_estimate": {
            "fits_16gb_t4": total_gib <= 15.0,
            "fits_24gb_a10g": total_gib <= 22.5,
            "fits_80gb_a100": total_gib <= 76.0,
        },
        "note": "Analytical estimate; not a measured GPU peak VRAM reading.",
    }
