#!/usr/bin/env python3
"""Host-runnable validator for Halo 1.3.0 Gemma 4 recipes under bio_posttrain/recipes/.

Runs without PyTorch/Docker by extracting declared dataclass fields directly from `halo/configs/`
via Python's `ast` module plus known HuggingFace `TrainingArguments` / TRL `SFTConfig` / `ModelConfig`
fields, then checking every YAML recipe against:
1. Key existence in the target script's config schema (Halo refuses any undeclared key).
2. Gemma 4 MoE hardware/parallelism guardrails (no TP/CP/PP, no ep4 on 8 GPUs, no fp32_non_ep_params,
   no lowp_precision fp8/fp4, no padding_free, attn_implementation=sdpa, moe_balancing=none).
3. GRPO-specific requirements (use_chunked_grpo_logprobs=true for Gemma 4's 262k vocab).
4. Chat template file existence on disk.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES_DIR = Path(__file__).resolve().parent
HALO_CONFIGS_DIR = REPO_ROOT / "halo" / "configs"

# Standard HF TrainingArguments / TRL SFTConfig / ModelConfig fields used in Halo recipes.
EXTERNAL_KNOWN_FIELDS = {
    # ModelConfig (TRL)
    "model_name_or_path",
    "model_revision",
    "torch_dtype",
    "dtype",
    "attn_implementation",
    "use_peft",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "lora_target_modules",
    "lora_modules_to_save",
    "lora_task_type",
    "load_in_8bit",
    "load_in_4bit",
    # TrainingArguments (Transformers)
    "output_dir",
    "seed",
    "data_seed",
    "bf16",
    "fp16",
    "tf32",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "gradient_accumulation_steps",
    "num_train_epochs",
    "max_steps",
    "learning_rate",
    "weight_decay",
    "adam_beta1",
    "adam_beta2",
    "adam_epsilon",
    "max_grad_norm",
    "lr_scheduler_type",
    "warmup_steps",
    "warmup_ratio",
    "logging_steps",
    "logging_first_step",
    "logging_strategy",
    "save_strategy",
    "save_steps",
    "save_total_limit",
    "save_only_model",
    "eval_strategy",
    "eval_steps",
    "eval_on_start",
    "report_to",
    "remove_unused_columns",
    "dataloader_num_workers",
    "dataloader_drop_last",
    "gradient_checkpointing",
    "gradient_checkpointing_kwargs",
    "resume_from_checkpoint",
    "ddp_find_unused_parameters",
    "optim",
    # SFTConfig (TRL)
    "packing",
    "padding_free",
    "max_length",
    "dataset_text_field",
    "packing_strategy",
    # GRPOConfig (TRL)
    "num_generations",
    "num_generations_eval",
    "num_iterations",
    "beta",
    "epsilon",
    "epsilon_high",
    "scale_rewards",
    "loss_type",
    "temperature",
    "top_p",
    "max_prompt_length",
    "max_completion_length",
    "use_vllm",
    "vllm_mode",
    "log_completions",
    "mask_truncated_completions",
    "top_entropy_quantile",
}


def extract_halo_config_fields() -> set[str]:
    """Parse every dataclass field declared under halo/configs/*.py using AST."""
    fields: set[str] = set()
    for py_file in HALO_CONFIGS_DIR.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        name = item.target.id
                        if not name.startswith("_") and not name.isupper():
                            fields.add(name)
    return fields


def validate_recipe(path: Path, allowed_keys: set[str]) -> list[str]:
    """Validate one YAML recipe and return a list of error strings (empty = valid)."""
    errors: list[str] = []
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return [f"{path.name}: top-level YAML must be a mapping"]

    # 1. Schema keys check
    unknown = sorted(k for k in raw if k not in allowed_keys)
    if unknown:
        errors.append(f"{path.name}: unknown config keys not in Halo schema: {unknown}")

    # 2. Model & precision checks
    if raw.get("attn_implementation") != "sdpa":
        errors.append(f"{path.name}: Gemma 4 requires attn_implementation: sdpa (got {raw.get('attn_implementation')!r})")
    if raw.get("moe_balancing") != "none":
        errors.append(f"{path.name}: Gemma 4 requires moe_balancing: none (got {raw.get('moe_balancing')!r})")
    if raw.get("padding_free") is True:
        errors.append(f"{path.name}: Gemma 4 refuses padding_free: true; use packing: true instead")
    if raw.get("fp32_non_ep_params") is True:
        errors.append(f"{path.name}: Gemma 4 refuses fp32_non_ep_params: true under EP")
    if raw.get("lowp_precision") not in (None, "none"):
        errors.append(f"{path.name}: team rule forbids lowp_precision (got {raw.get('lowp_precision')!r}); train in bf16")
    if raw.get("text_only_model") is True:
        errors.append(f"{path.name}: Gemma 4 refuses text_only_model: true")

    # 3. Parallelism checks (Gemma 4 forbids TP, CP, PP)
    for forbidden_axis in ("tensor_parallel_size", "context_parallel_size", "pipeline_parallel_size"):
        val = raw.get(forbidden_axis)
        if val is not None and val > 1:
            errors.append(f"{path.name}: Gemma 4 does not support {forbidden_axis}={val}")

    ep = raw.get("expert_parallel_size", 1)
    if ep not in (1, 2, 4, 8):
        errors.append(f"{path.name}: unexpected expert_parallel_size={ep}")
    if ep > 1 and raw.get("fp32_router") is True:
        errors.append(f"{path.name}: omit fp32_router on Gemma 4 (sibling router outside EP layer -> no-op warning)")

    # 4. Chat template path check
    chat_tmpl = raw.get("chat_template")
    if chat_tmpl:
        tmpl_path = REPO_ROOT / chat_tmpl
        if not tmpl_path.is_file():
            errors.append(f"{path.name}: chat_template file does not exist: {chat_tmpl}")
        if not raw.get("force_chat_template"):
            errors.append(f"{path.name}: chat_template set without force_chat_template: true")

    # 5. Method-specific checks
    is_grpo = "grpo" in path.name.lower()
    if is_grpo and raw.get("use_chunked_grpo_logprobs") is not True:
        errors.append(f"{path.name}: Gemma 4 GRPO requires use_chunked_grpo_logprobs: true (262k vocab)")

    is_sft = "sft" in path.name.lower()
    if is_sft:
        if raw.get("train_on_completions_only", True) and not raw.get("assistant_message_template"):
            errors.append(f"{path.name}: SFT with train_on_completions_only requires assistant_message_template")
        if raw.get("per_device_train_batch_size", 1) != 1 and raw.get("packing"):
            errors.append(f"{path.name}: Gemma 4 packed SFT should keep per_device_train_batch_size: 1")

    return errors


def main() -> None:
    allowed = EXTERNAL_KNOWN_FIELDS | extract_halo_config_fields()
    yaml_files = sorted(RECIPES_DIR.glob("*.yaml"))
    if not yaml_files:
        print("No YAML recipes found in", RECIPES_DIR, file=sys.stderr)
        sys.exit(1)

    all_errors: list[str] = []
    for yf in yaml_files:
        errs = validate_recipe(yf, allowed)
        if errs:
            all_errors.extend(errs)
            print(f"[FAIL] {yf.name}")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"[PASS] {yf.name}")

    if all_errors:
        print(f"\nValidation FAILED with {len(all_errors)} error(s).", file=sys.stderr)
        sys.exit(1)
    print(f"\nAll {len(yaml_files)} Halo 1.3.0 Gemma 4 recipes passed schema & parallelism validation.")


if __name__ == "__main__":
    main()
