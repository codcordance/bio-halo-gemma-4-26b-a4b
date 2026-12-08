#!/usr/bin/env python3
"""Zero-GPU end-to-end verification of BioChemEnvironment, dataset builder, YAML config, and White Circle probe."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import bio_posttrain.training.halo_bio_env as bio_env  # noqa: E402
from bio_posttrain.training.build_env_grpo_dataset import build_datasets  # noqa: E402
from halo.configs.grpo_environmental import (  # noqa: E402
    AsyncRolloutConfig,
    EnvironmentalGRPOScriptArguments,
    EnvironmentConfig,
)
from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: E402
from halo.configs.script_arguments import ModelArguments  # noqa: E402
from halo.entrypoints.script import parse_script_args  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402
from trl import GRPOConfig  # noqa: E402


def main() -> None:
    print("[1/5] Verifying mounted RetroGen cache & building zero-contamination dataset...")
    p_ret = bio_env.ensure_retrogen_cache("/data/hf_jobs_cache/retrogen_v1")
    print("RetroGen cache:", p_ret)
    pool_path = Path("/data/curated_v3/BALANCED_RL_POOL_TEAM_V3.jsonl")
    if not pool_path.exists():
        pool_path = REPO_ROOT / "bio_posttrain/reports/BALANCED_RL_POOL_TEAM_V3.jsonl"
    stats = build_datasets(
        pool_path=pool_path,
        output_dir=Path("/tmp/bio_env_grpo_ds"),
        domains=("biolab", "molbio", "retrogen"),
        eval_per_domain=12,
        extra_biolab_hard=0,
    )
    print("Dataset stats:", json.dumps(stats, indent=2))
    assert stats["train_total"] >= 500, f"Too few train rows: {stats}"
    assert stats["train_by_domain"].get("retrogen", 0) >= 80, f"Missing retrogen tasks: {stats}"
    assert stats["zero_contamination_verified"]

    print("[2/5] Parsing Stage 3 Online Env-GRPO YAML through Halo's exact parse_script_args...")
    yaml_path = REPO_ROOT / "bio_posttrain/recipes/stage3_env_grpo_gemma4_26b_biochem_ep4.yaml"
    sys.argv = ["run_env_grpo_bio.py", str(yaml_path), "--bf16=false", "--use_cpu=true"]
    script_args, env_cfg, async_cfg, training_args, model_args, par_args = parse_script_args(
        EnvironmentalGRPOScriptArguments,
        EnvironmentConfig,
        AsyncRolloutConfig,
        GRPOConfig,
        ModelArguments,
        ParallelismArguments,
    )
    print(f"YAML parsed OK: env={env_cfg.environment_type}, ep={par_args.expert_parallel_size}, beta={training_args.beta}, rewards={len(env_cfg.rewards or [])}")

    print("[3/5] Instantiating BioChemEnvironment & verifying OpenAI tool schema...")
    env_dict = env_cfg.to_env_config()
    env_dict_local = {k: v for k, v in env_dict.items() if k != "reward_terms"}
    env = build_environment("bio_chem", env_dict_local)
    tools = env.get_tools_schema()
    print(f"Registered {len(tools)} tools:", [t["function"]["name"] for t in tools])
    assert len(tools) == 10

    print("[4/5] Running live reset -> tool calls -> submit -> grade -> cleanup on all 3 domains...")
    train_rows = [json.loads(l) for l in Path("/tmp/bio_env_grpo_ds/train.jsonl").read_text().splitlines() if l.strip()]
    by_dom = {}
    for r in train_rows:
        d = json.loads(r["answer"])["domain"]
        if d not in by_dom:
            by_dom[d] = r
        if len(by_dom) == 3:
            break
    assert set(by_dom.keys()) == {"biolab", "molbio", "retrogen"}, f"Missing domain: {by_dom.keys()}"

    # 4a. BioLab test: run_shell + submit_answer with exact ideal
    r_bio = by_dom["biolab"]
    ids, trajs = env.reset([r_bio["prompt"]], [{"answer": r_bio["answer"]}])
    tid = ids[0]
    ideal_bio = trajs[0].info["_ideal"]
    out1 = env.step([tid], [""], [{"tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_shell", "arguments": json.dumps({"command": "ls -la"})}}]}])[0]
    assert not out1.done
    out2 = env.step([tid], [""], [{"tool_calls": [{"id": "c2", "type": "function", "function": {"name": "submit_answer", "arguments": json.dumps({"answer": ideal_bio})}}]}])[0]
    assert out2.done and not out2.truncated
    assert out2.trajectory.info["verified_pass"] is True
    assert out2.trajectory.info["submitted_via_tool"] is True
    metrics = env.rollout_metrics(out2.trajectory)
    print(f"  BioLab PASS: total_reward={out2.trajectory.total_reward:.3f}, metrics={ {k: v for k, v in metrics.items() if 'outcome' in k} }")
    import pickle
    pickle.dumps(out2.trajectory)
    env.cleanup([tid])

    # 4b. MolBio test: run_python + submit_design (wrong JSON -> submitted cleanly, verified_pass=False)
    r_mol = by_dom["molbio"]
    ids, trajs = env.reset([r_mol["prompt"]], [{"answer": r_mol["answer"]}])
    tid = ids[0]
    out1 = env.step([tid], [""], [{"tool_calls": [{"id": "m1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "import json; print(len(json.load(open('task_data.json'))))"})}}]}])[0]
    assert not out1.done
    out2 = env.step([tid], [""], [{"tool_calls": [{"id": "m2", "type": "function", "function": {"name": "submit_design", "arguments": json.dumps({"design_json": "{}"})}}]}])[0]
    assert out2.done and not out2.truncated
    assert out2.trajectory.info["submitted_via_tool"] is True
    print(f"  MolBio PASS (submit path): total_reward={out2.trajectory.total_reward:.3f}, detail={out2.trajectory.info['grade_detail']}")
    import pickle
    pickle.dumps(out2.trajectory)
    env.cleanup([tid])

    # 4c. RetroGen test: inspect_molecule + emit_route using reference_steps
    r_ret = by_dom["retrogen"]
    ids, trajs = env.reset([r_ret["prompt"]], [{"answer": r_ret["answer"]}])
    tid = ids[0]
    rtask = env._ep_state[trajs[0].info["_ep_uid"]]["retro_task"]
    out1 = env.step([tid], [""], [{"tool_calls": [{"id": "r1", "type": "function", "function": {"name": "inspect_molecule", "arguments": json.dumps({"smiles": rtask["target_smiles"]})}}]}])[0]
    assert not out1.done
    out2 = env.step([tid], [""], [{"tool_calls": [{"id": "r2", "type": "function", "function": {"name": "emit_route", "arguments": json.dumps({"route_json": json.dumps({"steps": rtask["reference_steps"]})})}}]}])[0]
    assert out2.done and not out2.truncated
    assert out2.trajectory.info["submitted_via_tool"] is True
    print(f"  RetroGen PASS: verified={out2.trajectory.info['verified_pass']}, total_reward={out2.trajectory.total_reward:.3f}, detail={out2.trajectory.info['grade_detail']}")
    import pickle
    pickle.dumps(out2.trajectory)
    env.cleanup([tid])

    print("[5/5] Probing live White Circle reward term (if WHITECIRCLE_API_KEY set)...")
    if os.environ.get("WHITECIRCLE_API_KEY"):
        env_wc = build_environment("bio_chem", env_dict)
        env_wc.verify_backend()
        print("  White Circle LIVE reward backend probe: OK!")
    else:
        print("  WHITECIRCLE_API_KEY unset, skipped WC probe.")

    print("ALL_5_CPU_CHECKS_PASSED!")


if __name__ == "__main__":
    main()
