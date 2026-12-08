#!/usr/bin/env python3
"""Wrapper entrypoint for Halo 1.3.0 Online Environmental GRPO on our Bio-Chem environments.

Registers the native `bio_chem` environment (BioLab + MolBio + RetroGen) in Halo's registry,
then delegates directly to `scripts.training.grpo.environmental.main`.

Usage:
    CUDA_VISIBLE_DEVICES=0,1,2,3 DIST_NCCL_TIMEOUT_MINUTES=60 \
      torchrun --nproc_per_node=4 bio_posttrain/training/run_env_grpo_bio.py \
      bio_posttrain/recipes/stage3_env_grpo_gemma4_26b_biochem_ep4.yaml
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Ensure Ray worker processes also inherit REPO_ROOT on PYTHONPATH
existing_pp = os.environ.get("PYTHONPATH", "")
if str(REPO_ROOT) not in existing_pp.split(":"):
    os.environ["PYTHONPATH"] = f"{REPO_ROOT}:{existing_pp}" if existing_pp else str(REPO_ROOT)

import bio_posttrain.training.halo_bio_env  # noqa: E402,F401 — registers `bio_chem`
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    with_distributed_teardown(main)()
