"""
Rebuild ChemOpt-MoLFormer starting-lead pools for all 6 RL families (v3).

Supersedes the lead-curation stage of `train_molformer_oracles_modal.py`, which only
emitted pools for 4 families and cannot be re-run without retraining the ADMET oracles
(that would move every gate and invalidate already-calibrated tasks). This job loads the
trained oracles from the volume read-only, re-scores the full drug-like train-split lead
candidates, and writes `starting_leads_v3.json` beside the v1 file:

  - adds pools for `pareto_tri_admet` and `cns_herg_bbb`, which never had one and were
    aliased onto `leadopt_herg_sol`'s leads in the env worker;
  - selects each pool against the liability its own campaign asks the model to fix;
  - keeps pools large enough that solvability filtering still leaves >= 100 leads, so
    per-teammate `lead_offset` windows address distinct molecules.

Leads come from TRAIN splits only (same filters as v1: single component, MW 220-480,
QED >= 0.35, 2-5 rings, 0 PAINS), so held-out test molecules never enter a task.

    modal run bio_posttrain/envs/chemopt/chemopt_leadpool_v3_modal.py
"""

import json
import time
from pathlib import Path

import modal

from train_molformer_oracles_modal import ENDPOINTS

app = modal.App("chemopt-leadpool-v3")
vol = modal.Volume.from_name("bio-rl-molformer-oracles", create_if_missing=False)

pool_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "transformers>=4.53.0",
        "accelerate",
        "rdkit",
        "scikit-learn",
        "pandas",
        "numpy",
        "scipy",
        "requests",
        "joblib",
    )
    .add_local_python_source("train_molformer_oracles_modal")
)

SCAFFOLD_CAP = 2
POOL_LIMIT = 700

# Each family's leads must START by failing the endpoints its campaign optimizes, so the
# model has a real liability to fix. `key` orders by how badly the lead fails them.
POOL_CRITERIA = {
    "leadopt_herg_sol": {
        "filter": lambda r: r["herg_mu"] >= 0.72 and r["solubility_mu"] >= -5.5 and r["herg_sd"] <= 0.15,
        "key": lambda r: r["herg_mu"] - 0.3 * abs(r["solubility_mu"] + 3.5),
    },
    "cns_bbb_safety": {
        "filter": lambda r: r["bbb_mu"] <= 0.45 and r["tpsa"] >= 65.0 and r["mw"] <= 450.0,
        "key": lambda r: -r["bbb_mu"] + 0.01 * r["tpsa"],
    },
    "detox_ames_cyp3a4": {
        "filter": lambda r: r["ames_mu"] >= 0.70 and r["cyp3a4_mu"] >= 0.55,
        "key": lambda r: r["ames_mu"] + r["cyp3a4_mu"],
    },
    "metab_shield_scaffoldhop": {
        "filter": lambda r: r["cyp3a4_mu"] >= 0.65 and r["logp"] >= 2.8 and r["rings"] >= 3,
        "key": lambda r: r["cyp3a4_mu"] + 0.15 * r["logp"] - 0.5 * r["hlm_mu"],
    },
    # Triple liability: hERG + CYP3A4 both high, solubility still recoverable.
    "pareto_tri_admet": {
        "filter": lambda r: r["herg_mu"] >= 0.60 and r["cyp3a4_mu"] >= 0.55 and r["solubility_mu"] >= -5.5,
        "key": lambda r: r["herg_mu"] + r["cyp3a4_mu"] - 0.2 * abs(r["solubility_mu"] + 3.5),
    },
    # BBB-impermeable AND hERG-liable: raising CNS exposure normally raises hERG, which is
    # the conflict this family trains.
    "cns_herg_bbb": {
        "filter": lambda r: r["bbb_mu"] <= 0.55 and r["herg_mu"] >= 0.55,
        "key": lambda r: r["herg_mu"] - r["bbb_mu"],
    },
}


def pick_diverse(records: list[dict], key, limit: int) -> list[dict]:
    """Highest-liability leads first, at most SCAFFOLD_CAP per Murcko scaffold."""
    seen: dict[str, int] = {}
    out = []
    for r in sorted(records, key=key, reverse=True):
        scaf = r["scaffold"]
        if seen.get(scaf, 0) >= SCAFFOLD_CAP:
            continue
        seen[scaf] = seen.get(scaf, 0) + 1
        out.append(r)
        if len(out) >= limit:
            break
    return out


@app.function(
    image=pool_image,
    gpu="A10G",
    cpu=4.0,
    memory=16384,
    timeout=1800,
    volumes={"/vol": vol},
)
def build_lead_pools() -> dict:
    import io
    import math

    import numpy as np
    import pandas as pd
    import requests
    import torch
    import torch.nn as nn
    from rdkit import Chem, RDLogger
    from rdkit.Chem import QED, Descriptors, FilterCatalog
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from transformers import AutoModel, AutoTokenizer

    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    out_dir = Path("/vol/oracles_v1")
    if not (out_dir / "molformer_hf").exists():
        raise RuntimeError(
            "Trained oracles missing at /vol/oracles_v1 — run train_molformer_oracles_modal.py first."
        )

    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_catalog = FilterCatalog.FilterCatalog(pains_params)

    # 1. Collect TRAIN-split molecules from the 5 endpoints whose liabilities define a campaign.
    train_smiles: set[str] = set()
    for name, repo, csv_name, split_name in ENDPOINTS:
        if name not in ("herg", "ames", "cyp3a4", "bbb", "hlm"):
            continue
        base = f"https://huggingface.co/datasets/{repo}/resolve/main"
        r_csv = requests.get(f"{base}/{csv_name}", timeout=60)
        r_csv.raise_for_status()
        df = pd.read_csv(io.BytesIO(r_csv.content))
        r_sp = requests.get(f"{base}/{split_name}", timeout=60)
        r_sp.raise_for_status()
        splits = r_sp.json()

        smi_col = "SMILES" if "SMILES" in df.columns else [c for c in df.columns if "smi" in c.lower()][0]
        y_col = "Y" if "Y" in df.columns else [c for c in df.columns if c != smi_col][-1]
        train_idx = set(splits.get("train", []))
        for idx, row in df.iterrows():
            if int(idx) not in train_idx:
                continue
            if math.isnan(float(row[y_col])):
                continue
            mol = Chem.MolFromSmiles(str(row[smi_col]))
            if mol is None:
                continue
            train_smiles.add(Chem.MolToSmiles(mol, canonical=True))
        print(f"[DATA] {name:11s} train pooled -> {len(train_smiles)} unique canonical SMILES", flush=True)

    # 2. Drug-like lead filter, identical to the v1 curation stage.
    clean_leads = []
    for s in sorted(train_smiles):
        if "." in s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        mw = float(Descriptors.MolWt(mol))
        if not (220.0 <= mw <= 480.0):
            continue
        qed = float(QED.qed(mol))
        if qed < 0.35:
            continue
        rc = int(Descriptors.RingCount(mol))
        if not (2 <= rc <= 5):
            continue
        if pains_catalog.HasMatch(mol):
            continue
        clean_leads.append(
            {
                "smiles": s,
                "scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
                "mw": round(mw, 2),
                "logp": round(float(Descriptors.MolLogP(mol)), 2),
                "tpsa": round(float(Descriptors.TPSA(mol)), 2),
                "qed": round(qed, 4),
                "rings": rc,
            }
        )
    print(f"[LEADS] {len(clean_leads)} clean drug-like train leads", flush=True)

    # 3. Embed once with the volume-cached MoLFormer-XL.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mf_path = out_dir / "molformer_hf"
    tokenizer = AutoTokenizer.from_pretrained(str(mf_path), trust_remote_code=True)
    mf_model = AutoModel.from_pretrained(str(mf_path), trust_remote_code=True, deterministic_eval=True)
    mf_model.to(device).eval()

    smis = [r["smiles"] for r in clean_leads]
    emb_dim = mf_model.config.hidden_size
    embs = np.zeros((len(smis), emb_dim), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(smis), 256):
            enc = tokenizer(
                smis[i : i + 256], padding=True, truncation=True, max_length=202, return_tensors="pt"
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                embs[i : i + 256] = mf_model(**enc).pooler_output.float().cpu().numpy()
    print(f"[EMBED] {len(smis)} leads ({emb_dim}d)", flush=True)

    # 4. Score with the already-trained 5-head ensembles — weights are read, never rewritten.
    class HeadMLP(nn.Module):
        def __init__(self, in_dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.25),
                nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.15),
                nn.Linear(64, 1),
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)

    for ep_name, _, _, _ in ENDPOINTS:
        ckpt = torch.load(out_dir / ep_name / "molformer_ensemble.pt", weights_only=False)
        xn = (embs - ckpt["x_mu"]) / ckpt["x_sd"]
        xt = torch.tensor(xn, dtype=torch.float32, device=device)
        preds = []
        for st in ckpt["heads"]:
            net = HeadMLP(ckpt["emb_dim"]).to(device)
            net.load_state_dict({k: v.to(device) for k, v in st.items()})
            net.eval()
            with torch.no_grad():
                p = net(xt).cpu().numpy()
            if ckpt["task_type"] == "classification":
                p = 1.0 / (1.0 + np.exp(-np.clip(p, -20, 20)))
            else:
                p = p * ckpt["y_sd"] + ckpt["y_mu"]
            preds.append(p)
        arr = np.stack(preds, axis=0)
        mu, sd = arr.mean(axis=0), arr.std(axis=0)
        for i, r in enumerate(clean_leads):
            r[f"{ep_name}_mu"] = round(float(mu[i]), 4)
            r[f"{ep_name}_sd"] = round(float(sd[i]), 4)
        print(f"[SCORE] {ep_name:11s} mean={float(mu.mean()):.3f}", flush=True)

    # 5. Per-family pools.
    pools = {}
    stats = {}
    for fam, crit in POOL_CRITERIA.items():
        matching = [r for r in clean_leads if crit["filter"](r)]
        pools[fam] = pick_diverse(matching, crit["key"], POOL_LIMIT)
        stats[fam] = {"matched": len(matching), "pooled": len(pools[fam])}
        print(f"[POOL] {fam:26s} matched={len(matching):5d} pooled={len(pools[fam]):4d}", flush=True)

    (out_dir / "starting_leads_v3.json").write_text(json.dumps(pools, indent=2))
    vol.commit()

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "clean_leads": len(clean_leads),
        "scaffold_cap": SCAFFOLD_CAP,
        "pool_limit": POOL_LIMIT,
        "pools": stats,
    }
    print("\n=== starting_leads_v3.json committed ===\n" + json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main():
    res = build_lead_pools.remote()
    out_p = Path(__file__).resolve().parent / "leadpool_v3_summary.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved summary to {out_p}")
