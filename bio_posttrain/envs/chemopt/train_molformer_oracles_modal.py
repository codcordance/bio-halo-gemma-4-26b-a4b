"""
Train and cache 6-endpoint MoLFormer-XL 5-head ADMET Ensembles (Oracle A) +
Mahalanobis OOD Detectors + Independent Morgan-FP GBDT Validators (Oracle B)
on Modal GPU, plus curate starting drug-lead pools for ChemOpt-MoLFormer-RL.

Endpoints (official scikit-fingerprints TDC scaffold splits):
  1. herg       : TDC_herg_karim (binary cardiotoxicity)
  2. solubility : TDC_solubility_aqsoldb (regression LogS)
  3. bbb        : TDC_bbb_martins (binary CNS BBB permeability)
  4. ames       : TDC_ames (binary mutagenicity)
  5. cyp3a4     : TDC_cyp3a4_veith (binary CYP3A4 inhibition)
  6. hlm        : TDC_hlm (binary/regression HLM metabolic stability; auto-detected)

Artifacts saved to Modal Volume `bio-rl-molformer-oracles` under `/vol/oracles_v1/`.
"""

import json
import math
import os
import time
from pathlib import Path

import modal

app = modal.App("molformer-admet-oracle-trainer")
vol = modal.Volume.from_name("bio-rl-molformer-oracles", create_if_missing=True)

train_image = (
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
)

ENDPOINTS = [
    ("herg", "scikit-fingerprints/TDC_herg_karim", "tdc_herg_karim.csv", "tdc_herg_karim_splits.json"),
    ("solubility", "scikit-fingerprints/TDC_solubility_aqsoldb", "tdc_solubility_aqsoldb.csv", "tdc_solubility_aqsoldb_splits.json"),
    ("bbb", "scikit-fingerprints/TDC_bbb_martins", "tdc_bbb_martins.csv", "tdc_bbb_martins_splits.json"),
    ("ames", "scikit-fingerprints/TDC_ames", "tdc_ames.csv", "tdc_ames_splits.json"),
    ("cyp3a4", "scikit-fingerprints/TDC_cyp3a4_veith", "tdc_cyp3a4_veith.csv", "tdc_cyp3a4_veith_splits.json"),
    ("hlm", "scikit-fingerprints/TDC_hlm", "tdc_hlm.csv", "tdc_hlm_splits.json"),
]


@app.function(
    image=train_image,
    gpu="A10G",
    cpu=4.0,
    memory=16384,
    timeout=1800,
    volumes={"/vol": vol},
)
def train_all_oracles() -> dict:
    import joblib
    import numpy as np
    import pandas as pd
    import requests
    import torch
    import torch.nn as nn
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, FilterCatalog, QED, rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
    from transformers import AutoModel, AutoTokenizer

    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    out_dir = Path("/vol/oracles_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load PAINS filter
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_catalog = FilterCatalog.FilterCatalog(pains_params)

    # 1. Download all 6 TDC datasets & official scaffold splits
    raw_data = {}
    all_smiles = set()
    for name, repo, csv_name, split_name in ENDPOINTS:
        base = f"https://huggingface.co/datasets/{repo}/resolve/main"
        r_csv = requests.get(f"{base}/{csv_name}", timeout=60)
        r_csv.raise_for_status()
        csv_path = f"/tmp/{csv_name}"
        Path(csv_path).write_bytes(r_csv.content)
        df = pd.read_csv(csv_path)

        r_sp = requests.get(f"{base}/{split_name}", timeout=60)
        r_sp.raise_for_status()
        splits = r_sp.json()

        # Identify SMILES and label columns
        smi_col = "SMILES" if "SMILES" in df.columns else [c for c in df.columns if "smi" in c.lower()][0]
        y_col = "Y" if "Y" in df.columns else [c for c in df.columns if c != smi_col][-1]

        # Canonicalize SMILES while keeping index mapping to splits
        idx_to_row = {}
        for idx, row in df.iterrows():
            smi = str(row[smi_col])
            y_val = float(row[y_col])
            if math.isnan(y_val):
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            csmi = Chem.MolToSmiles(mol, canonical=True)
            idx_to_row[int(idx)] = (csmi, y_val)
            all_smiles.add(csmi)

        ys_all = [v[1] for v in idx_to_row.values()]
        uniq_y = set(ys_all)
        task_type = "classification" if uniq_y.issubset({0.0, 1.0}) else "regression"

        split_rows = {}
        for sp_key in ["train", "valid", "test"]:
            idxs = splits.get(sp_key, [])
            split_rows[sp_key] = [idx_to_row[i] for i in idxs if i in idx_to_row]

        raw_data[name] = {
            "task_type": task_type,
            "splits": split_rows,
            "n_total": len(idx_to_row),
            "y_mean": float(np.mean(ys_all)),
            "y_std": float(np.std(ys_all) + 1e-8),
        }
        print(
            f"[DATA] {name:11s} ({task_type:14s}) | total={len(idx_to_row):5d} "
            f"train={len(split_rows['train']):5d} valid={len(split_rows['valid']):4d} test={len(split_rows['test']):4d}",
            flush=True,
        )

    # 2. Embed all unique SMILES once with ibm/MoLFormer-XL-both-10pct on GPU
    all_smiles_list = sorted(all_smiles)
    print(f"[EMBED] Loading ibm/MoLFormer-XL-both-10pct for {len(all_smiles_list)} unique SMILES...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "ibm/MoLFormer-XL-both-10pct"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    mf_model = AutoModel.from_pretrained(model_name, trust_remote_code=True, deterministic_eval=True)
    mf_model.to(device).eval()

    # Cache tokenizer + model locally to volume too for fast CPU/GPU env loading
    mf_cache_dir = out_dir / "molformer_hf"
    if not mf_cache_dir.exists():
        tokenizer.save_pretrained(str(mf_cache_dir))
        mf_model.save_pretrained(str(mf_cache_dir))

    t_emb = time.time()
    emb_dim = mf_model.config.hidden_size
    embs = np.zeros((len(all_smiles_list), emb_dim), dtype=np.float32)
    bs = 256
    with torch.no_grad():
        for i in range(0, len(all_smiles_list), bs):
            batch = all_smiles_list[i : i + bs]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=202, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = mf_model(**enc)
                pooled = out.pooler_output
            embs[i : i + bs] = pooled.float().cpu().numpy()
    smi_to_idx = {s: i for i, s in enumerate(all_smiles_list)}
    print(f"[EMBED] Embedded {len(all_smiles_list)} SMILES ({emb_dim}d) in {time.time() - t_emb:.1f}s", flush=True)

    # Precompute Morgan-FP + 8 RDKit 2D features for Oracle B
    t_fp = time.time()
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    def featurize_oracle_b(smiles_list: list[str]) -> np.ndarray:
        arr = np.zeros((len(smiles_list), 1024 + 8), dtype=np.float32)
        for idx, s in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            fp = mfpgen.GetFingerprintAsNumPy(mol)
            arr[idx, :1024] = fp
            arr[idx, 1024] = Descriptors.MolWt(mol) / 500.0
            arr[idx, 1025] = Descriptors.MolLogP(mol) / 5.0
            arr[idx, 1026] = Descriptors.TPSA(mol) / 150.0
            arr[idx, 1027] = Descriptors.NumHDonors(mol) / 5.0
            arr[idx, 1028] = Descriptors.NumHAcceptors(mol) / 10.0
            arr[idx, 1029] = Descriptors.NumRotatableBonds(mol) / 10.0
            arr[idx, 1030] = Descriptors.RingCount(mol) / 5.0
            arr[idx, 1031] = QED.qed(mol)
        return arr

    all_fp_feats = featurize_oracle_b(all_smiles_list)
    print(f"[FP] Computed 1032d Morgan+RDKit features in {time.time() - t_fp:.1f}s", flush=True)

    class HeadMLP(nn.Module):
        def __init__(self, in_dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(256, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(64, 1),
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)

    # 3. Train 5-head MoLFormer Ensemble + Mahalanobis OOD + Oracle B for each endpoint
    metrics_summary = {}
    for name, _, _, _ in ENDPOINTS:
        info = raw_data[name]
        ttype = info["task_type"]
        tr_rows = info["splits"]["train"]
        va_rows = info["splits"]["valid"]
        te_rows = info["splits"]["test"]

        X_tr = embs[[smi_to_idx[s] for s, _ in tr_rows]]
        y_tr = np.array([y for _, y in tr_rows], dtype=np.float32)
        X_va = embs[[smi_to_idx[s] for s, _ in va_rows]]
        y_va = np.array([y for _, y in va_rows], dtype=np.float32)
        X_te = embs[[smi_to_idx[s] for s, _ in te_rows]]
        y_te = np.array([y for _, y in te_rows], dtype=np.float32)

        # Standardize embeddings on train split
        x_mu = X_tr.mean(axis=0, keepdims=True)
        x_sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr_n = (X_tr - x_mu) / x_sd
        X_va_n = (X_va - x_mu) / x_sd
        X_te_n = (X_te - x_mu) / x_sd

        # Mahalanobis OOD statistics on standardized train embeddings
        cov = np.cov(X_tr_n, rowvar=False).astype(np.float64)
        cov_reg = cov + 0.10 * np.eye(cov.shape[0], dtype=np.float64)
        prec = np.linalg.inv(cov_reg).astype(np.float32)
        tr_md = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", X_tr_n, prec, X_tr_n)))
        md_mean = float(tr_md.mean())
        md_std = float(tr_md.std() + 1e-6)

        # Target scaling for regression
        y_mu = float(y_tr.mean()) if ttype == "regression" else 0.0
        y_sd = float(y_tr.std() + 1e-6) if ttype == "regression" else 1.0

        head_states = []
        te_preds_heads = []
        rng = np.random.default_rng(42)

        X_va_t = torch.tensor(X_va_n, dtype=torch.float32, device=device)
        X_te_t = torch.tensor(X_te_n, dtype=torch.float32, device=device)

        for h in range(5):
            torch.manual_seed(100 + h * 17)
            # 90% subsample bootstrap for genuine ensemble diversity
            sub_idx = rng.choice(len(X_tr_n), size=int(0.90 * len(X_tr_n)), replace=False)
            Xh = torch.tensor(X_tr_n[sub_idx], dtype=torch.float32, device=device)
            yh_raw = y_tr[sub_idx]
            yh = torch.tensor((yh_raw - y_mu) / y_sd, dtype=torch.float32, device=device)

            net = HeadMLP(emb_dim).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
            loss_fn = nn.BCEWithLogitsLoss() if ttype == "classification" else nn.MSELoss()

            best_val = 1e9
            best_state = None
            batch_sz = 256
            for ep in range(45):
                net.train()
                perm = torch.randperm(len(Xh), device=device)
                for b0 in range(0, len(Xh), batch_sz):
                    bi = perm[b0 : b0 + batch_sz]
                    opt.zero_grad()
                    out = net(Xh[bi])
                    loss = loss_fn(out, yh[bi])
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    va_out = net(X_va_t)
                    va_y = torch.tensor((y_va - y_mu) / y_sd, dtype=torch.float32, device=device)
                    va_loss = float(loss_fn(va_out, va_y).item())
                if va_loss < best_val:
                    best_val = va_loss
                    best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

            net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            net.eval()
            with torch.no_grad():
                te_raw = net(X_te_t).cpu().numpy()
                if ttype == "classification":
                    te_p = 1.0 / (1.0 + np.exp(-np.clip(te_raw, -20, 20)))
                else:
                    te_p = te_raw * y_sd + y_mu
            te_preds_heads.append(te_p)
            head_states.append(best_state)

        te_ens_stack = np.stack(te_preds_heads, axis=0)
        te_ens_mean = te_ens_stack.mean(axis=0)
        te_ens_std = te_ens_stack.std(axis=0)

        # Train Independent Oracle B (Morgan-FP + RDKit 2D -> HistGradientBoosting)
        Xb_tr = all_fp_feats[[smi_to_idx[s] for s, _ in tr_rows + va_rows]]
        yb_tr = np.array([y for _, y in tr_rows + va_rows], dtype=np.float32)
        Xb_te = all_fp_feats[[smi_to_idx[s] for s, _ in te_rows]]

        if ttype == "classification":
            ob = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.06, random_state=77)
            ob.fit(Xb_tr, yb_tr.astype(int))
            ob_te = ob.predict_proba(Xb_te)[:, 1]
            m_a = {"test_auroc": round(float(roc_auc_score(y_te, te_ens_mean)), 4)}
            m_b = {"test_auroc": round(float(roc_auc_score(y_te, ob_te)), 4)}
        else:
            ob = HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.06, random_state=77)
            ob.fit(Xb_tr, yb_tr)
            ob_te = ob.predict(Xb_te)
            m_a = {
                "test_r2": round(float(r2_score(y_te, te_ens_mean)), 4),
                "test_rmse": round(float(math.sqrt(mean_squared_error(y_te, te_ens_mean))), 4),
            }
            m_b = {
                "test_r2": round(float(r2_score(y_te, ob_te)), 4),
                "test_rmse": round(float(math.sqrt(mean_squared_error(y_te, ob_te))), 4),
            }

        corr_ab = float(np.corrcoef(te_ens_mean, ob_te)[0, 1])
        metrics_summary[name] = {
            "task_type": ttype,
            "n_train": len(tr_rows),
            "n_valid": len(va_rows),
            "n_test": len(te_rows),
            "oracle_a_molformer_5head": m_a,
            "oracle_b_morgan_gbdt": m_b,
            "oracle_ab_test_corr": round(corr_ab, 4),
            "test_mean_epistemic_std": round(float(te_ens_std.mean()), 4),
        }
        print(
            f"[ORACLE] {name:11s} | MoLFormer-5H={m_a} | OracleB-GBDT={m_b} | corr(A,B)={corr_ab:.3f} | std={te_ens_std.mean():.4f}",
            flush=True,
        )

        # Save endpoint bundle
        ep_dir = out_dir / name
        ep_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "task_type": ttype,
                "emb_dim": emb_dim,
                "x_mu": x_mu.astype(np.float32),
                "x_sd": x_sd.astype(np.float32),
                "y_mu": y_mu,
                "y_sd": y_sd,
                "prec": prec,
                "md_mean": md_mean,
                "md_std": md_std,
                "heads": head_states,
            },
            ep_dir / "molformer_ensemble.pt",
        )
        joblib.dump(ob, ep_dir / "oracle_b_gbdt.joblib", compress=3)

    # 4. Curate rich starting-lead pools (from TRAIN splits ONLY, zero test leakage!)
    print("[LEADS] Scoring train molecules to curate starting lead pools for 4 ChemOpt-MoLFormer-RL envs...", flush=True)
    # Build candidate pool from train splits of herg, ames, cyp3a4, bbb, hlm
    train_pool_smiles = set()
    for ep_name in ["herg", "ames", "cyp3a4", "bbb", "hlm"]:
        for s, _ in raw_data[ep_name]["splits"]["train"]:
            train_pool_smiles.add(s)

    # Filter drug-like starting leads (MW 220-480, QED >= 0.35, 0 PAINS, single component, 2-5 rings)
    clean_leads = []
    for s in sorted(train_pool_smiles):
        if "." in s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        mw = Descriptors.MolWt(mol)
        if not (220.0 <= mw <= 480.0):
            continue
        qed = QED.qed(mol)
        if qed < 0.35:
            continue
        rc = Descriptors.RingCount(mol)
        if not (2 <= rc <= 5):
            continue
        if pains_catalog.HasMatch(mol):
            continue
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        clean_leads.append((s, mw, Descriptors.MolLogP(mol), Descriptors.TPSA(mol), qed, rc, scaf))

    print(f"[LEADS] {len(clean_leads)} clean drug-like train leads; scoring across all 6 MoLFormer ensembles...", flush=True)
    lead_embs = embs[[smi_to_idx[x[0]] for x in clean_leads]]
    lead_scores = {ep_name: {} for ep_name, _, _, _ in ENDPOINTS}

    for ep_name, _, _, _ in ENDPOINTS:
        ckpt = torch.load(out_dir / ep_name / "molformer_ensemble.pt", weights_only=False)
        Xn = (lead_embs - ckpt["x_mu"]) / ckpt["x_sd"]
        Xt = torch.tensor(Xn, dtype=torch.float32, device=device)
        preds = []
        for st in ckpt["heads"]:
            net = HeadMLP(emb_dim).to(device)
            net.load_state_dict({k: v.to(device) for k, v in st.items()})
            net.eval()
            with torch.no_grad():
                p = net(Xt).cpu().numpy()
                if ckpt["task_type"] == "classification":
                    p = 1.0 / (1.0 + np.exp(-np.clip(p, -20, 20)))
                else:
                    p = p * ckpt["y_sd"] + ckpt["y_mu"]
            preds.append(p)
        st_arr = np.stack(preds, axis=0)
        lead_scores[ep_name]["mu"] = st_arr.mean(axis=0)
        lead_scores[ep_name]["sd"] = st_arr.std(axis=0)

    lead_records = []
    for i, (s, mw, logp, tpsa, qed, rc, scaf) in enumerate(clean_leads):
        rec = {
            "smiles": s,
            "scaffold": scaf,
            "mw": round(float(mw), 2),
            "logp": round(float(logp), 2),
            "tpsa": round(float(tpsa), 2),
            "qed": round(float(qed), 4),
            "rings": int(rc),
        }
        for ep_name, _, _, _ in ENDPOINTS:
            rec[f"{ep_name}_mu"] = round(float(lead_scores[ep_name]["mu"][i]), 4)
            rec[f"{ep_name}_sd"] = round(float(lead_scores[ep_name]["sd"][i]), 4)
        lead_records.append(rec)

    # Deduplicate by Murcko scaffold so every lead task has structural diversity!
    def pick_diverse(filtered_recs, key, reverse=True, limit=180):
        ordered = sorted(filtered_recs, key=key, reverse=reverse)
        seen_scaf = {}
        out = []
        for r in ordered:
            sc = r["scaffold"]
            if seen_scaf.get(sc, 0) >= 2:
                continue
            seen_scaf[sc] = seen_scaf.get(sc, 0) + 1
            out.append(r)
            if len(out) >= limit:
                break
        return out

    pools = {
        # Env 2A: High hERG cardiotoxicity -> reduce hERG while keeping solubility & QED
        "leadopt_herg_sol": pick_diverse(
            [r for r in lead_records if r["herg_mu"] >= 0.72 and r["solubility_mu"] >= -5.5 and r["herg_sd"] <= 0.15],
            key=lambda r: r["herg_mu"] - 0.3 * abs(r["solubility_mu"] + 3.5),
            limit=200,
        ),
        # Env 2B: CNS / BBB optimization + Ames safety -> raise BBB while keeping Ames low & TPSA <= 90
        "cns_bbb_safety": pick_diverse(
            [r for r in lead_records if r["bbb_mu"] <= 0.45 and r["tpsa"] >= 65.0 and r["mw"] <= 450.0],
            key=lambda r: -r["bbb_mu"] + 0.01 * r["tpsa"],
            limit=200,
        ),
        # Env 2C: Ames mutagenicity + CYP3A4 DDI detox -> detoxify mutagenic/CYP-inhibiting leads
        "detox_ames_cyp3a4": pick_diverse(
            [r for r in lead_records if r["ames_mu"] >= 0.70 and r["cyp3a4_mu"] >= 0.55],
            key=lambda r: r["ames_mu"] + r["cyp3a4_mu"],
            limit=200,
        ),
        # Env 2D: Metabolic stability (HLM) + CYP3A4 shield + Scaffold Hop (generalizes MetaboEnv + MoLFormer!)
        "metab_shield_scaffoldhop": pick_diverse(
            [r for r in lead_records if r["cyp3a4_mu"] >= 0.65 and r["logp"] >= 2.8 and r["rings"] >= 3],
            key=lambda r: r["cyp3a4_mu"] + 0.15 * r["logp"] - 0.5 * r["hlm_mu"],
            limit=200,
        ),
    }

    (out_dir / "starting_leads.json").write_text(json.dumps(pools, indent=2))
    (out_dir / "oracle_metrics.json").write_text(json.dumps(metrics_summary, indent=2))
    vol.commit()

    elapsed = round(time.time() - t0, 1)
    summary = {
        "elapsed_sec": elapsed,
        "unique_smiles_embedded": len(all_smiles_list),
        "metrics": metrics_summary,
        "lead_pool_sizes": {k: len(v) for k, v in pools.items()},
    }
    print(f"\n=== ALL 6 MOLFORMER ORACLES TRAINED & COMMITTED in {elapsed}s ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main():
    res = train_all_oracles.remote()
    out_p = Path(__file__).resolve().parent / "oracle_training_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved local summary to {out_p}")
