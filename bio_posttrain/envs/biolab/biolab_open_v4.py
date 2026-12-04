"""
BioLab Open-Ended Research Capsules V4 (8 BixBench-Caliber Multi-File Domains):
Unlike formula-spoon-fed tasks, these capsules present concise 2-3 sentence scientific
research questions over 3-5 realistic raw files + an experimental README/protocol file.
The agent must inspect ALL files, discover QC rules / confounders / normalization
conventions documented in the capsule files, and run genuine multi-stage statistical
analysis — calibrated specifically for Gemma 4 26B-A4B's ~50% (3/8-5/8) RL sweet spot!

8 Domains:
  1. open_bix_deseq_confounder    : Multi-batch RNA-seq + RIN QC + sample swap + batch-adjusted DE
  2. open_bix_variant_burden      : Somatic MAF + gnomAD/hypermutator QC + Fisher/TMB driver burden
  3. open_bix_metab_flux_ratio    : LC-MS metabolomics + IS normalization + pooled-QC RSD filtering
  4. open_bix_sc_pseudotime_corr  : scRNA-seq + doublet/UMI QC + lineage-specific pseudotime Spearman
  5. open_bix_methyl_clock_age    : DNA methylation beta/M-value + cross-reactive probe filter + age accel
  6. open_bix_crispr_drug_syn     : Dual-sgRNA combinatorial CRISPR screen + synthetic lethality GI score
  7. open_bix_viral_phylo_recomb  : Viral MSA FASTA + N-content QC + 5'/3' recombination divergence ratio
  8. open_bix_proteo_phospho_kinase: Phosphoproteomics normalized by total protein + kinase activity z-score
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed) & 0xFFFFFFFF)


def _range_ideal(val: float, rel: float = 0.015, abs_tol: float = 0.005) -> str:
    tol = max(abs(val) * rel, abs_tol)
    return f"({round(val - tol, 6)},{round(val + tol, 6)})"


# ---------------------------------------------------------------------------
# 1. Multi-batch RNA-seq + RIN QC + Sample Swap + Batch-Adjusted DE
# ---------------------------------------------------------------------------
def gen_open_bix_deseq_confounder(difficulty: int, seed: int, out_dir: Path) -> dict:
    work_dir = Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = _rng(seed * 101 + difficulty * 17)
    n_genes = 60 + 25 * difficulty
    n_samples = 16 if difficulty <= 2 else 20
    genes = [f"ENSG{10000+i:05d}" for i in range(n_genes)]
    sids = [f"S{i+1:02d}" for i in range(n_samples)]

    cond = ["Control" if i % 2 == 0 else "DrugX" for i in range(n_samples)]
    batch = ["B1" if i < n_samples // 2 else "B2" for i in range(n_samples)]
    rin = np.round(rng.uniform(7.2, 9.6, n_samples), 2)
    fail_idx = int(rng.integers(2, n_samples - 2))
    rin[fail_idx] = round(float(rng.uniform(3.1, 4.6)), 2)

    # Plant a documented sample swap between two non-failed samples of opposite condition!
    valid_c = [i for i in range(n_samples) if i != fail_idx and cond[i] == "Control"]
    valid_t = [i for i in range(n_samples) if i != fail_idx and cond[i] == "DrugX"]
    sw_a, sw_b = valid_c[0], valid_t[0]

    # Generate true counts based on TRUE condition (before manifest swap)
    true_cond = list(cond)
    # Manifest will have sw_a and sw_b swapped; README tells analyst to swap them back!
    manifest_cond = list(cond)
    manifest_cond[sw_a], manifest_cond[sw_b] = manifest_cond[sw_b], manifest_cond[sw_a]

    base_expr = rng.uniform(5.0, 10.0, n_genes)
    batch_eff = rng.normal(0.0, 1.8, n_genes)
    target_g = int(rng.integers(5, n_genes - 5))
    true_lfc = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.6, 2.8))

    lib_sizes = rng.uniform(0.7, 1.4, n_samples) * 1e6
    counts = np.zeros((n_genes, n_samples), dtype=int)
    for j in range(n_samples):
        mu_log2 = base_expr + (batch_eff if batch[j] == "B2" else 0.0) + rng.normal(0, 0.22, n_genes)
        if true_cond[j] == "DrugX":
            mu_log2[target_g] += true_lfc
        if j == fail_idx:
            mu_log2 += rng.normal(-2.5, 1.5, n_genes)
        rel_ab = np.power(2.0, mu_log2)
        probs = rel_ab / rel_ab.sum()
        counts[:, j] = np.maximum(0, np.round(probs * lib_sizes[j])).astype(int)

    pd.DataFrame(counts, index=genes, columns=sids).to_csv(work_dir / "raw_counts.tsv", sep="\t")
    pd.DataFrame({"sample_id": sids, "condition": manifest_cond, "batch": batch, "RIN": rin}).to_csv(
        work_dir / "sample_manifest.csv", index=False
    )
    (work_dir / "LAB_NOTES.txt").write_text(
        "RNA-seq Processing & QC Memo:\n"
        "- Standard lab QC excludes any sample with RIN < 6.0 prior to normalization.\n"
        f"- Wet-lab barcoding audit: samples {sids[sw_a]} and {sids[sw_b]} had their condition labels swapped in sample_manifest.csv; restore their true labels before modeling.\n"
        "- Normalization protocol: compute CPM per surviving sample, transform y = log2(CPM + 1).\n"
        "- Differential model: fit OLS `y ~ I(condition == 'DrugX') + I(batch == 'B2')` per gene and extract the DrugX treatment coefficient (batch-adjusted log2 fold change).\n"
    )

    # Exact reference solver
    df_meta = pd.read_csv(work_dir / "sample_manifest.csv")
    df_meta.loc[df_meta["sample_id"] == sids[sw_a], "condition"] = true_cond[sw_a]
    df_meta.loc[df_meta["sample_id"] == sids[sw_b], "condition"] = true_cond[sw_b]
    keep = df_meta[df_meta["RIN"] >= 6.0].copy()
    c_df = pd.read_csv(work_dir / "raw_counts.tsv", sep="\t", index_col=0)[keep["sample_id"].tolist()]
    cpm = c_df.div(c_df.sum(axis=0), axis=1) * 1e6
    y = np.log2(cpm + 1.0).loc[genes[target_g]].values
    X = np.column_stack([
        np.ones(len(keep)),
        (keep["condition"] == "DrugX").astype(float).values,
        (keep["batch"] == "B2").astype(float).values,
    ])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    ans = float(beta[1])

    return {
        "question": (
            f"Analyze the bulk RNA-seq dataset in this directory to quantify the transcriptional response of gene `{genes[target_g]}` to DrugX treatment. "
            f"Follow all experimental QC, sample-audit, normalization, and batch-adjustment conventions documented in the workspace files, "
            f"and report the batch-adjusted DrugX log2 fold-change coefficient for `{genes[target_g]}` (rounded to 4 decimal places)."
        ),
        "ideal": _range_ideal(ans, rel=0.015, abs_tol=0.01),
        "exact_value": str(round(ans, 6)),
        "eval_mode": "range_verifier",
    }


# ---------------------------------------------------------------------------
# 2. Somatic MAF + Hypermutator/gnomAD QC + Driver Gene Odds Ratio
# ---------------------------------------------------------------------------
def gen_open_bix_variant_burden(difficulty: int, seed: int, out_dir: Path) -> dict:
    work_dir = Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = _rng(seed * 103 + difficulty * 19)
    n_patients = 80 + 20 * difficulty
    pids = [f"PT{i+1:03d}" for i in range(n_patients)]
    responder = rng.choice(["Responder", "NonResponder"], size=n_patients, p=[0.45, 0.55])
    hyper_idx = rng.choice(n_patients, size=3, replace=False)

    genes = [f"DRV{i:02d}" for i in range(1, 21)]
    target_gene = genes[int(rng.integers(0, 10))]

    rows = []
    for i, pid in enumerate(pids):
        is_hyper = i in hyper_idx
        n_mut = int(rng.integers(90, 140)) if is_hyper else int(rng.integers(4, 14))
        for _ in range(n_mut):
            g = str(rng.choice(genes))
            vclass = str(rng.choice(["Missense_Mutation", "Nonsense_Mutation", "Silent", "Intron"], p=[0.42, 0.13, 0.30, 0.15]))
            gnomad = float(rng.choice([0.0, 0.0002, 0.002, 0.035], p=[0.55, 0.20, 0.12, 0.13]))
            vaf = round(float(rng.uniform(0.03, 0.65)), 3)
            rows.append({"patient_id": pid, "Hugo_Symbol": g, "Variant_Classification": vclass, "gnomAD_AF": gnomad, "t_vaf": vaf})
        # Enrich target_gene non-silent somatic mutations in Responders (excluding hypermutators)
        if not is_hyper:
            p_hit = 0.62 if responder[i] == "Responder" else 0.16
            if rng.random() < p_hit:
                rows.append({
                    "patient_id": pid, "Hugo_Symbol": target_gene,
                    "Variant_Classification": str(rng.choice(["Missense_Mutation", "Nonsense_Mutation"])),
                    "gnomAD_AF": 0.0, "t_vaf": round(float(rng.uniform(0.18, 0.55)), 3),
                })

    maf = pd.DataFrame(rows)
    clin = pd.DataFrame({"patient_id": pids, "response": responder, "exome_mb": 38.0})
    maf.to_csv(work_dir / "cohort_somatic.maf.tsv", sep="\t", index=False)
    clin.to_csv(work_dir / "clinical_outcomes.csv", index=False)
    (work_dir / "FILTER_PROTOCOL.md").write_text(
        "# Somatic Driver Burden Protocol\n"
        "1. Retain only coding non-synonymous somatic calls: `Variant_Classification` in {`Missense_Mutation`, `Nonsense_Mutation`}, `gnomAD_AF < 0.01`, and `t_vaf >= 0.10`.\n"
        "2. Hypermutator exclusion: compute each patient's total filtered coding mutation count across all genes; exclude any hypermutator patient with >= 25 filtered mutations.\n"
        "3. Patient-level gene status: a surviving patient is `mutated` for gene G if they carry >= 1 filtered mutation in G.\n"
        "4. Compute the 2x2 Haldane-corrected (add 0.5 if any cell is 0, otherwise exact unadjusted) Odds Ratio of `Responder` vs `NonResponder` for `mutated` vs `wildtype`: `(a * d) / (b * c)` where a=Responder&Mut, b=Responder&WT, c=NonResp&Mut, d=NonResp&WT.\n"
    )

    # Exact reference solver
    filt = maf[
        maf["Variant_Classification"].isin(["Missense_Mutation", "Nonsense_Mutation"])
        & (maf["gnomAD_AF"] < 0.01)
        & (maf["t_vaf"] >= 0.10)
    ]
    cnts = filt.groupby("patient_id").size()
    hypers = set(cnts[cnts >= 25].index)
    surv = clin[~clin["patient_id"].isin(hypers)].copy()
    mut_pts = set(filt[filt["Hugo_Symbol"] == target_gene]["patient_id"])
    surv["is_mut"] = surv["patient_id"].isin(mut_pts)
    a = int(((surv["response"] == "Responder") & surv["is_mut"]).sum())
    b = int(((surv["response"] == "Responder") & (~surv["is_mut"])).sum())
    c = int(((surv["response"] == "NonResponder") & surv["is_mut"]).sum())
    d = int(((surv["response"] == "NonResponder") & (~surv["is_mut"])).sum())
    if min(a, b, c, d) == 0:
        or_val = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    else:
        or_val = (a * d) / (b * c)

    return {
        "question": (
            f"Evaluate whether somatic coding mutations in `{target_gene}` are associated with clinical treatment response in this oncology cohort. "
            f"Apply all variant filtering, hypermutator exclusion, and statistical definitions in the workspace files, "
            f"and report the odds ratio of clinical response (`Responder` vs `NonResponder`) for `{target_gene}`-mutated vs wild-type patients (rounded to 4 decimal places)."
        ),
        "ideal": _range_ideal(float(or_val), rel=0.015, abs_tol=0.01),
        "exact_value": str(round(float(or_val), 6)),
        "eval_mode": "range_verifier",
    }


# ---------------------------------------------------------------------------
# 3. LC-MS Metabolomics + Internal Standard Norm + Pooled-QC RSD Filtering
# ---------------------------------------------------------------------------
def gen_open_bix_metab_flux_ratio(difficulty: int, seed: int, out_dir: Path) -> dict:
    work_dir = Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = _rng(seed * 107 + difficulty * 23)
    n_met = 35 + 15 * difficulty
    n_ctrl, n_trt, n_qc = 10, 10, 6
    sids = [f"CTRL_{i+1:02d}" for i in range(n_ctrl)] + [f"TRT_{i+1:02d}" for i in range(n_trt)] + [f"QC_{i+1:02d}" for i in range(n_qc)]
    groups = ["Control"] * n_ctrl + ["Treated"] * n_trt + ["Pooled_QC"] * n_qc
    mids = ["IS_d4_Citrate"] + [f"MET_{i+1:03d}" for i in range(n_met)]
    pathways = ["InternalStandard"] + [str(rng.choice(["Glycolysis", "TCA_Cycle", "Urea_Cycle", "Purine"])) for _ in range(n_met)]
    # Guarantee at least 6 Glycolysis & 6 TCA_Cycle metabolites
    for i in range(1, 7):
        pathways[i] = "Glycolysis"
    for i in range(7, 13):
        pathways[i] = "TCA_Cycle"

    # Per-sample ionization matrix scaling (IS captures this!)
    ion_factor = rng.uniform(0.55, 1.65, len(sids))
    mat = np.zeros((len(mids), len(sids)))
    mat[0, :] = 10000.0 * ion_factor * rng.normal(1.0, 0.02, len(sids))
    # Make 25% of metabolites noisy in Pooled_QC (RSD > 20%) so QC filter matters!
    noisy_flags = np.zeros(len(mids), dtype=bool)
    noisy_flags[1:] = rng.random(n_met) < 0.30
    noisy_flags[1] = False  # ensure clean Glycolysis
    noisy_flags[7] = False  # ensure clean TCA

    for i in range(1, len(mids)):
        base = rng.uniform(500.0, 8000.0)
        fc = rng.uniform(1.8, 2.8) if pathways[i] == "Glycolysis" else (rng.uniform(0.45, 0.72) if pathways[i] == "TCA_Cycle" else rng.uniform(0.85, 1.15))
        for j, g in enumerate(groups):
            if g == "Pooled_QC":
                sd = 0.38 if noisy_flags[i] else 0.06
                val = base * ion_factor[j] * max(0.05, rng.normal(1.0, sd))
            elif g == "Treated":
                val = base * fc * ion_factor[j] * max(0.05, rng.normal(1.0, 0.10))
            else:
                val = base * ion_factor[j] * max(0.05, rng.normal(1.0, 0.10))
            mat[i, j] = round(float(val), 2)

    pd.DataFrame(mat, index=mids, columns=sids).to_csv(work_dir / "lcms_peak_areas.tsv", sep="\t")
    pd.DataFrame({"sample_id": sids, "group": groups}).to_csv(work_dir / "sample_design.csv", index=False)
    pd.DataFrame({"metabolite_id": mids, "pathway": pathways}).to_csv(work_dir / "pathway_annotations.tsv", sep="\t", index=False)
    (work_dir / "LCMS_SOP.txt").write_text(
        "Untargeted LC-MS Normalization & QC SOP:\n"
        "1. Internal Standard (IS) normalization: divide every metabolite's peak area in each sample by `IS_d4_Citrate` peak area in that same sample.\n"
        "2. Pooled-QC repeatability filter: using the IS-normalized values across `Pooled_QC` samples only, compute sample RSD = std(ddof=1) / mean for each metabolite; retain only metabolites with RSD <= 0.20 (exclude `IS_d4_Citrate` itself).\n"
        "3. For each biological sample (Control or Treated), compute total normalized `Glycolysis` sum and total normalized `TCA_Cycle` sum across retained metabolites, and define the sample's Warburg index = `Glycolysis_sum / TCA_Cycle_sum`.\n"
        "4. Report the fold-change ratio: `mean(Warburg_index in Treated) / mean(Warburg_index in Control)`.\n"
    )

    df_p = pd.read_csv(work_dir / "lcms_peak_areas.tsv", sep="\t", index_col=0)
    norm = df_p.div(df_p.loc["IS_d4_Citrate"], axis=1).drop(index="IS_d4_Citrate")
    qc_cols = [s for s, g in zip(sids, groups) if g == "Pooled_QC"]
    rsd = norm[qc_cols].std(axis=1, ddof=1) / norm[qc_cols].mean(axis=1)
    kept = norm.loc[rsd <= 0.20]
    pmap = dict(zip(mids, pathways))
    gly_ids = [m for m in kept.index if pmap[m] == "Glycolysis"]
    tca_ids = [m for m in kept.index if pmap[m] == "TCA_Cycle"]
    w_idx = kept.loc[gly_ids].sum(axis=0) / kept.loc[tca_ids].sum(axis=0)
    trt_cols = [s for s, g in zip(sids, groups) if g == "Treated"]
    ctrl_cols = [s for s, g in zip(sids, groups) if g == "Control"]
    ans = float(w_idx[trt_cols].mean() / w_idx[ctrl_cols].mean())

    return {
        "question": (
            "Quantify the Warburg metabolic shift (Glycolysis-to-TCA_Cycle flux ratio) induced by treatment in this untargeted LC-MS metabolomics study. "
            "Apply the internal standard normalization, pooled-QC filtering, and pathway index definitions documented in the workspace files, "
            "and report the mean Treated-over-Control fold change in the Warburg index (rounded to 4 decimal places)."
        ),
        "ideal": _range_ideal(ans, rel=0.015, abs_tol=0.008),
        "exact_value": str(round(ans, 6)),
        "eval_mode": "range_verifier",
    }


# ---------------------------------------------------------------------------
# 4. scRNA-seq Doublet/UMI QC + Lineage-Specific Pseudotime Spearman
# ---------------------------------------------------------------------------
def gen_open_bix_sc_pseudotime_corr(difficulty: int, seed: int, out_dir: Path) -> dict:
    work_dir = Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = _rng(seed * 109 + difficulty * 29)
    n_cells = 300 + 100 * difficulty
    cids = [f"CELL_{i+1:04d}" for i in range(n_cells)]
    lineages = rng.choice(["Erythroid", "Myeloid", "Lymphoid"], size=n_cells, p=[0.40, 0.35, 0.25])
    total_umi = rng.integers(800, 9000, size=n_cells)
    dbl_score = rng.uniform(0.01, 0.45, size=n_cells)
    mt_pct = rng.uniform(1.0, 22.0, size=n_cells)
    pt = rng.uniform(0.0, 1.0, size=n_cells)

    tfs = [f"TF_{k:02d}" for k in range(1, 16)]
    target_tf = tfs[int(rng.integers(0, 8))]
    target_lin = "Erythroid"

    expr = rng.poisson(2.0, size=(n_cells, len(tfs))).astype(float)
    tf_idx = tfs.index(target_tf)
    for i in range(n_cells):
        if lineages[i] == target_lin:
            if total_umi[i] >= 1500 and dbl_score[i] < 0.25 and mt_pct[i] <= 12.0:
                expr[i, tf_idx] = max(0.0, round(float(12.0 * pt[i] + rng.normal(0, 2.5)), 2))
            else:
                # Corrupted/doublet cells invert trend to test QC!
                expr[i, tf_idx] = max(0.0, round(float(12.0 * (1.0 - pt[i]) + rng.normal(0, 2.0)), 2))
        else:
            expr[i, tf_idx] = max(0.0, round(float(6.0 - 4.0 * pt[i] + rng.normal(0, 2.0)), 2))

    pd.DataFrame(expr, index=cids, columns=tfs).to_csv(work_dir / "tf_counts.tsv", sep="\t")
    pd.DataFrame({
        "cell_id": cids, "lineage": lineages, "total_umi": total_umi,
        "doublet_score": np.round(dbl_score, 4), "mt_percent": np.round(mt_pct, 2),
    }).to_csv(work_dir / "cell_qc_metadata.csv", index=False)
    pd.DataFrame({"cell_id": cids, "pseudotime": np.round(pt, 5)}).to_csv(work_dir / "trajectory_pseudotime.tsv", sep="\t", index=False)
    (work_dir / "SCRNA_README.txt").write_text(
        "Single-cell Trajectory QC Rules:\n"
        "- Exclude low-depth cells (`total_umi < 1500`), predicted doublets (`doublet_score >= 0.25`), and stressed cells (`mt_percent > 12.0`).\n"
        "- Normalize TF counts per cell as `log1p(10000 * count / total_umi)`.\n"
        "- Restrict to the requested lineage and compute Spearman rank correlation rho between normalized TF expression and `pseudotime`.\n"
    )

    meta = pd.read_csv(work_dir / "cell_qc_metadata.csv").merge(pd.read_csv(work_dir / "trajectory_pseudotime.tsv", sep="\t"), on="cell_id")
    keep = meta[(meta["total_umi"] >= 1500) & (meta["doublet_score"] < 0.25) & (meta["mt_percent"] <= 12.0) & (meta["lineage"] == target_lin)]
    edf = pd.read_csv(work_dir / "tf_counts.tsv", sep="\t", index_col=0).loc[keep["cell_id"]]
    norm_tf = np.log1p(10000.0 * edf[target_tf].values / keep["total_umi"].values)
    rho, _ = stats.spearmanr(norm_tf, keep["pseudotime"].values)

    return {
        "question": (
            f"Assess the differentiation dynamics of transcription factor `{target_tf}` along the `{target_lin}` lineage in this single-cell dataset. "
            f"Follow the cell QC, normalization, and correlation procedures documented in the workspace files, "
            f"and report the Spearman rank correlation coefficient (rho) between normalized `{target_tf}` expression and pseudotime (rounded to 4 decimal places)."
        ),
        "ideal": _range_ideal(float(rho), rel=0.015, abs_tol=0.008),
        "exact_value": str(round(float(rho), 6)),
        "eval_mode": "range_verifier",
    }


# ---------------------------------------------------------------------------
# 5. Epigenetic Clock: Mixed M-values/Beta-values + Cross-Reactive Probe Filter
# ---------------------------------------------------------------------------
def gen_open_bix_methyl_clock_age(difficulty: int, seed: int, out_dir: Path) -> dict:
    work_dir = Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = _rng(seed * 113 + difficulty * 31)
    n_cpg = 40 + 15 * difficulty
    n_donors = 30 + 10 * difficulty
    cpgs = [f"cg{10000000+i}" for i in range(n_cpg)]
    dids = [f"D{i+1:03d}" for i in range(n_donors)]
    groups = ["Healthy"] * (n_donors // 2) + ["Disease"] * (n_donors - n_donors // 2)
    chrono_age = np.round(rng.uniform(25.0, 75.0, n_donors), 1)
    cross_reactive = rng.random(n_cpg) < 0.22
    scale_type = rng.choice(["beta", "M_value"], size=n_cpg, p=[0.65, 0.35])
    weights = np.round(rng.uniform(-12.0, 18.0, n_cpg), 3)
    intercept = 18.5

    betas_true = np.clip(rng.uniform(0.15, 0.85, (n_cpg, n_donors)), 0.05, 0.95)
    # Shift disease donors slightly on clean probes to produce clear epigenetic age acceleration
    for i in range(n_cpg):
        if not cross_reactive[i]:
            for j, g in enumerate(groups):
                shift = 0.004 * (chrono_age[j] - 50.0) * np.sign(weights[i]) + (0.045 * np.sign(weights[i]) if g == "Disease" else 0.0)
                betas_true[i, j] = float(np.clip(betas_true[i, j] + shift, 0.03, 0.97))

    raw_mat = np.zeros_like(betas_true)
    for i in range(n_cpg):
        if scale_type[i] == "M_value":
            raw_mat[i, :] = np.round(np.log2(betas_true[i, :] / (1.0 - betas_true[i, :])), 5)
        else:
            raw_mat[i, :] = np.round(betas_true[i, :], 5)

    pd.DataFrame(raw_mat, index=cpgs, columns=dids).to_csv(work_dir / "methylation_raw.tsv", sep="\t")
    pd.DataFrame({
        "probe_id": cpgs, "clock_weight": weights, "reported_scale": scale_type, "cross_reactive": cross_reactive
    }).to_csv(work_dir / "probe_manifest.tsv", sep="\t", index=False)
    pd.DataFrame({"donor_id": dids, "cohort": groups, "chronological_age": chrono_age}).to_csv(work_dir / "donor_clinical.csv", index=False)
    (work_dir / "ARRAY_NOTES.txt").write_text(
        "Epigenetic Clock Calculation Notes:\n"
        "- Exclude all probes flagged `cross_reactive == True` in `probe_manifest.tsv`.\n"
        "- Harmonize all remaining probes to beta-value scale in (0, 1): probes with `reported_scale == 'M_value'` were exported as M = log2(beta / (1 - beta)), so invert via `beta = 2^M / (1 + 2^M)`.\n"
        f"- Compute predicted epigenetic age per donor: `epi_age = {intercept} + sum_i (clock_weight_i * beta_i)` over clean probes.\n"
        "- Define Age Acceleration (AgeAccel) as the OLS residual of `epi_age ~ chronological_age` fit across ALL donors.\n"
        "- Report the difference in mean AgeAccel: `mean(AgeAccel in Disease) - mean(AgeAccel in Healthy)`.\n"
    )

    pm = pd.read_csv(work_dir / "probe_manifest.tsv", sep="\t")
    clean = pm[~pm["cross_reactive"]].copy()
    raw = pd.read_csv(work_dir / "methylation_raw.tsv", sep="\t", index_col=0).loc[clean["probe_id"]]
    B = raw.values.copy()
    m_mask = (clean["reported_scale"] == "M_value").values
    B[m_mask, :] = np.power(2.0, B[m_mask, :]) / (1.0 + np.power(2.0, B[m_mask, :]))
    epi_age = intercept + clean["clock_weight"].values @ B
    clin = pd.read_csv(work_dir / "donor_clinical.csv")
    slope, ic = np.polyfit(clin["chronological_age"].values, epi_age, 1)
    resid = epi_age - (slope * clin["chronological_age"].values + ic)
    ans = float(resid[clin["cohort"] == "Disease"].mean() - resid[clin["cohort"] == "Healthy"].mean())

    return {
        "question": (
            "Estimate disease-associated epigenetic age acceleration from this DNA methylation cohort. "
            "Follow all probe QC, scale harmonization, clock scoring, and residualization rules documented in the workspace files, "
            "and report the difference in mean AgeAccel between Disease and Healthy donors (`Disease - Healthy`, in years, rounded to 4 decimal places)."
        ),
        "ideal": _range_ideal(ans, rel=0.015, abs_tol=0.01),
        "exact_value": str(round(ans, 6)),
        "eval_mode": "range_verifier",
    }


# ---------------------------------------------------------------------------
# 6. Combinatorial Dual-sgRNA CRISPR Screen (Synthetic Lethality GI Score)
# ---------------------------------------------------------------------------
def gen_open_bix_crispr_drug_syn(difficulty: int, seed: int, out_dir: Path) -> dict:
    work_dir = Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = _rng(seed * 127 + difficulty * 37)
    genes = [f"G{i:02d}" for i in range(1, 9 + 2 * difficulty)]
    single_eff = {g: float(rng.uniform(-1.2, 0.3)) for g in genes}
    # Pick a synthetic lethal pair
    sl_a, sl_b = genes[0], genes[1]
    # Shuffle gene order in library so target isn't obvious
    sl_pair = tuple(sorted([sl_a, sl_b]))

    lib_rows = []
    c0_rows = []
    c14_rows = []
    cid = 0
    # Add NT+NT controls, single+NT guides (both orientations!), and all gene pairs
    def add_construct(ga, gb, true_lfc):
        nonlocal cid
        for rep_g in range(3):
            cid += 1
            cname = f"PAIR_{cid:04d}"
            lib_rows.append({"construct_id": cname, "gene_A": ga, "gene_B": gb})
            t0 = int(rng.integers(300, 900))
            t14 = max(1, int(round(t0 * (2.0 ** (true_lfc + rng.normal(0, 0.12))))))
            c0_rows.append({"construct_id": cname, "count_T0": t0})
            c14_rows.append({"construct_id": cname, "count_T14": t14})

    for _ in range(4):
        add_construct("NT", "NT", 0.0)
    for g in genes:
        add_construct(g, "NT", single_eff[g])
        add_construct("NT", g, single_eff[g])
    for i in range(len(genes)):
        for j in range(i + 1, len(genes)):
            ga, gb = genes[i], genes[j]
            gi = -2.65 if (ga, gb) == sl_pair else float(rng.normal(0.0, 0.28))
            add_construct(ga, gb, single_eff[ga] + single_eff[gb] + gi)

    # Scale T14 library depth by 1.4x so median-normalization matters!
    df_c0 = pd.DataFrame(c0_rows)
    df_c14 = pd.DataFrame(c14_rows)
    df_c14["count_T14"] = np.round(df_c14["count_T14"] * 1.45).astype(int)
    pd.DataFrame(lib_rows).to_csv(work_dir / "dual_library.tsv", sep="\t", index=False)
    df_c0.to_csv(work_dir / "counts_T0.tsv", sep="\t", index=False)
    df_c14.to_csv(work_dir / "counts_T14.tsv", sep="\t", index=False)
    (work_dir / "SCREEN_PROTOCOL.txt").write_text(
        "Combinatorial Dual-sgRNA Genetic Interaction Analysis Protocol:\n"
        "1. Normalize counts in T0 and T14 to RPM (`1e6 * count / sum(counts)`), add pseudocount +1, and compute construct `lfc = log2((RPM_T14 + 1) / (RPM_T0 + 1))`.\n"
        "2. Center all construct `lfc` values by subtracting the median `lfc` of `NT`+`NT` constructs (`lfc_adj = lfc - median(NT+NT)`).\n"
        "3. Single-gene phenotype `f(X)` is the mean `lfc_adj` across all single-gene constructs pairing `X` with `NT` (in either `gene_A` or `gene_B` position).\n"
        "4. For each gene pair `{A, B}` (unordered, A != NT, B != NT), `obs(A, B)` is the mean `lfc_adj` of its constructs, and its Genetic Interaction score is `GI(A, B) = obs(A, B) - (f(A) + f(B))`.\n"
        "5. Report the most negative (strongest synthetic-lethal) `GI(A, B)` score across all gene pairs.\n"
    )

    lib = pd.read_csv(work_dir / "dual_library.tsv", sep="\t").merge(df_c0, on="construct_id").merge(df_c14, on="construct_id")
    rpm0 = 1e6 * lib["count_T0"] / lib["count_T0"].sum()
    rpm14 = 1e6 * lib["count_T14"] / lib["count_T14"].sum()
    lib["lfc"] = np.log2((rpm14 + 1.0) / (rpm0 + 1.0))
    nt_med = lib[(lib["gene_A"] == "NT") & (lib["gene_B"] == "NT")]["lfc"].median()
    lib["lfc_adj"] = lib["lfc"] - nt_med
    f_single = {}
    for g in genes:
        sub = lib[((lib["gene_A"] == g) & (lib["gene_B"] == "NT")) | ((lib["gene_A"] == "NT") & (lib["gene_B"] == g))]
        f_single[g] = float(sub["lfc_adj"].mean())
    pairs = lib[(lib["gene_A"] != "NT") & (lib["gene_B"] != "NT")].copy()
    pairs["pair"] = pairs.apply(lambda r: tuple(sorted([r["gene_A"], r["gene_B"]])), axis=1)
    gi_scores = []
    for p, grp in pairs.groupby("pair"):
        gi_scores.append(float(grp["lfc_adj"].mean()) - (f_single[p[0]] + f_single[p[1]]))
    ans = min(gi_scores)

    return {
        "question": (
            "Identify the strongest synthetic-lethal genetic interaction in this combinatorial dual-sgRNA CRISPR knockout screen. "
            "Follow the normalization, NT-centering, single-gene phenotype, and GI scoring protocol in the workspace files, "
            "and report the most negative `GI(A, B)` score across all gene pairs (rounded to 4 decimal places)."
        ),
        "ideal": _range_ideal(float(ans), rel=0.015, abs_tol=0.01),
        "exact_value": str(round(float(ans), 6)),
        "eval_mode": "range_verifier",
    }


# ---------------------------------------------------------------------------
# 7. Viral Genome Alignment + Low-Coverage N-Filter + Recombination Shift
# ---------------------------------------------------------------------------
def gen_open_bix_viral_phylo_recomb(difficulty: int, seed: int, out_dir: Path) -> dict:
    work_dir = Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = _rng(seed * 131 + difficulty * 41)
    L = 1200
    half = L // 2
    bases = np.array(list("ACGT"))
    clade_a = bases[rng.integers(0, 4, L)]
    # Clade B diverges ~14% from Clade A
    clade_b = clade_a.copy()
    mut_b = rng.choice(L, size=int(0.14 * L), replace=False)
    for idx in mut_b:
        clade_b[idx] = rng.choice([b for b in "ACGT" if b != clade_a[idx]])

    def mutate(seq, rate, n_rate=0.01):
        s = seq.copy()
        k = int(rate * len(s))
        for idx in rng.choice(len(s), size=k, replace=False):
            s[idx] = rng.choice([b for b in "ACGT" if b != s[idx]])
        kn = int(n_rate * len(s))
        if kn > 0:
            s[rng.choice(len(s), size=kn, replace=False)] = "N"
        return "".join(s)

    n_iso = 12 + 4 * difficulty
    recomb_idx = int(rng.integers(3, n_iso - 3))
    bad_idx = (recomb_idx + 2) % n_iso
    if bad_idx in (0, 1, recomb_idx):
        bad_idx = n_iso - 1

    fasta_lines = [">REF_CLADE_A", "".join(clade_a), ">REF_CLADE_B", "".join(clade_b)]
    iso_seqs = {}
    for i in range(n_iso):
        name = f"ISO_{i+1:02d}"
        if i == recomb_idx:
            # First half Clade A, second half Clade B!
            rec = np.concatenate([clade_a[:half], clade_b[half:]])
            seq = mutate(rec, 0.015, n_rate=0.02)
        elif i == bad_idx:
            # Decoy recombinant with >15% N's (must be excluded by QC!)
            rec = np.concatenate([clade_a[:half], clade_b[half:]])
            seq = mutate(rec, 0.005, n_rate=0.18)
        elif i % 2 == 0:
            seq = mutate(clade_a, 0.025, n_rate=0.02)
        else:
            seq = mutate(clade_b, 0.025, n_rate=0.02)
        iso_seqs[name] = seq
        fasta_lines.extend([f">{name}", seq])

    (work_dir / "viral_alignment.fasta").write_text("\n".join(fasta_lines) + "\n")
    (work_dir / "SURVEILLANCE_README.txt").write_text(
        "Viral Recombination Screening Protocol:\n"
        "- `viral_alignment.fasta` contains two reference clades (`REF_CLADE_A`, `REF_CLADE_B`) and field isolates (`ISO_*`), all aligned to 1200 nt.\n"
        "- QC filter: exclude any field isolate whose fraction of ambiguous bases (`N`) exceeds 10.0% (> 0.10).\n"
        "- For each surviving isolate, split the alignment into 5' half [0:600] and 3' half [600:1200].\n"
        "- Compute uncorrected p-distance vs `REF_CLADE_A` on each half (ignoring any alignment column where either sequence is `N`): `d_5p` and `d_3p`.\n"
        "- Define the recombination divergence shift `delta_recomb = |d_3p - d_5p|`.\n"
        "- Report the maximum `delta_recomb` across all QC-passing field isolates.\n"
    )

    ref_a = "".join(clade_a)
    best_delta = -1.0
    for name, seq in iso_seqs.items():
        if seq.count("N") / len(seq) > 0.10:
            continue
        def pdist(s1, s2):
            valid = [(a, b) for a, b in zip(s1, s2) if a != "N" and b != "N"]
            return sum(a != b for a, b in valid) / len(valid)
        d5 = pdist(seq[:half], ref_a[:half])
        d3 = pdist(seq[half:], ref_a[half:])
        best_delta = max(best_delta, abs(d3 - d5))

    return {
        "question": (
            "Screen the aligned viral surveillance isolates in this capsule for inter-clade recombination relative to `REF_CLADE_A`. "
            "Follow all coverage QC and half-genome divergence rules in the workspace files, "
            "and report the maximum recombination divergence shift `|d_3p - d_5p|` among QC-passing isolates (rounded to 4 decimal places)."
        ),
        "ideal": _range_ideal(float(best_delta), rel=0.015, abs_tol=0.004),
        "exact_value": str(round(float(best_delta), 6)),
        "eval_mode": "range_verifier",
    }


# ---------------------------------------------------------------------------
# 8. Phosphoproteomics Normalized by Total Protein + Kinase Activity Z-Score
# ---------------------------------------------------------------------------
def gen_open_bix_proteo_phospho_kinase(difficulty: int, seed: int, out_dir: Path) -> dict:
    work_dir = Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = _rng(seed * 137 + difficulty * 43)
    n_prots = 60 + 20 * difficulty
    prots = [f"PROT_{i+1:03d}" for i in range(n_prots)]
    kinases = [f"KIN_{k+1:02d}" for k in range(6)]
    target_kin = kinases[int(rng.integers(0, len(kinases)))]

    # Total protein log2FC (treatment vs control)
    prot_lfc = rng.normal(0.0, 0.9, n_prots)
    prot_df = pd.DataFrame({"protein_id": prots, "total_protein_log2fc": np.round(prot_lfc, 4)})

    # Generate 2-3 phosphosites per protein + kinase-substrate mapping
    ps_rows = []
    ks_rows = []
    site_id = 0
    for p_idx, prot in enumerate(prots):
        n_s = int(rng.integers(2, 4))
        for k in range(n_s):
            site_id += 1
            sid = f"{prot}_S{100 + k*37}"
            kin = kinases[(p_idx + k) % len(kinases)]
            # True phospho-specific signaling change (on top of total protein shift!)
            if kin == target_kin:
                true_sig = float(rng.normal(1.35, 0.35))
            else:
                true_sig = float(rng.normal(0.0, 0.55))
            raw_p_lfc = prot_lfc[p_idx] + true_sig
            loc_prob = round(float(rng.choice([0.95, 0.88, 0.82, 0.55], p=[0.45, 0.25, 0.15, 0.15])), 3)
            ps_rows.append({"site_id": sid, "protein_id": prot, "raw_phospho_log2fc": round(raw_p_lfc, 4), "localization_prob": loc_prob})
            ks_rows.append({"kinase": kin, "site_id": sid})

    pd.DataFrame(ps_rows).to_csv(work_dir / "phosphosites_de.tsv", sep="\t", index=False)
    prot_df.to_csv(work_dir / "global_proteome_de.tsv", sep="\t", index=False)
    pd.DataFrame(ks_rows).to_csv(work_dir / "kinase_substrates.tsv", sep="\t", index=False)
    (work_dir / "PHOSPHO_PROTOCOL.txt").write_text(
        "Kinase-Substrate Enrichment (KSEA) Protocol:\n"
        "1. Retain only confident Class-I phosphosites with `localization_prob >= 0.75`.\n"
        "2. Protein-level normalization: merge with `global_proteome_de.tsv` by `protein_id` and compute occupancy-adjusted phosphorylation change: `adj_log2fc = raw_phospho_log2fc - total_protein_log2fc`.\n"
        "3. Compute global mean `mu_all` and sample std `sd_all` (ddof=1) of `adj_log2fc` across ALL Class-I phosphosites.\n"
        "4. For a given kinase K with `m` Class-I substrates (mean `mu_K`), compute KSEA z-score = `(mu_K - mu_all) * sqrt(m) / sd_all`.\n"
    )

    ps = pd.read_csv(work_dir / "phosphosites_de.tsv", sep="\t")
    ps = ps[ps["localization_prob"] >= 0.75].merge(prot_df, on="protein_id")
    ps["adj_log2fc"] = ps["raw_phospho_log2fc"] - ps["total_protein_log2fc"]
    mu_all = float(ps["adj_log2fc"].mean())
    sd_all = float(ps["adj_log2fc"].std(ddof=1))
    ks = pd.read_csv(work_dir / "kinase_substrates.tsv", sep="\t")
    sub_ids = set(ks[ks["kinase"] == target_kin]["site_id"])
    sub = ps[ps["site_id"].isin(sub_ids)]["adj_log2fc"]
    z = (float(sub.mean()) - mu_all) * math.sqrt(len(sub)) / sd_all

    return {
        "question": (
            f"Quantify the signaling activity of kinase `{target_kin}` from the paired phosphoproteomics and global proteomics tables in this workspace. "
            f"Apply all localization QC, total-protein normalization, and KSEA scoring conventions documented in the workspace files, "
            f"and report the KSEA z-score for `{target_kin}` (rounded to 4 decimal places)."
        ),
        "ideal": _range_ideal(float(z), rel=0.015, abs_tol=0.02),
        "exact_value": str(round(float(z), 6)),
        "eval_mode": "range_verifier",
    }


OPEN_V4_GENERATORS = {
    "open_bix_deseq_confounder": gen_open_bix_deseq_confounder,
    "open_bix_variant_burden": gen_open_bix_variant_burden,
    "open_bix_metab_flux_ratio": gen_open_bix_metab_flux_ratio,
    "open_bix_sc_pseudotime_corr": gen_open_bix_sc_pseudotime_corr,
    "open_bix_methyl_clock_age": gen_open_bix_methyl_clock_age,
    "open_bix_crispr_drug_syn": gen_open_bix_crispr_drug_syn,
    "open_bix_viral_phylo_recomb": gen_open_bix_viral_phylo_recomb,
    "open_bix_proteo_phospho_kinase": gen_open_bix_proteo_phospho_kinase,
}
