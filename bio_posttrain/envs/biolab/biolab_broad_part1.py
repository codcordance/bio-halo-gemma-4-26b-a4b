"""
BioLab-Broad-RL Generator — Part 1 (6 broad multi-subtask bioinformatics domains):
  1. scrna_pseudobulk_markers   (scRNA-seq QC, pseudobulk DE, cluster markers, cell-type shifts)
  2. popgen_gwas_fst            (Population genetics: HWE/MAF GWAS w/ PC1, Hudson Fst, LD r^2)
  3. proteomics_tmt_imputation  (Mass-spec TMT/LFQ: contaminant filter, median norm, Welch DE, batch QC)
  4. crispr_screen_mageck       (Pooled CRISPR KO: RPM/median norm, essentiality, synthetic lethality)
  5. dose_response_synergy      (Pharmacogenomics: 4PL IC50 fitting, Bliss synergy, biomarker ΔIC50)
  6. microbiome_16s_diversity   (16S rRNA: Shannon alpha diversity, Bray-Curtis beta, CLR/F:B ratio)

Each family has 3 distinct analytical sub-tasks (chosen deterministically from seed) and
3 difficulty levels (d=1, 2, 3), with varied realistic data quirks and exact ground-truth verifiers.
100% synthetic & contamination-free.
"""

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        adj[i] = val
        prev = val
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def _range_ideal(val: float, rel_tol: float = 0.015, abs_tol: float = 0.005) -> str:
    tol = max(abs(val) * rel_tol, abs_tol)
    return str((round(val - tol, 6), round(val + tol, 6)))


# ==============================================================================
# 1. scRNA-seq QC, Pseudobulk DE, Markers, Cell-Type Proportions
# ==============================================================================
def gen_scrna_pseudobulk_markers(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: pseudobulk DE count/top gene, 1: cluster marker specificity, 2: cell-type composition OR

    cell_types = ["T_cell", "B_cell", "Monocyte", "NK_cell", "Epithelial"]
    n_donors_per_grp = {1: 4, 2: 5, 3: 6}[difficulty]
    n_genes = {1: 40, 2: 65, 3: 90}[difficulty]
    cells_per_donor = {1: 50, 2: 75, 3: 100}[difficulty]

    genes = [f"GENE{i:03d}" for i in range(1, n_genes + 1)]
    donors = [f"D_CTRL_{i}" for i in range(1, n_donors_per_grp + 1)] + [
        f"D_CASE_{i}" for i in range(1, n_donors_per_grp + 1)
    ]

    target_ct = str(rng.choice(cell_types[:4]))
    rows_meta = []
    counts_list = []
    cid = 0

    # Define true DE genes in target_ct and marker genes per cell type
    base_means = rng.uniform(1.5, 12.0, size=n_genes)
    marker_idx = {ct: i * 3 for i, ct in enumerate(cell_types)}
    de_gene_idxs = list(rng.choice(range(18, n_genes), size=6 + difficulty * 2, replace=False))
    de_fcs = {gi: float(rng.choice([-1.0, 1.0]) * rng.uniform(1.4, 2.6)) for gi in de_gene_idxs}

    mt_thresh = {1: 20.0, 2: 15.0, 3: 12.0}[difficulty]
    min_genes_thresh = {1: 10, 2: 15, 3: 20}[difficulty]

    for donor in donors:
        cond = "case" if "CASE" in donor else "control"
        # Composition shift for subtask 2
        if cond == "case":
            probs = [0.35 if ct == target_ct else 0.65 / (len(cell_types) - 1) for ct in cell_types]
        else:
            probs = [0.16 if ct == target_ct else 0.84 / (len(cell_types) - 1) for ct in cell_types]

        for _ in range(cells_per_donor):
            cid += 1
            ct = str(rng.choice(cell_types, p=probs))
            # Inject bad QC cells (high pct_mt or doublet)
            is_high_mt = rng.random() < (0.12 + 0.05 * difficulty)
            pct_mt = float(rng.uniform(mt_thresh + 2, 42.0) if is_high_mt else rng.uniform(1.0, mt_thresh - 1.5))
            is_doublet = (difficulty >= 2) and (rng.random() < 0.08)

            mu = base_means.copy()
            # Cell-type marker boost
            m0 = marker_idx[ct]
            mu[m0 : m0 + 3] *= np.array([5.5, 3.8, 2.8])
            if ct == target_ct and cond == "case":
                for gi, lfc in de_fcs.items():
                    mu[gi] *= 2.0 ** lfc
            # Add donor batch noise in d>=2
            if difficulty >= 2:
                donor_shift = rng.normal(1.0, 0.12)
                mu = np.clip(mu * donor_shift, 0.1, None)

            cnt = rng.poisson(mu)
            if is_high_mt and rng.random() < 0.5:
                cnt = (cnt * 0.25).astype(int)
            n_det = int((cnt > 0).sum())
            rows_meta.append({
                "cell_id": f"CELL_{cid:05d}",
                "donor_id": donor,
                "condition": cond,
                "cell_type": ct,
                "pct_mt": round(pct_mt, 2),
                "n_genes_detected": n_det,
                "is_doublet": str(is_doublet),
            })
            counts_list.append(cnt)

    meta_df = pd.DataFrame(rows_meta)
    cnt_df = pd.DataFrame(counts_list, columns=genes)
    cnt_df.insert(0, "cell_id", meta_df["cell_id"])
    # Save files (shuffled metadata order in d>=2 so agent MUST join on cell_id!)
    if difficulty >= 2:
        meta_df = meta_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    meta_df.to_csv(out_dir / "cell_metadata.tsv", sep="\t", index=False)
    cnt_df.to_csv(out_dir / "scrna_counts.csv", index=False)

    # Exact reference computation
    m_clean = meta_df[(meta_df["pct_mt"] < mt_thresh) & (meta_df["n_genes_detected"] >= min_genes_thresh)]
    if difficulty >= 2:
        m_clean = m_clean[m_clean["is_doublet"] == "False"]
    merged = m_clean.merge(cnt_df, on="cell_id", how="inner")

    if subtask == 0:
        # Pseudobulk log2(CPM + 1) Welch t-test + BH FDR in target_ct
        sub = merged[merged["cell_type"] == target_ct]
        pb = sub.groupby(["donor_id", "condition"])[genes].sum().reset_index()
        lib = pb[genes].sum(axis=1).values[:, None]
        log_cpm = np.log2((pb[genes].values / np.maximum(lib, 1.0)) * 1e6 + 1.0)
        case_mask = (pb["condition"] == "case").values
        ctrl_mask = (pb["condition"] == "control").values
        pvals, lfcs = [], []
        for j in range(len(genes)):
            a = log_cpm[case_mask, j]
            b = log_cpm[ctrl_mask, j]
            lfcs.append(float(a.mean() - b.mean()))
            _, pv = stats.ttest_ind(a, b, equal_var=False)
            pvals.append(1.0 if np.isnan(pv) else float(pv))
        fdrs = _bh_fdr(np.array(pvals))
        sig_mask = (fdrs < 0.05) & (np.abs(lfcs) >= 0.8)
        n_sig = int(sig_mask.sum())
        if difficulty == 3 and n_sig > 0:
            # Ask for exact log2FC of the most significant gene (lowest BH-FDR, tie-break highest |log2FC|)
            best_j = int(min(range(len(genes)), key=lambda j: (fdrs[j], -abs(lfcs[j]))))
            ans_val = lfcs[best_j]
            dbl_note = " and `is_doublet == False`" if difficulty >= 2 else ""
            q = (
                f"You have single-cell RNA-seq counts in `scrna_counts.csv` and cell annotations in `cell_metadata.tsv`. "
                f"Filter cells to retain only `pct_mt < {mt_thresh}`, `n_genes_detected >= {min_genes_thresh}`{dbl_note}. "
                f"Subset to cell type `{target_ct}` and aggregate raw counts by `donor_id` (pseudobulk sum). "
                f"Compute donor-level `log2(CPM + 1)` across the genes in the table (CPM = counts / donor_total_counts * 1e6). "
                f"Run a two-sided Welch's t-test (`equal_var=False`) comparing `case` vs `control` donors for every gene with Benjamini-Hochberg FDR correction. "
                f"What is the mean difference `mean(case) - mean(control)` in `log2(CPM + 1)` of the single most statistically significant gene (smallest BH-adjusted p-value)? "
                f"Report a single floating-point number rounded to 3 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(ans_val, 0.02, 0.02), "exact_value": round(ans_val, 4), "eval_mode": "range_verifier"}
        else:
            dbl_note = " and `is_doublet == False`" if difficulty >= 2 else ""
            q = (
                f"You are given single-cell RNA-seq counts (`scrna_counts.csv`) and metadata (`cell_metadata.tsv`). "
                f"Keep only QC-passing cells with `pct_mt < {mt_thresh}`, `n_genes_detected >= {min_genes_thresh}`{dbl_note}. "
                f"For cell type `{target_ct}`, sum raw gene counts per `donor_id` to form pseudobulk profiles, normalize each donor to `log2(CPM + 1)` "
                f"(using total summed counts across the genes in `scrna_counts.csv` as library size), and run two-sided Welch's t-tests (`case` vs `control`) with Benjamini-Hochberg FDR correction. "
                f"How many genes have BH-adjusted p-value `< 0.05` AND `|mean(case) - mean(control)| >= 0.8`? Submit only the integer count."
            )
            return {"question": q, "ideal": str(n_sig), "exact_value": n_sig, "eval_mode": "str_verifier"}

    elif subtask == 1:
        # Top marker gene for target_ct across all QC-passing cells (log2 fold-change of mean log1p(CP10k) in target_ct vs rest)
        mat = merged[genes].values.astype(float)
        lib = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        norm = np.log2((mat / lib) * 1e4 + 1.0)
        in_ct = (merged["cell_type"] == target_ct).values
        diffs = norm[in_ct].mean(axis=0) - norm[~in_ct].mean(axis=0)
        best_j = int(np.argmax(diffs))
        top_gene = genes[best_j]
        top_diff = float(diffs[best_j])
        dbl_note = " and `is_doublet == False`" if difficulty >= 2 else ""
        if difficulty <= 2:
            q = (
                f"Analyze `scrna_counts.csv` and `cell_metadata.tsv`. Filter cells to keep `pct_mt < {mt_thresh}`, "
                f"`n_genes_detected >= {min_genes_thresh}`{dbl_note}. Normalize each cell's counts to `log2(count / cell_total_counts * 10000 + 1)`. "
                f"Identify the marker gene for `{target_ct}` with the highest positive difference in mean normalized expression (`mean_in_{target_ct} - mean_in_other_cells`). "
                f"Submit only the gene name (e.g., `GENE001`)."
            )
            return {"question": q, "ideal": top_gene, "exact_value": top_gene, "eval_mode": "str_verifier"}
        else:
            q = (
                f"Analyze `scrna_counts.csv` and `cell_metadata.tsv`. Keep cells with `pct_mt < {mt_thresh}`, "
                f"`n_genes_detected >= {min_genes_thresh}`{dbl_note}. Normalize each cell to `log2(count / cell_total_counts * 10000 + 1)`. "
                f"Find the top marker gene for `{target_ct}` maximizing `mean(in_{target_ct}) - mean(other_cells)`. "
                f"What is that maximum mean expression difference (rounded to 3 decimal places)?"
            )
            return {"question": q, "ideal": _range_ideal(top_diff, 0.015, 0.01), "exact_value": round(top_diff, 4), "eval_mode": "range_verifier"}

    else:
        # Subtask 2: Cell-type composition shift odds ratio (Fisher exact test / donor-averaged proportion ratio)
        a = int(((merged["condition"] == "case") & (merged["cell_type"] == target_ct)).sum())
        b = int(((merged["condition"] == "case") & (merged["cell_type"] != target_ct)).sum())
        c = int(((merged["condition"] == "control") & (merged["cell_type"] == target_ct)).sum())
        d = int(((merged["condition"] == "control") & (merged["cell_type"] != target_ct)).sum())
        odds_ratio = (a * d) / max(1.0, b * c)
        dbl_note = " and `is_doublet == False`" if difficulty >= 2 else ""
        q = (
            f"Using `cell_metadata.tsv` (joining with `scrna_counts.csv` if needed to confirm valid cell IDs), filter cells to `pct_mt < {mt_thresh}`, "
            f"`n_genes_detected >= {min_genes_thresh}`{dbl_note}. "
            f"Construct the 2x2 contingency table of `cell_type == '{target_ct}'` vs other cell types across `condition == 'case'` vs `'control'` "
            f"and compute the odds ratio `(case_target * control_other) / (case_other * control_target)`. "
            f"Report the odds ratio as a decimal rounded to 3 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(odds_ratio, 0.015, 0.01), "exact_value": round(odds_ratio, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# 2. Population Genetics: HWE/MAF GWAS w/ PC1, Hudson Fst, LD r^2
# ==============================================================================
def gen_popgen_gwas_fst(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: QC + covariate-adjusted GWAS top SNP / beta, 1: Hudson Fst, 2: LD r^2

    n_samples = {1: 160, 2: 240, 3: 320}[difficulty]
    n_snps = {1: 35, 2: 60, 3: 85}[difficulty]
    samples = [f"IND_{i:04d}" for i in range(1, n_samples + 1)]
    snps = [f"rs{100000 + i}" for i in range(n_snps)]
    pops = np.array(["POP_A"] * (n_samples // 2) + ["POP_B"] * (n_samples - n_samples // 2))
    rng.shuffle(pops)

    # Generate genotypes 0/1/2 with population structure
    G = np.zeros((n_samples, n_snps), dtype=float)
    for j in range(n_snps):
        p_base = rng.uniform(0.08, 0.55)
        drift = rng.normal(0, 0.12 if j % 4 == 0 else 0.04)
        p_a = float(np.clip(p_base + drift, 0.02, 0.95))
        p_b = float(np.clip(p_base - drift, 0.02, 0.95))
        for i in range(n_samples):
            p = p_a if pops[i] == "POP_A" else p_b
            G[i, j] = rng.binomial(2, p)

    # Inject low-MAF SNPs and HWE-violating SNPs (excess heterozygotes)
    bad_hwe_idx = [1, 4]
    for j in bad_hwe_idx:
        G[:, j] = rng.choice([0, 1, 2], size=n_samples, p=[0.05, 0.90, 0.05])
    low_maf_idx = [2, 5]
    for j in low_maf_idx:
        G[:, j] = 0
        G[:3, j] = 1

    # Missing genotypes (-1 / NA) in d>=2
    if difficulty >= 2:
        miss_mask = rng.random(G.shape) < 0.03
        G_save = G.astype(object)
        G_save[miss_mask] = "NA"
    else:
        G_save = G.astype(int)

    # Continuous phenotype driven by a causal SNP + strong population stratification (PC1 proxy)
    causal_j = int(rng.integers(10, n_snps - 5))
    pc1 = np.where(pops == "POP_A", -1.0, 1.0) + rng.normal(0, 0.35, size=n_samples)
    true_beta = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.6))
    # Also make one confounded SNP strongly correlated with POP_A/POP_B so unadjusted GWAS gets fooled!
    conf_j = 6
    G[:, conf_j] = np.where(pops == "POP_A", rng.binomial(2, 0.12, n_samples), rng.binomial(2, 0.85, n_samples))
    if difficulty >= 2:
        G_save[:, conf_j] = G[:, conf_j].astype(int)
    else:
        G_save[:, conf_j] = G[:, conf_j].astype(int)

    pheno = 10.0 + true_beta * G[:, causal_j] + (2.4 if difficulty >= 2 else 1.2) * pc1 + rng.normal(0, 1.3, size=n_samples)

    # For subtask 2 (LD r^2): make snps[15..20] correlated with lead SNP snps[12]
    lead_j = 12
    for offset, corr_p in [(1, 0.92), (2, 0.78), (3, 0.60)]:
        flip = rng.random(n_samples) > corr_p
        G[:, lead_j + offset] = np.where(flip, rng.binomial(2, 0.35, n_samples), G[:, lead_j])
        G_save[:, lead_j + offset] = G[:, lead_j + offset].astype(int)

    geno_df = pd.DataFrame(G_save, columns=snps)
    geno_df.insert(0, "sample_id", samples)
    pheno_df = pd.DataFrame({
        "sample_id": samples,
        "population": pops,
        "PC1": np.round(pc1, 4),
        "age": rng.integers(25, 75, size=n_samples),
        "trait_y": np.round(pheno, 4),
    })
    geno_df.to_csv(out_dir / "genotypes.tsv", sep="\t", index=False)
    pheno_df.to_csv(out_dir / "phenotypes.csv", index=False)

    # Parse back cleanly for exact reference
    G_num = geno_df[snps].replace("NA", np.nan).astype(float).values

    if subtask == 0:
        # Filter SNPs: MAF >= 0.05 and HWE chi2 p >= 1e-4; fit OLS trait_y ~ dosage + PC1 (dropping NA per SNP)
        import statsmodels.api as sm
        best_p, best_snp, best_beta = 1.0, "", 0.0
        for j, snp in enumerate(snps):
            g = G_num[:, j]
            ok = ~np.isnan(g)
            gv = g[ok]
            n = len(gv)
            p_af = gv.sum() / (2.0 * n)
            maf = min(p_af, 1.0 - p_af)
            if maf < 0.05:
                continue
            # HWE chi-square (1 df)
            n0 = np.sum(gv == 0)
            n1 = np.sum(gv == 1)
            n2 = np.sum(gv == 2)
            e0, e1, e2 = n * (1 - p_af) ** 2, n * 2 * p_af * (1 - p_af), n * p_af ** 2
            chi2 = ((n0 - e0) ** 2 / max(e0, 1e-9)) + ((n1 - e1) ** 2 / max(e1, 1e-9)) + ((n2 - e2) ** 2 / max(e2, 1e-9))
            hwe_p = float(1.0 - stats.chi2.cdf(chi2, df=1))
            if hwe_p < 1e-4:
                continue
            X = sm.add_constant(np.column_stack([gv, pheno_df["PC1"].values[ok]]))
            fit = sm.OLS(pheno_df["trait_y"].values[ok], X).fit()
            pv = float(fit.pvalues[1])
            if pv < best_p:
                best_p = pv
                best_snp = snp
                best_beta = float(fit.params[1])

        if difficulty <= 2:
            q = (
                f"Perform a quality-controlled GWAS using `genotypes.tsv` (dosages 0/1/2, with possible `NA`) and `phenotypes.csv`. "
                f"First exclude SNPs with minor allele frequency `MAF < 0.05` OR Hardy-Weinberg equilibrium chi-square test `p < 1e-4` (1 df, computed on non-missing genotypes). "
                f"For each remaining SNP, fit an OLS linear regression `trait_y ~ genotype_dosage + PC1` (dropping missing genotypes for that SNP) to control for population stratification. "
                f"Which SNP rsID has the smallest p-value for the `genotype_dosage` term? Submit only the rsID."
            )
            return {"question": q, "ideal": best_snp, "exact_value": best_snp, "eval_mode": "str_verifier"}
        else:
            q = (
                f"Perform a QC'd GWAS on `genotypes.tsv` and `phenotypes.csv`. Exclude SNPs with `MAF < 0.05` or HWE chi-square `p < 1e-4` (1 df). "
                f"For every surviving SNP, fit OLS `trait_y ~ genotype_dosage + PC1` (complete-case per SNP) and identify the top associated SNP (smallest p-value for `genotype_dosage`). "
                f"What is the estimated regression slope (`beta`) of `genotype_dosage` for that top SNP? Round to 3 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(best_beta, 0.02, 0.015), "exact_value": round(best_beta, 4), "eval_mode": "range_verifier"}

    elif subtask == 1:
        # Mean Hudson Fst between POP_A and POP_B across all SNPs with overall MAF >= 0.05
        # Hudson estimator (Bhatia 2013): num = (p1 - p2)^2 - p1(1-p1)/(n1-1) - p2(1-p2)/(n2-1); den = p1(1-p2) + p2(1-p1)
        # Ratio of averages: sum(num) / sum(den)
        idx_a = (pheno_df["population"] == "POP_A").values
        idx_b = (pheno_df["population"] == "POP_B").values
        nums, dens = [], []
        for j in range(n_snps):
            g = G_num[:, j]
            ga = g[idx_a & ~np.isnan(g)]
            gb = g[idx_b & ~np.isnan(g)]
            gall = g[~np.isnan(g)]
            p_all = gall.sum() / (2.0 * len(gall))
            if min(p_all, 1.0 - p_all) < 0.05:
                continue
            p1 = ga.sum() / (2.0 * len(ga))
            p2 = gb.sum() / (2.0 * len(gb))
            n1 = 2 * len(ga)  # allele sample size
            n2 = 2 * len(gb)
            num = (p1 - p2) ** 2 - (p1 * (1 - p1)) / (n1 - 1) - (p2 * (1 - p2)) / (n2 - 1)
            den = p1 * (1 - p2) + p2 * (1 - p1)
            if den > 0:
                nums.append(num)
                dens.append(den)
        fst = float(np.sum(nums) / np.sum(dens))
        q = (
            f"Using `genotypes.tsv` and `phenotypes.csv`, compute the genome-wide Hudson Fst (ratio-of-averages estimator, Bhatia et al. 2013) "
            f"between `POP_A` and `POP_B` across all SNPs with overall minor allele frequency `MAF >= 0.05` (ignoring `NA` genotypes per SNP). "
            f"Use allele counts `n1 = 2 * N_popA_nonmissing`, `n2 = 2 * N_popB_nonmissing`, numerator `N_j = (p1 - p2)^2 - p1*(1-p1)/(n1-1) - p2*(1-p2)/(n2-1)`, "
            f"denominator `D_j = p1*(1-p2) + p2*(1-p1)`, and return `sum(N_j) / sum(D_j)` rounded to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(fst, 0.02, 0.004), "exact_value": round(fst, 5), "eval_mode": "range_verifier"}

    else:
        # Subtask 2: Count proxy SNPs in LD (squared Pearson correlation r^2 >= 0.30) with lead SNP (excluding itself)
        lead_snp = snps[lead_j]
        g_lead = G_num[:, lead_j]
        r2_vals = {}
        for j, snp in enumerate(snps):
            if j == lead_j:
                continue
            g2 = G_num[:, j]
            ok = (~np.isnan(g_lead)) & (~np.isnan(g2))
            if np.std(g_lead[ok]) == 0 or np.std(g2[ok]) == 0:
                continue
            r = float(np.corrcoef(g_lead[ok], g2[ok])[0, 1])
            r2_vals[snp] = r * r
        best_proxy = max(r2_vals, key=lambda k: r2_vals[k])
        best_r2 = r2_vals[best_proxy]
        if difficulty <= 2:
            q = (
                f"In `genotypes.tsv`, compute the pairwise squared Pearson correlation (`r^2`, dosage LD) between the lead SNP `{lead_snp}` "
                f"and every other SNP (using complete pairs ignoring `NA`). Which other SNP has the highest `r^2` with `{lead_snp}`? "
                f"Submit only the rsID."
            )
            return {"question": q, "ideal": best_proxy, "exact_value": best_proxy, "eval_mode": "str_verifier"}
        else:
            q = (
                f"In `genotypes.tsv`, compute the pairwise dosage LD `r^2` (squared Pearson correlation across complete non-missing pairs) "
                f"between `{lead_snp}` and every other SNP. What is the highest `r^2` value achieved by any proxy SNP (excluding `{lead_snp}` itself)? "
                f"Report rounded to 4 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(best_r2, 0.015, 0.005), "exact_value": round(best_r2, 5), "eval_mode": "range_verifier"}


# ==============================================================================
# 3. Mass-Spec Proteomics TMT/LFQ Normalization, Contaminant Removal & DE
# ==============================================================================
def gen_proteomics_tmt_imputation(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: DE protein count after contaminant/missing filter + median norm, 1: top upreg protein log2FC, 2: replicate CV% QC

    n_prot = {1: 60, 2: 95, 3: 130}[difficulty]
    n_rep = {1: 4, 2: 5, 3: 6}[difficulty]
    samples_ctrl = [f"CTRL_{i}" for i in range(1, n_rep + 1)]
    samples_trt = [f"TRT_{i}" for i in range(1, n_rep + 1)]
    all_samples = samples_ctrl + samples_trt

    prot_ids = []
    for i in range(1, n_prot + 1):
        if i <= 6:
            prot_ids.append(f"CON__KRT{i}")
        elif i <= 10:
            prot_ids.append(f"REV__P{10000+i}")
        else:
            prot_ids.append(f"P{20000+i}")

    # Raw linear intensities (realistic ~1e6 - 1e8) with sample-specific loading bias!
    sample_scales = rng.uniform(0.65, 1.55, size=len(all_samples))
    log2_base = rng.uniform(21.0, 27.0, size=n_prot)
    mat_log2 = np.zeros((n_prot, len(all_samples)), dtype=float)
    de_idxs = list(rng.choice(range(12, n_prot), size=8 + difficulty * 3, replace=False))
    de_shifts = {idx: float(rng.choice([-1.0, 1.0]) * rng.uniform(1.1, 2.5)) for idx in de_idxs}

    for i in range(n_prot):
        for j in range(len(all_samples)):
            val = log2_base[i] + math.log2(sample_scales[j]) + rng.normal(0, 0.28)
            if j >= n_rep and i in de_shifts:
                val += de_shifts[i]
            mat_log2[i, j] = val

    # Convert to raw linear intensity if difficulty >= 2 (forces log2 transform!)
    is_linear = difficulty >= 2
    mat_raw = (2.0 ** mat_log2) if is_linear else mat_log2.copy()

    # Inject missing values (NaN): some proteins > 40% missing (must drop!), some sparse missing
    miss_mask = rng.random(mat_raw.shape) < (0.04 if difficulty == 1 else 0.06)
    heavy_miss = rng.choice(range(12, n_prot), size=8, replace=False)
    for idx in heavy_miss:
        miss_mask[idx, rng.choice(len(all_samples), size=len(all_samples) // 2 + 1, replace=False)] = True
    mat_raw = np.where(miss_mask, np.nan, mat_raw)

    df = pd.DataFrame(mat_raw, columns=all_samples)
    df.insert(0, "protein_id", prot_ids)
    df.to_csv(out_dir / "proteomics_intensities.tsv", sep="\t", index=False)

    meta = pd.DataFrame({
        "sample_id": all_samples,
        "group": ["control"] * n_rep + ["treated"] * n_rep,
        "tmt_plex": [f"plex{(i % 2) + 1}" for i in range(len(all_samples))],
    })
    meta.to_csv(out_dir / "sample_design.csv", index=False)

    # Exact reference pipeline:
    # 1. Remove contaminants/reverse decoys (CON__ or REV__)
    clean = df[~df["protein_id"].str.startswith(("CON__", "REV__"))].copy()
    vals = clean[all_samples].values.astype(float)
    if is_linear:
        vals = np.log2(vals)
    # 2. Require >= 70% valid values per protein in BOTH groups
    min_ok = math.ceil(0.70 * n_rep)
    ok_ctrl = np.sum(~np.isnan(vals[:, :n_rep]), axis=1) >= min_ok
    ok_trt = np.sum(~np.isnan(vals[:, n_rep:]), axis=1) >= min_ok
    keep = ok_ctrl & ok_trt
    clean = clean.loc[keep].reset_index(drop=True)
    vals = vals[keep]
    # 3. Column median-centering (subtract each sample's median, add global median)
    col_med = np.nanmedian(vals, axis=0)
    glob_med = float(np.nanmedian(vals))
    vals_norm = vals - col_med[None, :] + glob_med

    lfcs, pvals = [], []
    for i in range(len(clean)):
        a = vals_norm[i, n_rep:]
        b = vals_norm[i, :n_rep]
        a = a[~np.isnan(a)]
        b = b[~np.isnan(b)]
        lfcs.append(float(a.mean() - b.mean()))
        _, pv = stats.ttest_ind(a, b, equal_var=False)
        pvals.append(float(pv))
    fdrs = _bh_fdr(np.array(pvals))
    scale_desc = "raw linear intensities (first apply `log2` transformation)" if is_linear else "already `log2`-transformed intensities"

    if subtask == 0:
        n_sig = int(np.sum((fdrs < 0.05) & (np.abs(lfcs) >= 1.0)))
        q = (
            f"Analyze the mass-spectrometry proteomics table `proteomics_intensities.tsv` ({scale_desc}) and `sample_design.csv`. "
            f"Step 1: Remove decoy/contaminant proteins whose `protein_id` starts with `CON__` or `REV__`. "
            f"Step 2: {'Transform intensities with `log2`. ' if is_linear else ''}Retain only proteins with at least {min_ok} non-missing values in `control` AND at least {min_ok} non-missing values in `treated`. "
            f"Step 3: Perform sample-wise median centering (`x_norm = x - sample_median + global_median` over retained proteins). "
            f"Step 4: Run two-sided Welch's t-tests (`treated` vs `control`, ignoring NaNs) with Benjamini-Hochberg FDR correction. "
            f"How many proteins pass `BH_FDR < 0.05` AND `|log2FC| >= 1.0`? Submit only the integer count."
        )
        return {"question": q, "ideal": str(n_sig), "exact_value": n_sig, "eval_mode": "str_verifier"}

    elif subtask == 1:
        # Top upregulated protein (highest positive log2FC among BH_FDR < 0.05)
        sig_up = [i for i in range(len(clean)) if fdrs[i] < 0.05 and lfcs[i] > 0]
        if not sig_up:
            sig_up = [int(np.argmax(lfcs))]
        best_i = max(sig_up, key=lambda i: lfcs[i])
        best_prot = str(clean.loc[best_i, "protein_id"])
        best_lfc = lfcs[best_i]
        if difficulty <= 2:
            q = (
                f"Using `proteomics_intensities.tsv` ({scale_desc}) and `sample_design.csv`: "
                f"(1) remove `CON__` and `REV__` rows; (2) {'take `log2` and ' if is_linear else ''}keep proteins with >= {min_ok} non-missing values per group; "
                f"(3) median-center each sample (`x - sample_median + global_median`); "
                f"(4) run Welch's t-test (`treated` vs `control`) with BH FDR. "
                f"Which `protein_id` has the largest positive `log2FC` among significantly regulated proteins (`BH_FDR < 0.05`)? Submit only the protein ID."
            )
            return {"question": q, "ideal": best_prot, "exact_value": best_prot, "eval_mode": "str_verifier"}
        else:
            q = (
                f"Using `proteomics_intensities.tsv` ({scale_desc}) and `sample_design.csv`: "
                f"remove `CON__`/`REV__`, {'apply `log2`, ' if is_linear else ''}filter to >= {min_ok} non-missing values in each group, "
                f"median-center samples, and compute Welch's t-test with BH FDR. "
                f"What is the `log2FC` (`mean_treated - mean_control`) of the most strongly upregulated significant protein (`BH_FDR < 0.05`)? Round to 3 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(best_lfc, 0.02, 0.015), "exact_value": round(best_lfc, 4), "eval_mode": "range_verifier"}

    else:
        # Subtask 2: Median intra-group CV% on linear normalized scale across control replicates
        lin_norm = 2.0 ** vals_norm
        ctrl_mat = lin_norm[:, :n_rep]
        cvs = np.nanstd(ctrl_mat, axis=1, ddof=1) / np.nanmean(ctrl_mat, axis=1) * 100.0
        med_cv = float(np.nanmedian(cvs))
        q = (
            f"In `proteomics_intensities.tsv` ({scale_desc}) and `sample_design.csv`: "
            f"remove `CON__`/`REV__` rows, {'apply `log2`, ' if is_linear else ''}retain proteins with >= {min_ok} non-missing values per group, "
            f"and apply sample median-centering (`x_norm = x - sample_median + global_median`). "
            f"Convert the normalized log2 values back to linear scale (`2 ** x_norm`) and compute the coefficient of variation "
            f"`CV% = 100 * std(ddof=1) / mean` across the `control` replicates for each protein. "
            f"What is the median `CV%` across all retained proteins? Report rounded to 2 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(med_cv, 0.02, 0.15), "exact_value": round(med_cv, 3), "eval_mode": "range_verifier"}


# ==============================================================================
# 4. Pooled CRISPR KO Screen (MAGeCK-style Essentiality & Synthetic Lethality)
# ==============================================================================
def gen_crispr_screen_mageck(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: top essential gene (median sgRNA LFC), 1: synthetic lethal gene (drug vs DMSO ΔLFC), 2: count of essential genes

    n_genes = {1: 25, 2: 40, 3: 60}[difficulty]
    sgrnas_per_gene = 4
    n_ntc = 20

    rows = []
    ess_genes = list(rng.choice([f"GENE_{i:03d}" for i in range(1, n_genes + 1)], size=5 + difficulty, replace=False))
    syn_genes = list(rng.choice([f"GENE_{i:03d}" for i in range(1, n_genes + 1) if f"GENE_{i:03d}" not in ess_genes], size=4, replace=False))
    top_ess = ess_genes[0]
    top_syn = syn_genes[0]

    # Sample depth multipliers so naive raw-count LFC fails!
    depths = {"T0_rep1": 1.0, "T0_rep2": 1.35, "DMSO_rep1": 0.78, "DMSO_rep2": 1.45, "DRUG_rep1": 1.60, "DRUG_rep2": 0.70}

    def emit_sgrna(sg_id, gene, dmso_eff, drug_extra_eff):
        base = rng.uniform(180, 900)
        rec = {"sgRNA": sg_id, "gene": gene}
        for col, dmult in depths.items():
            eff = 0.0
            if col.startswith("DMSO"):
                eff = dmso_eff + rng.normal(0, 0.18)
            elif col.startswith("DRUG"):
                eff = dmso_eff + drug_extra_eff + rng.normal(0, 0.18)
            else:
                eff = rng.normal(0, 0.10)
            mu = max(2.0, base * dmult * (2.0 ** eff))
            rec[col] = int(rng.poisson(mu))
        rows.append(rec)

    for g_idx in range(1, n_genes + 1):
        g = f"GENE_{g_idx:03d}"
        for k in range(1, sgrnas_per_gene + 1):
            if g == top_ess:
                dmso_eff = rng.uniform(-3.6, -2.9)
            elif g in ess_genes:
                dmso_eff = rng.uniform(-2.5, -1.6)
            else:
                dmso_eff = rng.normal(0.0, 0.22)
            # One bad/outlier sgRNA per gene in d==3 so median (not mean) is critical!
            if difficulty == 3 and k == 4 and g in ess_genes:
                dmso_eff = 0.2

            if g == top_syn:
                drug_ex = rng.uniform(-3.2, -2.5)
            elif g in syn_genes:
                drug_ex = rng.uniform(-2.1, -1.3)
            else:
                drug_ex = rng.normal(0.0, 0.20)
            emit_sgrna(f"{g}_sg{k}", g, dmso_eff, drug_ex)

    for k in range(1, n_ntc + 1):
        emit_sgrna(f"NTC_sg{k:02d}", "NON_TARGETING", rng.normal(0.0, 0.12), rng.normal(0.0, 0.12))

    df = pd.DataFrame(rows)
    # Inject a few very-low-count T0 sgRNAs (<30 reads in either T0 rep) that must be filtered out
    low_idxs = rng.choice(len(df) - n_ntc, size=5, replace=False)
    for li in low_idxs:
        df.loc[li, "T0_rep1"] = int(rng.integers(2, 18))

    df.to_csv(out_dir / "crispr_sgrna_counts.tsv", sep="\t", index=False)

    # Exact reference computation:
    # 1. CPM normalize each column: cpm = count / col_sum * 1e6 (on ALL sgRNAs before low-count filter)
    cols = ["T0_rep1", "T0_rep2", "DMSO_rep1", "DMSO_rep2", "DRUG_rep1", "DRUG_rep2"]
    cpm = df.copy()
    for c in cols:
        cpm[c] = df[c] / df[c].sum() * 1e6
    # 2. Filter sgRNAs with raw T0_rep1 >= 30 and T0_rep2 >= 30
    keep = (df["T0_rep1"] >= 30) & (df["T0_rep2"] >= 30)
    cpm = cpm.loc[keep].copy()
    # 3. Compute sgRNA log2FC with pseudocount +1 on CPM
    t0_mean = 0.5 * (cpm["T0_rep1"] + cpm["T0_rep2"])
    dmso_mean = 0.5 * (cpm["DMSO_rep1"] + cpm["DMSO_rep2"])
    drug_mean = 0.5 * (cpm["DRUG_rep1"] + cpm["DRUG_rep2"])
    cpm["lfc_dmso_vs_t0"] = np.log2((dmso_mean + 1.0) / (t0_mean + 1.0))
    cpm["lfc_drug_vs_dmso"] = np.log2((drug_mean + 1.0) / (dmso_mean + 1.0))
    # Subtract median of NON_TARGETING controls
    ntc_dmso = float(cpm.loc[cpm["gene"] == "NON_TARGETING", "lfc_dmso_vs_t0"].median())
    ntc_drug = float(cpm.loc[cpm["gene"] == "NON_TARGETING", "lfc_drug_vs_dmso"].median())
    cpm["lfc_dmso_adj"] = cpm["lfc_dmso_vs_t0"] - ntc_dmso
    cpm["lfc_drug_adj"] = cpm["lfc_drug_vs_dmso"] - ntc_drug

    gene_df = cpm[cpm["gene"] != "NON_TARGETING"].groupby("gene").agg(
        med_dmso=("lfc_dmso_adj", "median"),
        med_drug=("lfc_drug_adj", "median"),
        n_sg=("sgRNA", "count"),
    ).reset_index()

    if subtask == 0:
        best_row = gene_df.sort_values("med_dmso").iloc[0]
        if difficulty <= 2:
            q = (
                f"Analyze the pooled CRISPR knockout screen in `crispr_sgrna_counts.tsv`. "
                f"(1) Normalize each count column to CPM (`count / column_sum * 1e6` across all rows). "
                f"(2) Filter out sgRNAs with raw `T0_rep1 < 30` OR `T0_rep2 < 30`. "
                f"(3) For each retained sgRNA, compute `LFC_DMSO = log2((mean_DMSO_CPM + 1) / (mean_T0_CPM + 1))`, then subtract the median `LFC_DMSO` of `NON_TARGETING` sgRNAs. "
                f"(4) Summarize each non-control gene by the median adjusted `LFC_DMSO` across its retained sgRNAs. "
                f"Which gene is the strongest essential gene (most negative median adjusted `LFC_DMSO`)? Submit only the gene name."
            )
            return {"question": q, "ideal": str(best_row["gene"]), "exact_value": str(best_row["gene"]), "eval_mode": "str_verifier"}
        else:
            val = float(best_row["med_dmso"])
            q = (
                f"Analyze `crispr_sgrna_counts.tsv`: normalize every column to CPM (over all rows), filter to raw `T0_rep1 >= 30` and `T0_rep2 >= 30`, "
                f"compute `LFC_DMSO = log2((mean_DMSO_CPM + 1) / (mean_T0_CPM + 1))`, center by subtracting the median `LFC_DMSO` of `NON_TARGETING` sgRNAs, "
                f"and take the gene-level median across retained sgRNAs. What is the median adjusted `LFC_DMSO` of the most depleted (essential) gene? Round to 3 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(val, 0.02, 0.02), "exact_value": round(val, 4), "eval_mode": "range_verifier"}

    elif subtask == 1:
        best_row = gene_df.sort_values("med_drug").iloc[0]
        if difficulty <= 2:
            q = (
                f"Identify the top drug-sensitizer (synthetic lethal) gene in `crispr_sgrna_counts.tsv`. "
                f"(1) Normalize all columns to CPM (`count / total_col_reads * 1e6`). "
                f"(2) Keep sgRNAs with raw `T0_rep1 >= 30` and `T0_rep2 >= 30`. "
                f"(3) Compute `LFC_DRUG_vs_DMSO = log2((mean_DRUG_CPM + 1) / (mean_DMSO_CPM + 1))` and subtract the median value of `NON_TARGETING` sgRNAs. "
                f"(4) Score each targeting gene by the median adjusted `LFC_DRUG_vs_DMSO` across its sgRNAs. "
                f"Which gene shows the strongest drug-specific depletion (most negative score)? Submit only the gene name."
            )
            return {"question": q, "ideal": str(best_row["gene"]), "exact_value": str(best_row["gene"]), "eval_mode": "str_verifier"}
        else:
            val = float(best_row["med_drug"])
            q = (
                f"In `crispr_sgrna_counts.tsv`: normalize columns to CPM, filter raw `T0_rep1 >= 30` and `T0_rep2 >= 30`, "
                f"compute `LFC_DRUG_vs_DMSO = log2((mean_DRUG_CPM + 1) / (mean_DMSO_CPM + 1))` centered by the median of `NON_TARGETING` sgRNAs, "
                f"and summarize each targeting gene by its median across sgRNAs. "
                f"What is the score of the strongest drug-sensitizer (most negative gene)? Round to 3 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(val, 0.02, 0.02), "exact_value": round(val, 4), "eval_mode": "range_verifier"}

    else:
        # Count genes with median adjusted LFC_DMSO <= -1.2 AND at least 3 retained sgRNAs having LFC_DMSO_adj <= -1.0
        counts_hit = cpm[cpm["gene"] != "NON_TARGETING"].groupby("gene").apply(
            lambda g: (g["lfc_dmso_adj"].median() <= -1.2) and ((g["lfc_dmso_adj"] <= -1.0).sum() >= 3),
            include_groups=False,
        )
        n_ess = int(counts_hit.sum())
        q = (
            f"Analyze `crispr_sgrna_counts.tsv`. Normalize columns to CPM (over all rows), filter to raw `T0_rep1 >= 30` and `T0_rep2 >= 30`, "
            f"and compute `LFC_DMSO_adj = log2((mean_DMSO_CPM + 1) / (mean_T0_CPM + 1)) - median_NTC`. "
            f"How many targeting genes (excluding `NON_TARGETING`) have a gene-level median `LFC_DMSO_adj <= -1.2` AND at least 3 retained sgRNAs with `LFC_DMSO_adj <= -1.0`? "
            f"Submit only the integer count."
        )
        return {"question": q, "ideal": str(n_ess), "exact_value": n_ess, "eval_mode": "str_verifier"}


# ==============================================================================
# 5. Pharmacogenomics: 4PL Dose-Response IC50, Bliss Synergy, Biomarker ΔIC50
# ==============================================================================
def gen_dose_response_synergy(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: 4PL IC50, 1: Bliss synergy score, 2: mutant vs WT biomarker log10(IC50) difference

    if subtask == 0:
        # Multi-drug 9-point dose-response plate with DMSO (neg) & Staurosporine (pos) controls
        concs = np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])  # uM
        drugs = [f"CMPD_{c}" for c in ["A", "B", "C", "D"]]
        target_drug = str(rng.choice(drugs))
        dmso_lum = float(rng.uniform(45000, 60000))
        pos_lum = float(rng.uniform(1200, 3000))
        rows = []
        for rep in range(1, 4):
            rows.append({"compound": "DMSO_CTRL", "conc_uM": 0.0, "replicate": rep, "luminescence": round(dmso_lum * rng.normal(1.0, 0.02), 1)})
            rows.append({"compound": "POS_KILL", "conc_uM": 10.0, "replicate": rep, "luminescence": round(pos_lum * rng.normal(1.0, 0.04), 1)})

        true_ic50s = {}
        for d in drugs:
            ic50 = float(10 ** rng.uniform(-1.4, 0.6))
            hill = float(rng.uniform(0.85, 1.85))
            bottom = float(rng.uniform(0.02, 0.12)) if difficulty >= 2 else 0.0
            top = float(rng.uniform(0.95, 1.03))
            true_ic50s[d] = ic50
            for c in concs:
                viab = bottom + (top - bottom) / (1.0 + (c / ic50) ** hill)
                for rep in range(1, 4):
                    lum = pos_lum + viab * (dmso_lum - pos_lum) + rng.normal(0, 0.025 * dmso_lum)
                    rows.append({"compound": d, "conc_uM": c, "replicate": rep, "luminescence": round(max(100.0, lum), 1)})
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "viability_assay.csv", index=False)

        # Reference 4PL fit on normalized viability
        neg_m = df[df["compound"] == "DMSO_CTRL"]["luminescence"].mean()
        pos_m = df[df["compound"] == "POS_KILL"]["luminescence"].mean()
        sub = df[df["compound"] == target_drug].copy()
        sub["viab"] = (sub["luminescence"] - pos_m) / (neg_m - pos_m)

        def hill4(x, top, bot, ic50, h):
            return bot + (top - bot) / (1.0 + (x / ic50) ** h)

        popt, _ = optimize.curve_fit(
            hill4,
            sub["conc_uM"].values,
            sub["viab"].values,
            p0=[1.0, 0.05, 0.3, 1.2],
            bounds=([0.7, -0.1, 1e-4, 0.3], [1.3, 0.4, 100.0, 4.0]),
            maxfev=10000,
        )
        est_ic50 = float(popt[2])
        q = (
            f"Analyze the CellTiter-Glo dose-response plate in `viability_assay.csv`. "
            f"Normalize luminescence to fractional viability using the mean plate controls: "
            f"`viability = (luminescence - mean_POS_KILL) / (mean_DMSO_CTRL - mean_POS_KILL)`. "
            f"Fit a 4-parameter logistic (Hill) curve `y = bottom + (top - bottom) / (1 + (conc / IC50)^hill)` to all replicate points for `{target_drug}`. "
            f"What is the fitted `IC50` (in uM) for `{target_drug}`? Report as a decimal rounded to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(est_ic50, 0.06, 0.008), "exact_value": round(est_ic50, 5), "eval_mode": "range_verifier"}

    elif subtask == 1:
        # 5x5 Drug Combination Synergy Matrix (Bliss Excess = Inhibition_obs - (I_A + I_B - I_A * I_B))
        concs_a = [0.0, 0.1, 0.5, 2.0, 10.0]
        concs_b = [0.0, 0.05, 0.25, 1.0, 5.0]
        inh_a = {0.0: 0.0, 0.1: 0.08, 0.5: 0.22, 2.0: 0.48, 10.0: 0.72}
        inh_b = {0.0: 0.0, 0.05: 0.06, 0.25: 0.18, 1.0: 0.41, 5.0: 0.68}
        syn_spot = (concs_a[int(rng.integers(1, 4))], concs_b[int(rng.integers(1, 4))])
        rows = []
        for ca in concs_a:
            for cb in concs_b:
                ea, eb = inh_a[ca], inh_b[cb]
                e_bliss = ea + eb - ea * eb
                bonus = float(rng.uniform(0.22, 0.36)) if (ca, cb) == syn_spot else (float(rng.normal(0.0, 0.04)) if ca > 0 and cb > 0 else 0.0)
                obs_inh = float(np.clip(e_bliss + bonus, 0.0, 0.99))
                for rep in range(1, 4):
                    viab_pct = float(np.clip((1.0 - obs_inh) * 100.0 + rng.normal(0, 1.2), 0.5, 105.0))
                    rows.append({"drugA_uM": ca, "drugB_uM": cb, "replicate": rep, "viability_pct": round(viab_pct, 2)})
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "combo_matrix.csv", index=False)

        # Reference Bliss calculation using mean inhibition normalized to (0, 0) control
        g = df.groupby(["drugA_uM", "drugB_uM"])["viability_pct"].mean().reset_index()
        v00 = float(g[(g["drugA_uM"] == 0.0) & (g["drugB_uM"] == 0.0)]["viability_pct"].iloc[0])
        g["inh"] = 1.0 - g["viability_pct"] / v00
        a_map = dict(zip(g[g["drugB_uM"] == 0.0]["drugA_uM"], g[g["drugB_uM"] == 0.0]["inh"]))
        b_map = dict(zip(g[g["drugA_uM"] == 0.0]["drugB_uM"], g[g["drugA_uM"] == 0.0]["inh"]))
        combo = g[(g["drugA_uM"] > 0) & (g["drugB_uM"] > 0)].copy()
        combo["bliss_exp"] = combo.apply(lambda r: a_map[r["drugA_uM"]] + b_map[r["drugB_uM"]] - a_map[r["drugA_uM"]] * b_map[r["drugB_uM"]], axis=1)
        combo["bliss_excess_pct"] = (combo["inh"] - combo["bliss_exp"]) * 100.0
        max_excess = float(combo["bliss_excess_pct"].max())
        mean_excess = float(combo["bliss_excess_pct"].mean())
        if difficulty <= 2:
            q = (
                f"Compute Bliss independence synergy scores from `combo_matrix.csv`. "
                f"Average `viability_pct` across replicates for each `(drugA_uM, drugB_uM)` pair, normalize relative to the `(0, 0)` vehicle control to get fractional inhibition `I(a,b) = 1 - V(a,b)/V(0,0)`. "
                f"For each non-zero combination `(a > 0, b > 0)`, compute `Bliss_excess_pct = 100 * (I(a,b) - [I(a,0) + I(0,b) - I(a,0)*I(0,b)])`. "
                f"What is the maximum `Bliss_excess_pct` across all non-zero combination pairs? Round to 2 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(max_excess, 0.02, 0.25), "exact_value": round(max_excess, 3), "eval_mode": "range_verifier"}
        else:
            q = (
                f"Using `combo_matrix.csv`, average `viability_pct` per `(drugA_uM, drugB_uM)` cell, compute vehicle-normalized fractional inhibition "
                f"`I(a,b) = 1 - V(a,b)/V(0,0)`, and compute `Bliss_excess_pct = 100 * (I(a,b) - [I(a,0) + I(0,b) - I(a,0)*I(0,b)])` for all 16 non-zero combinations (`a > 0, b > 0`). "
                f"What is the mean `Bliss_excess_pct` across those 16 combination wells? Round to 2 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(mean_excess, 0.03, 0.2), "exact_value": round(mean_excess, 3), "eval_mode": "range_verifier"}

    else:
        # Subtask 2: Biomarker drug-sensitivity screen across cell lines (join mutations + IC50 table)
        n_lines = {1: 40, 2: 70, 3: 100}[difficulty]
        genes = ["KRAS", "BRAF", "EGFR", "PIK3CA", "TP53", "PTEN"]
        target_gene = str(rng.choice(genes[:4]))
        lines = [f"CL_{i:03d}" for i in range(1, n_lines + 1)]
        tissue = rng.choice(["Lung", "Melanoma", "Colon", "Breast"], size=n_lines)
        mut_mat = {g: rng.binomial(1, 0.30, size=n_lines) for g in genes}
        # Drug IC50 sensitive in target_gene-mutant lines
        log_ic50 = rng.normal(0.5, 0.55, size=n_lines) - 1.15 * mut_mat[target_gene]
        mut_df = pd.DataFrame({"cell_line": lines, "tissue": tissue, **mut_mat})
        ic50_df = pd.DataFrame({"cell_line": lines, "IC50_uM": np.round(10 ** log_ic50, 5), "qc_pass": rng.choice(["PASS", "FAIL"], size=n_lines, p=[0.90, 0.10])})
        if difficulty >= 2:
            ic50_df = ic50_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        mut_df.to_csv(out_dir / "cell_line_mutations.tsv", sep="\t", index=False)
        ic50_df.to_csv(out_dir / "drug_ic50.csv", index=False)

        m = mut_df.merge(ic50_df[ic50_df["qc_pass"] == "PASS"], on="cell_line")
        m["log10_ic50"] = np.log10(m["IC50_uM"])
        mut_vals = m[m[target_gene] == 1]["log10_ic50"]
        wt_vals = m[m[target_gene] == 0]["log10_ic50"]
        delta = float(mut_vals.median() - wt_vals.median())
        q = (
            f"Join `cell_line_mutations.tsv` with `drug_ic50.csv` on `cell_line`, retaining only rows with `qc_pass == 'PASS'`. "
            f"Transform `IC50_uM` to `log10(IC50_uM)`. Compare `{target_gene}`-mutant (`{target_gene} == 1`) vs wild-type (`{target_gene} == 0`) cell lines. "
            f"What is the difference in median `log10(IC50_uM)` (`median_mutant - median_WT`)? Round to 3 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(delta, 0.02, 0.015), "exact_value": round(delta, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# 6. 16S rRNA Microbiome Alpha/Beta Diversity & Taxonomic Ratio
# ==============================================================================
def gen_microbiome_16s_diversity(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: Shannon diversity difference, 1: Bray-Curtis between-group vs within-group mean, 2: Firmicutes/Bacteroidetes ratio

    n_per_grp = {1: 12, 2: 18, 3: 24}[difficulty]
    n_asv = {1: 30, 2: 50, 3: 75}[difficulty]
    phyla = ["Firmicutes", "Bacteroidetes", "Proteobacteria", "Actinobacteria", "Verrucomicrobia"]
    asv_ids = [f"ASV_{i:04d}" for i in range(1, n_asv + 1)]
    asv_phyla = [phyla[i % len(phyla)] for i in range(n_asv)]
    asv_genera = [f"{p[:4]}_gen{(i // len(phyla)) % 4 + 1}" for i, p in enumerate(asv_phyla)]

    samples = [f"S_HEALTHY_{i:02d}" for i in range(1, n_per_grp + 1)] + [f"S_ABX_{i:02d}" for i in range(1, n_per_grp + 1)]
    groups = ["Healthy"] * n_per_grp + ["Antibiotic"] * n_per_grp

    # Healthy has high evenness; Antibiotic has low diversity + shifted Firmicutes/Bacteroidetes
    counts = np.zeros((len(samples), n_asv), dtype=int)
    for i, grp in enumerate(groups):
        depth = int(rng.integers(4000, 18000))
        if grp == "Healthy":
            alpha = np.array([2.2 if p in ("Firmicutes", "Bacteroidetes") else 0.8 for p in asv_phyla])
        else:
            alpha = np.array([0.35 if p == "Bacteroidetes" else (3.5 if p == "Proteobacteria" and k < 6 else 0.5) for k, p in enumerate(asv_phyla)])
        probs = rng.dirichlet(alpha)
        counts[i] = rng.multinomial(depth, probs)

    # Inject 2 low-depth failed samples (< 1000 total reads) in d >= 2
    if difficulty >= 2:
        counts[0] = (counts[0] * 0.04).astype(int)
        counts[n_per_grp] = (counts[n_per_grp] * 0.04).astype(int)

    otu_df = pd.DataFrame(counts, columns=asv_ids)
    otu_df.insert(0, "sample_id", samples)
    tax_df = pd.DataFrame({"asv_id": asv_ids, "phylum": asv_phyla, "genus": asv_genera})
    meta_df = pd.DataFrame({"sample_id": samples, "group": groups, "host_age": rng.integers(20, 70, size=len(samples))})

    otu_df.to_csv(out_dir / "asv_counts.tsv", sep="\t", index=False)
    tax_df.to_csv(out_dir / "taxonomy.csv", index=False)
    meta_df.to_csv(out_dir / "sample_metadata.csv", index=False)

    # Filter depth >= 1000
    totals = otu_df[asv_ids].sum(axis=1)
    keep = totals >= 1000
    otu_c = otu_df.loc[keep].reset_index(drop=True)
    meta_c = meta_df.loc[keep].reset_index(drop=True)
    rel = otu_c[asv_ids].values.astype(float)
    rel = rel / rel.sum(axis=1, keepdims=True)

    if subtask == 0:
        # Natural-log Shannon diversity H = -sum(p * ln(p)) for p > 0
        shannon = []
        for i in range(len(rel)):
            p = rel[i]
            p = p[p > 0]
            shannon.append(float(-np.sum(p * np.log(p))))
        shannon = np.array(shannon)
        diff = float(shannon[meta_c["group"] == "Healthy"].mean() - shannon[meta_c["group"] == "Antibiotic"].mean())
        depth_note = "after removing samples with total read count `< 1000`, " if difficulty >= 2 else ""
        q = (
            f"Analyze the 16S rRNA microbiome dataset (`asv_counts.tsv`, `sample_metadata.csv`). "
            f"{'First filter out samples with total read count `< 1000`. ' if difficulty >= 2 else ''}"
            f"Convert each sample's ASV counts to relative abundances `p_i` and compute the natural-log Shannon diversity index `H = -sum(p_i * ln(p_i))` over non-zero ASVs. "
            f"What is the difference in mean Shannon diversity `mean(Healthy) - mean(Antibiotic)` ({depth_note}rounded to 4 decimal places)?"
        )
        return {"question": q, "ideal": _range_ideal(diff, 0.015, 0.008), "exact_value": round(diff, 5), "eval_mode": "range_verifier"}

    elif subtask == 1:
        # Mean Bray-Curtis dissimilarity between Healthy and Antibiotic sample pairs
        h_idx = np.where((meta_c["group"] == "Healthy").values)[0]
        a_idx = np.where((meta_c["group"] == "Antibiotic").values)[0]
        bcs = []
        for i in h_idx:
            for j in a_idx:
                # For relative abundances summing to 1, Bray-Curtis = 0.5 * sum(|p_i - p_j|)
                bc = 0.5 * float(np.sum(np.abs(rel[i] - rel[j])))
                bcs.append(bc)
        mean_bc = float(np.mean(bcs))
        q = (
            f"Using `asv_counts.tsv` and `sample_metadata.csv`, {'remove samples with total read count `< 1000`, then ' if difficulty >= 2 else ''}"
            f"convert each sample to relative abundances (proportions summing to 1). "
            f"Compute the Bray-Curtis dissimilarity `BC(u, v) = sum(|u_k - v_k|) / sum(u_k + v_k)` for every cross-group pair `(u in Healthy, v in Antibiotic)`. "
            f"What is the mean between-group Bray-Curtis dissimilarity? Report rounded to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(mean_bc, 0.015, 0.005), "exact_value": round(mean_bc, 5), "eval_mode": "range_verifier"}

    else:
        # Subtask 2: Median log2(Firmicutes / Bacteroidetes) ratio in Antibiotic vs Healthy
        firm_cols = [a for a, p in zip(asv_ids, asv_phyla) if p == "Firmicutes"]
        bact_cols = [a for a, p in zip(asv_ids, asv_phyla) if p == "Bacteroidetes"]
        f_sum = otu_c[firm_cols].sum(axis=1).values.astype(float)
        b_sum = otu_c[bact_cols].sum(axis=1).values.astype(float)
        ratios = np.log2((f_sum + 1.0) / (b_sum + 1.0))
        abx_med = float(np.median(ratios[meta_c["group"] == "Antibiotic"]))
        hlt_med = float(np.median(ratios[meta_c["group"] == "Healthy"]))
        delta = abx_med - hlt_med
        q = (
            f"Using `asv_counts.tsv`, `taxonomy.csv`, and `sample_metadata.csv`: "
            f"{'first drop samples with total read count `< 1000`. ' if difficulty >= 2 else ''}"
            f"Aggregate ASV read counts by `phylum` for each sample, and compute the sample-level log2 Firmicutes-to-Bacteroidetes ratio "
            f"`log2((Firmicutes_reads + 1) / (Bacteroidetes_reads + 1))`. "
            f"What is the difference between groups `median(Antibiotic) - median(Healthy)` of this log2 ratio? Round to 3 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(delta, 0.02, 0.015), "exact_value": round(delta, 4), "eval_mode": "range_verifier"}


PART1_GENERATORS = {
    "scrna_pseudobulk_markers": gen_scrna_pseudobulk_markers,
    "popgen_gwas_fst": gen_popgen_gwas_fst,
    "proteomics_tmt_imputation": gen_proteomics_tmt_imputation,
    "crispr_screen_mageck": gen_crispr_screen_mageck,
    "dose_response_synergy": gen_dose_response_synergy,
    "microbiome_16s_diversity": gen_microbiome_16s_diversity,
}
