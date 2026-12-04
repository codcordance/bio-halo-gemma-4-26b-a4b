"""
BioLab-Broad-RL Generator — Part 2 (6 more broad multi-subtask bioinformatics domains):
  7.  chipseq_atac_peaks           (ChIP/ATAC-seq: differential peaks, nearest TSS promoter, motif Fisher enrichment)
  8.  enzyme_kinetics_metabolomics (Enzymology & LC-MS: Michaelis-Menten Km/Vmax, 13C isotope flux, pathway z-score)
  9.  protein_msa_evolution        (Protein evolution: Shannon conservation, pairwise identity, DMS double-mutant epistasis)
  10. clinical_biomarker_ml        (Clinical biostats: ROC/Youden threshold, confounder-adjusted OR, treatment interaction)
  11. epigenetics_methylation_dmr  (Bisulfite CpG methylation: depth-filtered Δβ DMRs, epigenetic clock slope)
  12. wgs_cnv_structural           (Tumor WGS CNV: GC-normalized log2R oncogene amplification, FGA, purity-adjusted CN)

Combined with Part 1 (6) and core BixSkill (6) = 18 distinct computational biology RL domains!
100% synthetic & contamination-free.
"""

import math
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
# 7. ChIP-seq / ATAC-seq Peaks, Nearest Promoter TSS & Motif Enrichment
# ==============================================================================
def gen_chipseq_atac_peaks(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: count gained promoter peaks within ±3kb TSS, 1: motif Fisher odds ratio in gained peaks, 2: Jaccard overlap of replicate BEDs

    chroms = ["chr1", "chr2", "chr3", "chr4"]
    n_peaks = {1: 80, 2: 140, 3: 220}[difficulty]
    n_genes = {1: 35, 2: 55, 3: 80}[difficulty]

    # Generate gene TSS table (strand-aware!)
    gene_rows = []
    for i in range(1, n_genes + 1):
        ch = str(rng.choice(chroms))
        strand = str(rng.choice(["+", "-"]))
        start = int(rng.integers(20000, 950000))
        end = start + int(rng.integers(3000, 18000))
        tss = start if strand == "+" else end
        gene_rows.append({"gene_id": f"G{i:03d}", "chrom": ch, "start": start, "end": end, "strand": strand, "tss_true": tss})
    genes_df = pd.DataFrame(gene_rows)
    genes_df[["gene_id", "chrom", "start", "end", "strand"]].to_csv(out_dir / "gene_annotations.tsv", sep="\t", index=False)

    # Generate ATAC consensus peaks with signal counts (3 WT + 3 Stimulated) and motif hits
    motifs = ["AP1", "CTCF", "NFKB", "SOX2", "GATA1"]
    target_motif = str(rng.choice(motifs[:3]))
    peak_rows = []
    motif_rows = []
    for i in range(1, n_peaks + 1):
        pid = f"PEAK_{i:04d}"
        # Half of peaks near a gene TSS, half distal
        if i <= n_peaks // 2:
            g = genes_df.iloc[int(rng.integers(0, len(genes_df)))]
            ch = g["chrom"]
            mid = int(g["tss_true"] + rng.integers(-6000, 6000))
        else:
            ch = str(rng.choice(chroms))
            mid = int(rng.integers(20000, 960000))
        width = int(rng.integers(300, 1200))
        st = max(1, mid - width // 2)
        en = st + width

        is_gained = rng.random() < 0.28
        base_mu = float(rng.uniform(45, 240))
        wt_c = [int(rng.poisson(base_mu * mult)) for mult in [0.9, 1.15, 1.0]]
        stim_mult = float(rng.uniform(2.6, 5.0)) if is_gained else float(rng.uniform(0.75, 1.3))
        st_c = [int(rng.poisson(base_mu * stim_mult * mult)) for mult in [1.35, 0.85, 1.1]]

        peak_rows.append({
            "peak_id": pid, "chrom": ch, "start": st, "end": en,
            "WT_1": wt_c[0], "WT_2": wt_c[1], "WT_3": wt_c[2],
            "STIM_1": st_c[0], "STIM_2": st_c[1], "STIM_3": st_c[2],
        })
        # Motif enrichment strongly enriched in gained peaks for target_motif
        for m in motifs:
            p_hit = (0.68 if is_gained else 0.14) if m == target_motif else 0.18
            if rng.random() < p_hit:
                motif_rows.append({"peak_id": pid, "motif": m, "motif_score": round(float(rng.uniform(6.0, 14.5)), 2)})

    peaks_df = pd.DataFrame(peak_rows)
    motif_df = pd.DataFrame(motif_rows)
    peaks_df.to_csv(out_dir / "atac_peaks_counts.tsv", sep="\t", index=False)
    motif_df.to_csv(out_dir / "peak_motif_hits.tsv", sep="\t", index=False)

    # Also write two replicate BED files for subtask 2 (Jaccard nucleotide overlap)
    if subtask == 2:
        rep1_lines, rep2_lines = [], []
        intervals1, intervals2 = {c: [] for c in chroms}, {c: [] for c in chroms}
        for _, r in peaks_df.iterrows():
            if rng.random() < 0.72:
                s1 = int(r["start"] + rng.integers(-150, 150))
                e1 = int(r["end"] + rng.integers(-150, 150))
                if e1 > s1:
                    rep1_lines.append(f"{r['chrom']}\t{s1}\t{e1}\t{r['peak_id']}_r1")
                    intervals1[r["chrom"]].append((s1, e1))
            if rng.random() < 0.72:
                s2 = int(r["start"] + rng.integers(-150, 150))
                e2 = int(r["end"] + rng.integers(-150, 150))
                if e2 > s2:
                    rep2_lines.append(f"{r['chrom']}\t{s2}\t{e2}\t{r['peak_id']}_r2")
                    intervals2[r["chrom"]].append((s2, e2))
        (out_dir / "rep1_peaks.bed").write_text("\n".join(rep1_lines) + "\n")
        (out_dir / "rep2_peaks.bed").write_text("\n".join(rep2_lines) + "\n")

        def merge_iv(ivs):
            if not ivs:
                return []
            ivs = sorted(ivs)
            out = [list(ivs[0])]
            for s, e in ivs[1:]:
                if s <= out[-1][1]:
                    out[-1][1] = max(out[-1][1], e)
                else:
                    out.append([s, e])
            return [tuple(x) for x in out]

        inter_bp = 0
        union_bp = 0
        for c in chroms:
            m1 = merge_iv(intervals1[c])
            m2 = merge_iv(intervals2[c])
            u = merge_iv(m1 + m2)
            l1 = sum(e - s for s, e in m1)
            l2 = sum(e - s for s, e in m2)
            lu = sum(e - s for s, e in u)
            inter_bp += (l1 + l2 - lu)
            union_bp += lu
        jaccard = inter_bp / max(1, union_bp)
        q = (
            f"Compute the exact base-pair Jaccard index (`intersection_bp / union_bp`, merging any overlapping intervals within each file first, as in `bedtools jaccard`) "
            f"between the two ChIP-seq replicate peak files `rep1_peaks.bed` and `rep2_peaks.bed`. "
            f"Report the Jaccard index rounded to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(jaccard, 0.015, 0.004), "exact_value": round(jaccard, 5), "eval_mode": "range_verifier"}

    # CPM normalization across 6 samples
    scols = ["WT_1", "WT_2", "WT_3", "STIM_1", "STIM_2", "STIM_3"]
    cpm = peaks_df.copy()
    for c in scols:
        cpm[c] = peaks_df[c] / peaks_df[c].sum() * 1e6
    wt_m = cpm[["WT_1", "WT_2", "WT_3"]].mean(axis=1)
    st_m = cpm[["STIM_1", "STIM_2", "STIM_3"]].mean(axis=1)
    cpm["log2fc"] = np.log2((st_m + 1.0) / (wt_m + 1.0))
    cpm["is_gained"] = cpm["log2fc"] >= 1.0

    if subtask == 0:
        # Count gained peaks whose midpoint (start+end)/2 is within ±3000 bp of ANY strand-aware gene TSS
        # Remember: TSS = start for '+' strand, TSS = end for '-' strand!
        tss_by_chr = {}
        for _, g in genes_df.iterrows():
            tss_by_chr.setdefault(g["chrom"], []).append(int(g["tss_true"]))
        n_prom_gained = 0
        for _, r in cpm[cpm["is_gained"]].iterrows():
            mid = 0.5 * (r["start"] + r["end"])
            tsses = tss_by_chr.get(r["chrom"], [])
            if any(abs(mid - t) <= 3000.0 for t in tsses):
                n_prom_gained += 1
        q = (
            f"Analyze `atac_peaks_counts.tsv` and `gene_annotations.tsv`. "
            f"(1) Normalize each count column (`WT_1..3`, `STIM_1..3`) to CPM (`count / column_sum * 1e6`) and compute `log2FC = log2((mean_STIM_CPM + 1) / (mean_WT_CPM + 1))`. "
            f"(2) Define 'gained' peaks as those with `log2FC >= 1.0`. "
            f"(3) Determine each gene's strand-aware TSS (`start` if `strand == '+'`, `end` if `strand == '-'`). "
            f"How many gained peaks have their peak midpoint `(start + end) / 2` within `<= 3000 bp` of at least one gene's strand-aware TSS on the same chromosome? "
            f"Submit only the integer count."
        )
        return {"question": q, "ideal": str(n_prom_gained), "exact_value": n_prom_gained, "eval_mode": "str_verifier"}

    else:
        # Subtask 1: Fisher exact odds ratio for target_motif (score >= 8.0) in gained vs non-gained peaks
        hits_set = set(motif_df[(motif_df["motif"] == target_motif) & (motif_df["motif_score"] >= 8.0)]["peak_id"])
        gained_ids = set(cpm[cpm["is_gained"]]["peak_id"])
        bg_ids = set(cpm[~cpm["is_gained"]]["peak_id"])
        a = len(gained_ids & hits_set)
        b = len(gained_ids - hits_set)
        c = len(bg_ids & hits_set)
        d = len(bg_ids - hits_set)
        odds_r, _ = stats.fisher_exact([[a, b], [c, d]])
        q = (
            f"Using `atac_peaks_counts.tsv` and `peak_motif_hits.tsv`: "
            f"(1) Normalize the 6 sample columns to CPM and classify peaks with `log2((mean_STIM_CPM + 1)/(mean_WT_CPM + 1)) >= 1.0` as 'gained' (and all others as 'background'). "
            f"(2) Count a peak as containing motif `{target_motif}` if it has at least one hit in `peak_motif_hits.tsv` with `motif == '{target_motif}'` AND `motif_score >= 8.0`. "
            f"(3) Compute the Fisher's exact test odds ratio `(gained_with_motif * bg_without) / (gained_without * bg_with_motif)`. "
            f"Report the odds ratio rounded to 3 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(float(odds_r), 0.02, 0.02), "exact_value": round(float(odds_r), 4), "eval_mode": "range_verifier"}


# ==============================================================================
# 8. Enzymology & Metabolomics: Michaelis-Menten, 13C Isotope Flux, Pathway Z-Score
# ==============================================================================
def gen_enzyme_kinetics_metabolomics(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: Michaelis-Menten Km / Ki fit, 1: 13C isotope labeling enrichment fraction, 2: LC-MS IS-normalized pathway z-score

    if subtask == 0:
        # Michaelis-Menten with competitive inhibitor (or uninhibited Km/Vmax) + blank subtraction
        vmax_true = float(rng.uniform(60.0, 180.0))
        km_true = float(rng.uniform(4.0, 35.0))
        ki_true = float(rng.uniform(2.0, 15.0))
        blank_rate = float(rng.uniform(1.8, 5.5))
        subs = np.array([0.0, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0])
        inh_concs = [0.0, 5.0, 20.0] if difficulty >= 2 else [0.0]
        rows = []
        for ic in inh_concs:
            km_app = km_true * (1.0 + ic / ki_true)
            for s in subs:
                true_v = 0.0 if s == 0.0 else (vmax_true * s) / (km_app + s)
                for rep in range(1, 4):
                    obs = blank_rate + true_v + rng.normal(0, 0.025 * vmax_true)
                    rows.append({"substrate_uM": s, "inhibitor_uM": ic, "replicate": rep, "velocity_nM_s": round(max(0.1, obs), 3)})
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "enzyme_kinetics.csv", index=False)

        # Reference fit: subtract mean blank (substrate_uM == 0) per inhibitor level, then fit Michaelis-Menten
        blanks = df[df["substrate_uM"] == 0.0].groupby("inhibitor_uM")["velocity_nM_s"].mean().to_dict()
        sub_df = df[df["substrate_uM"] > 0.0].copy()
        sub_df["net_v"] = sub_df.apply(lambda r: r["velocity_nM_s"] - blanks[r["inhibitor_uM"]], axis=1)

        def mm(s, vmax, km):
            return (vmax * s) / (km + s)

        if difficulty == 1:
            popt, _ = optimize.curve_fit(mm, sub_df["substrate_uM"].values, sub_df["net_v"].values, p0=[100.0, 15.0], bounds=([1.0, 0.1], [1000.0, 500.0]))
            est_km = float(popt[1])
            q = (
                f"Analyze the enzyme kinetics dataset `enzyme_kinetics.csv`. "
                f"Subtract the mean blank velocity (`substrate_uM == 0`) from all substrate measurements (`substrate_uM > 0`), "
                f"and fit the Michaelis-Menten equation `v = Vmax * S / (Km + S)` via nonlinear least squares. "
                f"What is the fitted `Km` (in uM)? Round to 3 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(est_km, 0.04, 0.25), "exact_value": round(est_km, 4), "eval_mode": "range_verifier"}
        else:
            # Global competitive inhibition fit: v = Vmax * S / (Km * (1 + I/Ki) + S)
            def mm_comp(si, vmax, km, ki):
                s, ic = si
                return (vmax * s) / (km * (1.0 + ic / ki) + s)
            popt, _ = optimize.curve_fit(
                mm_comp,
                (sub_df["substrate_uM"].values, sub_df["inhibitor_uM"].values),
                sub_df["net_v"].values,
                p0=[100.0, 15.0, 8.0],
                bounds=([1.0, 0.1, 0.05], [1000.0, 500.0, 500.0]),
            )
            est_ki = float(popt[2])
            q = (
                f"Analyze the competitive inhibition assay in `enzyme_kinetics.csv`. "
                f"For each `inhibitor_uM` level, subtract its mean blank velocity (`substrate_uM == 0`) to obtain net velocities for `substrate_uM > 0`. "
                f"Globally fit the competitive Michaelis-Menten model `v = Vmax * S / (Km * (1 + I / Ki) + S)` via nonlinear least squares across all inhibitor concentrations. "
                f"What is the estimated inhibition constant `Ki` (in uM)? Report rounded to 3 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(est_ki, 0.06, 0.25), "exact_value": round(est_ki, 4), "eval_mode": "range_verifier"}

    elif subtask == 1:
        # 13C stable isotope tracing (citrate M+0..M+6) fractional carbon enrichment = sum(k * M+k) / (N_carbons * sum(M+k))
        metabs = [("Citrate", 6), ("Malate", 4), ("Lactate", 3), ("Glutamate", 5)]
        target_m, n_c = metabs[int(rng.integers(0, len(metabs)))]
        rows = []
        for cond in ["Normoxia", "Hypoxia"]:
            for rep in range(1, 5):
                for mname, nc in metabs:
                    tot = rng.uniform(5e5, 2e6)
                    # Fractional labeling pattern
                    if cond == "Normoxia":
                        w = np.array([0.45 if k == 0 else (0.35 if k == 2 else 0.20 / max(1, nc - 1)) for k in range(nc + 1)])
                    else:
                        w = np.array([0.22 if k == 0 else (0.48 if k == 3 else 0.30 / max(1, nc - 1)) for k in range(nc + 1)])
                    w = w / w.sum()
                    noise = rng.dirichlet(w * 120)
                    for k in range(nc + 1):
                        rows.append({
                            "sample": f"{cond}_rep{rep}", "condition": cond,
                            "metabolite": mname, "n_carbons": nc, "isotopologue": f"M+{k}",
                            "peak_area": round(float(tot * noise[k]), 1),
                        })
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "isotope_tracing.csv", index=False)

        sub = df[df["metabolite"] == target_m].copy()
        sub["k"] = sub["isotopologue"].str.replace("M+", "", regex=False).astype(int)
        enr = []
        for (samp, cond), g in sub.groupby(["sample", "condition"]):
            frac_c = float((g["k"] * g["peak_area"]).sum() / (n_c * g["peak_area"].sum()))
            enr.append((cond, frac_c))
        edf = pd.DataFrame(enr, columns=["condition", "frac_enr"])
        diff_pct = float((edf[edf["condition"] == "Hypoxia"]["frac_enr"].mean() - edf[edf["condition"] == "Normoxia"]["frac_enr"].mean()) * 100.0)
        q = (
            f"Analyze the 13C-glucose stable-isotope tracing LC-MS dataset in `isotope_tracing.csv`. "
            f"For metabolite `{target_m}` (which has `n_carbons = {n_c}`), compute the total fractional carbon enrichment (in percent) for each sample: "
            f"`Enrichment_% = 100 * sum(k * peak_area_M+k) / (n_carbons * sum(peak_area_M+k))` over `k = 0..{n_c}`. "
            f"What is the difference in mean carbon enrichment percentage `mean(Hypoxia) - mean(Normoxia)` for `{target_m}`? Round to 2 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(diff_pct, 0.02, 0.15), "exact_value": round(diff_pct, 3), "eval_mode": "range_verifier"}

    else:
        # Subtask 2: Internal-standard (IS) normalized LC-MS metabolomics + pathway mean |z-score|
        pathways = ["Glycolysis", "TCA_Cycle", "Purine_Synth", "Beta_Oxidation", "Urea_Cycle"]
        top_pw = str(rng.choice(pathways))
        n_ctrl, n_dis = 10, 10
        samples = [f"CTRL_{i:02d}" for i in range(1, n_ctrl + 1)] + [f"DIS_{i:02d}" for i in range(1, n_dis + 1)]
        is_areas = rng.uniform(8e4, 2.5e5, size=len(samples))  # big ionization drift!
        meta_rows = [{"sample_id": s, "group": "control" if "CTRL" in s else "disease", "internal_std_area": round(float(a), 1)} for s, a in zip(samples, is_areas)]
        pd.DataFrame(meta_rows).to_csv(out_dir / "lcms_samples.csv", index=False)

        m_rows = []
        map_rows = []
        mid = 0
        for pw in pathways:
            for k in range(1, 7):
                mid += 1
                mname = f"MET_{mid:03d}"
                map_rows.append({"metabolite": mname, "pathway": pw})
                base = rng.uniform(1e5, 8e5)
                rec = {"metabolite": mname}
                for j, s in enumerate(samples):
                    shift = (rng.uniform(2.0, 3.2) if pw == top_pw else rng.uniform(0.9, 1.15)) if j >= n_ctrl else 1.0
                    # Multiply by sample ionization drift proportional to IS area!
                    area = base * (is_areas[j] / 1.5e5) * shift * rng.lognormal(0, 0.14)
                    rec[s] = round(float(area), 1)
                m_rows.append(rec)
        mdf = pd.DataFrame(m_rows)
        mdf.to_csv(out_dir / "metabolite_areas.tsv", sep="\t", index=False)
        pd.DataFrame(map_rows).to_csv(out_dir / "metabolite_pathways.csv", index=False)

        # Reference: normalize each sample column by internal_std_area, take log2, compute control-standardized z-score of disease mean
        is_map = dict(zip(samples, is_areas))
        norm = mdf.copy()
        for s in samples:
            norm[s] = np.log2(mdf[s] / is_map[s])
        ctrl_cols = samples[:n_ctrl]
        dis_cols = samples[n_ctrl:]
        c_mu = norm[ctrl_cols].mean(axis=1)
        c_sd = norm[ctrl_cols].std(axis=1, ddof=1)
        d_mu = norm[dis_cols].mean(axis=1)
        norm["abs_z"] = np.abs((d_mu - c_mu) / c_sd)
        merged = norm[["metabolite", "abs_z"]].merge(pd.DataFrame(map_rows), on="metabolite")
        pw_scores = merged.groupby("pathway")["abs_z"].mean()
        best_pw = str(pw_scores.idxmax())
        best_val = float(pw_scores.max())
        if difficulty <= 2:
            q = (
                f"Analyze the LC-MS metabolomics study (`metabolite_areas.tsv`, `lcms_samples.csv`, `metabolite_pathways.csv`). "
                f"(1) Normalize every metabolite peak area by its sample's `internal_std_area` (`ratio = area / internal_std_area`) and apply `log2`. "
                f"(2) For each metabolite, compute `|z| = |mean(disease) - mean(control)| / std(control, ddof=1)`. "
                f"(3) Average `|z|` across all metabolites belonging to each pathway. "
                f"Which pathway has the highest mean `|z|` perturbation? Submit only the pathway name."
            )
            return {"question": q, "ideal": best_pw, "exact_value": best_pw, "eval_mode": "str_verifier"}
        else:
            q = (
                f"Using `metabolite_areas.tsv`, `lcms_samples.csv`, and `metabolite_pathways.csv`: "
                f"normalize peak areas by `internal_std_area`, apply `log2`, compute `|z| = |mean(disease) - mean(control)| / std(control, ddof=1)` per metabolite, "
                f"and average `|z|` within each pathway. What is the highest pathway-level mean `|z|` score? Round to 3 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(best_val, 0.02, 0.02), "exact_value": round(best_val, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# 9. Protein MSA Conservation, Pairwise Identity & DMS Epistasis
# ==============================================================================
def gen_protein_msa_evolution(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: Shannon entropy conservation across MSA, 1: closest homolog pairwise % identity (ungapped), 2: DMS double-mutant epistasis

    aas = list("ACDEFGHIKLMNPQRSTVWY")

    if subtask in (0, 1):
        n_seqs = {1: 14, 2: 24, 3: 36}[difficulty]
        aln_len = {1: 60, 2: 90, 3: 130}[difficulty]
        anc = [str(rng.choice(aas)) for _ in range(aln_len)]
        # Make specific positions ultra-conserved and some gap-heavy (>30% gaps)
        gap_cols = set(rng.choice(range(aln_len), size=aln_len // 6, replace=False))
        cons_cols = set(rng.choice([i for i in range(aln_len) if i not in gap_cols], size=8, replace=False))

        seqs = {}
        seqs["QUERY_HUMAN"] = "".join(anc)
        # Create one close homolog and others more distant
        close_idx = int(rng.integers(1, n_seqs))
        for k in range(1, n_seqs):
            name = f"HOMOLOG_{k:03d}"
            mut_rate = 0.14 if k == close_idx else float(rng.uniform(0.30, 0.65))
            s = []
            for j in range(aln_len):
                if j in gap_cols and rng.random() < 0.55:
                    s.append("-")
                elif j in cons_cols:
                    s.append(anc[j] if rng.random() < 0.96 else str(rng.choice(aas)))
                else:
                    if rng.random() < 0.05:
                        s.append("-")
                    elif rng.random() < mut_rate:
                        s.append(str(rng.choice(aas)))
                    else:
                        s.append(anc[j])
            seqs[name] = "".join(s)

        fasta_txt = "\n".join([f">{k}\n{v}" for k, v in seqs.items()]) + "\n"
        (out_dir / "protein_msa.fasta").write_text(fasta_txt)

        seq_list = list(seqs.values())
        if subtask == 0:
            # Count columns with gap fraction <= 0.20 AND Shannon entropy (base 2, over non-gap AAs) <= 0.50 bits
            n_cons_col = 0
            entropies = []
            for j in range(aln_len):
                col = [s[j] for s in seq_list]
                gap_frac = col.count("-") / len(col)
                if gap_frac > 0.20:
                    continue
                res = [c for c in col if c != "-"]
                vals, cnts = np.unique(res, return_counts=True)
                p = cnts / cnts.sum()
                H = float(-np.sum(p * np.log2(p)))
                entropies.append(H)
                if H <= 0.50:
                    n_cons_col += 1
            mean_H = float(np.mean(entropies))
            if difficulty <= 2:
                q = (
                    f"Analyze the multiple sequence alignment in `protein_msa.fasta`. "
                    f"Exclude any alignment column where more than 20% of sequences have a gap (`-`). "
                    f"For each remaining column, compute the base-2 Shannon entropy `H = -sum(p_a * log2(p_a))` over the non-gap amino acids. "
                    f"How many retained columns are highly conserved with `H <= 0.50` bits? Submit only the integer count."
                )
                return {"question": q, "ideal": str(n_cons_col), "exact_value": n_cons_col, "eval_mode": "str_verifier"}
            else:
                q = (
                    f"Analyze `protein_msa.fasta`. Exclude columns with gap fraction `> 0.20`, and for each remaining column compute base-2 Shannon entropy "
                    f"`H = -sum(p_a * log2(p_a))` over the non-gap amino acid frequencies. "
                    f"What is the mean Shannon entropy (in bits) across all retained columns? Round to 4 decimal places."
                )
                return {"question": q, "ideal": _range_ideal(mean_H, 0.015, 0.008), "exact_value": round(mean_H, 5), "eval_mode": "range_verifier"}
        else:
            # Closest homolog to QUERY_HUMAN by ungapped pairwise percent identity (ignoring positions where EITHER seq has '-')
            qseq = seqs["QUERY_HUMAN"]
            best_name, best_pid = "", -1.0
            for name, s in seqs.items():
                if name == "QUERY_HUMAN":
                    continue
                pairs = [(a, b) for a, b in zip(qseq, s) if a != "-" and b != "-"]
                pid = 100.0 * sum(1 for a, b in pairs if a == b) / max(1, len(pairs))
                if pid > best_pid:
                    best_pid = pid
                    best_name = name
            if difficulty <= 2:
                q = (
                    f"In `protein_msa.fasta`, compute the pairwise percent identity between `QUERY_HUMAN` and every other sequence "
                    f"over aligned positions where NEITHER sequence has a gap (`-`): `100 * matches / ungapped_aligned_positions`. "
                    f"Which homolog has the highest percent identity to `QUERY_HUMAN`? Submit only the sequence ID."
                )
                return {"question": q, "ideal": best_name, "exact_value": best_name, "eval_mode": "str_verifier"}
            else:
                q = (
                    f"In `protein_msa.fasta`, compute the ungapped pairwise percent identity (`100 * matches / positions_without_gaps_in_either_seq`) "
                    f"between `QUERY_HUMAN` and every homolog. What is the highest percent identity achieved (in %, rounded to 2 decimal places)?"
                )
                return {"question": q, "ideal": _range_ideal(best_pid, 0.01, 0.15), "exact_value": round(best_pid, 3), "eval_mode": "range_verifier"}

    else:
        # Subtask 2: Deep Mutational Scanning (DMS) Double-Mutant Epistasis ε = f_AB - (f_A + f_B)
        n_singles = {1: 12, 2: 18, 3: 24}[difficulty]
        muts = [f"{rng.choice(aas)}{pos}{rng.choice(aas)}" for pos in rng.choice(range(10, 220), size=n_singles, replace=False)]
        muts = [m if m[0] != m[-1] else m[:-1] + ("A" if m[0] != "A" else "G") for m in muts]
        wt_in, wt_sel = 50000, 48000
        single_f = {m: float(rng.uniform(-1.6, 0.8)) for m in muts}

        rows = [{"variant": "WT", "input_reads": wt_in, "selected_reads": wt_sel}]
        for m in muts:
            inp = int(rng.integers(400, 2500))
            sel = max(1, int(inp * (wt_sel / wt_in) * (2.0 ** single_f[m]) * rng.normal(1.0, 0.03)))
            rows.append({"variant": m, "input_reads": inp, "selected_reads": sel})

        # Generate double mutants with one strong positive epistatic pair
        pairs = []
        for i in range(len(muts)):
            for j in range(i + 1, min(len(muts), i + 5)):
                pairs.append((muts[i], muts[j]))
        epi_pair = pairs[int(rng.integers(0, len(pairs)))]
        for m1, m2 in pairs:
            inp = int(rng.integers(250, 1800))
            epi = float(rng.uniform(1.8, 2.8)) if (m1, m2) == epi_pair else float(rng.normal(0.0, 0.25))
            f_ab = single_f[m1] + single_f[m2] + epi
            sel = max(1, int(inp * (wt_sel / wt_in) * (2.0 ** f_ab)))
            rows.append({"variant": f"{m1}:{m2}", "input_reads": inp, "selected_reads": sel})
        # Inject low-read noisy double mutant (< 50 input reads) in d>=2
        if difficulty >= 2:
            rows.append({"variant": f"{muts[0]}:{muts[-1]}", "input_reads": 15, "selected_reads": 2000})

        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "dms_counts.tsv", sep="\t", index=False)

        # Reference: filter input_reads >= 50, fitness f = log2((sel/in) / (wt_sel/wt_in)), epistasis = f_AB - (f_A + f_B)
        df_c = df[df["input_reads"] >= 50].copy()
        wt_r = df_c[df_c["variant"] == "WT"].iloc[0]
        wt_ratio = wt_r["selected_reads"] / wt_r["input_reads"]
        df_c["fitness"] = np.log2((df_c["selected_reads"] / df_c["input_reads"]) / wt_ratio)
        fmap = dict(zip(df_c["variant"], df_c["fitness"]))
        best_pair, best_epi = "", -1e9
        for _, r in df_c.iterrows():
            v = r["variant"]
            if ":" in v:
                a, b = v.split(":")
                if a in fmap and b in fmap:
                    ep = float(r["fitness"] - (fmap[a] + fmap[b]))
                    if ep > best_epi:
                        best_epi = ep
                        best_pair = v
        if difficulty <= 2:
            q = (
                f"Analyze the deep mutational scanning (DMS) experiment in `dms_counts.tsv`. "
                f"Exclude low-coverage variants with `input_reads < 50`. "
                f"Compute each variant's log2 enrichment fitness relative to WT: `f(v) = log2((selected_reads / input_reads) / (WT_selected / WT_input))`. "
                f"For every double mutant `A:B`, compute additive epistasis `epsilon = f(A:B) - (f(A) + f(B))`. "
                f"Which double-mutant variant has the strongest positive epistasis? Submit the exact variant string (e.g., `A12G:K45R`)."
            )
            return {"question": q, "ideal": best_pair, "exact_value": best_pair, "eval_mode": "str_verifier"}
        else:
            q = (
                f"In `dms_counts.tsv`, filter to `input_reads >= 50`, compute WT-normalized fitness `f(v) = log2((sel/in)/(WT_sel/WT_in))`, "
                f"and compute additive epistasis `epsilon = f(A:B) - (f(A) + f(B))` for all retained double mutants. "
                f"What is the maximum positive epistasis value `epsilon`? Round to 3 decimal places."
            )
            return {"question": q, "ideal": _range_ideal(best_epi, 0.02, 0.02), "exact_value": round(best_epi, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# 10. Clinical Biomarker Biostats (AUROC/Youden, Confounder-Adjusted OR, Interaction)
# ==============================================================================
def gen_clinical_biomarker_ml(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: best biomarker AUROC, 1: confounder-adjusted logistic OR, 2: Mantel-Haenszel pooled OR across hospital sites

    n = {1: 180, 2: 280, 3: 400}[difficulty]
    age = rng.normal(60, 11, size=n).clip(28, 88)
    stage = rng.choice([1, 2, 3, 4], size=n, p=[0.22, 0.30, 0.28, 0.20])
    site = rng.choice(["Site_A", "Site_B", "Site_C", "Site_D"], size=n)
    # Biomarkers
    b1 = rng.normal(0, 1, size=n)
    b2 = rng.normal(0, 1, size=n) + 0.55 * (stage - 2.5)  # confounded with stage
    b3 = rng.normal(0, 1, size=n)
    b4 = rng.normal(0, 1, size=n)
    treat = rng.binomial(1, 0.5, size=n)

    logit = -1.6 + 0.03 * (age - 60) + 0.75 * (stage - 2) + 1.15 * b1 + 0.25 * b2 - 0.85 * treat
    prob = 1.0 / (1.0 + np.exp(-logit))
    outcome = rng.binomial(1, prob)

    df = pd.DataFrame({
        "patient_id": [f"PT_{i:04d}" for i in range(1, n + 1)],
        "site": site,
        "age": np.round(age, 1),
        "stage": stage,
        "treatment": treat,
        "biomarker_A": np.round(b1, 4),
        "biomarker_B": np.round(b2, 4),
        "biomarker_C": np.round(b3, 4),
        "biomarker_D": np.round(b4, 4),
        "relapse_1yr": outcome,
    })
    # Inject 4% missing values in biomarkers in d>=2
    if difficulty >= 2:
        for col in ["biomarker_A", "biomarker_B", "biomarker_C", "biomarker_D", "age"]:
            m = rng.random(n) < 0.03
            df.loc[m, col] = np.nan
    df.to_csv(out_dir / "clinical_cohort.csv", index=False)

    if subtask == 0:
        from sklearn.metrics import roc_auc_score
        aucs = {}
        for col in ["biomarker_A", "biomarker_B", "biomarker_C", "biomarker_D"]:
            sub = df[[col, "relapse_1yr"]].dropna()
            aucs[col] = float(roc_auc_score(sub["relapse_1yr"], sub[col]))
        best_b = max(aucs, key=lambda k: aucs[k])
        best_auc = aucs[best_b]
        q = (
            f"Evaluate the four candidate biomarkers (`biomarker_A..D`) in `clinical_cohort.csv` for predicting binary `relapse_1yr` (dropping missing values per biomarker). "
            f"Compute the univariate ROC-AUC for each biomarker assuming higher values indicate higher relapse risk. "
            f"What is the highest ROC-AUC achieved among the four biomarkers? Round to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(best_auc, 0.01, 0.004), "exact_value": round(best_auc, 5), "eval_mode": "range_verifier"}

    elif subtask == 1:
        import statsmodels.api as sm
        sub = df[["relapse_1yr", "biomarker_A", "age", "stage", "treatment"]].dropna()
        X = sm.add_constant(sub[["biomarker_A", "age", "stage", "treatment"]])
        fit = sm.Logit(sub["relapse_1yr"], X).fit(disp=False)
        adj_or = float(np.exp(fit.params["biomarker_A"]))
        q = (
            f"In `clinical_cohort.csv`, perform a complete-case multivariable logistic regression (unpenalized MLE, e.g. `statsmodels.Logit` or R `glm(..., family=binomial)`) "
            f"predicting `relapse_1yr` from `biomarker_A + age + stage + treatment` (treating `stage` as a numeric variable 1-4). "
            f"What is the confounder-adjusted odds ratio `exp(beta_biomarker_A)` per 1-unit increase in `biomarker_A`? Round to 3 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(adj_or, 0.025, 0.025), "exact_value": round(adj_or, 4), "eval_mode": "range_verifier"}

    else:
        # Mantel-Haenszel pooled odds ratio for treatment vs relapse_1yr stratified by site
        num, den = 0.0, 0.0
        for s_name, g in df.groupby("site"):
            a = int(((g["treatment"] == 1) & (g["relapse_1yr"] == 1)).sum())
            b = int(((g["treatment"] == 1) & (g["relapse_1yr"] == 0)).sum())
            c = int(((g["treatment"] == 0) & (g["relapse_1yr"] == 1)).sum())
            d = int(((g["treatment"] == 0) & (g["relapse_1yr"] == 0)).sum())
            tot = a + b + c + d
            num += (a * d) / tot
            den += (b * c) / tot
        mh_or = num / max(1e-9, den)
        q = (
            f"Using `clinical_cohort.csv`, compute the Cochran-Mantel-Haenszel pooled odds ratio for the association between `treatment == 1` (exposed) "
            f"and `relapse_1yr == 1` (event), stratified across the 4 clinical sites (`site`): "
            f"`OR_MH = sum_k(a_k * d_k / n_k) / sum_k(b_k * c_k / n_k)`. "
            f"Report `OR_MH` rounded to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(mh_or, 0.015, 0.008), "exact_value": round(mh_or, 5), "eval_mode": "range_verifier"}


# ==============================================================================
# 11. Epigenetics Bisulfite CpG Methylation DMR & Epigenetic Clock
# ==============================================================================
def gen_epigenetics_methylation_dmr(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: count significant hypermethylated CpG island sites, 1: epigenetic clock slope per decade, 2: contiguous DMR count

    n_cpg = {1: 80, 2: 140, 3: 200}[difficulty]
    n_per_grp = {1: 6, 2: 8, 3: 10}[difficulty]
    samples = [f"CTRL_{i:02d}" for i in range(1, n_per_grp + 1)] + [f"TUMOR_{i:02d}" for i in range(1, n_per_grp + 1)]
    ages = rng.integers(30, 82, size=len(samples))
    meta = pd.DataFrame({"sample_id": samples, "group": ["normal"] * n_per_grp + ["tumor"] * n_per_grp, "age": ages})
    meta.to_csv(out_dir / "meth_samples.csv", index=False)

    positions = np.cumsum(rng.integers(35, 220, size=n_cpg)) + 10000
    regions = ["CpG_island" if (i % 3 != 0) else "open_sea" for i in range(n_cpg)]
    cpg_ids = [f"cg{100000 + i}" for i in range(n_cpg)]

    # Inject true hypermethylated blocks (contiguous DMRs of 4-6 CpGs)
    dmr_starts = [10, 45, 72] if n_cpg >= 100 else [10, 42]
    hyper_idx = set()
    for st in dmr_starts:
        for k in range(5):
            if st + k < n_cpg:
                hyper_idx.add(st + k)
    clock_idx = 3  # strongly age-correlated CpG

    # Store read counts as "M/Cov" strings (realistic bismark/methylKit format!)
    rows = []
    beta_mat = np.full((n_cpg, len(samples)), np.nan)
    for i in range(n_cpg):
        base_b = float(rng.uniform(0.08, 0.25) if regions[i] == "CpG_island" else rng.uniform(0.55, 0.85))
        rec = {"cpg_id": cpg_ids[i], "chrom": "chr7", "pos": int(positions[i]), "region": regions[i]}
        for j, s in enumerate(samples):
            cov = int(rng.integers(15, 65))
            # Inject low coverage (<10 reads) on ~8% of cells
            if rng.random() < 0.08:
                cov = int(rng.integers(2, 9))
            b = base_b
            if i in hyper_idx and j >= n_per_grp:
                b = min(0.96, base_b + float(rng.uniform(0.30, 0.45)))
            if i == clock_idx:
                b = float(np.clip(0.10 + 0.0085 * ages[j] + rng.normal(0, 0.02), 0.02, 0.98))
            m_cnt = int(rng.binomial(cov, float(np.clip(b + rng.normal(0, 0.03), 0.01, 0.99))))
            rec[s] = f"{m_cnt}/{cov}"
            if cov >= 10:
                beta_mat[i, j] = m_cnt / cov
        rows.append(rec)
    pd.DataFrame(rows).to_csv(out_dir / "bisulfite_counts.tsv", sep="\t", index=False)

    # Exact reference computation on cov >= 10
    if subtask == 0:
        n_hit = 0
        for i in range(n_cpg):
            if regions[i] != "CpG_island":
                continue
            b_norm = beta_mat[i, :n_per_grp]
            b_tum = beta_mat[i, n_per_grp:]
            b_norm = b_norm[~np.isnan(b_norm)]
            b_tum = b_tum[~np.isnan(b_tum)]
            if len(b_norm) < 4 or len(b_tum) < 4:
                continue
            delta = float(b_tum.mean() - b_norm.mean())
            _, pv = stats.ttest_ind(b_tum, b_norm, equal_var=False)
            if delta >= 0.20 and pv < 0.01:
                n_hit += 1
        q = (
            f"Analyze the bisulfite sequencing CpG table `bisulfite_counts.tsv` (entries formatted as `methylated_reads/total_reads`) and `meth_samples.csv`. "
            f"Mask any sample-CpG entry with `total_reads < 10` as missing (`NaN`), and compute `beta = methylated_reads / total_reads` for valid entries. "
            f"Restrict to sites with `region == 'CpG_island'` having at least 4 valid `normal` samples and at least 4 valid `tumor` samples. "
            f"How many CpG island sites are significantly hypermethylated in tumor with `mean(tumor) - mean(normal) >= 0.20` AND two-sided Welch's t-test `p < 0.01`? "
            f"Submit only the integer count."
        )
        return {"question": q, "ideal": str(n_hit), "exact_value": n_hit, "eval_mode": "str_verifier"}

    elif subtask == 1:
        # Epigenetic clock: CpG with highest |Pearson r| with age (using cov >= 10, >= 80% valid samples); report OLS slope per 10 years!
        best_r, best_slope10 = -1.0, 0.0
        for i in range(n_cpg):
            b = beta_mat[i]
            ok = ~np.isnan(b)
            if ok.sum() < int(0.8 * len(samples)):
                continue
            res = stats.linregress(ages[ok], b[ok])
            if abs(res.rvalue) > best_r:
                best_r = abs(res.rvalue)
                best_slope10 = float(res.slope * 10.0)
        q = (
            f"Using `bisulfite_counts.tsv` (`methylated/total` format) and `meth_samples.csv`: "
            f"treat entries with `total_reads < 10` as missing and compute `beta = methylated / total`. "
            f"Among CpG sites valid in at least 80% of all samples, find the single CpG site with the strongest linear correlation (`|Pearson r|`) with `age`. "
            f"What is its OLS regression slope in beta-value change per 10 years of age (`10 * slope`)? Round to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(best_slope10, 0.025, 0.005), "exact_value": round(best_slope10, 5), "eval_mode": "range_verifier"}

    else:
        # Subtask 2: Count contiguous DMR blocks (>= 3 consecutive CpGs in genomic order with mean(tumor)-mean(normal) >= 0.20)
        deltas = []
        for i in range(n_cpg):
            bn = beta_mat[i, :n_per_grp]
            bt = beta_mat[i, n_per_grp:]
            bn, bt = bn[~np.isnan(bn)], bt[~np.isnan(bt)]
            deltas.append(float(bt.mean() - bn.mean()) if (len(bn) >= 3 and len(bt) >= 3) else 0.0)
        dmr_cnt = 0
        run = 0
        for d in deltas:
            if d >= 0.20:
                run += 1
            else:
                if run >= 3:
                    dmr_cnt += 1
                run = 0
        if run >= 3:
            dmr_cnt += 1
        q = (
            f"From `bisulfite_counts.tsv` (`methylated/total`) and `meth_samples.csv`, mask entries with `total_reads < 10` and compute `beta = methylated / total`. "
            f"Sort CpG sites by genomic `pos`, and compute `delta_beta = mean(tumor) - mean(normal)` (setting sites with `< 3` valid values in either group to 0). "
            f"Define a hypermethylated DMR as a maximal contiguous run of at least 3 consecutive CpG sites in the table each having `delta_beta >= 0.20`. "
            f"How many such hypermethylated DMRs exist? Submit only the integer count."
        )
        return {"question": q, "ideal": str(dmr_cnt), "exact_value": dmr_cnt, "eval_mode": "str_verifier"}


# ==============================================================================
# 12. Tumor WGS Copy-Number Variation (GC-Norm Log2R, FGA, Purity-Adjusted CN)
# ==============================================================================
def gen_wgs_cnv_structural(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    subtask = seed % 3  # 0: GC-normalized log2R of target oncogene, 1: Fraction of Genome Altered (FGA), 2: purity-adjusted absolute CN

    chroms = ["chr1", "chr3", "chr7", "chr8", "chr17"]
    bins_per_chr = {1: 30, 2: 50, 3: 70}[difficulty]
    bin_size = 50000
    rows = []
    # Pick an amplified locus (e.g., MYC/EGFR/ERBB2) and a deleted locus
    amp_chr, amp_b0, amp_b1 = "chr8", 10, 16
    del_chr, del_b0, del_b1 = "chr17", 14, 21
    purity = float(rng.uniform(0.45, 0.80))
    amp_true_cn = int(rng.choice([5, 6, 7, 8]))

    # Strong GC bias in tumor vs normal so naive unnormalized ratio is biased!
    tum_depth_mult = float(rng.uniform(1.25, 1.85))
    for ch in chroms:
        for b in range(bins_per_chr):
            st = b * bin_size + 1
            en = (b + 1) * bin_size
            gc = float(np.clip(rng.normal(0.45, 0.08), 0.25, 0.68))
            mapp = float(rng.uniform(0.20, 0.55) if (b < 2 or b >= bins_per_chr - 2) else rng.uniform(0.82, 0.99))
            cn = 2.0
            if ch == amp_chr and amp_b0 <= b <= amp_b1:
                cn = float(amp_true_cn)
            elif ch == del_chr and del_b0 <= b <= del_b1:
                cn = 0.0
            eff_cn = purity * cn + (1.0 - purity) * 2.0
            ratio_true = eff_cn / 2.0

            # GC curve differs between tumor & normal in d >= 2
            gc_eff_n = 1.0 - 1.2 * (gc - 0.45) ** 2
            gc_eff_t = (1.0 + 0.9 * (gc - 0.45) - 1.5 * (gc - 0.45) ** 2) if difficulty >= 2 else gc_eff_n
            n_reads = int(rng.poisson(max(50.0, 900.0 * gc_eff_n * mapp)))
            t_reads = int(rng.poisson(max(50.0, 900.0 * tum_depth_mult * gc_eff_t * mapp * ratio_true)))
            rows.append({
                "chrom": ch, "start": st, "end": en,
                "gc_frac": round(gc, 4), "mappability": round(mapp, 3),
                "normal_reads": n_reads, "tumor_reads": t_reads,
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "wgs_cnv_bins.tsv", sep="\t", index=False)

    # Filter mappability >= 0.70, compute library-normalized raw log2R, then median-center within 5% GC deciles/bins if d>=2
    df_c = df[df["mappability"] >= 0.70].copy()
    t_norm = df_c["tumor_reads"] / df_c["tumor_reads"].sum()
    n_norm = df_c["normal_reads"] / df_c["normal_reads"].sum()
    df_c["raw_log2r"] = np.log2(t_norm / n_norm)
    if difficulty >= 2:
        # Linear regression GC-bias detrending: subtract predicted GC trend on raw_log2r
        slope, intercept, _, _, _ = stats.linregress(df_c["gc_frac"], df_c["raw_log2r"])
        df_c["log2r"] = df_c["raw_log2r"] - (slope * df_c["gc_frac"] + intercept)
    else:
        df_c["log2r"] = df_c["raw_log2r"] - df_c["raw_log2r"].median()

    if subtask == 0:
        # Mean corrected log2R across the chr8 amplified gene locus
        g_st, g_en = amp_b0 * bin_size + 1, (amp_b1 + 1) * bin_size
        locus = df_c[(df_c["chrom"] == amp_chr) & (df_c["start"] >= g_st) & (df_c["end"] <= g_en)]
        val = float(locus["log2r"].mean())
        gc_instr = (
            "fit an OLS linear regression `raw_log2R ~ gc_frac` across all retained bins and take the residual `log2R = raw_log2R - (slope * gc_frac + intercept)` to remove GC bias"
            if difficulty >= 2
            else "median-center `log2R = raw_log2R - median(raw_log2R)`"
        )
        q = (
            f"Analyze the tumor/normal WGS read-depth bins in `wgs_cnv_bins.tsv`. "
            f"(1) Filter out low-mappability bins with `mappability < 0.70`. "
            f"(2) Library-normalize `tumor_reads` and `normal_reads` by their respective total counts across retained bins, and compute `raw_log2R = log2(tumor_frac / normal_frac)`. "
            f"(3) Apply GC-bias / baseline correction: {gc_instr}. "
            f"What is the mean corrected `log2R` across the oncogene locus `{amp_chr}:{g_st}-{g_en}`? Round to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(val, 0.025, 0.015), "exact_value": round(val, 5), "eval_mode": "range_verifier"}

    elif subtask == 1:
        # Fraction of Genome Altered (FGA): fraction of retained bins with |log2R| >= 0.30
        fga = float((df_c["log2r"].abs() >= 0.30).mean())
        gc_instr = (
            "detrend linear GC bias via OLS residuals (`raw_log2R - (slope*gc_frac + intercept)`)"
            if difficulty >= 2
            else "median-center `raw_log2R`"
        )
        q = (
            f"Using `wgs_cnv_bins.tsv`: keep bins with `mappability >= 0.70`, normalize tumor and normal reads to fractions of their retained totals, "
            f"compute `raw_log2R = log2(tumor_frac / normal_frac)`, and {gc_instr} to get `log2R`. "
            f"Compute the Fraction of Genome Altered (`FGA`), defined as the proportion of retained bins with `|log2R| >= 0.30` (a number between 0 and 1). "
            f"Report rounded to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(fga, 0.03, 0.01), "exact_value": round(fga, 5), "eval_mode": "range_verifier"}

    else:
        # Subtask 2: Purity-adjusted absolute copy number at amplified locus:
        # 2^log2R = (purity * CN + (1 - purity) * 2) / 2  =>  CN = (2 * 2^log2R - 2 * (1 - purity)) / purity
        g_st, g_en = amp_b0 * bin_size + 1, (amp_b1 + 1) * bin_size
        locus = df_c[(df_c["chrom"] == amp_chr) & (df_c["start"] >= g_st) & (df_c["end"] <= g_en)]
        mean_l2r = float(locus["log2r"].mean())
        # Note: normalize against diploid baseline median of non-altered bins (|log2r| < 0.25)
        dip_med = float(df_c[df_c["log2r"].abs() < 0.25]["log2r"].median())
        rel_r = 2.0 ** (mean_l2r - dip_med)
        est_cn = (2.0 * rel_r - 2.0 * (1.0 - purity)) / purity
        gc_instr = (
            "detrend linear GC bias via OLS residuals (`raw_log2R - (slope*gc_frac + intercept)`)"
            if difficulty >= 2
            else "median-center `raw_log2R`"
        )
        q = (
            f"Analyze `wgs_cnv_bins.tsv` for a diploid-baseline tumor sample with known tumor purity `p = {purity:.3f}`. "
            f"(1) Keep bins with `mappability >= 0.70`, compute library-normalized `raw_log2R = log2(tumor_frac / normal_frac)`, and {gc_instr} to obtain `log2R`. "
            f"(2) Shift `log2R` by subtracting the median `log2R` of neutral bins (`|log2R| < 0.25`). "
            f"(3) Compute the mean shifted `log2R` across `{amp_chr}:{g_st}-{g_en}` and solve for absolute tumor copy number `CN` using `2^log2R = (p * CN + (1 - p) * 2) / 2`. "
            f"Report the estimated absolute copy number `CN` rounded to 2 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(est_cn, 0.05, 0.20), "exact_value": round(est_cn, 3), "eval_mode": "range_verifier"}


PART2_GENERATORS = {
    "chipseq_atac_peaks": gen_chipseq_atac_peaks,
    "enzyme_kinetics_metabolomics": gen_enzyme_kinetics_metabolomics,
    "protein_msa_evolution": gen_protein_msa_evolution,
    "clinical_biomarker_ml": gen_clinical_biomarker_ml,
    "epigenetics_methylation_dmr": gen_epigenetics_methylation_dmr,
    "wgs_cnv_structural": gen_wgs_cnv_structural,
}
