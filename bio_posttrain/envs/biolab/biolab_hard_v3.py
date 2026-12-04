"""
BioLab Hard Research Capsules v3 (10 brand-new PhD-level multi-file computational biology domains)
specifically designed to hit Gemma 4 26B-A4B's ~50% (3/8-5/8) GRPO sweet spot!

Domains:
  1. capsule_splice_psi_rnaseq         : Alternative splicing PSI (exon inclusion vs skip reads + length norm + ΔPSI BH-FDR)
  2. capsule_spatial_moran_i           : Spatial transcriptomics k-NN Moran's I spatial autocorrelation (top SVG)
  3. capsule_hic_tad_insulation        : 3D genomics Hi-C O/E distance normalization + sliding TAD insulation boundary
  4. capsule_pharmacokinetics_nca      : Clinical PK Non-Compartmental Analysis (LLOQ filter, trapezoidal AUC_0_inf, CL/F)
  5. capsule_flow_cytometry_gating     : Multi-parameter FACS sequential gating (singlets -> live -> CD3+CD8+ -> PD1+TIM3+)
  6. capsule_structural_pdb_interface  : 3D PDB complex heavy-atom distance (<=4.5 A) interface vs buried ΔΔG
  7. capsule_clonal_vaf_phylogeny      : Multi-region tumor CCF = VAF*(p*CN+(1-p)*2)/p truncal vs subclonal classification
  8. capsule_eqtl_cis_mapping          : Multi-file cis-eQTL (±250kb strand-aware TSS + PC1/PEER1 OLS + Bonferroni eGenes)
  9. capsule_lipidomics_pathway_ratio  : Clinical LC-MS lipidomics TIC+IS norm + Cer/SM ratio + age/BMI logistic OR
 10. capsule_epistasis_landscape       : 4-locus combinatorial protein fitness landscape (reciprocal sign epistasis & Walsh-Hadamard)

100% synthetic, contamination-free, deterministic exact verifiers.
"""

import gzip
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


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


def _range_ideal(val: float, rel_tol: float = 0.02, abs_tol: float = 0.008) -> str:
    tol = max(abs(val) * rel_tol, abs_tol)
    return str((round(val - tol, 6), round(val + tol, 6)))


# ==============================================================================
# 1. Alternative Splicing PSI (rMATS-style length-normalized PSI & ΔPSI)
# ==============================================================================
def gen_capsule_splice_psi_rnaseq(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "splicing").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    n_events = {1: 55, 2: 85, 3: 120}[difficulty]
    n_rep = 5
    samples = [f"WT_{i}" for i in range(1, n_rep + 1)] + [f"MUT_{i}" for i in range(1, n_rep + 1)]
    sig_events = set(rng.choice(range(n_events), size=10 + difficulty * 2, replace=False))

    rows = []
    for ev in range(1, n_events + 1):
        eid = f"SE_{ev:04d}"
        inc_len = int(rng.integers(140, 320))
        skip_len = int(rng.integers(70, 120))
        base_psi = float(rng.uniform(0.25, 0.75))
        dpsi = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.24, 0.42)) if (ev - 1) in sig_events else 0.0
        low_cov = rng.random() < 0.14
        rec = {"event_id": eid, "gene": f"SF_G{ev:03d}", "inc_form_len": inc_len, "skip_form_len": skip_len}
        for s in samples:
            psi = float(np.clip(base_psi + (dpsi if "MUT" in s else 0.0) + rng.normal(0, 0.03), 0.02, 0.98))
            tot_r = int(rng.integers(6, 17)) if low_cov else int(rng.integers(35, 160))
            # Solve I/inc_len / (I/inc_len + S/skip_len) = psi => I / S = (psi/(1-psi))*(inc_len/skip_len)
            ratio = (psi / (1.0 - psi)) * (inc_len / skip_len)
            p_inc = ratio / (1.0 + ratio)
            ijc = int(rng.binomial(tot_r, p_inc))
            sjc = tot_r - ijc
            rec[s] = f"{ijc},{sjc}"
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "splicing" / "skipped_exons_counts.tsv", sep="\t", index=False)

    (out_dir / "docs" / "splicing_protocol.txt").write_text(
        "Alternative Splicing PSI Analysis Protocol (rMATS Length-Normalized)\n"
        "====================================================================\n"
        "1. In `splicing/skipped_exons_counts.tsv`, each sample cell is `IJC,SJC` (Inclusion Junction Count, Skipping Junction Count).\n"
        "2. Compute length-normalized PSI for each sample: `PSI = (IJC / inc_form_len) / ((IJC / inc_form_len) + (SJC / skip_form_len))`.\n"
        "3. Coverage QC: Mask any sample-event entry with `IJC + SJC < 20` as missing (`NaN`).\n"
        "4. Retain only events with at least 4 valid `WT` samples AND at least 4 valid `MUT` samples.\n"
        "5. For each retained event, compute `delta_PSI = mean(MUT) - mean(WT)` and two-sided Welch's t-test (`equal_var=False`), then Benjamini-Hochberg FDR across all retained events.\n"
        "6. Count significantly differentially spliced events with `BH_FDR < 0.05` AND `|delta_PSI| >= 0.15`.\n"
    )

    # Exact reference
    dpsis, pvals = [], []
    for _, r in df.iterrows():
        il, sl = float(r["inc_form_len"]), float(r["skip_form_len"])
        wt_v, mut_v = [], []
        for s in samples:
            ijc, sjc = map(int, str(r[s]).split(","))
            if ijc + sjc < 20:
                continue
            psi = (ijc / il) / ((ijc / il) + (sjc / sl))
            (mut_v if "MUT" in s else wt_v).append(psi)
        if len(wt_v) >= 4 and len(mut_v) >= 4:
            dpsis.append(float(np.mean(mut_v) - np.mean(wt_v)))
            _, pv = stats.ttest_ind(mut_v, wt_v, equal_var=False)
            pvals.append(1.0 if np.isnan(pv) else float(pv))
    fdrs = _bh_fdr(np.array(pvals))
    n_sig = int(np.sum((fdrs < 0.05) & (np.abs(dpsis) >= 0.15)))

    q = (
        "Inspect the alternative splicing study (`splicing/` and `docs/`). "
        "Compute length-normalized Percent Spliced In (PSI) values, apply the read-depth QC filter, "
        "and run differential splicing testing (`MUT` vs `WT`). "
        "How many exon-skipping events are significantly differentially spliced? Submit only the integer count."
    )
    return {"question": q, "ideal": str(n_sig), "exact_value": n_sig, "eval_mode": "str_verifier"}


# ==============================================================================
# 2. Spatial Transcriptomics Moran's I Spatial Autocorrelation
# ==============================================================================
def gen_capsule_spatial_moran_i(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "spatial").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    # 12x12 hexagonal/grid tissue spots (some outside tissue `in_tissue == 0`!)
    gx, gy = 12, 12
    spots, xs, ys, in_tis = [], [], [], []
    idx = 0
    for ix in range(gx):
        for iy in range(gy):
            idx += 1
            x = ix * 100.0 + (50.0 if iy % 2 else 0.0) + rng.normal(0, 4.0)
            y = iy * 86.6 + rng.normal(0, 4.0)
            dist_c = math.hypot(x - 575.0, y - 475.0)
            in_t = 1 if dist_c <= 460.0 else 0
            spots.append(f"SPOT_{idx:03d}")
            xs.append(round(x, 2))
            ys.append(round(y, 2))
            in_tis.append(in_t)

    coord_df = pd.DataFrame({"spot_id": spots, "x_um": xs, "y_um": ys, "in_tissue": in_tis})
    coord_df.to_csv(out_dir / "spatial" / "tissue_positions.csv", index=False)

    n_genes = {1: 25, 2: 40, 3: 55}[difficulty]
    genes = [f"SPG_{i:03d}" for i in range(1, n_genes + 1)]
    svg_idx = int(rng.integers(3, n_genes - 3))
    mat = np.zeros((len(spots), n_genes), dtype=int)
    for s_i in range(len(spots)):
        depth = rng.uniform(0.6, 1.8)
        for g_j in range(n_genes):
            if g_j == svg_idx:
                # Strong spatial gradient across tissue!
                grad = 1.0 + 4.5 * (1.0 / (1.0 + math.exp(-(xs[s_i] - 550.0) / 110.0)))
                mu = 8.0 * depth * grad
            elif g_j == (svg_idx + 1) % n_genes:
                grad = 1.0 + 2.0 * (1.0 / (1.0 + math.exp(-(ys[s_i] - 460.0) / 140.0)))
                mu = 8.0 * depth * grad
            else:
                mu = rng.uniform(5.0, 22.0) * depth
            mat[s_i, g_j] = int(rng.poisson(max(1.0, mu)))

    cnt_df = pd.DataFrame(mat, columns=genes)
    cnt_df.insert(0, "spot_id", spots)
    cnt_df.to_csv(out_dir / "spatial" / "spot_counts.tsv", sep="\t", index=False)

    k_nn = {1: 4, 2: 6, 3: 8}[difficulty]
    (out_dir / "docs" / "README_spatial.txt").write_text(
        f"Spatial Transcriptomics SVG Analysis Protocol\n"
        f"=============================================\n"
        f"1. Restrict strictly to `in_tissue == 1` spots from `spatial/tissue_positions.csv`.\n"
        f"2. Normalize each in-tissue spot's expression to `log2(CP10k + 1)` where `CP10k = count / spot_total_counts * 10000`.\n"
        f"3. Build a binary directed k-nearest-neighbor spatial weight matrix W (`k = {k_nn}`, Euclidean distance on `(x_um, y_um)`, excluding self): `W_ij = 1` if spot `j` is among spot `i`'s {k_nn} nearest in-tissue neighbors, else `0`.\n"
        f"4. Compute global Moran's I for each gene:\n"
        f"   `I = (N / S0) * (sum_i sum_j W_ij * (x_i - x_bar) * (x_j - x_bar)) / sum_i (x_i - x_bar)^2`, where `S0 = sum_i sum_j W_ij`.\n"
        f"5. Report the maximum Moran's I achieved by the top spatially variable gene (rounded to 4 decimal places).\n"
    )

    # Exact reference
    sub_c = coord_df[coord_df["in_tissue"] == 1].reset_index(drop=True)
    m = sub_c.merge(cnt_df, on="spot_id")
    X_pos = m[["x_um", "y_um"]].values
    N = len(X_pos)
    dists = np.sqrt(((X_pos[:, None, :] - X_pos[None, :, :]) ** 2).sum(axis=-1))
    np.fill_diagonal(dists, np.inf)
    W = np.zeros((N, N), dtype=float)
    for i in range(N):
        nn_idx = np.argsort(dists[i])[:k_nn]
        W[i, nn_idx] = 1.0
    S0 = float(W.sum())

    raw = m[genes].values.astype(float)
    norm = np.log2(raw / raw.sum(axis=1, keepdims=True) * 1e4 + 1.0)
    best_I = -10.0
    for j in range(len(genes)):
        x = norm[:, j]
        xc = x - x.mean()
        den = float(np.sum(xc * xc))
        if den <= 1e-12:
            continue
        num = float(xc @ W @ xc)
        I_val = (N / S0) * (num / den)
        if I_val > best_I:
            best_I = I_val

    q = (
        "Inspect the spatial transcriptomics capsule (`spatial/` and `docs/`). "
        "Filter to in-tissue spots, normalize spot counts, construct the k-NN spatial weight matrix, "
        "and compute global Moran's I across all genes. What is the Moran's I value of the top spatially variable gene? "
        "Report rounded to 4 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(best_I, 0.015, 0.005), "exact_value": round(best_I, 5), "eval_mode": "range_verifier"}


# ==============================================================================
# 3. 3D Genomics Hi-C Distance-Normalized O/E & TAD Insulation Boundary
# ==============================================================================
def gen_capsule_hic_tad_insulation(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "hic").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    n_bins = {1: 48, 2: 64, 3: 80}[difficulty]
    win = {1: 5, 2: 6, 3: 8}[difficulty]
    # Plant 2 TAD boundaries (sharp drop in cross-boundary contacts!)
    b1 = int(rng.integers(win + 6, n_bins // 2 - 2))
    b2 = int(rng.integers(n_bins // 2 + 4, n_bins - win - 6))
    strong_b = b1 if (seed % 2 == 0) else b2

    mat = np.zeros((n_bins, n_bins), dtype=float)
    for i in range(n_bins):
        for j in range(i, n_bins):
            d = j - i
            base = 400.0 / ((d + 1.0) ** 1.05)
            # Cross-boundary insulation drop
            if (i < b1 <= j):
                base *= (0.18 if b1 == strong_b else 0.42)
            if (i < b2 <= j):
                base *= (0.18 if b2 == strong_b else 0.42)
            val = float(rng.poisson(max(1.0, base)))
            mat[i, j] = mat[j, i] = val

    bin_names = [f"BIN_{i:03d}" for i in range(n_bins)]
    df = pd.DataFrame(mat.astype(int), index=bin_names, columns=bin_names)
    df.index.name = "bin_id"
    df.to_csv(out_dir / "hic" / "chr10_50kb_contacts.tsv", sep="\t")

    (out_dir / "docs" / "hic_protocol.txt").write_text(
        f"Hi-C TAD Insulation Boundary Protocol (Crane et al.)\n"
        f"====================================================\n"
        f"1. Load the symmetric {n_bins}x{n_bins} Hi-C contact matrix `hic/chr10_50kb_contacts.tsv`.\n"
        f"2. Compute Observed/Expected (O/E) distance normalization: for each genomic distance diagonal `d = |i - j|`, "
        f"compute `E(d) = mean` of all matrix entries at distance `d`, then `OE[i, j] = C[i, j] / E(|i - j|)`.\n"
        f"3. For each interior bin index `b` in `[{win}, {n_bins - win - 1}]` (0-based), compute the raw insulation score as the mean of the "
        f"`{win} x {win}` off-diagonal square crossing bin `b`: `raw_ins(b) = mean(OE[b - {win} : b, b : b + {win}])`.\n"
        f"4. Compute log2 normalized insulation score: `ins_score(b) = log2(raw_ins(b) / mean_all_interior(raw_ins))`.\n"
        f"5. Find the strongest TAD boundary bin (most negative `ins_score(b)`).\n"
    )

    # Exact reference
    oe = np.zeros_like(mat)
    for d in range(n_bins):
        diag_vals = [mat[i, i + d] for i in range(n_bins - d)]
        ed = float(np.mean(diag_vals))
        for i in range(n_bins - d):
            v = mat[i, i + d] / max(1e-9, ed)
            oe[i, i + d] = oe[i + d, i] = v
    raw_ins = {}
    for b in range(win, n_bins - win):
        sq = oe[b - win : b, b : b + win]
        raw_ins[b] = float(sq.mean())
    m_all = float(np.mean(list(raw_ins.values())))
    log_ins = {b: math.log2(v / m_all) for b, v in raw_ins.items()}
    best_b = min(log_ins, key=lambda k: log_ins[k])
    best_val = log_ins[best_b]

    if seed % 2 == 0:
        q = (
            "Explore the 3D genomics Hi-C capsule (`hic/` and `docs/`). "
            "Compute distance-normalized Observed/Expected contacts and the log2 sliding-window TAD insulation score across interior bins. "
            "What is the most negative `ins_score` value (at the strongest TAD boundary)? Round to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(best_val, 0.02, 0.01), "exact_value": round(best_val, 5), "eval_mode": "range_verifier"}
    else:
        q = (
            "Explore the 3D genomics Hi-C capsule (`hic/` and `docs/`). "
            "Apply distance O/E normalization and compute the log2 TAD insulation score across interior bins as documented. "
            "Which `bin_id` (e.g., `BIN_021`) is the strongest TAD boundary (lowest insulation score)? Submit only the `bin_id`."
        )
        return {"question": q, "ideal": bin_names[best_b], "exact_value": bin_names[best_b], "eval_mode": "str_verifier"}


# ==============================================================================
# 4. Clinical Pharmacokinetics Non-Compartmental Analysis (NCA: AUC_0_inf & CL/F)
# ==============================================================================
def gen_capsule_pharmacokinetics_nca(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "pk").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    times = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 36.0, 48.0])
    dose_mg = 100.0
    lloq = 0.50  # ng/mL
    n_per_grp = {1: 8, 2: 12, 3: 16}[difficulty]

    meta_rows, pk_rows = [], []
    for grp in ["Normal_Metabolizer", "Poor_Metabolizer"]:
        for i in range(1, n_per_grp + 1):
            sid = f"PK_{grp[:2]}_{i:02d}"
            # 1-compartment oral PK: C(t) = A * (exp(-ke*t) - exp(-ka*t))
            ka = float(rng.uniform(1.2, 2.2))
            ke = float(rng.uniform(0.08, 0.13) if grp == "Normal_Metabolizer" else rng.uniform(0.032, 0.055))
            vd = float(rng.uniform(45.0, 75.0))  # L -> dose_mg*1000 ug / L = ng/mL
            A = (dose_mg * 1000.0 * ka) / (vd * (ka - ke))
            meta_rows.append({"subject_id": sid, "cyp2d6_phenotype": grp, "dose_mg": dose_mg})
            for t in times:
                c = 0.0 if t == 0.0 else A * (math.exp(-ke * t) - math.exp(-ka * t)) * rng.normal(1.0, 0.04)
                c_str = "BLQ" if (t > 0.0 and c < lloq) else (0.0 if t == 0.0 else round(c, 3))
                pk_rows.append({"subject_id": sid, "time_h": t, "conc_ng_mL": c_str})

    pd.DataFrame(meta_rows).to_csv(out_dir / "pk" / "subject_phenotypes.csv", index=False)
    pd.DataFrame(pk_rows).to_csv(out_dir / "pk" / "plasma_concentrations.csv", index=False)

    (out_dir / "docs" / "nca_protocol.txt").write_text(
        f"Pharmacokinetics Non-Compartmental Analysis (NCA) Protocol\n"
        f"==========================================================\n"
        f"1. Dose = {dose_mg} mg oral (100,000 ug = 100,000,000 ng; note: `Dose_ng / (AUC_ng_h_mL * 1000)` gives `CL/F` in L/h, i.e. `CL_F_L_h = (dose_mg * 1000.0) / AUC_0_inf` when AUC is in ng*h/mL? CHECK UNITS: 1 mg = 1e6 ng, 1 L = 1000 mL -> `Dose_ng / AUC_ng_h_mL` is in mL/h -> divide by 1000 -> `CL/F (L/h) = (dose_mg * 1000.0) / AUC_0_inf`!).\n"
        f"2. Handling BLQ: Keep `time_h == 0` as `0.0`. Drop all post-dose `BLQ` observations (do not include them in AUC or terminal slope).\n"
        f"3. Compute `AUC_last` using the linear trapezoidal rule from `t = 0` to the last quantifiable timepoint `t_last`.\n"
        f"4. Terminal elimination rate constant `lambda_z`: Fit OLS `ln(C) ~ time_h` on the LAST 3 quantifiable timepoints for each subject; `lambda_z = -slope`.\n"
        f"5. Extrapolate `AUC_0_inf = AUC_last + C_last / lambda_z` and compute oral clearance `CL_F = (dose_mg * 1000.0) / AUC_0_inf` (in L/h).\n"
        f"6. Report the ratio of geometric mean `AUC_0_inf` in `Poor_Metabolizer` vs `Normal_Metabolizer` (`GMR = exp(mean(ln(AUC_PM)) - mean(ln(AUC_NM)))`).\n"
    )

    # Exact reference
    pk_df = pd.DataFrame(pk_rows)
    meta_df = pd.DataFrame(meta_rows)
    aucs = {"Normal_Metabolizer": [], "Poor_Metabolizer": []}
    for _, mr in meta_df.iterrows():
        sid = mr["subject_id"]
        sub = pk_df[pk_df["subject_id"] == sid].copy()
        sub = sub[sub["conc_ng_mL"] != "BLQ"].copy()
        sub["c"] = sub["conc_ng_mL"].astype(float)
        sub = sub.sort_values("time_h")
        ts = sub["time_h"].values
        cs = sub["c"].values
        auc_last = float(np.trapezoid(cs, ts)) if hasattr(np, "trapezoid") else float(np.trapz(cs, ts))
        # Last 3 quantifiable (>0) points
        pos_sub = sub[sub["c"] > 0].tail(3)
        slope = float(stats.linregress(pos_sub["time_h"].values, np.log(pos_sub["c"].values)).slope)
        lam_z = -slope
        auc_inf = auc_last + float(pos_sub["c"].iloc[-1]) / lam_z
        aucs[mr["cyp2d6_phenotype"]].append(auc_inf)

    gmr = float(math.exp(np.mean(np.log(aucs["Poor_Metabolizer"])) - np.mean(np.log(aucs["Normal_Metabolizer"]))))
    q = (
        "Inspect the clinical pharmacokinetics capsule (`pk/` and `docs/`). "
        "Perform Non-Compartmental Analysis (NCA) for every subject (BLQ handling, linear trapezoidal AUC_last, terminal 3-point log-linear extrapolation to AUC_0_inf). "
        "What is the geometric mean ratio `GMR = Geomean(AUC_0_inf, Poor_Metabolizer) / Geomean(AUC_0_inf, Normal_Metabolizer)`? "
        "Report rounded to 3 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(gmr, 0.02, 0.02), "exact_value": round(gmr, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# 5. Flow Cytometry Sequential Gating & Exhausted CD8 T-Cell Fraction
# ==============================================================================
def gen_capsule_flow_cytometry_gating(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "facs").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    n_pat = {1: 8, 2: 12, 3: 16}[difficulty]
    ev_per_pat = {1: 250, 2: 350, 3: 450}[difficulty]
    rows = []
    meta_rows = []
    exh_by_grp = {"Responder": [], "NonResponder": []}

    for i in range(1, n_pat + 1):
        pid = f"FACS_{i:02d}"
        grp = "Responder" if i <= n_pat // 2 else "NonResponder"
        meta_rows.append({"patient_id": pid, "clinical_response": grp})
        n_cd8, n_exh = 0, 0
        p_exh_true = float(rng.uniform(0.14, 0.28) if grp == "Responder" else rng.uniform(0.45, 0.68))

        for _ in range(ev_per_pat):
            # 12% doublets (FSC_A / FSC_H > 1.30), 15% dead cells (LiveDead >= 2000)
            is_dbl = rng.random() < 0.12
            fsc_h = float(rng.uniform(40000, 120000))
            fsc_a = fsc_h * (float(rng.uniform(1.38, 1.85)) if is_dbl else float(rng.uniform(0.92, 1.22)))
            is_dead = rng.random() < 0.15
            ld = float(rng.uniform(2500, 12000) if is_dead else rng.uniform(50, 1600))
            is_cd3 = rng.random() < 0.65
            cd3 = float(rng.uniform(1800, 9000) if is_cd3 else rng.uniform(20, 900))
            is_cd8 = is_cd3 and (rng.random() < 0.45)
            cd8 = float(rng.uniform(1600, 8500) if is_cd8 else rng.uniform(20, 800))
            cd4 = float(rng.uniform(1600, 8500) if (is_cd3 and not is_cd8) else rng.uniform(20, 800))
            is_exh = is_cd8 and (rng.random() < p_exh_true)
            pd1 = float(rng.uniform(1400, 8000) if (is_exh or rng.random() < 0.15) else rng.uniform(20, 900))
            tim3 = float(rng.uniform(1400, 8000) if (is_exh or rng.random() < 0.10) else rng.uniform(20, 900))
            rows.append({
                "patient_id": pid, "FSC_A": round(fsc_a, 1), "FSC_H": round(fsc_h, 1),
                "LiveDead": round(ld, 1), "CD3": round(cd3, 1), "CD4": round(cd4, 1),
                "CD8": round(cd8, 1), "PD1": round(pd1, 1), "TIM3": round(tim3, 1),
            })
            # Exact gating check
            if (0.85 <= fsc_a / fsc_h <= 1.30) and (ld < 2000.0) and (cd3 >= 1200.0) and (cd8 >= 1200.0) and (cd4 < 1200.0):
                n_cd8 += 1
                if pd1 >= 1200.0 and tim3 >= 1200.0:
                    n_exh += 1
        exh_by_grp[grp].append(100.0 * n_exh / max(1, n_cd8))

    df = pd.DataFrame(rows)
    with gzip.open(out_dir / "facs" / "fcs_events.csv.gz", "wt") as gz:
        df.to_csv(gz, index=False)
    pd.DataFrame(meta_rows).to_csv(out_dir / "facs" / "patient_groups.csv", index=False)

    (out_dir / "docs" / "gating_hierarchy.md").write_text(
        "# Flow Cytometry Sequential Gating Hierarchy\n\n"
        "Apply the following sequential gates per patient on `facs/fcs_events.csv.gz`:\n"
        "1. **Singlets**: `0.85 <= FSC_A / FSC_H <= 1.30`\n"
        "2. **Live cells**: `LiveDead < 2000`\n"
        "3. **T cells (CD3+)**: `CD3 >= 1200`\n"
        "4. **Pure CD8+ T cells**: `CD8 >= 1200` AND `CD4 < 1200` (exclude CD4+CD8+ double-positives)\n"
        "5. **Exhausted CD8+ T cells**: `PD1 >= 1200` AND `TIM3 >= 1200`.\n"
        "6. Compute each patient's exhausted fraction `%Exhausted = 100 * count(PD1+TIM3+ CD8+) / count(Pure CD8+)`.\n"
        "7. Report the difference in group means `mean(%Exhausted, NonResponder) - mean(%Exhausted, Responder)` in percentage points.\n"
    )

    diff_pp = float(np.mean(exh_by_grp["NonResponder"]) - np.mean(exh_by_grp["Responder"]))
    q = (
        "Inspect the multi-parameter flow cytometry capsule (`facs/` and `docs/`). "
        "Apply the full sequential gating hierarchy to `fcs_events.csv.gz` to compute each patient's `%Exhausted` (`PD1+TIM3+`) fraction of pure `CD8+` T cells. "
        "What is the difference in mean `%Exhausted` (`mean(NonResponder) - mean(Responder)`, in percentage points)? Round to 2 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(diff_pp, 0.02, 0.25), "exact_value": round(diff_pp, 3), "eval_mode": "range_verifier"}


# ==============================================================================
# 6. 3D Structural Biology PDB Interface Contact & Alanine-Scan ΔΔG Capsule
# ==============================================================================
def gen_capsule_structural_pdb_interface(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "structure").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    # Generate realistic PDB ATOM records for Chain A (40 residues, 4 heavy atoms each: N, CA, C, CB) + Chain B (20 residues)
    # Place ~10 Chain A residues within 4.5 Angstroms heavy-atom distance of Chain B!
    n_res_a = {1: 35, 2: 50, 3: 65}[difficulty]
    n_res_b = 20
    aa3 = ["ALA", "VAL", "LEU", "ILE", "PHE", "TRP", "TYR", "ASP", "GLU", "LYS", "ARG", "SER", "THR", "ASN", "GLN"]
    pdb_lines = ["HEADER    RECEPTOR-LIGAND COMPLEX                 01-DEC-26   SIM1"]
    atom_serial = 1

    coords_a = {}
    coords_b = []
    # Chain B centered around x = 18..24, y = -8..8, z = -6..6
    for rb in range(1, n_res_b + 1):
        resn = str(rng.choice(aa3))
        cx, cy, cz = rng.uniform(17.5, 25.0), rng.uniform(-9.0, 9.0), rng.uniform(-7.0, 7.0)
        for aname, off in [("N", (-1.1, 0, 0)), ("CA", (0, 0, 0)), ("C", (1.2, 0.3, 0)), ("CB", (0.2, -1.2, 0.6))]:
            x, y, z = cx + off[0], cy + off[1], cz + off[2]
            coords_b.append((x, y, z))
            pdb_lines.append(f"ATOM  {atom_serial:5d}  {aname:<3s} {resn} B{rb:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {aname[0]}")
            atom_serial += 1

    # Chain A: first ~30% near Chain B (x ~ 13..16), rest far away (x ~ 0..10)
    ddg_rows = []
    for ra in range(1, n_res_a + 1):
        resn = str(rng.choice(aa3))
        near_iface = (ra <= n_res_a // 3)
        cx = rng.uniform(13.0, 16.5) if near_iface else rng.uniform(0.0, 10.0)
        cy, cz = rng.uniform(-9.0, 9.0), rng.uniform(-7.0, 7.0)
        pts = []
        for aname, off in [("N", (-1.1, 0, 0)), ("CA", (0, 0, 0)), ("C", (1.2, 0.3, 0)), ("CB", (0.2, -1.2, 0.6))]:
            x, y, z = cx + off[0], cy + off[1], cz + off[2]
            pts.append((x, y, z))
            pdb_lines.append(f"ATOM  {atom_serial:5d}  {aname:<3s} {resn} A{ra:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {aname[0]}")
            atom_serial += 1
        # Also add 1 Hydrogen atom line (H) that MUST be ignored for heavy-atom distance!
        hx, hy, hz = cx + 2.5, cy, cz
        pdb_lines.append(f"ATOM  {atom_serial:5d}  H   {resn} A{ra:4d}    {hx:8.3f}{hy:8.3f}{hz:8.3f}  1.00 20.00           H")
        atom_serial += 1
        coords_a[ra] = pts

    pdb_lines.append("END")
    (out_dir / "structure" / "complex.pdb").write_text("\n".join(pdb_lines) + "\n")

    # Compute exact heavy-atom minimum distance from each Chain A residue to Chain B
    b_arr = np.array(coords_b)
    iface_res = set()
    for ra, pts in coords_a.items():
        a_arr = np.array(pts)
        d_min = float(np.sqrt(((a_arr[:, None, :] - b_arr[None, :, :]) ** 2).sum(axis=-1)).min())
        if d_min <= 4.5:
            iface_res.add(ra)

    for ra in range(1, n_res_a + 1):
        ddg = float(rng.uniform(1.4, 3.8) if ra in iface_res else rng.uniform(-0.4, 0.9))
        ddg_rows.append({"chain": "A", "resseq": ra, "alanine_ddG_kcal": round(ddg, 3)})
    ddg_df = pd.DataFrame(ddg_rows)
    ddg_df.to_csv(out_dir / "structure" / "alanine_scan_ddg.tsv", sep="\t", index=False)

    (out_dir / "docs" / "README_pdb.txt").write_text(
        "Protein-Protein Interface Alanine Scanning Protocol\n"
        "===================================================\n"
        "1. Parse `structure/complex.pdb` ATOM records for Chain A and Chain B, IGNORING Hydrogen atoms (`element == 'H'` or atom name starting with `H`).\n"
        "2. Define a Chain A residue (`resseq`) as an **interface residue** if the minimum Euclidean distance between ANY heavy atom of that Chain A residue and ANY heavy atom of Chain B is `<= 4.5 Angstroms`.\n"
        "3. Join with `structure/alanine_scan_ddg.tsv` (`resseq`) and compute `mean(ddG_interface) - mean(ddG_non_interface)` in kcal/mol.\n"
    )

    m_if = float(ddg_df[ddg_df["resseq"].isin(iface_res)]["alanine_ddG_kcal"].mean())
    m_non = float(ddg_df[~ddg_df["resseq"].isin(iface_res)]["alanine_ddG_kcal"].mean())
    diff_ddg = m_if - m_non

    q = (
        "Inspect the 3D structural biology capsule (`structure/` and `docs/`). "
        "Identify heavy-atom interface residues (`<= 4.5 Å`, excluding hydrogens) on Chain A against Chain B in `complex.pdb`, "
        "and compare their alanine-scanning destabilization (`alanine_ddG_kcal`) against non-interface Chain A residues. "
        "What is `mean(ddG_interface) - mean(ddG_non_interface)` (in kcal/mol)? Round to 3 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(diff_ddg, 0.02, 0.02), "exact_value": round(diff_ddg, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# 7. Multi-Region Tumor Clonal Evolution (CCF Calculation & Truncal Fraction)
# ==============================================================================
def gen_capsule_clonal_vaf_phylogeny(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "tumor").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    regions = ["R1", "R2", "R3", "R4"]
    n_muts = {1: 60, 2: 100, 3: 140}[difficulty]
    purities = {r: round(float(rng.uniform(0.35, 0.78)), 3) for r in regions}
    pd.DataFrame([{"region": r, "tumor_purity": purities[r]} for r in regions]).to_csv(
        out_dir / "tumor" / "region_purity.csv", index=False
    )

    rows = []
    n_truncal = 0
    for m in range(1, n_muts + 1):
        mid = f"SOM_{m:04d}"
        is_truncal_true = rng.random() < 0.35
        rec = {"mut_id": mid}
        ccf_all = []
        for r in regions:
            p = purities[r]
            cn_t = int(rng.choice([2, 2, 3, 4]))
            # Multiplicity m_i = 1 (single-copy mutation on cn_t locus)
            true_ccf = float(rng.uniform(0.88, 1.0) if is_truncal_true else (rng.uniform(0.15, 0.65) if rng.random() < 0.6 else 0.0))
            expected_vaf = (true_ccf * p) / (p * cn_t + (1.0 - p) * 2.0)
            dp = int(rng.integers(80, 220))
            alt = int(rng.binomial(dp, float(np.clip(expected_vaf, 0.0, 0.99))))
            obs_vaf = alt / dp
            obs_ccf = min(1.0, obs_vaf * (p * cn_t + (1.0 - p) * 2.0) / p)
            ccf_all.append(obs_ccf)
            rec[f"{r}_alt"] = alt
            rec[f"{r}_dp"] = dp
            rec[f"{r}_cn"] = cn_t
        if all(c >= 0.75 for c in ccf_all):
            n_truncal += 1
        rows.append(rec)

    pd.DataFrame(rows).to_csv(out_dir / "tumor" / "multiregion_mutations.tsv", sep="\t", index=False)
    (out_dir / "docs" / "clonal_protocol.txt").write_text(
        "Multi-Region Tumor Clonal Evolution Protocol\n"
        "============================================\n"
        "1. For each mutation and each region `r` in `{R1, R2, R3, R4}`, compute `VAF = r_alt / r_dp`.\n"
        "2. Using `tumor_purity` (`p`) from `tumor/region_purity.csv` and local tumor copy number `CN = r_cn` (multiplicity = 1), "
        "compute Cancer Cell Fraction `CCF = min(1.0, VAF * (p * CN + (1 - p) * 2) / p)`.\n"
        "3. Classify a mutation as **truncal (ubiquitous clonal)** if `CCF >= 0.75` in ALL FOUR tumor regions (`R1..R4`).\n"
        "4. Count the total number of truncal mutations.\n"
    )

    q = (
        "Inspect the multi-region tumor sequencing capsule (`tumor/` and `docs/`). "
        "Compute purity- and copy-number-adjusted Cancer Cell Fractions (CCF) across all four tumor regions for every somatic mutation. "
        "How many mutations are classified as **truncal** (`CCF >= 0.75` in all four regions)? Submit only the integer count."
    )
    return {"question": q, "ideal": str(n_truncal), "exact_value": n_truncal, "eval_mode": "str_verifier"}


# ==============================================================================
# 8. Multi-File Cis-eQTL Mapping (±250kb Strand-Aware TSS + Covariates + Bonferroni)
# ==============================================================================
def gen_capsule_eqtl_cis_mapping(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "eqtl").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    n_ind = {1: 90, 2: 120, 3: 150}[difficulty]
    n_genes = {1: 18, 2: 26, 3: 34}[difficulty]
    n_snps = {1: 80, 2: 120, 3: 160}[difficulty]
    inds = [f"GTEX_{i:03d}" for i in range(1, n_ind + 1)]
    genes = [f"EGENE_{i:02d}" for i in range(1, n_genes + 1)]
    snps = [f"SNP_{i:04d}" for i in range(1, n_snps + 1)]

    # Place genes and SNPs on chr1
    gene_rows = []
    for i, g in enumerate(genes):
        st = int(200000 + i * 280000)
        en = st + int(rng.integers(8000, 35000))
        strand = str(rng.choice(["+", "-"]))
        tss = st if strand == "+" else en
        gene_rows.append({"gene_id": g, "chrom": "chr1", "start": st, "end": en, "strand": strand, "tss": tss})
    gdf = pd.DataFrame(gene_rows)
    gdf[["gene_id", "chrom", "start", "end", "strand"]].to_csv(out_dir / "eqtl" / "genes.tsv", sep="\t", index=False)

    snp_pos = np.sort(rng.integers(100000, 200000 + n_genes * 280000 + 200000, size=n_snps))
    sdf = pd.DataFrame({"snp_id": snps, "chrom": "chr1", "pos": snp_pos})
    sdf.to_csv(out_dir / "eqtl" / "snps.tsv", sep="\t", index=False)

    # Covariates PC1 & PEER1
    pc1 = rng.normal(0, 1, n_ind)
    peer1 = rng.normal(0, 1, n_ind)
    pd.DataFrame({"sample_id": inds, "PC1": np.round(pc1, 4), "PEER1": np.round(peer1, 4)}).to_csv(
        out_dir / "eqtl" / "covariates.csv", index=False
    )

    G = rng.binomial(2, rng.uniform(0.15, 0.45, size=n_snps), size=(n_ind, n_snps)).astype(float)
    E = rng.normal(0, 1.0, size=(n_ind, n_genes)) + 0.6 * peer1[:, None] + 0.4 * pc1[:, None]

    # Inject true cis-eQTL effects on ~40% of genes
    true_egenes = set(rng.choice(range(n_genes), size=n_genes // 2, replace=False))
    for gi in true_egenes:
        tss = gene_rows[gi]["tss"]
        cis_idx = np.where(np.abs(snp_pos - tss) <= 250000)[0]
        if len(cis_idx) > 0:
            cj = int(rng.choice(cis_idx))
            E[:, gi] += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.75, 1.25)) * G[:, cj]

    g_df = pd.DataFrame(G.astype(int), columns=snps)
    g_df.insert(0, "sample_id", inds)
    e_df = pd.DataFrame(np.round(E, 4), columns=genes)
    e_df.insert(0, "sample_id", inds)
    g_df.to_csv(out_dir / "eqtl" / "genotypes.tsv", sep="\t", index=False)
    e_df.to_csv(out_dir / "eqtl" / "expression.tsv", sep="\t", index=False)

    (out_dir / "docs" / "eqtl_protocol.txt").write_text(
        "Cis-eQTL Mapping Protocol\n"
        "=========================\n"
        "1. Compute each gene's strand-aware TSS from `eqtl/genes.tsv` (`start` if `+`, `end` if `-`).\n"
        "2. For each gene, select all cis-SNPs on the same chromosome within `|snp_pos - TSS| <= 250000` bp.\n"
        "3. For each `(gene, cis_SNP)` pair, fit OLS `expression ~ dosage + PC1 + PEER1` using `covariates.csv` and extract the two-sided p-value of `dosage`.\n"
        "4. Apply gene-level Bonferroni correction: `p_bonf = min(1.0, min_p_cis * n_cis_snps_tested_for_gene)`.\n"
        "5. Count how many significant eGenes pass `p_bonf < 0.05`.\n"
    )

    import statsmodels.api as sm
    n_egenes = 0
    for gi, grow in enumerate(gene_rows):
        cis_idx = np.where(np.abs(snp_pos - grow["tss"]) <= 250000)[0]
        if len(cis_idx) == 0:
            continue
        best_p = 1.0
        for cj in cis_idx:
            X = sm.add_constant(np.column_stack([G[:, cj], pc1, peer1]))
            pv = float(sm.OLS(E[:, gi], X).fit().pvalues[1])
            if pv < best_p:
                best_p = pv
        if best_p * len(cis_idx) < 0.05:
            n_egenes += 1

    q = (
        "Inspect the cis-eQTL study (`eqtl/` and `docs/`). "
        "Map strand-aware cis-SNPs (`±250 kb` of TSS), run covariate-adjusted OLS (`PC1 + PEER1`) for every cis pair, "
        "and apply gene-level Bonferroni correction. How many significant eGenes (`p_bonf < 0.05`) are detected? "
        "Submit only the integer count."
    )
    return {"question": q, "ideal": str(n_egenes), "exact_value": n_egenes, "eval_mode": "str_verifier"}


# ==============================================================================
# 9. Clinical LC-MS Lipidomics (TIC + IS Norm, Cer/SM Ratio & Adjusted Logistic OR)
# ==============================================================================
def gen_capsule_lipidomics_pathway_ratio(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "lipidomics").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    n_pat = {1: 140, 2: 200, 3: 260}[difficulty]
    pids = [f"LIP_{i:04d}" for i in range(1, n_pat + 1)]
    age = rng.normal(58, 10, n_pat).clip(30, 85)
    bmi = rng.normal(27, 4.5, n_pat).clip(18, 42)
    is_area = rng.uniform(5e4, 2e5, n_pat)

    # 8 Ceramide species + 8 Sphingomyelin species + 10 PC species
    cer_cols = [f"Cer_{k}" for k in range(1, 9)]
    sm_cols = [f"SM_{k}" for k in range(1, 9)]
    pc_cols = [f"PC_{k}" for k in range(1, 11)]
    all_lip = cer_cols + sm_cols + pc_cols

    latent_ratio = rng.normal(0, 1, n_pat) + 0.02 * (age - 58) + 0.05 * (bmi - 27)
    logit = -1.2 + 0.95 * latent_ratio + 0.04 * (age - 58) + 0.08 * (bmi - 27)
    cvd = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))

    # Generate peak areas proportional to internal standard area
    mat = np.zeros((n_pat, len(all_lip)))
    for i in range(n_pat):
        cer_mult = math.exp(0.35 * latent_ratio[i])
        sm_mult = math.exp(-0.20 * latent_ratio[i])
        for j, col in enumerate(all_lip):
            base = 2e4 if col.startswith("Cer") else (1.5e5 if col.startswith("SM") else 3e5)
            mult = cer_mult if col.startswith("Cer") else (sm_mult if col.startswith("SM") else 1.0)
            mat[i, j] = base * mult * (is_area[i] / 1e5) * rng.lognormal(0, 0.12)

    ldf = pd.DataFrame(np.round(mat, 1), columns=all_lip)
    ldf.insert(0, "patient_id", pids)
    ldf.to_csv(out_dir / "lipidomics" / "lipid_peaks.tsv", sep="\t", index=False)
    pd.DataFrame([{"lipid": c, "lipid_class": c.split("_")[0]} for c in all_lip]).to_csv(
        out_dir / "lipidomics" / "lipid_classes.csv", index=False
    )
    pd.DataFrame({
        "patient_id": pids, "age": np.round(age, 1), "bmi": np.round(bmi, 1),
        "internal_std_area": np.round(is_area, 1), "cvd_event": cvd,
    }).to_csv(out_dir / "lipidomics" / "clinical_meta.csv", index=False)

    (out_dir / "docs" / "lipid_protocol.txt").write_text(
        "Clinical Lipidomics Ceramide/Sphingomyelin Biomarker Protocol\n"
        "=============================================================\n"
        "1. Normalize every lipid peak area in `lipidomics/lipid_peaks.tsv` by the patient's `internal_std_area` (`norm = area / internal_std_area`).\n"
        "2. Sum normalized intensities by `lipid_class` (`Cer` and `SM` from `lipid_classes.csv`) for each patient.\n"
        "3. Compute `log2_Cer_SM = log2(sum_Cer / sum_SM)`, then standardize `z_Cer_SM = (x - mean(x)) / std(x, ddof=1)` across all patients.\n"
        "4. Fit an unpenalized multivariable logistic regression (`statsmodels.Logit` / R `glm`) predicting `cvd_event ~ z_Cer_SM + age + bmi`.\n"
        "5. Report the adjusted Odds Ratio `exp(beta_z_Cer_SM)` per 1-SD increase in `log2(Cer/SM)`.\n"
    )

    import statsmodels.api as sm
    norm_m = mat / is_area[:, None]
    cer_sum = norm_m[:, :len(cer_cols)].sum(axis=1)
    sm_sum = norm_m[:, len(cer_cols):len(cer_cols)+len(sm_cols)].sum(axis=1)
    lr = np.log2(cer_sum / sm_sum)
    z_lr = (lr - lr.mean()) / lr.std(ddof=1)
    X = sm.add_constant(np.column_stack([z_lr, np.round(age, 1), np.round(bmi, 1)]))
    fit = sm.Logit(cvd, X).fit(disp=False)
    adj_or = float(math.exp(fit.params[1]))

    q = (
        "Explore the clinical LC-MS lipidomics capsule (`lipidomics/` and `docs/`). "
        "Normalize lipid peaks by internal standard, compute the standardized `log2(Cer/SM)` ratio per patient, "
        "and fit the age- and BMI-adjusted logistic regression predicting `cvd_event`. "
        "What is the adjusted Odds Ratio per 1-SD increase in `log2(Cer/SM)`? Round to 3 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(adj_or, 0.025, 0.025), "exact_value": round(adj_or, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# 10. Combinatorial 4-Locus Protein Fitness Landscape (Walsh-Hadamard Epistasis)
# ==============================================================================
def gen_capsule_epistasis_landscape(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "landscape").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    # All 16 binary genotypes 0000..1111 across 3 biological replicates (input_reads & selected_reads)
    genos = [f"{i:04b}" for i in range(16)]
    # Generate true fitness = additive + pairwise epistasis + minor 3rd-order term
    add_w = rng.normal(0.0, 0.6, size=4)
    pair_w = rng.normal(0.0, 0.55, size=(4, 4))
    true_f = {}
    for g in genos:
        b = [int(c) for c in g]
        val = sum(add_w[i] * b[i] for i in range(4))
        for i in range(4):
            for j in range(i + 1, 4):
                val += pair_w[i, j] * b[i] * b[j]
        val += rng.normal(0, 0.15)
        true_f[g] = val
    # Anchor WT 0000 at 0
    wt0 = true_f["0000"]
    for g in genos:
        true_f[g] -= wt0

    rows = []
    for rep in range(1, 4):
        wt_in, wt_sel = 20000, 19500
        for g in genos:
            inp = wt_in if g == "0000" else int(rng.integers(2500, 9000))
            sel = wt_sel if g == "0000" else max(5, int(inp * (wt_sel / wt_in) * (2.0 ** (true_f[g] + rng.normal(0, 0.05)))))
            rows.append({"genotype": g, "replicate": rep, "input_reads": inp, "selected_reads": sel})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "landscape" / "combinatorial_dms.tsv", sep="\t", index=False)

    (out_dir / "docs" / "walsh_protocol.txt").write_text(
        "Combinatorial 4-Locus Epistasis & Walsh-Hadamard Variance Protocol\n"
        "==================================================================\n"
        "1. In `landscape/combinatorial_dms.tsv`, compute each replicate's WT-normalized fitness for every genotype `g` in `0000..1111`: "
        "`f_rep(g) = log2((selected_reads / input_reads) / (WT_selected / WT_input))` where WT = `0000`.\n"
        "2. Average `f_rep(g)` across the 3 replicates to get the 16-element fitness vector `y` ordered lexicographically `0000, 0001, ..., 1111`.\n"
        "3. Compute the orthogonal Walsh-Hadamard transform `w = (H_4 @ y) / 16` where `H_4` is the 16x16 Sylvester Hadamard matrix (`H_1 = [[1, 1], [1, -1]]`, `H_4 = H_1 kron H_1 kron H_1 kron H_1`).\n"
        "4. Order `k` of coefficient `w_idx` equals the popcount (number of 1-bits) of binary index `idx` (`k=0` mean, `k=1` additive, `k=2` pairwise epistasis, `k>=3` higher-order).\n"
        "5. Compute the **non-additive (epistatic) variance fraction**: `F_epi = sum_{k >= 2} w_idx^2 / sum_{k >= 1} w_idx^2` (a fraction in [0, 1]).\n"
    )

    # Exact reference
    f_map = {g: [] for g in genos}
    for rep, gdf in df.groupby("replicate"):
        wt_r = gdf[gdf["genotype"] == "0000"].iloc[0]
        wr = wt_r["selected_reads"] / wt_r["input_reads"]
        for _, r in gdf.iterrows():
            f_map[r["genotype"]].append(math.log2((r["selected_reads"] / r["input_reads"]) / wr))
    y = np.array([np.mean(f_map[g]) for g in genos], dtype=float)
    H = np.array([[1.0, 1.0], [1.0, -1.0]])
    H4 = np.kron(np.kron(H, H), np.kron(H, H))
    w = (H4 @ y) / 16.0
    var_tot = sum(w[i] ** 2 for i in range(1, 16))
    var_epi = sum(w[i] ** 2 for i in range(1, 16) if bin(i).count("1") >= 2)
    f_epi = float(var_epi / max(1e-12, var_tot))

    q = (
        "Explore the combinatorial protein fitness landscape capsule (`landscape/` and `docs/`). "
        "Compute the replicate-averaged WT-normalized log2 fitness vector across all 16 genotypes and apply the Walsh-Hadamard decomposition. "
        "What is the total epistatic (order `k >= 2`) variance fraction `F_epi` of total genetic variance (`k >= 1`)? "
        "Report rounded to 4 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(f_epi, 0.015, 0.005), "exact_value": round(f_epi, 5), "eval_mode": "range_verifier"}


HARD_V3_GENERATORS = {
    "capsule_splice_psi_rnaseq": gen_capsule_splice_psi_rnaseq,
    "capsule_spatial_moran_i": gen_capsule_spatial_moran_i,
    "capsule_hic_tad_insulation": gen_capsule_hic_tad_insulation,
    "capsule_pharmacokinetics_nca": gen_capsule_pharmacokinetics_nca,
    "capsule_flow_cytometry_gating": gen_capsule_flow_cytometry_gating,
    "capsule_structural_pdb_interface": gen_capsule_structural_pdb_interface,
    "capsule_clonal_vaf_phylogeny": gen_capsule_clonal_vaf_phylogeny,
    "capsule_eqtl_cis_mapping": gen_capsule_eqtl_cis_mapping,
    "capsule_lipidomics_pathway_ratio": gen_capsule_lipidomics_pathway_ratio,
    "capsule_epistasis_landscape": gen_capsule_epistasis_landscape,
}
