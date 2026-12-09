"""Six additional hard, zero-README BixBench-aligned messy bioinformatics capsules (v9, stdlib-only).

Expands `bix_notebook` from 8 -> 14 zero-README real-world bioinformatics domains covering the
remaining major assay families in Future-House/BixBench v1.5:
  1. bix_v9_gsea_id_mapping       - Messy Ensembl->Symbol mapping (versions, multi-mappers, missing),
                                    differential stats, background-universe Fisher ORA enrichment
  2. bix_v9_anova_interaction_ols - Multi-factor OLS regression (`y ~ batch + drug + genotype + drug:genotype`)
                                    with messy NA/case/outlier handling -> exact interaction beta & t-stat
  3. bix_v9_imaging_morphometry   - Cell segmentation object tables across FOVs (border-touching & artifact
                                    area filtering, background subtraction, integrated intensity fold-change)
  4. bix_v9_codon_selection_dnds  - Multi-species coding FASTA alignment (gaps, stop codons, frame offsets) ->
                                    exact Nei-Gojobori synonymous/nonsynonymous pN/pS (dN/dS) ratio
  5. bix_v9_dose_response_ic50    - Multi-plate viability assay (blank/DMSO normalization, outlier replicate
                                    QC flag, Hill log-logit regression) -> exact IC50 ratio (Mutant / WT)
  6. bix_v9_partial_corr_outliers - Multi-omic cohort with batch/purity confounder & extreme sensor outliers ->
                                    exact partial Spearman rank correlation controlling for tumor purity
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from pathlib import Path


def _write_delim(path: Path, fieldnames: list[str], rows: list[dict], delimiter: str = "\t") -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
        w.writeheader()
        w.writerows(rows)


def _ols_solve(X: list[list[float]], y: list[float]) -> tuple[list[float], list[float]]:
    """Return (beta, se_beta) for ordinary least squares via Gaussian elimination."""
    n = len(y)
    p = len(X[0])
    xtx = [[sum(X[i][r] * X[i][c] for i in range(n)) for c in range(p)] for r in range(p)]
    xty = [sum(X[i][r] * y[i] for i in range(n)) for r in range(p)]
    # Augment [X^T X | I | X^T y] to get both (X^T X)^-1 and beta
    aug = [xtx[r] + [1.0 if r == c else 0.0 for c in range(p)] + [xty[r]] for r in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        fac = aug[col][col]
        if abs(fac) < 1e-12:
            raise ValueError("Singular OLS design")
        aug[col] = [v / fac for v in aug[col]]
        for r in range(p):
            if r != col:
                f = aug[r][col]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[col], strict=True)]
    beta = [aug[r][-1] for r in range(p)]
    inv = [aug[r][p : 2 * p] for r in range(p)]
    rss = sum((y[i] - sum(X[i][j] * beta[j] for j in range(p))) ** 2 for i in range(n))
    sigma2 = rss / max(1, n - p)
    se = [math.sqrt(max(1e-18, sigma2 * inv[j][j])) for j in range(p)]
    return beta, se


def _ranks(xs: list[float]) -> list[float]:
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg_r
        i = j + 1
    return out


def _pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -1e300
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _fisher_one_sided_greater(a: int, b: int, c: int, d: int) -> float:
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2
    hi = min(r1, c1)
    log_denom = _log_comb(n, c1)
    return min(1.0, sum(math.exp(_log_comb(r1, x) + _log_comb(r2, c1 - x) - log_denom) for x in range(a, hi + 1)))


def _range_meta(question: str, value: float, tol: float) -> dict:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite reference value: {value}")
    return {
        "question": question,
        "ideal": str((round(value - tol, 6), round(value + tol, 6))),
        "exact_value": round(value, 6),
        "eval_mode": "range_verifier",
    }


def _str_meta(question: str, answer: str) -> dict:
    return {"question": question, "ideal": str(answer), "exact_value": str(answer), "eval_mode": "str_verifier"}


# ---------------------------------------------------------------------------
# 1. bix_v9_gsea_id_mapping
# ---------------------------------------------------------------------------


def gen_bix_v9_gsea_id_mapping(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_genes = 140 + 40 * difficulty
    # Build Ensembl -> Symbol map with realistic traps: version suffixes `.7`, unmapped rows,
    # and duplicate Ensembl IDs collapsed by highest |log2FC|
    symbols = [f"SYM{i+1:04d}" for i in range(n_genes)]
    ens_base = [f"ENSG{200000 + i:011d}" for i in range(n_genes)]

    # 6 pathways of 14 genes each
    pw_names = ["REACTOME_DNA_REPAIR", "HALLMARK_HYPOXIA", "KEGG_RIBOSOME", "HALLMARK_MYC_TARGETS", "GO_MITOPHAGY", "REACTOME_SPLICING"]
    pathways = {pw_names[k]: symbols[k * 14 : (k + 1) * 14] for k in range(len(pw_names))}
    true_pw = rng.choice(pw_names)
    true_set = set(pathways[true_pw][:10])

    # Unmapped genes (10% have blank/NA symbol — must be excluded from background universe!)
    unmapped_idx = set(rng.sample(range(len(pw_names) * 14, n_genes), max(8, n_genes // 10)))

    map_rows = []
    for i in range(n_genes):
        sym = "" if i in unmapped_idx else symbols[i]
        map_rows.append({"ensembl_id": ens_base[i], "hgnc_symbol": sym if sym else rng.choice(["", "NA"]), "biotype": "protein_coding"})
    rng.shuffle(map_rows)
    _write_delim(out_dir / "gene_id_map.tsv", ["ensembl_id", "hgnc_symbol", "biotype"], map_rows, delimiter="\t")

    de_rows = []
    clean_by_sym: dict[str, tuple[float, float]] = {}
    for i in range(n_genes):
        ver_id = f"{ens_base[i]}.{rng.randint(1, 18)}"
        if i not in unmapped_idx and symbols[i] in true_set:
            lfc = round(rng.uniform(1.3, 3.2), 4)
            padj = round(10.0 ** (-rng.uniform(3.0, 8.0)), 8)
        elif i not in unmapped_idx and rng.random() < 0.06:
            lfc = round(rng.uniform(-2.8, -1.2), 4)  # downregulated trap!
            padj = round(10.0 ** (-rng.uniform(2.5, 6.0)), 8)
        elif i not in unmapped_idx and rng.random() < 0.04:
            lfc = round(rng.uniform(1.1, 2.0), 4)
            padj = round(rng.uniform(0.001, 0.03), 6)
        else:
            lfc = round(rng.gauss(0.0, 0.45), 4)
            padj = round(rng.uniform(0.08, 0.95), 6)
        de_rows.append({"feature_id": ver_id, "log2FoldChange": f"{lfc:.4f}", "padj": f"{padj:.8f}"})
        if i not in unmapped_idx:
            clean_by_sym[symbols[i]] = (lfc, padj)
        # Add 1 duplicate isoform row with smaller |log2FC| for a few genes
        if i < 12 and i not in unmapped_idx:
            weak_lfc = round(lfc * 0.2, 4)
            de_rows.append({"feature_id": f"{ens_base[i]}.{rng.randint(19, 25)}", "log2FoldChange": f"{weak_lfc:.4f}", "padj": "0.75000000"})

    # Add 4 NA padj rows
    for k in range(4):
        de_rows.append({"feature_id": f"ENSG99999999{k:03d}.1", "log2FoldChange": "2.5000", "padj": "NA"})
    rng.shuffle(de_rows)
    _write_delim(out_dir / "deseq2_results.csv", ["feature_id", "log2FoldChange", "padj"], de_rows, delimiter=",")

    with (out_dir / "gene_sets.gmt").open("w", encoding="utf-8") as f:
        for pw, glist in pathways.items():
            f.write(f"{pw}\tna\t" + "\t".join(glist) + "\n")

    # Exact background universe = all mapped unique symbols with non-NA padj
    universe = set(clean_by_sym.keys())
    up_sig = {sym for sym, (lfc, padj) in clean_by_sym.items() if padj < 0.05 and lfc >= 1.0}
    best_p = 2.0
    best_or = 0.0
    for pw, glist in pathways.items():
        pset = set(glist) & universe
        a = len(up_sig & pset)
        b = len(pset - up_sig)
        c = len(up_sig - pset)
        d = len(universe - up_sig - pset)
        pv = _fisher_one_sided_greater(a, b, c, d)
        odds = (a * d) / max(1e-9, b * c) if (b * c) > 0 else float("inf")
        if pv < best_p:
            best_p = pv
            best_or = odds

    neg_log10_p = -math.log10(max(1e-300, best_p))
    q = (
        "Perform over-representation analysis using `deseq2_results.csv`, `gene_id_map.tsv`, and `gene_sets.gmt`. "
        "Strip Ensembl version suffixes (`.N`) from `feature_id`, drop rows with missing `padj`, map to non-empty "
        "`hgnc_symbol` (excluding `NA`/blank), and when duplicate symbols occur retain the row with largest "
        "`|log2FoldChange|`. Define the background universe as all retained mapped symbols, and the foreground set "
        "as upregulated genes with `padj < 0.05` and `log2FoldChange >= 1.0`. Using a one-sided (enrichment/greater) "
        "Fisher's exact test across all pathways in `gene_sets.gmt`, what is `-log10(p_value)` of the most enriched "
        "pathway? Report a number rounded to 3 decimal places."
    )
    return _range_meta(q, neg_log10_p, max(0.05, 0.015 * neg_log10_p))


# ---------------------------------------------------------------------------
# 2. bix_v9_anova_interaction_ols
# ---------------------------------------------------------------------------


def gen_bix_v9_anova_interaction_ols(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_per_cell = 10 + 4 * difficulty
    true_intercept = rng.uniform(4.0, 9.0)
    true_batch = rng.uniform(1.2, 2.8)
    true_drug = rng.uniform(-1.5, 1.5)
    true_geno = rng.uniform(-1.2, 1.2)
    true_inter = rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 3.8)
    noise_sd = 0.45 + 0.1 * difficulty

    X_clean: list[list[float]] = []
    y_clean: list[float] = []
    rows = []
    sid = 0
    for drug_lbl, d_val in [("Vehicle", 0.0), ("Inhibitor", 1.0)]:
        for geno_lbl, g_val in [("WT", 0.0), ("KO", 1.0)]:
            for k in range(n_per_cell):
                sid += 1
                b_val = float(k % 2)
                y_val = (
                    true_intercept
                    + true_batch * b_val
                    + true_drug * d_val
                    + true_geno * g_val
                    + true_inter * d_val * g_val
                    + rng.gauss(0.0, noise_sd)
                )
                X_clean.append([1.0, b_val, d_val, g_val, d_val * g_val])
                y_clean.append(y_val)
                rows.append({
                    "sample_id": f"S{sid:03d}",
                    "batch": "B2" if b_val == 1.0 else "B1",
                    "treatment": drug_lbl if rng.random() > 0.2 else drug_lbl.lower(),
                    "genotype": geno_lbl if rng.random() > 0.2 else f" {geno_lbl} ",
                    "response_score": f"{y_val:.4f}",
                    "qc_flag": "OK",
                })
    # Inject 2 NA response rows and 2 QC_FAIL outliers
    rows.append({"sample_id": "S991", "batch": "B1", "treatment": "Inhibitor", "genotype": "KO", "response_score": "NA", "qc_flag": "OK"})
    rows.append({"sample_id": "S992", "batch": "B2", "treatment": "Vehicle", "genotype": "WT", "response_score": "999.0", "qc_flag": "FAIL"})
    rows.append({"sample_id": "S993", "batch": "B1", "treatment": "Inhibitor", "genotype": "WT", "response_score": "-500.0", "qc_flag": "FAIL"})
    rng.shuffle(rows)
    _write_delim(
        out_dir / "perturbation_screen.csv",
        ["sample_id", "batch", "treatment", "genotype", "response_score", "qc_flag"],
        rows,
        delimiter=",",
    )

    beta, se = _ols_solve(X_clean, y_clean)
    inter_beta = beta[4]
    inter_t = beta[4] / se[4]
    if seed % 2 == 0:
        q = (
            "Analyze `perturbation_screen.csv` to test for a drug-by-genotype interaction on `response_score`. "
            "Drop rows with `qc_flag != OK` or missing `response_score`, standardize case/whitespace in categorical "
            "columns, and fit the OLS linear model `response_score ~ batch + treatment + genotype + treatment:genotype` "
            "(using reference levels `B1`, `Vehicle`, `WT`). What is the estimated interaction coefficient "
            "(`treatment[Inhibitor]:genotype[KO]`)? Report a number rounded to 3 decimal places."
        )
        return _range_meta(q, inter_beta, 0.015)
    else:
        q = (
            "Analyze `perturbation_screen.csv`. Exclude rows with `qc_flag != OK` or missing `response_score`, "
            "clean whitespace/case in `treatment` and `genotype`, and fit the OLS model "
            "`response_score ~ batch + treatment + genotype + treatment:genotype` (reference levels: `B1`, `Vehicle`, `WT`). "
            "What is the t-statistic for the interaction term `treatment[Inhibitor]:genotype[KO]`? "
            "Report a number rounded to 3 decimal places."
        )
        return _range_meta(q, inter_t, max(0.05, 0.01 * abs(inter_t)))


# ---------------------------------------------------------------------------
# 3. bix_v9_imaging_morphometry
# ---------------------------------------------------------------------------


def gen_bix_v9_imaging_morphometry(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_fovs = 3 + (1 if difficulty >= 3 else 0)
    ctrl_means = []
    trt_means = []
    fov_meta = []
    for cond, base_sig, store in [("DMSO", rng.uniform(120.0, 220.0), ctrl_means), ("DrugX", rng.uniform(320.0, 580.0), trt_means)]:
        for fov in range(1, n_fovs + 1):
            bg = round(rng.uniform(25.0, 65.0), 2)
            fov_id = f"{cond}_FOV{fov}"
            fov_meta.append({"fov_id": fov_id, "condition": cond, "background_intensity": f"{bg:.2f}"})
            rows = []
            valid_ints = []
            for obj_i in range(1, 220 + 60 * difficulty):
                touches = rng.random() < 0.14
                r = rng.random()
                if r < 0.10:
                    area = rng.uniform(10.0, 70.0)  # small debris artifact
                elif r < 0.18:
                    area = rng.uniform(2600.0, 4500.0)  # fused cluster artifact
                else:
                    area = rng.uniform(180.0, 950.0)
                mean_raw = bg + max(5.0, rng.gauss(base_sig, 0.2 * base_sig))
                if touches or area < 80.0 or area > 2500.0:
                    mean_raw = bg + rng.uniform(800.0, 2000.0)  # bright artifact trap!
                integ = (mean_raw - bg) * area
                rows.append({
                    "object_id": f"{fov_id}_{obj_i:04d}",
                    "area_px": f"{area:.2f}",
                    "mean_intensity": f"{mean_raw:.2f}",
                    "touches_border": "TRUE" if touches else "FALSE",
                })
                if (not touches) and 80.0 <= area <= 2500.0:
                    valid_ints.append(integ)
            store.append(statistics.median(valid_ints))
            _write_delim(out_dir / f"{fov_id}_cells.csv", ["object_id", "area_px", "mean_intensity", "touches_border"], rows, delimiter=",")
    _write_delim(out_dir / "fov_metadata.tsv", ["fov_id", "condition", "background_intensity"], fov_meta, delimiter="\t")

    fc = statistics.mean(trt_means) / statistics.mean(ctrl_means)
    q = (
        "Quantify fluorescence microscopy morphometry across all `*_cells.csv` files and `fov_metadata.tsv`. "
        "For each FOV, exclude objects with `touches_border == TRUE` or artifact areas outside `[80, 2500]` px. "
        "For every retained cell, compute its background-subtracted integrated intensity: "
        "`(mean_intensity - background_intensity) * area_px` using that FOV's `background_intensity`, then take "
        "the per-FOV median integrated intensity. What is the ratio of the mean across `DrugX` FOVs to the mean "
        "across `DMSO` FOVs? Report a number rounded to 3 decimal places."
    )
    return _range_meta(q, fc, 0.02)


# ---------------------------------------------------------------------------
# 4. bix_v9_codon_selection_dnds
# ---------------------------------------------------------------------------


_CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
_SENSE = [c for c, a in _CODON_TABLE.items() if a != "*"]


def _codon_syn_sites(codon: str) -> tuple[float, float]:
    aa = _CODON_TABLE[codon]
    syn = 0.0
    for pos in range(3):
        s_mut = 0
        for b in "ACGT":
            if b != codon[pos]:
                alt = codon[:pos] + b + codon[pos + 1 :]
                if _CODON_TABLE[alt] == aa:
                    s_mut += 1
        syn += s_mut / 3.0
    return syn, 3.0 - syn


def gen_bix_v9_codon_selection_dnds(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_codons = 60 + 20 * difficulty
    # Generate ancestral coding sequence and two diverged orthologs with controlled single-nt codon diffs
    seq1_codons = ["ATG"] + [rng.choice(_SENSE) for _ in range(n_codons - 1)]
    seq2_codons = list(seq1_codons)
    syn_target_prob = rng.uniform(0.35, 0.78)
    for i in range(1, n_codons):
        r = rng.random()
        if r < 0.04:
            seq2_codons[i] = "---"  # gap codon to exclude!
            continue
        if r < 0.24:
            c1 = seq1_codons[i]
            aa1 = _CODON_TABLE[c1]
            syn_alts, nonsyn_alts = [], []
            for pos in range(3):
                for b in "ACGT":
                    if b != c1[pos]:
                        c2 = c1[:pos] + b + c1[pos + 1 :]
                        aa2 = _CODON_TABLE[c2]
                        if aa2 == "*":
                            continue
                        if aa2 == aa1:
                            syn_alts.append(c2)
                        else:
                            nonsyn_alts.append(c2)
            if rng.random() < syn_target_prob and syn_alts:
                seq2_codons[i] = rng.choice(syn_alts)
            elif nonsyn_alts:
                seq2_codons[i] = rng.choice(nonsyn_alts)

    # Append terminal stop codon TAA to both (must be excluded!)
    s1 = "".join(seq1_codons) + "TAA"
    s2 = "".join(seq2_codons) + "TAA"
    with (out_dir / "ortholog_cds.fasta").open("w", encoding="utf-8") as f:
        f.write(f">Species_A\n{s1}\n>Species_B\n{s2}\n")

    # Exact Nei-Gojobori (1986) S, N, Sd, Nd on valid ungapped sense codon pairs with <= 1 nt diff
    # (by construction every non-gapped pair has 0 or 1 nt diff, so NG86 path averaging is 100% unambiguous!)
    S_tot = 0.0
    N_tot = 0.0
    Sd = 0.0
    Nd = 0.0
    for c1, c2 in zip(seq1_codons, seq2_codons, strict=True):
        if "-" in c1 or "-" in c2 or "N" in c1 or "N" in c2:
            continue
        if _CODON_TABLE.get(c1, "*") == "*" or _CODON_TABLE.get(c2, "*") == "*":
            continue
        s1_c, n1_c = _codon_syn_sites(c1)
        s2_c, n2_c = _codon_syn_sites(c2)
        S_tot += 0.5 * (s1_c + s2_c)
        N_tot += 0.5 * (n1_c + n2_c)
        if c1 != c2:
            if _CODON_TABLE[c1] == _CODON_TABLE[c2]:
                Sd += 1.0
            else:
                Nd += 1.0
    pS = Sd / S_tot
    pN = Nd / N_tot
    # Jukes-Cantor corrected dS and dN
    dS = -0.75 * math.log(max(1e-9, 1.0 - (4.0 / 3.0) * pS))
    dN = -0.75 * math.log(max(1e-9, 1.0 - (4.0 / 3.0) * pN))
    omega = dN / dS if dS > 0 else 0.0

    q = (
        "Analyze the codon-aligned coding sequences of `Species_A` and `Species_B` in `ortholog_cds.fasta`. "
        "Exclude codon columns containing gaps (`-`), ambiguous bases (`N`), or stop codons (`TAA`/`TAG`/`TGA`). "
        "Compute the Nei-Gojobori (1986) Jukes-Cantor-corrected `dN/dS` ratio (`omega = dN / dS`), where for each "
        "sense codon position `i`, `s_i = (synonymous single-nt substitutions) / 3` and `n_i = 1 - s_i` (counting "
        "stop-creating single-nt substitutions as nonsynonymous), `S` and `N` are averaged between the two codons, "
        "`pN = Nd/N`, `pS = Sd/S`, and `d = -(3/4) * ln(1 - (4/3) * p)`. Report `dN/dS` rounded to 4 decimal places."
    )
    return _range_meta(q, omega, max(0.015, 0.02 * omega))


# ---------------------------------------------------------------------------
# 5. bix_v9_dose_response_ic50
# ---------------------------------------------------------------------------


def gen_bix_v9_dose_response_ic50(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    doses_uM = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    ic50_wt = round(rng.uniform(0.25, 1.2), 3)
    fold_res = round(rng.uniform(3.5, 11.0), 2)
    ic50_mut = ic50_wt * fold_res
    hill = round(rng.uniform(1.0, 1.6), 2)

    rows = []
    fit_ic50: dict[str, float] = {}
    for line_name, true_ic50 in [("WT", ic50_wt), ("Mutant", ic50_mut)]:
        blank_vals = [rng.gauss(80.0, 3.0) for _ in range(4)]
        dmso_vals = [rng.gauss(10080.0, 120.0) for _ in range(4)]
        mean_blank = statistics.mean(blank_vals)
        mean_dmso = statistics.mean(dmso_vals)
        for rep, v in enumerate(blank_vals, 1):
            rows.append({"cell_line": line_name, "well_type": "BLANK", "dose_uM": "0", "replicate": rep, "luminescence": f"{v:.1f}", "qc_pass": "True"})
        for rep, v in enumerate(dmso_vals, 1):
            rows.append({"cell_line": line_name, "well_type": "DMSO", "dose_uM": "0", "replicate": rep, "luminescence": f"{v:.1f}", "qc_pass": "True"})

        xs_log = []
        ys_logit = []
        for dose in doses_uM:
            true_frac = 1.0 / (1.0 + (dose / true_ic50) ** hill)
            rep_fracs = []
            for rep in range(1, 4):
                frac = min(0.985, max(0.015, true_frac + rng.gauss(0.0, 0.012)))
                lum = mean_blank + frac * (mean_dmso - mean_blank)
                rows.append({"cell_line": line_name, "well_type": "DRUG", "dose_uM": str(dose), "replicate": rep, "luminescence": f"{lum:.1f}", "qc_pass": "True"})
                rep_fracs.append((lum - mean_blank) / (mean_dmso - mean_blank))
            # Inject 1 QC_FAIL contaminated well at random dose
            if dose == 1.0:
                rows.append({"cell_line": line_name, "well_type": "DRUG", "dose_uM": str(dose), "replicate": 4, "luminescence": "25000.0", "qc_pass": "False"})
            mean_f = statistics.mean(rep_fracs)
            if 0.05 < mean_f < 0.95:
                xs_log.append(math.log10(dose))
                ys_logit.append(math.log((1.0 - mean_f) / mean_f))

        # Exact OLS fit of ln((1-y)/y) = a + b * log10(dose) -> log10(IC50) = -a / b
        X_mat = [[1.0, x] for x in xs_log]
        beta, _ = _ols_solve(X_mat, ys_logit)
        log10_ic50 = -beta[0] / beta[1]
        fit_ic50[line_name] = 10.0 ** log10_ic50

    rng.shuffle(rows)
    _write_delim(out_dir / "viability_plate.csv", ["cell_line", "well_type", "dose_uM", "replicate", "luminescence", "qc_pass"], rows, delimiter=",")

    ratio = fit_ic50["Mutant"] / fit_ic50["WT"]
    q = (
        "Analyze the drug sensitivity plate in `viability_plate.csv` for `WT` and `Mutant` cell lines. "
        "Exclude wells with `qc_pass != True`. Separately for each cell line, normalize `DRUG` luminescence to "
        "fractional viability `y = (luminescence - mean_BLANK) / (mean_DMSO - mean_BLANK)` and average replicates "
        "per `dose_uM`. Fit a log-logistic Hill curve via OLS on doses with `0.05 < mean_y < 0.95`: "
        "`ln((1 - y) / y) = a + b * log10(dose_uM)` to estimate `IC50 = 10^(-a / b)`. "
        "What is the resistance fold-change `IC50_Mutant / IC50_WT`? Report a number rounded to 3 decimal places."
    )
    return _range_meta(q, ratio, max(0.08, 0.03 * ratio))


# ---------------------------------------------------------------------------
# 6. bix_v9_partial_corr_outliers
# ---------------------------------------------------------------------------


def gen_bix_v9_partial_corr_outliers(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n = 75 + 25 * difficulty
    # Tumor purity Z strongly confounds both Gene_X and Gene_Y; true residual correlation is controlled!
    true_sign = rng.choice([-1.0, 1.0])
    z_vals, x_vals, y_vals = [], [], []
    rows = []
    for i in range(n):
        z = rng.uniform(0.15, 0.95)
        u = rng.gauss(0.0, 1.0)
        x = 5.0 * z + 1.1 * u + rng.gauss(0.0, 0.6)
        y = 5.0 * z + true_sign * 0.95 * u + rng.gauss(0.0, 0.7)
        z_vals.append(z)
        x_vals.append(x)
        y_vals.append(y)
        rows.append({
            "tumor_id": f"TUM_{i+1:03d}",
            "tumor_purity": f"{z:.4f}",
            "gene_x_log2": f"{x:.4f}",
            "gene_y_log2": f"{y:.4f}",
            "sample_type": "Primary_Tumor",
        })
    # Add 5 Normal_Tissue rows (must be excluded!) and 2 NA rows
    for k in range(5):
        rows.append({"tumor_id": f"NORM_{k+1:02d}", "tumor_purity": "0.0200", "gene_x_log2": "12.0", "gene_y_log2": "-4.0", "sample_type": "Solid_Tissue_Normal"})
    rows.append({"tumor_id": "TUM_NA1", "tumor_purity": "NA", "gene_x_log2": "5.1", "gene_y_log2": "4.9", "sample_type": "Primary_Tumor"})
    rng.shuffle(rows)
    _write_delim(out_dir / "tcga_purity_expr.tsv", ["tumor_id", "tumor_purity", "gene_x_log2", "gene_y_log2", "sample_type"], rows, delimiter="\t")

    # Exact partial Spearman correlation r_{XY.Z} = (r_XY - r_XZ*r_YZ) / sqrt((1-r_XZ^2)(1-r_YZ^2))
    rx, ry, rz = _ranks(x_vals), _ranks(y_vals), _ranks(z_vals)
    r_xy = _pearson(rx, ry)
    r_xz = _pearson(rx, rz)
    r_yz = _pearson(ry, rz)
    r_part = (r_xy - r_xz * r_yz) / math.sqrt(max(1e-12, (1.0 - r_xz ** 2) * (1.0 - r_yz ** 2)))

    q = (
        "Analyze `tcga_purity_expr.tsv`. Restrict to `sample_type == Primary_Tumor` rows with complete non-missing "
        "numeric values across `tumor_purity`, `gene_x_log2`, and `gene_y_log2`. Compute the partial Spearman rank "
        "correlation between `gene_x_log2` and `gene_y_log2` controlling for `tumor_purity` "
        "(`r_XY.Z = (r_XY - r_XZ * r_YZ) / sqrt((1 - r_XZ^2) * (1 - r_YZ^2))` on Spearman rank correlations). "
        "Report the partial correlation rounded to 4 decimal places."
    )
    return _range_meta(q, r_part, 0.008)


BIX_MESSY_V9_GENERATORS = {
    "bix_v9_gsea_id_mapping": gen_bix_v9_gsea_id_mapping,
    "bix_v9_anova_interaction_ols": gen_bix_v9_anova_interaction_ols,
    "bix_v9_imaging_morphometry": gen_bix_v9_imaging_morphometry,
    "bix_v9_codon_selection_dnds": gen_bix_v9_codon_selection_dnds,
    "bix_v9_dose_response_ic50": gen_bix_v9_dose_response_ic50,
    "bix_v9_partial_corr_outliers": gen_bix_v9_partial_corr_outliers,
}


if __name__ == "__main__":
    import tempfile
    import time

    t0 = time.time()
    for name, fn in BIX_MESSY_V9_GENERATORS.items():
        for diff in (1, 2, 3):
            with tempfile.TemporaryDirectory() as td:
                meta = fn(seed=77 + diff, difficulty=diff, out_dir=Path(td))
                files = sorted(p.name for p in Path(td).iterdir())
                assert meta["question"] and meta["ideal"]
                assert not any("readme" in x.lower() for x in files)
        print(f"OK {name:30s} | d3 ideal={meta['ideal']:24s} | files={files}")
    print(f"All 6 BixBench v9 generators passed 18/18 checks in {time.time()-t0:.2f}s")
