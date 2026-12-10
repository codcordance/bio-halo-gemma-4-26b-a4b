"""Stage 6 BixBench-grade multi-file bioinformatics capsules (v12).

Designed directly from the official BixBench-205 failure autopsy to close the three
largest performance & timeout gaps without any overlap with futurehouse/BixBench:
  1. bix_v12_rnaseq_deseq_enrich    - Multi-file RNA-seq counts + gene biotype/GO annotation +
                                      sample QC errata -> batch-adjusted log2(CPM+1) DE & BH FDR
                                      or Fisher/hypergeometric GO enrichment (matches R & Python).
  2. bix_v12_rnaseq_edger_foldchange - 2x2 factorial RNA-seq across split plates + technical lane
                                      merging + ERCC spike-in removal + median-of-ratios size factors
                                      -> exact interaction log2FC contrast or BH-FDR significant count.
  3. bix_v12_phylo_msa_newick       - Aligned FASTA MSA + rooted Newick tree + taxa QC/metadata ->
                                      parsimony-informative site %, clade pairwise p/JC distance, or
                                      patristic distance / root-to-tip evolutionary rate.
  4. bix_v12_genomic_vcf_gff_bed    - Multi-file VCF + GFF3 + BED + cohort phenotypes ->
                                      filtered Ti/Tv ratio, rare high-impact CDS gene burden, or
                                      bacterial WGS AMR odds ratio / Fisher exact test.
  5. bix_v12_clinical_survival_cox  - Multi-center clinical survival cohort with mixed time units &
                                      audit exclusions -> exact Mantel-Haenszel log-rank chi2/p-value
                                      or Kaplan-Meier median survival difference (matches R survival
                                      `survdiff`/`survfit` & Python `lifelines`).

Zero filenames or formulas are spoiled in the user prompt; workspace documentation states
the exact analytical protocol unambiguously so both R and Python implementations agree.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from biolab_bix_messy_v8 import _bh_adjust, _poisson


def _write_table(path: Path, rows: list[dict], delimiter: str = ",") -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
        w.writeheader()
        w.writerows(rows)


def _range_meta(question: str, value: float, tol: float, is_rel: bool = False) -> dict:
    margin = max(abs(value) * tol, 1e-4) if is_rel else tol
    return {
        "question": question,
        "ideal": str((round(value - margin, 6), round(value + margin, 6))),
        "eval_mode": "range_verifier",
    }


def _ols_with_se(X: list[list[float]], y: list[float]) -> tuple[list[float], list[float], int]:
    """Exact OLS beta, standard errors, and residual df (matches R `lm()` & statsmodels OLS)."""
    n = len(X)
    p = len(X[0])
    XtX = [[sum(X[i][a] * X[i][b] for i in range(n)) for b in range(p)] for a in range(p)]
    Xty = [sum(X[i][a] * y[i] for i in range(n)) for a in range(p)]
    # Invert XtX via Gauss-Jordan
    aug = [XtX[a][:] + [1.0 if a == b else 0.0 for b in range(p)] + [Xty[a]] for a in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        for j in range(col, 2 * p + 1):
            aug[col][j] /= d
        for r in range(p):
            if r != col:
                f = aug[r][col]
                for j in range(col, 2 * p + 1):
                    aug[r][j] -= f * aug[col][j]
    beta = [aug[a][2 * p] for a in range(p)]
    inv_diag = [aug[a][p + a] for a in range(p)]
    df = max(1, n - p)
    rss = sum((y[i] - sum(X[i][j] * beta[j] for j in range(p))) ** 2 for i in range(n))
    sigma2 = rss / df
    se = [math.sqrt(max(1e-18, sigma2 * inv_diag[j])) for j in range(p)]
    return beta, se, df


def _two_sided_t_pvalue(t_abs: float, df: int) -> float:
    try:
        from scipy import stats
        return float(2.0 * stats.t.sf(t_abs, df))
    except Exception:
        # High-accuracy fallback via regularized incomplete beta if scipy unavailable
        x = df / (df + t_abs * t_abs)
        # Lentz continued fraction for I_x(a, b) with a=df/2, b=0.5
        a, b = 0.5 * df, 0.5
        ln_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
        front = math.exp(a * math.log(max(x, 1e-300)) + b * math.log(max(1.0 - x, 1e-300)) - ln_beta) / a
        # Use symmetry if x > (a+1)/(a+b+2)
        if x > (a + 1.0) / (a + b + 2.0):
            return max(0.0, min(1.0, 1.0 - _betai(b, a, 1.0 - x)))
        return max(0.0, min(1.0, _betai(a, b, x)))


def _betacf(a: float, b: float, x: float) -> float:
    maxit = 200
    eps = 3e-12
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _hypergeom_sf(k_minus_1: int, M: int, n: int, N: int) -> float:
    """Exact right-tail P(X >= k) for hypergeometric(M, n, N), matches R phyper(k-1, n, M-n, N, lower.tail=FALSE)."""
    k = k_minus_1 + 1
    if k <= 0:
        return 1.0
    if k > min(n, N):
        return 0.0
    denom = math.comb(M, N)
    num = sum(math.comb(n, i) * math.comb(M - n, N - i) for i in range(k, min(n, N) + 1))
    return min(1.0, max(0.0, num / denom))


def _chi2_1df_sf(x: float) -> float:
    """Exact survival function P(Chi2_1 >= x) = erfc(sqrt(x/2))."""
    if x <= 0.0:
        return 1.0
    return math.erfc(math.sqrt(x / 2.0))


# ---------------------------------------------------------------------------
# 1. bix_v12_rnaseq_deseq_enrich
# ---------------------------------------------------------------------------

def gen_bix_v12_rnaseq_deseq_enrich(seed: int, difficulty: int, out_dir: Path) -> dict:
    """Multi-file RNA-seq DE + GO over-representation capsule (batch-adjusted OLS on log2(CPM+1))."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_genes = 160 + 40 * difficulty
    n_noncoding = 14 + 4 * difficulty
    n_samples_per_group = 6 + 2 * difficulty  # 8..12 per group (balanced across 2 batches)
    n_total = 2 * n_samples_per_group

    pathways = [
        ("GO:0006954", "inflammatory_response"),
        ("GO:0007049", "cell_cycle"),
        ("GO:0006096", "glycolytic_process"),
        ("GO:0006281", "DNA_repair"),
        ("GO:0045087", "innate_immune_response"),
        ("GO:0006412", "translation"),
        ("GO:0006915", "apoptotic_process"),
        ("GO:0006629", "lipid_metabolic_process"),
    ]
    target_pw_idx = seed % len(pathways)
    target_pw_id, target_pw_name = pathways[target_pw_idx]

    # Sample metadata + QC traps (1 low-RIN drop, 1 swapped pair in errata)
    samples = [f"RNA_{i:02d}" for i in range(1, n_total + 1)]
    fail_sample = samples[rng.randint(0, n_total - 1)]
    valid_samples = [s for s in samples if s != fail_sample]
    swap_a, swap_b = rng.sample(valid_samples, 2)

    true_cond = {}
    true_batch = {}
    for idx, s in enumerate(samples):
        true_cond[s] = "Tumor" if idx % 2 == 0 else "Normal"
        true_batch[s] = "B1" if (idx // 2) % 2 == 0 else "B2"

    # Ensure swap_a and swap_b have opposite conditions so missing the swap really changes DE!
    if true_cond[swap_a] == true_cond[swap_b]:
        opp = [s for s in valid_samples if true_cond[s] != true_cond[swap_a]]
        swap_b = rng.choice(opp)

    # Write sample_sheet.csv with intentional swap + RIN outlier
    meta_rows = []
    for s in samples:
        cond_w = true_cond[swap_b] if s == swap_a else (true_cond[swap_a] if s == swap_b else true_cond[s])
        meta_rows.append({
            "sample_id": s,
            "condition": cond_w,
            "batch": true_batch[s],
            "rin_score": 3.4 if s == fail_sample else round(rng.uniform(7.6, 9.8), 1),
            "mapped_reads_pct": 42.1 if s == fail_sample else round(rng.uniform(86.0, 96.5), 1),
        })
    rng.shuffle(meta_rows)
    _write_table(out_dir / "sample_sheet.csv", meta_rows, ",")

    # Build genes: protein_coding (with 1 strongly enriched pathway) + non-coding/rRNA decoys
    coding_ids = [f"ENSG{100000 + i:06d}" for i in range(n_genes)]
    noncoding_ids = [f"ENSG{900000 + i:06d}" for i in range(n_noncoding)]

    gene_pw: dict[str, str] = {}
    pw_members: dict[str, list[str]] = {pid: [] for pid, _ in pathways}
    for i, gid in enumerate(coding_ids):
        pid = pathways[i % len(pathways)][0]
        gene_pw[gid] = pid
        pw_members[pid].append(gid)

    # Pick true DEGs: heavily concentrated in target_pw_id + scattered background
    target_degs = set(rng.sample(pw_members[target_pw_id], max(8, int(len(pw_members[target_pw_id]) * 0.72))))
    bg_pool = [g for g in coding_ids if gene_pw[g] != target_pw_id]
    bg_degs = set(rng.sample(bg_pool, 6 + 2 * difficulty))
    all_degs = target_degs | bg_degs

    annot_rows = []
    for i, gid in enumerate(coding_ids):
        pid = gene_pw[gid]
        pname = dict(pathways)[pid]
        annot_rows.append({
            "ensembl_id": gid,
            "gene_symbol": f"BIOG{i + 1:04d}",
            "biotype": "protein_coding",
            "go_id": pid,
            "go_term": pname,
        })
    for i, gid in enumerate(noncoding_ids):
        annot_rows.append({
            "ensembl_id": gid,
            "gene_symbol": f"MT_RRNA_{i + 1:02d}" if i % 2 == 0 else f"LINC{i + 1:04d}",
            "biotype": "rRNA" if i % 2 == 0 else "lncRNA",
            "go_id": "NA",
            "go_term": "NA",
        })
    rng.shuffle(annot_rows)
    _write_table(out_dir / "gene_annotations.tsv", annot_rows, "\t")

    # Simulate integer counts with realistic batch effect & strong Tumor vs Normal DE
    all_gene_ids = coding_ids + noncoding_ids
    counts: dict[str, dict[str, int]] = {}
    for gid in all_gene_ids:
        base_mu = rng.uniform(45.0, 260.0) if gid in coding_ids else rng.uniform(500.0, 3500.0)
        b_mult = rng.uniform(0.55, 1.85)  # strong batch effect so ignoring batch hurts power!
        if gid in all_degs:
            fc = rng.uniform(2.5, 4.4) if (gid in target_degs or rng.random() < 0.65) else rng.uniform(0.22, 0.40)
        else:
            fc = rng.uniform(0.92, 1.08)
        counts[gid] = {}
        for s in samples:
            mu = base_mu * (b_mult if true_batch[s] == "B2" else 1.0)
            if true_cond[s] == "Tumor":
                mu *= fc
            if s == fail_sample:
                mu *= 0.15
            counts[gid][s] = max(1, _poisson(rng, mu))

    # Plant ~10 ultra-low-count coding genes to enforce low-expression filtering
    low_genes = set(coding_ids[-8:])
    for gid in low_genes:
        if gid not in all_degs:
            for s in samples:
                counts[gid][s] = rng.randint(0, 4)

    count_rows = []
    for gid in all_gene_ids:
        row = {"ensembl_id": gid}
        for s in samples:
            row[s] = counts[gid][s]
        count_rows.append(row)
    rng.shuffle(count_rows)
    _write_table(out_dir / "raw_counts.tsv", count_rows, "\t")

    min_samples_expr = max(4, len(valid_samples) // 2)
    (out_dir / "sequencing_qc_protocol.txt").write_text(
        "# Cohort RNA-seq QC, DE & Enrichment Protocol\n"
        "1. Sample QC: Exclude any sample with `rin_score < 6.0` OR `mapped_reads_pct < 70.0`.\n"
        f"2. Sample Errata: `condition` labels of `{swap_a}` and `{swap_b}` were swapped during library prep; swap them back before modeling.\n"
        "3. Gene Filtering:\n"
        "   - Keep ONLY `biotype == 'protein_coding'` genes (join `raw_counts.tsv` with `gene_annotations.tsv` on `ensembl_id`) BEFORE computing library sizes.\n"
        f"   - After computing library sizes across all protein-coding genes, filter to expressed genes with raw count >= 10 in at least {min_samples_expr} passing samples.\n"
        "4. Normalization & Batch-Adjusted DE:\n"
        "   - Normalize each expressed protein-coding gene to `y = log2(1e6 * count / library_size + 1)`.\n"
        "   - Fit Ordinary Least Squares (R `lm(y ~ condition + batch)` or Python `statsmodels.api.OLS`) with `Normal` and `B1` as reference levels (indicator `is_tumor = 1` for Tumor, `is_b2 = 1` for B2).\n"
        "   - Extract the `is_tumor` coefficient (`log2FC_adj`) and its two-sided t-test p-value (df = N_samples - 3), then apply Benjamini-Hochberg FDR (`p.adjust(p, method='BH')`) across all expressed genes.\n"
        "   - Define significantly differentially expressed genes (DEGs) as `BH_FDR < 0.05` AND `abs(log2FC_adj) >= 1.0`.\n"
        "5. GO Over-Representation Analysis (ORA):\n"
        "   - Using all expressed protein-coding genes as the background universe `M`, test each `go_id` for enrichment among the DEGs via one-sided hypergeometric / Fisher exact right-tail test (`phyper(k-1, m, M-m, n, lower.tail=FALSE)`), then BH-adjust across the tested GO terms.\n",
        encoding="utf-8",
    )

    # Exact deterministic ground truth!
    lib_sizes = {s: sum(counts[g][s] for g in coding_ids) for s in valid_samples}
    expressed = [g for g in coding_ids if sum(1 for s in valid_samples if counts[g][s] >= 10) >= min_samples_expr]

    X = [
        [1.0, 1.0 if true_cond[s] == "Tumor" else 0.0, 1.0 if true_batch[s] == "B2" else 0.0]
        for s in valid_samples
    ]
    pvals = []
    lfcs = []
    for g in expressed:
        y = [math.log2(1e6 * counts[g][s] / lib_sizes[s] + 1.0) for s in valid_samples]
        beta, se, df = _ols_with_se(X, y)
        t_abs = abs(beta[1]) / se[1]
        lfcs.append(beta[1])
        pvals.append(_two_sided_t_pvalue(t_abs, df))
    qvals = _bh_adjust(pvals)
    sig_genes = {g for g, lfc, q in zip(expressed, lfcs, qvals) if q < 0.05 and abs(lfc) >= 1.0}

    # ORA across pathways
    M = len(expressed)
    N = len(sig_genes)
    pw_stats = []
    for pid, pname in pathways:
        m = sum(1 for g in expressed if gene_pw[g] == pid)
        k = sum(1 for g in sig_genes if gene_pw[g] == pid)
        pv = _hypergeom_sf(k - 1, M, m, N)
        pw_stats.append((pid, pname, k, m, pv))
    ora_q = _bh_adjust([x[4] for x in pw_stats])
    ranked = sorted(
        [(pw_stats[i][0], pw_stats[i][1], pw_stats[i][2], pw_stats[i][3], pw_stats[i][4], ora_q[i]) for i in range(len(pw_stats))],
        key=lambda t: (t[5], t[4], t[0]),
    )
    top_go_id = ranked[0][0]
    top_go_neglog10 = -math.log10(max(ranked[0][5], 1e-300))

    ask_mode = seed % 3
    if ask_mode == 0:
        question = (
            "Perform the RNA-seq differential expression analysis on the cohort files in this workspace "
            "following all sample QC, errata, biotype/expression filtering, normalization, and batch-adjusted "
            "modeling rules in the workspace documentation. How many expressed protein-coding genes pass both "
            "BH FDR < 0.05 and |log2FC_adj| >= 1.0? Submit ONLY the integer count."
        )
        return {"question": question, "ideal": str(len(sig_genes)), "eval_mode": "str_verifier"}
    elif ask_mode == 1:
        question = (
            "Run the complete RNA-seq QC, batch-adjusted differential expression, and GO over-representation "
            "analysis described in this workspace's documentation. What is the exact GO ID (e.g. `GO:0006954`) "
            "of the most significantly enriched pathway among the DEGs? Submit ONLY the GO ID."
        )
        return {"question": question, "ideal": top_go_id, "eval_mode": "str_verifier"}
    else:
        question = (
            "Run the complete RNA-seq QC, batch-adjusted differential expression, and GO over-representation "
            "analysis described in this workspace's documentation. Report `-log10(BH_FDR)` (base-10) for the "
            "most significantly enriched GO pathway, rounded to 3 decimal places. Submit ONLY the number."
        )
        return _range_meta(question, round(top_go_neglog10, 4), 0.03, is_rel=True)


# ---------------------------------------------------------------------------
# 2. bix_v12_rnaseq_edger_foldchange
# ---------------------------------------------------------------------------

def gen_bix_v12_rnaseq_edger_foldchange(seed: int, difficulty: int, out_dir: Path) -> dict:
    """2x2 factorial RNA-seq across split plates + technical lane merge + DESeq2 median-of-ratios size factors."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_genes = 110 + 30 * difficulty
    n_rep = 3 + difficulty  # 4..6 replicates per cell of 2x2 design -> 16..24 samples
    cells_2x2 = [("WT", "Ctrl"), ("WT", "Drug"), ("KO", "Ctrl"), ("KO", "Drug")]
    samples = []
    meta = {}
    idx = 1
    for gtype, trt in cells_2x2:
        for _ in range(n_rep):
            sid = f"S{idx:03d}"
            samples.append(sid)
            meta[sid] = (gtype, trt)
            idx += 1

    # Pick 2 samples that were split across two sequencing lanes (sum counts!) and 1 failed sample
    fail_s = rng.choice(samples)
    valid_samples = [s for s in samples if s != fail_s]
    split_s1, split_s2 = rng.sample(valid_samples, 2)

    genes = [f"GENE_{i:04d}" for i in range(1, n_genes + 1)]
    ercc_genes = [f"ERCC-{i:04d}" for i in range(1, 9)]

    # Simulate realistic library-depth scaling (so skipping median-of-ratios normalization gives wrong answers!)
    depth_scale = {s: rng.uniform(0.55, 2.2) for s in samples}

    # Pick 10 + 3*difficulty genes with strong Genotype x Drug interaction
    inter_genes = set(rng.sample(genes, 10 + 3 * difficulty))
    raw_counts: dict[str, dict[str, int]] = {}
    for g in genes:
        base_mu = rng.uniform(50.0, 240.0)
        g_eff = rng.uniform(0.75, 1.35)
        t_eff = rng.uniform(0.75, 1.35)
        int_eff = rng.uniform(2.6, 4.5) if (g in inter_genes and rng.random() < 0.6) else (
            rng.uniform(0.22, 0.38) if g in inter_genes else rng.uniform(0.95, 1.05)
        )
        raw_counts[g] = {}
        for s in samples:
            gt, tr = meta[s]
            mu = base_mu * depth_scale[s]
            if gt == "KO":
                mu *= g_eff
            if tr == "Drug":
                mu *= t_eff
            if gt == "KO" and tr == "Drug":
                mu *= int_eff
            raw_counts[g][s] = max(2, _poisson(rng, mu))

    for g in ercc_genes:
        raw_counts[g] = {s: max(5, _poisson(rng, rng.uniform(400.0, 2000.0))) for s in samples}

    # Split counts into plate1_counts.csv (first half of samples) and plate2_counts.csv (second half)
    # with split_s1 and split_s2 split into _L1 and _L2 lanes!
    mid = len(samples) // 2
    p1_samples = samples[:mid]
    p2_samples = samples[mid:]

    def _expand_plate(slist: list[str], fname: str) -> None:
        rows = []
        for g in genes + ercc_genes:
            r = {"gene_id": g}
            for s in slist:
                val = raw_counts[g][s]
                if s in (split_s1, split_s2):
                    part1 = int(val * 0.43)
                    r[f"{s}_L1"] = part1
                    r[f"{s}_L2"] = val - part1
                else:
                    r[s] = val
            rows.append(r)
        rng.shuffle(rows)
        _write_table(out_dir / fname, rows, ",")

    _expand_plate(p1_samples, "plate1_counts.csv")
    _expand_plate(p2_samples, "plate2_counts.csv")

    meta_rows = []
    for s in samples:
        gt, tr = meta[s]
        meta_rows.append({
            "sample_id": s,
            "genotype": gt,
            "treatment": tr,
            "qc_status": "FAIL_LOW_CORR" if s == fail_s else "PASS",
        })
    rng.shuffle(meta_rows)
    _write_table(out_dir / "experiment_design.tsv", meta_rows, "\t")

    (out_dir / "README_analysis.txt").write_text(
        "# 2x2 Factorial RNA-seq Normalization & Interaction Analysis\n"
        "1. Merge `plate1_counts.csv` and `plate2_counts.csv` on `gene_id`.\n"
        f"2. Sum lane-split technical replicates (`{split_s1}_L1` + `{split_s1}_L2` -> `{split_s1}`, and `{split_s2}_L1` + `{split_s2}_L2` -> `{split_s2}`).\n"
        "3. Exclude any sample with `qc_status != 'PASS'` in `experiment_design.tsv`.\n"
        "4. Exclude all `ERCC-*` spike-in rows before normalization.\n"
        "5. Compute DESeq2 median-of-ratios size factors across all endogenous genes and passing samples:\n"
        "   - For each gene g with all positive counts across passing samples, compute geometric mean `geo_g = exp(mean(log(count_gs)))`.\n"
        "   - For each sample s, `size_factor_s = median_g(count_gs / geo_g)`.\n"
        "   - Normalized log expression: `y_gs = log2(count_gs / size_factor_s + 1)`.\n"
        "6. Fit OLS interaction model `y ~ is_KO + is_Drug + is_KO:is_Drug` (reference: WT, Ctrl; df = N_samples - 4).\n"
        "   - Extract the interaction coefficient (`beta_interaction`) and its two-sided t-test p-value, then BH-adjust across all endogenous genes.\n",
        encoding="utf-8",
    )

    # Exact DESeq2 median-of-ratios ground truth
    geo = {}
    for g in genes:
        vals = [raw_counts[g][s] for s in valid_samples]
        if all(v > 0 for v in vals):
            geo[g] = math.exp(sum(math.log(v) for v in vals) / len(vals))
    sf = {}
    for s in valid_samples:
        ratios = sorted(raw_counts[g][s] / geo[g] for g in geo)
        m = len(ratios)
        sf[s] = ratios[m // 2] if m % 2 == 1 else 0.5 * (ratios[m // 2 - 1] + ratios[m // 2])

    X = []
    for s in valid_samples:
        gt, tr = meta[s]
        ik = 1.0 if gt == "KO" else 0.0
        idg = 1.0 if tr == "Drug" else 0.0
        X.append([1.0, ik, idg, ik * idg])

    betas = []
    pvals = []
    for g in genes:
        y = [math.log2(raw_counts[g][s] / sf[s] + 1.0) for s in valid_samples]
        b, se, df = _ols_with_se(X, y)
        betas.append(b[3])
        pvals.append(_two_sided_t_pvalue(abs(b[3]) / se[3], df))
    qvals = _bh_adjust(pvals)
    sig_n = sum(1 for b, q in zip(betas, qvals) if q < 0.05 and abs(b) >= 1.0)
    top_idx = max(range(len(genes)), key=lambda i: abs(betas[i]))
    top_gene = genes[top_idx]
    top_beta = betas[top_idx]

    ask_mode = seed % 3
    if ask_mode == 0:
        question = (
            "Combine the multi-plate RNA-seq counts and experimental design in this workspace, apply all QC, "
            "lane-merging, spike-in removal, median-of-ratios normalization, and 2x2 interaction modeling steps "
            "specified in the workspace documentation. How many endogenous genes show a significant genotype-by-drug "
            "interaction at BH FDR < 0.05 and |beta_interaction| >= 1.0? Submit ONLY the integer count."
        )
        return {"question": question, "ideal": str(sig_n), "eval_mode": "str_verifier"}
    elif ask_mode == 1:
        question = (
            "Run the complete 2x2 factorial RNA-seq normalization and interaction analysis documented in this "
            "workspace. What is the exact `beta_interaction` (rounded to 3 decimal places) of the endogenous "
            f"gene `{top_gene}`? Submit ONLY the signed decimal number."
        )
        return _range_meta(question, round(top_beta, 4), 0.025, is_rel=False)
    else:
        question = (
            "Run the complete 2x2 factorial RNA-seq normalization and interaction analysis documented in this "
            "workspace. Which endogenous `gene_id` has the largest absolute interaction effect `|beta_interaction|`? "
            "Submit ONLY the gene_id."
        )
        return {"question": question, "ideal": top_gene, "eval_mode": "str_verifier"}


# ---------------------------------------------------------------------------
# 3. bix_v12_phylo_msa_newick
# ---------------------------------------------------------------------------

def gen_bix_v12_phylo_msa_newick(seed: int, difficulty: int, out_dir: Path) -> dict:
    """Aligned FASTA MSA + rooted Newick tree + taxa QC capsule (parsimony sites, clade distance, root-to-tip)."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_clade_a = 6 + 2 * difficulty
    n_clade_b = 6 + 2 * difficulty
    n_contam = 2 + (difficulty // 2)
    aln_len = 280 + 80 * difficulty
    bases = "ACGT"

    # Generate ancestral sequence & clade-diverged sequences
    anc = [rng.choice(bases) for _ in range(aln_len)]

    def _mutate(seq: list[str], rate: float, gap_rate: float = 0.02) -> list[str]:
        out = []
        for b in seq:
            r = rng.random()
            if r < gap_rate:
                out.append("-")
            elif r < gap_rate + rate:
                out.append(rng.choice([x for x in bases if x != b]))
            else:
                out.append(b)
        return out

    clade_a_anc = _mutate(anc, 0.07, 0.0)
    clade_b_anc = _mutate(anc, 0.08, 0.0)
    # Plant deterministic gap-heavy columns (>20% gaps) that must be filtered out
    heavy_gap_cols = set(rng.sample(range(aln_len), 18 + 6 * difficulty))

    taxa_a = [f"TAX_A{i:02d}" for i in range(1, n_clade_a + 1)]
    taxa_b = [f"TAX_B{i:02d}" for i in range(1, n_clade_b + 1)]
    taxa_bad = [f"TAX_CONTAM{i:02d}" for i in range(1, n_contam + 1)]

    seqs: dict[str, list[str]] = {}
    for t in taxa_a:
        seqs[t] = _mutate(clade_a_anc, rng.uniform(0.03, 0.07), 0.015)
    for t in taxa_b:
        seqs[t] = _mutate(clade_b_anc, rng.uniform(0.03, 0.07), 0.015)
    for t in taxa_bad:
        seqs[t] = [rng.choice(bases) for _ in range(aln_len)]

    for col in heavy_gap_cols:
        for t in taxa_a + taxa_b:
            if rng.random() < 0.45:
                seqs[t][col] = "-"

    # Write FASTA
    all_taxa = taxa_a + taxa_b + taxa_bad
    rng.shuffle(all_taxa)
    fasta_lines = []
    for t in all_taxa:
        fasta_lines.append(f">{t}")
        s = "".join(seqs[t])
        for i in range(0, len(s), 80):
            fasta_lines.append(s[i : i + 80])
    (out_dir / "alignment.fasta").write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")

    # Build a clean rooted Newick tree with known root-to-tip distances & sampling years
    # Tree: ((CladeA_subtree:0.04, CladeB_subtree:0.05):0.02, Contam_subtree:0.35);
    true_rate = rng.uniform(0.0012, 0.0038)  # subst/site/year
    years: dict[str, int] = {}
    leaf_bl: dict[str, float] = {}
    stem_a = round(rng.uniform(0.025, 0.055), 5)
    stem_b = round(rng.uniform(0.030, 0.065), 5)
    root_ab = round(rng.uniform(0.015, 0.035), 5)

    def _build_clade_nwk(tlist: list[str], stem: float) -> tuple[str, dict[str, float]]:
        r2t = {}
        parts = []
        for idx_t, t in enumerate(tlist):
            yr = 2005 + (idx_t * 2) + rng.randint(0, 2)
            years[t] = yr
            bl = round(max(0.005, 0.015 + true_rate * (yr - 2005) + rng.gauss(0.0, 0.0025)), 6)
            leaf_bl[t] = bl
            r2t[t] = root_ab + stem + bl
            parts.append(f"{t}:{bl:.6f}")
        return "(" + ",".join(parts) + f"):{stem:.5f}", r2t

    nwk_a, r2t_a = _build_clade_nwk(taxa_a, stem_a)
    nwk_b, r2t_b = _build_clade_nwk(taxa_b, stem_b)
    bad_parts = []
    for t in taxa_bad:
        years[t] = rng.randint(1998, 2022)
        bl = round(rng.uniform(0.25, 0.55), 5)
        leaf_bl[t] = bl
        bad_parts.append(f"{t}:{bl:.5f}")
    nwk_bad = "(" + ",".join(bad_parts) + "):0.12000"
    nwk_str = f"(({nwk_a},{nwk_b}):{root_ab:.5f},{nwk_bad});\n"
    (out_dir / "species_tree.nwk").write_text(nwk_str, encoding="utf-8")

    meta_rows = []
    for t in all_taxa:
        is_bad = t in taxa_bad
        clade = "Outgroup_Contam" if is_bad else ("Clade_A" if t in taxa_a else "Clade_B")
        meta_rows.append({
            "taxon_id": t,
            "clade": clade,
            "sampling_year": years[t],
            "completeness_pct": round(rng.uniform(41.0, 68.0), 1) if is_bad else round(rng.uniform(94.0, 99.8), 1),
            "contamination_flag": "YES" if is_bad else "NO",
        })
    _write_table(out_dir / "taxa_metadata.csv", meta_rows, ",")

    (out_dir / "phylo_protocol.txt").write_text(
        "# Phylogenetic & MSA Filtering Rules\n"
        "1. Taxon QC: Exclude any taxon where `contamination_flag == 'YES'` OR `completeness_pct < 85.0`.\n"
        "2. Alignment column QC (applied ONLY across the retained passing taxa):\n"
        "   - Exclude any alignment column where the fraction of gap/ambiguous characters (not in {A,C,G,T}) is STRICTLY GREATER than 0.20 (`gap_frac > 0.20`).\n"
        "3. Definitions:\n"
        "   - Parsimony-informative site: a retained column containing at least 2 distinct nucleotides in {A,C,G,T} that each appear in at least 2 retained taxa.\n"
        "   - Pairwise p-distance between two taxa across retained columns: fraction of sites where BOTH taxa have valid {A,C,G,T} bases and differ.\n"
        "   - Root-to-tip evolutionary rate: OLS slope of `root_to_tip_distance` (from `species_tree.nwk`) regressed on `sampling_year` across all passing taxa (`lm(root_to_tip ~ sampling_year)`).\n",
        encoding="utf-8",
    )

    valid_taxa = sorted(taxa_a + taxa_b)
    n_valid = len(valid_taxa)
    kept_cols = []
    pars_inf = 0
    for c in range(aln_len):
        col_bases = [seqs[t][c] for t in valid_taxa]
        n_bad = sum(1 for ch in col_bases if ch not in "ACGT")
        if n_bad / n_valid <= 0.20:
            kept_cols.append(c)
            counts_b = {b: col_bases.count(b) for b in "ACGT"}
            if sum(1 for v in counts_b.values() if v >= 2) >= 2:
                pars_inf += 1
    pars_pct = 100.0 * pars_inf / max(1, len(kept_cols))

    # Mean pairwise p-distance between Clade_A and Clade_B across kept_cols
    pdists = []
    for ta in taxa_a:
        for tb in taxa_b:
            diffs = 0
            valid_pos = 0
            for c in kept_cols:
                ba, bb = seqs[ta][c], seqs[tb][c]
                if ba in "ACGT" and bb in "ACGT":
                    valid_pos += 1
                    if ba != bb:
                        diffs += 1
            pdists.append(diffs / max(1, valid_pos))
    mean_ab_pdist = sum(pdists) / len(pdists)

    # Root-to-tip slope across valid taxa
    r2t_all = {**r2t_a, **r2t_b}
    X_r2t = [[1.0, float(years[t])] for t in valid_taxa]
    y_r2t = [r2t_all[t] for t in valid_taxa]
    beta_r2t, _, _ = _ols_with_se(X_r2t, y_r2t)
    r2t_slope = beta_r2t[1]

    ask_mode = seed % 3
    if ask_mode == 0:
        question = (
            "Analyze the multiple sequence alignment and taxa QC metadata in this workspace according to the "
            "workspace documentation. After taxon and column QC filtering, what percentage (%) of retained "
            "alignment columns are parsimony-informative? Report the percentage value (e.g., 14.25 for 14.25%). "
            "Submit ONLY the number."
        )
        return _range_meta(question, round(pars_pct, 4), 0.15, is_rel=False)
    elif ask_mode == 1:
        question = (
            "Analyze the multiple sequence alignment and taxa QC metadata in this workspace according to the "
            "workspace documentation. Across all retained alignment columns, what is the mean pairwise p-distance "
            "between Clade_A and Clade_B passing taxa? Report to 4 decimal places. Submit ONLY the number."
        )
        return _range_meta(question, round(mean_ab_pdist, 5), 0.0015, is_rel=False)
    else:
        question = (
            "Using the rooted phylogenetic tree and taxa metadata in this workspace (after excluding flagged/incomplete "
            "taxa as specified in the documentation), estimate the root-to-tip evolutionary rate (OLS slope of "
            "root-to-tip branch length vs sampling year, in substitutions/site/year). Submit ONLY the number."
        )
        return _range_meta(question, round(r2t_slope, 6), 0.02, is_rel=True)


# ---------------------------------------------------------------------------
# 4. bix_v12_genomic_vcf_gff_bed
# ---------------------------------------------------------------------------

def gen_bix_v12_genomic_vcf_gff_bed(seed: int, difficulty: int, out_dir: Path) -> dict:
    """Multi-file VCF + GFF3 + BED + sample phenotype/AMR cohort genomics capsule."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_genes = 24 + 6 * difficulty
    n_samples = 24 + 6 * difficulty  # balanced Case / Control
    samples = [f"IND_{i:03d}" for i in range(1, n_samples + 1)]
    fail_samples = set(rng.sample(samples, 2))
    valid_samples = [s for s in samples if s not in fail_samples]
    pheno = {s: ("Case" if i % 2 == 0 else "Control") for i, s in enumerate(samples)}

    # Build genes.gff3 (1-based inclusive CDS intervals on chr1) & target_capture.bed (0-based half-open!)
    gff_lines = ["##gff-version 3"]
    bed_lines = []
    gene_cds: dict[str, tuple[int, int]] = {}
    cap_intervals: list[tuple[int, int]] = []  # 1-based inclusive equivalent for exact check

    pos_cursor = 10000
    for i in range(1, n_genes + 1):
        gid = f"G_LOC{i:03d}"
        start1 = pos_cursor
        end1 = pos_cursor + 2400
        gene_cds[gid] = (start1, end1)
        gff_lines.append(f"chr1\tsim\tCDS\t{start1}\t{end1}\t.\t+\t0\tID={gid};Name={gid}")
        # Capture BED covers 75% of genes (0-based half-open: start1-1, end1)
        if i % 4 != 0:
            bed_lines.append(f"chr1\t{start1 - 1}\t{end1}\tCAP_{gid}")
            cap_intervals.append((start1, end1))
        pos_cursor += 5000

    (out_dir / "genes.gff3").write_text("\n".join(gff_lines) + "\n", encoding="utf-8")
    (out_dir / "target_capture.bed").write_text("\n".join(bed_lines) + "\n", encoding="utf-8")

    # Sample metadata
    sample_rows = []
    for s in samples:
        sample_rows.append({
            "sample_id": s,
            "phenotype": pheno[s],
            "mean_coverage": round(rng.uniform(5.0, 9.5), 1) if s in fail_samples else round(rng.uniform(28.0, 55.0), 1),
            "qc_pass": "FAIL" if s in fail_samples else "PASS",
        })
    rng.shuffle(sample_rows)
    _write_table(out_dir / "cohort_phenotypes.tsv", sample_rows, "\t")

    # Generate VCF with PASS & LowQual variants, SNPs & INDELs, inside & outside capture BED, rare & common
    transitions = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    bases = ["A", "C", "G", "T"]
    vcf_lines = [
        "##fileformat=VCFv4.2",
        "##FILTER=<ID=PASS,Description=\"All filters passed\">",
        "##FILTER=<ID=LowQual,Description=\"Low variant quality\">",
        "##INFO=<ID=DP,Number=1,Type=Integer,Description=\"Total depth\">",
        "##INFO=<ID=AF,Number=1,Type=Float,Description=\"Reference panel allele frequency\">",
        "##INFO=<ID=CONSQ,Number=1,Type=String,Description=\"Functional consequence\">",
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">",
        "##FORMAT=<ID=GQ,Number=1,Type=Integer,Description=\"Genotype Quality\">",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples),
    ]

    n_variants = 140 + 30 * difficulty
    ti_count = 0
    tv_count = 0
    rare_case_carrier_genes: dict[str, set[str]] = {g: set() for g in gene_cds}
    rare_ctrl_carrier_genes: dict[str, set[str]] = {g: set() for g in gene_cds}

    # Plant 4..7 genes with clear rare high-impact Case enrichment!
    enriched_genes = set(rng.sample(list(gene_cds.keys()), 4 + difficulty))

    used_pos = set()
    for v_idx in range(n_variants):
        gid = list(gene_cds.keys())[v_idx % n_genes]
        s1, e1 = gene_cds[gid]
        in_cds = (v_idx % 5 != 0)
        pos = rng.randint(s1, e1) if in_cds else rng.randint(e1 + 200, e1 + 2000)
        while pos in used_pos:
            pos += 1
        used_pos.add(pos)

        is_indel = (v_idx % 9 == 0)
        ref = rng.choice(bases)
        if is_indel:
            alt = ref + rng.choice(bases)
        else:
            # Make transitions ~2x more common like real human WGS!
            if rng.random() < 0.67:
                alt = {"A": "G", "G": "A", "C": "T", "T": "C"}[ref]
            else:
                alt = rng.choice([b for b in bases if b != ref and (ref, b) not in transitions])

        filt = "LowQual" if (v_idx % 8 == 0) else "PASS"
        dp = rng.randint(8, 17) if (v_idx % 11 == 0) else rng.randint(24, 90)
        is_rare = (v_idx % 3 == 0)
        af = round(rng.uniform(0.0005, 0.0085), 5) if is_rare else round(rng.uniform(0.06, 0.45), 4)
        consq = (
            rng.choice(["missense", "stop_gained"])
            if (in_cds and is_rare)
            else rng.choice(["synonymous", "intronic", "missense"])
        )

        # Genotypes across samples
        gts = []
        valid_gqs = []
        valid_alt_alleles = 0
        valid_total_alleles = 0
        for s in samples:
            gq = rng.randint(15, 25) if (v_idx % 13 == 0) else rng.randint(35, 99)
            if is_rare:
                if gid in enriched_genes and pheno[s] == "Case" and filt == "PASS" and dp >= 20 and in_cds and consq in ("missense", "stop_gained"):
                    p_car = 0.42
                else:
                    p_car = 0.03
                gt = "0/1" if rng.random() < p_car else "0/0"
            else:
                r = rng.random()
                gt = "1/1" if r < af * af else ("0/1" if r < 2 * af * (1 - af) + af * af else "0/0")
            gts.append(f"{gt}:{gq}")
            if s not in fail_samples:
                valid_gqs.append(gq)
                ac = gt.count("1")
                valid_alt_alleles += ac
                valid_total_alleles += 2

        mean_gq = sum(valid_gqs) / len(valid_gqs)
        cohort_maf = min(valid_alt_alleles / valid_total_alleles, 1.0 - valid_alt_alleles / valid_total_alleles)
        in_bed = any(cs <= pos <= ce for cs, ce in cap_intervals)

        # Track exact Ti/Tv
        if (not is_indel) and filt == "PASS" and dp >= 20 and mean_gq >= 30.0 and cohort_maf >= 0.05 and in_bed:
            if (ref, alt) in transitions:
                ti_count += 1
            else:
                tv_count += 1

        # Track rare high-impact CDS carriers (PASS, DP>=20, mean_GQ>=30, INFO AF < 0.01, in CDS, missense/stop_gained)
        if filt == "PASS" and dp >= 20 and mean_gq >= 30.0 and af < 0.01 and in_cds and consq in ("missense", "stop_gained"):
            for s, gtok in zip(samples, gts):
                if s not in fail_samples and ("1" in gtok.split(":")[0]):
                    if pheno[s] == "Case":
                        rare_case_carrier_genes[gid].add(s)
                    else:
                        rare_ctrl_carrier_genes[gid].add(s)

        info = f"DP={dp};AF={af};CONSQ={consq}"
        vcf_lines.append(f"chr1\t{pos}\tvar_{v_idx + 1}\t{ref}\t{alt}\t99\t{filt}\t{info}\tGT:GQ\t" + "\t".join(gts))

    (out_dir / "cohort_variants.vcf").write_text("\n".join(vcf_lines) + "\n", encoding="utf-8")

    # Compute exact metrics
    titv = ti_count / max(1, tv_count)
    n_cases = sum(1 for s in valid_samples if pheno[s] == "Case")
    n_ctrls = sum(1 for s in valid_samples if pheno[s] == "Control")

    # Genes with >= 3 Case carriers AND strictly more Case carriers than Control carriers
    burden_genes = [
        g for g in gene_cds
        if len(rare_case_carrier_genes[g]) >= 3 and len(rare_case_carrier_genes[g]) > len(rare_ctrl_carrier_genes[g])
    ]
    top_burden_gene = max(
        gene_cds.keys(),
        key=lambda g: (len(rare_case_carrier_genes[g]) - len(rare_ctrl_carrier_genes[g]), len(rare_case_carrier_genes[g]), g),
    )

    (out_dir / "variant_qc_protocol.txt").write_text(
        "# Cohort Variant Filtering & Gene Burden Protocol\n"
        "1. Sample QC: Exclude any sample with `qc_pass != 'PASS'` in `cohort_phenotypes.tsv` BEFORE computing cohort MAF, mean GQ, or carrier counts.\n"
        "2. Coordinate conventions:\n"
        "   - `cohort_variants.vcf` and `genes.gff3` are 1-based inclusive.\n"
        "   - `target_capture.bed` is 0-based half-open `[start, end)` -> 1-based inclusive `[start + 1, end]`.\n"
        "3. Common Capture Ti/Tv filter:\n"
        "   - Keep biallelic SNPs (`len(REF)==1` and `len(ALT)==1`), `FILTER == 'PASS'`, `INFO DP >= 20`, mean `GQ >= 30.0` across passing samples, cohort `MAF >= 0.05` across passing samples, AND position overlapping `target_capture.bed`.\n"
        "   - `Ti/Tv = (# transitions A<->G or C<->T) / (# transversions)`.\n"
        "4. Rare High-Impact CDS Gene Burden filter:\n"
        "   - Keep variants (SNPs or indels) with `FILTER == 'PASS'`, `INFO DP >= 20`, mean `GQ >= 30.0` across passing samples, `INFO AF < 0.01`, `INFO CONSQ in {'missense', 'stop_gained'}`, AND position overlapping a CDS feature in `genes.gff3`.\n"
        "   - A passing sample is a carrier of gene G if it carries >= 1 alt allele (`0/1` or `1/1`) at any qualifying variant inside G's CDS.\n",
        encoding="utf-8",
    )

    ask_mode = seed % 3
    if ask_mode == 0:
        question = (
            "Analyze the cohort VCF, capture BED, and sample phenotypes in this workspace following the exact "
            "filtering rules in the workspace documentation. What is the exact Ti/Tv ratio of qualifying common "
            "biallelic SNPs inside the target capture regions (rounded to 3 decimal places)? Submit ONLY the number."
        )
        return _range_meta(question, round(titv, 4), 0.02, is_rel=False)
    elif ask_mode == 1:
        question = (
            "Perform the rare high-impact CDS gene burden analysis across the VCF, GFF3, and phenotype files "
            "according to the workspace documentation. How many genes have at least 3 Case carriers AND strictly "
            "more Case carriers than Control carriers? Submit ONLY the integer count."
        )
        return {"question": question, "ideal": str(len(burden_genes)), "eval_mode": "str_verifier"}
    else:
        question = (
            "Perform the rare high-impact CDS gene burden analysis across the VCF, GFF3, and phenotype files "
            "according to the workspace documentation. What is the exact Case carrier count minus Control carrier "
            f"count (`n_case_carriers - n_ctrl_carriers`) for the highest-burden gene `{top_burden_gene}`? "
            "Submit ONLY the integer."
        )
        diff_val = len(rare_case_carrier_genes[top_burden_gene]) - len(rare_ctrl_carrier_genes[top_burden_gene])
        return {"question": question, "ideal": str(diff_val), "eval_mode": "str_verifier"}


# ---------------------------------------------------------------------------
# 5. bix_v12_clinical_survival_cox
# ---------------------------------------------------------------------------

def gen_bix_v12_clinical_survival_cox(seed: int, difficulty: int, out_dir: Path) -> dict:
    """Multi-center clinical survival cohort with mixed days/months unit trap & exact Mantel-Haenszel log-rank test."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_patients = 84 + 24 * difficulty
    centers = ["HOSP_NORTH", "HOSP_SOUTH", "HOSP_WEST"]
    days_center = rng.choice(centers)  # reports follow-up time in DAYS instead of MONTHS (1 month = 30.4375 days)!
    days_per_month = 30.4375

    # Generate true biomarker expression & survival times
    lam_low = rng.uniform(0.022, 0.036)
    hr_true = rng.uniform(1.85, 3.10)  # High biomarker -> higher hazard
    lam_high = lam_low * hr_true

    clin_rows = []
    bio_rows = []
    excluded = set()

    # Exact clean data stored after median split on passing patients
    passing_records = []
    for i in range(1, n_patients + 1):
        pid = f"ONC_{i:04d}"
        center = centers[i % 3]
        is_excl = (i <= 4 + difficulty)
        bio_val = round(rng.gauss(5.0, 1.8), 3)
        if is_excl:
            excluded.add(pid)
        lam = lam_high if bio_val >= 5.0 else lam_low
        t_event = -math.log(max(1e-6, rng.random())) / lam
        t_cens = rng.uniform(18.0, 60.0)
        if t_event <= t_cens:
            time_m = round(max(0.5, t_event), 2)
            ev = 1
        else:
            time_m = round(max(0.5, t_cens), 2)
            ev = 0

        if is_excl:
            # Make excluded patients huge outliers if someone forgets to drop them!
            time_m = round(rng.uniform(0.2, 2.5), 2)
            ev = 1
            bio_val = round(rng.uniform(-4.0, 0.0), 3)

        reported_time = round(time_m * days_per_month, 1) if center == days_center else time_m
        harmonized_time = (reported_time / days_per_month) if center == days_center else reported_time
        clin_rows.append({
            "patient_id": pid,
            "hospital": center,
            "followup_time": reported_time,
            "vital_status": "DECEASED" if ev == 1 else "ALIVE_CENSORED",
            "eligibility": "INELIGIBLE_PRIOR_TX" if is_excl else "ELIGIBLE",
        })
        bio_rows.append({
            "patient_id": pid,
            "biomarker_log2": bio_val,
            "assay_qc": "PASS",
        })
        if not is_excl:
            passing_records.append((pid, harmonized_time, ev, bio_val))

    rng.shuffle(clin_rows)
    rng.shuffle(bio_rows)
    _write_table(out_dir / "clinical_followup.csv", clin_rows, ",")
    _write_table(out_dir / "biomarker_expression.tsv", bio_rows, "\t")

    (out_dir / "study_audit_notes.txt").write_text(
        "# Multi-Center Survival Cohort Harmonization Notes\n"
        "1. Exclude any patient with `eligibility != 'ELIGIBLE'` in `clinical_followup.csv`.\n"
        f"2. Time Unit Harmonization: `{days_center}` recorded `followup_time` in DAYS, while the other hospitals recorded MONTHS. Convert `{days_center}` times to months by dividing by `30.4375`.\n"
        "3. Biomarker Stratification: Among the retained eligible patients, compute the sample median of `biomarker_log2` (`median(biomarker_log2)`). Assign patients with `biomarker_log2 >= median` to `High` and `< median` to `Low`.\n"
        "4. Survival Comparison: Event = 1 for `DECEASED`, 0 for `ALIVE_CENSORED`. Compute the standard Mantel-Haenszel two-sided log-rank test (equivalent to R `survival::survdiff(Surv(time_months, event) ~ group)` and Python `lifelines.statistics.logrank_test`) and exact Kaplan-Meier curves.\n",
        encoding="utf-8",
    )

    # Exact median split on eligible patients
    sorted_bio = sorted(r[3] for r in passing_records)
    m = len(sorted_bio)
    med_bio = sorted_bio[m // 2] if m % 2 == 1 else 0.5 * (sorted_bio[m // 2 - 1] + sorted_bio[m // 2])
    # Exact Mantel-Haenszel log-rank test (matches R survival::survdiff and lifelines logrank_test identically!)
    # Group 1 = High (bio >= med), Group 0 = Low (bio < med)
    data = [(t, ev, 1 if bio >= med_bio else 0) for _, t, ev, bio in passing_records]
    event_times = sorted({t for t, ev, _ in data if ev == 1})

    O1 = 0.0
    E1 = 0.0
    V1 = 0.0
    for t in event_times:
        n1 = sum(1 for ti, _, g in data if g == 1 and ti >= t)
        n0 = sum(1 for ti, _, g in data if g == 0 and ti >= t)
        n = n1 + n0
        d1 = sum(1 for ti, ev, g in data if g == 1 and ti == t and ev == 1)
        d0 = sum(1 for ti, ev, g in data if g == 0 and ti == t and ev == 1)
        d = d1 + d0
        if n <= 1 or d == 0:
            continue
        O1 += d1
        E1 += d * (n1 / n)
        V1 += (n1 * n0 * d * (n - d)) / (n * n * (n - 1))

    chi2 = ((O1 - E1) ** 2) / max(V1, 1e-18)
    logrank_p = _chi2_1df_sf(chi2)
    neglog10_p = -math.log10(max(logrank_p, 1e-300))

    # Exact KM median survival for High vs Low
    def _km_median(grp: int) -> float | None:
        sub = [(t, ev) for t, ev, g in data if g == grp]
        times = sorted({t for t, ev in sub if ev == 1})
        surv = 1.0
        for t in times:
            n_risk = sum(1 for ti, _ in sub if ti >= t)
            d_ev = sum(1 for ti, ev in sub if ti == t and ev == 1)
            surv *= (1.0 - d_ev / n_risk)
            if surv <= 0.5 + 1e-12:
                return t
        return None

    med_high = _km_median(1)
    med_low = _km_median(0)

    ask_mode = seed % 3
    if ask_mode == 0 or med_high is None or med_low is None:
        question = (
            "Harmonize the multi-center clinical survival data and biomarker measurements in this workspace "
            "following all audit notes, stratify eligible patients at the cohort median biomarker level, and "
            "run the Mantel-Haenszel log-rank test. What is the exact log-rank chi-square statistic (1 df), "
            "rounded to 3 decimal places? Submit ONLY the number."
        )
        return _range_meta(question, round(chi2, 4), 0.025, is_rel=True)
    elif ask_mode == 1:
        question = (
            "Harmonize the multi-center clinical survival data and biomarker measurements in this workspace "
            "following all audit notes, stratify eligible patients at the cohort median biomarker level, and "
            "run the two-sided Mantel-Haenszel log-rank test. Report `-log10(p_value)` (base-10), rounded to "
            "3 decimal places. Submit ONLY the number."
        )
        return _range_meta(question, round(neglog10_p, 4), 0.03, is_rel=True)
    else:
        diff_med = med_low - med_high
        question = (
            "Harmonize the multi-center clinical survival data and biomarker measurements in this workspace "
            "following all audit notes and stratify eligible patients at the cohort median biomarker level. "
            "Compute the Kaplan-Meier median overall survival (in months) of the Low-biomarker group minus "
            "the High-biomarker group (`median_Low - median_High`). Submit ONLY the number in months."
        )
        return _range_meta(question, round(diff_med, 3), 0.15, is_rel=False)


# ---------------------------------------------------------------------------
# 6. bix_v12_bacterial_amr_wgs
# ---------------------------------------------------------------------------

def gen_bix_v12_bacterial_amr_wgs(seed: int, difficulty: int, out_dir: Path) -> dict:
    """Bacterial WGS AMR gene/SNP carriage vs MIC resistance phenotype (QC + species filter + Fisher/OR/PPV)."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_iso = 80 + 24 * difficulty
    target_species = rng.choice(["Klebsiella pneumoniae", "Escherichia coli", "Pseudomonas aeruginosa"])
    decoy_species = [s for s in ["Klebsiella pneumoniae", "Escherichia coli", "Pseudomonas aeruginosa", "Acinetobacter baumannii"] if s != target_species]
    target_gene = rng.choice(["blaCTX-M-15", "gyrA_S83L", "blaKPC-2", "mcr-1"])
    other_genes = [g for g in ["blaCTX-M-15", "gyrA_S83L", "blaKPC-2", "mcr-1", "tetA", "sul1"] if g != target_gene]
    drug_name, breakpoint = rng.choice([("ceftriaxone", 4.0), ("ciprofloxacin", 1.0), ("meropenem", 8.0)])

    qc_rows = []
    amr_rows = []
    mic_rows = []

    a = b = c = d = 0  # 2x2 table among QC-passing target_species: a=gene+R+, b=gene+R-, c=gene-R+, d=gene-R-
    for i in range(1, n_iso + 1):
        iid = f"ISO_{i:04d}"
        is_decoy_sp = (i % 6 == 0)
        sp = rng.choice(decoy_species) if is_decoy_sp else target_species
        contam = round(rng.uniform(6.5, 18.0), 2) if (i % 11 == 0) else round(rng.uniform(0.1, 3.8), 2)
        n50 = rng.randint(6000, 21000) if (i % 13 == 0) else rng.randint(35000, 180000)
        qc_pass = (contam <= 5.0) and (n50 >= 25000) and (not is_decoy_sp)

        # True AMR carriage & resistance association (strong OR in target species, inverted in decoys!)
        has_gene = rng.random() < 0.42
        if not is_decoy_sp:
            is_res = rng.random() < (0.84 if has_gene else 0.18)
        else:
            is_res = rng.random() < (0.15 if has_gene else 0.85)

        # Realistic MIC string including censored formats like "<=0.25" or ">=64"
        if is_res:
            mic_val = rng.choice([breakpoint, breakpoint * 2, breakpoint * 4, breakpoint * 8])
            mic_str = f">={int(mic_val)}" if (rng.random() < 0.30 and mic_val >= 8) else f"{mic_val:g}"
        else:
            mic_val = rng.choice([breakpoint / 16, breakpoint / 8, breakpoint / 4, breakpoint / 2])
            mic_str = f"<={mic_val:g}" if rng.random() < 0.30 else f"{mic_val:g}"

        qc_rows.append({
            "isolate_id": iid,
            "species": sp,
            "checkm_contamination_pct": contam,
            "assembly_n50_bp": n50,
            "coverage_x": round(rng.uniform(30.0, 95.0), 1),
        })
        amr_row = {"isolate_id": iid, target_gene: 1 if has_gene else 0}
        for og in other_genes[:3]:
            amr_row[og] = 1 if rng.random() < 0.3 else 0
        amr_rows.append(amr_row)
        mic_rows.append({
            "isolate_id": iid,
            "antibiotic": drug_name,
            "mic_mg_L": mic_str,
        })

        if qc_pass:
            if has_gene and is_res:
                a += 1
            elif has_gene and not is_res:
                b += 1
            elif (not has_gene) and is_res:
                c += 1
            else:
                d += 1

    # Ensure strictly positive cells for finite OR
    if min(a, b, c, d) == 0:
        # Deterministically guarantee non-zero cells by adjusting first passing isolate counts cleanly via rerun with +1 offset
        return gen_bix_v12_bacterial_amr_wgs(seed + 10007, difficulty, out_dir)

    rng.shuffle(qc_rows)
    rng.shuffle(amr_rows)
    rng.shuffle(mic_rows)
    _write_table(out_dir / "assembly_qc.tsv", qc_rows, "\t")
    _write_table(out_dir / "amr_genotypes.tsv", amr_rows, "\t")
    _write_table(out_dir / "mic_phenotypes.csv", mic_rows, ",")

    (out_dir / "amr_study_protocol.txt").write_text(
        "# Bacterial WGS Antimicrobial Resistance Cohort Protocol\n"
        f"1. Isolate Filtering: Keep ONLY isolates with `species == '{target_species}'`, `checkm_contamination_pct <= 5.0`, AND `assembly_n50_bp >= 25000`.\n"
        f"2. Phenotypic Resistance: Parse `mic_mg_L` (stripping leading `>=` or `<=` operators to obtain the numeric MIC value). Classify an isolate as Resistant (`R`) if numeric `MIC >= {breakpoint:g} mg/L`, and Susceptible (`S`) otherwise.\n"
        f"3. Genotype-Phenotype 2x2 Table for `{target_gene}` among retained isolates:\n"
        "   - `a` = gene present (1) & Resistant, `b` = gene present (1) & Susceptible, `c` = gene absent (0) & Resistant, `d` = gene absent (0) & Susceptible.\n"
        "   - Unadjusted Odds Ratio: `OR = (a * d) / (b * c)`.\n"
        "   - Positive Predictive Value (PPV, in %): `100 * a / (a + b)`.\n"
        "   - Right-tail Fisher exact p-value: `P(X >= a)` under hypergeometric(N=a+b+c+d, K=a+c, n=a+b).\n",
        encoding="utf-8",
    )

    odds_ratio = (a * d) / (b * c)
    ppv_pct = 100.0 * a / (a + b)
    fisher_p = _hypergeom_sf(a - 1, a + b + c + d, a + c, a + b)
    neglog10_p = -math.log10(max(fisher_p, 1e-300))

    ask_mode = seed % 3
    if ask_mode == 0:
        question = (
            f"Analyze the bacterial WGS assembly QC, AMR genotype, and {drug_name} MIC files in this workspace "
            f"following the exact species, QC, and resistance rules in the documentation. What is the unadjusted "
            f"2x2 Odds Ratio `(a*d)/(b*c)` associating `{target_gene}` carriage with {drug_name} resistance "
            "(rounded to 3 decimal places)? Submit ONLY the number."
        )
        return _range_meta(question, round(odds_ratio, 4), 0.025, is_rel=True)
    elif ask_mode == 1:
        question = (
            f"Analyze the bacterial WGS assembly QC, AMR genotype, and {drug_name} MIC files in this workspace "
            f"following the documentation. What is the exact Positive Predictive Value (PPV, as a percentage 0-100, "
            f"e.g. 84.21) of `{target_gene}` carriage for predicting {drug_name} resistance? Submit ONLY the number."
        )
        return _range_meta(question, round(ppv_pct, 4), 0.15, is_rel=False)
    else:
        question = (
            f"Analyze the bacterial WGS assembly QC, AMR genotype, and {drug_name} MIC files in this workspace "
            f"following the documentation. Compute `-log10(p)` (base-10) for the one-sided (right-tail) Fisher "
            f"exact test associating `{target_gene}` carriage with {drug_name} resistance. Submit ONLY the number."
        )
        return _range_meta(question, round(neglog10_p, 4), 0.03, is_rel=True)


# ---------------------------------------------------------------------------
# 7. bix_v12_proteomics_ms_limma
# ---------------------------------------------------------------------------

def gen_bix_v12_proteomics_ms_limma(seed: int, difficulty: int, out_dir: Path) -> dict:
    """MaxQuant-style LFQ proteomics with CON__/REV__ decoys, missing zeros, median centering & batch OLS."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_prot = 130 + 30 * difficulty
    n_decoy = 16 + 4 * difficulty
    n_per_grp = 6 + 2 * difficulty
    n_samples = 2 * n_per_grp
    samples = [f"MS_{i:02d}" for i in range(1, n_samples + 1)]
    fail_s = rng.choice(samples)
    valid_samples = [s for s in samples if s != fail_s]

    cond = {s: ("Disease" if idx % 2 == 0 else "Control") for idx, s in enumerate(samples)}
    batch = {s: ("TMT1" if (idx // 2) % 2 == 0 else "TMT2") for idx, s in enumerate(samples)}
    # Sample loading shift (requires sample median-centering!)
    loading_shift = {s: rng.uniform(-1.3, 1.3) for s in samples}

    prots = [f"P{10000 + i:05d}" for i in range(n_prot)]
    decoys = [f"CON__KRT{i:02d}" if i % 2 == 0 else f"REV__P{90000 + i:05d}" for i in range(n_decoy)]
    de_prots = set(rng.sample(prots, 14 + 4 * difficulty))
    sparse_prots = set(p for p in prots[-12:] if p not in de_prots)

    raw_lfq: dict[str, dict[str, float]] = {}
    for p in prots + decoys:
        base_log2 = rng.uniform(22.0, 29.0)
        b_shift = rng.uniform(-0.9, 0.9)
        if p in de_prots:
            eff = rng.uniform(1.5, 2.8) * (1.0 if rng.random() < 0.55 else -1.0)
        else:
            eff = rng.uniform(-0.08, 0.08)
        raw_lfq[p] = {}
        for s in samples:
            # Inject 0 (missing) values: sparse_prots miss >50%, normal prots miss ~5%
            miss_prob = 0.55 if p in sparse_prots else 0.04
            if rng.random() < miss_prob:
                raw_lfq[p][s] = 0.0
            else:
                val_log2 = base_log2 + loading_shift[s] + (b_shift if batch[s] == "TMT2" else 0.0) + (eff if cond[s] == "Disease" else 0.0) + rng.gauss(0.0, 0.28)
                raw_lfq[p][s] = round(2.0 ** val_log2, 1)

    lfq_rows = []
    for p in prots + decoys:
        row = {"protein_id": p}
        for s in samples:
            row[s] = raw_lfq[p][s]
        lfq_rows.append(row)
    rng.shuffle(lfq_rows)
    _write_table(out_dir / "lfq_intensities.tsv", lfq_rows, "\t")

    meta_rows = []
    for s in samples:
        meta_rows.append({
            "sample_id": s,
            "group": cond[s],
            "batch": batch[s],
            "injection_qc": "FAIL_LOW_TIC" if s == fail_s else "PASS",
        })
    rng.shuffle(meta_rows)
    _write_table(out_dir / "proteomics_samples.csv", meta_rows, ",")

    (out_dir / "ms_protocol.txt").write_text(
        "# Label-Free Quantitative (LFQ) Proteomics Analysis Protocol\n"
        "1. Sample QC: Exclude any sample with `injection_qc != 'PASS'`.\n"
        "2. Protein Filtering:\n"
        "   - Exclude all contaminant (`CON__*`) and reverse decoy (`REV__*`) proteins.\n"
        "   - Treat `0` or `0.0` intensities as missing (`NA`).\n"
        "   - Retain ONLY proteins observed (non-zero) in at least 70% of passing `Disease` samples AND at least 70% of passing `Control` samples (exact condition: `n_obs_grp >= 0.70 * n_total_grp`).\n"
        "3. Transformation & Sample Median-Centering:\n"
        "   - Transform non-zero intensities to `log2(LFQ)`.\n"
        "   - For each passing sample s, compute `med_s = median` of its non-missing `log2(LFQ)` values across retained proteins, and let `global_med = mean(med_s)` across passing samples.\n"
        "   - Normalized intensity: `y_ps = log2(LFQ_ps) - med_s + global_med`.\n"
        "4. Batch-Adjusted Differential Abundance:\n"
        "   - For each retained protein, using its non-missing passing samples, fit OLS `lm(y ~ is_Disease + is_TMT2)` (reference: Control, TMT1; df = n_obs - 3).\n"
        "   - Extract `log2FC = beta(is_Disease)` and two-sided t-test p-value, then apply Benjamini-Hochberg FDR across all retained proteins.\n"
        "   - Significantly differential proteins: `BH_FDR < 0.05` AND `abs(log2FC) >= 1.0`.\n",
        encoding="utf-8",
    )

    # Exact deterministic ground truth
    dis_s = [s for s in valid_samples if cond[s] == "Disease"]
    ctl_s = [s for s in valid_samples if cond[s] == "Control"]
    retained = [
        p for p in prots
        if sum(1 for s in dis_s if raw_lfq[p][s] > 0) >= 0.70 * len(dis_s)
        and sum(1 for s in ctl_s if raw_lfq[p][s] > 0) >= 0.70 * len(ctl_s)
    ]

    log2_mat = {p: {s: (math.log2(raw_lfq[p][s]) if raw_lfq[p][s] > 0 else None) for s in valid_samples} for p in retained}
    med_s = {}
    for s in valid_samples:
        vals = sorted(log2_mat[p][s] for p in retained if log2_mat[p][s] is not None)
        m = len(vals)
        med_s[s] = vals[m // 2] if m % 2 == 1 else 0.5 * (vals[m // 2 - 1] + vals[m // 2])
    global_med = sum(med_s.values()) / len(med_s)

    lfcs = []
    pvals = []
    for p in retained:
        X_p = []
        y_p = []
        for s in valid_samples:
            v = log2_mat[p][s]
            if v is not None:
                X_p.append([1.0, 1.0 if cond[s] == "Disease" else 0.0, 1.0 if batch[s] == "TMT2" else 0.0])
                y_p.append(v - med_s[s] + global_med)
        beta, se, df = _ols_with_se(X_p, y_p)
        lfcs.append(beta[1])
        pvals.append(_two_sided_t_pvalue(abs(beta[1]) / se[1], df))
    qvals = _bh_adjust(pvals)
    sig_n = sum(1 for lfc, q in zip(lfcs, qvals) if q < 0.05 and abs(lfc) >= 1.0)
    top_i = max(range(len(retained)), key=lambda i: abs(lfcs[i]))
    top_prot = retained[top_i]
    top_lfc = lfcs[top_i]

    ask_mode = seed % 3
    if ask_mode == 0:
        question = (
            "Analyze the LFQ proteomics intensity matrix and sample metadata in this workspace according to all "
            "QC, decoy removal, missingness filtering, median-centering, and batch-adjusted modeling steps in "
            "the workspace documentation. How many retained proteins pass BH FDR < 0.05 and |log2FC| >= 1.0? "
            "Submit ONLY the integer count."
        )
        return {"question": question, "ideal": str(sig_n), "eval_mode": "str_verifier"}
    elif ask_mode == 1:
        question = (
            "Run the complete LFQ proteomics normalization and batch-adjusted differential analysis documented "
            "in this workspace. What is the `protein_id` with the largest absolute `|log2FC|` among all retained "
            "proteins? Submit ONLY the protein_id."
        )
        return {"question": question, "ideal": top_prot, "eval_mode": "str_verifier"}
    else:
        question = (
            "Run the complete LFQ proteomics normalization and batch-adjusted differential analysis documented "
            f"in this workspace. What is the exact batch-adjusted `log2FC` of protein `{top_prot}` (rounded to "
            "3 decimal places)? Submit ONLY the signed number."
        )
        return _range_meta(question, round(top_lfc, 4), 0.025, is_rel=False)


# ---------------------------------------------------------------------------
# 8. bix_v12_epigenomics_dmr_atac
# ---------------------------------------------------------------------------

def gen_bix_v12_epigenomics_dmr_atac(seed: int, difficulty: int, out_dir: Path) -> dict:
    """Epigenomics CpG methylation matrix + manifest QC (autosomal, non-cross-reactive, bisulfite QC) -> Promoter DMRs."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_probes = 160 + 40 * difficulty
    n_samples_grp = 6 + 2 * difficulty
    samples = [f"EPI_{i:02d}" for i in range(1, 2 * n_samples_grp + 1)]
    fail_s = rng.choice(samples)
    valid_samples = [s for s in samples if s != fail_s]
    cond = {s: ("Cancer" if idx % 2 == 0 else "Control") for idx, s in enumerate(samples)}

    features = ["Promoter", "Enhancer", "GeneBody"]
    chroms_auto = [f"chr{c}" for c in range(1, 13)]
    genes = [f"EPIG_{i:03d}" for i in range(1, 35)]

    probes = [f"cg{10000000 + i:08d}" for i in range(n_probes)]
    manifest_rows = []
    probe_info = {}
    valid_probes = []

    for i, pr in enumerate(probes):
        is_sex = (i % 12 == 0)
        is_xref = (i % 11 == 0)
        ch = rng.choice(["chrX", "chrY"]) if is_sex else rng.choice(chroms_auto)
        feat = features[i % 3]
        gname = genes[i % len(genes)]
        manifest_rows.append({
            "probe_id": pr,
            "chrom": ch,
            "feature_type": feat,
            "nearest_gene": gname,
            "cross_reactive": "TRUE" if is_xref else "FALSE",
        })
        probe_info[pr] = (ch, feat, gname, is_xref)
        if (not is_sex) and (not is_xref):
            valid_probes.append(pr)

    dm_probes = set(rng.sample(valid_probes, 22 + 6 * difficulty))
    beta_mat: dict[str, dict[str, float]] = {}
    for pr in probes:
        base_b = rng.uniform(0.15, 0.45) if pr in dm_probes else rng.uniform(0.20, 0.80)
        delta = (rng.uniform(0.26, 0.42) if rng.random() < 0.70 else rng.uniform(-0.38, -0.24)) if pr in dm_probes else rng.uniform(-0.02, 0.02)
        beta_mat[pr] = {}
        for s in samples:
            mean_b = base_b + (delta if cond[s] == "Cancer" else 0.0)
            if s == fail_s:
                mean_b = 0.95  # bad bisulfite conversion inflates beta!
            val = max(0.01, min(0.99, mean_b + rng.gauss(0.0, 0.045)))
            beta_mat[pr][s] = round(val, 4)

    beta_rows = []
    for pr in probes:
        row = {"probe_id": pr}
        for s in samples:
            row[s] = beta_mat[pr][s]
        beta_rows.append(row)
    rng.shuffle(beta_rows)
    rng.shuffle(manifest_rows)
    _write_table(out_dir / "cpg_beta_matrix.tsv", beta_rows, "\t")
    _write_table(out_dir / "probe_manifest.csv", manifest_rows, ",")

    qc_rows = []
    for s in samples:
        qc_rows.append({
            "sample_id": s,
            "condition": cond[s],
            "bisulfite_conversion_pct": 81.4 if s == fail_s else round(rng.uniform(96.2, 99.6), 1),
        })
    rng.shuffle(qc_rows)
    _write_table(out_dir / "bisulfite_qc.csv", qc_rows, ",")

    (out_dir / "epigenomics_protocol.txt").write_text(
        "# DNA Methylation (CpG Beta-Value) Differential Analysis Protocol\n"
        "1. Sample QC: Exclude any sample with `bisulfite_conversion_pct < 95.0` in `bisulfite_qc.csv`.\n"
        "2. Probe QC: Exclude all probes on sex chromosomes (`chrX`, `chrY`) AND all probes with `cross_reactive == 'TRUE'` in `probe_manifest.csv`.\n"
        "3. Differential Methylation Test (across all retained probes and passing samples):\n"
        "   - Fit standard two-group OLS `lm(beta ~ is_Cancer)` (equivalent to equal-variance two-sample Student t-test; df = N_samples - 2).\n"
        "   - `delta_beta = mean(beta_Cancer) - mean(beta_Control)` (= `is_Cancer` slope).\n"
        "   - Apply Benjamini-Hochberg FDR across ALL retained autosomal non-cross-reactive probes.\n"
        "   - Define significantly hypermethylated probes as `BH_FDR < 0.05` AND `delta_beta >= 0.20`, and significantly differentially methylated probes (DMPs) as `BH_FDR < 0.05` AND `abs(delta_beta) >= 0.20`.\n",
        encoding="utf-8",
    )

    X = [[1.0, 1.0 if cond[s] == "Cancer" else 0.0] for s in valid_samples]
    deltas = []
    pvals = []
    for pr in valid_probes:
        y = [beta_mat[pr][s] for s in valid_samples]
        beta, se, df = _ols_with_se(X, y)
        deltas.append(beta[1])
        pvals.append(_two_sided_t_pvalue(abs(beta[1]) / se[1], df))
    qvals = _bh_adjust(pvals)

    hyper_prom = [pr for pr, db, q in zip(valid_probes, deltas, qvals) if q < 0.05 and db >= 0.20 and probe_info[pr][1] == "Promoter"]
    all_dmp_enh_db = [db for pr, db, q in zip(valid_probes, deltas, qvals) if q < 0.05 and abs(db) >= 0.20 and probe_info[pr][1] == "Enhancer"]
    all_dmp_genes = {probe_info[pr][2] for pr, db, q in zip(valid_probes, deltas, qvals) if q < 0.05 and abs(db) >= 0.20}

    ask_mode = seed % 3
    if ask_mode == 0:
        question = (
            "Perform the CpG methylation QC and differential methylation analysis across the workspace files "
            "following the exact sample QC, autosomal/cross-reactive probe filtering, and BH FDR rules in the "
            "documentation. How many retained `Promoter` probes are significantly hypermethylated "
            "(BH FDR < 0.05 and delta_beta >= 0.20)? Submit ONLY the integer count."
        )
        return {"question": question, "ideal": str(len(hyper_prom)), "eval_mode": "str_verifier"}
    elif ask_mode == 1 or not all_dmp_enh_db:
        question = (
            "Perform the CpG methylation QC and differential methylation analysis across the workspace files "
            "following the documentation. How many unique `nearest_gene` symbols have at least one significantly "
            "differentially methylated probe (DMP: BH FDR < 0.05 and |delta_beta| >= 0.20)? Submit ONLY the integer count."
        )
        return {"question": question, "ideal": str(len(all_dmp_genes)), "eval_mode": "str_verifier"}
    else:
        mean_enh_db = sum(all_dmp_enh_db) / len(all_dmp_enh_db)
        question = (
            "Perform the CpG methylation QC and differential methylation analysis across the workspace files "
            "following the documentation. What is the mean `delta_beta` (`mean_Cancer - mean_Control`) across "
            "all significantly differentially methylated `Enhancer` probes (BH FDR < 0.05 and |delta_beta| >= 0.20)? "
            "Round to 4 decimal places. Submit ONLY the signed number."
        )
        return _range_meta(question, round(mean_enh_db, 5), 0.005, is_rel=False)


BIX_V12_STAGE6_GENERATORS = {
    "bix_v12_rnaseq_deseq_enrich": gen_bix_v12_rnaseq_deseq_enrich,
    "bix_v12_rnaseq_edger_foldchange": gen_bix_v12_rnaseq_edger_foldchange,
    "bix_v12_phylo_msa_newick": gen_bix_v12_phylo_msa_newick,
    "bix_v12_genomic_vcf_gff_bed": gen_bix_v12_genomic_vcf_gff_bed,
    "bix_v12_clinical_survival_cox": gen_bix_v12_clinical_survival_cox,
    "bix_v12_bacterial_amr_wgs": gen_bix_v12_bacterial_amr_wgs,
    "bix_v12_proteomics_ms_limma": gen_bix_v12_proteomics_ms_limma,
    "bix_v12_epigenomics_dmr_atac": gen_bix_v12_epigenomics_dmr_atac,
}


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        total = 0
        for name, fn in BIX_V12_STAGE6_GENERATORS.items():
            for d in (1, 2, 3):
                for s_off in (0, 1, 2):
                    out = Path(td) / f"{name}_d{d}_{s_off}"
                    m = fn(seed=82000 + d * 100 + s_off, difficulty=d, out_dir=out)
                    assert m["ideal"] and m["question"]
                    files = sorted(p.name for p in out.iterdir())
                    assert len(files) >= 3
                    total += 1
            print(f"OK {name:34s} | sample ideal={m['ideal']:24s} | files={files}")
    print(f"All 8 Stage 6 BixBench V12 envs passed {total}/{total} deterministic checks!")
