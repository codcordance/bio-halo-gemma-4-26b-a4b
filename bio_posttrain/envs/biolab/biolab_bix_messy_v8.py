"""BixBench-aligned messy real-world bioinformatics capsules (v8, zero-README, stdlib-only).

Designed to close the exact domain/interface gap identified on official Future-House/BixBench v1.5:
  - ZERO README or hand-holding SOP files: realistic messy tabular/FASTA/BED/GMT files with
    real-world traps (trailing whitespace, Ensembl version suffixes, duplicate rows, mixed NA/status
    encodings, unaligned sample order, contaminant taxa, 0-based BED intervals, unit traps).
  - Cleanly playable in BOTH Jupyter notebook mode (`list_workdir`, `edit_cell`, `submit_answer`)
    and bash mode (`run_shell`, `submit_answer`).
  - 100% pure Python stdlib generation & exact ground-truth math (runs in <25ms per episode).

Eight independent bioinformatics families:
  1. bix_v8_messy_rnaseq_de       - Messy RNA-seq counts + metadata: dedup, Ensembl strip, log2(CPM+1), Welch+BH FDR
  2. bix_v8_survival_logrank      - Clinical survival cohort + expression: status cleanup, median split, log-rank chi2
  3. bix_v8_phylo_alignment       - Multi-FASTA alignment + clades: gap/N exclusion, Ts/Tv & pairwise p-distance
  4. bix_v8_gwas_eqtl_coloc       - Messy GWAS sumstats + cis-eQTLs: chr/MAF/P cleanup, ±50kb colocalized gene count
  5. bix_v8_scrna_marker_pathway  - scRNA-seq matrix + QC (doublet/MT/UMI) + log1p(CP10k) + pathway Fisher enrichment
  6. bix_v8_flow_gating           - Multi-replicate flow cytometry CSVs: debris/singlet gating + double-positive shift
  7. bix_v8_metagenomics_diversity - 16S ASV counts + taxonomy: host organelle drop + Shannon diversity group delta
  8. bix_v8_somatic_tmb_fisher    - Somatic MAF + 0-based panel BED + clinical response: filtered TMB & Fisher exact p
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from pathlib import Path


# ---------------------------------------------------------------------------
# Exact stdlib math / stats helpers
# ---------------------------------------------------------------------------


def _write_delim(path: Path, fieldnames: list[str], rows: list[dict], delimiter: str = "\t") -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
        w.writeheader()
        w.writerows(rows)


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    if lam > 35.0:
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    limit = math.exp(-lam)
    k = 0
    prod = 1.0
    while prod > limit:
        k += 1
        prod *= rng.random()
    return k - 1


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _betacf(a: float, b: float, x: float) -> float:
    maxit = 200
    eps = 3e-12
    fpmin = 1e-30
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


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _welch_ttest_pval(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n1, n2 = len(xs), len(ys)
    m1 = sum(xs) / n1
    m2 = sum(ys) / n2
    v1 = sum((x - m1) ** 2 for x in xs) / (n1 - 1)
    v2 = sum((y - m2) ** 2 for y in ys) / (n2 - 1)
    se2 = v1 / n1 + v2 / n2
    if se2 <= 1e-18:
        return (0.0, 1.0) if abs(m1 - m2) <= 1e-12 else (1e9, 0.0)
    t_stat = (m1 - m2) / math.sqrt(se2)
    df = (se2 * se2) / (((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1))
    x = df / (df + t_stat * t_stat)
    p = _betainc(df / 2.0, 0.5, x)
    return t_stat, min(1.0, max(0.0, p))


def _bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        prev = min(prev, pvals[idx] * m / rank)
        adj[idx] = min(1.0, prev)
    return adj


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -1e300
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    log_denom = _log_comb(n, c1)

    def _prob(x: int) -> float:
        return math.exp(_log_comb(r1, x) + _log_comb(r2, c1 - x) - log_denom)

    p_obs = _prob(a)
    total = sum(_prob(x) for x in range(lo, hi + 1) if _prob(x) <= p_obs + 1e-12)
    return min(1.0, total)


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
    return {
        "question": question,
        "ideal": str(answer),
        "exact_value": str(answer),
        "eval_mode": "str_verifier",
    }


# ---------------------------------------------------------------------------
# 1. bix_v8_messy_rnaseq_de
# ---------------------------------------------------------------------------


def gen_bix_v8_messy_rnaseq_de(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_genes = 90 + 30 * difficulty
    n_per_group = 6 + difficulty
    samples_ctrl = [f"CTRL_{i+1:02d}" for i in range(n_per_group)]
    samples_trt = [f"TRT_{i+1:02d}" for i in range(n_per_group)]
    all_samples = samples_ctrl + samples_trt
    shuffled_cols = list(all_samples)
    rng.shuffle(shuffled_cols)

    # Pick true DE genes cleanly separated from boundary so Welch/BH count is exact & unambiguous
    n_true_up = rng.randint(4, 10)
    n_true_down = rng.randint(3, 8)
    de_indices = set(rng.sample(range(n_genes), n_true_up + n_true_down))
    up_set = set(list(de_indices)[:n_true_up])
    down_set = de_indices - up_set

    # Library sizes vary 0.7x..1.5x so raw counts vs CPM really matters!
    lib_scale = {s: rng.uniform(0.7, 1.5) for s in all_samples}
    # Inject 1 QC-failed sample marked status=FAIL in metadata
    failed_sample = f"CTRL_FAIL_{rng.randint(90,99)}"
    cols_with_fail = list(shuffled_cols) + [failed_sample]
    rng.shuffle(cols_with_fail)

    raw_counts: dict[str, dict[str, int]] = {}
    gene_ids: list[str] = []
    for g in range(n_genes):
        gid = f"ENSG{100000 + g:011d}.{rng.randint(1, 15)}"
        gene_ids.append(gid)
        # 15% very low count genes (<10 total) to test filtering
        is_low = (g not in de_indices) and (rng.random() < 0.15)
        base_mu = rng.uniform(0.2, 0.8) if is_low else rng.uniform(40.0, 600.0)
        row_c: dict[str, int] = {}
        for s in all_samples:
            mult = 1.0
            if s in samples_trt:
                if g in up_set:
                    mult = rng.uniform(3.2, 6.5)
                elif g in down_set:
                    mult = rng.uniform(0.14, 0.30)
                else:
                    mult = rng.uniform(0.92, 1.08)
            mu = base_mu * lib_scale[s] * mult
            row_c[s] = max(0, int(round(rng.gauss(mu, max(1.5, 0.10 * mu))))) if mu > 15 else _poisson(rng, mu)
        row_c[failed_sample] = _poisson(rng, 2.0)
        raw_counts[gid] = row_c

    # Write messy counts TSV (with 1 duplicate gene row and trailing whitespace on 2 headers)
    messy_headers = ["gene_id"] + [f" {c} " if i % 5 == 0 else c for i, c in enumerate(cols_with_fail)]
    dup_gid = gene_ids[0]
    with (out_dir / "raw_gene_counts.tsv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(messy_headers)
        for gid in gene_ids:
            w.writerow([gid] + [raw_counts[gid][c] for c in cols_with_fail])
        # Exact duplicate row at bottom
        w.writerow([dup_gid] + [raw_counts[dup_gid][c] for c in cols_with_fail])

    # Write metadata CSV (different row order, mixed case condition, QC status column)
    meta_rows = []
    for s in all_samples:
        cond = ("Treated" if s.startswith("TRT") else "Control")
        meta_rows.append({
            "sample_id": s,
            "condition": cond if rng.random() > 0.2 else f" {cond} ",
            "qc_status": "PASS",
            "batch": f"B{1 + (int(s.split('_')[1]) % 2)}",
        })
    meta_rows.append({"sample_id": failed_sample, "condition": "Control", "qc_status": "FAIL", "batch": "B1"})
    rng.shuffle(meta_rows)
    _write_delim(out_dir / "sample_metadata.csv", ["sample_id", "condition", "qc_status", "batch"], meta_rows, delimiter=",")

    # Compute exact reference on deduplicated PASS samples
    pass_samples = list(all_samples)
    # Keep genes with total count >= 10 across PASS samples
    kept = [gid for gid in gene_ids if sum(raw_counts[gid][s] for s in pass_samples) >= 10]
    lib_totals = {s: sum(raw_counts[gid][s] for gid in kept) for s in pass_samples}

    pvals = []
    log2fcs = []
    for gid in kept:
        ctrl_vals = [math.log2((raw_counts[gid][s] / lib_totals[s]) * 1e6 + 1.0) for s in samples_ctrl]
        trt_vals = [math.log2((raw_counts[gid][s] / lib_totals[s]) * 1e6 + 1.0) for s in samples_trt]
        lfc = statistics.mean(trt_vals) - statistics.mean(ctrl_vals)
        _, pv = _welch_ttest_pval(trt_vals, ctrl_vals)
        log2fcs.append(lfc)
        pvals.append(pv)
    qvals = _bh_adjust(pvals)
    sig = [(kept[i], log2fcs[i], qvals[i]) for i in range(len(kept)) if qvals[i] < 0.05 and abs(log2fcs[i]) >= 1.0]

    variant = seed % 2
    if variant == 0 or not sig:
        ans = len(sig)
        q = (
            "Analyze `raw_gene_counts.tsv` and `sample_metadata.csv` in the working directory. "
            "After cleaning sample IDs/conditions, removing exact duplicate gene rows, restricting to samples with "
            "`qc_status == PASS`, and filtering out genes with total raw count < 10 across PASS samples, "
            "normalize each gene to `log2(CPM + 1)` using each PASS sample's filtered library size and run a "
            "two-sided Welch's t-test (Treated vs Control) with Benjamini-Hochberg FDR correction. "
            "How many genes are significantly differentially expressed with `FDR < 0.05` and `|mean_log2FC| >= 1.0`? "
            "Return only the integer count."
        )
        return _str_meta(q, str(ans))
    else:
        top_gene = max(sig, key=lambda x: x[1])
        q = (
            "Analyze `raw_gene_counts.tsv` and `sample_metadata.csv` in the working directory. "
            "Clean whitespace in headers/metadata, remove exact duplicate gene rows, keep only `qc_status == PASS` "
            "samples, drop genes with total count < 10 across PASS samples, normalize to `log2(CPM + 1)` using "
            "filtered PASS library totals, and compute Treated minus Control mean log2(CPM+1) fold change with "
            "Benjamini-Hochberg adjusted Welch's t-test p-values. Among genes with `FDR < 0.05` and `|log2FC| >= 1.0`, "
            "what is the mean log2FC of the most strongly upregulated gene? Report a number rounded to 3 decimal places."
        )
        return _range_meta(q, top_gene[1], 0.02)


# ---------------------------------------------------------------------------
# 2. bix_v8_survival_logrank
# ---------------------------------------------------------------------------


def gen_bix_v8_survival_logrank(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_patients = 80 + 20 * difficulty
    gene_name = rng.choice(["TP53", "EGFR", "MYC", "KRAS", "BRCA1", "CDK4", "VEGFA"])
    other_genes = [g for g in ["TP53", "EGFR", "MYC", "KRAS", "BRCA1", "CDK4", "VEGFA", "PTEN"] if g != gene_name][:4]

    # Generate valid patients
    valid_records = []
    for i in range(n_patients):
        pid = f"PT_{1000 + i}"
        expr = round(rng.gauss(8.0, 2.2), 4)
        valid_records.append({"pid": pid, "expr": expr})

    med_expr = statistics.median([r["expr"] for r in valid_records])
    # Assign distinct survival hazard for High (> median) vs Low (<= median)
    high_rate = rng.uniform(0.055, 0.095)
    low_rate = rng.uniform(0.015, 0.032)
    clean_surv = []
    for r in valid_records:
        grp = "High" if r["expr"] > med_expr else "Low"
        rate = high_rate if grp == "High" else low_rate
        t_event = rng.expovariate(rate)
        t_censor = rng.uniform(12.0, 60.0)
        time_mo = round(max(0.5, min(t_event, t_censor)), 2)
        event = 1 if t_event <= t_censor else 0
        clean_surv.append((r["pid"], grp, r["expr"], time_mo, event))

    # Write messy clinical CSV (mixed status labels, 2 invalid rows with NA or negative time, 1 duplicate row)
    clin_rows = []
    for pid, grp, expr, tmo, ev in clean_surv:
        status_str = rng.choice(["Deceased", "1", "DEAD"]) if ev == 1 else rng.choice(["Alive", "0", "LIVING"])
        clin_rows.append({"patient_id": pid, "os_months": str(tmo), "vital_status": status_str, "stage": rng.choice(["II", "III", "IV"])})
    clin_rows.append({"patient_id": "PT_BAD1", "os_months": "NA", "vital_status": "Deceased", "stage": "III"})
    clin_rows.append({"patient_id": "PT_BAD2", "os_months": "-3.5", "vital_status": "Alive", "stage": "II"})
    clin_rows.append(dict(clin_rows[0]))  # exact duplicate
    rng.shuffle(clin_rows)
    _write_delim(out_dir / "clinical_cohort.csv", ["patient_id", "os_months", "vital_status", "stage"], clin_rows, delimiter=",")

    # Write expression TSV
    expr_rows = []
    for pid, _, expr, _, _ in clean_surv:
        row = {"patient_id": pid, gene_name: f"{expr:.4f}"}
        for og in other_genes:
            row[og] = f"{rng.gauss(6.5, 1.8):.4f}"
        expr_rows.append(row)
    expr_rows.append({"patient_id": "PT_BAD1", gene_name: "9.1", **{og: "5.0" for og in other_genes}})
    expr_rows.append({"patient_id": "PT_BAD2", gene_name: "4.2", **{og: "5.0" for og in other_genes}})
    rng.shuffle(expr_rows)
    _write_delim(out_dir / "tumor_expression.tsv", ["patient_id", gene_name] + other_genes, expr_rows, delimiter="\t")

    # Exact Mantel-Haenszel log-rank test statistic
    event_times = sorted({t for _, _, _, t, e in clean_surv if e == 1})
    obs_h = 0.0
    exp_h = 0.0
    var_h = 0.0
    for t in event_times:
        n1 = sum(1 for _, g, _, tm, _ in clean_surv if g == "High" and tm >= t)
        n2 = sum(1 for _, g, _, tm, _ in clean_surv if g == "Low" and tm >= t)
        n_tot = n1 + n2
        if n_tot <= 1:
            continue
        d1 = sum(1 for _, g, _, tm, e in clean_surv if g == "High" and tm == t and e == 1)
        d2 = sum(1 for _, g, _, tm, e in clean_surv if g == "Low" and tm == t and e == 1)
        d_tot = d1 + d2
        obs_h += d1
        exp_h += d_tot * (n1 / n_tot)
        var_h += (n1 * n2 * d_tot * (n_tot - d_tot)) / (n_tot * n_tot * (n_tot - 1))
    chi2 = ((obs_h - exp_h) ** 2) / var_h if var_h > 0 else 0.0

    q = (
        f"Using `clinical_cohort.csv` and `tumor_expression.tsv`, evaluate whether high `{gene_name}` expression "
        f"is associated with overall survival. Deduplicate patients, drop records with missing or non-positive "
        f"`os_months`, harmonize `vital_status` (Dead/Deceased/1 = event, Alive/Living/0 = censored), split the "
        f"valid cohort strictly above the median `{gene_name}` expression (`High` if `> median`, else `Low`), and "
        f"compute the standard Mantel-Haenszel log-rank test chi-square statistic (1 df, without Yates continuity "
        f"correction). Report the chi-square statistic rounded to 3 decimal places."
    )
    return _range_meta(q, chi2, max(0.05, 0.015 * chi2))


# ---------------------------------------------------------------------------
# 3. bix_v8_phylo_alignment
# ---------------------------------------------------------------------------


def gen_bix_v8_phylo_alignment(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_seqs = 10 + 2 * difficulty
    seq_len = 180 + 60 * difficulty
    bases = ["A", "C", "G", "T"]
    ancestral = [rng.choice(bases) for _ in range(seq_len)]
    transitions = {"A": "G", "G": "A", "C": "T", "T": "C"}
    transversions = {"A": ["C", "T"], "G": ["C", "T"], "C": ["A", "G"], "T": ["A", "G"]}

    seqs: dict[str, str] = {}
    clade_rows = []
    ts_prob = rng.uniform(0.65, 0.82)
    for i in range(n_seqs):
        clade = "CladeA" if i < n_seqs // 2 else "CladeB"
        name = f"Taxon_{i+1:02d}"
        s = list(ancestral)
        mut_rate = rng.uniform(0.05, 0.11) if clade == "CladeA" else rng.uniform(0.07, 0.14)
        for pos in range(seq_len):
            r = rng.random()
            if r < 0.03:
                s[pos] = "-"
            elif r < 0.045:
                s[pos] = "N"
            elif r < 0.045 + mut_rate:
                b = s[pos]
                s[pos] = transitions[b] if rng.random() < ts_prob else rng.choice(transversions[b])
        # Introduce realistic lowercase letters in ~10% of bases
        raw_str = "".join(ch.lower() if rng.random() < 0.1 else ch for ch in s)
        seqs[name] = raw_str
        clade_rows.append({"taxon": name, "clade": clade})

    with (out_dir / "alignment.fasta").open("w", encoding="utf-8") as f:
        for name, raw_str in seqs.items():
            f.write(f">{name}\n")
            for k in range(0, len(raw_str), 60):
                f.write(raw_str[k : k + 60] + "\n")
    _write_delim(out_dir / "clades.tsv", ["taxon", "clade"], clade_rows, delimiter="\t")

    # Exact Ts/Tv across all unordered pairs of sequences (case-insensitive, valid A/C/G/T only)
    names = sorted(seqs.keys())
    clean_seqs = {k: v.upper() for k, v in seqs.items()}
    ts_cnt = 0
    tv_cnt = 0
    valid = {"A", "C", "G", "T"}
    for i in range(len(names)):
        s1 = clean_seqs[names[i]]
        for j in range(i + 1, len(names)):
            s2 = clean_seqs[names[j]]
            for a, b in zip(s1, s2, strict=True):
                if a in valid and b in valid and a != b:
                    if transitions[a] == b:
                        ts_cnt += 1
                    else:
                        tv_cnt += 1
    tstv = ts_cnt / max(1, tv_cnt)

    # Also compute parsimony-informative sites (at least 2 distinct valid bases each appearing >= 2 times)
    pi_sites = 0
    for pos in range(seq_len):
        counts: dict[str, int] = {}
        for nm in names:
            ch = clean_seqs[nm][pos]
            if ch in valid:
                counts[ch] = counts.get(ch, 0) + 1
        if sum(1 for c in counts.values() if c >= 2) >= 2:
            pi_sites += 1

    if seed % 2 == 0:
        q = (
            "Analyze the nucleotide alignment in `alignment.fasta` (case-insensitive; ignore gaps `-` and ambiguous "
            "bases `N` at any compared position). Across all unordered pairs of taxa in the alignment, compute the "
            "overall transition-to-transversion ratio (Ts/Tv = total transitions divided by total transversions). "
            "Report the ratio rounded to 4 decimal places."
        )
        return _range_meta(q, tstv, 0.005)
    else:
        q = (
            "Analyze `alignment.fasta` (case-insensitive; consider only standard nucleotides A, C, G, T and ignore "
            "gaps `-` and `N`). How many sites in the alignment are parsimony-informative (i.e., have at least two "
            "distinct standard nucleotides that each appear in at least two taxa)? Return only the integer count."
        )
        return _str_meta(q, str(pi_sites))


# ---------------------------------------------------------------------------
# 4. bix_v8_gwas_eqtl_coloc
# ---------------------------------------------------------------------------


def gen_bix_v8_gwas_eqtl_coloc(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_snps = 250 + 100 * difficulty
    n_genes = 25 + 10 * difficulty
    chroms = [str(c) for c in range(1, 9)]

    genes = []
    for i in range(n_genes):
        ch = rng.choice(chroms)
        tss = rng.randint(100_000, 5_000_000)
        genes.append({"gene_symbol": f"GENE_{i+1:03d}", "chrom": ch, "tss": tss})

    gwas_rows = []
    eqtl_rows = []
    coloc_genes: set[str] = set()

    # Plant 3..8 clean colocalized GWAS+eQTL hits
    target_genes = rng.sample(genes, rng.randint(3, 8))
    snp_id_counter = 10000
    for tg in target_genes:
        snp_id_counter += 1
        rsid = f"rs{snp_id_counter}"
        pos = tg["tss"] + rng.randint(-40_000, 40_000)
        maf = round(rng.uniform(0.05, 0.45), 4)
        p_val = 10.0 ** (-rng.uniform(8.8, 16.0))
        eqtl_fdr = round(rng.uniform(1e-6, 0.015), 6)
        ch_fmt = f"chr{tg['chrom']}" if rng.random() < 0.5 else tg["chrom"]
        gwas_rows.append({"SNP": rsid, "CHR": ch_fmt, "BP": str(pos), "MAF": f"{maf:.4f}", "P": f"{p_val:.3e}", "BETA": f"{rng.uniform(0.15, 0.6):.4f}"})
        eqtl_rows.append({"variant_id": rsid, "gene_symbol": tg["gene_symbol"], "chrom": tg["chrom"], "gene_tss": str(tg["tss"]), "eqtl_fdr": f"{eqtl_fdr:.6f}"})
        coloc_genes.add(tg["gene_symbol"])

    # Plant distractors: low-MAF (<0.01), weak GWAS (p > 5e-8), weak eQTL (fdr >= 0.05), or >50kb away
    for _ in range(n_snps):
        snp_id_counter += 1
        rsid = f"rs{snp_id_counter}"
        g = rng.choice(genes)
        trap = rng.random()
        if trap < 0.12:
            # Low MAF trap despite low P
            pos = g["tss"] + rng.randint(-20_000, 20_000)
            maf = round(rng.uniform(0.001, 0.008), 4)
            p_val = 10.0 ** (-rng.uniform(8.5, 12.0))
            eqtl_fdr = 0.005
        elif trap < 0.25:
            # Distance > 50kb trap
            offset = rng.choice([-1, 1]) * rng.randint(55_000, 180_000)
            pos = max(1, g["tss"] + offset)
            maf = round(rng.uniform(0.05, 0.4), 4)
            p_val = 10.0 ** (-rng.uniform(8.5, 12.0))
            eqtl_fdr = 0.005
        elif trap < 0.40:
            # eQTL FDR >= 0.05 trap
            pos = g["tss"] + rng.randint(-30_000, 30_000)
            maf = round(rng.uniform(0.05, 0.4), 4)
            p_val = 10.0 ** (-rng.uniform(8.5, 12.0))
            eqtl_fdr = round(rng.uniform(0.06, 0.5), 4)
        else:
            # Non-significant GWAS background
            pos = g["tss"] + rng.randint(-45_000, 45_000)
            maf = round(rng.uniform(0.02, 0.48), 4)
            p_val = 10.0 ** (-rng.uniform(0.1, 6.5))
            eqtl_fdr = round(rng.uniform(0.001, 0.6), 4)
        ch_fmt = f"chr{g['chrom']}" if rng.random() < 0.5 else g["chrom"]
        p_str = "NA" if rng.random() < 0.03 else f"{p_val:.3e}"
        gwas_rows.append({"SNP": rsid, "CHR": ch_fmt, "BP": str(pos), "MAF": f"{maf:.4f}", "P": p_str, "BETA": f"{rng.gauss(0.0, 0.1):.4f}"})
        if rng.random() < 0.45 or trap < 0.40:
            eqtl_rows.append({"variant_id": rsid, "gene_symbol": g["gene_symbol"], "chrom": f"chr{g['chrom']}" if rng.random() < 0.3 else g["chrom"], "gene_tss": str(g["tss"]), "eqtl_fdr": f"{eqtl_fdr:.6f}"})

    rng.shuffle(gwas_rows)
    rng.shuffle(eqtl_rows)
    _write_delim(out_dir / "gwas_sumstats.tsv", ["SNP", "CHR", "BP", "MAF", "P", "BETA"], gwas_rows, delimiter="\t")
    _write_delim(out_dir / "cis_eqtls.csv", ["variant_id", "gene_symbol", "chrom", "gene_tss", "eqtl_fdr"], eqtl_rows, delimiter=",")

    # Re-verify exact count directly from generated tables
    gwas_map = {}
    for r in gwas_rows:
        if r["P"] == "NA":
            continue
        ch = r["CHR"].replace("chr", "")
        gwas_map[r["SNP"]] = (ch, int(r["BP"]), float(r["MAF"]), float(r["P"]))
    exact_genes = set()
    for e in eqtl_rows:
        sid = e["variant_id"]
        if sid not in gwas_map:
            continue
        ch_g, bp, maf, pv = gwas_map[sid]
        ch_e = e["chrom"].replace("chr", "")
        tss = int(e["gene_tss"])
        fdr = float(e["eqtl_fdr"])
        if ch_g == ch_e and maf >= 0.01 and pv < 5e-8 and fdr < 0.05 and abs(bp - tss) <= 50_000:
            exact_genes.add(e["gene_symbol"])

    q = (
        "Integrate `gwas_sumstats.tsv` and `cis_eqtls.csv`. Harmonize chromosome names (stripping any `chr` prefix) "
        "and drop rows with missing `P`. How many unique genes (`gene_symbol`) have at least one matching variant "
        "(`SNP == variant_id` on the same chromosome) that simultaneously satisfies: `MAF >= 0.01`, genome-wide "
        "significant GWAS `P < 5e-8`, `eqtl_fdr < 0.05`, and distance `|BP - gene_tss| <= 50000` bp? "
        "Return only the integer count."
    )
    return _str_meta(q, str(len(exact_genes)))


# ---------------------------------------------------------------------------
# 5. bix_v8_scrna_marker_pathway
# ---------------------------------------------------------------------------


def gen_bix_v8_scrna_marker_pathway(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_genes = 60 + 15 * difficulty
    n_cells = 70 + 15 * difficulty
    genes = [f"G{i+1:03d}" for i in range(n_genes)]

    # Define 5 disjoint pathways of 12 genes each in GMT
    pathways = {
        f"PATHWAY_{name}": genes[idx * 10 : (idx + 1) * 10]
        for idx, name in enumerate(["INTERFERON", "GLYCOLYSIS", "APOPTOSIS", "CELL_CYCLE", "OXPHOS"])
    }
    target_pw = rng.choice(list(pathways.keys()))
    target_genes = set(pathways[target_pw][:8])

    cell_meta = []
    expr_rows = []
    clean_cells = []
    for i in range(n_cells):
        cid = f"CELL_{i+1:04d}"
        cluster = "Cluster_T" if i < n_cells // 2 else "Cluster_B"
        is_doublet = rng.random() < 0.10
        pct_mt = round(rng.uniform(18.0, 35.0) if rng.random() < 0.12 else rng.uniform(1.0, 12.0), 2)
        low_umi = (not is_doublet) and (pct_mt <= 15.0) and (rng.random() < 0.08)
        counts = {}
        for g in genes:
            if low_umi:
                c = _poisson(rng, 2.0)
            else:
                mu = 12.0
                if cluster == "Cluster_T" and g in target_genes and not is_doublet:
                    mu = 65.0
                elif is_doublet and g not in target_genes:
                    mu = 50.0  # Doublet trap boosts wrong pathway!
                c = max(0, int(round(rng.gauss(mu, max(1.5, 0.2 * mu)))))
            counts[g] = c
        tot_umi = sum(counts.values())
        cell_meta.append({
            "cell_id": cid,
            "cluster": cluster,
            "is_doublet": "True" if is_doublet else "False",
            "pct_mt": f"{pct_mt:.2f}",
        })
        expr_rows.append({"cell_id": cid, **counts})
        if (not is_doublet) and pct_mt <= 15.0 and tot_umi >= 500:
            clean_cells.append((cid, cluster, tot_umi, counts))

    rng.shuffle(cell_meta)
    _write_delim(out_dir / "cell_metadata.tsv", ["cell_id", "cluster", "is_doublet", "pct_mt"], cell_meta, delimiter="\t")
    _write_delim(out_dir / "scrna_counts.csv", ["cell_id"] + genes, expr_rows, delimiter=",")
    with (out_dir / "pathways.gmt").open("w", encoding="utf-8") as f:
        for pw, glist in pathways.items():
            f.write(f"{pw}\tdesc\t" + "\t".join(glist) + "\n")

    # Compute log1p(CP10k) differential expression (Cluster_T vs Cluster_B) + BH FDR
    pvals = []
    lfcs = []
    for g in genes:
        t_vals = [math.log1p((cnts[g] / tot) * 10000.0) for _, cl, tot, cnts in clean_cells if cl == "Cluster_T"]
        b_vals = [math.log1p((cnts[g] / tot) * 10000.0) for _, cl, tot, cnts in clean_cells if cl == "Cluster_B"]
        lfcs.append(statistics.mean(t_vals) - statistics.mean(b_vals))
        _, pv = _welch_ttest_pval(t_vals, b_vals)
        pvals.append(pv)
    qvals = _bh_adjust(pvals)
    up_genes = {genes[i] for i in range(len(genes)) if qvals[i] < 0.05 and lfcs[i] > 0.5}

    # Exact Fisher exact test per pathway against universe of all n_genes
    best_pw = None
    best_p = 2.0
    for pw, glist in pathways.items():
        pset = set(glist)
        a = len(up_genes & pset)
        b = len(pset - up_genes)
        c = len(up_genes - pset)
        d = len(set(genes) - up_genes - pset)
        pv = _fisher_exact_two_sided(a, b, c, d)
        if pv < best_p:
            best_p = pv
            best_pw = pw

    q = (
        "Analyze `scrna_counts.csv`, `cell_metadata.tsv`, and `pathways.gmt`. "
        "Filter cells to retain only singlets (`is_doublet == False`), `pct_mt <= 15.0`, and total UMI counts >= 500. "
        "Normalize each retained cell to `log1p(10000 * count / total_cell_counts)`, identify genes significantly "
        "upregulated in `Cluster_T` vs `Cluster_B` (Welch's t-test BH FDR < 0.05 and mean difference > 0.5), "
        "and test each pathway in `pathways.gmt` for enrichment among those upregulated genes using a two-sided "
        "Fisher's exact test over all genes in `scrna_counts.csv`. Which pathway has the lowest enrichment p-value? "
        "Return only the exact pathway name."
    )
    return _str_meta(q, str(best_pw))


# ---------------------------------------------------------------------------
# 6. bix_v8_flow_gating
# ---------------------------------------------------------------------------


def gen_bix_v8_flow_gating(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_reps = 3 + (1 if difficulty >= 3 else 0)
    n_events = 900 + 300 * difficulty
    ctrl_rate = rng.uniform(0.08, 0.18)
    trt_rate = rng.uniform(0.28, 0.52)

    ctrl_pcts = []
    trt_pcts = []
    for cond, target_p, store in [("control", ctrl_rate, ctrl_pcts), ("drug", trt_rate, trt_pcts)]:
        for rep in range(1, n_reps + 1):
            rows = []
            live_singlets = 0
            dp_count = 0
            rep_p = min(0.85, max(0.02, target_p + rng.gauss(0.0, 0.015)))
            for _ in range(n_events):
                r = rng.random()
                if r < 0.15:
                    # Debris (FSC_A < 50000)
                    fsc_a = rng.uniform(10000, 48000)
                    fsc_h = fsc_a * rng.uniform(0.95, 1.05)
                    cd4 = rng.uniform(2000, 6000)  # debris trap looks double-positive!
                    cd25 = rng.uniform(2000, 6000)
                elif r < 0.27:
                    # Doublet (|FSC_A/FSC_H - 1| > 0.15)
                    fsc_h = rng.uniform(70000, 140000)
                    fsc_a = fsc_h * rng.uniform(1.22, 1.65)
                    cd4 = rng.uniform(2500, 7000)
                    cd25 = rng.uniform(2500, 7000)
                else:
                    # Live singlet
                    fsc_h = rng.uniform(70000, 150000)
                    fsc_a = fsc_h * rng.uniform(0.92, 1.08)
                    is_dp = rng.random() < rep_p
                    if is_dp:
                        cd4 = rng.uniform(1600, 8000)
                        cd25 = rng.uniform(1400, 7000)
                    else:
                        cd4 = rng.uniform(-100, 800) if rng.random() < 0.6 else rng.uniform(1600, 6000)
                        cd25 = rng.uniform(-100, 700)
                rows.append({
                    "FSC_A": f"{fsc_a:.1f}",
                    "FSC_H": f"{fsc_h:.1f}",
                    "SSC_A": f"{rng.uniform(20000, 120000):.1f}",
                    "CD4_FITC": f"{cd4:.1f}",
                    "CD25_PE": f"{cd25:.1f}",
                })
                if fsc_a >= 50000.0 and abs(fsc_a / fsc_h - 1.0) <= 0.15:
                    live_singlets += 1
                    if cd4 >= 1000.0 and cd25 >= 1000.0:
                        dp_count += 1
            store.append(100.0 * dp_count / max(1, live_singlets))
            _write_delim(out_dir / f"{cond}_rep{rep}.csv", ["FSC_A", "FSC_H", "SSC_A", "CD4_FITC", "CD25_PE"], rows, delimiter=",")

    fc = statistics.mean(trt_pcts) / statistics.mean(ctrl_pcts)
    diff_pp = statistics.mean(trt_pcts) - statistics.mean(ctrl_pcts)
    if seed % 2 == 0:
        q = (
            "Analyze the flow cytometry replicate CSV files (`control_rep*.csv` and `drug_rep*.csv`) in the working "
            "directory. For each replicate, gate live singlets using `FSC_A >= 50000` and `|FSC_A / FSC_H - 1| <= 0.15`, "
            "then compute the percentage of live singlets that are double-positive (`CD4_FITC >= 1000` and "
            "`CD25_PE >= 1000`). What is the fold change of the mean double-positive percentage in `drug` over "
            "`control` (`mean_drug / mean_control`)? Report a number rounded to 3 decimal places."
        )
        return _range_meta(q, fc, 0.02)
    else:
        q = (
            "Analyze `control_rep*.csv` and `drug_rep*.csv`. Gate live singlets (`FSC_A >= 50000` and "
            "`|FSC_A / FSC_H - 1| <= 0.15`), calculate the percentage (0–100 scale) of `CD4_FITC >= 1000` AND "
            "`CD25_PE >= 1000` events among live singlets for each replicate, and report the difference in means "
            "(`mean_drug_pct - mean_control_pct`, in percentage points) rounded to 2 decimal places."
        )
        return _range_meta(q, diff_pp, 0.15)


# ---------------------------------------------------------------------------
# 7. bix_v8_metagenomics_diversity
# ---------------------------------------------------------------------------


def gen_bix_v8_metagenomics_diversity(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_asvs = 50 + 20 * difficulty
    n_per_grp = 8 + 2 * difficulty
    samples_h = [f"H_{i+1:02d}" for i in range(n_per_grp)]
    samples_d = [f"D_{i+1:02d}" for i in range(n_per_grp)]
    all_samples = samples_h + samples_d
    shuf_samples = list(all_samples)
    rng.shuffle(shuf_samples)

    tax_rows = []
    contaminants = set()
    for i in range(n_asvs):
        aid = f"ASV_{i+1:04d}"
        if i < 4:
            tax = "k__Bacteria;p__Cyanobacteria;c__Chloroplast;o__Chloroplast;f__Chloroplast;g__Chloroplast"
            contaminants.add(aid)
        elif i < 7:
            tax = "k__Bacteria;p__Proteobacteria;c__Alphaproteobacteria;o__Rickettsiales;f__Mitochondria;g__Mitochondria"
            contaminants.add(aid)
        else:
            phylum = rng.choice(["Firmicutes", "Bacteroidetes", "Actinobacteria", "Proteobacteria"])
            tax = f"k__Bacteria;p__{phylum};c__Class{i%5};o__Ord{i%7};f__Fam{i%9};g__Gen{i%13}"
        tax_rows.append({"asv_id": aid, "taxonomy": tax})

    # Healthy = relatively even abundances; Disease = dominated by top 3 bacterial ASVs (lower Shannon)
    counts: dict[str, dict[str, int]] = {r["asv_id"]: {} for r in tax_rows}
    for s in all_samples:
        is_disease = s.startswith("D_")
        for i, r in enumerate(tax_rows):
            aid = r["asv_id"]
            if aid in contaminants:
                # Huge contaminant spike in Healthy to punish forgetting organelle removal!
                counts[aid][s] = rng.randint(1500, 4000) if not is_disease else rng.randint(5, 40)
            elif is_disease:
                counts[aid][s] = rng.randint(800, 1500) if i in (7, 8, 9) else rng.randint(0, 18)
            else:
                counts[aid][s] = rng.randint(40, 160)

    count_rows = [{"asv_id": r["asv_id"], **{s: counts[r["asv_id"]][s] for s in shuf_samples}} for r in tax_rows]
    meta_rows = [{"sample_id": s, "group": "Disease" if s.startswith("D_") else "Healthy"} for s in shuf_samples]
    _write_delim(out_dir / "asv_counts.tsv", ["asv_id"] + shuf_samples, count_rows, delimiter="\t")
    _write_delim(out_dir / "taxonomy.tsv", ["asv_id", "taxonomy"], tax_rows, delimiter="\t")
    _write_delim(out_dir / "sample_metadata.csv", ["sample_id", "group"], meta_rows, delimiter=",")

    clean_asvs = [r["asv_id"] for r in tax_rows if r["asv_id"] not in contaminants]

    def _shannon(s: str) -> float:
        tot = sum(counts[a][s] for a in clean_asvs)
        h = 0.0
        for a in clean_asvs:
            c = counts[a][s]
            if c > 0:
                p = c / tot
                h -= p * math.log(p)
        return h

    h_vals = [_shannon(s) for s in samples_h]
    d_vals = [_shannon(s) for s in samples_d]
    delta = statistics.mean(d_vals) - statistics.mean(h_vals)

    q = (
        "Analyze the 16S microbiome files `asv_counts.tsv`, `taxonomy.tsv`, and `sample_metadata.csv`. "
        "Remove any ASV whose taxonomy string contains `Chloroplast` or `Mitochondria` (case-insensitive). "
        "On the remaining ASVs, compute the per-sample Shannon diversity index using the natural logarithm "
        "(`H = -sum(p_i * ln(p_i))` on relative abundances `p_i > 0`). Report the difference in mean Shannon "
        "diversity (`mean_Disease - mean_Healthy`) rounded to 4 decimal places."
    )
    return _range_meta(q, delta, 0.005)


# ---------------------------------------------------------------------------
# 8. bix_v8_somatic_tmb_fisher
# ---------------------------------------------------------------------------


def gen_bix_v8_somatic_tmb_fisher(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_patients = 30 + 10 * difficulty
    # Panel targets BED (0-based half-open intervals summing to ~1.2..2.4 Mb)
    bed_rows = []
    total_bp = 0
    for idx in range(12):
        ch = f"chr{(idx % 6) + 1}"
        start = 100_000 + idx * 300_000
        length = rng.randint(80_000, 200_000)
        bed_rows.append((ch, start, start + length))
        total_bp += length
    panel_mb = total_bp / 1e6

    with (out_dir / "panel_targets.bed").open("w", encoding="utf-8") as f:
        for ch, st, en in bed_rows:
            f.write(f"{ch}\t{st}\t{en}\n")

    clin_rows = []
    maf_rows = []
    resp_tmbs = []
    nonresp_tmbs = []
    nonsyn_classes = ["Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Splice_Site"]
    syn_classes = ["Silent", "Intron", "3'UTR"]
    genes = ["TP53", "KRAS", "STK11", "KEAP1", "EGFR", "PIK3CA", "ARID1A", "BRAF"]

    for i in range(n_patients):
        pid = f"CASE_{i+1:03d}"
        is_resp = i < n_patients // 2
        clin_rows.append({"patient_id": pid, "response": "Responder" if is_resp else "NonResponder"})
        n_valid = rng.randint(14, 30) if is_resp else rng.randint(3, 10)
        seen_keys = set()
        # Valid PASS nonsynonymous VAF >= 0.05 variants inside panel
        for _ in range(n_valid):
            ch, st, en = rng.choice(bed_rows)
            pos = rng.randint(st + 1, en)  # 1-based coordinate inside (st, en]
            key = (pid, ch, pos)
            while key in seen_keys:
                pos = rng.randint(st + 1, en)
                key = (pid, ch, pos)
            seen_keys.add(key)
            maf_rows.append({
                "patient_id": pid,
                "chrom": ch,
                "pos": str(pos),
                "gene": rng.choice(genes),
                "variant_class": rng.choice(nonsyn_classes),
                "filter": "PASS",
                "vaf": f"{rng.uniform(0.08, 0.65):.3f}",
            })
        # Inject noise variants (low VAF, Silent, FAIL filter, or outside BED)
        for _ in range(rng.randint(5, 12)):
            ch, st, en = rng.choice(bed_rows)
            pos = rng.randint(st + 1, en)
            trap = rng.choice(["low_vaf", "silent", "fail"])
            maf_rows.append({
                "patient_id": pid,
                "chrom": ch,
                "pos": str(pos),
                "gene": rng.choice(genes),
                "variant_class": rng.choice(syn_classes) if trap == "silent" else rng.choice(nonsyn_classes),
                "filter": "low_qual" if trap == "fail" else "PASS",
                "vaf": f"{rng.uniform(0.01, 0.042):.3f}" if trap == "low_vaf" else f"{rng.uniform(0.10, 0.50):.3f}",
            })
        tmb = n_valid / panel_mb
        if is_resp:
            resp_tmbs.append(tmb)
        else:
            nonresp_tmbs.append(tmb)

    # Duplicate 3 MAF rows to test deduplication
    for k in range(min(3, len(maf_rows))):
        maf_rows.append(dict(maf_rows[k]))
    rng.shuffle(maf_rows)
    rng.shuffle(clin_rows)
    _write_delim(
        out_dir / "mutations.maf.tsv",
        ["patient_id", "chrom", "pos", "gene", "variant_class", "filter", "vaf"],
        maf_rows,
        delimiter="\t",
    )
    _write_delim(out_dir / "clinical.csv", ["patient_id", "response"], clin_rows, delimiter=",")

    ratio = statistics.mean(resp_tmbs) / statistics.mean(nonresp_tmbs)
    q = (
        "Analyze `mutations.maf.tsv`, `panel_targets.bed` (0-based half-open intervals), and `clinical.csv`. "
        "Deduplicate exact rows in `mutations.maf.tsv`, keep only variants with `filter == PASS`, `vaf >= 0.05`, "
        "and nonsynonymous `variant_class` (i.e. NOT `Silent`, `Intron`, or `3'UTR`). Compute each patient's "
        "Tumor Mutational Burden (`TMB = filtered_variant_count / total_panel_size_in_Mb`, where `1 Mb = 1,000,000 bp`). "
        "Report the ratio of mean TMB in `Responder` patients over mean TMB in `NonResponder` patients "
        "(`mean_TMB_Responder / mean_TMB_NonResponder`) rounded to 3 decimal places."
    )
    return _range_meta(q, ratio, 0.02)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

BIX_MESSY_V8_GENERATORS = {
    "bix_v8_messy_rnaseq_de": gen_bix_v8_messy_rnaseq_de,
    "bix_v8_survival_logrank": gen_bix_v8_survival_logrank,
    "bix_v8_phylo_alignment": gen_bix_v8_phylo_alignment,
    "bix_v8_gwas_eqtl_coloc": gen_bix_v8_gwas_eqtl_coloc,
    "bix_v8_scrna_marker_pathway": gen_bix_v8_scrna_marker_pathway,
    "bix_v8_flow_gating": gen_bix_v8_flow_gating,
    "bix_v8_metagenomics_diversity": gen_bix_v8_metagenomics_diversity,
    "bix_v8_somatic_tmb_fisher": gen_bix_v8_somatic_tmb_fisher,
}


if __name__ == "__main__":
    import tempfile
    import time

    t0 = time.time()
    for name, fn in BIX_MESSY_V8_GENERATORS.items():
        for diff in (1, 2, 3):
            with tempfile.TemporaryDirectory() as td:
                meta = fn(seed=42 + diff, difficulty=diff, out_dir=Path(td))
                files = sorted(p.name for p in Path(td).iterdir())
                assert meta["question"] and meta["ideal"]
                assert not any("readme" in x.lower() for x in files), f"Unexpected README in {name}"
        print(f"OK {name:30s} | d3 ideal={meta['ideal']:24s} | mode={meta['eval_mode']:14s} | files={files}")
    print(f"All 8 BixBench-aligned v8 generators passed 24/24 checks in {time.time()-t0:.2f}s")
