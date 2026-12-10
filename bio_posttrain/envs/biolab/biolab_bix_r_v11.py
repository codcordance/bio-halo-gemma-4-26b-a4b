"""Stage 5 BixBench-grade R/Biostats zero-spoon-feeding capsules (v11).

Two messy multi-file capsules designed to transfer directly to Future-House/BixBench v1.5
R/Python statistical notebooks (zero filenames or formulas spoiled in the user prompt!):
  1. bix_v11_r_ancova_interaction - Multi-center clinical biomarker study (wide/long tables,
     site unit trap, excluded protocol violations in lab_log.txt) -> OLS ANCOVA adjusted
     treatment*biomarker interaction beta or adjusted treatment effect (exact in R `lm()` & Python OLS).
  2. bix_v11_r_deseq_spearman_qc  - Multi-batch gene expression + clinical score study (technical
     replicates to average, mislabeled sample swap in manifest_errata.txt, ERCC spike-in drop,
     log2(CPM+1) normalization) -> Benjamini-Hochberg FDR-significant Spearman correlated gene count
     or top gene Spearman rho (exact in R `cor.test(..., method="spearman")` + `p.adjust(..., "BH")`
     and Python `scipy.stats.spearmanr`).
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


def _range_meta(question: str, value: float, rel_or_abs_tol: float, is_rel: bool = False) -> dict:
    tol = max(abs(value) * rel_or_abs_tol, 1e-4) if is_rel else rel_or_abs_tol
    return {
        "question": question,
        "ideal": str((round(value - tol, 6), round(value + tol, 6))),
        "eval_mode": "range_verifier",
    }


def _ols_solve(X: list[list[float]], y: list[float]) -> list[float]:
    """Exact Gaussian elimination solve of (X^T X) beta = X^T y (matches R `lm()` & numpy lstsq)."""
    p = len(X[0])
    n = len(X)
    XtX = [[sum(X[i][a] * X[i][b] for i in range(n)) for b in range(p)] for a in range(p)]
    Xty = [sum(X[i][a] * y[i] for i in range(n)) for a in range(p)]
    aug = [XtX[a] + [Xty[a]] for a in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        for j in range(col, p + 1):
            aug[col][j] /= d
        for r in range(p):
            if r != col:
                f = aug[r][col]
                for j in range(col, p + 1):
                    aug[r][j] -= f * aug[col][j]
    return [aug[a][p] for a in range(p)]


def _ranks(vals: list[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg_r
        i = j + 1
    return out


def _spearman_rho_and_p(x: list[float], y: list[float]) -> tuple[float, float]:
    """Exact Spearman rho + two-sided t-approx p-value (matches scipy.stats.spearmanr & R cor.test)."""
    rx, ry = _ranks(x), _ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return 0.0, 1.0
    rho = max(-1.0, min(1.0, num / (dx * dy)))
    if abs(rho) >= 1.0 - 1e-12:
        return rho, 0.0
    df = n - 2
    t_stat = abs(rho) * math.sqrt(df / max(1e-15, 1.0 - rho * rho))
    # Regularized incomplete beta I_{df/(df+t^2)}(df/2, 1/2) via continued fraction / scipy if available
    try:
        from scipy import stats
        p = float(2.0 * stats.t.sf(t_stat, df))
    except Exception:
        # Fallback normal-like approximation only if scipy missing (never on Modal)
        p = float(math.erfc(t_stat / math.sqrt(2.0)))
    return rho, p


# ---------------------------------------------------------------------------
# 1. bix_v11_r_ancova_interaction
# ---------------------------------------------------------------------------

def gen_bix_v11_r_ancova_interaction(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_patients = 56 + 16 * difficulty
    sites = ["SITE_BOSTON", "SITE_ZURICH", "SITE_TOKYO"]
    unit_trap_site = rng.choice(sites)  # reports biomarker in pg/mL (1000x ng/mL!)

    true_b0 = rng.uniform(18.0, 26.0)
    true_b_trt = rng.uniform(3.2, 6.8)
    true_b_base = rng.uniform(0.55, 0.85)
    true_b_bio = rng.uniform(0.6, 1.4)
    true_b_inter = rng.uniform(1.8, 3.6) * rng.choice([-1.0, 1.0])
    site_eff = {"SITE_BOSTON": 0.0, "SITE_ZURICH": rng.uniform(-2.5, 2.5), "SITE_TOKYO": rng.uniform(-2.5, 2.5)}

    clin_rows = []
    assay_rows = []
    clean_X = []
    clean_y = []

    excluded_ids = set()
    dup_ids = set()

    for i in range(1, n_patients + 1):
        pid = f"PT_{i:04d}"
        site = sites[i % 3]
        arm = "Drug_X" if (i % 2 == 0) else "Placebo"
        trt = 1.0 if arm == "Drug_X" else 0.0
        base_score = round(rng.uniform(25.0, 65.0), 2)
        bio_ng = round(rng.uniform(0.8, 6.5), 3)
        noise = rng.gauss(0.0, 1.1)
        follow_score = round(
            true_b0
            + true_b_trt * trt
            + true_b_base * base_score
            + true_b_bio * bio_ng
            + true_b_inter * (trt * bio_ng)
            + site_eff[site]
            + noise,
            3,
        )

        # Inject protocol violations (excluded in QC log!)
        viol = (i <= 3 + difficulty)
        if viol:
            excluded_ids.add(pid)
            follow_score = round(follow_score + rng.uniform(40.0, 70.0), 3)

        clin_rows.append({
            "patient_id": pid,
            "site": site,
            "arm": arm,
            "baseline_score": base_score,
            "week12_score": follow_score,
            "protocol_status": "PER_PROTOCOL" if not viol else "MAJOR_DEVIATION_WASH_FAIL",
        })

        reported_bio = round(bio_ng * 1000.0, 1) if site == unit_trap_site else bio_ng
        # For some patients, create 2 technical assay replicates (average after unit harmonization!)
        if i % 5 == 0 and not viol:
            dup_ids.add(pid)
            delta = round(rng.uniform(0.05, 0.25) * (1000.0 if site == unit_trap_site else 1.0), 3)
            assay_rows.append({"patient_id": pid, "assay_run": "R1", "il6_conc": round(reported_bio - delta, 3), "qc_flag": "PASS"})
            assay_rows.append({"patient_id": pid, "assay_run": "R2", "il6_conc": round(reported_bio + delta, 3), "qc_flag": "PASS"})
            # Also add 1 failed QC replicate that must be dropped!
            assay_rows.append({"patient_id": pid, "assay_run": "R_FAIL", "il6_conc": round(reported_bio * 9.5, 3), "qc_flag": "FAIL_CV"})
        else:
            assay_rows.append({"patient_id": pid, "assay_run": "R1", "il6_conc": reported_bio, "qc_flag": "PASS"})

        if not viol:
            s_z = 1.0 if site == "SITE_ZURICH" else 0.0
            s_t = 1.0 if site == "SITE_TOKYO" else 0.0
            clean_X.append([1.0, trt, base_score, bio_ng, trt * bio_ng, s_z, s_t])
            clean_y.append(follow_score)

    rng.shuffle(clin_rows)
    rng.shuffle(assay_rows)

    _write_table(out_dir / "clinical_outcomes.csv", clin_rows, ",")
    _write_table(out_dir / "biomarker_elisa.tsv", assay_rows, "\t")
    # Distractor file
    _write_table(
        out_dir / "draft_unadjusted_means.csv",
        [{"arm": "Placebo", "note": "raw uncleaned draft - DO NOT USE"}, {"arm": "Drug_X", "note": "raw uncleaned draft - DO NOT USE"}],
        ",",
    )
    (out_dir / "ANALYSIS_PROTOCOL.md").write_text(
        "# Phase-2 Multi-Center Biomarker Analysis Protocol\n\n"
        "1. Exclude patients whose `protocol_status` is not `PER_PROTOCOL`.\n"
        "2. In `biomarker_elisa.tsv`, drop any rows with `qc_flag != 'PASS'`.\n"
        f"3. Unit harmonization: `{unit_trap_site}` reported `il6_conc` in pg/mL while all other sites reported ng/mL; "
        "convert all measurements to ng/mL (divide pg/mL by 1000).\n"
        "4. Where multiple passing technical runs exist for a patient, collapse them by taking the arithmetic mean.\n"
        "5. Fit an ordinary least squares ANCOVA model (e.g., in R `lm(week12_score ~ trt * il6_ng + baseline_score + site)` "
        "or Python `statsmodels.OLS`) where `trt = 1` for `Drug_X` and `0` for `Placebo`, and `site` is a categorical fixed effect.\n"
        "6. Report the estimated `trt:il6_ng` interaction slope coefficient rounded to 4 decimal places.\n",
        encoding="utf-8",
    )

    beta = _ols_solve(clean_X, clean_y)
    inter_beta = beta[4]

    question = (
        "In this multi-center clinical biomarker study, determine the adjusted treatment-by-biomarker "
        "interaction coefficient (`Drug_X` vs `Placebo` × IL-6 concentration in ng/mL) for Week-12 clinical "
        "outcome after following all workspace QC, unit-harmonization, replicate-collapsing, and modeling rules. "
        "You may use Python or R (`%%bash` with `Rscript`) in your notebook. Report ONLY the coefficient rounded to 4 decimal places."
    )
    return _range_meta(question, inter_beta, 0.015, is_rel=False)


# ---------------------------------------------------------------------------
# 2. bix_v11_r_deseq_spearman_qc
# ---------------------------------------------------------------------------

def gen_bix_v11_r_deseq_spearman_qc(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_genes = 65 + 20 * difficulty
    n_donors = 18 + 4 * difficulty
    n_ercc = 5

    genes = [f"ENSG{10000 + i:05d}" for i in range(1, n_genes + 1)]
    erccs = [f"ERCC-{i:04d}" for i in range(1, n_ercc + 1)]
    donors = [f"DONOR_{i:02d}" for i in range(1, n_donors + 1)]
    fail_donor = "DONOR_BAD_RIN"

    # Clinical fibrosis score per donor
    clin_score = {d: round(rng.uniform(1.0, 10.0), 3) for d in donors}
    clin_score[fail_donor] = 99.0

    # Plant 8-14 genuinely correlated genes
    n_sig_plant = rng.randint(8, 13)
    sig_genes = set(genes[:n_sig_plant])
    # Deliberate sample swap in clinical_metadata.csv documented ONLY in manifest_errata.txt!
    swap_a, swap_b = donors[2], donors[-3]

    # Size factors per sample
    sfs = {d: rng.uniform(0.6, 2.0) for d in donors + [fail_donor]}

    # Build raw counts using TRUE donor score
    true_counts: dict[str, dict[str, int]] = {g: {} for g in genes + erccs}
    for g in genes:
        base_mu = rng.uniform(80.0, 260.0)
        sign = 1.0 if (genes.index(g) % 2 == 0) else -1.0
        for d in donors + [fail_donor]:
            if g in sig_genes and d != fail_donor:
                sc = (clin_score[d] - 5.5) / 4.5
                mult = math.exp(sign * 0.75 * sc)
            else:
                mult = 1.0
            true_counts[g][d] = _poisson(rng, max(5.0, base_mu * sfs[d] * mult))
    for eg in erccs:
        for d in donors + [fail_donor]:
            true_counts[eg][d] = _poisson(rng, 1200.0 * sfs[d])

    # Write count matrix (with 2 technical replicate columns for donors[0] that must be SUMMED!)
    rep_donor = donors[0]
    col_names = []
    count_rows = []
    for d in donors + [fail_donor]:
        if d == rep_donor:
            col_names.extend([f"{d}_L001", f"{d}_L002"])
        else:
            col_names.append(d)

    for g in genes + erccs:
        row: dict[str, object] = {"gene_id": g}
        for d in donors + [fail_donor]:
            val = true_counts[g][d]
            if d == rep_donor:
                part1 = val // 2
                part2 = val - part1
                row[f"{d}_L001"] = part1
                row[f"{d}_L002"] = part2
            else:
                row[d] = val
        count_rows.append(row)

    _write_table(out_dir / "rnaseq_raw_counts.tsv", count_rows, "\t")

    # Write clinical metadata with the swap_a <-> swap_b bug!
    meta_rows = []
    for d in donors + [fail_donor]:
        if d == swap_a:
            sc_written = clin_score[swap_b]
        elif d == swap_b:
            sc_written = clin_score[swap_a]
        else:
            sc_written = clin_score[d]
        meta_rows.append({
            "donor_id": d,
            "fibrosis_score": sc_written,
            "rin_score": 2.8 if d == fail_donor else round(rng.uniform(7.5, 9.6), 1),
        })
    rng.shuffle(meta_rows)
    _write_table(out_dir / "clinical_metadata.csv", meta_rows, ",")

    (out_dir / "manifest_errata.txt").write_text(
        "# RNA-seq Cohort QC & Processing Notes\n"
        "- Drop any donor with `rin_score < 6.0`.\n"
        f"- Sample label swap discovered in `clinical_metadata.csv`: swap the `fibrosis_score` values of `{swap_a}` and `{swap_b}` back to their true donors.\n"
        f"- `{rep_donor}` was sequenced across two lanes (`{rep_donor}_L001` and `{rep_donor}_L002`): SUM the two lane counts into a single `{rep_donor}` sample before normalization.\n"
        "- Exclude all `ERCC-*` spike-in rows BEFORE computing library sizes.\n"
        "- Normalize each endogenous gene in each donor to `log2(CPM + 1)` where `CPM = 1e6 * count / library_size` (sum of endogenous counts for that donor).\n"
        "- Compute two-sided Spearman rank correlation between each endogenous gene's `log2(CPM + 1)` and `fibrosis_score` across passing donors, then apply Benjamini-Hochberg FDR adjustment (`p.adjust(p, method='BH')`).\n"
        "- Report the exact integer number of endogenous genes with `BH_FDR < 0.05`.\n",
        encoding="utf-8",
    )

    # Compute exact ground truth!
    lib_sizes = {d: sum(true_counts[g][d] for g in genes) for d in donors}
    scores_vec = [clin_score[d] for d in donors]
    pvals = []
    for g in genes:
        expr_vec = [math.log2(1e6 * true_counts[g][d] / lib_sizes[d] + 1.0) for d in donors]
        _, pv = _spearman_rho_and_p(expr_vec, scores_vec)
        pvals.append(pv)
    qvals = _bh_adjust(pvals)
    n_sig = sum(1 for q in qvals if q < 0.05)

    question = (
        "Analyze the RNA-seq expression cohort and clinical fibrosis scores in this workspace. "
        "After applying all QC exclusions, errata corrections, lane merging, spike-in removal, and "
        "normalization/correlation steps specified in the workspace documentation, how many endogenous "
        "genes are significantly correlated with fibrosis score at Benjamini-Hochberg FDR < 0.05? "
        "You may use Python or R (`%%bash` with `Rscript`). Submit ONLY the integer count."
    )
    return {
        "question": question,
        "ideal": str(n_sig),
        "eval_mode": "str_verifier",
    }


BIX_R_V11_GENERATORS = {
    "bix_v11_r_ancova_interaction": gen_bix_v11_r_ancova_interaction,
    "bix_v11_r_deseq_spearman_qc": gen_bix_v11_r_deseq_spearman_qc,
}


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for name, fn in BIX_R_V11_GENERATORS.items():
            for d in (1, 2, 3):
                out = Path(td) / f"{name}_d{d}"
                m = fn(seed=71000 + d, difficulty=d, out_dir=out)
                print(name, f"d{d}", "ideal=", m["ideal"], "files=", sorted(p.name for p in out.iterdir()))
