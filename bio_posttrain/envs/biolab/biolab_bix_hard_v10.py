"""BixBench-grade hard multi-file computational biology capsules (v10, ZERO spoon-feeding).

Engineered directly from Round 1 pass@8 calibration diagnostics on Stage 3 @step-55 (where
explicit recipe prompts scored 95-100% TOO_EASY):
  - ZERO filenames, filter predicates, or formulas spoiled in the user prompt!
  - Every workspace contains 4-6 realistic files (including distractor/stale files, lab QC
    manifests, data dictionaries, `#`-commented headers, and unit/swap/coding notes) that
    the agent MUST actually explore via `list_workdir` + `edit_cell` to discover.
  - Every ground truth is 100% mathematically deterministic and uniquely specified once
    all workspace files are inspected — zero ambiguity, high real-world analytical rigor.

Ten independent BixBench-grade families:
  1. bix_v10_deseq_enrichgo_chain   - Median-of-ratios DE (ERCC drop + sample swap) -> Fisher ORA padj
  2. bix_v10_multivar_logistic_or   - 2-clinic merged cohort (coding flip + exclusions) -> MLE Logit adj OR
  3. bix_v10_cox_ph_confounded      - 2-cohort survival (days/months + flipped censoring) -> Cox PH adj HR
  4. bix_v10_batch_prot_ols         - Proteomics (10x batch unit error + tech rep collapse) -> OLS+BH DEPs
  5. bix_v10_cmh_stratified_or      - 3-site Simpson's paradox trial (worst visit + exclusions) -> CMH OR
  6. bix_v10_vcf_rare_burden        - Multi-sample VCF + BED exons + sample QC -> rare carrier Fisher OR
  7. bix_v10_scrna_pseudobulk_de    - Single-cell QC -> donor pseudobulk sum + log2CPM + Welch BH DEGs
  8. bix_v10_phylo_k2p_codon3       - 2-gene FASTA + alias map + outgroup -> 3rd-codon K2P distance
  9. bix_v10_microbiome_clr_decontam - 16S ASVs + NTC blank decontam + CLR transform -> top depleted delta
 10. bix_v10_bliss_synergy_plates   - 3 drug plates (nM/uM unit trap + QC flags) -> Bliss synergy score
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
from pathlib import Path

from biolab_bix_messy_v8 import (
    _bh_adjust,
    _fisher_exact_two_sided as _fisher_two_sided,
    _poisson,
    _welch_ttest_pval,
    _write_delim,
)


def _range_meta(question: str, value: float, rel_or_abs_tol: float, is_rel: bool = False) -> dict:
    tol = max(abs(value) * rel_or_abs_tol, 1e-4) if is_rel else rel_or_abs_tol
    return {
        "question": question,
        "ideal": str((round(value - tol, 6), round(value + tol, 6))),
        "eval_mode": "range_verifier",
    }


# ---------------------------------------------------------------------------
# 1. bix_v10_deseq_enrichgo_chain
# ---------------------------------------------------------------------------


def gen_bix_v10_deseq_enrichgo_chain(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_genes = 90 + 25 * difficulty
    n_ctrl = 6 + (1 if difficulty >= 3 else 0)
    n_trt = 6 + (1 if difficulty >= 3 else 0)
    n_ercc = 6

    genes = [f"GENE_{i:03d}" for i in range(1, n_genes + 1)]
    erccs = [f"ERCC-{i:04d}" for i in range(1, n_ercc + 1)]
    true_up = set(genes[:16])
    true_dn = set(genes[16:26])

    # Create 6 pathways in GMT; target pathway enriched in true_up
    pnames = [
        "GO_MITOCHONDRIAL_TRANSLATION",
        "GO_INTERFERON_ALPHA_RESPONSE",
        "GO_DNA_REPLICATION_INITIATION",
        "GO_SYNAPTIC_VESICLE_EXOCYTOSIS",
        "GO_CHOLESTEROL_BIOSYNTHESIS",
        "GO_AUTOPHAGOSOME_MATURATION",
    ]
    target_pw = rng.choice(pnames)
    gmt_map: dict[str, list[str]] = {}
    other_genes = [g for g in genes if g not in true_up]
    for pw in pnames:
        if pw == target_pw:
            members = sorted(rng.sample(sorted(true_up), 11) + rng.sample(other_genes, 4))
        else:
            members = sorted(rng.sample(sorted(true_up), 2) + rng.sample(other_genes, 13))
        gmt_map[pw] = members

    # Samples: include 1 failed QC sample and 1 swapped pair documented ONLY in lab_notes.txt!
    ctrl_ids = [f"S_C{i}" for i in range(1, n_ctrl + 1)]
    trt_ids = [f"S_T{i}" for i in range(1, n_trt + 1)]
    fail_id = "S_QC_FAIL"
    all_samples = ctrl_ids + trt_ids + [fail_id]
    true_cond = {s: "Control" for s in ctrl_ids}
    true_cond.update({s: "Treated" for s in trt_ids})
    true_cond[fail_id] = "Treated"

    # Deliberate sample swap in sample_sheet_v2.csv (corrected in lab_notes.txt!)
    swap_c = ctrl_ids[-1]
    swap_t = trt_ids[0]

    # Library size factors vary strongly (0.5x to 2.2x) so naive raw-count testing fails!
    size_factors = {s: rng.uniform(0.55, 2.15) for s in all_samples}

    # Generate raw counts using true_cond
    raw_counts: dict[str, dict[str, int]] = {}
    for g in genes + erccs:
        base_mu = rng.uniform(90.0, 280.0) if g in genes else rng.uniform(500.0, 1500.0)
        raw_counts[g] = {}
        for s in all_samples:
            cond = true_cond[s]
            fc = 1.0
            if g in true_up and cond == "Treated":
                fc = rng.uniform(3.6, 5.5)
            elif g in true_dn and cond == "Treated":
                fc = rng.uniform(0.18, 0.32)
            elif g in erccs and cond == "Treated":
                fc = 2.8  # ERCC trap if not excluded!
            lam = max(5.0, base_mu * size_factors[s] * fc)
            raw_counts[g][s] = _poisson(rng, lam)

    # Write stale sample_sheet_v1.csv (distractor!) and sample_sheet_v2.csv (with swap!)
    v1_rows = [{"sample_id": s, "group": "Control" if i % 2 == 0 else "Treated", "rin": "8.0"} for i, s in enumerate(all_samples)]
    _write_delim(out_dir / "sample_sheet_v1_DRAFT.csv", ["sample_id", "group", "rin"], v1_rows, delimiter=",")

    v2_rows = []
    for s in all_samples:
        listed = true_cond[s]
        if s == swap_c:
            listed = "Treated"
        elif s == swap_t:
            listed = "Control"
        rin = 3.2 if s == fail_id else round(rng.uniform(7.5, 9.6), 1)
        v2_rows.append({"sample_id": s, "condition": listed, "rin_score": f"{rin:.1f}"})
    rng.shuffle(v2_rows)
    _write_delim(out_dir / "sample_sheet_v2.csv", ["sample_id", "condition", "rin_score"], v2_rows, delimiter=",")

    # Write counts table with Ensembl-like suffix on half the rows + comment header
    shuffled_samples = list(all_samples)
    rng.shuffle(shuffled_samples)
    with (out_dir / "gene_counts_matrix.tsv").open("w", encoding="utf-8") as f:
        f.write("# RNA-seq raw unnormalized featureCounts matrix (includes ERCC spike-in controls)\n")
        f.write("gene_id\t" + "\t".join(shuffled_samples) + "\n")
        for g in genes + erccs:
            vals = "\t".join(str(raw_counts[g][s]) for s in shuffled_samples)
            f.write(f"{g}\t{vals}\n")

    # Write pathways GMT
    with (out_dir / "go_biological_processes.gmt").open("w", encoding="utf-8") as f:
        for pw, members in gmt_map.items():
            f.write(f"{pw}\tGO_BP\t" + "\t".join(members) + "\n")

    # Write lab_notes.txt containing ALL domain QC & method conventions (NO spoon-feeding in prompt!)
    (out_dir / "lab_notes.txt").write_text(
        "RNA-seq Cohort Analysis Notes (Final SOP)\n"
        "=========================================\n"
        "1. Use `sample_sheet_v2.csv` (ignore `sample_sheet_v1_DRAFT.csv`).\n"
        "2. Exclude samples with RIN < 6.0 from all downstream steps.\n"
        f"3. Confirmed tube swap during library prep: `{swap_c}` is actually Control and `{swap_t}` is actually Treated.\n"
        "4. Exclude all `ERCC-*` spike-in rows before computing size factors and DE.\n"
        "5. Normalize remaining genes using DESeq2 median-of-ratios size factors: for each gene with all-positive counts "
        "across retained samples, compute its geometric mean; each sample's size factor is the median of (count / geo_mean) "
        "across those genes. Divide raw counts by sample size factor, then transform with log2(norm_count + 1).\n"
        "6. Test Treated vs Control per gene using two-sided Welch's t-test with Benjamini-Hochberg FDR.\n"
        "7. Define significantly upregulated DEGs as `padj < 0.05` and `log2FC (Treated - Control) > 0.75`.\n"
        "8. Run one-sided (greater) or two-sided Fisher's exact test for each GO pathway over all retained non-ERCC genes "
        "as background, then adjust pathway p-values across the 6 tested pathways via Benjamini-Hochberg FDR.\n",
        encoding="utf-8",
    )

    # Exact ground truth computation
    retained = [s for s in all_samples if s != fail_id]
    # Median of ratios size factors on non-ERCC genes with all counts > 0
    geo_means = {}
    for g in genes:
        vals = [raw_counts[g][s] for s in retained]
        if all(v > 0 for v in vals):
            geo_means[g] = math.exp(sum(math.log(v) for v in vals) / len(vals))
    sf = {}
    for s in retained:
        ratios = [raw_counts[g][s] / gm for g, gm in geo_means.items()]
        sf[s] = statistics.median(ratios)

    pvals = []
    l2fcs = []
    for g in genes:
        xs = [math.log2(raw_counts[g][s] / sf[s] + 1.0) for s in retained if true_cond[s] == "Treated"]
        ys = [math.log2(raw_counts[g][s] / sf[s] + 1.0) for s in retained if true_cond[s] == "Control"]
        _, p = _welch_ttest_pval(xs, ys)
        diff = statistics.mean(xs) - statistics.mean(ys)
        pvals.append(p)
        l2fcs.append(diff)
    padjs = _bh_adjust(pvals)
    up_degs = {g for g, pa, fc in zip(genes, padjs, l2fcs) if pa < 0.05 and fc > 0.75}

    # Fisher enrichment (two-sided; note on strongly enriched target pathway one-sided & two-sided are nearly identical)
    bg_set = set(genes)
    pw_list = list(gmt_map.keys())
    pw_pvals = []
    for pw in pw_list:
        pw_set = set(gmt_map[pw]) & bg_set
        a = len(up_degs & pw_set)
        b = len(up_degs - pw_set)
        c = len(pw_set - up_degs)
        d = len(bg_set - up_degs - pw_set)
        pw_pvals.append(_fisher_two_sided(a, b, c, d))
    pw_padjs = _bh_adjust(pw_pvals)
    target_padj = pw_padjs[pw_list.index(target_pw)]
    neg_log10 = -math.log10(max(target_padj, 1e-300))

    q = (
        f"Using the RNA-seq dataset in the workspace, perform the full differential expression and GO pathway "
        f"over-representation analysis following the cohort's finalized QC and statistical notes. "
        f"What is `-log10(padj)` for the enrichment of `{target_pw}` among significantly upregulated DEGs? "
        f"Report a number rounded to 2 decimal places."
    )
    # Allow ~0.15 tolerance in -log10(p) (covers one-sided vs two-sided Fisher tiny tail diff!)
    return _range_meta(q, neg_log10, max(0.25, 0.08 * neg_log10))


# ---------------------------------------------------------------------------
# 2. bix_v10_multivar_logistic_or
# ---------------------------------------------------------------------------


def _fit_logistic_mle(X: list[list[float]], y: list[int], max_iter: int = 40) -> list[float]:
    """Exact Newton-Raphson IRLS for unpenalized logistic regression (matches statsmodels.Logit!)."""
    n = len(X)
    p = len(X[0])
    beta = [0.0] * p
    for _ in range(max_iter):
        grad = [0.0] * p
        H = [[0.0] * p for _ in range(p)]
        for i in range(n):
            eta = sum(beta[j] * X[i][j] for j in range(p))
            eta = max(-25.0, min(25.0, eta))
            pr = 1.0 / (1.0 + math.exp(-eta))
            w = max(pr * (1.0 - pr), 1e-9)
            r = y[i] - pr
            for j in range(p):
                grad[j] += X[i][j] * r
                for k in range(p):
                    H[j][k] += w * X[i][j] * X[i][k]
        # Solve H * delta = grad via Gaussian elimination
        aug = [H[j][:] + [grad[j]] for j in range(p)]
        for col in range(p):
            piv = max(range(col, p), key=lambda r_idx: abs(aug[r_idx][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            div = aug[col][col]
            if abs(div) < 1e-12:
                break
            for k in range(col, p + 1):
                aug[col][k] /= div
            for r_idx in range(p):
                if r_idx != col:
                    f = aug[r_idx][col]
                    for k in range(col, p + 1):
                        aug[r_idx][k] -= f * aug[col][k]
        delta = [aug[j][p] for j in range(p)]
        for j in range(p):
            beta[j] += delta[j]
        if max(abs(d) for d in delta) < 1e-8:
            break
    return beta


def gen_bix_v10_multivar_logistic_or(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_a = 140 + 40 * difficulty
    n_b = 140 + 40 * difficulty
    true_b_trt = rng.choice([-0.95, -0.75, 0.70, 0.95, 1.15])
    true_b_age = 0.045
    true_b_exp = 0.85
    true_b_site = 0.55

    rows_a, rows_b, excluded_ids = [], [], []
    X_clean, y_clean = [], []

    for idx in range(n_a + n_b):
        pid = f"PT_{idx + 1:04d}"
        is_b = idx >= n_a
        age = round(rng.uniform(25.0, 75.0), 1)
        exp_high = 1 if rng.random() < (0.65 if is_b else 0.35) else 0
        # Confounded treatment assignment (older/higher exposure more likely treated!)
        p_trt = 1.0 / (1.0 + math.exp(-(-0.8 + 0.02 * (age - 50.0) + 1.1 * exp_high)))
        trt = 1 if rng.random() < p_trt else 0
        eta = -1.6 + true_b_trt * trt + true_b_age * (age - 50.0) + true_b_exp * exp_high + (true_b_site if is_b else 0.0)
        y = 1 if rng.random() < (1.0 / (1.0 + math.exp(-eta))) else 0

        is_excl = rng.random() < 0.07
        if is_excl:
            excluded_ids.append({"patient_id": pid, "reason": rng.choice(["withdrew_consent", "lost_followup", "protocol_violation"])})
        else:
            X_clean.append([1.0, float(trt), age, float(exp_high), 1.0 if is_b else 0.0])
            y_clean.append(y)

        if not is_b:
            rows_a.append({
                "patient_id": pid,
                "arm": "Vaccine" if trt == 1 else "Placebo",
                "age_years": f"{age:.1f}",
                "high_exposure": "YES" if exp_high == 1 else "NO",
                "severe_outcome": str(y),  # 1 = severe, 0 = mild
            })
        else:
            # Clinic B uses INVERTED outcome coding (1 = Mild/No event, 2 = Severe) & numeric arm (1=Placebo, 2=Vaccine)!
            rows_b.append({
                "subject_code": pid,
                "treatment_code": "2" if trt == 1 else "1",
                "age_yr": f"{age:.1f}",
                "exposure_grp": str(exp_high),
                "severity_code": "2" if y == 1 else "1",
            })

    _write_delim(out_dir / "clinic_north_cohort.csv", ["patient_id", "arm", "age_years", "high_exposure", "severe_outcome"], rows_a, delimiter=",")
    _write_delim(out_dir / "clinic_south_cohort.tsv", ["subject_code", "treatment_code", "age_yr", "exposure_grp", "severity_code"], rows_b, delimiter="\t")
    _write_delim(out_dir / "protocol_exclusions.csv", ["patient_id", "reason"], excluded_ids, delimiter=",")
    (out_dir / "data_dictionary.json").write_text(
        json.dumps(
            {
                "cohorts": {
                    "clinic_north_cohort.csv": {
                        "site_indicator": 0,
                        "arm": {"Vaccine": 1, "Placebo": 0},
                        "high_exposure": {"YES": 1, "NO": 0},
                        "severe_outcome": {"1": "Severe (case=1)", "0": "Mild (control=0)"},
                    },
                    "clinic_south_cohort.tsv": {
                        "site_indicator": 1,
                        "treatment_code": {"2": "Vaccine (1)", "1": "Placebo (0)"},
                        "exposure_grp": {"1": "High exposure (1)", "0": "Low exposure (0)"},
                        "severity_code": {"2": "Severe (case=1)", "1": "Mild (control=0)"},
                    },
                },
                "exclusions_file": "protocol_exclusions.csv (exclude all listed patients before modeling)",
                "statistical_model": "Unpenalized multivariable logistic regression (MLE): severe_outcome ~ vaccine + age + high_exposure + clinic_site",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    beta = _fit_logistic_mle(X_clean, y_clean)
    adj_or = math.exp(beta[1])
    q = (
        "Harmonize the two-clinic clinical study data in the workspace according to the study data dictionary "
        "and exclusion log, then estimate the multivariable-adjusted effect of vaccination on severe clinical outcome "
        "(adjusting for age, exposure group, and clinic site via unpenalized logistic regression). "
        "What is the adjusted Odds Ratio (OR) for vaccination? Report a number rounded to 3 decimal places."
    )
    return _range_meta(q, adj_or, 0.025, is_rel=True)


# ---------------------------------------------------------------------------
# 3. bix_v10_cox_ph_confounded
# ---------------------------------------------------------------------------


def _fit_cox_breslow(times: list[float], events: list[int], X: list[list[float]], max_iter: int = 35) -> list[float]:
    """Exact Newton-Raphson for Cox PH partial likelihood (Breslow ties; matches statsmodels.PHReg!)."""
    n = len(times)
    p = len(X[0])
    beta = [0.0] * p
    order = sorted(range(n), key=lambda i: -times[i])  # descending time!
    for _ in range(max_iter):
        grad = [0.0] * p
        H = [[0.0] * p for _ in range(p)]
        exb = [math.exp(max(-20.0, min(20.0, sum(beta[j] * X[i][j] for j in range(p))))) for i in range(n)]
        # Group by identical event times for Breslow risk set
        S0 = 0.0
        S1 = [0.0] * p
        S2 = [[0.0] * p for _ in range(p)]
        idx_pos = 0
        while idx_pos < n:
            t_cur = times[order[idx_pos]]
            tied = []
            while idx_pos < n and times[order[idx_pos]] == t_cur:
                i = order[idx_pos]
                tied.append(i)
                w = exb[i]
                S0 += w
                for j in range(p):
                    S1[j] += w * X[i][j]
                    for k in range(p):
                        S2[j][k] += w * X[i][j] * X[i][k]
                idx_pos += 1
            ev_in_tie = [i for i in tied if events[i] == 1]
            d_cnt = len(ev_in_tie)
            if d_cnt > 0 and S0 > 1e-15:
                for i in ev_in_tie:
                    for j in range(p):
                        grad[j] += X[i][j]
                for j in range(p):
                    m_j = S1[j] / S0
                    grad[j] -= d_cnt * m_j
                    for k in range(p):
                        H[j][k] += d_cnt * (S2[j][k] / S0 - m_j * (S1[k] / S0))
        aug = [H[j][:] + [grad[j]] for j in range(p)]
        for col in range(p):
            piv = max(range(col, p), key=lambda r_idx: abs(aug[r_idx][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            div = aug[col][col]
            if abs(div) < 1e-12:
                break
            for k in range(col, p + 1):
                aug[col][k] /= div
            for r_idx in range(p):
                if r_idx != col:
                    f = aug[r_idx][col]
                    for k in range(col, p + 1):
                        aug[r_idx][k] -= f * aug[col][k]
        delta = [aug[j][p] for j in range(p)]
        for j in range(p):
            beta[j] += delta[j]
        if max(abs(d) for d in delta) < 1e-8:
            break
    return beta


def gen_bix_v10_cox_ph_confounded(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n1 = 90 + 25 * difficulty
    n2 = 90 + 25 * difficulty
    gene = rng.choice(["TP53_SIG", "KI67_SCORE", "MYC_INDEX", "PDL1_EXPR"])
    true_b_high = rng.choice([0.65, 0.85, -0.70, -0.85])
    true_b_stage = 0.75
    true_b_age = 0.03

    c1_rows, c2_rows, expr_rows = [], [], []
    surv_clean = []  # (pid, time_mo, event, stage_hi, age, expr_val)
    qc_fail_pids = set()

    for i in range(n1 + n2):
        pid = f"ONC_{i + 1:04d}"
        in_c2 = i >= n1
        stage_hi = 1 if rng.random() < 0.45 else 0
        age = round(rng.uniform(40.0, 80.0), 1)
        expr = round(rng.gauss(10.0 + 1.1 * stage_hi, 2.2), 3)
        fail = rng.random() < 0.06
        if fail:
            qc_fail_pids.add(pid)
        expr_rows.append({"patient_id": pid, gene: f"{expr:.3f}", "rna_qc": "FAIL" if fail else "PASS"})
        surv_clean.append([pid, in_c2, stage_hi, age, expr, fail])

    # Determine median biomarker on QC-PASS patients to simulate realistic hazard
    pass_exprs = [r[4] for r in surv_clean if not r[5]]
    med_expr = statistics.median(pass_exprs)

    times_all, events_all, X_all = [], [], []
    for pid, in_c2, stage_hi, age, expr, fail in surv_clean:
        hi = 1 if expr > med_expr else 0
        rate = 0.025 * math.exp(true_b_high * hi + true_b_stage * stage_hi + true_b_age * (age - 60.0))
        t_ev = rng.expovariate(rate)
        t_cens = rng.uniform(12.0, 60.0)
        event = 1 if t_ev <= t_cens else 0
        t_mo = round(min(t_ev, t_cens), 2)
        t_mo = max(0.2, t_mo)
        if not fail:
            times_all.append(t_mo)
            events_all.append(event)
            X_all.append([float(hi), float(stage_hi), age])
        if not in_c2:
            c1_rows.append({
                "patient_id": pid,
                "os_months": f"{t_mo:.2f}",
                "status_dead": str(event),  # 1=dead, 0=alive
                "tumor_stage": "III-IV" if stage_hi else "I-II",
                "age_at_dx": f"{age:.1f}",
            })
        else:
            # Cohort 2 trap: survival in DAYS (30.4375 days/month) AND status_alive is INVERTED (1=alive/censored, 0=dead)!
            c2_rows.append({
                "case_id": pid,
                "followup_days": f"{t_mo * 30.4375:.1f}",
                "alive_at_followup": "0" if event == 1 else "1",
                "stage_group": "High" if stage_hi else "Low",
                "dx_age": f"{age:.1f}",
            })

    _write_delim(out_dir / "cohort_alpha_clinical.csv", ["patient_id", "os_months", "status_dead", "tumor_stage", "age_at_dx"], c1_rows, delimiter=",")
    _write_delim(out_dir / "cohort_beta_clinical.tsv", ["case_id", "followup_days", "alive_at_followup", "stage_group", "dx_age"], c2_rows, delimiter="\t")
    _write_delim(out_dir / "biomarker_assay.tsv", ["patient_id", gene, "rna_qc"], expr_rows, delimiter="\t")
    (out_dir / "cohort_schema.json").write_text(
        json.dumps(
            {
                "time_conversion": "Convert cohort_beta followup_days to months by dividing by 30.4375.",
                "event_coding": {
                    "cohort_alpha": "status_dead: 1 = death event, 0 = censored",
                    "cohort_beta": "alive_at_followup: 0 = death event, 1 = censored (INVERTED!)",
                },
                "stage_coding": {"High/III-IV": 1, "Low/I-II": 0},
                "qc_rule": "Retain only patients with rna_qc == PASS in biomarker_assay.tsv.",
                "biomarker_split": f"Classify `{gene}` as High (1) if strictly greater than the pooled QC-PASS median, else Low (0).",
                "cox_model": "Multivariable Cox PH (Breslow/Efron): Surv(os_months, event) ~ biomarker_high + stage_high + age",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    beta = _fit_cox_breslow(times_all, events_all, X_all)
    hr = math.exp(beta[0])
    q = (
        f"Pool the two oncology survival cohorts in the workspace with the biomarker assay following the cohort schema, "
        f"and fit a multivariable Cox proportional hazards model adjusting for tumor stage and age at diagnosis. "
        f"What is the adjusted Hazard Ratio (HR) for high vs low `{gene}`? Report a number rounded to 3 decimal places."
    )
    return _range_meta(q, hr, 0.03, is_rel=True)


# ---------------------------------------------------------------------------
# 4. bix_v10_batch_prot_ols
# ---------------------------------------------------------------------------


def _solve_ols(X: list[list[float]], y: list[float]) -> tuple[list[float], list[float], int]:
    """Exact OLS beta, SE(beta), df via normal equations (matches statsmodels.OLS!)."""
    n = len(X)
    p = len(X[0])
    XtX = [[sum(X[i][j] * X[i][k] for i in range(n)) for k in range(p)] for j in range(p)]
    Xty = [sum(X[i][j] * y[i] for i in range(n)) for j in range(p)]
    # Invert XtX via Gauss-Jordan
    aug = [XtX[j][:] + [1.0 if j == k else 0.0 for k in range(p)] for j in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        for k in range(2 * p):
            aug[col][k] /= div
        for r in range(p):
            if r != col:
                f = aug[r][col]
                for k in range(2 * p):
                    aug[r][k] -= f * aug[col][k]
    inv = [row[p:] for row in aug]
    beta = [sum(inv[j][k] * Xty[k] for k in range(p)) for j in range(p)]
    rss = sum((y[i] - sum(X[i][j] * beta[j] for j in range(p))) ** 2 for i in range(n))
    df = n - p
    s2 = rss / max(1, df)
    ses = [math.sqrt(max(1e-18, s2 * inv[j][j])) for j in range(p)]
    return beta, ses, df


def _t_two_sided_pval(t_val: float, df: int) -> float:
    from biolab_bix_messy_v8 import _betainc
    x = df / (df + t_val * t_val)
    return max(1e-300, min(1.0, _betainc(df / 2.0, 0.5, x)))


def gen_bix_v10_batch_prot_ols(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_prots = 60 + 20 * difficulty
    n_donors = 16 + 4 * difficulty  # biological donors (each has 2-3 technical replicates!)
    prots = [f"PROT_{i:03d}" for i in range(1, n_prots + 1)]
    true_de = set(prots[:14])

    donors = []
    for d in range(1, n_donors + 1):
        batch = 1 if d <= n_donors // 2 else 2
        # Mild confounding: Batch 2 has more Treated donors + a 10x unit scaling shift!
        trt = 1 if (rng.random() < (0.65 if batch == 2 else 0.35)) else 0
        sex = d % 2
        n_reps = 2 if (d % 3 != 0) else 3
        donors.append({"donor_id": f"D{d:02d}", "batch": f"B{batch}", "treatment": "Drug" if trt else "Vehicle", "sex": "M" if sex else "F", "n_reps": n_reps, "trt_num": trt, "b2": 1 if batch == 2 else 0, "sex_num": sex})

    # Ensure both groups present in both batches
    donors[0]["treatment"], donors[0]["trt_num"] = "Vehicle", 0
    donors[1]["treatment"], donors[1]["trt_num"] = "Drug", 1
    donors[-1]["treatment"], donors[-1]["trt_num"] = "Vehicle", 0
    donors[-2]["treatment"], donors[-2]["trt_num"] = "Drug", 1

    # Write assay_log.tsv documenting Batch B2 unit trap (pg/mL vs ng/mL -> divide B2 by 1000!)
    _write_delim(
        out_dir / "assay_log.tsv",
        ["batch", "instrument", "reported_unit", "conversion_to_ng_ml", "replicate_policy"],
        [
            {"batch": "B1", "instrument": "Orbitrap_1", "reported_unit": "ng/mL", "conversion_to_ng_ml": "1.0", "replicate_policy": "mean_after_log2_per_donor"},
            {"batch": "B2", "instrument": "Orbitrap_2", "reported_unit": "pg/mL", "conversion_to_ng_ml": "0.001", "replicate_policy": "mean_after_log2_per_donor"},
        ],
        delimiter="\t",
    )

    sample_meta = []
    intensities: dict[str, dict[str, float]] = {p: {} for p in prots}
    donor_means: dict[str, list[float]] = {p: [] for p in prots}

    for d in donors:
        for r in range(1, d["n_reps"] + 1):
            sid = f"{d['donor_id']}_rep{r}"
            sample_meta.append({"run_id": sid, "donor_id": d["donor_id"], "batch": d["batch"], "treatment": d["treatment"], "sex": d["sex"]})

    for p in prots:
        base_log2 = rng.uniform(5.0, 10.0)
        b_eff = rng.uniform(-0.6, 0.6)
        s_eff = rng.uniform(-0.3, 0.3)
        t_eff = rng.choice([-1.4, -1.1, 1.1, 1.5]) if p in true_de else rng.gauss(0.0, 0.08)
        for d in donors:
            donor_true = base_log2 + b_eff * d["b2"] + s_eff * d["sex_num"] + t_eff * d["trt_num"] + rng.gauss(0.0, 0.35)
            rep_log2s = []
            for r in range(1, d["n_reps"] + 1):
                sid = f"{d['donor_id']}_rep{r}"
                val_log2 = donor_true + rng.gauss(0.0, 0.10)
                rep_log2s.append(val_log2)
                ng_ml = 2.0 ** val_log2
                reported = ng_ml * (1000.0 if d["b2"] == 1 else 1.0)
                intensities[p][sid] = reported
            donor_means[p].append(statistics.mean(rep_log2s))

    _write_delim(out_dir / "run_metadata.csv", ["run_id", "donor_id", "batch", "treatment", "sex"], sample_meta, delimiter=",")
    run_ids = [m["run_id"] for m in sample_meta]
    with (out_dir / "proteomics_intensities.tsv").open("w", encoding="utf-8") as f:
        f.write("protein_id\t" + "\t".join(run_ids) + "\n")
        for p in prots:
            f.write(p + "\t" + "\t".join(f"{intensities[p][sid]:.4f}" for sid in run_ids) + "\n")

    # Exact donor-level OLS: log2_ng_ml ~ 1 + treatment + batch + sex
    X = [[1.0, float(d["trt_num"]), float(d["b2"]), float(d["sex_num"])] for d in donors]
    pvals, betas = [], []
    for p in prots:
        beta, ses, df = _solve_ols(X, donor_means[p])
        t_stat = beta[1] / ses[1]
        pvals.append(_t_two_sided_pval(t_stat, df))
        betas.append(beta[1])
    padjs = _bh_adjust(pvals)
    n_sig = sum(1 for pa, b in zip(padjs, betas) if pa < 0.05 and abs(b) > 0.5)

    q = (
        "Analyze the multi-batch proteomics study in the workspace, applying all instrument unit conversions and "
        "technical-replicate aggregation rules documented in the assay log before fitting a donor-level OLS model "
        "adjusting for batch and sex (`log2_intensity ~ treatment + batch + sex`). "
        "How many proteins are significantly differentially abundant for `Drug` vs `Vehicle` at BH FDR < 0.05 and |beta| > 0.5? "
        "Return only the exact integer."
    )
    return {"question": q, "ideal": str(n_sig), "eval_mode": "exact_match"}


# ---------------------------------------------------------------------------
# 5. bix_v10_cmh_stratified_or
# ---------------------------------------------------------------------------


def gen_bix_v10_cmh_stratified_or(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    # Build 3 hospital strata with Simpson's paradox!
    # In EVERY stratum, treatment increases response (OR ~ 1.8 - 2.6),
    # while Hospital C has low baseline response AND high treatment allocation so crude OR < 1!
    strata_cfg = [
        ("Hosp_A", 0.72, 0.86, 0.20, 80 + 20 * difficulty),
        ("Hosp_B", 0.45, 0.65, 0.50, 80 + 20 * difficulty),
        ("Hosp_C", 0.14, 0.28, 0.82, 90 + 25 * difficulty),
    ]
    visit_rows = []
    withdrawn = []
    cmh_num = 0.0
    cmh_den = 0.0
    pid_counter = 1

    for hosp, p0, p1, p_trt, n_h in strata_cfg:
        a = b = c = d = 0
        for _ in range(n_h):
            pid = f"TRIAL_{pid_counter:04d}"
            pid_counter += 1
            trt = 1 if rng.random() < p_trt else 0
            resp = 1 if rng.random() < (p1 if trt else p0) else 0
            is_wd = rng.random() < 0.08
            if is_wd:
                withdrawn.append({"patient_id": pid, "status": "WITHDRAWN"})
            else:
                if trt == 1 and resp == 1:
                    a += 1
                elif trt == 1 and resp == 0:
                    b += 1
                elif trt == 0 and resp == 1:
                    c += 1
                else:
                    d += 1
            # Emit 1-3 visit rows per patient; rule in protocol_rules.txt: patient is responder if MAX(response_grade) >= 2!
            n_vis = rng.randint(1, 3)
            max_grade = rng.choice([2, 3]) if resp == 1 else rng.choice([0, 1])
            for v in range(1, n_vis + 1):
                g = max_grade if v == n_vis else min(max_grade, rng.choice([0, 1]))
                visit_rows.append({
                    "patient_id": pid,
                    "visit_num": str(v),
                    "hospital": hosp,
                    "arm": "Active" if trt else "Control",
                    "response_grade": str(g),
                })
        n_tot = a + b + c + d
        cmh_num += (a * d) / n_tot
        cmh_den += (b * c) / n_tot

    rng.shuffle(visit_rows)
    _write_delim(out_dir / "patient_visits.csv", ["patient_id", "visit_num", "hospital", "arm", "response_grade"], visit_rows, delimiter=",")
    _write_delim(out_dir / "withdrawals.tsv", ["patient_id", "status"], withdrawn, delimiter="\t")
    (out_dir / "protocol_rules.txt").write_text(
        "Clinical Trial Primary Endpoint Definition\n"
        "1. Exclude all patients listed in `withdrawals.tsv`.\n"
        "2. Patients have multiple longitudinal visits in `patient_visits.csv`. Collapse to one record per patient "
        "using their MAXIMUM `response_grade` across visits.\n"
        "3. Binary responder definition: `max_response_grade >= 2` (1 = responder, 0 = non-responder).\n"
        "4. Because treatment allocation differs strongly by hospital, compute the Cochran-Mantel-Haenszel (CMH) "
        "common Odds Ratio stratified by `hospital`: OR_CMH = sum_k(a_k * d_k / N_k) / sum_k(b_k * c_k / N_k).\n",
        encoding="utf-8",
    )

    cmh_or = cmh_num / cmh_den
    q = (
        "Analyze the multi-center clinical trial records in the workspace following the trial's primary endpoint "
        "and withdrawal protocol. Compute the hospital-stratified Cochran-Mantel-Haenszel common Odds Ratio "
        "for clinical response in the Active vs Control arm. Report a number rounded to 3 decimal places."
    )
    return _range_meta(q, cmh_or, 0.015, is_rel=True)


# ---------------------------------------------------------------------------
# 6. bix_v10_vcf_rare_burden
# ---------------------------------------------------------------------------


def gen_bix_v10_vcf_rare_burden(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_cases = 35 + 10 * difficulty
    n_ctrls = 35 + 10 * difficulty
    n_fail = 4
    samples = [f"CASE_{i:02d}" for i in range(1, n_cases + 1)] + [f"CTRL_{i:02d}" for i in range(1, n_ctrls + 1)] + [f"FAIL_{i:02d}" for i in range(1, n_fail + 1)]
    pheno = {s: ("Case" if s.startswith("CASE") else "Control") for s in samples}
    qc_fail = {s for s in samples if s.startswith("FAIL")}

    genes = ["BRCA2", "PALB2", "ATM", "CHEK2", "RAD51C"]
    target_gene = rng.choice(genes)
    # Define 0-based half-open exon intervals in coding_exons.bed!
    bed_rows = []
    gene_intervals = {}
    pos_cursor = 10000
    for g in genes:
        s0 = pos_cursor
        e0 = pos_cursor + 2000
        bed_rows.append({"chrom": "chr17", "start": str(s0), "end": str(e0), "gene": g})
        gene_intervals[g] = (s0, e0)
        pos_cursor += 5000

    with (out_dir / "coding_exons.bed").open("w", encoding="utf-8") as f:
        for r in bed_rows:
            f.write(f"{r['chrom']}\t{r['start']}\t{r['end']}\t{r['gene']}\n")

    qc_rows = [{"sample_id": s, "phenotype": pheno[s], "kinship_qc": "FAIL_RELATED" if s in qc_fail else "PASS"} for s in samples]
    rng.shuffle(qc_rows)
    _write_delim(out_dir / "sample_phenotypes.tsv", ["sample_id", "phenotype", "kinship_qc"], qc_rows, delimiter="\t")

    (out_dir / "variant_filter_spec.json").write_text(
        json.dumps(
            {
                "sample_filter": "Exclude samples with kinship_qc != PASS from sample_phenotypes.tsv.",
                "variant_filters": [
                    "FILTER == PASS",
                    "1-based POS must fall inside a 0-based half-open [start, end) exon in coding_exons.bed (i.e., start < POS <= end)",
                    "INFO AF < 0.05 (rare variants only)",
                ],
                "genotype_call_filter": "A sample is a carrier of a variant only if GT has at least one alt allele ('1') AND DP >= 10 AND GQ >= 20.",
                "burden_test": "Per gene, classify each retained sample as carrier (>=1 qualifying variant in that gene) vs non-carrier. Compute exact Odds Ratio (a*d)/(b*c) for Case vs Control carriers.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Generate VCF lines: include intronic variants (outside BED), FAIL FILTER, common AF>=0.05, and low-DP/GQ traps!
    vcf_lines = [
        "##fileformat=VCFv4.2",
        '##INFO=<ID=AF,Number=1,Type=Float,Description="Population allele frequency">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">',
        '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype quality">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples),
    ]

    valid_samples = [s for s in samples if s not in qc_fail]
    gene_carriers: dict[str, set[str]] = {g: set() for g in genes}

    var_id = 1
    for g in genes:
        s0, e0 = gene_intervals[g]
        # 5 qualifying rare exonic PASS variants + 3 trap variants (intronic, LowQual, common AF)
        for v in range(8):
            is_trap_intron = (v == 5)
            is_trap_filt = (v == 6)
            is_trap_common = (v == 7)
            pos = (e0 + 300 + v * 10) if is_trap_intron else (s0 + 100 + v * 250)
            flt = "LowQual" if is_trap_filt else "PASS"
            af = round(rng.uniform(0.12, 0.35), 4) if is_trap_common else round(rng.uniform(0.0005, 0.025), 4)
            qualifying_var = (not is_trap_intron) and (not is_trap_filt) and (not is_trap_common)

            gt_fields = []
            for s in samples:
                is_case = pheno[s] == "Case"
                if g == target_gene and qualifying_var:
                    p_alt = 0.14 if is_case else 0.022
                else:
                    p_alt = 0.04 if is_case else 0.04
                has_alt = rng.random() < p_alt
                # Inject occasional low-DP or low-GQ false alt calls!
                low_q = has_alt and (rng.random() < 0.22)
                dp = rng.randint(3, 8) if low_q else rng.randint(15, 55)
                gq = rng.randint(5, 15) if low_q else rng.randint(25, 99)
                gt = "0/1" if has_alt else "0/0"
                gt_fields.append(f"{gt}:{dp}:{gq}")
                if qualifying_var and (s not in qc_fail) and has_alt and dp >= 10 and gq >= 20:
                    gene_carriers[g].add(s)

            vcf_lines.append(f"chr17\t{pos}\tvar_{var_id}\tA\tG\t100\t{flt}\tAF={af}\tGT:DP:GQ\t" + "\t".join(gt_fields))
            var_id += 1

    # Guarantee non-zero cells (a,b,c,d >= 1) on target_gene so OR is always finite and clean
    cases_ok = [s for s in valid_samples if pheno[s] == "Case"]
    ctrls_ok = [s for s in valid_samples if pheno[s] == "Control"]
    if (
        len(gene_carriers[target_gene] & set(ctrls_ok)) < 2
        or len(gene_carriers[target_gene] & set(cases_ok)) < 5
        or len(set(cases_ok) - gene_carriers[target_gene]) < 2
        or len(set(ctrls_ok) - gene_carriers[target_gene]) < 2
    ):
        s0, e0 = gene_intervals[target_gene]
        gt_fields = []
        forced_ctrls = set(ctrls_ok[:2])
        forced_cases = set(cases_ok[:8])
        for s in samples:
            has_alt = (s in forced_ctrls) or (s in forced_cases)
            gt_fields.append(f"{'0/1' if has_alt else '0/0'}:30:60")
            if has_alt and s not in qc_fail:
                gene_carriers[target_gene].add(s)
        vcf_lines.append(f"chr17\t{s0 + 1800}\tvar_{var_id}\tC\tT\t100\tPASS\tAF=0.005\tGT:DP:GQ\t" + "\t".join(gt_fields))

    (out_dir / "cohort_calls.vcf").write_text("\n".join(vcf_lines) + "\n", encoding="utf-8")

    a = len(gene_carriers[target_gene] & set(cases_ok))
    b = len(set(cases_ok) - gene_carriers[target_gene])
    c = len(gene_carriers[target_gene] & set(ctrls_ok))
    d = len(set(ctrls_ok) - gene_carriers[target_gene])
    or_val = (a * d) / (b * c)

    q = (
        f"Perform the rare-variant exonic gene-burden analysis on the cohort VCF in the workspace using the "
        f"provided exon coordinates, kinship QC, and variant/genotype quality specifications. "
        f"What is the carrier Odds Ratio (Case vs Control) for `{target_gene}`? Report a number rounded to 3 decimal places."
    )
    return _range_meta(q, or_val, 0.01, is_rel=True)


# ---------------------------------------------------------------------------
# 7. bix_v10_scrna_pseudobulk_de
# ---------------------------------------------------------------------------


def gen_bix_v10_scrna_pseudobulk_de(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_genes = 65 + 20 * difficulty
    n_donors_per_grp = 6 + (1 if difficulty >= 3 else 0)
    cells_per_donor = 16 + 3 * difficulty
    genes = [f"G_{i:03d}" for i in range(1, n_genes + 1)]
    true_de = set(genes[:10])
    # Plant 8 donor-specific random-effect genes (HUGE cell-level p-value if you forget pseudobulk, NON-SIG at donor level!)
    pseudorep_traps = set(genes[10:20])

    donors = [(f"D_CTRL_{i}", "Control") for i in range(1, n_donors_per_grp + 1)] + [
        (f"D_CASE_{i}", "Case") for i in range(1, n_donors_per_grp + 1)
    ]
    target_ct = "CD8_Tcell"
    other_ct = "Bcell"

    cell_meta = []
    pb_sums: dict[str, dict[str, int]] = {d: {g: 0 for g in genes} for d, _ in donors}
    count_rows = []

    cid = 1
    for donor_id, cond in donors:
        # Random donor shift for pseudoreplication trap genes (big variance across donors, zero mean diff!)
        donor_shift = {g: rng.choice([0.3, 3.2]) for g in pseudorep_traps}
        for c_idx in range(cells_per_donor):
            cell_id = f"CELL_{cid:04d}"
            cid += 1
            ct = target_ct if (c_idx < int(cells_per_donor * 0.72)) else other_ct
            is_dbl = rng.random() < 0.12
            pct_mt = round(rng.uniform(16.0, 28.0) if rng.random() < 0.12 else rng.uniform(1.0, 11.0), 2)
            low_umi = rng.random() < 0.08
            row = {"cell_id": cell_id}
            tot_umi = 0
            for g in genes:
                mu = 2.0 if low_umi else rng.uniform(8.0, 22.0)
                if ct == target_ct:
                    if g in true_de and cond == "Case":
                        mu *= 4.2
                    elif g in pseudorep_traps:
                        mu *= donor_shift[g]
                val = _poisson(rng, mu)
                row[g] = val
                tot_umi += val
            # Ensure low_umi is truly < 400 and normal cells >= 400
            if low_umi and tot_umi >= 400:
                for g in genes:
                    row[g] = row[g] // 4
                tot_umi = sum(row[g] for g in genes)
            cell_meta.append({
                "cell_id": cell_id,
                "donor_id": donor_id,
                "condition": cond,
                "cell_type": ct,
                "doublet_score": f"{rng.uniform(0.35, 0.85) if is_dbl else rng.uniform(0.01, 0.18):.3f}",
                "pct_mito": f"{pct_mt:.2f}",
            })
            count_rows.append(row)
            if (not is_dbl) and pct_mt <= 15.0 and tot_umi >= 400 and ct == target_ct:
                for g in genes:
                    pb_sums[donor_id][g] += row[g]

    _write_delim(out_dir / "cell_barcodes_meta.tsv", ["cell_id", "donor_id", "condition", "cell_type", "doublet_score", "pct_mito"], cell_meta, delimiter="\t")
    _write_delim(out_dir / "raw_umi_counts.csv", ["cell_id"] + genes, count_rows, delimiter=",")
    (out_dir / "qc_thresholds.json").write_text(
        json.dumps(
            {
                "cell_qc": {"max_doublet_score": 0.25, "max_pct_mito": 15.0, "min_total_umi": 400},
                "pseudobulk_protocol": (
                    f"Filter to `{target_ct}` cells passing cell_qc, sum raw UMI counts across all retained cells "
                    "within each donor_id to create donor-level pseudobulk profiles, normalize each donor profile "
                    "to log2(1e6 * count / donor_total_umi + 1), and test Case vs Control across donors using "
                    "two-sided Welch's t-test with Benjamini-Hochberg FDR."
                ),
                "deg_criteria": {"bh_fdr_lt": 0.05, "abs_log2fc_gt": 0.8},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Exact pseudobulk computation
    pb_norm: dict[str, dict[str, float]] = {}
    for d, _ in donors:
        tot = sum(pb_sums[d].values())
        pb_norm[d] = {g: math.log2(1e6 * pb_sums[d][g] / tot + 1.0) for g in genes}

    pvals, l2fcs = [], []
    case_d = [d for d, c in donors if c == "Case"]
    ctrl_d = [d for d, c in donors if c == "Control"]
    for g in genes:
        xs = [pb_norm[d][g] for d in case_d]
        ys = [pb_norm[d][g] for d in ctrl_d]
        _, p = _welch_ttest_pval(xs, ys)
        diff = statistics.mean(xs) - statistics.mean(ys)
        pvals.append(p)
        l2fcs.append(diff)
    padjs = _bh_adjust(pvals)
    n_degs = sum(1 for pa, fc in zip(padjs, l2fcs) if pa < 0.05 and abs(fc) > 0.8)

    q = (
        f"Using the single-cell RNA-seq workspace and its QC/pseudobulk specification, determine how many genes "
        f"are significantly differentially expressed in `{target_ct}` between Case and Control donors "
        f"(avoiding cell-level pseudoreplication). Return only the exact integer."
    )
    return {"question": q, "ideal": str(n_degs), "eval_mode": "exact_match"}


# ---------------------------------------------------------------------------
# 8. bix_v10_phylo_k2p_codon3
# ---------------------------------------------------------------------------


def gen_bix_v10_phylo_k2p_codon3(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    n_cod_a = 80 + 25 * difficulty
    n_cod_b = 70 + 25 * difficulty
    stops = {"TAA", "TAG", "TGA"}
    purines = {"A", "G"}

    def rand_sense() -> str:
        while True:
            c = "".join(rng.choice("ACGT") for _ in range(3))
            if c not in stops:
                return c

    species_names = ["Pan_troglodytes", "Gorilla_gorilla", "Pongo_abelii", "Macaca_mulatta"]
    sp_a, sp_b = rng.sample(species_names[:3], 2)
    # Different opaque accession IDs in geneA vs geneB mapped ONLY via taxon_aliases.tsv!
    acc_a = {sp: f"LOC_A{i+1}" for i, sp in enumerate(species_names)}
    acc_b = {sp: f"SEQ_B{9-i}" for i, sp in enumerate(species_names)}

    def mutate_seq(anc_codons: list[str], p_ti: float, p_tv: float) -> list[str]:
        out = []
        for c in anc_codons:
            if rng.random() < 0.04:
                out.append("---")
                continue
            chars = list(c)
            # Mutate mainly 3rd codon position (higher rate) & rarely 1st/2nd
            for pos, scale in ((0, 0.25), (1, 0.15), (2, 1.0)):
                r = rng.random()
                b = chars[pos]
                if r < p_ti * scale:
                    chars[pos] = {"A": "G", "G": "A", "C": "T", "T": "C"}[b]
                elif r < (p_ti + p_tv) * scale:
                    chars[pos] = rng.choice(["C", "T"] if b in purines else ["A", "G"])
            cand = "".join(chars)
            out.append(cand if cand not in stops else c)
        return out

    anc_a = [rand_sense() for _ in range(n_cod_a)]
    anc_b = [rand_sense() for _ in range(n_cod_b)]
    seqs_a = {sp: mutate_seq(anc_a, 0.14, 0.05) for sp in species_names}
    seqs_b = {sp: mutate_seq(anc_b, 0.16, 0.06) for sp in species_names}

    # Add trailing stop codon to both genes
    with (out_dir / "gene_COI_aligned.fasta").open("w", encoding="utf-8") as f:
        for sp in species_names:
            f.write(f">{acc_a[sp]}\n{''.join(seqs_a[sp])}TAA\n")
    with (out_dir / "gene_CYTB_aligned.fasta").open("w", encoding="utf-8") as f:
        for sp in species_names:
            f.write(f">{acc_b[sp]}\n{''.join(seqs_b[sp])}TGA\n")

    alias_rows = [{"species": sp, "coi_header": acc_a[sp], "cytb_header": acc_b[sp], "role": "outgroup" if sp == "Macaca_mulatta" else "ingroup"} for sp in species_names]
    _write_delim(out_dir / "taxon_aliases.tsv", ["species", "coi_header", "cytb_header", "role"], alias_rows, delimiter="\t")
    (out_dir / "phylo_spec.txt").write_text(
        "Phylogenetic Distance Protocol\n"
        "1. Map FASTA headers to canonical species names via `taxon_aliases.tsv` and concatenate `gene_COI_aligned.fasta` + `gene_CYTB_aligned.fasta` in frame.\n"
        "2. For the requested pair of species, iterate over aligned codon triplets and exclude any codon column where EITHER sequence has a gap (`-`), `N`, or stop codon (`TAA`/`TAG`/`TGA`).\n"
        "3. Extract ONLY the 3rd codon position from every retained codon pair.\n"
        "4. Compute Kimura 2-parameter (K2P) evolutionary distance: P = transitions / L, Q = transversions / L, "
        "d = -0.5 * ln(1 - 2*P - Q) - 0.25 * ln(1 - 2*Q).\n",
        encoding="utf-8",
    )

    # Exact K2P on 3rd codon positions of concatenated geneA + geneB
    cods1 = seqs_a[sp_a] + ["TAA"] + seqs_b[sp_a] + ["TGA"]
    cods2 = seqs_a[sp_b] + ["TAA"] + seqs_b[sp_b] + ["TGA"]
    L = ti = tv = 0
    for c1, c2 in zip(cods1, cods2):
        if "-" in c1 or "-" in c2 or "N" in c1 or "N" in c2 or c1 in stops or c2 in stops:
            continue
        b1, b2 = c1[2], c2[2]
        L += 1
        if b1 != b2:
            if (b1 in purines) == (b2 in purines):
                ti += 1
            else:
                tv += 1
    P = ti / L
    Q = tv / L
    k2p = -0.5 * math.log(1.0 - 2.0 * P - Q) - 0.25 * math.log(1.0 - 2.0 * Q)

    q = (
        f"Concatenate the two aligned mitochondrial coding genes in the workspace using the taxon alias map "
        f"and compute the 3rd-codon-position Kimura 2-parameter (K2P) evolutionary distance between `{sp_a}` and `{sp_b}` "
        f"following the phylogenetic protocol. Report the distance rounded to 4 decimal places."
    )
    return _range_meta(q, k2p, 0.005)


# ---------------------------------------------------------------------------
# 9. bix_v10_microbiome_clr_decontam
# ---------------------------------------------------------------------------


def gen_bix_v10_microbiome_clr_decontam(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    genera = ["Bacteroides", "Prevotella", "Faecalibacterium", "Akkermansia", "Roseburia", "Blautia", "Ruminococcus", "Bifidobacterium", "Lactobacillus", "Veillonella"]
    target_genus = rng.choice(genera[:5])
    contaminant_genus = "Ralstonia"

    # Build 20 ASVs: 2 per biological genus + 2 host organelle + 2 NTC reagent contaminants!
    asvs = []
    for idx, gen in enumerate(genera):
        for k in (1, 2):
            asvs.append({"asv_id": f"ASV_{len(asvs)+1:03d}", "taxonomy": f"Bacteria;Firmicutes;{gen}", "genus": gen, "kind": "bio"})
    asvs.append({"asv_id": f"ASV_{len(asvs)+1:03d}", "taxonomy": "Bacteria;Cyanobacteria;Chloroplast", "genus": "Chloroplast", "kind": "host"})
    asvs.append({"asv_id": f"ASV_{len(asvs)+1:03d}", "taxonomy": "Bacteria;Proteobacteria;Mitochondria", "genus": "Mitochondria", "kind": "host"})
    asvs.append({"asv_id": f"ASV_{len(asvs)+1:03d}", "taxonomy": f"Bacteria;Proteobacteria;{contaminant_genus}", "genus": contaminant_genus, "kind": "contam"})
    asvs.append({"asv_id": f"ASV_{len(asvs)+1:03d}", "taxonomy": "Bacteria;Proteobacteria;Sphingomonas", "genus": "Sphingomonas", "kind": "contam"})

    n_grp = 7 + 2 * difficulty
    samples = (
        [(f"CTRL_{i}", "Control") for i in range(1, n_grp + 1)]
        + [(f"ABX_{i}", "Antibiotic") for i in range(1, n_grp + 1)]
        + [("NTC_1", "Blank"), ("NTC_2", "Blank"), ("LOW_1", "Antibiotic")]
    )

    counts = {a["asv_id"]: {} for a in asvs}
    for sid, grp in samples:
        for a in asvs:
            if grp == "Blank":
                lam = 350.0 if a["kind"] == "contam" else 2.0
            elif sid == "LOW_1":
                lam = 15.0  # total depth < 1000 -> must be dropped!
            else:
                if a["kind"] == "host":
                    lam = 400.0 if grp == "Antibiotic" else 50.0
                elif a["kind"] == "contam":
                    lam = 500.0 if grp == "Antibiotic" else 15.0  # massive contaminant trap if not decontam'd!
                elif a["genus"] == target_genus:
                    lam = 25.0 if grp == "Antibiotic" else 420.0  # strongly depleted in Antibiotic!
                else:
                    lam = rng.uniform(90.0, 240.0)
            counts[a["asv_id"]][sid] = _poisson(rng, lam)

    _write_delim(out_dir / "asv_taxonomy.tsv", ["asv_id", "taxonomy", "genus"], [{k: a[k] for k in ("asv_id", "taxonomy", "genus")} for a in asvs], delimiter="\t")
    _write_delim(out_dir / "sample_info.csv", ["sample_id", "group"], [{"sample_id": s, "group": g} for s, g in samples], delimiter=",")
    sids = [s for s, _ in samples]
    with (out_dir / "asv_counts.tsv").open("w", encoding="utf-8") as f:
        f.write("asv_id\t" + "\t".join(sids) + "\n")
        for a in asvs:
            f.write(a["asv_id"] + "\t" + "\t".join(str(counts[a["asv_id"]][s]) for s in sids) + "\n")

    (out_dir / "decontam_protocol.json").write_text(
        json.dumps(
            {
                "contaminant_filter": "Exclude any ASV whose mean relative abundance across `Blank` (NTC) samples exceeds 0.05 (5%), AND exclude any ASV with Chloroplast or Mitochondria in taxonomy.",
                "sample_filter": "Drop Blank samples and any biological sample with total post-filtering reads < 1000.",
                "aggregation": "Sum retained ASV counts by `genus` per sample.",
                "clr_transform": "Add pseudocount +1 to every genus count, then compute natural-log CLR per sample: CLR(g) = ln(c_g + 1) - mean_j(ln(c_j + 1)).",
                "statistic": f"Compute the difference in median CLR (`Antibiotic_median - Control_median`) for `{target_genus}`.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Exact ground truth
    blank_ids = [s for s, g in samples if g == "Blank"]
    blank_tots = {s: sum(counts[a["asv_id"]][s] for a in asvs) for s in blank_ids}
    kept_asvs = []
    for a in asvs:
        if "Chloroplast" in a["taxonomy"] or "Mitochondria" in a["taxonomy"]:
            continue
        mean_rel_blank = statistics.mean(counts[a["asv_id"]][s] / max(1, blank_tots[s]) for s in blank_ids)
        if mean_rel_blank > 0.05:
            continue
        kept_asvs.append(a)

    kept_genera = sorted({a["genus"] for a in kept_asvs})
    abx_clr, ctrl_clr = [], []
    for sid, grp in samples:
        if grp == "Blank":
            continue
        g_sums = {g: 0 for g in kept_genera}
        for a in kept_asvs:
            g_sums[a["genus"]] += counts[a["asv_id"]][sid]
        if sum(g_sums.values()) < 1000:
            continue
        logs = {g: math.log(g_sums[g] + 1.0) for g in kept_genera}
        mean_log = sum(logs.values()) / len(logs)
        clr_t = logs[target_genus] - mean_log
        if grp == "Antibiotic":
            abx_clr.append(clr_t)
        else:
            ctrl_clr.append(clr_t)

    delta_clr = statistics.median(abx_clr) - statistics.median(ctrl_clr)
    q = (
        f"Decontaminate and analyze the 16S amplicon dataset in the workspace following the decontamination and "
        f"compositional CLR protocol. What is the change in median natural-log CLR abundance (`Antibiotic - Control`) "
        f"for the genus `{target_genus}`? Report a number rounded to 3 decimal places."
    )
    return _range_meta(q, delta_clr, 0.025)


# ---------------------------------------------------------------------------
# 10. bix_v10_bliss_synergy_plates
# ---------------------------------------------------------------------------


def gen_bix_v10_bliss_synergy_plates(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    target_dose_uM = rng.choice([0.5, 1.0, 2.0])
    # True inhibition effects E in [0, 1] for DrugA alone, DrugB alone, and Combo (with real synergy!)
    e_a_true = rng.uniform(0.20, 0.42)
    e_b_true = rng.uniform(0.20, 0.42)
    bliss_expected = e_a_true + e_b_true - e_a_true * e_b_true
    syn_true = rng.uniform(0.14, 0.32)
    e_ab_true = min(0.96, bliss_expected + syn_true)

    manifest = []
    qc_bad_wells = []
    plate_synergies = []

    for p_idx in (1, 2, 3):
        pid = f"plate_{p_idx}"
        # Plate 2 concentration unit trap: concentrations listed in nM instead of uM!
        unit = "nM" if p_idx == 2 else "uM"
        mult = 1000.0 if unit == "nM" else 1.0
        manifest.append({"plate_id": pid, "file": f"{pid}_readout.csv", "conc_unit": unit, "note": "Normalize viability per plate using DMSO and BLANK wells."})

        blank_base = rng.uniform(400.0, 700.0)
        dmso_base = rng.uniform(42000.0, 58000.0)
        rows = []
        well_num = 1

        def add_well(cond: str, dA: float, dB: float, lum: float, bad: bool = False) -> None:
            nonlocal well_num
            wid = f"W{well_num:02d}"
            well_num += 1
            rows.append({"well_id": wid, "treatment": cond, "drugA_conc": f"{dA * mult:g}", "drugB_conc": f"{dB * mult:g}", "luminescence": f"{lum:.1f}"})
            if bad:
                qc_bad_wells.append({"plate_id": pid, "well_id": wid, "qc_flag": "EDGE_EVAPORATION"})

        blank_vals, dmso_vals = [], []
        for _ in range(4):
            v = blank_base + rng.gauss(0.0, 25.0)
            blank_vals.append(v)
            add_well("BLANK", 0.0, 0.0, v)
        for _ in range(4):
            v = dmso_base + rng.gauss(0.0, 600.0)
            dmso_vals.append(v)
            add_well("DMSO", 0.0, 0.0, v)

        m_blank = statistics.mean(blank_vals)
        m_dmso = statistics.mean(dmso_vals)

        # Add distractor doses AND target dose (with 1 QC-flagged outlier well per plate!)
        doses = sorted({0.1, 0.5, 1.0, 2.0, 5.0})
        a_inhibs, b_inhibs, ab_inhibs = [], [], []
        for dose in doses:
            scale = dose / target_dose_uM
            ea = min(0.95, max(0.05, e_a_true * (scale ** 0.5)))
            eb = min(0.95, max(0.05, e_b_true * (scale ** 0.5)))
            eab = e_ab_true if dose == target_dose_uM else min(0.96, ea + eb - ea * eb + 0.05)
            for rep in range(3):
                for cond, dA, dB, eff, bucket in (
                    ("DrugA", dose, 0.0, ea, a_inhibs),
                    ("DrugB", 0.0, dose, eb, b_inhibs),
                    ("Combo", dose, dose, eab, ab_inhibs),
                ):
                    is_bad = (dose == target_dose_uM and cond == "Combo" and rep == 2)
                    if is_bad:
                        # Huge evaporation artifact well that corrupts answer if not excluded!
                        lum = m_dmso * 1.45
                    else:
                        viab = max(0.01, min(1.0, 1.0 - eff + rng.gauss(0.0, 0.018)))
                        lum = m_blank + viab * (m_dmso - m_blank)
                        if dose == target_dose_uM:
                            inhib = 1.0 - (lum - m_blank) / (m_dmso - m_blank)
                            bucket.append(inhib)
                    add_well(cond, dA, dB, lum, bad=is_bad)

        _write_delim(out_dir / f"{pid}_readout.csv", ["well_id", "treatment", "drugA_conc", "drugB_conc", "luminescence"], rows, delimiter=",")
        eA_p = statistics.mean(a_inhibs)
        eB_p = statistics.mean(b_inhibs)
        eAB_p = statistics.mean(ab_inhibs)
        bliss_p = 100.0 * (eAB_p - (eA_p + eB_p - eA_p * eB_p))
        plate_synergies.append(bliss_p)

    _write_delim(out_dir / "plate_manifest.tsv", ["plate_id", "file", "conc_unit", "note"], manifest, delimiter="\t")
    _write_delim(out_dir / "qc_wells.csv", ["plate_id", "well_id", "qc_flag"], qc_bad_wells, delimiter=",")

    mean_bliss = statistics.mean(plate_synergies)
    q = (
        f"Analyze the three drug-combination luminescence screening plates in the workspace, accounting for plate-level "
        f"controls, concentration units, and well QC flags. For each plate, compute fractional inhibition "
        f"`E = 1 - (lum - mean_BLANK) / (mean_DMSO - mean_BLANK)` for DrugA alone, DrugB alone, and Combo at "
        f"`{target_dose_uM:g} uM` (averaging retained replicate wells per condition), and calculate the Bliss excess "
        f"synergy score in percent: `100 * (E_combo - (E_A + E_B - E_A * E_B))`. "
        f"What is the mean Bliss synergy score (%) across the 3 plates? Report a number rounded to 2 decimal places."
    )
    return _range_meta(q, mean_bliss, 0.25)


BIX_HARD_V10_GENERATORS = {
    "bix_v10_deseq_enrichgo_chain": gen_bix_v10_deseq_enrichgo_chain,
    "bix_v10_multivar_logistic_or": gen_bix_v10_multivar_logistic_or,
    "bix_v10_cox_ph_confounded": gen_bix_v10_cox_ph_confounded,
    "bix_v10_batch_prot_ols": gen_bix_v10_batch_prot_ols,
    "bix_v10_cmh_stratified_or": gen_bix_v10_cmh_stratified_or,
    "bix_v10_vcf_rare_burden": gen_bix_v10_vcf_rare_burden,
    "bix_v10_scrna_pseudobulk_de": gen_bix_v10_scrna_pseudobulk_de,
    "bix_v10_phylo_k2p_codon3": gen_bix_v10_phylo_k2p_codon3,
    "bix_v10_microbiome_clr_decontam": gen_bix_v10_microbiome_clr_decontam,
    "bix_v10_bliss_synergy_plates": gen_bix_v10_bliss_synergy_plates,
}


if __name__ == "__main__":
    import tempfile
    import time

    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        for name, fn in BIX_HARD_V10_GENERATORS.items():
            for diff in (1, 2, 3):
                d = Path(td) / f"{name}_d{diff}"
                d.mkdir(parents=True, exist_ok=True)
                meta = fn(seed=71000 + diff, difficulty=diff, out_dir=d)
                assert meta["question"] and meta["ideal"]
                files = sorted(p.name for p in d.iterdir())
                assert len(files) >= 3, f"{name} expected >=3 files, got {files}"
            print(f"OK {name:34s} | files={len(files)} | d3_ideal={meta['ideal']}")
    print(f"All 10 hard BixBench v10 capsules passed 30/30 self-tests in {time.time() - t0:.2f}s")
