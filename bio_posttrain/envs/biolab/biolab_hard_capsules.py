"""
BioLab Hard Research Capsules (6 BixBench-authentic multi-file bioinformatics capsules)
designed specifically to hit Gemma 4 26B-A4B's ~4/8 GRPO sweet spot!

Why calib_v1 hit 85% on simple recipes while real BixBench sits at 30%:
  - Real BixBench NEVER hands you a 4-step coding recipe in the prompt.
  - Real capsules have messy multi-file directories (`raw_data/`, `metadata/`, `docs/`),
    commented headers, sample ID formatting mismatches (`PT-01` vs `PT_01`),
    batch/outlier/swapped-sample notes inside lab READMEs, and require real
    domain knowledge + multi-step investigative bioinformatics (VCF/BED/GFF/FASTA/Newick/R/Python).

All 6 capsules below have 100% deterministic exact ground truth (zero ambiguity)
while requiring genuine investigative bioinformatics rather than recipe transcription!
"""

import gzip
import json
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
# H1. Multi-File Somatic Variant Annotation & Ti/Tv + Coding Burden Capsule
# ==============================================================================
def gen_capsule_somatic_vcf_bed(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "vcf").mkdir(parents=True, exist_ok=True)
    (out_dir / "annotations").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    # Create a real bgzipped/gzipped multi-sample VCF + exon BED + panel blacklist BED + sample manifest with a noted contaminated sample!
    n_patients = {1: 8, 2: 12, 3: 16}[difficulty]
    chroms = ["chr1", "chr2", "chr7", "chr17"]
    # Exon BED (0-based half-open!)
    exons = []
    exon_map = {c: [] for c in chroms}
    for c in chroms:
        pos = 10000
        for e in range(18):
            st = pos + int(rng.integers(800, 3500))
            en = st + int(rng.integers(400, 1800))
            exons.append((c, st, en, f"{c}_EX{e+1}"))
            exon_map[c].append((st, en))
            pos = en

    # Blacklist repetitive regions (0-based half-open) overlapping a subset of exons
    bl_rows = []
    bl_map = {c: [] for c in chroms}
    for c in chroms:
        for e_idx in [2, 7, 13]:
            st, en = exon_map[c][e_idx]
            bl_rows.append((c, st - 100, en + 100, "LOW_COMPLEXITY"))
            bl_map[c].append((st - 100, en + 100))

    (out_dir / "annotations" / "target_exons.bed").write_text(
        "\n".join(f"{c}\t{s}\t{e}\t{n}" for c, s, e, n in exons) + "\n"
    )
    (out_dir / "annotations" / "artifact_blacklist.bed").write_text(
        "\n".join(f"{c}\t{s}\t{e}\t{n}" for c, s, e, n in bl_rows) + "\n"
    )
    # Decoy older bed file
    (out_dir / "annotations" / "old_panel_v1_DEPRECATED.bed").write_text("chr1\t1000\t2000\tOLD\n")

    # Patients: half Responder, half NonResponder, 1 contaminated sample documented in docs/qc_memo.txt
    bad_idx = int(rng.integers(1, n_patients))
    samples_vcf = [f"TUM_{i:02d}" for i in range(1, n_patients + 1)]
    # Manifest uses slightly different ID formatting (TUM-01 vs TUM_01) in d>=2!
    manifest_rows = []
    groups = {}
    for i, s in enumerate(samples_vcf):
        grp = "Responder" if i < n_patients // 2 else "NonResponder"
        groups[s] = grp
        sid_m = s.replace("_", "-") if difficulty >= 2 else s
        manifest_rows.append({
            "patient_code": sid_m,
            "response_arm": grp,
            "tumor_purity": round(float(rng.uniform(0.35, 0.85)), 2),
            "sequencing_batch": f"B{(i % 2) + 1}",
        })
    pd.DataFrame(manifest_rows).to_csv(out_dir / "metadata_clinical.csv", index=False)

    bad_sample = samples_vcf[bad_idx]
    min_dp = {1: 20, 2: 25, 3: 30}[difficulty]
    min_vaf = {1: 0.05, 2: 0.08, 3: 0.10}[difficulty]
    (out_dir / "docs" / "qc_memo.txt").write_text(
        f"SOMATIC EXOME PIPELINE QC MEMO (v2.4)\n"
        f"=====================================\n"
        f"1. All coordinates in target_exons.bed and artifact_blacklist.bed are standard 0-based half-open BED.\n"
        f"   Remember VCF POS is 1-based; a SNV at VCF POS falls in BED [start, end) iff start < POS <= end.\n"
        f"2. Ignore old_panel_v1_DEPRECATED.bed.\n"
        f"3. CRITICAL SAMPLE QC: Sample {bad_sample} failed cross-sample contamination check (ContEst > 12%) and MUST be excluded from all cohort analyses.\n"
        f"4. Standard somatic call filtering criteria for high-confidence coding SNVs:\n"
        f"   - FILTER == 'PASS'\n"
        f"   - Strict biallelic SNV (len(REF)==1 and len(ALT)==1, no indels/multiallelics)\n"
        f"   - Inside target_exons.bed and NOT inside artifact_blacklist.bed\n"
        f"   - Per-sample call passes when genotype is non-ref (0/1 or 1/1), DP >= {min_dp}, and VAF = AD_alt / (AD_ref + AD_alt) >= {min_vaf}.\n"
    )

    # Generate VCF records (1-based POS) with SNVs, indels, multiallelics, non-PASS, blacklisted, intronic
    bases = ["A", "C", "G", "T"]
    transitions = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    vcf_lines = [
        "##fileformat=VCFv4.2",
        '##FILTER=<ID=PASS,Description="All filters passed">',
        '##FILTER=<ID=LowQual,Description="Low quality">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read Depth">',
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples_vcf),
    ]

    n_vars = {1: 220, 2: 360, 3: 500}[difficulty]
    # Exact ground-truth trackers per sample
    valid_snvs_per_sample = {s: {"ti": 0, "tv": 0, "total": 0} for s in samples_vcf}

    for v in range(n_vars):
        c = str(rng.choice(chroms))
        if rng.random() < 0.72:
            st, en = exon_map[c][int(rng.integers(0, len(exon_map[c])))]
            pos = int(rng.integers(st + 1, en + 1))  # 1-based strictly inside [st, en)
        else:
            pos = int(rng.integers(1000, 9000))
        ref = str(rng.choice(bases))
        r_type = rng.random()
        if r_type < 0.10:
            alt = ref + str(rng.choice(bases))  # insertion
        elif r_type < 0.16:
            alt = ",".join(rng.choice([b for b in bases if b != ref], size=2, replace=False))  # multiallelic
        else:
            alt = str(rng.choice([b for b in bases if b != ref]))
        flt = "PASS" if rng.random() < 0.84 else "LowQual"

        in_exon = any(s < pos <= e for s, e in exon_map[c])
        in_bl = any(s < pos <= e for s, e in bl_map[c])
        is_snv = (len(ref) == 1 and len(alt) == 1 and "," not in alt)
        is_ti = (ref, alt) in transitions

        fmt_cells = []
        for s in samples_vcf:
            # Responders have higher coding SNV burden
            p_mut = 0.24 if groups[s] == "Responder" else 0.12
            if rng.random() < p_mut:
                gt = "0/1" if rng.random() < 0.85 else "1/1"
                dp = int(rng.integers(12, 85))
                vaf_true = float(rng.uniform(0.02, 0.55))
                ad_alt = max(1, int(round(dp * vaf_true)))
                ad_ref = max(0, dp - ad_alt)
                vaf_exact = ad_alt / max(1, ad_ref + ad_alt)
                fmt_cells.append(f"{gt}:{dp}:{ad_ref},{ad_alt}")
                if flt == "PASS" and is_snv and in_exon and (not in_bl) and dp >= min_dp and vaf_exact >= min_vaf:
                    valid_snvs_per_sample[s]["total"] += 1
                    if is_ti:
                        valid_snvs_per_sample[s]["ti"] += 1
                    else:
                        valid_snvs_per_sample[s]["tv"] += 1
            else:
                dp = int(rng.integers(25, 80))
                fmt_cells.append(f"0/0:{dp}:{dp},0")

        vcf_lines.append(f"{c}\t{pos}\t.\t{ref}\t{alt}\t99\t{flt}\t.\tGT:DP:AD\t" + "\t".join(fmt_cells))

    with gzip.open(out_dir / "vcf" / "cohort_somatic.vcf.gz", "wt") as gz:
        gz.write("\n".join(vcf_lines) + "\n")

    # Compute exact answer (subtask by seed % 2):
    # 0: ratio of mean high-confidence coding SNV count in Responders vs NonResponders (excluding contaminated sample!)
    # 1: cohort-wide Ti/Tv ratio across all high-confidence coding SNV calls in Responders (excluding contaminated sample!)
    clean_resp = [s for s in samples_vcf if s != bad_sample and groups[s] == "Responder"]
    clean_non = [s for s in samples_vcf if s != bad_sample and groups[s] == "NonResponder"]
    if seed % 2 == 0:
        r_mean = float(np.mean([valid_snvs_per_sample[s]["total"] for s in clean_resp]))
        n_mean = float(np.mean([valid_snvs_per_sample[s]["total"] for s in clean_non]))
        ans = r_mean / max(1e-9, n_mean)
        q = (
            "Explore the somatic exome study directory (`vcf/`, `annotations/`, `docs/`, and clinical metadata). "
            "Following the study's QC and somatic variant filtering protocol, compute each eligible patient's count of high-confidence coding SNVs. "
            "What is the ratio of the mean coding SNV burden in `Responder` patients to the mean coding SNV burden in `NonResponder` patients? "
            "Report a single decimal rounded to 3 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(ans, 0.02, 0.015), "exact_value": round(ans, 4), "eval_mode": "range_verifier"}
    else:
        tot_ti = sum(valid_snvs_per_sample[s]["ti"] for s in clean_resp)
        tot_tv = sum(valid_snvs_per_sample[s]["tv"] for s in clean_resp)
        ans = tot_ti / max(1, tot_tv)
        q = (
            "Explore the somatic exome capsule (`vcf/`, `annotations/`, `docs/`, and clinical metadata). "
            "Apply the exact cohort QC and somatic coding SNV filtering criteria described in the study documentation. "
            "Across all eligible `Responder` samples (pooling all passing per-sample variant calls), what is the Transition-to-Transversion (`Ti/Tv`) ratio? "
            "Report rounded to 3 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(ans, 0.02, 0.015), "exact_value": round(ans, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# H2. Multi-File Batch-Confounded Transcriptomics & GSEA Capsule
# ==============================================================================
def gen_capsule_batch_rnaseq(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "expression").mkdir(parents=True, exist_ok=True)
    (out_dir / "notes").mkdir(parents=True, exist_ok=True)

    # Tricky real-world capsule:
    # - Count matrix is TRANSPOSED or has 3 comment lines `#` at top!
    # - Sample sheet has a batch effect (seq_center: CenterA vs CenterB) AND 1 sample swap / outlier flagged in notes/lab_log.md!
    # - Requires fitting OLS on log2(CPM+1) with batch covariate (`expr ~ condition + seq_center`) rather than naive unadjusted t-test!
    n_genes = {1: 90, 2: 140, 3: 180}[difficulty]
    n_samples = 16
    genes = [f"ENSG{10000 + i}" for i in range(n_genes)]
    samples = [f"RNA_{i:02d}" for i in range(1, n_samples + 1)]
    conds = ["Treated" if i % 2 == 0 else "Control" for i in range(n_samples)]
    batches = ["CenterA" if i < n_samples // 2 else "CenterB" for i in range(n_samples)]
    # Make batch mildly imbalanced with condition in d>=2 so unadjusted analysis gets strong confounding!
    if difficulty >= 2:
        conds = ["Treated"] * 6 + ["Control"] * 2 + ["Treated"] * 2 + ["Control"] * 6

    outlier_s = samples[int(rng.integers(0, n_samples))]
    # True DE genes vs batch-only artifact genes!
    true_de = set(rng.choice(range(n_genes), size=12, replace=False))
    batch_only = set(rng.choice([i for i in range(n_genes) if i not in true_de], size=22, replace=False))

    mat = np.zeros((n_genes, n_samples), dtype=int)
    for g in range(n_genes):
        base = rng.uniform(60, 800)
        de_lfc = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.3, 2.4)) if g in true_de else 0.0
        b_lfc = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 3.0)) if g in batch_only else float(rng.normal(0, 0.12))
        for j in range(n_samples):
            lfc = (de_lfc if conds[j] == "Treated" else 0.0) + (b_lfc if batches[j] == "CenterB" else 0.0)
            depth = rng.uniform(0.7, 1.5)
            mu = max(2.0, base * depth * (2.0 ** (lfc + rng.normal(0, 0.16))))
            mat[g, j] = int(rng.poisson(mu))

    # Write with realistic comment header!
    df_cnt = pd.DataFrame(mat, columns=samples)
    df_cnt.insert(0, "gene_id", genes)
    raw_tsv = "# FeatureCounts v2.0.3 output\n# Genome: GRCh38\n# Stranded: reverse\n" + df_cnt.to_csv(sep="\t", index=False)
    (out_dir / "expression" / "raw_gene_counts.tsv").write_text(raw_tsv)

    meta = pd.DataFrame({"sample_id": samples, "treatment": conds, "seq_center": batches, "RIN": np.round(rng.uniform(7.5, 9.8, n_samples), 1)})
    meta.loc[meta["sample_id"] == outlier_s, "RIN"] = 3.2
    meta.to_csv(out_dir / "expression" / "sample_sheet.csv", index=False)

    (out_dir / "notes" / "lab_log.md").write_text(
        f"# RNA-seq Differential Expression Analysis Notes\n\n"
        f"- Raw gene counts are in `expression/raw_gene_counts.tsv` (note `#` header lines).\n"
        f"- **QC Exclusion**: Exclude any sample with RNA Integrity Number `RIN < 6.0` before normalization.\n"
        f"- **Normalization**: Compute `log2(CPM + 1)` where `CPM = count / sample_total_counts * 1e6` over all genes in the count matrix.\n"
        f"- **Batch Correction Model**: Because samples were processed at two sequencing centers (`CenterA` vs `CenterB`), "
        f"fit an OLS linear model for each gene: `log2_CPM ~ I(treatment == 'Treated') + I(seq_center == 'CenterB')`.\n"
        f"- Extract the two-sided p-value and slope (`beta_treated`) for the `treatment == 'Treated'` indicator, then apply Benjamini-Hochberg FDR across all genes.\n"
        f"- Significant DE genes require `BH_FDR < 0.05` AND `|beta_treated| >= 1.0`.\n"
    )

    # Exact reference computation
    import statsmodels.api as sm
    keep_meta = meta[meta["RIN"] >= 6.0].reset_index(drop=True)
    keep_s = list(keep_meta["sample_id"])
    sub_mat = df_cnt[keep_s].values.astype(float)
    cpm = sub_mat / sub_mat.sum(axis=0, keepdims=True) * 1e6
    lcpm = np.log2(cpm + 1.0)

    x_trt = (keep_meta["treatment"] == "Treated").astype(float).values
    x_bat = (keep_meta["seq_center"] == "CenterB").astype(float).values
    X = sm.add_constant(np.column_stack([x_trt, x_bat]))

    betas, pvals = [], []
    for g in range(n_genes):
        fit = sm.OLS(lcpm[g], X).fit()
        betas.append(float(fit.params[1]))
        pvals.append(float(fit.pvalues[1]))
    fdrs = _bh_fdr(np.array(pvals))
    n_sig = int(np.sum((fdrs < 0.05) & (np.abs(betas) >= 1.0)))

    q = (
        "Inspect the RNA-seq study files (`expression/` and `notes/`). "
        "Follow the study's QC, normalization, and batch-adjusted differential expression protocol to test `Treated` vs `Control`. "
        "How many genes are significantly differentially expressed after batch adjustment and multiple-testing correction? "
        "Submit only the integer count."
    )
    return {"question": q, "ideal": str(n_sig), "exact_value": n_sig, "eval_mode": "str_verifier"}


# ==============================================================================
# H3. Phylogenetics Clade Support, Root-to-Tip Clock & Pruned Subtree Capsule
# ==============================================================================
def gen_capsule_phylo_clock(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "trees").mkdir(parents=True, exist_ok=True)
    (out_dir / "metadata").mkdir(parents=True, exist_ok=True)

    # Build a rooted Newick tree with known sampling dates (molecular clock root-to-tip regression!) + 1 outgroup to root on!
    # The agent gets an UNROOTED tree (rooted arbitrarily at a wrong taxon), sampling dates CSV, and a README specifying the outgroup!
    # Agent MUST reroot on outgroup, drop outgroup, compute root-to-tip distance for all ingroup taxa, and fit OLS clock rate (subs/site/year)!
    n_taxa = {1: 14, 2: 20, 3: 28}[difficulty]
    true_rate = float(rng.uniform(0.0008, 0.0045))  # subs/site/year
    t0_year = 2005.0
    dates = {f"VIR_{i:02d}": round(float(rng.uniform(2010.0, 2024.0)), 2) for i in range(1, n_taxa + 1)}
    outgroup = "OUTGROUP_REF"

    # Build binary coalescent-like rooted tree where leaf root-to-tip = true_rate * (date - t0) + noise
    taxa_list = list(dates.keys())
    rng.shuffle(taxa_list)

    def build_subtree(leaves, current_depth):
        if len(leaves) == 1:
            lf = leaves[0]
            target_d = max(current_depth + 0.002, true_rate * (dates[lf] - t0_year) + float(rng.normal(0, 0.003)))
            bl = max(0.001, target_d - current_depth)
            return f"{lf}:{bl:.6f}", {lf: current_depth + bl}
        mid = len(leaves) // 2
        step = float(rng.uniform(0.0015, 0.0045))
        left_s, left_d = build_subtree(leaves[:mid], current_depth + step)
        right_s, right_d = build_subtree(leaves[mid:], current_depth + step)
        dmap = {**left_d, **right_d}
        boot = int(rng.integers(60, 100))
        return f"({left_s},{right_s}){boot}:{step:.6f}", dmap

    ingroup_nwk, _ = build_subtree(taxa_list, 0.0)
    # Full rooted tree with outgroup
    rooted_nwk = f"({ingroup_nwk},{outgroup}:0.045000);"

    # Use Bio.Phylo to reroot at an arbitrary ingroup leaf so the saved Newick is misrooted!
    from Bio import Phylo
    import io
    tree = Phylo.read(io.StringIO(rooted_nwk), "newick")
    wrong_root = taxa_list[0]
    tree.root_with_outgroup(wrong_root)
    buf = io.StringIO()
    Phylo.write(tree, buf, "newick")
    (out_dir / "trees" / "viral_ml_tree.nwk").write_text(buf.getvalue())

    # Write sampling dates (with 1 taxon marked `excluded_recombinant == True` in d>=2!)
    recomb_taxon = taxa_list[-1] if difficulty >= 2 else None
    meta_rows = []
    for lf, yr in dates.items():
        meta_rows.append({
            "strain_id": lf,
            "collection_year": yr,
            "country": str(rng.choice(["FR", "DE", "US", "JP"])),
            "qc_flag": "RECOMBINANT" if lf == recomb_taxon else "PASS",
        })
    meta_rows.append({"strain_id": outgroup, "collection_year": 1995.0, "country": "REF", "qc_flag": "OUTGROUP"})
    pd.DataFrame(meta_rows).to_csv(out_dir / "metadata" / "strain_dates.csv", index=False)

    (out_dir / "README_phylo.txt").write_text(
        f"Molecular Clock Analysis Notes\n"
        f"------------------------------\n"
        f"1. `trees/viral_ml_tree.nwk` is an unrooted ML tree (arbitrarily rooted by the inference software).\n"
        f"2. Root the tree using `{outgroup}` as the outgroup (place root on the branch leading to `{outgroup}`).\n"
        f"3. Exclude `{outgroup}` and any strain with `qc_flag != 'PASS'` (e.g., recombinants) from the temporal regression.\n"
        f"4. Compute each passing ingroup tip's root-to-tip branch length distance from the new root (using the MRCA of all passing ingroup strains OR the outgroup-rooted tree root — note: slope of `distance ~ collection_year` is identical either way!).\n"
        f"5. Fit an OLS linear regression `root_to_tip_distance ~ collection_year` and report the evolutionary rate (slope, in substitutions/site/year).\n"
    )

    # Exact reference computation by reading back the saved tree & rerooting on outgroup!
    t_eval = Phylo.read(str(out_dir / "trees" / "viral_ml_tree.nwk"), "newick")
    t_eval.root_with_outgroup(outgroup)
    xs, ys = [], []
    for r in meta_rows:
        if r["qc_flag"] == "PASS":
            d = float(t_eval.distance(t_eval.root, r["strain_id"]))
            xs.append(r["collection_year"])
            ys.append(d)
    slope = float(stats.linregress(xs, ys).slope)
    r2 = float(stats.linregress(xs, ys).rvalue ** 2)

    if seed % 2 == 0:
        q = (
            "Inspect the viral phylogenetics capsule (`trees/`, `metadata/`, and `README_phylo.txt`). "
            "Properly root the phylogenetic tree, exclude non-passing strains as specified, and estimate the molecular clock evolutionary rate "
            "(OLS regression slope of root-to-tip divergence against `collection_year`, in substitutions/site/year). "
            "Report the slope rounded to 6 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(slope, 0.03, 0.00008), "exact_value": round(slope, 7), "eval_mode": "range_verifier"}
    else:
        q = (
            "Inspect the viral phylogenetics capsule (`trees/`, `metadata/`, and `README_phylo.txt`). "
            "Root the tree appropriately, filter to eligible ingroup strains, and run the root-to-tip temporal regression against `collection_year`. "
            "What is the coefficient of determination (`R^2`) of this root-to-tip linear regression? Round to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(r2, 0.02, 0.008), "exact_value": round(r2, 5), "eval_mode": "range_verifier"}


# ==============================================================================
# H4. Multi-File Survival Analysis w/ Confounder & Proportional Hazards Capsule
# ==============================================================================
def gen_capsule_survival_confounded(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "clinical").mkdir(parents=True, exist_ok=True)
    (out_dir / "omics").mkdir(parents=True, exist_ok=True)

    # Multi-table survival capsule:
    # - clinical/patient_followup.csv (has diagnosis_date & last_followup_date instead of precomputed time_days in d>=2!)
    # - omics/gene_signature.tsv (gene expression matrix; patient risk score = mean z-score of a 5-gene signature!)
    # - README_survival.txt specifies the 5-gene signature & multivariable Cox PH model `Surv(time, event) ~ high_risk + age + stage`!
    n = {1: 160, 2: 220, 3: 280}[difficulty]
    pids = [f"SURV_{i:04d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG_G{k}" for k in range(1, 6)]
    other_genes = [f"BG_G{k:02d}" for k in range(1, 26)]
    all_genes = sig_genes + other_genes

    age = rng.normal(62, 10, size=n).clip(30, 88)
    stage = rng.choice([1, 2, 3, 4], size=n, p=[0.2, 0.3, 0.3, 0.2])
    latent_risk = rng.normal(0, 1, size=n)

    expr = np.zeros((n, len(all_genes)))
    for j, g in enumerate(all_genes):
        if g in sig_genes:
            expr[:, j] = rng.uniform(5, 12) + rng.uniform(1.0, 2.2) * latent_risk + rng.normal(0, 0.8, size=n)
        else:
            expr[:, j] = rng.uniform(4, 13) + rng.normal(0, 1.5, size=n)
    edf = pd.DataFrame(np.round(expr, 3), columns=all_genes)
    edf.insert(0, "patient_id", pids)
    edf.to_csv(out_dir / "omics" / "gene_signature.tsv", sep="\t", index=False)

    # Compute signature score = row mean of column z-scores of sig_genes
    z_sig = (edf[sig_genes] - edf[sig_genes].mean(axis=0)) / edf[sig_genes].std(axis=0, ddof=1)
    sig_score = z_sig.mean(axis=1).values
    high_risk = (sig_score > np.median(sig_score)).astype(int)

    # Simulate survival times under Cox PH
    lin_pred = 0.85 * high_risk + 0.03 * (age - 60) + 0.45 * (stage - 2)
    base_scale = 500.0
    u = rng.uniform(0.01, 0.99, size=n)
    t_event = (-np.log(u) * base_scale) / np.exp(lin_pred)
    t_cens = rng.uniform(120, 1200, size=n)
    obs_days = np.maximum(5, np.round(np.minimum(t_event, t_cens)).astype(int))
    event = (t_event <= t_cens).astype(int)

    # Store as calendar dates (YYYY-MM-DD) so agent computes survival days!
    base_dates = pd.to_datetime("2018-01-01") + pd.to_timedelta(rng.integers(0, 500, size=n), unit="D")
    end_dates = base_dates + pd.to_timedelta(obs_days, unit="D")
    status_str = np.where(event == 1, "DECEASED", "ALIVE_CENSORED")
    # Mark 4 patients with lost-to-followup / negative or zero days or excluded histology
    histology = np.array(["Adenocarcinoma"] * n, dtype=object)
    if difficulty >= 2:
        histology[:6] = "Neuroendocrine_EXCLUDE"

    cdf = pd.DataFrame({
        "patient_id": pids,
        "diagnosis_date": base_dates.strftime("%Y-%m-%d"),
        "last_followup_date": end_dates.strftime("%Y-%m-%d"),
        "vital_status": status_str,
        "age": np.round(age, 1),
        "stage": stage,
        "histology": histology,
    })
    cdf.to_csv(out_dir / "clinical" / "patient_followup.csv", index=False)

    (out_dir / "README_survival.txt").write_text(
        f"Survival Biomarker Cohort Protocol\n"
        f"==================================\n"
        f"1. Cohort Eligibility: Restrict analysis strictly to `histology == 'Adenocarcinoma'`.\n"
        f"2. Survival Endpoint: `os_days = (last_followup_date - diagnosis_date).days`; event = 1 if `vital_status == 'DECEASED'` else 0.\n"
        f"3. 5-Gene Signature Score: Using ONLY the eligible cohort patients, z-score each of the 5 genes "
        f"`{', '.join(sig_genes)}` across eligible patients (`ddof=1`), then take each patient's mean across those 5 z-scores.\n"
        f"4. Risk Stratification: Define `high_risk = 1` if `signature_score > median(signature_score)` among eligible patients, else `0`.\n"
        f"5. Statistical Model: Fit a multivariable Cox proportional hazards model `Surv(os_days, event) ~ high_risk + age + stage` "
        f"(unpenalized, Breslow/Efron ties).\n"
    )

    # Exact reference computation
    from lifelines import CoxPHFitter
    m = cdf[cdf["histology"] == "Adenocarcinoma"].merge(edf, on="patient_id")
    m["os_days"] = (pd.to_datetime(m["last_followup_date"]) - pd.to_datetime(m["diagnosis_date"])).dt.days
    m["event"] = (m["vital_status"] == "DECEASED").astype(int)
    zs = (m[sig_genes] - m[sig_genes].mean(axis=0)) / m[sig_genes].std(axis=0, ddof=1)
    sc = zs.mean(axis=1)
    m["high_risk"] = (sc > sc.median()).astype(int)
    cph = CoxPHFitter()
    cph.fit(m[["os_days", "event", "high_risk", "age", "stage"]], duration_col="os_days", event_col="event")
    hr = float(np.exp(cph.params_["high_risk"]))

    q = (
        "Inspect the multi-omics clinical survival capsule (`clinical/`, `omics/`, and `README_survival.txt`). "
        "Construct the eligible cohort, compute the 5-gene signature risk stratification, and fit the multivariable Cox proportional hazards model "
        "specified in the protocol. What is the adjusted Hazard Ratio (`exp(beta)`) for `high_risk` vs low-risk patients? "
        "Report rounded to 3 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(hr, 0.03, 0.03), "exact_value": round(hr, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# H5. Multi-File Sequencing Read & Primer-Trimmed Variant Calling Capsule
# ==============================================================================
def gen_capsule_amplicon_fastq(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "reads").mkdir(parents=True, exist_ok=True)
    (out_dir / "ref").mkdir(parents=True, exist_ok=True)

    # Real gzipped FASTQ amplicon sequencing capsule!
    # Reference amplicon (120 bp) with a 15-bp 5' adapter/barcode prefix on reads, low-Q reads, and a true hotspot somatic mutation!
    bases = ["A", "C", "G", "T"]
    ref_seq = "".join(rng.choice(bases, size=100))
    primer_5p = "ACGTACGTACGT"  # 12 bp 5' primer
    mut_pos_1based = int(rng.integers(25, 78))  # 1-based position in ref_seq
    ref_b = ref_seq[mut_pos_1based - 1]
    alt_b = str(rng.choice([b for b in bases if b != ref_b]))
    true_vaf = float(rng.uniform(0.14, 0.42))

    (out_dir / "ref" / "amplicon_ref.fasta").write_text(f">TARGET_AMPLICON\n{ref_seq}\n")

    n_reads = {1: 400, 2: 700, 3: 1000}[difficulty]
    fq_lines = []
    # Exact ground truth counts for reads passing:
    # 1. Starts with exact 5' primer `primer_5p`
    # 2. Mean Phred Q score (over trimmed 100bp amplicon) >= 28.0
    # 3. Base Phred Q at mut_pos_1based >= 30
    alt_cnt, total_pass = 0, 0
    for r in range(1, n_reads + 1):
        has_primer = rng.random() < 0.88
        prefix = primer_5p if has_primer else "".join(rng.choice(bases, size=12))
        seq_list = list(ref_seq)
        is_mut = rng.random() < true_vaf
        if is_mut:
            seq_list[mut_pos_1based - 1] = alt_b
        # Inject low-quality reads & sequencing errors
        low_q_read = rng.random() < 0.18
        if low_q_read:
            quals = rng.integers(14, 27, size=100)
            # Low-Q reads have biased false-positive mutation rate!
            if rng.random() < 0.50:
                seq_list[mut_pos_1based - 1] = alt_b
        else:
            quals = rng.integers(30, 41, size=100)
            # Some individual base drops below Q30 at mut_pos
            if rng.random() < 0.12:
                quals[mut_pos_1based - 1] = int(rng.integers(15, 28))
        p_quals = rng.integers(32, 40, size=12)
        full_seq = prefix + "".join(seq_list)
        full_qual = "".join(chr(int(q) + 33) for q in np.concatenate([p_quals, quals]))
        fq_lines.extend([f"@READ_{r:05d}", full_seq, "+", full_qual])

        if has_primer and float(np.mean(quals)) >= 28.0 and int(quals[mut_pos_1based - 1]) >= 30:
            total_pass += 1
            if seq_list[mut_pos_1based - 1] == alt_b:
                alt_cnt += 1

    with gzip.open(out_dir / "reads" / "patient_amplicon.fastq.gz", "wt") as gz:
        gz.write("\n".join(fq_lines) + "\n")

    (out_dir / "README_amplicon.txt").write_text(
        f"Targeted Amplicon Hotspot VAF Protocol\n"
        f"======================================\n"
        f"- Reads are in `reads/patient_amplicon.fastq.gz` (Phred+33 ASCII encoding); reference is `ref/amplicon_ref.fasta`.\n"
        f"- Valid on-target reads MUST begin with the exact 12-bp 5' library primer `{primer_5p}` (discard reads without an exact prefix match).\n"
        f"- Trim the 12-bp 5' primer so the remaining 100-bp sequence aligns 1-to-1 with `TARGET_AMPLICON` (1-based positions 1..100).\n"
        f"- Read-level QC: Keep only trimmed reads whose mean Phred quality score across the 100-bp trimmed sequence is `>= 28.0`.\n"
        f"- Site-level QC: At hotspot position {mut_pos_1based} (1-based on `TARGET_AMPLICON`, REF=`{ref_b}`, ALT=`{alt_b}`), "
        f"keep only reads with base Phred quality `>= 30` at that position.\n"
        f"- Compute the Variant Allele Frequency `VAF = count(ALT) / total_passing_reads_at_hotspot` (as a fraction in [0, 1]).\n"
    )

    exact_vaf = alt_cnt / max(1, total_pass)
    q = (
        "Inspect the targeted amplicon sequencing capsule (`reads/`, `ref/`, and `README_amplicon.txt`). "
        "Perform primer demultiplexing/trimming, read-level and base-level Phred quality filtering as documented, "
        "and compute the hotspot Variant Allele Frequency (VAF, as a decimal between 0 and 1) rounded to 4 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(exact_vaf, 0.015, 0.004), "exact_value": round(exact_vaf, 5), "eval_mode": "range_verifier"}


# ==============================================================================
# H6. Multi-Omics Integration (Copy Number -> mRNA -> Protein Concordance Capsule)
# ==============================================================================
def gen_capsule_multiomics_integration(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    # 3 omics layers (CNV log2R, RNA-seq TPM, Proteomics log2 intensity) with mismatched gene IDs (ENSG vs Symbol via gene_map.tsv)
    # and slightly different sample sets (must take intersection of samples across all 3 layers!).
    n_genes = {1: 45, 2: 75, 3: 110}[difficulty]
    n_s_all = {1: 20, 2: 28, 3: 36}[difficulty]
    ensgs = [f"ENSG{50000 + i}" for i in range(n_genes)]
    syms = [f"GENE_{i:03d}" for i in range(n_genes)]
    pd.DataFrame({"ensembl_id": ensgs, "gene_symbol": syms, "biotype": ["protein_coding"] * n_genes}).to_csv(
        out_dir / "tables" / "gene_id_map.tsv", sep="\t", index=False
    )

    all_s = [f"TUM{i:03d}" for i in range(1, n_s_all + 1)]
    # Different subsets in each omics table (overlap ~80% of samples)
    s_cnv = all_s[:-2]
    s_rna = all_s[2:]
    s_prot = all_s[1:-1]
    common_s = sorted(set(s_cnv) & set(s_rna) & set(s_prot))

    # Generate correlated CNV -> RNA -> Protein for 'cis-driven' genes, uncorrelated for others
    cis_genes = set(rng.choice(range(n_genes), size=10, replace=False))
    cnv_full = rng.normal(0.0, 0.65, size=(n_genes, n_s_all))
    rna_full = np.zeros((n_genes, n_s_all))
    prot_full = np.zeros((n_genes, n_s_all))
    for g in range(n_genes):
        if g in cis_genes:
            rna_log = 5.0 + 1.3 * cnv_full[g] + rng.normal(0, 0.35, size=n_s_all)
            prot_log = 22.0 + 0.9 * (rna_log - 5.0) + rng.normal(0, 0.35, size=n_s_all)
        else:
            rna_log = 5.0 + rng.normal(0, 0.9, size=n_s_all)
            prot_log = 22.0 + 0.15 * (rna_log - 5.0) + rng.normal(0, 0.9, size=n_s_all)
        rna_full[g] = np.maximum(0.1, 2.0 ** rna_log - 1.0)  # raw TPM!
        prot_full[g] = prot_log

    s_idx = {s: i for i, s in enumerate(all_s)}
    # CNV uses gene_symbol, RNA uses ensembl_id (raw TPM!), Proteomics uses gene_symbol (log2 intensity, with 10% NaN!)
    df_cnv = pd.DataFrame(np.round(cnv_full[:, [s_idx[s] for s in s_cnv]], 4), columns=s_cnv)
    df_cnv.insert(0, "gene_symbol", syms)
    df_rna = pd.DataFrame(np.round(rna_full[:, [s_idx[s] for s in s_rna]], 3), columns=s_rna)
    df_rna.insert(0, "ensembl_id", ensgs)

    p_mat = prot_full[:, [s_idx[s] for s in s_prot]].copy()
    p_mat[rng.random(p_mat.shape) < 0.08] = np.nan
    df_prot = pd.DataFrame(np.round(p_mat, 4), columns=s_prot)
    df_prot.insert(0, "gene_symbol", syms)

    df_cnv.to_csv(out_dir / "tables" / "cnv_log2r.csv", index=False)
    df_rna.to_csv(out_dir / "tables" / "rna_tpm.tsv", sep="\t", index=False)
    df_prot.to_csv(out_dir / "tables" / "proteomics_log2.tsv", sep="\t", index=False)

    (out_dir / "README_multiomics.md").write_text(
        "# Multi-Omics Cis-Regulation Integration Notes\n\n"
        "- Three molecular layers are provided in `tables/`: `cnv_log2r.csv` (gene_symbol), `rna_tpm.tsv` (ensembl_id, raw TPM), and `proteomics_log2.tsv` (gene_symbol, log2 intensity with NaNs).\n"
        "- Use `tables/gene_id_map.tsv` to align `ensembl_id` to `gene_symbol`.\n"
        "- Restrict all correlations to the exact set of samples present in ALL THREE omics tables.\n"
        "- Transform RNA TPM values via `log2(TPM + 1)` before correlation.\n"
        "- For each gene, compute:\n"
        "  1. `r_cnv_rna`: Spearman rank correlation between `cnv_log2r` and `log2(TPM + 1)` across common samples.\n"
        "  2. `r_rna_prot`: Spearman rank correlation between `log2(TPM + 1)` and `proteomics_log2` across common samples with non-missing proteomics (skip genes with `< 10` non-missing proteomics samples).\n"
        "- A gene is defined as **cis-concordant** if `r_cnv_rna >= 0.50` AND `r_rna_prot >= 0.50` (both positive).\n"
    )

    # Exact reference computation
    ensg_to_sym = dict(zip(ensgs, syms))
    df_rna_m = df_rna.copy()
    df_rna_m["gene_symbol"] = df_rna_m["ensembl_id"].map(ensg_to_sym)
    df_cnv_i = df_cnv.set_index("gene_symbol")[common_s]
    df_rna_i = np.log2(df_rna_m.set_index("gene_symbol")[common_s] + 1.0)
    df_prot_i = df_prot.set_index("gene_symbol")[common_s]

    n_concordant = 0
    r_prods = []
    for sym in syms:
        c_v = df_cnv_i.loc[sym].values.astype(float)
        r_v = df_rna_i.loc[sym].values.astype(float)
        p_v = df_prot_i.loc[sym].values.astype(float)
        ok_p = ~np.isnan(p_v)
        if ok_p.sum() < 10:
            continue
        r1 = float(stats.spearmanr(c_v, r_v).statistic)
        r2 = float(stats.spearmanr(r_v[ok_p], p_v[ok_p]).statistic)
        r_prods.append((sym, r1, r2))
        if r1 >= 0.50 and r2 >= 0.50:
            n_concordant += 1

    if seed % 2 == 0:
        q = (
            "Explore the multi-omics integration capsule (`tables/` and `README_multiomics.md`). "
            "Align gene identifiers and common samples across CNV, RNA-seq, and proteomics following the study documentation. "
            "How many genes meet the study's definition of being **cis-concordant** across all three layers? "
            "Submit only the integer count."
        )
        return {"question": q, "ideal": str(n_concordant), "exact_value": n_concordant, "eval_mode": "str_verifier"}
    else:
        med_r = float(np.median([x[2] for x in r_prods]))
        q = (
            "Explore the multi-omics integration capsule (`tables/` and `README_multiomics.md`). "
            "Align genes and common samples across all three layers, transform RNA expression as documented, and compute the gene-wise RNA-to-protein Spearman correlation `r_rna_prot` "
            "for all eligible genes (`>= 10` non-missing proteomics samples among common samples). "
            "What is the median `r_rna_prot` across all eligible genes? Round to 4 decimal places."
        )
        return {"question": q, "ideal": _range_ideal(med_r, 0.02, 0.01), "exact_value": round(med_r, 5), "eval_mode": "range_verifier"}


HARD_CAPSULE_GENERATORS = {
    "capsule_somatic_vcf_bed": gen_capsule_somatic_vcf_bed,
    "capsule_batch_rnaseq": gen_capsule_batch_rnaseq,
    "capsule_phylo_clock": gen_capsule_phylo_clock,
    "capsule_survival_confounded": gen_capsule_survival_confounded,
    "capsule_amplicon_fastq": gen_capsule_amplicon_fastq,
    "capsule_multiomics_integration": gen_capsule_multiomics_integration,
}
