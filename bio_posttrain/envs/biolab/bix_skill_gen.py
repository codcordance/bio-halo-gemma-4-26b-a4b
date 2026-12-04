"""
Programmatic, 100% contamination-free bioinformatics RL task generator (BixSkill-RL).
Targets Gemma 4 26B-A4B's weakest BixBench domains:
  1. vcf_cohort_variants    (Genomic Variant Analysis — 12.5% baseline)
  2. genomic_intervals_gff  (Genomics / BED / GFF3 — 17.6% baseline)
  3. phylo_tree_stats       (Phylogenetics / Newick — 19.1% baseline)
  4. fastq_wgs_qc           (WGS / FASTQ / Read QC — 20.8% baseline)
  5. rnaseq_de_enrichment   (RNA-seq / DE / Pathway — 23–35% baseline)
  6. clinical_survival_reg  (Clinical / Survival / Regression)

Every task generates realistic multi-file biological data in a fresh directory and
computes an exact deterministic ground-truth answer + tolerance band.
Difficulty knob (1=easy, 2=medium, 3=hard) lets us tune directly into the ~4/8 GRPO band!
"""

import json
import math
import random
from pathlib import Path


def _bh_adjust(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * n
    prev = 1.0
    for rank_idx in range(n - 1, -1, -1):
        orig_i, p = indexed[rank_idx]
        rank = rank_idx + 1
        val = min(prev, p * n / rank)
        adj[orig_i] = min(1.0, val)
        prev = val
    return adj


def _fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher's exact test p-value (pure Python, exact)."""
    n = a + b + c + d
    r1 = a + b
    c1 = a + c
    r2 = c + d

    def hypergeom(x: int) -> float:
        return (
            math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1)
        )

    p_obs = hypergeom(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    return min(1.0, sum(hypergeom(x) for x in range(lo, hi + 1) if hypergeom(x) <= p_obs + 1e-12))


def _welch_t_pval(x: list[float], y: list[float]) -> float:
    """Two-sided Welch's t-test p-value using scipy if available else normal approx."""
    from scipy import stats
    res = stats.ttest_ind(x, y, equal_var=False)
    return float(res.pvalue)


# ---------------------------------------------------------------------------
# Family 1: VCF Cohort Variant Analysis (Genomic Variant Analysis)
# ---------------------------------------------------------------------------
def gen_vcf_cohort_variants(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_samples = 16 if difficulty == 1 else (24 if difficulty == 2 else 36)
    n_vars = 80 if difficulty == 1 else (180 if difficulty == 2 else 320)
    chroms = ["chr1", "chr2", "chr7", "chr17"]

    # Sample metadata (with deliberate whitespace/case/duplicate edge cases at diff >= 2)
    samples = []
    half = n_samples // 2
    for i in range(n_samples):
        sid = f"S{i+1:03d}"
        grp = "case" if i < half else "control"
        qc = "PASS"
        if difficulty >= 2 and i in (half - 1, n_samples - 1):
            qc = "FAIL"  # must exclude QC-failed samples!
        samples.append({"sample_id": sid, "group": grp, "qc_status": qc, "batch": f"B{(i % 3) + 1}"})

    meta_lines = ["sample_id\tgroup\tqc_status\tbatch"]
    for s in samples:
        meta_lines.append(f"{s['sample_id']}\t{s['group']}\t{s['qc_status']}\t{s['batch']}")
    if difficulty >= 3:
        # Duplicate metadata line for one valid sample (must deduplicate!)
        meta_lines.append(f"{samples[0]['sample_id']}\t{samples[0]['group']}\t{samples[0]['qc_status']}\t{samples[0]['batch']}")
    (out_dir / "sample_metadata.tsv").write_text("\n".join(meta_lines) + "\n")

    # Target capture BED regions (used at difficulty >= 2)
    bed_regions = []
    for ch in chroms:
        for k in range(3):
            start = 10000 + k * 40000 + rng.randint(0, 5000)
            end = start + 18000
            bed_regions.append((ch, start, end, f"PANEL_{ch}_{k+1}"))
    bed_lines = [f"{ch}\t{st}\t{en}\t{nm}" for ch, st, en, nm in bed_regions]
    (out_dir / "target_panel.bed").write_text("\n".join(bed_lines) + "\n")

    def in_bed_1based(ch: str, pos_1based: int) -> bool:
        # BED is 0-based half-open [start, end), VCF POS is 1-based -> 0-based pos = pos_1based - 1
        p0 = pos_1based - 1
        return any(bc == ch and st <= p0 < en for bc, st, en, _ in bed_regions)

    bases = ["A", "C", "G", "T"]
    transitions = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}

    vcf_lines = [
        "##fileformat=VCFv4.2",
        '##FILTER=<ID=PASS,Description="All filters passed">',
        '##FILTER=<ID=LowQual,Description="Low quality">',
        '##INFO=<ID=DP,Number=1,Type=Integer,Description="Total Depth">',
        '##INFO=<ID=CSQ,Number=1,Type=String,Description="Consequence">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Sample Depth">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(s["sample_id"] for s in samples),
    ]

    valid_case_idx = [i for i, s in enumerate(samples) if s["group"] == "case" and s["qc_status"] == "PASS"]
    valid_ctrl_idx = [i for i, s in enumerate(samples) if s["group"] == "control" and s["qc_status"] == "PASS"]
    valid_all_idx = valid_case_idx + valid_ctrl_idx

    min_qual = 30.0
    min_dp = 15 if difficulty == 1 else 20
    consequences = ["missense_variant", "synonymous_variant", "stop_gained", "intron_variant"]

    ti_count = 0
    tv_count = 0
    passed_missense_pvals = []
    passed_ids = []

    for v in range(n_vars):
        ch = rng.choice(chroms)
        # Put ~60% inside BED regions, ~40% outside
        if rng.random() < 0.62:
            _, st, en, _ = rng.choice([b for b in bed_regions if b[0] == ch])
            pos = rng.randint(st + 1, en)  # 1-based inside [st, en)
        else:
            pos = rng.randint(1, 9500)
        is_indel = rng.random() < (0.18 if difficulty >= 2 else 0.10)
        ref = rng.choice(bases)
        if is_indel:
            alt = ref + rng.choice(bases) if rng.random() < 0.5 else rng.choice(bases)
            if alt == ref:
                ref = ref + rng.choice(bases)
        else:
            alt = rng.choice([b for b in bases if b != ref])

        qual = round(rng.uniform(15.0, 95.0), 1)
        filt = "PASS" if rng.random() < 0.78 else "LowQual"
        csq = rng.choice(consequences)

        # Generate sample genotypes
        enriched_case = (difficulty == 3 and v < 8)
        gts = []
        dps = []
        for idx in range(n_samples):
            if rng.random() < (0.08 if difficulty >= 2 else 0.02):
                gts.append("./.")
                dps.append(0)
                continue
            p_alt = 0.72 if (enriched_case and idx in valid_case_idx) else (0.10 if enriched_case else rng.uniform(0.05, 0.35))
            a1 = 1 if rng.random() < p_alt else 0
            a2 = 1 if rng.random() < p_alt else 0
            sep = "|" if (difficulty >= 2 and rng.random() < 0.25) else "/"
            gts.append(f"{a1}{sep}{a2}")
            dps.append(rng.randint(8, 55))

        tot_dp = sum(dps)
        vid = f"var_{v+1:04d}"
        fmt_fields = [f"{g}:{d}" for g, d in zip(gts, dps)]
        vcf_lines.append(
            f"{ch}\t{pos}\t{vid}\t{ref}\t{alt}\t{qual}\t{filt}\tDP={tot_dp};CSQ={csq}\tGT:DP\t" + "\t".join(fmt_fields)
        )

        # Exact ground-truth filtering
        if filt != "PASS" or qual < min_qual:
            continue
        if difficulty >= 2 and not in_bed_1based(ch, pos):
            continue

        # Check mean sample DP across QC-PASS non-missing samples
        valid_dps = [dps[i] for i in valid_all_idx if gts[i] != "./."]
        if not valid_dps:
            continue
        mean_dp = sum(valid_dps) / len(valid_dps)
        if mean_dp < min_dp:
            continue

        # Check non-missing call rate >= 0.85 across QC-PASS samples
        call_rate = len(valid_dps) / len(valid_all_idx)
        if difficulty >= 2 and call_rate < 0.85:
            continue

        # Check polymorphic (at least 1 alt allele in QC-PASS samples)
        alt_alleles_case = sum(gts[i].count("1") for i in valid_case_idx if gts[i] != "./.")
        ref_alleles_case = sum(gts[i].count("0") for i in valid_case_idx if gts[i] != "./.")
        alt_alleles_ctrl = sum(gts[i].count("1") for i in valid_ctrl_idx if gts[i] != "./.")
        ref_alleles_ctrl = sum(gts[i].count("0") for i in valid_ctrl_idx if gts[i] != "./.")
        if alt_alleles_case + alt_alleles_ctrl == 0:
            continue

        # Difficulty 1 & 2: Ti/Tv ratio of filtered biallelic SNPs
        if len(ref) == 1 and len(alt) == 1:
            if (ref, alt) in transitions:
                ti_count += 1
            else:
                tv_count += 1

        # Difficulty 3: Fisher exact allele test on coding (missense_variant or stop_gained) variants + BH FDR
        if csq in ("missense_variant", "stop_gained"):
            pval = _fisher_exact_2x2(alt_alleles_case, ref_alleles_case, alt_alleles_ctrl, ref_alleles_ctrl)
            passed_missense_pvals.append(pval)
            passed_ids.append(vid)

    (out_dir / "cohort.vcf").write_text("\n".join(vcf_lines) + "\n")

    if difficulty == 1:
        titv = ti_count / max(1, tv_count)
        q = (
            f"Analyze `cohort.vcf` and `sample_metadata.tsv`. Exclude samples with `qc_status != PASS`. "
            f"Keep only biallelic SNPs (len(REF)==1 and len(ALT)==1) with FILTER=='PASS', QUAL >= {min_qual}, "
            f"mean sample DP >= {min_dp} across QC-PASS non-missing samples, and at least one ALT allele among QC-PASS samples. "
            f"What is the Transition/Transversion (Ti/Tv) ratio of these filtered SNPs? Report to 4 decimal places."
        )
        return {
            "family": "vcf_cohort_variants",
            "difficulty": difficulty,
            "seed": seed,
            "question": q,
            "ideal": f"({titv - 0.005:.4f},{titv + 0.005:.4f})",
            "exact_value": round(titv, 6),
            "eval_mode": "range_verifier",
        }
    elif difficulty == 2:
        titv = ti_count / max(1, tv_count)
        q = (
            f"Analyze `cohort.vcf`, `sample_metadata.tsv`, and `target_panel.bed` (0-based half-open intervals). "
            f"First restrict to samples with `qc_status == PASS`. Filter variants to keep only biallelic SNPs "
            f"(len(REF)==1 and len(ALT)==1) that: (1) have FILTER=='PASS' and QUAL >= {min_qual}, "
            f"(2) fall inside `target_panel.bed` (accounting for 1-based VCF POS vs 0-based half-open BED), "
            f"(3) have call rate >= 0.85 across QC-PASS samples (treating `./.` as missing; genotypes may be phased `|` or unphased `/`), "
            f"(4) have mean sample DP >= {min_dp} among non-missing QC-PASS samples, and "
            f"(5) carry at least one ALT allele in QC-PASS samples. "
            f"What is the Ti/Tv ratio of the surviving SNPs? Report to 4 decimal places."
        )
        return {
            "family": "vcf_cohort_variants",
            "difficulty": difficulty,
            "seed": seed,
            "question": q,
            "ideal": f"({titv - 0.005:.4f},{titv + 0.005:.4f})",
            "exact_value": round(titv, 6),
            "eval_mode": "range_verifier",
        }
    else:
        adj = _bh_adjust(passed_missense_pvals)
        n_sig = sum(1 for qv in adj if qv < 0.05)
        q = (
            f"Analyze `cohort.vcf`, `sample_metadata.tsv` (beware of possible duplicate rows — deduplicate by sample_id), "
            f"and `target_panel.bed` (0-based half-open). Keep only QC-PASS samples. "
            f"Filter variants to keep those with: FILTER=='PASS', QUAL >= {min_qual}, inside `target_panel.bed`, "
            f"call rate >= 0.85 across QC-PASS samples, mean sample DP >= {min_dp} among non-missing QC-PASS samples, "
            f"at least one ALT allele in QC-PASS samples, and INFO `CSQ` in {{`missense_variant`, `stop_gained`}}. "
            f"For each surviving variant, run a two-sided Fisher's exact test comparing ALT vs REF allele counts between "
            f"`case` and `control` QC-PASS samples (handling both `/` and `|` genotypes), then apply Benjamini-Hochberg FDR "
            f"correction across all tested variants. How many variants have FDR < 0.05? Report an integer."
        )
        return {
            "family": "vcf_cohort_variants",
            "difficulty": difficulty,
            "seed": seed,
            "question": q,
            "ideal": str(n_sig),
            "exact_value": n_sig,
            "eval_mode": "str_verifier",
        }


# ---------------------------------------------------------------------------
# Family 2: Phylogenetics / Newick Trees (Phylogenetics — 19.1% baseline)
# ---------------------------------------------------------------------------
def _make_random_newick(rng: random.Random, taxa: list[str], internal_scale: float, tip_scale: float):
    """Build a rooted binary Newick tree and return (newick_str, internal_len, tip_len, all_lengths)."""
    nodes = []
    tip_sum = 0.0
    for t in taxa:
        bl = round(rng.uniform(0.02, 0.35) * tip_scale, 5)
        tip_sum += bl
        nodes.append((f"{t}:{bl:.5f}", bl))
    rng.shuffle(nodes)
    int_sum = 0.0
    while len(nodes) > 1:
        a_str, _ = nodes.pop(0)
        b_str, _ = nodes.pop(0)
        if len(nodes) == 0:
            # Root node has no parent branch
            nodes.append((f"({a_str},{b_str});", 0.0))
        else:
            bl = round(rng.uniform(0.02, 0.30) * internal_scale, 5)
            boot = rng.randint(50, 100)
            int_sum += bl
            nodes.append((f"({a_str},{b_str}){boot}:{bl:.5f}", bl))
    return nodes[0][0], int_sum, tip_sum


def gen_phylo_tree_stats(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_trees = 18 if difficulty == 1 else (36 if difficulty == 2 else 50)
    taxa_pool = [f"Sp_{i+1:02d}" for i in range(12)]
    meta_rows = ["gene_id\tclade\talignment_len\tmissing_frac"]
    clades = ["Animals", "Fungi"] if difficulty <= 2 else ["Animals", "Fungi", "Plants"]

    treeness_by_clade = {c: [] for c in clades}
    trees_dir = out_dir / "gene_trees"
    trees_dir.mkdir(exist_ok=True)

    for i in range(n_trees):
        gid = f"OG{i+1:04d}"
        clade = clades[i % len(clades)]
        aln_len = rng.randint(150, 1200)
        miss = round(rng.uniform(0.0, 0.38), 3)
        n_taxa = rng.randint(6, 10)
        taxa = rng.sample(taxa_pool, n_taxa)

        # Give Animals higher internal scale than Fungi so delta is clearly non-zero
        iscale = 1.6 if clade == "Animals" else (0.9 if clade == "Fungi" else 1.2)
        nwk, int_len, tip_len = _make_random_newick(rng, taxa, internal_scale=iscale, tip_scale=1.0)
        treeness = int_len / (int_len + tip_len)

        (trees_dir / f"{gid}.treefile").write_text(nwk + "\n")
        meta_rows.append(f"{gid}\t{clade}\t{aln_len}\t{miss}")

        # Filtering rules depend on difficulty
        if difficulty == 1:
            treeness_by_clade[clade].append(treeness)
        elif difficulty == 2:
            if aln_len >= 300 and miss <= 0.25:
                treeness_by_clade[clade].append(treeness)
        else:
            # Difficulty 3: filter by aln_len >= 300, miss <= 0.25, AND n_taxa >= 8
            if aln_len >= 300 and miss <= 0.25 and n_taxa >= 8:
                treeness_by_clade[clade].append(treeness)

    (out_dir / "ortholog_metadata.tsv").write_text("\n".join(meta_rows) + "\n")

    mean_a = sum(treeness_by_clade["Animals"]) / max(1, len(treeness_by_clade["Animals"]))
    mean_f = sum(treeness_by_clade["Fungi"]) / max(1, len(treeness_by_clade["Fungi"]))
    diff = mean_a - mean_f

    if difficulty == 1:
        q = (
            "The directory `gene_trees/` contains rooted Newick `.treefile` gene trees and `ortholog_metadata.tsv` "
            "maps each `gene_id` to its `clade`. Define tree `treeness` as (sum of internal branch lengths) / "
            "(sum of all branch lengths, internal + terminal; excluding any zero root branch). "
            "Compute the difference in mean treeness between `Animals` and `Fungi` (mean_Animals - mean_Fungi). "
            "Report to 4 decimal places."
        )
    elif difficulty == 2:
        q = (
            "The directory `gene_trees/` contains rooted Newick `.treefile` gene trees and `ortholog_metadata.tsv` "
            "lists `gene_id`, `clade`, `alignment_len`, and `missing_frac`. Keep only orthologs with "
            "`alignment_len >= 300` and `missing_frac <= 0.25`. Define `treeness` as (sum of internal branch lengths) / "
            "(sum of all branch lengths). Compute (mean_treeness_Animals - mean_treeness_Fungi) on the filtered set. "
            "Report to 4 decimal places."
        )
    else:
        # Median difference on filtered set with n_taxa >= 8
        import statistics
        med_a = statistics.median(treeness_by_clade["Animals"])
        med_f = statistics.median(treeness_by_clade["Fungi"])
        diff = med_a - med_f
        q = (
            "The directory `gene_trees/` contains rooted Newick `.treefile` gene trees and `ortholog_metadata.tsv` "
            "lists `gene_id`, `clade`, `alignment_len`, and `missing_frac`. Keep only orthologs with "
            "`alignment_len >= 300`, `missing_frac <= 0.25`, AND at least 8 leaf taxa in the tree file. "
            "Define `treeness` as (sum of internal branch lengths) / (sum of all branch lengths). "
            "Compute the difference in MEDIAN treeness between `Animals` and `Fungi` (median_Animals - median_Fungi). "
            "Report to 4 decimal places."
        )

    return {
        "family": "phylo_tree_stats",
        "difficulty": difficulty,
        "seed": seed,
        "question": q,
        "ideal": f"({diff - 0.005:.4f},{diff + 0.005:.4f})",
        "exact_value": round(diff, 6),
        "eval_mode": "range_verifier",
    }


# ---------------------------------------------------------------------------
# Family 3: RNA-seq Differential Expression + Pathway Enrichment
# ---------------------------------------------------------------------------
def gen_rnaseq_de_enrichment(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_genes = 220 if difficulty == 1 else (350 if difficulty == 2 else 500)
    n_per_grp = 6 if difficulty == 1 else 8
    genes = [f"GENE_{i+1:04d}" for i in range(n_genes)]

    # Design pathways (GMT file)
    pathways = {}
    for p in range(10):
        pname = f"PATHWAY_{p+1:02d}"
        start = p * 20
        pathways[pname] = genes[start : start + 20]
    gmt_lines = [f"{pn}\tdesc_{pn}\t" + "\t".join(gs) for pn, gs in pathways.items()]
    (out_dir / "pathways.gmt").write_text("\n".join(gmt_lines) + "\n")

    # Sample metadata
    samples = []
    for i in range(n_per_grp):
        samples.append((f"CTRL_{i+1}", "control", "PASS" if not (difficulty >= 2 and i == n_per_grp - 1) else "LOW_RIN"))
    for i in range(n_per_grp):
        samples.append((f"TRT_{i+1}", "treated", "PASS"))
    meta_lines = ["sample_id,condition,qc"] + [f"{s},{c},{q}" for s, c, q in samples]
    (out_dir / "metadata.csv").write_text("\n".join(meta_lines) + "\n")

    # Pick 1 strongly enriched pathway (PATHWAY_03) + scattered background DEGs
    target_pw_genes = set(pathways["PATHWAY_03"][:15])
    bg_degs = set(rng.sample(genes[200:], min(25, n_genes - 200)))

    # Generate log2(CPM+1) expression matrix directly (clean Welch t-test + BH FDR)
    header = ["gene_id"] + [s[0] for s in samples]
    mat_lines = ["\t".join(header)]

    ctrl_idx = [i for i, (_, c, q) in enumerate(samples) if c == "control" and q == "PASS"]
    trt_idx = [i for i, (_, c, q) in enumerate(samples) if c == "treated" and q == "PASS"]

    pvals = []
    l2fcs = []
    kept_genes = []

    for g in genes:
        base_mu = rng.uniform(2.0, 9.0)
        is_low = (difficulty >= 2 and rng.random() < 0.15)
        if is_low:
            base_mu = rng.uniform(0.1, 0.7)
        vals = []
        for idx, (_, cond, qc) in enumerate(samples):
            shift = 0.0
            if cond == "treated":
                if g in target_pw_genes:
                    shift = rng.uniform(1.5, 2.6)
                elif g in bg_degs:
                    shift = rng.choice([-1.8, 1.8])
            if qc != "PASS":
                shift = rng.uniform(-4.0, 4.0)  # noisy outlier sample!
            v = max(0.0, round(base_mu + shift + rng.gauss(0, 0.35), 4))
            vals.append(v)
        mat_lines.append("\t".join([g] + [f"{v:.4f}" for v in vals]))

        # Filter low-expression genes at diff >= 2: mean across QC-PASS samples >= 1.0
        valid_vals = [vals[i] for i in ctrl_idx + trt_idx]
        if difficulty >= 2 and (sum(valid_vals) / len(valid_vals)) < 1.0:
            continue
        c_vals = [vals[i] for i in ctrl_idx]
        t_vals = [vals[i] for i in trt_idx]
        l2fc = (sum(t_vals) / len(t_vals)) - (sum(c_vals) / len(c_vals))
        pv = _welch_t_pval(t_vals, c_vals)
        kept_genes.append(g)
        l2fcs.append(l2fc)
        pvals.append(pv)

    (out_dir / "log2_expression.tsv").write_text("\n".join(mat_lines) + "\n")
    adjs = _bh_adjust(pvals)

    degs_up = {g for g, fc, qv in zip(kept_genes, l2fcs, adjs) if qv < 0.05 and fc >= 1.0}
    degs_any = {g for g, fc, qv in zip(kept_genes, l2fcs, adjs) if qv < 0.05 and abs(fc) >= 1.0}

    if difficulty == 1:
        q = (
            "Using `log2_expression.tsv` (already log2-transformed) and `metadata.csv`, run a two-sided Welch's t-test "
            "between `treated` and `control` for each gene, then apply Benjamini-Hochberg FDR correction across all genes. "
            "How many genes are significantly differentially expressed with FDR < 0.05 and |mean_treated - mean_control| >= 1.0? "
            "Report an integer."
        )
        return {
            "family": "rnaseq_de_enrichment",
            "difficulty": difficulty,
            "seed": seed,
            "question": q,
            "ideal": str(len(degs_any)),
            "exact_value": len(degs_any),
            "eval_mode": "str_verifier",
        }
    elif difficulty == 2:
        q = (
            "Using `log2_expression.tsv` (already log2-transformed) and `metadata.csv`, first exclude any sample with `qc != PASS`. "
            "Next filter out lowly expressed genes whose mean expression across the QC-PASS samples is < 1.0. "
            "On the remaining genes, run a two-sided Welch's t-test (`treated` vs `control`) and apply Benjamini-Hochberg FDR "
            "correction across the tested (post-filter) genes. How many genes are significantly UPREGULATED "
            "(FDR < 0.05 and mean_treated - mean_control >= 1.0)? Report an integer."
        )
        return {
            "family": "rnaseq_de_enrichment",
            "difficulty": difficulty,
            "seed": seed,
            "question": q,
            "ideal": str(len(degs_up)),
            "exact_value": len(degs_up),
            "eval_mode": "str_verifier",
        }
    else:
        # Difficulty 3: Fisher exact ORA on pathways.gmt using universe = kept_genes, foreground = degs_up
        univ = set(kept_genes)
        best_pw = None
        best_p = 2.0
        for pn, gs in pathways.items():
            pw_set = set(gs) & univ
            a = len(degs_up & pw_set)
            b = len(degs_up - pw_set)
            c = len(pw_set - degs_up)
            d = len(univ - degs_up - pw_set)
            p_ora = _fisher_exact_2x2(a, b, c, d)
            if p_ora < best_p:
                best_p = p_ora
                best_pw = pn
        q = (
            "Using `log2_expression.tsv`, `metadata.csv`, and `pathways.gmt`: "
            "(1) Exclude samples with `qc != PASS`. "
            "(2) Remove genes with mean expression < 1.0 across QC-PASS samples; call the remaining gene set the universe U. "
            "(3) Run two-sided Welch's t-test (`treated` vs `control`) + Benjamini-Hochberg FDR across U, and define upregulated DEGs "
            "as genes with FDR < 0.05 and (mean_treated - mean_control) >= 1.0. "
            "(4) Run a two-sided Fisher's exact test over-representation analysis for each pathway in `pathways.gmt` "
            "(intersected with U) against the upregulated DEGs in universe U. "
            "Which pathway has the smallest Fisher p-value? Report only the exact pathway name (e.g. PATHWAY_01)."
        )
        return {
            "family": "rnaseq_de_enrichment",
            "difficulty": difficulty,
            "seed": seed,
            "question": q,
            "ideal": str(best_pw),
            "exact_value": best_pw,
            "eval_mode": "str_verifier",
        }


# ---------------------------------------------------------------------------
# Family 4: WGS / FASTQ QC & Adapter / Quality Trimming (WGS — 20.8% baseline)
# ---------------------------------------------------------------------------
def gen_fastq_wgs_qc(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = "AGATCGGAAGAG"
    n_reads = 600 if difficulty == 1 else (1200 if difficulty == 2 else 1800)
    bases = ["A", "C", "G", "T"]
    r1_lines = []
    r2_lines = []

    surviving_reads = 0
    surviving_gc_bases = 0
    surviving_total_bases = 0
    surviving_pairs = 0

    for i in range(n_reads):
        seq1_len = rng.randint(65, 110)
        seq1 = "".join(rng.choice(bases) for _ in range(seq1_len))
        if rng.random() < 0.20:
            cut = rng.randint(35, seq1_len - 15)
            seq1 = seq1[:cut] + adapter + seq1[cut + len(adapter) :]
        if rng.random() < 0.08:
            pos_n = rng.randint(0, len(seq1) - 1)
            seq1 = seq1[:pos_n] + "N" + seq1[pos_n + 1 :]
        mean_q_target = rng.choice([18, 24, 30, 35, 38])
        quals1 = [max(2, min(40, int(rng.gauss(mean_q_target, 4)))) for _ in range(len(seq1))]
        qstr1 = "".join(chr(q + 33) for q in quals1)
        r1_lines.extend([f"@READ_{i+1:05d}/1", seq1, "+", qstr1])

        # Evaluate R1 rules:
        # 1) Trim adapter (remove adapter and anything 3' of its first occurrence)
        idx1 = seq1.find(adapter)
        t_seq1 = seq1[:idx1] if idx1 != -1 else seq1
        t_q1 = quals1[: len(t_seq1)]
        # 2) Trailing low-quality trim (< Q20 from 3' end) at difficulty >= 2
        if difficulty >= 2:
            while t_q1 and t_q1[-1] < 20:
                t_q1.pop()
            t_seq1 = t_seq1[: len(t_q1)]
        pass1 = (len(t_seq1) >= 50) and ("N" not in t_seq1) and (sum(t_q1) / max(1, len(t_q1)) >= 25.0)
        if pass1:
            surviving_reads += 1
            surviving_gc_bases += t_seq1.count("G") + t_seq1.count("C")
            surviving_total_bases += len(t_seq1)

        if difficulty == 3:
            seq2_len = rng.randint(65, 110)
            seq2 = "".join(rng.choice(bases) for _ in range(seq2_len))
            if rng.random() < 0.18:
                cut = rng.randint(35, seq2_len - 15)
                seq2 = seq2[:cut] + adapter + seq2[cut + len(adapter) :]
            if rng.random() < 0.07:
                pos_n = rng.randint(0, len(seq2) - 1)
                seq2 = seq2[:pos_n] + "N" + seq2[pos_n + 1 :]
            mean_q2 = rng.choice([18, 24, 30, 35, 38])
            quals2 = [max(2, min(40, int(rng.gauss(mean_q2, 4)))) for _ in range(len(seq2))]
            qstr2 = "".join(chr(q + 33) for q in quals2)
            r2_lines.extend([f"@READ_{i+1:05d}/2", seq2, "+", qstr2])

            idx2 = seq2.find(adapter)
            t_seq2 = seq2[:idx2] if idx2 != -1 else seq2
            t_q2 = quals2[: len(t_seq2)]
            while t_q2 and t_q2[-1] < 20:
                t_q2.pop()
            t_seq2 = t_seq2[: len(t_q2)]
            pass2 = (len(t_seq2) >= 50) and ("N" not in t_seq2) and (sum(t_q2) / max(1, len(t_q2)) >= 25.0)
            if pass1 and pass2:
                surviving_pairs += 1

    (out_dir / "reads_R1.fastq").write_text("\n".join(r1_lines) + "\n")
    if difficulty == 3:
        (out_dir / "reads_R2.fastq").write_text("\n".join(r2_lines) + "\n")

    if difficulty == 1:
        q = (
            f"Inspect `reads_R1.fastq` (Phred+33 encoding). Perform exact QC filtering: "
            f"(1) If the adapter `{adapter}` appears anywhere in a read, trim it and all bases 3' of its first occurrence "
            f"(trimming quality scores to match). "
            f"(2) Keep reads with trimmed length >= 50, zero `N` bases, and mean Phred quality >= 25.0. "
            f"How many reads survive? Report an integer."
        )
        return {
            "family": "fastq_wgs_qc",
            "difficulty": difficulty,
            "seed": seed,
            "question": q,
            "ideal": str(surviving_reads),
            "exact_value": surviving_reads,
            "eval_mode": "str_verifier",
        }
    elif difficulty == 2:
        gc_pct = 100.0 * surviving_gc_bases / max(1, surviving_total_bases)
        q = (
            f"Inspect `reads_R1.fastq` (Phred+33 encoding). Apply these QC steps in order: "
            f"(1) Trim the adapter `{adapter}` and everything 3' of its first occurrence. "
            f"(2) Iteratively trim trailing 3' bases whose Phred score is < 20. "
            f"(3) Keep reads with remaining length >= 50, zero `N` bases, and mean remaining Phred quality >= 25.0. "
            f"What is the overall GC percentage (0 to 100) across all surviving trimmed bases? Report to 3 decimal places."
        )
        return {
            "family": "fastq_wgs_qc",
            "difficulty": difficulty,
            "seed": seed,
            "question": q,
            "ideal": f"({gc_pct - 0.05:.3f},{gc_pct + 0.05:.3f})",
            "exact_value": round(gc_pct, 5),
            "eval_mode": "range_verifier",
        }
    else:
        q = (
            f"Inspect paired-end `reads_R1.fastq` and `reads_R2.fastq` (Phred+33, paired in order). "
            f"Apply these QC steps independently to each mate in order: "
            f"(1) Trim the adapter `{adapter}` and everything 3' of its first occurrence. "
            f"(2) Iteratively trim trailing 3' bases with Phred quality < 20. "
            f"(3) A mate passes if its remaining length >= 50, it contains zero `N` bases, and its mean remaining Phred >= 25.0. "
            f"How many read PAIRS have BOTH R1 and R2 passing? Report an integer."
        )
        return {
            "family": "fastq_wgs_qc",
            "difficulty": difficulty,
            "seed": seed,
            "question": q,
            "ideal": str(surviving_pairs),
            "exact_value": surviving_pairs,
            "eval_mode": "str_verifier",
        }


# ---------------------------------------------------------------------------
# Family 5: Genomics / GFF3 + ChIP-seq BED Promoter Overlaps (Genomics — 17.6%)
# ---------------------------------------------------------------------------
def gen_genomic_intervals_gff(seed: int, difficulty: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    chroms = ["chr1", "chr2", "chr3"]
    n_genes = 90 if difficulty == 1 else (160 if difficulty == 2 else 240)
    n_peaks = 150 if difficulty == 1 else (300 if difficulty == 2 else 450)

    gff_lines = ["##gff-version 3"]
    genes = []
    for i in range(n_genes):
        ch = rng.choice(chroms)
        strand = rng.choice(["+", "-"])
        st = rng.randint(5000, 450000)  # 1-based inclusive in GFF3
        en = st + rng.randint(1200, 12000)
        gid = f"G{i+1:04d}"
        biotype = "protein_coding" if rng.random() < 0.78 else "lncRNA"
        gff_lines.append(
            f"{ch}\tSimAnnot\tgene\t{st}\t{en}\t.\t{strand}\t.\tID={gid};Name={gid};biotype={biotype}"
        )
        genes.append((ch, st, en, strand, gid, biotype))
    (out_dir / "genes.gff3").write_text("\n".join(gff_lines) + "\n")

    bed_lines = []
    peaks = []
    for i in range(n_peaks):
        ch = rng.choice(chroms)
        st = rng.randint(2000, 460000)  # 0-based half-open
        en = st + rng.randint(150, 800)
        score = round(rng.uniform(5.0, 120.0), 2)
        qval = round(rng.uniform(0.0001, 0.12), 5)
        bed_lines.append(f"{ch}\t{st}\t{en}\tpeak_{i+1:04d}\t{score}\t.\t{qval}")
        peaks.append((ch, st, en, score, qval))
    (out_dir / "chip_peaks.bed").write_text("\n".join(bed_lines) + "\n")

    # Compute exact strand-aware promoter overlaps:
    # GFF3 is 1-based inclusive [st, en]. TSS (1-based) = st if '+' else en.
    # Promoter = [TSS - 2000, TSS + 500] for '+', [TSS - 500, TSS + 2000] for '-' (1-based inclusive).
    # In 0-based half-open BED coords: [prom_1based_start - 1, prom_1based_end).
    # Two 0-based half-open intervals [a, b) and [c, d) overlap iff max(a, c) < min(b, d).
    active_peaks = [p for p in peaks if (difficulty == 1 or p[4] < 0.05)]
    active_genes = [g for g in genes if (difficulty <= 2 or g[5] == "protein_coding")]

    bound_genes = 0
    total_peak_bp_overlap = 0
    for ch, st, en, strand, gid, biotype in active_genes:
        if strand == "+":
            p1_st, p1_en = max(1, st - 2000), st + 500
        else:
            p1_st, p1_en = max(1, en - 500), en + 2000
        p0_st, p0_en = p1_st - 1, p1_en
        hit = False
        for pch, pst, pen, pscore, pq in active_peaks:
            if pch == ch and max(p0_st, pst) < min(p0_en, pen):
                hit = True
                if difficulty == 3:
                    total_peak_bp_overlap += min(p0_en, pen) - max(p0_st, pst)
        if hit:
            bound_genes += 1

    if difficulty == 1:
        q = (
            "Given `genes.gff3` (1-based inclusive) and `chip_peaks.bed` (0-based half-open, columns: chrom, start, end, name, score, strand, qval): "
            "Define each gene's promoter in a strand-aware manner relative to its TSS (`start` for `+` strand, `end` for `-` strand): "
            "`[TSS - 2000, TSS + 500]` for `+` strand and `[TSS - 500, TSS + 2000]` for `-` strand (1-based inclusive, clamped >= 1). "
            "How many genes have at least 1 bp overlap between their promoter and any peak in `chip_peaks.bed`? Report an integer."
        )
        ans = bound_genes
    elif difficulty == 2:
        q = (
            "Given `genes.gff3` (1-based inclusive) and `chip_peaks.bed` (0-based half-open; column 7 is q-value): "
            "Filter peaks to keep only significant peaks with `qval < 0.05`. "
            "Define each gene's strand-aware promoter relative to TSS (`start` for `+`, `end` for `-`): "
            "`[TSS - 2000, TSS + 500]` for `+` and `[TSS - 500, TSS + 2000]` for `-` (1-based inclusive, clamped >= 1). "
            "How many genes have at least 1 bp overlap between their promoter and at least one significant peak? Report an integer."
        )
        ans = bound_genes
    else:
        q = (
            "Given `genes.gff3` (1-based inclusive) and `chip_peaks.bed` (0-based half-open; column 7 is q-value): "
            "Keep only `biotype=protein_coding` genes from `genes.gff3` and peaks with `qval < 0.05` from `chip_peaks.bed`. "
            "Define each gene's strand-aware promoter relative to TSS (`start` for `+`, `end` for `-`): "
            "`[TSS - 2000, TSS + 500]` for `+` and `[TSS - 500, TSS + 2000]` for `-` (1-based inclusive, clamped >= 1). "
            "How many protein-coding genes have at least 1 bp overlap with a significant peak? Report an integer."
        )
        ans = bound_genes

    return {
        "family": "genomic_intervals_gff",
        "difficulty": difficulty,
        "seed": seed,
        "question": q,
        "ideal": str(ans),
        "exact_value": ans,
        "eval_mode": "str_verifier",
    }


# ---------------------------------------------------------------------------
# Family 6: Clinical / Survival / Multivariable Regression
# ---------------------------------------------------------------------------
def gen_clinical_survival_reg(seed: int, difficulty: int, out_dir: Path) -> dict:
    import numpy as np
    from lifelines import CoxPHFitter
    import pandas as pd

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = 140 if difficulty == 1 else (220 if difficulty == 2 else 300)
    age = np_rng.normal(60, 10, n).round(1)
    biomarker = np_rng.normal(0, 1, n).round(3)
    arm = np_rng.integers(0, 2, n)  # 1 = treated, 0 = control
    stage = np_rng.integers(1, 4, n)

    # True log-hazard: treatment reduces hazard (beta ~ -0.65), age/biomarker increase hazard
    linpred = -0.65 * arm + 0.03 * (age - 60) + 0.45 * biomarker + 0.35 * (stage - 2)
    scale = np.exp(-linpred) * 24.0
    t_event = np_rng.exponential(scale)
    t_censor = np_rng.uniform(6.0, 60.0, n)
    obs_time = np.minimum(t_event, t_censor).round(2)
    obs_time = np.maximum(obs_time, 0.5)
    event = (t_event <= t_censor).astype(int)

    pids = [f"PT_{i+1:04d}" for i in range(n)]
    df_clin = pd.DataFrame({
        "patient_id": pids,
        "age": age,
        "stage": stage,
        "arm": ["treated" if a == 1 else "control" for a in arm],
        "biomarker_z": biomarker,
    })
    df_surv = pd.DataFrame({
        "patient_id": pids,
        "time_months": obs_time,
        "event": event,
    })

    # Inject realistic missing values / ineligible rows at difficulty >= 2
    valid_mask = np.ones(n, dtype=bool)
    if difficulty >= 2:
        drop_idx = rng.sample(range(n), 12)
        for j in drop_idx[:6]:
            df_clin.loc[j, "biomarker_z"] = np.nan
            valid_mask[j] = False
        for j in drop_idx[6:]:
            df_surv.loc[j, "time_months"] = -1.0  # invalid negative follow-up
            valid_mask[j] = False

    df_clin.to_csv(out_dir / "clinical.csv", index=False)
    df_surv.to_csv(out_dir / "survival.tsv", sep="\t", index=False)

    # Exact ground-truth CoxPH hazard ratio for arm (treated=1 vs control=0)
    merged = df_clin.merge(df_surv, on="patient_id")
    if difficulty >= 2:
        merged = merged.dropna(subset=["age", "stage", "biomarker_z", "time_months", "event"])
        merged = merged[merged["time_months"] > 0]
    merged["treated"] = (merged["arm"] == "treated").astype(int)

    cols = ["time_months", "event", "treated", "age"] if difficulty == 1 else (
        ["time_months", "event", "treated", "age", "biomarker_z"] if difficulty == 2 else
        ["time_months", "event", "treated", "age", "biomarker_z", "stage"]
    )
    cph = CoxPHFitter()
    cph.fit(merged[cols], duration_col="time_months", event_col="event")
    hr = float(np.exp(cph.params_["treated"]))

    if difficulty == 1:
        q = (
            "Merge `clinical.csv` and `survival.tsv` on `patient_id`. Fit a multivariable Cox proportional hazards model "
            "with `time_months` as duration, `event` as event indicator, and covariates `treated` (1 if `arm=='treated'` else 0) "
            "and `age`. What is the adjusted Hazard Ratio (exp(coef)) for `treated`? Report to 4 decimal places."
        )
    elif difficulty == 2:
        q = (
            "Merge `clinical.csv` and `survival.tsv` on `patient_id`. Remove rows with missing covariate/survival values "
            "or invalid follow-up (`time_months <= 0`). Fit a multivariable Cox proportional hazards model with covariates "
            "`treated` (1 if `arm=='treated'` else 0), `age`, and `biomarker_z`. "
            "What is the adjusted Hazard Ratio (exp(coef)) for `treated`? Report to 4 decimal places."
        )
    else:
        q = (
            "Merge `clinical.csv` and `survival.tsv` on `patient_id`. Remove rows with any missing covariate/survival values "
            "or invalid follow-up (`time_months <= 0`). Fit a multivariable Cox proportional hazards model with covariates "
            "`treated` (1 if `arm=='treated'` else 0), `age`, `biomarker_z`, and `stage` (as numeric). "
            "What is the adjusted Hazard Ratio (exp(coef)) for `treated`? Report to 4 decimal places."
        )

    return {
        "family": "clinical_survival_reg",
        "difficulty": difficulty,
        "seed": seed,
        "question": q,
        "ideal": f"({hr - 0.015:.4f},{hr + 0.015:.4f})",
        "exact_value": round(hr, 6),
        "eval_mode": "range_verifier",
    }


GENERATORS = {
    "vcf_cohort_variants": gen_vcf_cohort_variants,
    "phylo_tree_stats": gen_phylo_tree_stats,
    "rnaseq_de_enrichment": gen_rnaseq_de_enrichment,
    "fastq_wgs_qc": gen_fastq_wgs_qc,
    "genomic_intervals_gff": gen_genomic_intervals_gff,
    "clinical_survival_reg": gen_clinical_survival_reg,
}
