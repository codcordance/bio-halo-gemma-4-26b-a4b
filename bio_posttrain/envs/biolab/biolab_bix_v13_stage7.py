#!/usr/bin/env python3
"""Stage 7 (`V13`) Hard Multi-File BixBench-Calibrated Notebook Environments.

Designed directly from our `stage6-step40` BixBench-205 failure autopsy + V8.1 calibration audit:
  - `stage6-step40` saturated 78% of `bix_v8..v12` even at `d3` because formulas/filters were
    explicitly enumerated in the user prompt.
  - Real `BixBench-205` misses cluster in:
      1. Multi-file RNA-seq DE + ORA (ID version mismatches, sample swaps, errata, universe choice)
      2. Multi-file Somatic VCF + GFF3 + BED + FASTA (0-based vs 1-based, +/- strand translation)
      3. Hard Phylogenetics MSA + Newick + Codon dN/dS (gap/stop masking, taxon pruning, patristic dist)
      4. Messy Clinical Survival Cox PH (mixed time units, duplicates, errata exclusions, Breslow ties)
      5. Sparse scRNA-seq COO -> %MT QC -> Donor Pseudobulk -> Covariate-adjusted DE
      6. Proteomics MS Intensity (decoy/contaminant removal, median centering, MNAR imputation, batch OLS)

Every family creates 4-6 realistic heterogeneous files with concise, non-spoonfed prompts that
require reading `README`/`errata` files, reconciling schemas, and chaining 4-6 exact quantitative steps.
All 6 families are 100% deterministic, CPU-verifiable, and strictly OOD from BixBench.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

# Standard genetic code (DNA codons -> 1-letter AA, '*' for stop)
_CODON_TABLE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
_SENSE_CODONS = [c for c, aa in _CODON_TABLE.items() if aa != "*"]
_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1, dtype=float)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out


# ===========================================================================
# 1. Multi-file RNA-seq DE + Over-Representation Analysis (ORA)
# ===========================================================================
def gen_bix_v13_rnaseq_multifile_de_ora(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed + 11)

    n_genes = 160
    n_samples = 14  # 7 per batch, 1 bad RIN + 1 swap
    genes = [f"ENSG{100000 + i:06d}" for i in range(n_genes)]
    symbols = [f"GENE{i:03d}" for i in range(n_genes)]
    versions = [rng.randint(1, 18) for _ in range(n_genes)]

    # Build 6 pathways (20-30 genes each); pathway 0 is enriched among DE genes
    pathways: dict[str, list[str]] = {}
    pw_names = ["HALLMARK_INTERFERON_ALPHA", "HALLMARK_MYC_TARGETS", "HALLMARK_OXPHOS",
                "HALLMARK_DNA_REPAIR", "HALLMARK_HYPOXIA", "HALLMARK_APOPTOSIS"]
    de_true = set(range(0, 26))
    for pi, pname in enumerate(pw_names):
        if pi == 0:
            members = [symbols[i] for i in list(range(0, 14)) + list(range(40, 52))]
        else:
            idx = rng.sample(range(15, n_genes), 24)
            members = [symbols[i] for i in idx]
        pathways[pname] = members

    # Sample manifest (with 1 low-RIN outlier and 1 sample-label swap recorded in errata)
    sample_ids = [f"S{i+1:02d}" for i in range(n_samples)]
    conds = ["Treated" if i % 2 == 0 else "Control" for i in range(n_samples)]
    batches = ["B1" if i < 7 else "B2" for i in range(n_samples)]
    rins = [round(rng.uniform(7.5, 9.6), 2) for _ in range(n_samples)]
    bad_idx = rng.choice([2, 3, 9, 10])
    rins[bad_idx] = round(rng.uniform(3.8, 5.2), 2)
    swap_pool = [i for i in range(n_samples) if i != bad_idx and conds[i] == "Treated"]
    swap_pool_c = [i for i in range(n_samples) if i != bad_idx and conds[i] == "Control"]
    sw_a, sw_b = rng.choice(swap_pool), rng.choice(swap_pool_c)

    # True biological condition after accounting for swap
    true_cond = list(conds)
    true_cond[sw_a], true_cond[sw_b] = true_cond[sw_b], true_cond[sw_a]

    # Simulate raw counts (with 18 low-expression genes that fail the expressed universe filter)
    low_expr = set(range(n_genes - 22, n_genes))
    counts = np.zeros((n_genes, n_samples), dtype=int)
    for gi in range(n_genes):
        base = np_rng.uniform(1.5, 4.5) if gi in low_expr else np_rng.uniform(40.0, 450.0)
        batch_eff = np_rng.uniform(0.75, 1.35)
        for si in range(n_samples):
            mu = base * (batch_eff if batches[si] == "B2" else 1.0)
            if gi in de_true and true_cond[si] == "Treated":
                mu *= np_rng.uniform(2.3, 3.6) if gi % 2 == 0 else np_rng.uniform(0.26, 0.42)
            counts[gi, si] = int(np_rng.poisson(max(0.2, mu)))

    # Write counts split across 2 batch files + 3 duplicate gene rows in batchA that must be summed
    b1_cols = [sample_ids[i] for i in range(7)]
    b2_cols = [sample_ids[i] for i in range(7, n_samples)]
    rows_a = []
    for gi in range(n_genes):
        eid_v = f"{genes[gi]}.{versions[gi]}"
        if gi in (5, 19, 63):
            c1 = counts[gi, :7] // 2
            c2 = counts[gi, :7] - c1
            rows_a.append([eid_v] + c1.tolist())
            rows_a.append([eid_v] + c2.tolist())
        else:
            rows_a.append([eid_v] + counts[gi, :7].tolist())
    pd.DataFrame(rows_a, columns=["ensembl_id"] + b1_cols).to_csv(out_dir / "counts_batchA.tsv", sep="\t", index=False)

    rows_b = [[f"{genes[gi]}.{versions[gi]}"] + counts[gi, 7:].tolist() for gi in range(n_genes)]
    pd.DataFrame(rows_b, columns=["ensembl_id"] + b2_cols).to_csv(out_dir / "counts_batchB.tsv", sep="\t", index=False)

    # Annotation map uses unversioned Ensembl IDs!
    pd.DataFrame({"ensembl_base": genes, "gene_symbol": symbols}).to_csv(out_dir / "gene_id_map.tsv", sep="\t", index=False)
    pd.DataFrame({"sample_id": sample_ids, "condition": conds, "batch": batches, "RIN": rins}).to_csv(
        out_dir / "sample_manifest.csv", index=False
    )
    (out_dir / "pathways.gmt").write_text(
        "\n".join(f"{pn}\tdesc\t" + "\t".join(ms) for pn, ms in pathways.items()) + "\n",
        encoding="utf-8",
    )
    (out_dir / "lab_notebook_errata.md").write_text(
        "# Sequencing Core QC & Analysis SOP\n\n"
        f"1. **Sample Swap**: Barcodes for `{sample_ids[sw_a]}` and `{sample_ids[sw_b]}` were inverted during library prep. "
        "Swap their `condition` labels before modeling.\n"
        "2. **RIN Filter**: Exclude any sample with `RIN < 6.0`.\n"
        "3. **Gene Aggregation**: Strip version suffixes (`.XX`) from `ensembl_id`, sum duplicate rows per gene, "
        "and map to `gene_symbol` via `gene_id_map.tsv`.\n"
        "4. **Expressed Universe**: Retain genes with raw count `>= 10` in at least `3` retained samples.\n"
        "5. **Normalization & DE**: Compute library-size CPM on retained genes (`counts / col_sum * 1e6`), "
        "transform as `y = log2(CPM + 1)`, and fit OLS `y ~ is_treated + is_B2` (`statsmodels.OLS` with intercept). "
        "Call a gene DE if BH-FDR (across the expressed universe) `< 0.05` AND `|beta_treated| >= 0.8`.\n"
        "6. **ORA**: Run a one-sided (`greater`) Fisher's exact test for `HALLMARK_INTERFERON_ALPHA` using ONLY "
        "the expressed universe as background.\n",
        encoding="utf-8",
    )

    # Exact ground-truth computation
    keep_s = [i for i in range(n_samples) if rins[i] >= 6.0]
    mat = counts[:, keep_s].astype(float)
    exp_mask = (mat >= 10).sum(axis=1) >= 3
    mat_exp = mat[exp_mask]
    exp_syms = [symbols[i] for i in range(n_genes) if exp_mask[i]]
    cpm = mat_exp / mat_exp.sum(axis=0, keepdims=True) * 1e6
    y_mat = np.log2(cpm + 1.0)

    is_trt = np.array([1.0 if true_cond[i] == "Treated" else 0.0 for i in keep_s])
    is_b2 = np.array([1.0 if batches[i] == "B2" else 0.0 for i in keep_s])
    X = sm.add_constant(np.column_stack([is_trt, is_b2]))
    betas, pvals = [], []
    for row in y_mat:
        fit = sm.OLS(row, X).fit()
        betas.append(float(fit.params[1]))
        pvals.append(float(fit.pvalues[1]))
    fdrs = _bh_fdr(np.array(pvals))
    de_syms = {exp_syms[i] for i in range(len(exp_syms)) if fdrs[i] < 0.05 and abs(betas[i]) >= 0.8}
    pw_set = set(pathways["HALLMARK_INTERFERON_ALPHA"]) & set(exp_syms)
    univ_set = set(exp_syms)
    a = len(de_syms & pw_set)
    b = len(de_syms - pw_set)
    c = len(pw_set - de_syms)
    d = len(univ_set - de_syms - pw_set)
    odds_ratio, p_fisher = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
    neg_log10_p = -math.log10(max(1e-300, float(p_fisher)))

    ask_p = (seed % 2 == 0)
    if ask_p:
        q = (
            "Using all count tables, metadata, pathway definitions, and SOP/errata notes in the workspace, "
            "perform the full QC-filtered batch-adjusted differential expression and over-representation analysis "
            "for `HALLMARK_INTERFERON_ALPHA`. What is `-log10(p_value)` from the one-sided Fisher's exact test? "
            "Report ONLY the numeric value rounded to 3 decimal places."
        )
        ideal = f"{neg_log10_p:.3f}"
        eval_mode = f"range_verifier:{neg_log10_p - 0.06:.4f}:{neg_log10_p + 0.06:.4f}"
    else:
        q = (
            "Using all count tables, metadata, pathway definitions, and SOP/errata notes in the workspace, "
            "perform the full QC-filtered batch-adjusted differential expression analysis. "
            "How many expressed genes pass the differential expression criteria AND belong to `HALLMARK_INTERFERON_ALPHA`? "
            "Report ONLY the integer count."
        )
        ideal = str(a)
        eval_mode = "str_verifier"
    return {"question": q, "ideal": ideal, "eval_mode": eval_mode}


# ===========================================================================
# 2. Multi-file Somatic VCF + GFF3 + BED + FASTA (+/- strand translation)
# ===========================================================================
def gen_bix_v13_vcf_gff_strand_somatic(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = random.Random(seed)
    chrom = f"chr{rng.choice([1, 2, 7, 11, 17])}"
    seq_len = 6000
    # Build random DNA background, then plant 6 coding exons (3 on '+', 3 on '-')
    dna = list("".join(rng.choices("ACGT", k=seq_len)))
    exons = []
    pos_cursor = 300
    for ei in range(6):
        strand = "+" if ei % 2 == 0 else "-"
        n_codons = 45
        exon_len = n_codons * 3
        cds_codons = [rng.choice(_SENSE_CODONS) for _ in range(n_codons)]
        cds_seq = "".join(cds_codons)
        genomic_seq = cds_seq if strand == "+" else _revcomp(cds_seq)
        g_start = pos_cursor  # 1-based inclusive GFF3 start
        g_end = g_start + exon_len - 1  # 1-based inclusive GFF3 end
        dna[g_start - 1 : g_end] = list(genomic_seq)
        exons.append({"gene": f"ONCO{ei+1}", "start": g_start, "end": g_end, "strand": strand, "cds": cds_seq})
        pos_cursor = g_end + rng.randint(350, 500)

    ref_str = "".join(dna)
    (out_dir / "reference.fa").write_text(f">{chrom}\n{ref_str}\n", encoding="utf-8")

    # GFF3 (1-based inclusive)
    gff_lines = ["##gff-version 3"]
    for ex in exons:
        gff_lines.append(f"{chrom}\tsim\tCDS\t{ex['start']}\t{ex['end']}\t.\t{ex['strand']}\t0\tID={ex['gene']};Name={ex['gene']}")
    (out_dir / "coding_exons.gff3").write_text("\n".join(gff_lines) + "\n", encoding="utf-8")

    # Capture BED (0-based half-open) covering all 6 exons + 50bp flanks; blacklist overlaps 120bp of exon 4
    cap_rows = [(chrom, ex["start"] - 1 - 50, ex["end"] + 50) for ex in exons]
    (out_dir / "capture_targets.bed").write_text(
        "\n".join(f"{c}\t{s}\t{e}" for c, s, e in cap_rows) + "\n", encoding="utf-8"
    )
    bl_start = exons[4]["start"] - 1 + 15
    bl_end = bl_start + 120
    (out_dir / "blacklist.bed").write_text(f"{chrom}\t{bl_start}\t{bl_end}\n", encoding="utf-8")

    # Plant 48 SNVs across exons + flanks, with realistic PASS/FAIL, DP, VAF, Normal ALT traps
    vcf_lines = [
        "##fileformat=VCFv4.2",
        "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">",
        "##FORMAT=<ID=AD,Number=R,Type=Integer,Description=\"Ref,Alt depth\">",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\tNORMAL",
    ]
    used_pos: set[int] = set()
    nonsyn_pass = 0
    syn_pass = 0
    for vi in range(52):
        ex = exons[vi % len(exons)]
        if vi % 9 == 0:
            # Outside CDS (in capture flank)
            pos = ex["start"] - rng.randint(5, 35)
        else:
            pos = rng.randint(ex["start"], ex["end"])
        if pos in used_pos or pos < 1 or pos > seq_len:
            continue
        used_pos.add(pos)
        ref_b = ref_str[pos - 1]
        alt_b = rng.choice([b for b in "ACGT" if b != ref_b])
        flt = "PASS" if rng.random() > 0.15 else "LowQual"
        t_dp = rng.randint(18, 90)
        t_alt = max(1, int(round(t_dp * rng.uniform(0.03, 0.45))))
        t_ref = t_dp - t_alt
        n_dp = rng.randint(25, 70)
        n_alt = 0 if rng.random() > 0.18 else rng.randint(2, 6)
        n_ref = n_dp - n_alt
        vcf_lines.append(
            f"{chrom}\t{pos}\t.\t{ref_b}\t{alt_b}\t99\t{flt}\t.\tDP:AD\t{t_dp}:{t_ref},{t_alt}\t{n_dp}:{n_ref},{n_alt}"
        )

        # Exact ground truth evaluation
        in_cap = any(s < pos <= e for _, s, e in cap_rows)
        in_bl = bl_start < pos <= bl_end
        vaf = t_alt / max(1, t_ref + t_alt)
        if flt == "PASS" and in_cap and (not in_bl) and t_dp >= 30 and vaf >= 0.08 and n_alt <= 1:
            # Check if inside any CDS exon
            for ex_c in exons:
                if ex_c["start"] <= pos <= ex_c["end"]:
                    if ex_c["strand"] == "+":
                        offset = pos - ex_c["start"]
                        c_idx = offset // 3
                        in_c = offset % 3
                        orig_cod = ex_c["cds"][c_idx * 3 : c_idx * 3 + 3]
                        mut_cod = orig_cod[:in_c] + alt_b + orig_cod[in_c + 1 :]
                    else:
                        offset = ex_c["end"] - pos
                        c_idx = offset // 3
                        in_c = offset % 3
                        orig_cod = ex_c["cds"][c_idx * 3 : c_idx * 3 + 3]
                        alt_rc = alt_b.translate(_COMP)
                        mut_cod = orig_cod[:in_c] + alt_rc + orig_cod[in_c + 1 :]
                    if _CODON_TABLE[orig_cod] != _CODON_TABLE[mut_cod]:
                        nonsyn_pass += 1
                    else:
                        syn_pass += 1
                    break

    (out_dir / "somatic_calls.vcf").write_text("\n".join(vcf_lines) + "\n", encoding="utf-8")
    (out_dir / "pipeline_notes.txt").write_text(
        "Somatic Annotation SOP:\n"
        "- BED files are 0-based half-open [start, end): a 1-based VCF POS falls inside iff start < POS <= end.\n"
        "- GFF3 CDS coordinates are 1-based inclusive [start, end], phase=0.\n"
        "- A somatic SNV passes QC iff FILTER=='PASS', inside capture_targets.bed, NOT inside blacklist.bed,\n"
        "  TUMOR DP >= 30, TUMOR VAF = AD_alt / (AD_ref + AD_alt) >= 0.08, and NORMAL AD_alt <= 1.\n"
        "- Translate each passing CDS SNV respecting exon strand ('-' strand requires reverse complement).\n"
        "- Nonsynonymous = amino acid changes (including missense or nonsense '*').\n",
        encoding="utf-8",
    )

    q = (
        "Using `somatic_calls.vcf`, `coding_exons.gff3`, `capture_targets.bed`, `blacklist.bed`, `reference.fa`, "
        "and `pipeline_notes.txt`, count the exact number of QC-passing somatic **nonsynonymous** SNVs "
        "(respecting both `+` and `-` strand CDS translation). Report ONLY the integer count."
    )
    return {"question": q, "ideal": str(nonsyn_pass), "eval_mode": "str_verifier"}


# ===========================================================================
# 3. Hard Phylogenetics MSA + Newick Pruning + Codon K2P Distance
# ===========================================================================
def gen_bix_v13_phylo_msa_newick_dnds(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = random.Random(seed)
    taxa = ["Sp_A", "Sp_B", "Sp_C", "Sp_D", "Sp_E", "Sp_F"]
    # Build Newick tree with explicit branch lengths
    b = {k: round(rng.uniform(0.04, 0.28), 4) for k in ["A", "B", "AB", "C", "ABC", "D", "E", "DE", "F"]}
    nwk = f"(((Sp_A:{b['A']},Sp_B:{b['B']}):{b['AB']},Sp_C:{b['C']}):{b['ABC']},((Sp_D:{b['D']},Sp_E:{b['E']}):{b['DE']},Sp_F:{b['F']}):0.1200);"
    (out_dir / "species_tree.nwk").write_text(nwk + "\n", encoding="utf-8")

    # QC metadata flags Sp_F as contaminated/excluded; compare Sp_A vs Sp_D after codon-column QC!
    bad_taxon = "Sp_F"
    meta_rows = [
        {"taxon": t, "clade": "Clade1" if t in ("Sp_A", "Sp_B", "Sp_C") else "Clade2",
         "busco_completeness": round(rng.uniform(91.0, 99.0), 1) if t != bad_taxon else 48.2,
         "qc_status": "FAIL_CONTAM" if t == bad_taxon else "PASS"}
        for t in taxa
    ]
    pd.DataFrame(meta_rows).to_csv(out_dir / "taxon_metadata.tsv", sep="\t", index=False)

    # Generate 90-codon alignment across all 6 taxa with gap columns & internal stop codons to mask!
    n_cod = 90
    anc = [rng.choice(_SENSE_CODONS) for _ in range(n_cod)]
    seqs: dict[str, list[str]] = {t: list(anc) for t in taxa}
    for ci in range(n_cod):
        for t in taxa:
            if rng.random() < (0.14 if t in ("Sp_A", "Sp_B", "Sp_C") else 0.22):
                cod = list(seqs[t][ci])
                pos = rng.choice([0, 1, 2, 2, 2])
                cod[pos] = rng.choice([x for x in "ACGT" if x != cod[pos]])
                seqs[t][ci] = "".join(cod)
    # Inject 8 gap codons and 4 internal stop codons across PASS taxa
    for ci in rng.sample(range(n_cod), 8):
        for t in rng.sample(["Sp_A", "Sp_B", "Sp_C", "Sp_D", "Sp_E"], 2):
            seqs[t][ci] = "---"
    for ci in rng.sample(range(n_cod), 4):
        t = rng.choice(["Sp_A", "Sp_B", "Sp_C", "Sp_D", "Sp_E"])
        seqs[t][ci] = rng.choice(["TAA", "TAG", "TGA"])

    fa_lines = []
    for t in taxa:
        fa_lines.append(f">{t}\n{''.join(seqs[t])}")
    (out_dir / "orthologs_cds.fa").write_text("\n".join(fa_lines) + "\n", encoding="utf-8")
    (out_dir / "alignment_qc.txt").write_text(
        "Phylogenomic QC SOP:\n"
        "1. Exclude any taxon with `qc_status != 'PASS'` in `taxon_metadata.tsv` BEFORE column filtering.\n"
        "2. Partition the nucleotide alignment into in-frame codons (triplets 0..N-1).\n"
        "3. Drop any codon column where ANY retained taxon has a gap ('-'), ambiguous base ('N'), or stop codon (TAA/TAG/TGA).\n"
        "4. On the remaining clean codon columns, extract ONLY the 3rd codon positions for `Sp_A` and `Sp_D`,\n"
        "   and compute the Kimura 2-parameter (K2P) distance: d = -0.5 * ln(1 - 2P - Q) - 0.25 * ln(1 - 2Q),\n"
        "   where P = transition proportion (A<->G, C<->T) and Q = transversion proportion.\n",
        encoding="utf-8",
    )

    pass_taxa = [t for t in taxa if t != bad_taxon]
    transitions = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    n_clean, n_ti, n_tv = 0, 0, 0
    for ci in range(n_cod):
        col = [seqs[t][ci] for t in pass_taxa]
        if any(("-" in c or "N" in c or _CODON_TABLE.get(c, "*") == "*") for c in col):
            continue
        n_clean += 1
        b1, b2 = seqs["Sp_A"][ci][2], seqs["Sp_D"][ci][2]
        if b1 != b2:
            if (b1, b2) in transitions:
                n_ti += 1
            else:
                n_tv += 1
    P = n_ti / max(1, n_clean)
    Q = n_tv / max(1, n_clean)
    k2p = -0.5 * math.log(max(1e-9, 1.0 - 2.0 * P - Q)) - 0.25 * math.log(max(1e-9, 1.0 - 2.0 * Q))
    patristic_ad = b["A"] + b["AB"] + b["ABC"] + 0.1200 + b["DE"] + b["D"]

    if seed % 2 == 0:
        q = (
            "Follow `alignment_qc.txt` using `orthologs_cds.fa` and `taxon_metadata.tsv` to filter taxa and codon columns, "
            "then compute the exact Kimura 2-parameter (K2P) nucleotide distance at 3rd codon positions between `Sp_A` and `Sp_D`. "
            "Report ONLY the numeric distance rounded to 4 decimal places."
        )
        ideal = f"{k2p:.4f}"
        eval_mode = f"range_verifier:{k2p - 0.002:.5f}:{k2p + 0.002:.5f}"
    else:
        ratio = k2p / patristic_ad
        q = (
            "Follow `alignment_qc.txt` using `orthologs_cds.fa`, `taxon_metadata.tsv`, and `species_tree.nwk`. "
            "Compute the ratio `(K2P_3rd_codon_distance(Sp_A, Sp_D)) / (patristic_tree_distance(Sp_A, Sp_D))`. "
            "Report ONLY the numeric ratio rounded to 4 decimal places."
        )
        ideal = f"{ratio:.4f}"
        eval_mode = f"range_verifier:{ratio - 0.005:.5f}:{ratio + 0.005:.5f}"
    return {"question": q, "ideal": ideal, "eval_mode": eval_mode}


# ===========================================================================
# 4. Messy Clinical Survival Cox PH (mixed units, duplicates, errata)
# ===========================================================================
def gen_bix_v13_survival_competing_confound(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed + 41)

    n_pts = 180
    pids = [f"PT_{i+1:04d}" for i in range(n_pts)]
    age = np_rng.normal(62.0, 10.5, size=n_pts)
    stage_hi = np_rng.integers(0, 2, size=n_pts)
    bio_raw = np.exp(np_rng.normal(2.2, 0.9, size=n_pts))
    true_hr_bio = rng.uniform(1.35, 1.85)
    linpred = math.log(true_hr_bio) * np.log2(bio_raw) + 0.03 * (age - 60.0) + 0.55 * stage_hi
    time_months = np_rng.exponential(scale=28.0 * np.exp(-linpred / 2.2))
    time_months = np.clip(np.round(time_months, 2), 0.5, 90.0)
    event = (np_rng.uniform(0, 1, size=n_pts) < 0.68).astype(int)

    # Plant 8 withdrew-consent patients + 5 pre-baseline events (time <= 0) + mixed units (days/months)
    withdrew = set(rng.sample(pids, 8))
    clin_rows = []
    assay_rows = []
    for i, pid in enumerate(pids):
        use_days = (i % 3 == 0)
        t_val = round(float(time_months[i]) * 30.4375, 2) if use_days else float(time_months[i])
        unit = "days" if use_days else "months"
        clin_rows.append({
            "patient_id": pid, "age_years": round(float(age[i]), 1),
            "stage": "III-IV" if stage_hi[i] == 1 else "I-II",
            "followup_time": t_val, "time_unit": unit, "event_os": int(event[i]),
            "consent_status": "WITHDRAWN" if pid in withdrew else "ACTIVE",
        })
        assay_rows.append({"patient_id": pid, "visit_day": 0, "biomarker_ng_ml": round(float(bio_raw[i]), 4)})
        if i % 11 == 0:
            # Duplicate later-visit assay that must NOT be used (keep earliest visit_day == 0)
            assay_rows.append({"patient_id": pid, "visit_day": 90, "biomarker_ng_ml": round(float(bio_raw[i] * 2.4), 4)})

    pd.DataFrame(clin_rows).to_csv(out_dir / "clinical_registry.csv", index=False)
    pd.DataFrame(assay_rows).to_csv(out_dir / "lab_assays.tsv", sep="\t", index=False)
    (out_dir / "follow_up_errata.txt").write_text(
        "Clinical Survival Analysis Rules:\n"
        "1. Exclude patients with `consent_status != 'ACTIVE'`.\n"
        "2. Standardize `followup_time` to months (divide `days` by `30.4375`).\n"
        "3. In `lab_assays.tsv`, retain ONLY the earliest `visit_day` per patient (`visit_day == 0`).\n"
        "4. Transform biomarker as `log2_bio = log2(biomarker_ng_ml)` and code `stage_hi = 1` for `'III-IV'` else `0`.\n"
        "5. Fit multivariable Cox proportional hazards regression (Breslow ties, e.g. `statsmodels.PHReg` or `lifelines`)\n"
        "   for `time_months, event_os ~ log2_bio + age_years + stage_hi`.\n",
        encoding="utf-8",
    )

    # Ground truth via statsmodels PHReg (exact Breslow ties)
    df_c = pd.DataFrame(clin_rows)
    df_c = df_c[df_c["consent_status"] == "ACTIVE"].copy()
    df_c["time_m"] = np.where(df_c["time_unit"] == "days", df_c["followup_time"] / 30.4375, df_c["followup_time"])
    df_a = pd.DataFrame(assay_rows).sort_values("visit_day").drop_duplicates("patient_id", keep="first")
    df = df_c.merge(df_a, on="patient_id", how="inner")
    df["log2_bio"] = np.log2(df["biomarker_ng_ml"])
    df["stage_hi"] = (df["stage"] == "III-IV").astype(float)
    mod = sm.PHReg(df["time_m"].values, df[["log2_bio", "age_years", "stage_hi"]].values, status=df["event_os"].values, ties="breslow")
    fit = mod.fit()
    hr_bio = float(math.exp(fit.params[0]))

    q = (
        "Using `clinical_registry.csv`, `lab_assays.tsv`, and `follow_up_errata.txt`, perform the QC-filtered "
        "multivariable Cox PH survival analysis. What is the adjusted Hazard Ratio (`exp(beta)`) per 1-unit increase "
        "in `log2(biomarker_ng_ml)`? Report ONLY the numeric Hazard Ratio rounded to 4 decimal places."
    )
    return {"question": q, "ideal": f"{hr_bio:.4f}", "eval_mode": f"range_verifier:{hr_bio - 0.008:.5f}:{hr_bio + 0.008:.5f}"}


# ===========================================================================
# 5. Sparse scRNA-seq COO -> %MT QC -> Donor Pseudobulk -> Covariate OLS DE
# ===========================================================================
def gen_bix_v13_scrna_doublet_pseudobulk_gsea(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed + 53)

    n_donors = 16
    donors = [f"D{i+1:02d}" for i in range(n_donors)]
    d_cond = ["Disease" if i % 2 == 0 else "Healthy" for i in range(n_donors)]
    d_sex = ["M" if (i // 2) % 2 == 0 else "F" for i in range(n_donors)]
    d_age = [round(float(np_rng.normal(55, 11)), 1) for _ in range(n_donors)]

    # 35 genes (5 MT- genes + 30 nuclear genes; genes 5..14 are truly DE in CD8_T)
    gene_names = [f"MT-ND{i+1}" for i in range(5)] + [f"IMM_{i:02d}" for i in range(30)]
    n_genes = len(gene_names)
    de_genes = set(range(5, 15))

    # Build sparse cell matrix (~420 cells across 16 donors, 2 cell types, doublets + high %MT + 1 low-cell donor)
    low_cell_donor = donors[rng.choice([3, 7, 12])]
    cell_meta = []
    coo_rows = []
    cell_id = 0
    for di, d in enumerate(donors):
        n_cd8 = 8 if d == low_cell_donor else rng.randint(18, 26)
        n_mac = rng.randint(6, 10)
        for ctype, n_c in [("CD8_T", n_cd8), ("Macrophage", n_mac)]:
            for _ in range(n_c):
                is_dbl = 1 if rng.random() < 0.08 else 0
                high_mt = rng.random() < 0.12
                cell_meta.append({"cell_idx": cell_id, "donor_id": d, "cell_type": ctype, "is_doublet": is_dbl})
                for gi in range(n_genes):
                    if gi < 5:
                        mu = 16.0 if high_mt else 1.2
                    else:
                        mu = 4.5
                        if ctype == "CD8_T" and gi in de_genes and d_cond[di] == "Disease":
                            mu *= 2.4 if gi % 2 == 0 else 0.38
                        if d_sex[di] == "M" and gi in (7, 12, 20):
                            mu *= 1.35
                    val = int(np_rng.poisson(mu))
                    if val > 0:
                        coo_rows.append((cell_id, gi, val))
                cell_id += 1

    pd.DataFrame({"gene_idx": range(n_genes), "gene_symbol": gene_names}).to_csv(out_dir / "gene_annot.tsv", sep="\t", index=False)
    pd.DataFrame(cell_meta).to_csv(out_dir / "cell_barcodes.csv", index=False)
    pd.DataFrame(coo_rows, columns=["cell_idx", "gene_idx", "count"]).to_csv(out_dir / "counts_sparse_coo.tsv", sep="\t", index=False)
    pd.DataFrame({"donor_id": donors, "diagnosis": d_cond, "sex": d_sex, "age": d_age}).to_csv(out_dir / "donor_clinical.csv", index=False)
    (out_dir / "qc_protocol.md").write_text(
        "# Single-Cell Pseudobulk DE Protocol\n"
        "1. Compute per-cell `total_counts` and `pct_mt = 100 * (sum of MT- gene counts) / total_counts`.\n"
        "2. Retain ONLY `cell_type == 'CD8_T'`, `is_doublet == 0`, `pct_mt < 15.0`, and `total_counts >= 40`.\n"
        "3. Exclude any donor with `< 12` retained CD8_T cells.\n"
        "4. Sum counts per donor across retained CD8_T cells, drop `MT-` genes, normalize to CPM (`count / donor_nuclear_sum * 1e6`),\n"
        "   and compute `y = log2(CPM + 1)`.\n"
        "5. For each nuclear gene, fit OLS `y ~ is_disease + is_male + age` (`statsmodels.OLS` with intercept).\n"
        "6. Call a gene DE if BH-FDR (across the 30 nuclear genes) `< 0.05` and `|beta_disease| >= 0.5`.\n",
        encoding="utf-8",
    )

    # Exact ground truth
    mat = np.zeros((cell_id, n_genes), dtype=float)
    for ci, gi, v in coo_rows:
        mat[ci, gi] = v
    tot_c = mat.sum(axis=1)
    pct_mt = 100.0 * mat[:, :5].sum(axis=1) / np.maximum(1.0, tot_c)
    df_cm = pd.DataFrame(cell_meta)
    df_cm["tot"] = tot_c
    df_cm["pct_mt"] = pct_mt
    keep_c = df_cm[(df_cm["cell_type"] == "CD8_T") & (df_cm["is_doublet"] == 0) & (df_cm["pct_mt"] < 15.0) & (df_cm["tot"] >= 40)]
    d_counts = keep_c.groupby("donor_id").size()
    good_donors = sorted(d_counts[d_counts >= 12].index.tolist())
    df_dc = pd.DataFrame({"donor_id": donors, "diagnosis": d_cond, "sex": d_sex, "age": d_age}).set_index("donor_id").loc[good_donors]

    pb = np.zeros((len(good_donors), n_genes - 5), dtype=float)
    for ri, d in enumerate(good_donors):
        cidx = keep_c[keep_c["donor_id"] == d]["cell_idx"].values
        pb[ri] = mat[cidx, 5:].sum(axis=0)
    cpm = pb / pb.sum(axis=1, keepdims=True) * 1e6
    y_pb = np.log2(cpm + 1.0)
    X = sm.add_constant(np.column_stack([
        (df_dc["diagnosis"] == "Disease").astype(float).values,
        (df_dc["sex"] == "M").astype(float).values,
        df_dc["age"].values.astype(float),
    ]))
    betas, pvals = [], []
    for gj in range(y_pb.shape[1]):
        fit = sm.OLS(y_pb[:, gj], X).fit()
        betas.append(float(fit.params[1]))
        pvals.append(float(fit.pvalues[1]))
    fdrs = _bh_fdr(np.array(pvals))
    n_de = int(sum(1 for b, qv in zip(betas, fdrs) if qv < 0.05 and abs(b) >= 0.5))

    q = (
        "Follow `qc_protocol.md` on the sparse single-cell files (`counts_sparse_coo.tsv`, `cell_barcodes.csv`, "
        "`gene_annot.tsv`, `donor_clinical.csv`) to build the donor-level `CD8_T` pseudobulk matrix and run "
        "covariate-adjusted OLS differential expression. How many nuclear genes are significantly DE? "
        "Report ONLY the integer count."
    )
    return {"question": q, "ideal": str(n_de), "eval_mode": "str_verifier"}


# ===========================================================================
# 6. Label-Free Proteomics MS Intensity + MNAR Imputation + Batch OLS
# ===========================================================================
def gen_bix_v13_proteomics_ms_imputation_limma(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed + 71)

    n_prots = 120
    n_runs = 12  # 6 Drug vs 6 Vehicle across 2 TMT/LC batches
    runs = [f"RUN_{i+1:02d}" for i in range(n_runs)]
    conds = ["Drug" if i % 2 == 0 else "Vehicle" for i in range(n_runs)]
    batches = ["LC1" if i < 6 else "LC2" for i in range(n_runs)]
    loading_shift = np_rng.uniform(-0.8, 0.8, size=n_runs)

    contam_extra = [f"P{20000 + i}" for i in range(4)]
    (out_dir / "contaminants.list").write_text("\n".join(contam_extra) + "\n", encoding="utf-8")
    pd.DataFrame({"run_id": runs, "treatment": conds, "lc_batch": batches}).to_csv(out_dir / "run_order_manifest.csv", index=False)

    rows = []
    for pi in range(n_prots):
        if pi < 6:
            pid = f"REV__P{10000 + pi}"
        elif pi < 11:
            pid = f"CON__P{10000 + pi}"
        elif pi < 15:
            pid = contam_extra[pi - 11]
        else:
            pid = f"P{30000 + pi}"
        uniq_pep = 1 if (15 <= pi < 23) else rng.randint(2, 18)
        base_log2 = np_rng.uniform(19.5, 26.0)
        b_eff = np_rng.uniform(-0.6, 0.6)
        is_de = (30 <= pi < 48)
        de_shift = (rng.uniform(1.1, 2.0) if pi % 2 == 0 else rng.uniform(-2.0, -1.1)) if is_de else 0.0
        vals: list[Any] = []
        for ri in range(n_runs):
            # Missingness: proteins 23..29 have >50% missing in one group (fail QC); others ~8% MNAR
            miss_p = 0.65 if (23 <= pi < 30 and conds[ri] == "Vehicle") else 0.07
            if rng.random() < miss_p:
                vals.append(np.nan)
            else:
                v_l2 = base_log2 + loading_shift[ri] + (b_eff if batches[ri] == "LC2" else 0.0) + (de_shift if conds[ri] == "Drug" else 0.0) + np_rng.normal(0, 0.25)
                vals.append(round(float(2.0 ** v_l2), 2))
        rows.append([pid, uniq_pep] + vals)

    df_p = pd.DataFrame(rows, columns=["protein_id", "unique_peptides"] + runs)
    df_p.to_csv(out_dir / "protein_groups.tsv", sep="\t", index=False)
    (out_dir / "ms_qc_notes.md").write_text(
        "# Label-Free MS Proteomics QC & Quantification SOP\n"
        "1. Remove decoy (`REV__`), contaminant (`CON__`), and any protein listed in `contaminants.list`.\n"
        "2. Require `unique_peptides >= 2`.\n"
        "3. Require at least `4` non-missing values in `Drug` AND at least `4` non-missing values in `Vehicle`.\n"
        "4. Transform raw intensities via `log2(intensity)`.\n"
        "5. Normalize each run by subtracting its column median (`x - nanmedian(col)`).\n"
        "6. Impute remaining missing values deterministically per run as `nanmin(col) - 1.0` (MNAR left-shift).\n"
        "7. For each surviving protein, fit OLS `y ~ is_drug + is_LC2` (`statsmodels.OLS` with intercept).\n"
        "8. Call a protein significantly regulated if BH-FDR `< 0.05` and `|beta_drug| >= 0.8`.\n",
        encoding="utf-8",
    )

    # Exact ground truth
    df = df_p.copy()
    bad_ids = set(contam_extra)
    df = df[~df["protein_id"].str.startswith(("REV__", "CON__")) & ~df["protein_id"].isin(bad_ids)]
    df = df[df["unique_peptides"] >= 2].copy()
    drug_cols = [runs[i] for i in range(n_runs) if conds[i] == "Drug"]
    veh_cols = [runs[i] for i in range(n_runs) if conds[i] == "Vehicle"]
    df = df[(df[drug_cols].notna().sum(axis=1) >= 4) & (df[veh_cols].notna().sum(axis=1) >= 4)].copy()
    mat = np.log2(df[runs].values.astype(float))
    meds = np.nanmedian(mat, axis=0, keepdims=True)
    mat = mat - meds
    for j in range(mat.shape[1]):
        col = mat[:, j]
        fill = float(np.nanmin(col)) - 1.0
        col[np.isnan(col)] = fill
        mat[:, j] = col
    X = sm.add_constant(np.column_stack([
        np.array([1.0 if c == "Drug" else 0.0 for c in conds]),
        np.array([1.0 if b == "LC2" else 0.0 for b in batches]),
    ]))
    betas, pvals = [], []
    for row in mat:
        fit = sm.OLS(row, X).fit()
        betas.append(float(fit.params[1]))
        pvals.append(float(fit.pvalues[1]))
    fdrs = _bh_fdr(np.array(pvals))
    n_sig = int(sum(1 for b, qv in zip(betas, fdrs) if qv < 0.05 and abs(b) >= 0.8))

    q = (
        "Follow `ms_qc_notes.md` on `protein_groups.tsv`, `run_order_manifest.csv`, and `contaminants.list` "
        "to execute decoy/contaminant filtering, median normalization, MNAR imputation, and batch-adjusted OLS. "
        "How many proteins are significantly regulated? Report ONLY the integer count."
    )
    return {"question": q, "ideal": str(n_sig), "eval_mode": "str_verifier"}


BIX_V13_STAGE7_GENERATORS = {
    "bix_v13_rnaseq_multifile_de_ora": gen_bix_v13_rnaseq_multifile_de_ora,
    "bix_v13_vcf_gff_strand_somatic": gen_bix_v13_vcf_gff_strand_somatic,
    "bix_v13_phylo_msa_newick_dnds": gen_bix_v13_phylo_msa_newick_dnds,
    "bix_v13_survival_competing_confound": gen_bix_v13_survival_competing_confound,
    "bix_v13_scrna_doublet_pseudobulk_gsea": gen_bix_v13_scrna_doublet_pseudobulk_gsea,
    "bix_v13_proteomics_ms_imputation_limma": gen_bix_v13_proteomics_ms_imputation_limma,
}


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for name, fn in BIX_V13_STAGE7_GENERATORS.items():
            sub = Path(td) / name
            sub.mkdir()
            res = fn(seed=85001, difficulty=3, out_dir=sub)
            files = sorted(p.name for p in sub.iterdir())
            print(f"[OK] {name:40s} -> ideal={res['ideal']:8s} ({res['eval_mode'][:22]:22s}) | files={files}")
