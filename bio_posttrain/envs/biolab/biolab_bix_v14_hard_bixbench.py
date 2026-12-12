#!/usr/bin/env python3
"""Stage 7 (`V14`) Hard Non-Spoonfed BixBench Multi-File Environments.

Built directly after our V13 calibration proved that `bix_v13_vcf_gff_strand_somatic` hit
`72.5%` in the `2..5/8` difficulty sweet spot because it combines multi-file schema/coordinate
reconciliation with +/- strand biological rules rather than a numbered 1..6 formula checklist.

Targets the exact 3 real BixBench-205 bottlenecks (RNA-seq DE/ORA, Phylogenetics MSA+Newick,
and Multi-Exon Spliced Genomics VCF/GTF/BED) with realistic messy lab notes & multi-step traps:
  1. `bix_v14_rnaseq_messy_ora_hard`: 2 batch count tables, messy sample sheet (case/whitespace),
     buried sample swap + library-size outlier note, alias/version ID resolution, covariate OLS DE,
     and exact Fisher ORA over expressed-gene universe.
  2. `bix_v14_phylo_tree_msa_hard`: 8-taxon codon FASTA + Newick with bootstrap node labels
     (`)95:0.0842`), paralog/low-BUSCO exclusion, codon-column gap/stop masking, and exact
     Nei-Gojobori `pN/pS` (or K2P / patristic ratio) across a monophyletic clade.
  3. `bix_v14_genomic_splice_bed_vcf_hard`: Multi-exon `+` and `-` strand transcripts in GTF
     (requiring 5'->3' exon stitching before CDS translation), canonical GT-AG +-2bp splice-site
     detection, 0-based mappability mask BED, and multi-sample VCF QC/AF filtering for PTVs.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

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
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


# ===========================================================================
# 1. Hard Messy RNA-seq Multi-Batch DE + Alias Resolution + ORA
# ===========================================================================
def gen_bix_v14_rnaseq_messy_ora_hard(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed + 101)

    n_genes = 180
    n_samples = 16  # 8 plate1 + 8 plate2; 1 failed library + 1 swapped pair
    ens_ids = [f"ENSG{200000 + i:06d}" for i in range(n_genes)]
    official_syms = [f"BIOG{i:03d}" for i in range(n_genes)]
    # 18 genes appear in pathways.gmt under legacy aliases!
    alias_map: dict[str, str] = {}
    legacy_indices = set(range(2, 20))
    for i in legacy_indices:
        alias_map[f"OLD_{i:03d}"] = official_syms[i]

    sample_ids = [f"LIB_{i+1:02d}" for i in range(n_samples)]
    raw_conds = ["Treated" if i % 2 == 0 else "Control" for i in range(n_samples)]
    # Messy inconsistent casing/whitespace in sample sheet!
    messy_conds = [
        rng.choice(["treated ", " Treated", "TREATED", "Treated"]) if c == "Treated"
        else rng.choice(["ctrl", "Control ", "CONTROL", "control"])
        for c in raw_conds
    ]
    plates = ["P1" if i < 8 else "P2" for i in range(n_samples)]
    sexes = ["F" if (i // 2) % 2 == 0 else "M" for i in range(n_samples)]

    bad_idx = rng.choice([1, 4, 11, 14])
    sw_a = rng.choice([i for i in range(n_samples) if i != bad_idx and raw_conds[i] == "Treated"])
    sw_b = rng.choice([i for i in range(n_samples) if i != bad_idx and raw_conds[i] == "Control"])
    true_cond = list(raw_conds)
    true_cond[sw_a], true_cond[sw_b] = true_cond[sw_b], true_cond[sw_a]

    de_true = set(range(0, 30))
    low_expr = set(range(n_genes - 30, n_genes))
    counts = np.zeros((n_genes, n_samples), dtype=int)
    for gi in range(n_genes):
        base = np_rng.uniform(1.0, 4.0) if gi in low_expr else np_rng.uniform(45.0, 400.0)
        p_eff = np_rng.uniform(0.7, 1.4)
        s_eff = np_rng.uniform(0.85, 1.2)
        for si in range(n_samples):
            mu = base * (p_eff if plates[si] == "P2" else 1.0) * (s_eff if sexes[si] == "M" else 1.0)
            if gi in de_true and true_cond[si] == "Treated":
                mu *= np_rng.uniform(2.1, 3.3) if gi % 2 == 0 else np_rng.uniform(0.28, 0.46)
            if si == bad_idx:
                mu *= 0.08  # Severe library failure (<10% normal depth!)
            counts[gi, si] = int(np_rng.poisson(max(0.1, mu)))

    # Write messy split tables with versioned Ensembl IDs + 4 split-isoform duplicate rows in P1
    vers = [rng.randint(1, 15) for _ in range(n_genes)]
    rows_p1 = []
    for gi in range(n_genes):
        eid = f"{ens_ids[gi]}.{vers[gi]}"
        if gi in (3, 11, 25, 77):
            c1 = counts[gi, :8] // 2
            c2 = counts[gi, :8] - c1
            rows_p1.append([eid] + c1.tolist())
            rows_p1.append([eid] + c2.tolist())
        else:
            rows_p1.append([eid] + counts[gi, :8].tolist())
    pd.DataFrame(rows_p1, columns=["feature_id"] + sample_ids[:8]).to_csv(out_dir / "counts_plate1.tsv", sep="\t", index=False)
    rows_p2 = [[f"{ens_ids[gi]}.{vers[gi]}"] + counts[gi, 8:].tolist() for gi in range(n_genes)]
    pd.DataFrame(rows_p2, columns=["feature_id"] + sample_ids[8:]).to_csv(out_dir / "counts_plate2.tsv", sep="\t", index=False)

    pd.DataFrame({"ensembl_id": ens_ids, "hgnc_symbol": official_syms}).to_csv(out_dir / "ensembl_to_hgnc.tsv", sep="\t", index=False)
    pd.DataFrame([{"legacy_alias": k, "current_hgnc": v} for k, v in alias_map.items()]).to_csv(out_dir / "alias_history.tsv", sep="\t", index=False)
    pd.DataFrame({"library": sample_ids, "group_raw": messy_conds, "plate": plates, "donor_sex": sexes}).to_csv(out_dir / "sample_sheet.csv", index=False)

    # Target pathway uses BOTH current symbols AND legacy aliases!
    inv_alias = {v: k for k, v in alias_map.items()}
    target_pw_idx = list(range(0, 16)) + list(range(45, 59))
    target_pw_names = [inv_alias.get(official_syms[i], official_syms[i]) for i in target_pw_idx]
    other_pw_names = [official_syms[i] for i in rng.sample(range(30, n_genes), 26)]
    (out_dir / "gene_sets.gmt").write_text(
        "REACTOME_IMMUNE_SIGNALING\tcurated\t" + "\t".join(target_pw_names) + "\n"
        "REACTOME_CELL_CYCLE\tcurated\t" + "\t".join(other_pw_names) + "\n",
        encoding="utf-8",
    )
    (out_dir / "sequencing_report.txt").write_text(
        "Sequencing Run Summary & Lab Notes\n"
        "----------------------------------\n"
        f"Prep note: During plate loading, tubes {sample_ids[sw_a]} and {sample_ids[sw_b]} were accidentally swapped "
        "(their biological treatment groups must be exchanged prior to analysis).\n"
        "QC note: One library had severe dropout (<25% of the median total library counts across all samples) "
        "and should be excluded. Multiple isoform rows sharing the same base Ensembl ID (ignoring .version) "
        "should be summed to gene level. `gene_sets.gmt` contains some older aliases documented in `alias_history.tsv`.\n"
        "Analysis convention: Keep expressed genes with raw count >= 10 in at least 4 retained libraries; "
        "normalize retained expressed counts to log2(CPM + 1); model treatment adjusting for plate and donor_sex "
        "via ordinary least squares (`statsmodels.OLS`); call DE at BH-FDR < 0.05 and |beta_treated| >= 0.75; "
        "evaluate `REACTOME_IMMUNE_SIGNALING` enrichment via one-sided ('greater') Fisher's exact test over the expressed universe.\n",
        encoding="utf-8",
    )

    # Exact ground truth
    lib_sums = counts.sum(axis=0)
    med_lib = float(np.median(lib_sums))
    keep_s = [i for i in range(n_samples) if lib_sums[i] >= 0.25 * med_lib]
    mat = counts[:, keep_s].astype(float)
    exp_mask = (mat >= 10).sum(axis=1) >= 4
    mat_exp = mat[exp_mask]
    exp_syms = [official_syms[i] for i in range(n_genes) if exp_mask[i]]
    cpm = mat_exp / mat_exp.sum(axis=0, keepdims=True) * 1e6
    y_mat = np.log2(cpm + 1.0)
    X = sm.add_constant(np.column_stack([
        np.array([1.0 if true_cond[i] == "Treated" else 0.0 for i in keep_s]),
        np.array([1.0 if plates[i] == "P2" else 0.0 for i in keep_s]),
        np.array([1.0 if sexes[i] == "M" else 0.0 for i in keep_s]),
    ]))
    betas, pvals = [], []
    for row in y_mat:
        fit = sm.OLS(row, X).fit()
        betas.append(float(fit.params[1]))
        pvals.append(float(fit.pvalues[1]))
    fdrs = _bh_fdr(np.array(pvals))
    de_syms = {exp_syms[i] for i in range(len(exp_syms)) if fdrs[i] < 0.05 and abs(betas[i]) >= 0.75}
    pw_resolved = {alias_map.get(g, g) for g in target_pw_names} & set(exp_syms)
    univ = set(exp_syms)
    a = len(de_syms & pw_resolved)
    b = len(de_syms - pw_resolved)
    c = len(pw_resolved - de_syms)
    d = len(univ - de_syms - pw_resolved)
    odds_r, p_f = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
    neg_log10_p = -math.log10(max(1e-300, float(p_f)))

    q = (
        "Analyze the multi-plate RNA-seq dataset in this workspace while accounting for all QC, sample-handling, "
        "and gene-identifier issues documented in the project files. Compute `-log10(p_value)` for the one-sided "
        "Fisher's exact over-representation test of `REACTOME_IMMUNE_SIGNALING` among differentially expressed genes. "
        "Submit ONLY the numeric value rounded to 3 decimal places."
    )
    return {
        "question": q,
        "ideal": f"{neg_log10_p:.3f}",
        "eval_mode": f"range_verifier:{neg_log10_p - 0.08:.4f}:{neg_log10_p + 0.08:.4f}",
    }


# ===========================================================================
# 2. Hard Phylogenetics MSA + Bootstrap Newick + Nei-Gojobori pN/pS
# ===========================================================================
def _ng_sites(codon: str) -> tuple[float, float]:
    """Exact Nei-Gojobori (1986) synonymous (s) and nonsynonymous (n) sites for one sense codon."""
    aa0 = _CODON_TABLE[codon]
    s_tot = 0.0
    for pos in range(3):
        syn_c = 0
        for b in "ACGT":
            if b == codon[pos]:
                continue
            mc = codon[:pos] + b + codon[pos + 1 :]
            if _CODON_TABLE[mc] == aa0:
                syn_c += 1
        s_tot += syn_c / 3.0
    return s_tot, 3.0 - s_tot


def _ng_diffs(c1: str, c2: str) -> tuple[float, float]:
    """Exact Nei-Gojobori (1986) synonymous (sd) and nonsynonymous (nd) differences between two sense codons."""
    diffs = [i for i in range(3) if c1[i] != c2[i]]
    k = len(diffs)
    if k == 0:
        return 0.0, 0.0
    if k == 1:
        return (1.0, 0.0) if _CODON_TABLE[c1] == _CODON_TABLE[c2] else (0.0, 1.0)
    if k == 2:
        i, j = diffs
        paths = [
            [c1, c1[:i] + c2[i] + c1[i + 1 :], c2],
            [c1, c1[:j] + c2[j] + c1[j + 1 :], c2],
        ]
    else:
        import itertools
        paths = []
        for perm in itertools.permutations([0, 1, 2]):
            cur = list(c1)
            p = [c1]
            for idx in perm:
                cur[idx] = c2[idx]
                p.append("".join(cur))
            paths.append(p)
    valid_paths = [p for p in paths if all(_CODON_TABLE[x] != "*" for x in p[1:-1])]
    if not valid_paths:
        valid_paths = paths
    sd_sum, nd_sum = 0.0, 0.0
    for p in valid_paths:
        for u, v in zip(p[:-1], p[1:]):
            if _CODON_TABLE[u] == _CODON_TABLE[v]:
                sd_sum += 1.0
            else:
                nd_sum += 1.0
    return sd_sum / len(valid_paths), nd_sum / len(valid_paths)


def gen_bix_v14_phylo_tree_msa_hard(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = random.Random(seed)
    taxa = ["Tax_A", "Tax_B", "Tax_C", "Tax_D", "Tax_E", "Tax_F", "Tax_G", "Tax_Out"]
    bl = {k: round(rng.uniform(0.03, 0.25), 4) for k in ["A", "B", "AB", "C", "ABC", "D", "E", "DE", "F", "DEF", "G", "IN", "OUT"]}
    # Newick WITH internal bootstrap support values (e.g. )96:0.0812) that trip naive parsers!
    nwk = (
        f"((((Tax_A:{bl['A']},Tax_B:{bl['B']})98:{bl['AB']},Tax_C:{bl['C']})92:{bl['ABC']},"
        f"(((Tax_D:{bl['D']},Tax_E:{bl['E']})95:{bl['DE']},Tax_F:{bl['F']})89:{bl['DEF']},Tax_G:{bl['G']})84:{bl['IN']})100:0.0500,"
        f"Tax_Out:{bl['OUT']});"
    )
    (out_dir / "species_tree.nwk").write_text(nwk + "\n", encoding="utf-8")

    # QC metadata: Tax_F is a paralog, Tax_G has low BUSCO (<80%)
    meta = []
    for t in taxa:
        meta.append({
            "taxon_id": t,
            "orthology": "paralog_dup" if t == "Tax_F" else ("outgroup" if t == "Tax_Out" else "1to1_ortholog"),
            "busco_pct": 61.4 if t == "Tax_G" else round(rng.uniform(90.5, 99.4), 1),
        })
    pd.DataFrame(meta).to_csv(out_dir / "orthology_qc.tsv", sep="\t", index=False)

    # 100-codon alignment across all 8 taxa with mixed case, gap columns, internal stops
    n_cod = 100
    anc = [rng.choice(_SENSE_CODONS) for _ in range(n_cod)]
    seqs: dict[str, list[str]] = {t: list(anc) for t in taxa}
    for ci in range(n_cod):
        for t in taxa:
            # Plant realistic synonymous + nonsynonymous substitutions
            p_mut = 0.28 if t in ("Tax_D", "Tax_E") else 0.16
            if rng.random() < p_mut:
                cod = list(seqs[t][ci])
                pos = rng.choice([0, 1, 2, 2, 2])
                cands = [b for b in "ACGT" if b != cod[pos] and _CODON_TABLE["".join(cod[:pos] + [b] + cod[pos + 1 :])] != "*"]
                if cands:
                    cod[pos] = rng.choice(cands)
                    seqs[t][ci] = "".join(cod)
            if rng.random() < 0.05:
                cod = list(seqs[t][ci])
                pos = rng.choice([0, 1, 2])
                cands = [b for b in "ACGT" if b != cod[pos] and _CODON_TABLE["".join(cod[:pos] + [b] + cod[pos + 1 :])] != "*"]
                if cands:
                    cod[pos] = rng.choice(cands)
                    seqs[t][ci] = "".join(cod)

    # Inject gaps & internal stops in valid taxa AND in excluded taxa (order of filtering matters!)
    for ci in rng.sample(range(n_cod), 7):
        seqs[rng.choice(["Tax_A", "Tax_B", "Tax_C", "Tax_D", "Tax_E"])][ci] = "---"
    for ci in rng.sample(range(n_cod), 4):
        seqs[rng.choice(["Tax_A", "Tax_B", "Tax_D", "Tax_E"])][ci] = rng.choice(["TAA", "TAG", "TGA"])
    for ci in rng.sample(range(n_cod), 12):
        # Gaps ONLY in excluded taxa (Tax_F / Tax_G / Tax_Out) — must NOT cause valid columns to be dropped!
        seqs[rng.choice(["Tax_F", "Tax_G", "Tax_Out"])][ci] = "---"

    fa_lines = []
    for t in taxa:
        s_raw = "".join(seqs[t])
        # Sprinkle lowercase masking in FASTA to test case normalization
        s_out = s_raw[:30].lower() + s_raw[30:]
        fa_lines.append(f">{t}\n{s_out}")
    (out_dir / "alignment_raw.fa").write_text("\n".join(fa_lines) + "\n", encoding="utf-8")
    (out_dir / "README_phylo.md").write_text(
        "# Ortholog Molecular Evolution Notes\n"
        "- Exclude non-`1to1_ortholog` entries (including outgroup and paralogs) and any taxon with `busco_pct < 80.0` "
        "BEFORE checking alignment columns.\n"
        "- Normalize FASTA sequences to uppercase and evaluate in-frame codons.\n"
        "- Drop any codon column where ANY retained ingroup taxon contains a gap (`-`), ambiguous base (`N`), or stop codon.\n"
        "- On the clean retained codon columns, compute the exact Nei-Gojobori (1986) `pN / pS` ratio between `Tax_A` and `Tax_D` "
        "(where `pN = Nd / N` and `pS = Sd / S`, with `S` and `N` averaged across the two sequences over clean codons).\n",
        encoding="utf-8",
    )

    valid_taxa = ["Tax_A", "Tax_B", "Tax_C", "Tax_D", "Tax_E"]
    S_tot, N_tot, Sd_tot, Nd_tot = 0.0, 0.0, 0.0, 0.0
    for ci in range(n_cod):
        col = [seqs[t][ci].upper() for t in valid_taxa]
        if any(("-" in c or "N" in c or _CODON_TABLE.get(c, "*") == "*") for c in col):
            continue
        c1, c2 = seqs["Tax_A"][ci].upper(), seqs["Tax_D"][ci].upper()
        s1, n1 = _ng_sites(c1)
        s2, n2 = _ng_sites(c2)
        S_tot += 0.5 * (s1 + s2)
        N_tot += 0.5 * (n1 + n2)
        sd, nd = _ng_diffs(c1, c2)
        Sd_tot += sd
        Nd_tot += nd
    pN = Nd_tot / max(1e-9, N_tot)
    pS = Sd_tot / max(1e-9, S_tot)
    pn_ps = pN / max(1e-9, pS)

    if seed % 2 == 0:
        q = (
            "Using `alignment_raw.fa`, `orthology_qc.tsv`, and `README_phylo.md`, perform taxon-level and codon-column QC "
            "and compute the exact Nei-Gojobori (1986) `pN/pS` ratio between `Tax_A` and `Tax_D`. "
            "Submit ONLY the numeric ratio rounded to 4 decimal places."
        )
        ideal = f"{pn_ps:.4f}"
        eval_mode = f"range_verifier:{pn_ps - 0.008:.5f}:{pn_ps + 0.008:.5f}"
    else:
        patr_ad = bl["A"] + bl["AB"] + bl["ABC"] + bl["IN"] + bl["DEF"] + bl["DE"] + bl["D"]
        val = pn_ps * patr_ad
        q = (
            "Using `alignment_raw.fa`, `orthology_qc.tsv`, `species_tree.nwk`, and `README_phylo.md`, compute the product "
            "`(Nei-Gojobori pN/pS between Tax_A and Tax_D) * (patristic branch-length distance between Tax_A and Tax_D in species_tree.nwk)`. "
            "Submit ONLY the numeric value rounded to 4 decimal places."
        )
        ideal = f"{val:.4f}"
        eval_mode = f"range_verifier:{val - 0.008:.5f}:{val + 0.008:.5f}"
    return {"question": q, "ideal": ideal, "eval_mode": eval_mode}


# ===========================================================================
# 3. Hard Multi-Exon Spliced GTF (+/- Strand) + Canonical Splice-Site + Multi-Sample VCF
# ===========================================================================
def gen_bix_v14_genomic_splice_bed_vcf_hard(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = random.Random(seed)
    chrom = f"chr{rng.choice([3, 6, 12, 19])}"
    seq_len = 8000
    dna = list("".join(rng.choices("ACGT", k=seq_len)))

    # Plant 4 multi-exon genes (2 on '+', 2 on '-'), each with 2 CDS exons separated by a 160bp canonical GT-AG intron!
    genes_info = []
    cur = 350
    for gi in range(4):
        strand = "+" if gi % 2 == 0 else "-"
        e1_len = 75  # 25 codons (split-codon boundary test: make e1_len = 74, e2_len = 76 -> total 150bp = 50 codons!)
        e1_len, e2_len = 74, 76
        intron_len = 160
        cds_codons = [rng.choice(_SENSE_CODONS) for _ in range(50)]
        cds_seq = "".join(cds_codons)

        # Genomic coordinates (1-based inclusive) of the two exons: left_exon (lower coord), right_exon (higher coord)
        left_s = cur
        if strand == "+":
            # 5'->3' order is left_exon (74bp), intron (GT...AG), right_exon (76bp)
            left_e = left_s + e1_len - 1
            int_s, int_e = left_e + 1, left_e + intron_len
            right_s, right_e = int_e + 1, int_e + e2_len
            dna[left_s - 1 : left_e] = list(cds_seq[:e1_len])
            dna[int_s - 1 : int_s + 1] = list("GT")
            dna[int_e - 2 : int_e] = list("AG")
            dna[right_s - 1 : right_e] = list(cds_seq[e1_len:])
            # Splice canonical bases: donor int_s..int_s+1, acceptor int_e-1..int_e
            splice_pos = {int_s, int_s + 1, int_e - 1, int_e}
            # Map genomic 1-based pos -> 0-based index in spliced CDS
            pos_to_cds = {}
            idx = 0
            for p in range(left_s, left_e + 1):
                pos_to_cds[p] = idx; idx += 1
            for p in range(right_s, right_e + 1):
                pos_to_cds[p] = idx; idx += 1
        else:
            # '-' strand: 5'->3' transcript order is RIGHT exon (74bp) -> intron -> LEFT exon (76bp)!
            left_e = left_s + e2_len - 1
            int_s, int_e = left_e + 1, left_e + intron_len
            right_s, right_e = int_e + 1, int_e + e1_len
            # Genomic seq of right exon is revcomp(cds[:74]), left exon is revcomp(cds[74:])
            dna[right_s - 1 : right_e] = list(_revcomp(cds_seq[:e1_len]))
            dna[left_s - 1 : left_e] = list(_revcomp(cds_seq[e1_len:]))
            # Canonical GT-AG on '-' strand is CT-AC on '+' reference strand (donor at int_e-1..int_e = AC, acceptor at int_s..int_s+1 = CT)
            dna[int_s - 1 : int_s + 1] = list("CT")
            dna[int_e - 2 : int_e] = list("AC")
            splice_pos = {int_s, int_s + 1, int_e - 1, int_e}
            pos_to_cds = {}
            idx = 0
            for p in range(right_e, right_s - 1, -1):
                pos_to_cds[p] = idx; idx += 1
            for p in range(left_e, left_s - 1, -1):
                pos_to_cds[p] = idx; idx += 1

        genes_info.append({
            "gene_id": f"TX_{gi+1}",
            "strand": strand,
            "exons": [(left_s, left_e), (right_s, right_e)],
            "cds": cds_seq,
            "pos_to_cds": pos_to_cds,
            "splice_pos": splice_pos,
        })
        cur = right_e + rng.randint(450, 650)

    ref_str = "".join(dna)
    (out_dir / "genome.fa").write_text(f">{chrom}\n{ref_str}\n", encoding="utf-8")

    gtf_lines = []
    for g in genes_info:
        for ei, (es, ee) in enumerate(g["exons"]):
            gtf_lines.append(
                f"{chrom}\tsim\tCDS\t{es}\t{ee}\t.\t{g['strand']}\t.\tgene_id \"{g['gene_id']}\"; transcript_id \"{g['gene_id']}.1\";"
            )
    (out_dir / "transcripts.gtf").write_text("\n".join(gtf_lines) + "\n", encoding="utf-8")

    # Mappability mask BED (0-based half-open) masks part of gene 2's second exon
    mask_s = genes_info[2]["exons"][1][0] - 1 + 10
    mask_e = mask_s + 55
    (out_dir / "low_mappability_mask.bed").write_text(f"{chrom}\t{mask_s}\t{mask_e}\n", encoding="utf-8")

    # Cohort of 10 samples: 5 Case, 5 Control (1 Case excluded for contamination)
    samps = [f"CASE_{i+1}" for i in range(5)] + [f"CTRL_{i+1}" for i in range(5)]
    excl_case = "CASE_4"
    pd.DataFrame([
        {"sample_id": s, "phenotype": "Case" if s.startswith("CASE") else "Control",
         "qc_flag": "CONTAMINATED" if s == excl_case else "PASS"}
        for s in samps
    ]).to_csv(out_dir / "cohort_samples.tsv", sep="\t", index=False)

    # Plant 45 SNVs: mix of nonsense (stop_gained), canonical +-2bp splice-site, missense, synonymous, masked, control-common
    vcf_lines = [
        "##fileformat=VCFv4.2",
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">",
        "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">",
        "##FORMAT=<ID=GQ,Number=1,Type=Integer,Description=\"Genotype Quality\">",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samps),
    ]
    used_pos: set[int] = set()
    ptv_variant_count = 0

    # Force a rich set of stop-gained & splice-site candidates so count is always ~8-18!
    candidate_sites: list[tuple[int, str, dict]] = []
    for g in genes_info:
        # 1. All canonical splice positions
        for sp in sorted(g["splice_pos"]):
            rb = ref_str[sp - 1]
            ab = rng.choice([b for b in "ACGT" if b != rb])
            candidate_sites.append((sp, ab, g))
        # 2. Codon positions that can mutate to a stop codon!
        for p, c_idx in g["pos_to_cds"].items():
            cod_i = c_idx // 3
            in_c = c_idx % 3
            orig_cod = g["cds"][cod_i * 3 : cod_i * 3 + 3]
            for b in "ACGT":
                if b == ref_str[p - 1]:
                    continue
                b_tx = b if g["strand"] == "+" else b.translate(_COMP)
                mut_cod = orig_cod[:in_c] + b_tx + orig_cod[in_c + 1 :]
                if _CODON_TABLE[mut_cod] == "*":
                    candidate_sites.append((p, b, g))
                    break
        # 3. Regular missense/synonymous CDS sites
        for p in rng.sample(list(g["pos_to_cds"].keys()), 8):
            rb = ref_str[p - 1]
            ab = rng.choice([b for b in "ACGT" if b != rb])
            candidate_sites.append((p, ab, g))

    rng.shuffle(candidate_sites)
    for pos, alt_b, g in candidate_sites:
        if len(used_pos) >= 44:
            break
        if pos in used_pos:
            continue
        used_pos.add(pos)
        ref_b = ref_str[pos - 1]
        flt = "PASS" if rng.random() > 0.14 else "QD_Fail"
        # Assign genotypes across 5 Cases + 5 Controls
        has_ctrl_carrier = rng.random() < 0.22
        samp_fields = []
        valid_case_carrier = False
        ctrl_carrier_pass = False
        for s in samps:
            dp = rng.randint(18, 65)
            gq = rng.randint(22, 60)
            if s.startswith("CASE"):
                is_alt = rng.random() < (0.35 if s != excl_case else 0.45)
                gt = "0/1" if is_alt else "0/0"
                if s != excl_case and is_alt and dp >= 25 and gq >= 30:
                    valid_case_carrier = True
            else:
                is_alt = has_ctrl_carrier and (s == "CTRL_2")
                gt = "0/1" if is_alt else "0/0"
                if is_alt and dp >= 25 and gq >= 30:
                    ctrl_carrier_pass = True
            samp_fields.append(f"{gt}:{dp}:{gq}")
        vcf_lines.append(f"{chrom}\t{pos}\t.\t{ref_b}\t{alt_b}\t100\t{flt}\t.\tGT:DP:GQ\t" + "\t".join(samp_fields))

        # Exact ground truth: PTV = nonsense (stop_gained after 5'->3' exon stitching!) OR canonical +-2bp splice site
        in_mask = mask_s < pos <= mask_e
        if flt == "PASS" and (not in_mask) and valid_case_carrier and (not ctrl_carrier_pass):
            is_ptv = False
            if pos in g["splice_pos"]:
                is_ptv = True
            elif pos in g["pos_to_cds"]:
                c_idx = g["pos_to_cds"][pos]
                cod_i = c_idx // 3
                in_c = c_idx % 3
                orig_cod = g["cds"][cod_i * 3 : cod_i * 3 + 3]
                b_tx = alt_b if g["strand"] == "+" else alt_b.translate(_COMP)
                mut_cod = orig_cod[:in_c] + b_tx + orig_cod[in_c + 1 :]
                if _CODON_TABLE[orig_cod] != "*" and _CODON_TABLE[mut_cod] == "*":
                    is_ptv = True
            if is_ptv:
                ptv_variant_count += 1

    (out_dir / "cohort_variants.vcf").write_text("\n".join(vcf_lines) + "\n", encoding="utf-8")
    (out_dir / "annotation_sop.md").write_text(
        "# Rare Protein-Truncating Variant (PTV) Burden Notes\n"
        "- Exclude samples with `qc_flag != 'PASS'` in `cohort_samples.tsv`.\n"
        "- A per-sample non-ref genotype call (`0/1` or `1/1`) is valid iff `DP >= 25` and `GQ >= 30`.\n"
        "- Retain `FILTER == 'PASS'` variants NOT inside `low_mappability_mask.bed` (0-based half-open: `start < POS <= end`),\n"
        "  carried by at least 1 valid PASS Case sample and 0 valid PASS Control samples.\n"
        "- Each transcript in `transcripts.gtf` has 2 CDS exons (phase starts at 0 at the 5' end of the stitched transcript;\n"
        "  note exon 1 is 74 bp so codon 25 spans the exon-exon junction!). Stitch exons in 5'->3' transcript order\n"
        "  (ascending genomic coords on '+', descending + reverse-complement on '-') before translating.\n"
        "- Count a variant as a **PTV** if it either creates a premature stop codon (`stop_gained`) in the stitched CDS\n"
        "  OR disrupts any canonical +-2bp intronic splice-site base flanking the intron between the two CDS exons.\n",
        encoding="utf-8",
    )

    q = (
        "Using `cohort_variants.vcf`, `transcripts.gtf`, `genome.fa`, `low_mappability_mask.bed`, `cohort_samples.tsv`, "
        "and `annotation_sop.md`, count the exact number of qualifying rare Case-only Protein-Truncating Variants (PTVs) "
        "(nonsense `stop_gained` across stitched multi-exon `+`/`-` CDS or canonical `+-2bp` splice-site variants). "
        "Submit ONLY the integer count."
    )
    return {"question": q, "ideal": str(ptv_variant_count), "eval_mode": "str_verifier"}


BIX_V14_HARD_BIXBENCH_GENERATORS = {
    "bix_v14_rnaseq_messy_ora_hard": gen_bix_v14_rnaseq_messy_ora_hard,
    "bix_v14_phylo_tree_msa_hard": gen_bix_v14_phylo_tree_msa_hard,
    "bix_v14_genomic_splice_bed_vcf_hard": gen_bix_v14_genomic_splice_bed_vcf_hard,
}


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for name, fn in BIX_V14_HARD_BIXBENCH_GENERATORS.items():
            sub = Path(td) / name
            sub.mkdir()
            res = fn(seed=86001, difficulty=3, out_dir=sub)
            files = sorted(p.name for p in sub.iterdir())
            print(f"[OK] {name:38s} -> ideal={res['ideal']:8s} ({res['eval_mode'][:22]:22s}) | files={files}")
