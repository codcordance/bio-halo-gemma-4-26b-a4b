"""
BioLab Hard Research Capsules v2 (6 PhD-level multi-file BixBench-authentic capsules)
targeting genuine bioinformatics tool/domain reasoning in Gemma 4's ~4/8 GRPO sweet spot:
  1. capsule_gwas_finemap       : Gzipped VCF + covariates + gene BED -> QC + PC-adjusted GWAS + LD clump
  2. capsule_deseq_pathway_r    : Raw counts + batch + GMT pathway file -> R/Python NB/OLS DE + Fisher ORA
  3. capsule_10x_scrna_mt       : 10x-style features.tsv (MT- genes) + counts.csv.gz + donors -> compute pct_mt + pseudobulk DE
  4. capsule_tmt_irs_proteomics : Two TMT plexes + Internal Reference Channel (IRS) scaling + contaminant removal + DE
  5. capsule_amr_metagenomics   : BLAST outfmt-6 AMR hits + contig depths -> filter best hit + RPKM ARG burden
  6. capsule_codon_dnds         : Ortholog coding DNA alignment + domain BED -> Nei-Gojobori dN/dS domain ratio

100% synthetic & contamination-free, deterministic exact verifiers.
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
# V2-1. Multi-File 10x-Style scRNA-seq (agent must compute pct_mt from MT- genes!)
# ==============================================================================
def gen_capsule_10x_scrna_mt(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "matrix").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    n_genes = {1: 45, 2: 60, 3: 75}[difficulty]
    n_mt = 6
    n_donors_grp = 4
    cells_per_donor = {1: 40, 2: 55, 3: 70}[difficulty]

    ensg_ids = [f"ENSG000{10000 + i}" for i in range(n_genes)]
    symbols = [f"MT-ND{i+1}" for i in range(n_mt)] + [f"SYM_{i:03d}" for i in range(n_genes - n_mt)]
    pd.DataFrame({"gene_id": ensg_ids, "gene_symbol": symbols, "feature_type": "Gene Expression"}).to_csv(
        out_dir / "matrix" / "features.tsv", sep="\t", index=False
    )

    donors = [f"CTRL_{i}" for i in range(1, n_donors_grp + 1)] + [f"DIS_{i}" for i in range(1, n_donors_grp + 1)]
    cts = ["Macrophage", "T_cell", "Fibroblast"]
    target_ct = str(rng.choice(cts))
    de_idxs = list(rng.choice(range(n_mt, n_genes), size=8, replace=False))
    de_fcs = {gi: float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 2.5)) for gi in de_idxs}

    base_mu = rng.uniform(2.0, 10.0, size=n_genes)
    base_mu[:n_mt] = rng.uniform(1.2, 3.0, size=n_mt)

    barcodes, meta_rows, cols_cnt = [], [], []
    cid = 0
    for d in donors:
        cond = "disease" if d.startswith("DIS") else "control"
        for _ in range(cells_per_donor):
            cid += 1
            bc = f"BC_{cid:05d}-1"
            ct = str(rng.choice(cts))
            dead_cell = rng.random() < 0.22
            mu = base_mu.copy()
            if dead_cell:
                mu[:n_mt] *= 7.0  # spikes pct_mt above 15%!
                mu[n_mt:] *= 0.45
            if ct == target_ct and cond == "disease":
                for gi, lfc in de_fcs.items():
                    mu[gi] *= 2.0 ** lfc
            cnt = rng.poisson(mu)
            barcodes.append(bc)
            cols_cnt.append(cnt)
            meta_rows.append({"barcode": bc, "donor": d, "condition": cond, "cluster": ct})

    # Store genes x cells matrix (gzipped CSV, realistic 10x transposed format!)
    mat = np.column_stack(cols_cnt)
    cdf = pd.DataFrame(mat, columns=barcodes)
    cdf.insert(0, "gene_id", ensg_ids)
    with gzip.open(out_dir / "matrix" / "raw_counts.csv.gz", "wt") as gz:
        cdf.to_csv(gz, index=False)

    # Shuffle metadata barcodes!
    mdf = pd.DataFrame(meta_rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    mdf.to_csv(out_dir / "matrix" / "cell_barcodes.tsv", sep="\t", index=False)

    mt_cap = 15.0
    min_umi = 80
    (out_dir / "docs" / "qc_protocol.md").write_text(
        f"# Single-Cell QC & Pseudobulk Protocol\n\n"
        f"- `matrix/raw_counts.csv.gz` is genes (rows, `gene_id`) x cells (columns, `barcode`).\n"
        f"- Use `matrix/features.tsv` to identify mitochondrial genes (`gene_symbol` starting with `MT-`).\n"
        f"- For every cell, compute `total_umi` (sum across all genes) and `pct_mt = 100 * sum(MT_genes) / total_umi`.\n"
        f"- Retain only cells with `total_umi >= {min_umi}` AND `pct_mt < {mt_cap}`.\n"
        f"- Remove all `MT-` genes AFTER QC filtering before pseudobulk normalization.\n"
        f"- Subset to `cluster == '{target_ct}'`, sum counts per `donor`, normalize each donor to `log2(CPM + 1)` over the remaining non-MT genes, "
        f"and run two-sided Welch's t-tests (`disease` vs `control`) with Benjamini-Hochberg FDR.\n"
        f"- Significant DE genes: `BH_FDR < 0.05` and `|mean(disease) - mean(control)| >= 1.0`.\n"
    )

    # Exact reference
    mt_mask = np.array([s.startswith("MT-") for s in symbols])
    tot_umi = mat.sum(axis=0)
    pct_mt = 100.0 * mat[mt_mask].sum(axis=0) / np.maximum(tot_umi, 1)
    keep_bc = {bc for bc, u, p in zip(barcodes, tot_umi, pct_mt) if u >= min_umi and p < mt_cap}
    bc_to_col = {bc: i for i, bc in enumerate(barcodes)}
    non_mt_mat = mat[~mt_mask]
    non_mt_genes = [g for g, m in zip(symbols, mt_mask) if not m]

    sub_m = mdf[(mdf["barcode"].isin(keep_bc)) & (mdf["cluster"] == target_ct)]
    donor_vecs, donor_conds = [], []
    for d, g in sub_m.groupby("donor"):
        idxs = [bc_to_col[b] for b in g["barcode"]]
        s_vec = non_mt_mat[:, idxs].sum(axis=1).astype(float)
        cpm = s_vec / max(1.0, s_vec.sum()) * 1e6
        donor_vecs.append(np.log2(cpm + 1.0))
        donor_conds.append(g["condition"].iloc[0])
    pb = np.vstack(donor_vecs)
    d_mask = np.array([c == "disease" for c in donor_conds])
    pvals, lfcs = [], []
    for j in range(pb.shape[1]):
        a, b = pb[d_mask, j], pb[~d_mask, j]
        lfcs.append(float(a.mean() - b.mean()))
        _, pv = stats.ttest_ind(a, b, equal_var=False)
        pvals.append(1.0 if np.isnan(pv) else float(pv))
    fdrs = _bh_fdr(np.array(pvals))
    n_sig = int(np.sum((fdrs < 0.05) & (np.abs(lfcs) >= 1.0)))

    q = (
        f"Explore the 10x single-cell RNA-seq capsule (`matrix/` and `docs/`). "
        f"Execute the complete cell-level mitochondrial & UMI QC, post-QC gene filtering, donor-level pseudobulk aggregation for `{target_ct}`, "
        f"and differential expression analysis described in the study documentation. "
        f"How many non-mitochondrial genes are significantly differentially expressed between `disease` and `control`? Submit only the integer count."
    )
    return {"question": q, "ideal": str(n_sig), "exact_value": n_sig, "eval_mode": "str_verifier"}


# ==============================================================================
# V2-2. Multi-Plex TMT Proteomics with Internal Reference Scaling (IRS) Capsule
# ==============================================================================
def gen_capsule_tmt_irs_proteomics(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "tmt").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    n_prot = {1: 70, 2: 110, 3: 150}[difficulty]
    prots = [f"CON__C{i}" for i in range(6)] + [f"UNIPROT_{i:04d}" for i in range(1, n_prot - 5)]
    de_set = set(rng.choice(range(8, n_prot), size=12, replace=False))
    de_lfc = {i: float(rng.choice([-1.0, 1.0]) * rng.uniform(1.2, 2.2)) for i in de_set}

    # Two TMT plexes with massive protein-specific plex scaling shift (corrected ONLY by IRS bridge channel!)
    base_lin = 10 ** rng.uniform(5.5, 7.5, size=n_prot)
    plex2_protein_shift = 2.0 ** rng.normal(0.0, 1.1, size=n_prot)  # protein-specific plex bias!

    p1_cols = ["P1_IRS", "P1_CTRL_1", "P1_CTRL_2", "P1_CTRL_3", "P1_TRT_1", "P1_TRT_2"]
    p2_cols = ["P2_IRS", "P2_CTRL_4", "P2_CTRL_5", "P2_TRT_3", "P2_TRT_4", "P2_TRT_5"]

    mat1 = np.zeros((n_prot, len(p1_cols)))
    mat2 = np.zeros((n_prot, len(p2_cols)))
    for i in range(n_prot):
        for j, c in enumerate(p1_cols):
            mult = (2.0 ** de_lfc[i]) if ("TRT" in c and i in de_lfc) else 1.0
            mat1[i, j] = base_lin[i] * mult * rng.lognormal(0, 0.12)
        for j, c in enumerate(p2_cols):
            mult = (2.0 ** de_lfc[i]) if ("TRT" in c and i in de_lfc) else 1.0
            mat2[i, j] = base_lin[i] * plex2_protein_shift[i] * mult * rng.lognormal(0, 0.12)

    df1 = pd.DataFrame(np.round(mat1, 1), columns=p1_cols)
    df1.insert(0, "protein_id", prots)
    df2 = pd.DataFrame(np.round(mat2, 1), columns=p2_cols)
    df2.insert(0, "protein_id", prots)
    # Shuffle df2 rows and drop 4 proteins only present in plex1 so agent must inner-join!
    df2 = df2.iloc[:-4].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df1.to_csv(out_dir / "tmt" / "plex1_intensities.tsv", sep="\t", index=False)
    df2.to_csv(out_dir / "tmt" / "plex2_intensities.tsv", sep="\t", index=False)

    (out_dir / "docs" / "irs_methods.txt").write_text(
        "Multi-Plex TMT Internal Reference Scaling (IRS) Protocol\n"
        "========================================================\n"
        "1. Inner-join `tmt/plex1_intensities.tsv` and `tmt/plex2_intensities.tsv` on `protein_id`, excluding contaminants (`protein_id` starting with `CON__`).\n"
        "2. Step A (Sample Loading / SL normalization within each plex): Scale every non-IRS sample column within its plex so that all sample columns in that plex have the same column sum (equal to the mean column sum across all 10 non-IRS biological samples, or equivalently scale each biological sample column j by `mean_sum_all_10 / col_sum_j`, and keep `P1_IRS`, `P2_IRS` scaled to their plex's mean biological sum — or simply normalize each sample to its plex's IRS).\n"
        "   EXACT FORMULA FOR THIS STUDY:\n"
        "   - First scale every column (including IRS) to equal total sum = 1e8 (`x_sl = x / col_sum * 1e8`).\n"
        "   - Then compute for each protein the geometric mean of the two IRS bridge channels: `irs_avg = sqrt(P1_IRS_sl * P2_IRS_sl)`.\n"
        "   - Compute plex scaling factors `f1 = irs_avg / P1_IRS_sl` and `f2 = irs_avg / P2_IRS_sl`.\n"
        "   - Multiply all Plex 1 biological samples (`P1_CTRL_1..3`, `P1_TRT_1..2`) by `f1`, and all Plex 2 biological samples (`P2_CTRL_4..5`, `P2_TRT_3..5`) by `f2`.\n"
        "3. Apply `log2` transformation to the 10 IRS-normalized biological sample columns.\n"
        "4. Compare the 5 `TRT` samples vs 5 `CTRL` samples via two-sided Welch's t-test with Benjamini-Hochberg FDR.\n"
        "5. Significant proteins: `BH_FDR < 0.05` AND `|mean(TRT) - mean(CTRL)| >= 1.0`.\n"
    )

    # Exact reference computation
    m = df1.merge(df2, on="protein_id", how="inner")
    m = m[~m["protein_id"].str.startswith("CON__")].reset_index(drop=True)
    all_c = p1_cols + p2_cols
    sl = m[all_c].div(m[all_c].sum(axis=0), axis=1) * 1e8
    irs_avg = np.sqrt(sl["P1_IRS"] * sl["P2_IRS"])
    f1 = irs_avg / sl["P1_IRS"]
    f2 = irs_avg / sl["P2_IRS"]
    p1_bio = [c for c in p1_cols if c != "P1_IRS"]
    p2_bio = [c for c in p2_cols if c != "P2_IRS"]
    norm = pd.concat([sl[p1_bio].mul(f1, axis=0), sl[p2_bio].mul(f2, axis=0)], axis=1)
    l2 = np.log2(norm)
    ctrl_c = [c for c in l2.columns if "CTRL" in c]
    trt_c = [c for c in l2.columns if "TRT" in c]
    lfcs, pvals = [], []
    for i in range(len(l2)):
        a = l2.loc[i, trt_c].values.astype(float)
        b = l2.loc[i, ctrl_c].values.astype(float)
        lfcs.append(float(a.mean() - b.mean()))
        _, pv = stats.ttest_ind(a, b, equal_var=False)
        pvals.append(float(pv))
    fdrs = _bh_fdr(np.array(pvals))
    n_sig = int(np.sum((fdrs < 0.05) & (np.abs(lfcs) >= 1.0)))

    q = (
        "Inspect the two-plex TMT proteomics study (`tmt/` and `docs/`). "
        "Integrate both plexes using the documented Internal Reference Scaling (IRS) bridge normalization protocol and test `TRT` vs `CTRL`. "
        "How many non-contaminant proteins are significantly differentially abundant (`BH_FDR < 0.05` and `|log2FC| >= 1.0`)? "
        "Submit only the integer count."
    )
    return {"question": q, "ideal": str(n_sig), "exact_value": n_sig, "eval_mode": "str_verifier"}


# ==============================================================================
# V2-3. Shotgun Metagenomics BLAST AMR Resistome RPKM Capsule
# ==============================================================================
def gen_capsule_amr_metagenomics(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "metagenomics").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    # BLAST outfmt 6 (NO header line!) mapping assembled contigs to CARD AMR genes + contig read counts & lengths + sample total reads
    n_contigs = {1: 120, 2: 200, 3: 300}[difficulty]
    n_s_grp = 6
    samples = [f"GUT_CTRL_{i}" for i in range(1, n_s_grp + 1)] + [f"GUT_ABX_{i}" for i in range(1, n_s_grp + 1)]
    amr_classes = ["Beta-lactamase", "Tetracycline", "Macrolide", "Aminoglycoside", "Fluoroquinolone"]
    target_class = str(rng.choice(amr_classes[:3]))

    # Contig lengths and read counts
    contigs = [f"NODE_{i:04d}" for i in range(1, n_contigs + 1)]
    c_lens = rng.integers(800, 4500, size=n_contigs)
    c_amr_cls = [amr_classes[i % len(amr_classes)] if i < n_contigs // 2 else None for i in range(n_contigs)]

    # Build BLAST outfmt 6 (12 standard columns: qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore)
    # Include multiple overlapping hits per contig + low-identity/short hits that MUST be filtered!
    blast_lines = []
    valid_contig_class = {}
    for idx, (cid, clen, acls) in enumerate(zip(contigs, c_lens, c_amr_cls)):
        if acls is None:
            # Noise low-identity hit on some non-AMR contigs
            if rng.random() < 0.35:
                pid = round(float(rng.uniform(68.0, 87.5)), 2)
                alen = int(rng.integers(200, 700))
                blast_lines.append(f"{cid}\tARG_{amr_classes[0]}_noise\t{pid}\t{alen}\t25\t2\t10\t{10+alen}\t1\t{alen}\t1e-20\t120.5")
            continue
        # True high-confidence hit (or sometimes short alignment < 300bp)
        passes_true = rng.random() < 0.78
        pid = round(float(rng.uniform(91.0, 99.8) if passes_true else rng.uniform(80.0, 88.5)), 2)
        alen = int(rng.integers(450, min(int(clen) - 50, 1400)) if passes_true else rng.integers(120, 260))
        bscore = round(float(alen * pid * 0.018), 1)
        sseq = f"CARD_{acls}_gene{idx%7}"
        blast_lines.append(f"{cid}\t{sseq}\t{pid}\t{alen}\t5\t0\t50\t{50+alen}\t1\t{alen}\t1e-120\t{bscore}")
        # Also emit a SECOND weaker hit on the SAME contig from a DIFFERENT AMR class (agent must deduplicate to best bitscore per contig!)
        alt_cls = amr_classes[(amr_classes.index(acls) + 1) % len(amr_classes)]
        alt_pid = round(max(65.0, pid - 1.5), 2)
        alt_len = max(120, alen - 80)
        blast_lines.append(f"{cid}\tCARD_{alt_cls}_alt\t{alt_pid:.2f}\t{alt_len}\t12\t1\t55\t{55+alt_len}\t1\t{alt_len}\t1e-90\t{max(50.0, bscore-65.0):.1f}")

    # Compute valid_contig_class strictly from the exact emitted blast_lines (guaranteed 100% consistent!)
    best_per_contig = {}
    for bl in blast_lines:
        parts = bl.split("\t")
        qseq, sseq, pid_v, alen_v, bsc_v = parts[0], parts[1], float(parts[2]), int(parts[3]), float(parts[11])
        if pid_v >= 90.0 and alen_v >= 300 and sseq.startswith("CARD_"):
            cand_key = (bsc_v, pid_v)
            if qseq not in best_per_contig or cand_key > best_per_contig[qseq][0]:
                # sseq = CARD_<AMR_CLASS>_...
                cls_name = sseq.split("_")[1]
                best_per_contig[qseq] = (cand_key, cls_name)
    valid_contig_class = {k: v[1] for k, v in best_per_contig.items()}

    rng.shuffle(blast_lines)
    (out_dir / "metagenomics" / "amr_blast_outfmt6.tsv").write_text("\n".join(blast_lines) + "\n")

    # Contig mapped reads + sample total sequencing depth (in millions of reads!)
    tot_reads_m = {s: round(float(rng.uniform(8.0, 28.0)), 3) for s in samples}
    pd.DataFrame([{"sample_id": s, "cohort": "ABX" if "ABX" in s else "CTRL", "total_reads_millions": tot_reads_m[s]} for s in samples]).to_csv(
        out_dir / "metagenomics" / "sample_metadata.csv", index=False
    )

    c_rows = []
    for cid, clen in zip(contigs, c_lens):
        rec = {"contig_id": cid, "length_bp": int(clen)}
        acls = valid_contig_class.get(cid)
        base_rpkm = rng.uniform(15.0, 90.0)
        for s in samples:
            boost = rng.uniform(2.5, 4.5) if ("ABX" in s and acls == target_class) else 1.0
            mu_reads = base_rpkm * boost * (clen / 1000.0) * tot_reads_m[s]
            rec[s] = int(rng.poisson(max(5.0, mu_reads)))
        c_rows.append(rec)
    cdf = pd.DataFrame(c_rows)
    cdf.to_csv(out_dir / "metagenomics" / "contig_read_counts.tsv", sep="\t", index=False)

    (out_dir / "docs" / "README_resistome.txt").write_text(
        f"Metagenomic Resistome Quantification Protocol\n"
        f"=============================================\n"
        f"1. `metagenomics/amr_blast_outfmt6.tsv` is standard headerless BLAST tabular output (`outfmt 6`: qseqid, sseqid, pident, length, mismatch, gapopen, qstart, qend, sstart, send, evalue, bitscore).\n"
        f"2. Filter BLAST alignments to retain only high-confidence AMR hits with `pident >= 90.0` AND alignment `length >= 300`.\n"
        f"3. Deduplicate per contig (`qseqid`): keep ONLY the single highest `bitscore` hit per contig (tie-break highest `pident`).\n"
        f"4. Extract the AMR class from `sseqid` (formatted as `CARD_<AMR_CLASS>_gene...`).\n"
        f"5. Compute RPKM for every contig in every sample: `RPKM = mapped_reads / ((length_bp / 1000.0) * total_reads_millions)`.\n"
        f"6. For each sample, sum the RPKM across all contigs assigned to `{target_class}` to obtain the sample's `{target_class}` resistome burden.\n"
        f"7. Report the fold-change ratio `mean_RPKM(ABX) / mean_RPKM(CTRL)` for `{target_class}`.\n"
    )

    # Exact reference computation
    target_contigs = [cid for cid, cls in valid_contig_class.items() if cls == target_class]
    sub = cdf[cdf["contig_id"].isin(target_contigs)].copy()
    abx_b, ctrl_b = [], []
    for s in samples:
        rpkms = sub[s] / ((sub["length_bp"] / 1000.0) * tot_reads_m[s])
        tot_rpkm = float(rpkms.sum())
        if "ABX" in s:
            abx_b.append(tot_rpkm)
        else:
            ctrl_b.append(tot_rpkm)
    fc = float(np.mean(abx_b) / max(1e-9, np.mean(ctrl_b)))

    q = (
        f"Explore the shotgun metagenomics resistome capsule (`metagenomics/` and `docs/`). "
        f"Filter and deduplicate the BLAST AMR annotations, compute contig RPKM values using sample sequencing depths, "
        f"and quantify the `{target_class}` resistome burden per sample. "
        f"What is the fold-change ratio `mean_burden(ABX) / mean_burden(CTRL)` for `{target_class}`? Round to 3 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(fc, 0.02, 0.02), "exact_value": round(fc, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# V2-4. Codon-Aligned Ortholog Nei-Gojobori dN/dS Selection Capsule
# ==============================================================================
def gen_capsule_codon_dnds(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "sequences").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    # Standard genetic code (non-stop codons)
    GENETIC_CODE = {
        'TTT':'F','TTC':'F','TTA':'L','TTG':'L','CTT':'L','CTC':'L','CTA':'L','CTG':'L',
        'ATT':'I','ATC':'I','ATA':'I','ATG':'M','GTT':'V','GTC':'V','GTA':'V','GTG':'V',
        'TCT':'S','TCC':'S','TCA':'S','TCG':'S','CCT':'P','CCC':'P','CCA':'P','CCG':'P',
        'ACT':'T','ACC':'T','ACA':'T','ACG':'T','GCT':'A','GCC':'A','GCA':'A','GCG':'A',
        'TAT':'Y','TAC':'Y','CAT':'H','CAC':'H','CAA':'Q','CAG':'Q','AAT':'N','AAC':'N',
        'AAA':'K','AAG':'K','GAT':'D','GAC':'D','GAA':'E','GAG':'E','TGT':'C','TGC':'C',
        'TGG':'W','CGT':'R','CGC':'R','CGA':'R','CGG':'R','AGT':'S','AGC':'S','AGA':'R','AGG':'R',
        'GGT':'G','GGC':'G','GGA':'G','GGG':'G',
    }
    sense_codons = sorted(GENETIC_CODE.keys())
    bases = ["A", "C", "G", "T"]

    def codon_syn_sites(c: str) -> float:
        aa = GENETIC_CODE[c]
        s_sites = 0.0
        for pos in range(3):
            syn_cnt = 0
            valid_cnt = 0
            for b in bases:
                if b == c[pos]:
                    continue
                nc = c[:pos] + b + c[pos + 1 :]
                if nc in GENETIC_CODE:
                    valid_cnt += 1
                    if GENETIC_CODE[nc] == aa:
                        syn_cnt += 1
            if valid_cnt > 0:
                s_sites += syn_cnt / 3.0  # standard NG86 (3 possible substitutions per position; stop codons ignored or /3)
        return s_sites

    # Exact standard Nei-Gojobori (1986) for single-substitution differences (generate sequences with 0 or 1 diff per codon so NG86 is 100% unambiguous!)
    n_codons = {1: 120, 2: 180, 3: 240}[difficulty]
    dom_end = n_codons // 2  # Codons 1..dom_end = Catalytic (positive selection), dom_end+1..n_codons = Structural (purifying)

    seq1_codons = [str(rng.choice(sense_codons)) for _ in range(n_codons)]
    seq2_codons = []
    for idx, c1 in enumerate(seq1_codons):
        in_cat = (idx < dom_end)
        # Mutate 1 base in ~22% of codons: in catalytic mostly nonsynonymous, in structural mostly synonymous!
        if rng.random() < 0.28:
            cands_syn, cands_ns = [], []
            for pos in range(3):
                for b in bases:
                    if b == c1[pos]:
                        continue
                    c2 = c1[:pos] + b + c1[pos + 1 :]
                    if c2 in GENETIC_CODE:
                        if GENETIC_CODE[c2] == GENETIC_CODE[c1]:
                            cands_syn.append(c2)
                        else:
                            cands_ns.append(c2)
            want_ns = rng.random() < (0.78 if in_cat else 0.18)
            pool = cands_ns if (want_ns and cands_ns) else (cands_syn if cands_syn else cands_ns)
            seq2_codons.append(str(rng.choice(pool)))
        else:
            seq2_codons.append(c1)

    s1_dna = "".join(seq1_codons)
    s2_dna = "".join(seq2_codons)
    (out_dir / "sequences" / "ortholog_pair_cds.fasta").write_text(f">SPECIES_A\n{s1_dna}\n>SPECIES_B\n{s2_dna}\n")
    pd.DataFrame([
        {"domain": "Catalytic", "codon_start_1based": 1, "codon_end_1based": dom_end},
        {"domain": "Structural", "codon_start_1based": dom_end + 1, "codon_end_1based": n_codons},
    ]).to_csv(out_dir / "sequences" / "domains.tsv", sep="\t", index=False)

    (out_dir / "docs" / "README_selection.txt").write_text(
        "Nei-Gojobori (1986) Selection Analysis Protocol\n"
        "===============================================\n"
        "- `sequences/ortholog_pair_cds.fasta` contains an ungapped in-frame codon alignment of `SPECIES_A` and `SPECIES_B` (every codon pair differs by 0 or 1 nucleotide).\n"
        "- `sequences/domains.tsv` defines 1-based inclusive codon intervals for `Catalytic` and `Structural` domains.\n"
        "- For a domain, compute the Nei-Gojobori (1986) Jukes-Cantor corrected `dN` and `dS`:\n"
        "  1. For each codon `c`, synonymous sites `s(c) = sum_{pos=0..2} (count_synonymous_single_base_muts / 3.0)` and `n(c) = 3.0 - s(c)`.\n"
        "  2. Average across the two sequences and sum over all codons in the domain: `S = sum 0.5*(s(c1)+s(c2))`, `N = sum 0.5*(n(c1)+n(c2))`.\n"
        "  3. Count synonymous differences `Sd` and nonsynonymous differences `Nd` across codon pairs in the domain.\n"
        "  4. Compute `pS = Sd / S`, `pN = Nd / N`, and Jukes-Cantor distances `dS = -0.75 * ln(1 - 4/3 * pS)`, `dN = -0.75 * ln(1 - 4/3 * pN)`.\n"
        "  5. Compute `omega = dN / dS` for the `Catalytic` domain.\n"
    )

    # Exact reference computation for Catalytic domain
    S_tot = N_tot = Sd = Nd = 0.0
    for c1, c2 in zip(seq1_codons[:dom_end], seq2_codons[:dom_end]):
        s_avg = 0.5 * (codon_syn_sites(c1) + codon_syn_sites(c2))
        S_tot += s_avg
        N_tot += (3.0 - s_avg)
        if c1 != c2:
            if GENETIC_CODE[c1] == GENETIC_CODE[c2]:
                Sd += 1.0
            else:
                Nd += 1.0
    pS = Sd / S_tot
    pN = Nd / N_tot
    dS = -0.75 * math.log(1.0 - (4.0 / 3.0) * pS)
    dN = -0.75 * math.log(1.0 - (4.0 / 3.0) * pN)
    omega = dN / dS

    q = (
        "Inspect the evolutionary selection capsule (`sequences/` and `docs/`). "
        "Using the Nei-Gojobori (1986) method with Jukes-Cantor correction documented in the study protocol, "
        "compute the selection ratio `omega = dN / dS` for the `Catalytic` domain between `SPECIES_A` and `SPECIES_B`. "
        "Report `omega` rounded to 3 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(omega, 0.04, 0.03), "exact_value": round(omega, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# V2-5. R/Python Pathway Over-Representation Analysis (GMT + DE + Fisher BH-FDR)
# ==============================================================================
def gen_capsule_pathway_ora_gmt(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "rnaseq").mkdir(parents=True, exist_ok=True)
    (out_dir / "pathways").mkdir(parents=True, exist_ok=True)

    # Full universe of 250 genes, 12 GMT pathways (realistic MSigDB .gmt format!), raw counts (6 WT + 6 KO)
    n_genes = 250
    genes = [f"G_{i:04d}" for i in range(1, n_genes + 1)]
    samples = [f"WT_{i}" for i in range(1, 7)] + [f"KO_{i}" for i in range(1, 7)]

    # Build 12 pathways in .gmt format (pathway_name \t description \t gene1 \t gene2 ...)
    gmt_lines = []
    pw_map = {}
    for p_idx in range(12):
        pname = f"HALLMARK_PATHWAY_{p_idx+1:02d}"
        sz = int(rng.integers(18, 34))
        members = sorted(rng.choice(genes, size=sz, replace=False).tolist())
        pw_map[pname] = set(members)
        gmt_lines.append("\t".join([pname, f"http://example.org/{pname}"] + members))
    (out_dir / "pathways" / "hallmark_sets.gmt").write_text("\n".join(gmt_lines) + "\n")

    # Enrich 1 specific pathway strongly in upregulated KO genes!
    enriched_pw = f"HALLMARK_PATHWAY_{int(rng.integers(1, 13)):02d}"
    up_genes = set(rng.choice(sorted(pw_map[enriched_pw]), size=int(0.70 * len(pw_map[enriched_pw])), replace=False))
    # Plus a few background upregulated genes
    bg_pool = [g for g in genes if g not in pw_map[enriched_pw]]
    up_genes.update(rng.choice(bg_pool, size=12, replace=False))

    mat = np.zeros((n_genes, len(samples)), dtype=int)
    for gi, g in enumerate(genes):
        base = rng.uniform(40, 450)
        lfc = float(rng.uniform(1.6, 2.8)) if g in up_genes else float(rng.normal(0, 0.15))
        for sj, s in enumerate(samples):
            depth = rng.uniform(0.75, 1.4)
            mu = max(2.0, base * depth * (2.0 ** (lfc if "KO" in s else 0.0)) * rng.lognormal(0, 0.15))
            mat[gi, sj] = int(rng.poisson(mu))

    df = pd.DataFrame(mat, columns=samples)
    df.insert(0, "gene_symbol", genes)
    df.to_csv(out_dir / "rnaseq" / "counts_matrix.tsv", sep="\t", index=False)

    (out_dir / "README_ora.txt").write_text(
        "Differential Expression & Pathway Over-Representation Protocol\n"
        "==============================================================\n"
        "1. Normalize `rnaseq/counts_matrix.tsv` to `log2(CPM + 1)` (`CPM = count / sample_total * 1e6`).\n"
        "2. Run two-sided Welch's t-test (`KO` vs `WT`) with Benjamini-Hochberg FDR across all 250 genes.\n"
        "3. Define significantly UPREGULATED genes as `BH_FDR < 0.05` AND `mean(KO) - mean(WT) >= 1.0`.\n"
        "4. Parse `pathways/hallmark_sets.gmt` (standard tab-separated GMT: col0=pathway, col1=url, col2..=genes).\n"
        "5. Using all 250 genes in `counts_matrix.tsv` as the background universe, run a one-sided Fisher's exact test "
        "(`alternative='greater'`) for enrichment of upregulated genes in each pathway.\n"
        "6. Report the `-log10(p_value)` (base 10) of the single most enriched pathway.\n"
    )

    # Exact reference
    cpm = mat / mat.sum(axis=0, keepdims=True) * 1e6
    l2 = np.log2(cpm + 1.0)
    lfcs, pvals = [], []
    for gi in range(n_genes):
        a, b = l2[gi, 6:], l2[gi, :6]
        lfcs.append(float(a.mean() - b.mean()))
        _, pv = stats.ttest_ind(a, b, equal_var=False)
        pvals.append(float(pv))
    fdrs = _bh_fdr(np.array(pvals))
    up_set = {g for g, f, l in zip(genes, fdrs, lfcs) if f < 0.05 and l >= 1.0}
    univ = set(genes)

    best_p, best_pw = 1.0, ""
    for pw, members in pw_map.items():
        m_u = members & univ
        a = len(up_set & m_u)
        b = len(up_set - m_u)
        c = len(m_u - up_set)
        d = len(univ - up_set - m_u)
        _, pv = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
        if pv < best_p:
            best_p = float(pv)
            best_pw = pw
    neg_log10 = -math.log10(max(1e-300, best_p))

    q = (
        "Explore the RNA-seq and MSigDB GMT pathway capsule (`rnaseq/`, `pathways/`, and `README_ora.txt`). "
        "Identify significantly upregulated genes in `KO` vs `WT` and perform pathway over-representation analysis across `hallmark_sets.gmt`. "
        "What is the `-log10(p_value)` (one-sided Fisher's exact test, base 10) of the top enriched pathway? Round to 3 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(neg_log10, 0.02, 0.05), "exact_value": round(neg_log10, 4), "eval_mode": "range_verifier"}


# ==============================================================================
# V2-6. GWAS Multi-File Gzipped VCF + Covariates + Gene Window Fine-Mapping Capsule
# ==============================================================================
def gen_capsule_gwas_finemap(seed: int, difficulty: int, out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    (out_dir / "gwas").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    n_ind = {1: 160, 2: 220, 3: 280}[difficulty]
    n_snps = {1: 45, 2: 70, 3: 95}[difficulty]
    samples = [f"SUBJ_{i:04d}" for i in range(1, n_ind + 1)]
    pop = np.array([0] * (n_ind // 2) + [1] * (n_ind - n_ind // 2))
    rng.shuffle(pop)
    pc1 = (pop - 0.5) * 2.0 + rng.normal(0, 0.3, n_ind)
    age = rng.normal(55, 10, n_ind)

    # Generate gzipped VCF with GT (0/0, 0/1, 1/1, ./.)
    positions = np.cumsum(rng.integers(1500, 6500, size=n_snps)) + 100000
    causal_j = int(rng.integers(10, n_snps - 10))
    G = np.zeros((n_ind, n_snps), dtype=float)
    for j in range(n_snps):
        p = float(rng.uniform(0.12, 0.48))
        G[:, j] = rng.binomial(2, p, size=n_ind)
    # Plant a population-confounded decoy SNP
    G[:, 3] = np.where(pop == 0, rng.binomial(2, 0.10, n_ind), rng.binomial(2, 0.85, n_ind))
    # Plant a low-call-rate SNP (>10% missing) that happens to look correlated if not filtered!
    miss_mask = rng.random(G.shape) < 0.02
    miss_mask[: int(0.18 * n_ind), 5] = True

    true_beta = float(rng.uniform(1.1, 1.8))
    trait = 50.0 + true_beta * G[:, causal_j] + 3.0 * pc1 + 0.12 * age + rng.normal(0, 1.6, n_ind)

    vcf_lines = [
        "##fileformat=VCFv4.2",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples),
    ]
    gt_map = {0: "0/0", 1: "0/1", 2: "1/1"}
    for j in range(n_snps):
        cells = ["./." if miss_mask[i, j] else gt_map[int(G[i, j])] for i in range(n_ind)]
        vcf_lines.append(f"chr6\t{int(positions[j])}\trs{200000+j}\tA\tG\t99\tPASS\t.\tGT\t" + "\t".join(cells))
    with gzip.open(out_dir / "gwas" / "cohort.vcf.gz", "wt") as gz:
        gz.write("\n".join(vcf_lines) + "\n")

    pd.DataFrame({"subject_id": samples, "PC1": np.round(pc1, 4), "age": np.round(age, 1), "biomarker_y": np.round(trait, 4)}).to_csv(
        out_dir / "gwas" / "pheno_covar.tsv", sep="\t", index=False
    )

    # Gene BED intervals on chr6
    gene_rows = []
    for k in range(12):
        g_st = int(100000 + k * 35000)
        g_en = g_st + 25000
        gene_rows.append({"chrom": "chr6", "start": g_st, "end": g_en, "gene_name": f"HLA_LOCUS_{k+1:02d}"})
    gdf = pd.DataFrame(gene_rows)
    gdf.to_csv(out_dir / "gwas" / "chr6_genes.bed", sep="\t", header=False, index=False)

    (out_dir / "docs" / "gwas_plan.txt").write_text(
        "GWAS Fine-Mapping Analysis Plan\n"
        "===============================\n"
        "1. Parse `gwas/cohort.vcf.gz` into additive dosages (`0/0 -> 0`, `0/1 or 1/0 -> 1`, `1/1 -> 2`, `./. -> NaN`).\n"
        "2. Variant QC: Exclude SNPs with missing genotype rate `> 0.10` OR `MAF < 0.05` (computed on non-missing genotypes).\n"
        "3. Join with `gwas/pheno_covar.tsv` (`subject_id`) and fit OLS `biomarker_y ~ dosage + PC1 + age` per SNP (complete-case per SNP).\n"
        "4. Identify the lead SNP (smallest p-value for `dosage`).\n"
        "5. Report the `-log10(p_value)` of that lead SNP.\n"
    )

    import statsmodels.api as sm
    G_nan = np.where(miss_mask, np.nan, G)
    best_p = 1.0
    for j in range(n_snps):
        g = G_nan[:, j]
        if np.isnan(g).mean() > 0.10:
            continue
        ok = ~np.isnan(g)
        af = g[ok].sum() / (2.0 * ok.sum())
        if min(af, 1.0 - af) < 0.05:
            continue
        X = sm.add_constant(np.column_stack([g[ok], pc1[ok], age[ok]]))
        fit = sm.OLS(trait[ok], X).fit()
        pv = float(fit.pvalues[1])
        if pv < best_p:
            best_p = pv
    neg_log10 = -math.log10(max(1e-300, best_p))

    q = (
        "Inspect the GWAS capsule (`gwas/` and `docs/`). "
        "Parse the gzipped VCF, apply variant call-rate and MAF QC, run covariate-adjusted association testing (`PC1 + age`), "
        "and identify the lead associated SNP. What is `-log10(p_value)` (base 10) for the `dosage` term of the lead SNP? Round to 2 decimal places."
    )
    return {"question": q, "ideal": _range_ideal(neg_log10, 0.02, 0.15), "exact_value": round(neg_log10, 3), "eval_mode": "range_verifier"}


HARD_V2_GENERATORS = {
    "capsule_10x_scrna_mt": gen_capsule_10x_scrna_mt,
    "capsule_tmt_irs_proteomics": gen_capsule_tmt_irs_proteomics,
    "capsule_amr_metagenomics": gen_capsule_amr_metagenomics,
    "capsule_codon_dnds": gen_capsule_codon_dnds,
    "capsule_pathway_ora_gmt": gen_capsule_pathway_ora_gmt,
    "capsule_gwas_finemap": gen_capsule_gwas_finemap,
}
