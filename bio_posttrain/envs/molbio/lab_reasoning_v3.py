"""Stage 6 LAB-Bench V3 zero-tool reasoning families targeting the exact DbQA & ProtocolQA gaps.

Built directly from the LAB-Bench 1,460-question autopsy (where SeqQA reached 52.5% and
Cloning reached 45.5%, while DbQA stayed at 27.9-29.8% and ProtocolQA dropped to 51.9-55.6%):
  11. lab_dbqa_bio_databases        - Multi-step verifiable bioinformatics database reasoning:
                                      (0) 0-based BED / 1-based VCF-GFF3 coordinate & minus-strand
                                          HGVS cDNA/protein consequence mapping;
                                      (1) UniProt / Ensembl isoform exon splicing, signal peptide
                                          cleavage & functional domain disruption;
                                      (2) KEGG / GO hypergeometric enrichment fold-enrichment &
                                          background universe audit;
                                      (3) gnomAD / ClinVar / ChEMBL quantitative database queries
                                          (HWE homozygote prevalence, Cheng-Prusoff Ki / pIC50).
  12. lab_protocol_troubleshooting  - Multi-step wet-lab quantitative & troubleshooting protocols:
                                      (0) Pfaffl RT-qPCR fold-change with unequal primer efficiencies
                                          (E_target != E_ref != 2.0);
                                      (1) Bradford / BCA protein assay dilution + 4x Laemmli SDS-PAGE
                                          loading buffer volumes;
                                      (2) Gibson / Ligation insert mass at N:1 molar ratio +
                                          transformation efficiency (CFU/ug DNA);
                                      (3) Centrifugation RCF (g-force from radius & RPM) and
                                          multi-step serial dilution / cell seeding calculations.

100% procedurally generated (stdlib-only, zero contamination with Future-House/LAB-Bench).
"""

from __future__ import annotations

import math
import random

from lab_reasoning_env import (
    CODON_TABLE,
    SENSE_CODONS,
    _format_mcq,
    revcomp,
    translate,
)


# ---------------------------------------------------------------------------
# 11. lab_dbqa_bio_databases
# ---------------------------------------------------------------------------

def gen_lab_dbqa_bio_databases(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    sub = seed % 4

    if sub == 0:
        # Mode 0: 0-based BED / 1-based VCF-GFF3 + minus-strand HGVS cDNA/protein mapping
        strand = "-" if (difficulty >= 2 or seed % 2 == 1) else "+"
        n_codons = 5 + difficulty
        cds_codons = ["ATG"] + [rng.choice(SENSE_CODONS) for _ in range(n_codons - 1)]
        cds_seq = "".join(cds_codons)
        cds_len = len(cds_seq)
        # 1-based genomic start of exon (single coding exon for clean coordinate arithmetic)
        g_start_1 = rng.randint(100000, 900000)
        g_end_1 = g_start_1 + cds_len - 1
        bed_start_0 = g_start_1 - 1
        bed_end_0 = g_end_1

        # Pick a target codon (2..n_codons-1) and mutate a base that changes the amino acid
        cod_idx = rng.randint(1, n_codons - 1)  # 0-based codon index
        pos_in_cod = rng.randint(0, 2)
        c_pos_1 = cod_idx * 3 + pos_in_cod + 1  # 1-based cDNA pos
        orig_codon = cds_codons[cod_idx]
        orig_aa = CODON_TABLE[orig_codon]
        # Choose a coding-strand alt base that changes amino acid (or introduces nonsense)
        c_ref = orig_codon[pos_in_cod]
        c_alt = None
        for cand_b in rng.sample(["A", "C", "G", "T"], 4):
            if cand_b == c_ref:
                continue
            mut_cod = orig_codon[:pos_in_cod] + cand_b + orig_codon[pos_in_cod + 1 :]
            if CODON_TABLE[mut_cod] != orig_aa:
                c_alt = cand_b
                mut_aa = CODON_TABLE[mut_cod]
                break
        if c_alt is None:
            c_alt = "A" if c_ref != "A" else "G"
            mut_cod = orig_codon[:pos_in_cod] + c_alt + orig_codon[pos_in_cod + 1 :]
            mut_aa = CODON_TABLE[mut_cod]

        if strand == "+":
            vcf_pos = g_start_1 + c_pos_1 - 1
            vcf_ref, vcf_alt = c_ref, c_alt
            # Trap: forgetting 0-based BED start (off by 1)
            wrong_c_pos = c_pos_1 + 1
        else:
            # Minus strand: c.1 is at g_end_1, c.k is at g_end_1 - (k - 1), bases reverse-complemented!
            vcf_pos = g_end_1 - (c_pos_1 - 1)
            vcf_ref, vcf_alt = revcomp(c_ref), revcomp(c_alt)
            wrong_c_pos = vcf_pos - g_start_1 + 1  # Classic mistake: treating minus strand as plus strand!

        true_str = f"c.{c_pos_1}{c_ref}>{c_alt} (p.{orig_aa}{cod_idx + 1}{mut_aa})"
        # Distractor 1: forgot to reverse-complement / forgot minus-strand indexing
        d1_cod = min(n_codons, max(1, (wrong_c_pos - 1) // 3 + 1))
        d1 = f"c.{wrong_c_pos}{vcf_ref}>{vcf_alt} (p.{CODON_TABLE[cds_codons[d1_cod - 1]]}{d1_cod}{mut_aa})"
        # Distractor 2: off-by-1 coordinate (using BED 0-based start as 1-based)
        off_c = c_pos_1 + (1 if strand == "+" else -1)
        off_c = max(1, min(cds_len, off_c))
        d2 = f"c.{off_c}{c_ref}>{c_alt} (p.{orig_aa}{cod_idx + 1}{mut_aa})"
        # Distractor 3: kept genomic VCF REF>ALT instead of transcript-strand bases (or swapped aa)
        alt_aa = rng.choice([a for a in sorted(set(CODON_TABLE.values())) if a not in (orig_aa, mut_aa)])
        if strand == "-":
            d3 = f"c.{c_pos_1}{vcf_ref}>{vcf_alt} (p.{orig_aa}{cod_idx + 1}{alt_aa})"
        else:
            d3 = f"c.{c_pos_1}{c_ref}>{c_alt} (p.{orig_aa}{cod_idx + 1}{alt_aa})"

        distractors = []
        for d in (d1, d2, d3):
            if d != true_str and d not in distractors:
                distractors.append(d)
        while len(distractors) < 3:
            fake_aa = rng.choice([a for a in sorted(set(CODON_TABLE.values())) if a != mut_aa])
            cand = f"c.{c_pos_1}{c_ref}>{c_alt} (p.{orig_aa}{cod_idx + 1}{fake_aa})"
            if cand != true_str and cand not in distractors:
                distractors.append(cand)

        stem = (
            f"An Ensembl/GENCODE single-exon coding transcript lies on `chr7` on the **`{strand}` strand**. "
            f"Its CDS interval is given in **0-based half-open BED format** as `chr7\\t{bed_start_0}\\t{bed_end_0}`. "
            f"Its 5'->3' transcript coding sequence (starting at `c.1` = first base of ATG) is:\n"
            f"`5'-{cds_seq}-3'`\n\n"
            f"A 1-based VCF record reports a variant on the forward genomic reference strand at "
            f"`chr7:{vcf_pos} {vcf_ref}>{vcf_alt}`. What is the exact HGVS coding and 1-letter protein consequence?"
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])

    elif sub == 1:
        # Mode 1: UniProt/Ensembl isoform domain & mature polypeptide length after signal peptide + exon skipping
        sig_len = rng.choice([18, 20, 22, 24, 26])
        ex_aa = [rng.randint(35, 65), rng.randint(40, 75), rng.randint(45, 85), rng.randint(50, 90)]
        total_pre = sum(ex_aa)
        skip_ex = rng.choice([2, 3])  # 1-based exon skipped in Isoform 2 (in-frame)
        # Catalytic residue located in exon 4 (in canonical coordinates)
        ex_starts = [1]
        for ln in ex_aa[:-1]:
            ex_starts.append(ex_starts[-1] + ln)
        cat_canonical = ex_starts[3] + rng.randint(8, ex_aa[3] - 8)
        # In Isoform 2: exon `skip_ex` is skipped AND signal peptide (1..sig_len) is cleaved in the ER!
        # Mature Isoform 2 length = total_pre - ex_aa[skip_ex - 1] - sig_len
        # Mature Isoform 2 position of the catalytic residue = cat_canonical - ex_aa[skip_ex - 1] - sig_len
        mature_len_iso2 = total_pre - ex_aa[skip_ex - 1] - sig_len
        cat_mature_iso2 = cat_canonical - ex_aa[skip_ex - 1] - sig_len

        true_str = f"Mature length = {mature_len_iso2} aa; catalytic residue at mature position {cat_mature_iso2}"
        # Classic traps: forgot signal peptide cleavage, forgot exon skip, or subtracted signal peptide twice
        d1 = f"Mature length = {total_pre - ex_aa[skip_ex - 1]} aa; catalytic residue at mature position {cat_canonical - ex_aa[skip_ex - 1]}"
        d2 = f"Mature length = {total_pre - sig_len} aa; catalytic residue at mature position {cat_canonical - sig_len}"
        d3 = f"Mature length = {mature_len_iso2} aa; catalytic residue at mature position {cat_canonical - ex_aa[skip_ex - 1]}"
        stem = (
            f"A UniProt entry for a secreted human enzyme (Canonical Isoform 1, precursor length = {total_pre} aa) "
            f"lists four coding exons contributing exact in-frame amino acid lengths:\n"
            f"- Exon 1: {ex_aa[0]} aa (residues 1–{ex_aa[0]}, containing an N-terminal signal peptide at residues 1–{sig_len})\n"
            f"- Exon 2: {ex_aa[1]} aa (residues {ex_starts[1]}–{ex_starts[1] + ex_aa[1] - 1})\n"
            f"- Exon 3: {ex_aa[2]} aa (residues {ex_starts[2]}–{ex_starts[2] + ex_aa[2] - 1})\n"
            f"- Exon 4: {ex_aa[3]} aa (residues {ex_starts[3]}–{total_pre}, containing the active-site catalytic residue at canonical position {cat_canonical})\n\n"
            f"Alternative Isoform 2 skips **Exon {skip_ex}** cleanly in-frame while retaining normal ER signal-peptide "
            f"cleavage (removing residues 1–{sig_len}). What is the mature secreted chain length of Isoform 2 and "
            f"the 1-based residue number of the catalytic site in the mature secreted Isoform 2 protein?"
        )
        return _format_mcq(rng, stem, true_str, [d1, d2, d3])

    elif sub == 2:
        # Mode 2: KEGG / GO enrichment fold-enrichment & exact 2x2 odds ratio audit
        M = rng.choice([12000, 15000, 18000, 20000])  # background expressed genes
        m = rng.choice([80, 120, 150, 200, 250])      # pathway size in background
        N = rng.choice([100, 150, 200, 250, 300])     # DEG list size
        k = rng.randint(max(6, int(m * N / M * 3.0)), min(m - 5, N - 5, max(12, int(m * N / M * 6.5))))
        fold_enr = (k / N) / (m / M)
        # Also compute exact 2x2 contingency table odds ratio = (k * (M - m - N + k)) / ((N - k) * (m - k))
        a = k
        b = N - k
        c = m - k
        d = M - m - N + k
        odds_ratio = (a * d) / (b * c)

        if difficulty >= 2 and seed % 2 == 1:
            true_val = round(odds_ratio, 2)
            wrong1 = round(fold_enr, 2)
            wrong2 = round((k * M) / (N * (m - k)), 2)
            wrong3 = round((k * (M - N)) / ((N - k) * m), 2)
            metric_desc = "exact 2x2 contingency-table **Odds Ratio** `(a*d)/(b*c)`"
        else:
            true_val = round(fold_enr, 2)
            wrong1 = round(odds_ratio, 2)
            wrong2 = round((k / m) / (N / M) * (N / m), 2)
            wrong3 = round(k / (m * N / M) * 0.5, 2)
            metric_desc = "**Fold Enrichment** `(k / N) / (m / M)`"

        true_str = f"{true_val:.2f}"
        distractors = []
        for w in (wrong1, wrong2, wrong3, round(true_val * 1.25, 2), round(true_val * 0.80, 2)):
            s = f"{w:.2f}"
            if s != true_str and s not in distractors and w > 0:
                distractors.append(s)
        stem = (
            f"In a KEGG/GO over-representation query against a background universe of `M = {M:,}` expressed human genes:\n"
            f"- Pathway P contains `m = {m}` genes in the background universe.\n"
            f"- Your differential expression list contains `N = {N}` genes (all inside the background universe).\n"
            f"- Exactly `k = {k}` genes overlap between the DEG list and Pathway P.\n\n"
            f"Compute the {metric_desc} for Pathway P, rounded to 2 decimal places."
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])

    else:
        # Mode 3: gnomAD HWE / ChEMBL Cheng-Prusoff Ki & pKi / pIC50 quantitative database audit
        if seed % 2 == 0:
            # gnomAD carrier & HWE homozygote prevalence + allele count AC/AN
            an = rng.choice([250000, 500000, 800000, 1000000])
            ac = rng.choice([250, 500, 1000, 2000, 2500])
            af = ac / an
            # Expected homozygotes in a population of 1,000,000 under HWE = 1e6 * af^2
            # Wait: compute carrier frequency 2*af*(1-af) or expected affected births per 1,000,000 = 1e6 * af^2
            pop = 1_000_000
            exp_hom = pop * (af ** 2)
            true_str = f"{exp_hom:.2f}"
            d_cands = [
                f"{pop * af:.2f}",              # forgot to square AF
                f"{pop * 2 * af * (1 - af):.2f}",  # computed heterozygotes instead of homozygotes
                f"{pop * (af / 2) ** 2:.2f}",  # divided AF by 2 (confused AC/AN with carrier freq)
                f"{exp_hom * 2.0:.2f}",
                f"{exp_hom * 0.5:.2f}",
            ]
            distractors = []
            for s in d_cands:
                if s != true_str and s not in distractors:
                    distractors.append(s)
            stem = (
                f"A gnomAD v4.1 database record for a recessive pathogenic variant reports total allele count "
                f"`AC = {ac:,}` across `AN = {an:,}` sequenced alleles (diploid autosomal locus). Assuming "
                f"Hardy-Weinberg equilibrium and complete penetrance, how many homozygous-alt (`1/1`) affected "
                f"individuals are expected in a population of `1,000,000` people? Round to 2 decimal places."
            )
            return _format_mcq(rng, stem, true_str, distractors[:3])
        else:
            # ChEMBL Cheng-Prusoff: Ki = IC50 / (1 + [S]/Km), report pKi = -log10(Ki_M)
            ic50_nm = rng.choice([20.0, 40.0, 50.0, 80.0, 100.0, 160.0, 200.0])
            km_um = rng.choice([2.0, 5.0, 10.0, 20.0])
            s_um = km_um * rng.choice([1.0, 3.0, 4.0, 9.0])
            ki_nm = ic50_nm / (1.0 + s_um / km_um)
            pki = -math.log10(ki_nm * 1e-9)
            pic50 = -math.log10(ic50_nm * 1e-9)
            true_str = f"{pki:.2f}"
            d_cands = [
                f"{pic50:.2f}",  # reported pIC50 instead of pKi
                f"{-math.log10((ic50_nm * (1.0 + s_um / km_um)) * 1e-9):.2f}",  # multiplied instead of divided
                f"{-math.log10((ic50_nm / (s_um / km_um)) * 1e-9):.2f}",  # forgot +1 in denominator
                f"{pki + 0.60:.2f}",
                f"{pki - 0.60:.2f}",
            ]
            distractors = []
            for s in d_cands:
                if s != true_str and s not in distractors:
                    distractors.append(s)
            stem = (
                f"A ChEMBL biochemical assay record reports a competitive enzyme inhibitor with `IC50 = {ic50_nm:g} nM`, "
                f"measured at substrate concentration `[S] = {s_um:g} uM` where the enzyme's Michaelis constant is "
                f"`Km = {km_um:g} uM`. Using the Cheng-Prusoff equation `Ki = IC50 / (1 + [S]/Km)`, compute the "
                f"exact **`pKi = -log10(Ki in Molar)`**, rounded to 2 decimal places."
            )
            return _format_mcq(rng, stem, true_str, distractors[:3])


# ---------------------------------------------------------------------------
# 12. lab_protocol_troubleshooting
# ---------------------------------------------------------------------------

def gen_lab_protocol_troubleshooting(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    sub = seed % 4

    if sub == 0:
        # Mode 0: Pfaffl RT-qPCR relative expression ratio with unequal efficiencies E_target != E_ref
        e_tgt = rng.choice([1.80, 1.85, 1.90, 1.95, 2.05])
        e_ref = rng.choice([1.85, 1.90, 1.95, 2.00])
        if abs(e_tgt - e_ref) < 0.04:
            e_tgt = 1.82
            e_ref = 1.98
        ct_tgt_ctrl = round(rng.uniform(25.0, 29.0), 1)
        ct_tgt_trt = round(ct_tgt_ctrl - rng.uniform(1.8, 4.2), 1)
        ct_ref_ctrl = round(rng.uniform(18.0, 21.0), 1)
        ct_ref_trt = round(ct_ref_ctrl + rng.uniform(-0.8, 1.1), 1)

        dct_tgt = ct_tgt_ctrl - ct_tgt_trt  # Control - Treated
        dct_ref = ct_ref_ctrl - ct_ref_trt
        pfaffl = (e_tgt ** dct_tgt) / (e_ref ** dct_ref)
        # Distractor 1: naive 2^(-ddCt) assuming 100% efficiency
        naive_2 = 2.0 ** (dct_tgt - dct_ref)
        # Distractor 2: inverted sign (Treated - Control)
        inv_pf = 1.0 / pfaffl
        # Distractor 3: multiplied instead of divided by reference factor
        mult_pf = (e_tgt ** dct_tgt) * (e_ref ** dct_ref)

        true_str = f"{pfaffl:.2f}-fold"
        distractors = []
        for w in (naive_2, inv_pf, mult_pf, pfaffl * 1.35, pfaffl * 0.72):
            s = f"{w:.2f}-fold"
            if s != true_str and s not in distractors and w > 0.01:
                distractors.append(s)
        stem = (
            f"In an RT-qPCR experiment comparing Drug-treated vs Control cells, standard curves give exact "
            f"amplification factors `E_target = {e_tgt:.2f}` (for Gene X) and `E_ref = {e_ref:.2f}` (for GAPDH, "
            f"where E = 2.00 corresponds to 100% efficiency). Mean Ct values are:\n"
            f"- Control: `Ct(Gene X) = {ct_tgt_ctrl:.1f}`, `Ct(GAPDH) = {ct_ref_ctrl:.1f}`\n"
            f"- Treated: `Ct(Gene X) = {ct_tgt_trt:.1f}`, `Ct(GAPDH) = {ct_ref_trt:.1f}`\n\n"
            f"Using the exact **Pfaffl method** `Ratio = (E_target^(Ct_ctrl - Ct_trt)) / (E_ref^(Ct_ctrl - Ct_trt))`, "
            f"what is the relative expression ratio of Gene X in Treated vs Control cells (rounded to 2 decimal places)?"
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])

    elif sub == 1:
        # Mode 1: BCA protein assay dilution + 4x Laemmli SDS-PAGE loading mix volumes
        dil_factor = rng.choice([5, 10, 20])
        dil_conc = rng.choice([0.32, 0.40, 0.48, 0.50, 0.60, 0.80])  # ug/uL in diluted sample
        stock_conc = dil_conc * dil_factor  # ug/uL in undiluted lysate
        target_ug = rng.choice([20, 25, 30, 40])
        final_vol = rng.choice([20, 24, 30, 40])
        laemmli_x = rng.choice([4, 5])
        buf_vol = final_vol / laemmli_x
        lysate_vol = target_ug / stock_conc
        # Ensure lysate_vol + buf_vol <= final_vol cleanly
        if lysate_vol + buf_vol > final_vol - 1.0:
            final_vol = 40
            buf_vol = final_vol / laemmli_x
        water_vol = final_vol - lysate_vol - buf_vol

        true_str = f"{lysate_vol:.2f} uL lysate + {buf_vol:.2f} uL {laemmli_x}x buffer + {water_vol:.2f} uL water"
        # Distractor 1: forgot dilution factor (used dil_conc or off by 2x)
        bad_lys = target_ug / (stock_conc * 0.5)
        d1 = f"{bad_lys:.2f} uL lysate + {buf_vol:.2f} uL {laemmli_x}x buffer + {max(0.0, final_vol - bad_lys - buf_vol):.2f} uL water"
        # Distractor 2: forgot to subtract buffer volume from water
        d2 = f"{lysate_vol:.2f} uL lysate + {buf_vol:.2f} uL {laemmli_x}x buffer + {final_vol - lysate_vol:.2f} uL water"
        # Distractor 3: wrong buffer fraction (used 1/(laemmli_x-1) or half buffer)
        bad_buf = final_vol / (laemmli_x + 1)
        d3 = f"{lysate_vol:.2f} uL lysate + {bad_buf:.2f} uL {laemmli_x}x buffer + {final_vol - lysate_vol - bad_buf:.2f} uL water"
        stem = (
            f"You diluted a cell lysate `1:{dil_factor}` before running a BCA assay. The diluted sample reads "
            f"`{dil_conc:.2f} ug/uL` on the standard curve. You need to prepare a single SDS-PAGE gel sample of "
            f"**`{final_vol} uL` total volume** containing exactly **`{target_ug} ug` of total protein** and a final "
            f"`1x` concentration of Laemmli buffer starting from a **`{laemmli_x}x` stock**, topped up with water "
            f"using the **undiluted lysate**. Which pipetting recipe is exact?"
        )
        return _format_mcq(rng, stem, true_str, [d1, d2, d3])

    elif sub == 2:
        # Mode 2: Ligation/Gibson molar ratio mass OR transformation efficiency CFU/ug
        if seed % 2 == 0:
            vec_kb = rng.choice([3.0, 4.0, 4.8, 5.4, 6.0, 7.2])
            ins_kb = rng.choice([0.6, 0.9, 1.2, 1.5, 1.8, 2.4])
            vec_ng = rng.choice([50.0, 75.0, 100.0])
            ratio = rng.choice([3, 5, 6])
            ins_ng = vec_ng * (ins_kb / vec_kb) * ratio
            true_str = f"{ins_ng:.2f} ng"
            d_cands = [
                f"{vec_ng * (vec_kb / ins_kb) * ratio:.2f} ng",  # inverted kb ratio!
                f"{vec_ng * (ins_kb / vec_kb):.2f} ng",          # forgot molar ratio
                f"{vec_ng * ratio:.2f} ng",                      # mass ratio instead of molar ratio
                f"{ins_ng * 0.5:.2f} ng",
            ]
            distractors = [s for s in d_cands if s != true_str][:3]
            stem = (
                f"You are setting up a restriction-ligation reaction using `{vec_ng:g} ng` of linearized vector "
                f"(`{vec_kb:g} kb`) and a purified PCR insert (`{ins_kb:g} kb`) at an exact **`{ratio}:1` "
                f"insert-to-vector molar ratio**. Assuming equal average molecular weight per base pair, how many "
                f"nanograms of insert DNA must you add (rounded to 2 decimal places)?"
            )
            return _format_mcq(rng, stem, true_str, distractors)
        else:
            dna_pg = rng.choice([10.0, 20.0, 50.0, 100.0])   # pg transformed
            rec_ul = rng.choice([500.0, 1000.0])             # total SOC recovery uL
            dil = rng.choice([10.0, 100.0])                  # serial dilution before plating
            plated_ul = rng.choice([50.0, 100.0, 200.0])
            colonies = rng.choice([45, 64, 80, 120, 150, 180])
            # Total transformants in recovery tube = colonies * (rec_ul / plated_ul) * dil
            # DNA in ug = dna_pg * 1e-6
            cfu_per_ug = colonies * (rec_ul / plated_ul) * dil / (dna_pg * 1e-6)
            true_str = f"{cfu_per_ug:.2e} CFU/ug"
            d_cands = [
                f"{cfu_per_ug / dil:.2e} CFU/ug",
                f"{cfu_per_ug * (plated_ul / rec_ul):.2e} CFU/ug",
                f"{cfu_per_ug / 1000.0:.2e} CFU/ug",
                f"{cfu_per_ug * 10.0:.2e} CFU/ug",
            ]
            distractors = [s for s in d_cands if s != true_str][:3]
            stem = (
                f"You transform chemically competent E. coli with `{dna_pg:g} pg` of pUC19 control plasmid, "
                f"recover in a final volume of `{rec_ul:g} uL` SOC, perform a `1:{int(dil)}` dilution of the "
                f"recovery culture, and plate `{plated_ul:g} uL` of that diluted suspension on LB+Amp. The next "
                f"morning you count `{colonies}` colonies. What is the exact transformation efficiency in `CFU/ug` DNA?"
            )
            return _format_mcq(rng, stem, true_str, distractors)

    else:
        # Mode 3: Centrifugation RCF (g = 1.118e-5 * r_cm * RPM^2) with rotor diameter-vs-radius trap!
        diameter_cm = rng.choice([14.0, 16.0, 18.0, 20.0, 22.0, 24.0])
        r_cm = diameter_cm / 2.0
        target_rcf = rng.choice([1500, 3000, 5000, 8000, 12000, 16000])
        rpm_exact = math.sqrt(target_rcf / (1.118e-5 * r_cm))
        # Classic trap 1: plugged diameter instead of radius!
        rpm_diam = math.sqrt(target_rcf / (1.118e-5 * diameter_cm))
        # Classic trap 2: forgot square root or used wrong power of 10
        rpm_off1 = rpm_exact * math.sqrt(2.0)
        rpm_off2 = rpm_exact * 0.85

        true_str = f"{round(rpm_exact):,} RPM"
        distractors = [
            f"{round(rpm_diam):,} RPM",
            f"{round(rpm_off1):,} RPM",
            f"{round(rpm_off2):,} RPM",
        ]
        stem = (
            f"A cell-pelleting protocol specifies spinning at **`{target_rcf:,} x g` (RCF)**. Your benchtop "
            f"centrifuge only displays RPM, and its rotor spec sheet lists a maximum **rotor diameter of "
            f"`{diameter_cm:g} cm`** (so `r = diameter / 2`). Using `RCF = 1.118 x 10^-5 * r_cm * RPM^2`, "
            f"what RPM setting (to the nearest integer) achieves `{target_rcf:,} x g`?"
        )
        return _format_mcq(rng, stem, true_str, distractors)


LAB_REASONING_V3_GENERATORS = {
    "lab_dbqa_bio_databases": gen_lab_dbqa_bio_databases,
    "lab_protocol_troubleshooting": gen_lab_protocol_troubleshooting,
}


if __name__ == "__main__":
    import time
    from lab_reasoning_env import grade_lab_reasoning

    t0 = time.time()
    total = 0
    for name, fn in LAB_REASONING_V3_GENERATORS.items():
        for d in (1, 2, 3):
            for s in range(20):
                task = fn(seed=93000 + d * 100 + s, difficulty=d)
                assert task["ideal"] in ("A", "B", "C", "D")
                ok, _ = grade_lab_reasoning(f"Reasoning...\n<answer>{task['ideal']}</answer>", task["ideal"])
                wrong_l = "B" if task["ideal"] == "A" else "A"
                bad, _ = grade_lab_reasoning(f"<answer>{wrong_l}</answer>", task["ideal"])
                assert ok and not bad
                total += 1
        print(f"OK {name:30s} | sample ideal={task['ideal']} ({task['ideal_text'][:55]})")
    print(f"All 2 Stage 6 LAB-Bench V3 envs passed {total}/{total} checks in {time.time() - t0:.2f}s")
