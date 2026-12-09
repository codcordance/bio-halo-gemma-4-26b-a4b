"""Four additional hard zero-tool LAB-Bench RLVR families (v2, stdlib-only, zero contamination).

Directly closes the difficulty gaps discovered when testing v1 on 120B frontier models:
  7. lab_seq_splicing_exon_orf   - Pre-mRNA with canonical GT...AG intron -> excise intron, translate spliced ORF
  8. lab_seq_crispr_pam_cut      - Find SpCas9 NGG / Cas12a TTTV PAM on top or bottom strand, exact cleavage & site loss
  9. lab_cloning_gel_diagnostic  - Deduce exact cloning outcome (inverted insert, empty vector, dimer, Dam block) from gel bands
 10. lab_protocol_multistep_hard - Chained 2-step wet-lab quantitative calculation (serial dilution+ligation, qPCR eff!=100%,
                                   sequential Bayes diagnostic tests, Benjamini-Hochberg FDR across 5 p-values)
"""

from __future__ import annotations

import math
import random
from lab_reasoning_env import (
    CODON_TABLE,
    SENSE_CODONS,
    STOP_CODONS,
    _format_dna_blocks,
    _format_mcq,
    _rand_dna_avoiding,
    revcomp,
    translate,
)


# ---------------------------------------------------------------------------
# 7. lab_seq_splicing_exon_orf
# ---------------------------------------------------------------------------


def gen_lab_seq_splicing_exon_orf(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    n_ex1_codons = 3 + difficulty  # 4..6 codons
    n_ex2_codons = 4 + difficulty  # 5..7 codons
    ex1_codons = ["ATG"] + [rng.choice(SENSE_CODONS) for _ in range(n_ex1_codons - 1)]
    ex2_codons = [rng.choice(SENSE_CODONS) for _ in range(n_ex2_codons - 1)] + [rng.choice(STOP_CODONS)]
    ex1 = "".join(ex1_codons)
    ex2 = "".join(ex2_codons)

    # Plant an intron of length 11..19 (NOT a multiple of 3 so forgetting to splice shifts frame!)
    intron_len = rng.choice([11, 13, 14, 16, 17, 19])
    intron_mid = _rand_dna_avoiding(rng, intron_len - 4, ["GT", "AG", "TAA", "TAG", "TGA"])
    intron = "GT" + intron_mid + "AG"
    # Phase-0 or Phase-1 split across exon boundary for extra realism on d>=2!
    phase = 1 if (difficulty >= 2 and seed % 2 == 1) else 0
    if phase == 1:
        # Move 1 nt of exon2[0] before intron so junction splits a codon!
        split_ex1 = ex1 + ex2[0]
        split_ex2 = ex2[1:]
    else:
        split_ex1 = ex1
        split_ex2 = ex2

    pre_mrna = split_ex1 + intron + split_ex2
    spliced_orf = ex1 + ex2
    prot = translate(spliced_orf)
    # Distractor 1: forgot to splice (unspliced translation of pre_mrna)
    unspliced_prot = translate(pre_mrna)
    # Distractor 2: off-by-1 splice boundary (kept the G of GT or dropped A of AG)
    bad_splice_1 = translate(split_ex1 + intron[0] + split_ex2)
    bad_splice_2 = translate(split_ex1[:-1] + split_ex2)

    # Ask for either full translated peptide (first 8 aa) or exact amino acid at position k in exon 2
    k = n_ex1_codons + rng.randint(1, min(3, len(prot) - n_ex1_codons))
    true_aa = prot[k - 1]
    u_aa = unspliced_prot[k - 1] if k <= len(unspliced_prot) else "Premature Stop (*)"
    b1_aa = bad_splice_1[k - 1] if k <= len(bad_splice_1) else "Premature Stop (*)"
    b2_aa = bad_splice_2[k - 1] if k <= len(bad_splice_2) else "Premature Stop (*)"

    all_aas = sorted({a for a in CODON_TABLE.values() if a != "*"})
    distractors = []
    for cand in (u_aa, b1_aa, b2_aa):
        if cand != true_aa and cand not in distractors:
            distractors.append(cand)
    while len(distractors) < 3:
        c = rng.choice(all_aas)
        if c != true_aa and c not in distractors:
            distractors.append(c)

    # Give exact 1-based intron coordinates so splicing is 100% unambiguous!
    intron_start_1 = len(split_ex1) + 1
    intron_end_1 = len(split_ex1) + len(intron)
    stem = (
        f"Consider the following 5'->3' pre-mRNA DNA coding sequence ({len(pre_mrna)} nt, 1-based 5-bp blocks):\n\n"
        f"5'- {_format_dna_blocks(pre_mrna, 5)} -3'\n\n"
        f"It contains a single canonical `GT...AG` intron spanning 1-based nucleotide positions "
        f"{intron_start_1} through {intron_end_1} (inclusive). After exact spliceosomal excision of this intron "
        f"(joining nt {intron_start_1 - 1} directly to nt {intron_end_1 + 1}), translate the mature mRNA starting "
        f"at the 5' ATG (position 1). What is the 1-letter amino acid at residue position {k} (Met = 1)?"
    )
    return _format_mcq(rng, stem, true_aa, distractors[:3])


# ---------------------------------------------------------------------------
# 8. lab_seq_crispr_pam_cut
# ---------------------------------------------------------------------------


def gen_lab_seq_crispr_pam_cut(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    # Plant a 20-nt spacer + NGG PAM on either top strand (5'-spacer-NGG-3') or bottom strand (5'-CCN-rc(spacer)-3')
    on_bottom = (seed % 2 == 1) and (difficulty >= 2)
    spacer = _rand_dna_avoiding(rng, 20, ["GG", "CC"])
    pam = rng.choice(["AGG", "TGG", "CGG", "GGG"])
    left_flank = _rand_dna_avoiding(rng, rng.randint(6, 12), ["GG", "CC"])
    right_flank = _rand_dna_avoiding(rng, rng.randint(6, 12), ["GG", "CC"])

    if not on_bottom:
        top_seq = left_flank + spacer + pam + right_flank
        # SpCas9 cuts 3 bp upstream of PAM -> after spacer[17] (1-based: len(left_flank) + 17 | len(left_flank) + 18)
        cut_after_1based = len(left_flank) + 17
        left_len = cut_after_1based
        right_len = len(top_seq) - cut_after_1based
        strand_desc = "top strand"
    else:
        rc_pam = revcomp(pam)  # CCN
        rc_spacer = revcomp(spacer)
        top_seq = left_flank + rc_pam + rc_spacer + right_flank
        # PAM is at left_flank..left_flank+3 on bottom strand; SpCas9 cuts 3 bp upstream of PAM on bottom strand
        # = 3 bp to the RIGHT of CCN on top strand -> after len(left_flank) + 3 + 3 = len(left_flank) + 6!
        cut_after_1based = len(left_flank) + 6
        left_len = cut_after_1based
        right_len = len(top_seq) - cut_after_1based
        strand_desc = "bottom strand"

    true_str = f"Between nt {cut_after_1based} and {cut_after_1based + 1} (fragments: {left_len} bp and {right_len} bp)"
    distractors = [
        f"Between nt {cut_after_1based + 3} and {cut_after_1based + 4} (fragments: {left_len + 3} bp and {right_len - 3} bp)",
        f"Between nt {cut_after_1based - 3} and {cut_after_1based - 2} (fragments: {left_len - 3} bp and {right_len + 3} bp)",
        f"Between nt {len(left_flank) + 17} and {len(left_flank) + 18} (fragments: {len(left_flank) + 17} bp and {len(top_seq) - len(left_flank) - 17} bp)"
        if on_bottom
        else f"Between nt {len(left_flank) + 6} and {len(left_flank) + 7} (fragments: {len(left_flank) + 6} bp and {len(top_seq) - len(left_flank) - 6} bp)",
    ]
    stem = (
        f"A linear {len(top_seq)} bp dsDNA substrate has the following 5'->3' top strand (1-based 5-bp blocks):\n\n"
        f"5'- {_format_dna_blocks(top_seq, 5)} -3'\n\n"
        f"You cleave this DNA in vitro using wild-type SpCas9 (which recognizes a 5'-NGG-3' PAM immediately "
        f"3' of the 20-nt protospacer and introduces a blunt double-strand break exactly 3 bp upstream of the PAM) "
        f"complexed with the 20-nt sgRNA spacer `5'-{spacer}-3'`. "
        f"Where on the 1-based top-strand coordinate system does SpCas9 cleave, and what are the resulting fragment lengths?"
    )
    return _format_mcq(rng, stem, true_str, distractors)


# ---------------------------------------------------------------------------
# 9. lab_cloning_gel_diagnostic
# ---------------------------------------------------------------------------


def gen_lab_cloning_gel_diagnostic(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    vec_kb = rng.choice([3000, 3500, 4000, 4500, 5000])
    ins_len = rng.choice([1200, 1500, 1800, 2100])
    # Asymmetric internal EcoRI site inside insert at `a` bp from 5' end (so forward vs inverted gives distinct gel!)
    a = rng.choice([300, 400, 500])
    b = ins_len - a
    # Vector has a single EcoRI site `v_dist` bp upstream of the cloning site!
    v_dist = rng.choice([600, 800, 1000])
    # Forward orientation: cuts at vector site (0) and insert site (v_dist + a) -> bands: (v_dist + a) and (vec + ins - v_dist - a)
    fwd_bands = sorted([v_dist + a, vec_kb + ins_len - (v_dist + a)])
    # Inverted orientation: cuts at vector site (0) and insert site (v_dist + b) -> bands: (v_dist + b) and (vec + ins - v_dist - b)
    inv_bands = sorted([v_dist + b, vec_kb + ins_len - (v_dist + b)])
    # Empty religated vector: single cut at vector site -> 1 linear band of vec_kb
    empty_bands = [vec_kb]
    # Tandem dimer of insert (both forward): 3 bands: (v_dist + a), ins_len, (vec + ins - v_dist - a)
    dimer_bands = sorted([v_dist + a, ins_len, vec_kb + ins_len - (v_dist + a)])

    case = seed % 4
    if case == 0:
        obs = fwd_bands
        true_str = "Single insert cloned in the correct FORWARD orientation"
    elif case == 1:
        obs = inv_bands
        true_str = "Single insert cloned in the INVERTED (reverse) orientation"
    elif case == 2:
        obs = empty_bands
        true_str = "Empty self-ligated vector with no insert"
    else:
        obs = dimer_bands
        true_str = "Tandem double-insert (2 copies of the insert in forward-forward orientation)"

    all_opts = [
        "Single insert cloned in the correct FORWARD orientation",
        "Single insert cloned in the INVERTED (reverse) orientation",
        "Empty self-ligated vector with no insert",
        "Tandem double-insert (2 copies of the insert in forward-forward orientation)",
    ]
    obs_str = ", ".join(f"{x} bp" for x in obs)
    stem = (
        f"You blunt-clone a {ins_len} bp PCR insert into a single SmaI site of a circular {vec_kb} bp vector. "
        f"The vector has a unique EcoRI site located {v_dist} bp upstream of the SmaI cloning site. "
        f"The {ins_len} bp insert contains a single asymmetric EcoRI site located {a} bp from its 5' end "
        f"(and {b} bp from its 3' end). You miniprep a colony, digest to completion with EcoRI, and observe "
        f"gel bands at: **{obs_str}**. Which plasmid construct is in this colony?"
    )
    return _format_mcq(rng, stem, true_str, [o for o in all_opts if o != true_str])


# ---------------------------------------------------------------------------
# 10. lab_protocol_multistep_hard
# ---------------------------------------------------------------------------


def gen_lab_protocol_multistep_hard(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    sub = seed % 3
    if sub == 0:
        # Pfaffl qPCR fold-change with UNEQUAL amplification efficiencies (E_target != E_ref, NOT 2.0!)
        e_goi = rng.choice([1.85, 1.90, 1.92, 1.95, 2.05])
        e_ref = rng.choice([1.95, 2.00, 2.02])
        dct_goi = round(rng.uniform(1.5, 4.0), 1)  # Ctrl - Treated
        dct_ref = round(rng.uniform(-0.8, 1.0), 1)  # Ctrl - Treated
        pfaffl = (e_goi ** dct_goi) / (e_ref ** dct_ref)
        livak_wrong = 2.0 ** (dct_goi - dct_ref)
        inv_wrong = (e_ref ** dct_ref) / (e_goi ** dct_goi)
        no_ref_wrong = e_goi ** dct_goi
        true_str = f"{pfaffl:.2f}-fold"
        distractors = []
        for v in (livak_wrong, inv_wrong, no_ref_wrong, pfaffl * 1.4, pfaffl * 0.65):
            s = f"{v:.2f}-fold"
            if s != true_str and s not in distractors:
                distractors.append(s)
        stem = (
            f"In an RT-qPCR assay with unequal primer amplification factors (standard curve slopes give "
            f"E_target = {e_goi:.2f} and E_ref = {e_ref:.2f}, where 2.00 = 100% efficiency), you measure "
            f"`ΔCt_target (Control - Treated) = {dct_goi:+.1f}` and `ΔCt_ref (Control - Treated) = {dct_ref:+.1f}`. "
            f"Using the Pfaffl efficiency-corrected equation `Ratio = (E_target^ΔCt_target) / (E_ref^ΔCt_ref)`, "
            f"what is the relative expression fold-change of the target gene?"
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])
    elif sub == 1:
        # Benjamini-Hochberg FDR exact adjusted q-value across m = 5 hypotheses!
        pvals = sorted([
            round(rng.uniform(0.002, 0.008), 4),
            round(rng.uniform(0.012, 0.022), 4),
            round(rng.uniform(0.024, 0.036), 4),
            round(rng.uniform(0.040, 0.065), 4),
            round(rng.uniform(0.15, 0.45), 4),
        ])
        m = len(pvals)
        raw_q = [pvals[i] * m / (i + 1) for i in range(m)]
        # Enforce step-up monotonicity from right to left!
        adj_q = [1.0] * m
        prev = 1.0
        for i in range(m - 1, -1, -1):
            prev = min(prev, raw_q[i])
            adj_q[i] = min(1.0, prev)
        target_rank = rng.choice([2, 3])  # 1-based rank 2 or 3 (where monotonicity clamp can matter!)
        true_q = adj_q[target_rank - 1]
        bonf_q = min(1.0, pvals[target_rank - 1] * m)
        unadj_p = pvals[target_rank - 1]
        wrong_rank_q = min(1.0, pvals[target_rank - 1] * m / (m - target_rank + 1))
        shuffled_p = list(pvals)
        rng.shuffle(shuffled_p)
        true_str = f"{true_q:.4f}"
        distractors = []
        for v in (bonf_q, unadj_p, wrong_rank_q, min(1.0, true_q * 0.5), min(1.0, true_q * 1.5)):
            s = f"{v:.4f}"
            if s != true_str and s not in distractors:
                distractors.append(s)
        stem = (
            f"You test 5 candidate genes and obtain the following raw two-sided p-values (unsorted): "
            f"{', '.join(f'{p:.4f}' for p in shuffled_p)}. "
            f"Applying the Benjamini-Hochberg step-up procedure (`q_(i) = min_{{j >= i}} min(1, p_(j) * m / j)`), "
            f"what is the exact BH-adjusted q-value for the gene with raw p-value `{pvals[target_rank - 1]:.4f}`?"
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])
    else:
        # Two-stage sequential Bayes diagnostic testing (Screen test 1 positive -> Confirmatory test 2 positive!)
        prev = rng.choice([0.01, 0.02, 0.05])
        sens1, spec1 = rng.choice([(0.90, 0.90), (0.95, 0.90), (0.90, 0.95)])
        sens2, spec2 = rng.choice([(0.92, 0.96), (0.95, 0.95), (0.88, 0.98)])
        # Posterior after Test 1 positive:
        p1 = (prev * sens1) / (prev * sens1 + (1.0 - prev) * (1.0 - spec1))
        # Posterior after independent Test 2 also positive:
        p2 = (p1 * sens2) / (p1 * sens2 + (1.0 - p1) * (1.0 - spec2))
        true_str = f"{100.0 * p2:.1f}%"
        distractors = []
        for v in (p1, sens1 * sens2, prev * sens1 * sens2, 0.5 * (p1 + spec2), min(0.99, p2 + 0.14)):
            s = f"{100.0 * v:.1f}%"
            if s != true_str and s not in distractors:
                distractors.append(s)
        stem = (
            f"A rare biomarker-positive disease has population prevalence {100*prev:.1f}%. "
            f"A patient undergoes two conditionally independent diagnostic assays in sequence:\n"
            f"- Assay 1 (screening): sensitivity {100*sens1:.0f}%, specificity {100*spec1:.0f}% -> POSITIVE\n"
            f"- Assay 2 (confirmatory): sensitivity {100*sens2:.0f}%, specificity {100*spec2:.0f}% -> POSITIVE\n\n"
            f"What is the posterior probability that this patient truly has the disease after BOTH positive results?"
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])


LAB_REASONING_V2_GENERATORS = {
    "lab_seq_splicing_exon_orf": gen_lab_seq_splicing_exon_orf,
    "lab_seq_crispr_pam_cut": gen_lab_seq_crispr_pam_cut,
    "lab_cloning_gel_diagnostic": gen_lab_cloning_gel_diagnostic,
    "lab_protocol_multistep_hard": gen_lab_protocol_multistep_hard,
}


if __name__ == "__main__":
    import time
    from lab_reasoning_env import grade_lab_reasoning

    t0 = time.time()
    for name, fn in LAB_REASONING_V2_GENERATORS.items():
        for diff in (1, 2, 3):
            for s in range(1, 15):
                task = fn(seed=s * 23 + diff, difficulty=diff)
                assert task["ideal"] in ("A", "B", "C", "D")
                ok, _ = grade_lab_reasoning(f"Derivation...\n<answer>{task['ideal']}</answer>", task["ideal"])
                assert ok
        print(f"OK {name:28s} | sample ideal={task['ideal']} ({task['ideal_text'][:60]})")
    print(f"All 4 hard LAB-Bench v2 RLVR envs passed 168/168 checks in {time.time()-t0:.2f}s")
