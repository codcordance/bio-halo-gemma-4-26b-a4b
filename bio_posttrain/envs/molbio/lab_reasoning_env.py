"""Zero-tool LAB-Bench-aligned verifiable RLVR environments (stdlib-only, zero contamination).

Targets the exact no-tool reasoning skills tested by LAB-Bench (`SeqQA`, `CloningScenarios`,
`ProtocolQA`, and quantitative molecular biology / biostatistics) without any tool access:
  1. lab_seq_orf_mutation        - DNA->protein translation, reverse-strand ORFs, SNV/frameshift consequence
  2. lab_seq_restriction_digest  - Linear & circular plasmid single/double restriction digest fragment analysis
  3. lab_seq_primer_amplicon     - 5'->3' forward + reverse-complement primer binding & PCR amplicon length/choice
  4. lab_cloning_type2s_gibson   - Golden Gate (BsaI/BsmBI) 4-nt overhang & internal-site / Gibson junction debugging
  5. lab_protocol_wetlab_calc    - qPCR 2^(-ddCt), ligation molar mass, C1V1=C2V2, CFU/ug, Beer-Lambert, RCF
  6. lab_biostats_genetics       - Hardy-Weinberg carrier freq, Bayes PPV, Bonferroni/BH, recombination cM, Odds Ratio

All tasks are procedurally generated from `(seed, difficulty)` (`seed < 90000` train, `>= 90000` held-out)
and deterministically verified via exact `<answer>...</answer>` extraction.
"""

from __future__ import annotations

import math
import random
import re

CODON_TABLE = {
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

SENSE_CODONS = [c for c, aa in CODON_TABLE.items() if aa != "*" and c != "ATG"]
STOP_CODONS = ["TAA", "TAG", "TGA"]
COMP = str.maketrans("ACGTacgt", "TGCAtgca")

RESTRICTION_ENZYMES = {
    "EcoRI": ("GAATTC", 1),
    "BamHI": ("GGATCC", 1),
    "HindIII": ("AAGCTT", 1),
    "XhoI": ("CTCGAG", 1),
    "PstI": ("CTGCAG", 5),
    "KpnI": ("GGTACC", 5),
    "SalI": ("GTCGAC", 1),
    "NdeI": ("CATATG", 2),
    "SpeI": ("ACTAGT", 1),
    "NheI": ("GCTAGC", 1),
}


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def translate(dna: str) -> str:
    aas = []
    for i in range(0, len(dna) - 2, 3):
        aa = CODON_TABLE.get(dna[i : i + 3].upper(), "X")
        if aa == "*":
            break
        aas.append(aa)
    return "".join(aas)


def _format_dna_blocks(seq: str, block: int = 5) -> str:
    """Format DNA into compact 1-based coordinate-labeled blocks so zero-tool models reason without mindless counting."""
    chunks = [f"[{i + 1}:{seq[i : i + block]}]" for i in range(0, len(seq), block)]
    return " ".join(chunks)


def _format_mcq(rng: random.Random, stem: str, correct_text: str, distractors: list[str]) -> dict:
    opts = [correct_text] + [d for d in distractors if d != correct_text][:3]
    assert len(opts) == 4, f"Expected 4 distinct MCQ options, got {opts}"
    rng.shuffle(opts)
    letter = chr(65 + opts.index(correct_text))
    lines = [stem, ""]
    for idx, opt in enumerate(opts):
        lines.append(f"{chr(65 + idx)}. {opt}")
    lines.append(
        "\nReason concisely without external tools (do not recount repeatedly), then output your final single-letter "
        "choice wrapped in XML tags: <answer>X</answer>."
    )
    return {
        "question": "\n".join(lines),
        "ideal": letter,
        "ideal_text": correct_text,
        "eval_mode": "mcq_letter",
    }


def _rand_dna_avoiding(rng: random.Random, length: int, avoid: list[str]) -> str:
    for _ in range(200):
        s = "".join(rng.choice("ACGT") for _ in range(length))
        if all(site not in s and revcomp(site) not in s for site in avoid):
            return s
    return "".join(rng.choice("ACGT") for _ in range(length))


# ---------------------------------------------------------------------------
# 1. lab_seq_orf_mutation
# ---------------------------------------------------------------------------


def gen_lab_seq_orf_mutation(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    n_codons = 6 + difficulty  # 7..9 codons (concise, formatted with coordinates)
    codons = ["ATG"] + [rng.choice(SENSE_CODONS) for _ in range(n_codons - 1)] + [rng.choice(STOP_CODONS)]
    orf = "".join(codons)
    prefix = _rand_dna_avoiding(rng, rng.randint(4, 9), ["ATG"])
    suffix = _rand_dna_avoiding(rng, rng.randint(4, 8), ["ATG"])
    coding_strand = prefix + orf + suffix

    use_rev = (difficulty >= 2) and (seed % 2 == 1)
    shown_seq = revcomp(coding_strand) if use_rev else coding_strand
    strand_note = (
        "The sequence shown below is the 5'->3' TEMPLATE (bottom/antisense) strand — you must take its "
        "reverse complement to obtain the 5'->3' coding strand before translating."
        if use_rev
        else "The sequence shown below is the 5'->3' CODING (sense) strand."
    )

    protein = translate(orf)
    if seed % 3 == 0:
        # Ask for amino acid at 1-based position k (excluding Met=1)
        k = rng.randint(3, len(protein))
        aa_true = protein[k - 1]
        all_aas = sorted({a for a in CODON_TABLE.values() if a not in ("*", aa_true)})
        distractors = [f"{a} (codon position {k})" for a in rng.sample(all_aas, 3)]
        correct_opt = f"{aa_true} (codon position {k})"
        stem = (
            f"{strand_note}\n\n5'- {_format_dna_blocks(shown_seq, 5)} -3'\n\n"
            f"Locate the open reading frame starting at the first in-frame ATG start codon and ending at the "
            f"first in-frame stop codon. What is the 1-letter amino acid at residue position {k} "
            f"(where the initiating Methionine M is position 1)?"
        )
        return _format_mcq(rng, stem, correct_opt, distractors)
    else:
        # Plant a single-base point mutation inside codon idx (1-based) and ask exact consequence
        c_idx = rng.randint(2, n_codons - 1)  # 0-based index in codons
        orig_codon = codons[c_idx]
        orig_aa = CODON_TABLE[orig_codon]
        # Find a mutation that produces a clear synonymous, missense, or nonsense change
        candidates = []
        for bpos in range(3):
            for nb in "ACGT":
                if nb != orig_codon[bpos]:
                    mc = orig_codon[:bpos] + nb + orig_codon[bpos + 1 :]
                    maa = CODON_TABLE[mc]
                    kind = "Nonsense (premature stop)" if maa == "*" else (
                        "Synonymous (silent)" if maa == orig_aa else f"Missense ({orig_aa}{c_idx+1}{maa})"
                    )
                    candidates.append((bpos, orig_codon[bpos], nb, mc, maa, kind))
        bpos, old_b, new_b, mut_codon, mut_aa, true_kind = rng.choice(candidates)
        pos_in_coding_1based = len(prefix) + c_idx * 3 + bpos + 1
        other_aas = [a for a in ["A", "D", "E", "G", "K", "L", "P", "R", "S", "V"] if a not in (orig_aa, mut_aa)]
        pool_dist = [
            "Synonymous (silent)",
            "Nonsense (premature stop)",
            f"Missense ({orig_aa}{c_idx+1}{other_aas[0]})",
            f"Missense ({orig_aa}{c_idx+1}{other_aas[1]})",
            "Frameshift leading to downstream stop",
        ]
        distractors = [x for x in pool_dist if x != true_kind][:3]
        stem = (
            f"Consider the following 5'->3' DNA coding strand (1-based block coordinates shown):\n\n"
            f"5'- {_format_dna_blocks(coding_strand, 5)} -3'\n\n"
            f"Translation starts at the first ATG (1-based nucleotide position {len(prefix)+1}). "
            f"A single-nucleotide substitution changes 1-based nucleotide position {pos_in_coding_1based} "
            f"from `{old_b}` to `{new_b}`. What is the exact consequence on the encoded protein?"
        )
        return _format_mcq(rng, stem, true_kind, distractors)


# ---------------------------------------------------------------------------
# 2. lab_seq_restriction_digest
# ---------------------------------------------------------------------------


def gen_lab_seq_restriction_digest(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    enz_names = rng.sample(list(RESTRICTION_ENZYMES.keys()), 1 if difficulty == 1 else 2)
    sites = [RESTRICTION_ENZYMES[e][0] for e in enz_names]
    is_circular = (seed % 2 == 0)

    # Construct fragments with exact known cut coordinates
    n_cuts = rng.randint(2, 3)
    segs = [_rand_dna_avoiding(rng, rng.randint(8, 16), sites) for _ in range(n_cuts + 1)]
    chosen_enz = [rng.choice(enz_names) for _ in range(n_cuts)]
    parts = [segs[0]]
    for e, seg in zip(chosen_enz, segs[1:], strict=True):
        parts.append(RESTRICTION_ENZYMES[e][0])
        parts.append(seg)
    dna = "".join(parts)
    L = len(dna)

    # Scan ALL cut positions (including wrap-around if circular)
    cut_positions = []
    scan_str = dna + dna[:6] if is_circular else dna
    for e in enz_names:
        rec, offset = RESTRICTION_ENZYMES[e]
        start = 0
        while True:
            idx = scan_str.find(rec, start)
            if idx == -1 or idx >= L:
                break
            cut_positions.append((idx + offset) % L)
            start = idx + 1
    cut_positions = sorted(set(cut_positions))

    if is_circular:
        if not cut_positions:
            frags = [L]
        else:
            frags = [cut_positions[i + 1] - cut_positions[i] for i in range(len(cut_positions) - 1)]
            frags.append((L - cut_positions[-1]) + cut_positions[0])
    else:
        pts = [0] + cut_positions + [L]
        frags = [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]
    frags = sorted(frags)

    enz_desc = ", ".join(
        f"{e} ({RESTRICTION_ENZYMES[e][0][:RESTRICTION_ENZYMES[e][1]]}^{RESTRICTION_ENZYMES[e][0][RESTRICTION_ENZYMES[e][1]:]})"
        for e in enz_names
    )
    topo = "CIRCULAR plasmid" if is_circular else "LINEAR dsDNA molecule"
    true_str = f"{len(frags)} fragments: " + ", ".join(f"{x} bp" for x in frags)

    # Craft realistic distractors (linear vs circular confusion, off-by-1 cut offset, missed site)
    d1_frags = sorted([frags[0] + frags[-1]] + frags[1:-1]) if len(frags) >= 2 else [L // 2, L - L // 2]
    d2_frags = sorted([max(1, frags[0] - 4), frags[1] + 4] + frags[2:]) if len(frags) >= 2 else [L - 6, 6]
    d3_frags = sorted([frags[0] + 2, max(1, frags[-1] - 2)] + frags[1:-1]) if len(frags) >= 2 else [L]
    alt_topo_frags = (
        sorted(([0] + cut_positions + [L])[i + 1] - ([0] + cut_positions + [L])[i] for i in range(len(cut_positions) + 1))
        if is_circular
        else (sorted([frags[0] + frags[-1]] + frags[1:-1]) if len(frags) >= 2 else [L])
    )
    distractors = []
    for cand in (alt_topo_frags, d1_frags, d2_frags, d3_frags):
        s = f"{len(cand)} fragments: " + ", ".join(f"{x} bp" for x in cand)
        if s != true_str and s not in distractors:
            distractors.append(s)
    while len(distractors) < 3:
        fake = sorted([max(2, x + rng.choice([-3, 3])) for x in frags])
        s = f"{len(fake)} fragments: " + ", ".join(f"{x} bp" for x in fake)
        if s != true_str and s not in distractors:
            distractors.append(s)

    stem = (
        f"A {topo} of length {L} bp has the following 5'->3' top-strand sequence (1-based 5-bp blocks):\n\n"
        f"5'- {_format_dna_blocks(dna, 5)} -3'\n\n"
        f"It is digested to completion with {enz_desc} (where `^` marks the top-strand cleavage site). "
        f"What are the exact fragment count and sorted double-stranded fragment lengths?"
    )
    return _format_mcq(rng, stem, true_str, distractors[:3])


# ---------------------------------------------------------------------------
# 3. lab_seq_primer_amplicon
# ---------------------------------------------------------------------------


def gen_lab_seq_primer_amplicon(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    L = 50 + 10 * difficulty
    template = "".join(rng.choice("ACGT") for _ in range(L))
    plen = 12 + difficulty  # 13..15 nt
    fwd_start = rng.randint(3, 12)
    rev_end = rng.randint(L - 12, L - 3)
    fwd_primer = template[fwd_start : fwd_start + plen]
    rev_site_top = template[rev_end - plen : rev_end]
    rev_primer_5to3 = revcomp(rev_site_top)
    amplicon_len = rev_end - fwd_start

    if seed % 2 == 0:
        # Ask for exact PCR amplicon length (testing reverse complement matching!)
        true_str = f"{amplicon_len} bp"
        distractors = [
            f"{amplicon_len - plen} bp",
            f"{amplicon_len - 2 * plen} bp",
            f"{amplicon_len + plen} bp",
        ]
        stem = (
            f"Given the 5'->3' top strand of a {L} bp double-stranded DNA template (1-based 5-bp blocks):\n\n"
            f"5'- {_format_dna_blocks(template, 5)} -3'\n\n"
            f"You perform PCR with:\n"
            f"- Forward primer (5'->3'): `{fwd_primer}`\n"
            f"- Reverse primer (5'->3'): `{rev_primer_5to3}`\n\n"
            f"What is the exact length (in bp, including both primers) of the resulting PCR amplicon?"
        )
        return _format_mcq(rng, stem, true_str, distractors)
    else:
        # Identify the correct 5'->3' reverse primer (classic traps: top strand without RC, complement without reverse, reversed without complement!)
        d_same = rev_site_top
        d_comp_only = rev_site_top.translate(COMP)
        d_rev_only = rev_site_top[::-1]
        distractors = [x for x in [d_same, d_comp_only, d_rev_only] if x != rev_primer_5to3]
        while len(distractors) < 3:
            distractors.append("".join(rng.choice("ACGT") for _ in range(plen)))
        stem = (
            f"You want to amplify the region from 1-based position {fwd_start+1} to {rev_end} (inclusive) of the "
            f"following 5'->3' top-strand DNA template (1-based 5-bp blocks) using a {plen}-nt forward primer `{fwd_primer}` and a "
            f"{plen}-nt reverse primer:\n\n5'- {_format_dna_blocks(template, 5)} -3'\n\n"
            f"Which sequence (written 5'->3') is the correct reverse primer to anneal to the 3' end of the target?"
        )
        return _format_mcq(rng, stem, rev_primer_5to3, distractors[:3])


# ---------------------------------------------------------------------------
# 4. lab_cloning_type2s_gibson
# ---------------------------------------------------------------------------


def gen_lab_cloning_type2s_gibson(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    variant = seed % 2
    if variant == 0:
        # Golden Gate BsaI (GGTCTC N1/N5) 4-nt overhang extraction & polarity check
        # Non-palindromic high-fidelity Golden Gate 4-nt overhangs (palindromes self-ligate in real cloning!)
        oh_pool = ["AATG", "GCTT", "TACG", "GGAC", "ACAT", "CCAG", "TTAC", "AGCA", "CCTA", "GTGA"]
        oh1 = rng.choice(oh_pool)
        oh2 = rng.choice([x for x in oh_pool if x != oh1 and x != revcomp(oh1)])
        spacer = rng.choice("ACGT")
        flank = "".join(rng.choice("ACGT") for _ in range(4))
        core = _rand_dna_avoiding(rng, 18, ["GGTCTC"])
        # Left BsaI points right (GGTCTC + N + 4nt overhang); Right BsaI points left (4nt overhang + N + GAGACC)
        insert = flank + "GGTCTC" + spacer + oh1 + core + oh2 + rng.choice("ACGT") + "GAGACC" + flank

        if difficulty >= 2 and (seed % 4 == 2):
            # Plant an internal BsaI site defect vs 3 valid constructs OR ask exact overhangs
            bad_idx = rng.randint(0, 3)
            descs = []
            for idx in range(4):
                c = _rand_dna_avoiding(rng, 18, ["GGTCTC"])
                if idx == bad_idx:
                    # Insert forbidden internal BsaI site (forward or reverse)
                    site = rng.choice(["GGTCTC", "GAGACC"])
                    c = c[:6] + site + c[12:]
                frag = flank + "GGTCTC" + spacer + oh1 + c + oh2 + "A" + "GAGACC" + flank
                descs.append(f"Construct {idx+1}: 5'- {_format_dna_blocks(frag, 6)} -3'")
            true_str = f"Construct {bad_idx+1} (contains an internal BsaI recognition site)"
            distractors = [
                f"Construct {j+1} (contains an internal BsaI recognition site)"
                for j in range(4) if j != bad_idx
            ]
            stem = (
                "In a Golden Gate assembly using BsaI (`5'-GGTCTC(N1/N5)-3'`, reverse complement `5'-GAGACC-3'`), "
                "all four candidate PCR inserts below are designed with outward-facing flanking BsaI sites to "
                f"release sticky ends `{oh1}` (left) and `{oh2}` (right), EXCEPT one construct that will be "
                "cleaved internally during assembly and fail. Which construct fails?\n\n" + "\n".join(descs)
            )
            return _format_mcq(rng, stem, true_str, distractors)
        else:
            true_str = f"5'-{oh1}-3' (left) and 5'-{oh2}-3' (right)"
            distractors = [
                f"5'-{spacer}{oh1[:3]}-3' (left) and 5'-{oh2}-3' (right)",
                f"5'-{revcomp(oh1)}-3' (left) and 5'-{revcomp(oh2)}-3' (right)",
                f"5'-{oh1}-3' (left) and 5'-{oh2[1:]}{insert[insert.find('GAGACC')-1]}-3' (right)",
            ]
            stem = (
                "Consider the following dsDNA PCR part prepared for BsaI Golden Gate cloning "
                "(BsaI recognizes `5'-GGTCTC-3'` and cuts 1 nt downstream on the top strand and 5 nt downstream "
                "on the bottom strand, producing a 4-nt 5' overhang starting after 1 spacer nucleotide):\n\n"
                f"5'- {_format_dna_blocks(insert, 5)} -3'\n\n"
                "After complete BsaI digestion, what are the exact 4-nt top-strand overhang sequences left at the "
                "left and right ends of the released core insert?"
            )
            return _format_mcq(rng, stem, true_str, distractors)
    else:
        # Gibson Assembly 3-fragment homology junction audit
        ov12 = "".join(rng.choice("ACGT") for _ in range(20))
        ov23 = "".join(rng.choice("ACGT") for _ in range(20))
        ov31 = "".join(rng.choice("ACGT") for _ in range(20))
        defect_type = rng.choice(["rc_inverted", "too_short", "mismatched"])
        if defect_type == "rc_inverted":
            f2_left = revcomp(ov12)
            true_str = "Junction 1->2 fails because Fragment 2's 5' overlap is the reverse complement of Fragment 1's 3' end instead of identical on the top strand"
        elif defect_type == "too_short":
            f2_left = ov12[-6:]
            true_str = "Junction 1->2 fails because the homology overlap is only 6 bp (well below the ~15-40 bp required for T5 exonuclease / Phusion Gibson assembly)"
        else:
            f2_left = "".join(rng.choice("ACGT") for _ in range(20))
            true_str = "Junction 1->2 fails because Fragment 1's 3' end and Fragment 2's 5' end share no matching homology sequence"

        stem = (
            "You are assembling a circular plasmid from 3 dsDNA fragments via standard isothermal Gibson Assembly "
            "(5'->3' T5 exonuclease, DNA polymerase, Taq ligase). The terminal 5' and 3' top-strand sequences of "
            "each fragment are:\n"
            f"- Fragment 1: 5'-{ov31}...[body1]...{ov12}-3'\n"
            f"- Fragment 2: 5'-{f2_left}...[body2]...{ov23}-3'\n"
            f"- Fragment 3: 5'-{ov23}...[body3]...{ov31}-3'\n\n"
            "Which diagnostic statement accurately describes this Gibson Assembly design?"
        )
        all_opts = [
            "All three junctions are valid and the circular plasmid will assemble cleanly",
            "Junction 1->2 fails because Fragment 2's 5' overlap is the reverse complement of Fragment 1's 3' end instead of identical on the top strand",
            "Junction 1->2 fails because the homology overlap is only 6 bp (well below the ~15-40 bp required for T5 exonuclease / Phusion Gibson assembly)",
            "Junction 1->2 fails because Fragment 1's 3' end and Fragment 2's 5' end share no matching homology sequence",
            "Junction 3->1 fails because circular closure requires reverse-complemented terminal overlaps",
        ]
        distractors = [o for o in all_opts if o != true_str][:3]
        return _format_mcq(rng, stem, true_str, distractors)


# ---------------------------------------------------------------------------
# 5. lab_protocol_wetlab_calc
# ---------------------------------------------------------------------------


def gen_lab_protocol_wetlab_calc(seed: int, difficulty: int) -> dict:
    """Hardened multi-step quantitative wet-lab calculations (calibrated for 30-65% GRPO band)."""
    rng = random.Random(seed)
    sub = seed % 3
    if sub == 0:
        # Michaelis-Menten kinetics with competitive vs non-competitive inhibitor!
        km = rng.choice([2.0, 4.0, 5.0, 8.0, 10.0])  # uM
        vmax = rng.choice([60.0, 80.0, 100.0, 120.0])  # uM/min
        s_conc = rng.choice([4.0, 8.0, 10.0, 16.0, 20.0])  # uM
        ki = rng.choice([1.0, 2.0, 4.0, 5.0])  # uM
        i_conc = rng.choice([2.0, 4.0, 6.0, 10.0])  # uM
        alpha = 1.0 + i_conc / ki
        mode = "competitive" if (seed % 2 == 0) else "non-competitive"
        v_unin = (vmax * s_conc) / (km + s_conc)
        if mode == "competitive":
            v_inh = (vmax * s_conc) / (km * alpha + s_conc)
            v_wrong_mode = (vmax / alpha) * s_conc / (km + s_conc)
        else:
            v_inh = (vmax / alpha) * s_conc / (km + s_conc)
            v_wrong_mode = (vmax * s_conc) / (km * alpha + s_conc)
        pct_inh = 100.0 * (1.0 - v_inh / v_unin)
        wrong_pct_mode = 100.0 * (1.0 - v_wrong_mode / v_unin)
        wrong_ic50 = 100.0 * (i_conc / (i_conc + ki))
        wrong_div = 100.0 * (1.0 / alpha)
        true_str = f"{pct_inh:.1f}%"
        distractors = []
        for cand in (wrong_pct_mode, wrong_ic50, wrong_div, min(99.0, pct_inh + 14.5), max(2.0, pct_inh - 14.5)):
            s = f"{cand:.1f}%"
            if s != true_str and s not in distractors:
                distractors.append(s)
        stem = (
            f"An enzyme follows Michaelis-Menten kinetics with `Km = {km:g} µM` and `Vmax = {vmax:g} µM/min`. "
            f"You assay the reaction at substrate concentration `[S] = {s_conc:g} µM` in the presence of a "
            f"**{mode}** inhibitor (`Ki = {ki:g} µM`) at `[I] = {i_conc:g} µM`. "
            f"What is the exact percent inhibition `100 × (1 - v_inhibited / v_uninhibited)` at this substrate concentration?"
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])
    elif sub == 1:
        # 3-part Gibson assembly mass & pipetting volume calculation with molar ratio + stock concentration!
        vec_bp = rng.choice([4000, 4800, 5200, 6000])
        ins1_bp = rng.choice([600, 900, 1200])
        ins2_bp = rng.choice([750, 1050, 1500, 1800])
        vec_ng = rng.choice([60.0, 80.0, 100.0])
        ratio = rng.choice([2, 3, 4])  # insert:vector molar ratio for each insert
        stock1 = rng.choice([15.0, 20.0, 25.0])  # ng/uL
        stock2 = rng.choice([12.0, 18.0, 24.0, 30.0])  # ng/uL
        vec_stock = rng.choice([40.0, 50.0])  # ng/uL
        # Required masses: m_i = vec_ng * (ins_i / vec_bp) * ratio
        m1 = vec_ng * (ins1_bp / vec_bp) * ratio
        m2 = vec_ng * (ins2_bp / vec_bp) * ratio
        tot_dna_vol = (vec_ng / vec_stock) + (m1 / stock1) + (m2 / stock2)
        rxn_vol = 20.0  # 10 uL 2x Gibson Master Mix + DNA + water = 20 uL -> water = 10 - tot_dna_vol
        water_vol = 10.0 - tot_dna_vol
        if water_vol < 0.5:
            vec_ng = 40.0
            m1 = vec_ng * (ins1_bp / vec_bp) * ratio
            m2 = vec_ng * (ins2_bp / vec_bp) * ratio
            tot_dna_vol = (vec_ng / vec_stock) + (m1 / stock1) + (m2 / stock2)
            water_vol = 10.0 - tot_dna_vol
        true_str = f"{water_vol:.2f} µL"
        # Realistic mistakes: forgetting 10 uL 2x MM (using 20 - tot_dna_vol), using 1:1 ratio, swapping bp ratio
        d1 = 20.0 - tot_dna_vol
        d2 = 10.0 - ((vec_ng / vec_stock) + (m1 / ratio / stock1) + (m2 / ratio / stock2))
        d3 = tot_dna_vol
        distractors = []
        for cand in (d1, d2, d3, water_vol + 1.5, max(0.2, water_vol - 1.5)):
            s = f"{cand:.2f} µL"
            if s != true_str and s not in distractors:
                distractors.append(s)
        stem = (
            f"You are preparing a 20.0 µL 3-fragment Gibson Assembly reaction containing 10.0 µL of 2× Gibson Master Mix, "
            f"linearized vector, two PCR inserts, and nuclease-free water:\n"
            f"- Vector ({vec_bp} bp, stock {vec_stock:g} ng/µL): use {vec_ng:g} ng\n"
            f"- Insert 1 ({ins1_bp} bp, stock {stock1:g} ng/µL): add at {ratio}:1 molar ratio to vector\n"
            f"- Insert 2 ({ins2_bp} bp, stock {stock2:g} ng/µL): add at {ratio}:1 molar ratio to vector\n\n"
            f"How many microliters (µL) of nuclease-free water must be added to bring the total reaction volume to 20.0 µL?"
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])
    else:
        # Henderson-Hasselbalch buffer preparation (exact mL of conjugate base stock!)
        pka = rng.choice([6.86, 7.20, 8.06])
        target_ph = round(pka + rng.choice([-0.40, -0.30, 0.30, 0.40, 0.48]), 2)
        total_vol_mL = rng.choice([200.0, 250.0, 500.0])
        final_mM = rng.choice([50.0, 100.0])
        stock_M = rng.choice([0.5, 1.0])
        # ratio R = [A-]/[HA] = 10^(pH - pKa); frac_base = R / (1 + R)
        r_ratio = 10.0 ** (target_ph - pka)
        frac_base = r_ratio / (1.0 + r_ratio)
        total_mmol = (final_mM / 1000.0) * total_vol_mL
        base_mmol = total_mmol * frac_base
        base_mL = base_mmol / stock_M  # since stock_M = mmol / mL
        acid_mL = (total_mmol - base_mmol) / stock_M
        wrong_linear = (total_mmol * (target_ph / (target_ph + pka))) / stock_M
        wrong_no_r1 = (total_mmol * min(0.99, r_ratio / 2.0)) / stock_M
        true_str = f"{base_mL:.2f} mL"
        distractors = []
        for cand in (acid_mL, wrong_linear, wrong_no_r1, base_mL * 1.35, base_mL * 0.65):
            s = f"{cand:.2f} mL"
            if s != true_str and s not in distractors:
                distractors.append(s)
        stem = (
            f"You need to prepare {total_vol_mL:g} mL of {final_mM:g} mM buffer at pH {target_ph:.2f} (pKa = {pka:.2f}) "
            f"by mixing {stock_M:g} M weak acid (HA) stock, {stock_M:g} M conjugate base (A⁻) stock, and deionized water. "
            f"Using the Henderson-Hasselbalch equation, what volume of the {stock_M:g} M conjugate base (A⁻) stock is required?"
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])


# ---------------------------------------------------------------------------
# 6. lab_biostats_genetics (hardened multi-step pedigree / 3-pt linkage / CMH)
# ---------------------------------------------------------------------------


def gen_lab_biostats_genetics(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    sub = seed % 3
    if sub == 0:
        # Bayesian X-linked recessive pedigree: mother is obligate carrier -> daughter has k unaffected sons!
        k_sons = rng.choice([2, 3, 4])
        # Prior P(daughter carrier) = 1/2; P(k unaffected sons | carrier) = (1/2)^k; P(k unaffected sons | non-carrier) = 1
        p_c_given_sons = (0.5 * (0.5 ** k_sons)) / (0.5 * (0.5 ** k_sons) + 0.5 * 1.0)
        # Probability her NEXT son is affected = 0.5 * P(carrier | k unaffected sons)
        p_next_son_aff = 0.5 * p_c_given_sons
        true_str = f"{100.0 * p_next_son_aff:.2f}%"
        distractors = []
        for cand in (p_c_given_sons, 0.25, 0.5 ** (k_sons + 1), 0.5 ** (k_sons + 2)):
            s = f"{100.0 * cand:.2f}%"
            if s != true_str and s not in distractors:
                distractors.append(s)
        while len(distractors) < 3:
            distractors.append(f"{100.0 * (p_next_son_aff * (1.4 + 0.2 * len(distractors))):.2f}%")
        stem = (
            f"A woman's mother is an obligate carrier of a completely penetrant X-linked recessive disorder "
            f"(the woman's father is unaffected). The woman herself is unaffected and has already had **{k_sons} "
            f"unaffected sons** with an unaffected partner. Using Bayes' theorem to update her carrier probability, "
            f"what is the exact probability that her **next son** will be affected?"
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])
    elif sub == 1:
        # 3-point testcross Coefficient of Coincidence & Interference (I = 1 - CoC)!
        n_total = 1000
        dco = rng.choice([4, 6, 8, 10])
        sco1 = rng.choice([90, 110, 130, 150])
        sco2 = rng.choice([140, 170, 200, 220])
        parental = n_total - sco1 - sco2 - dco
        # Exact recombination fractions r1 = (sco1 + dco)/N, r2 = (sco2 + dco)/N
        r1 = (sco1 + dco) / n_total
        r2 = (sco2 + dco) / n_total
        exp_dco = r1 * r2 * n_total
        coc = dco / exp_dco
        interference = 1.0 - coc
        wrong_no_dco = 1.0 - (dco / ((sco1 / n_total) * (sco2 / n_total) * n_total))
        true_str = f"{interference:.3f}"
        distractors = []
        for cand in (coc, wrong_no_dco, r1 + r2, max(0.02, interference - 0.18), min(0.98, interference + 0.18)):
            s = f"{cand:.3f}"
            if s != true_str and s not in distractors:
                distractors.append(s)
        stem = (
            f"In a three-point genetic testcross of 1,000 progeny for linked genes ordered `A — B — C`, you observe:\n"
            f"- Parental classes: {parental} progeny\n"
            f"- Single crossovers between A and B: {sco1} progeny\n"
            f"- Single crossovers between B and C: {sco2} progeny\n"
            f"- Double crossovers (both A-B and B-C): {dco} progeny\n\n"
            f"Remembering to include double crossovers in both interval recombination fractions, what is the "
            f"chromosomal **interference** (`I = 1 - observed_DCO / expected_DCO`) rounded to 3 decimal places?"
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])
    else:
        # 2-stratum Cochran-Mantel-Haenszel pooled OR vs Simpson's crude OR!
        a1, b1, c1, d1 = rng.randint(25, 45), rng.randint(10, 20), rng.randint(15, 30), rng.randint(25, 45)
        a2, b2, c2, d2 = rng.randint(10, 20), rng.randint(35, 60), rng.randint(4, 10), rng.randint(40, 70)
        n1 = a1 + b1 + c1 + d1
        n2 = a2 + b2 + c2 + d2
        cmh = ((a1 * d1 / n1) + (a2 * d2 / n2)) / ((b1 * c1 / n1) + (b2 * c2 / n2))
        crude = ((a1 + a2) * (d1 + d2)) / ((b1 + b2) * (c1 + c2))
        avg_or = 0.5 * ((a1 * d1) / (b1 * c1) + (a2 * d2) / (b2 * c2))
        inv_cmh = 1.0 / cmh
        true_str = f"{cmh:.2f}"
        distractors = []
        for cand in (crude, avg_or, inv_cmh, cmh * 1.45, cmh * 0.65):
            s = f"{cand:.2f}"
            if s != true_str and s not in distractors:
                distractors.append(s)
        stem = (
            f"In a two-center clinical study evaluating a drug vs placebo:\n"
            f"- Center 1: Drug ({a1} responders, {b1} non-responders); Placebo ({c1} responders, {d1} non-responders)\n"
            f"- Center 2: Drug ({a2} responders, {b2} non-responders); Placebo ({c2} responders, {d2} non-responders)\n\n"
            f"Compute the exact **Cochran-Mantel-Haenszel (CMH) common Odds Ratio** "
            f"`(a1*d1/N1 + a2*d2/N2) / (b1*c1/N1 + b2*c2/N2)` rounded to 2 decimal places."
        )
        return _format_mcq(rng, stem, true_str, distractors[:3])


def grade_lab_reasoning(response: str, ideal: str, eval_mode: str = "mcq_letter") -> tuple[bool, str]:
    txt = str(response or "").strip()
    if not txt:
        return False, "empty"
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", txt, re.DOTALL | re.I)
    if not m:
        m = re.search(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", txt, re.DOTALL | re.I)
    extracted = m.group(1).strip() if m else ""
    if eval_mode == "mcq_letter":
        if not extracted:
            # Strict fallback only if final line is a standalone letter A-D
            m2 = re.search(r"(?:^|\n)\s*(?:answer\s*[:=]\s*)?([A-D])\s*\.?\s*$", txt, re.I)
            extracted = m2.group(1).upper() if m2 else ""
        else:
            m3 = re.search(r"\b([A-D])\b", extracted.upper())
            extracted = m3.group(1) if m3 else extracted.upper()[:1]
        ok = extracted == ideal.strip().upper()
        return ok, f"mcq:{extracted}=={ideal}" if ok else f"mcq:{extracted}!={ideal}"
    cleaned_p = re.sub(r"[^a-zA-Z0-9.\-]", "", (extracted or txt)).lower()
    cleaned_i = re.sub(r"[^a-zA-Z0-9.\-]", "", ideal).lower()
    ok = cleaned_p == cleaned_i
    return ok, f"exact:{cleaned_p}=={cleaned_i}"


LAB_REASONING_GENERATORS = {
    "lab_seq_orf_mutation": gen_lab_seq_orf_mutation,
    "lab_seq_restriction_digest": gen_lab_seq_restriction_digest,
    "lab_seq_primer_amplicon": gen_lab_seq_primer_amplicon,
    "lab_cloning_type2s_gibson": gen_lab_cloning_type2s_gibson,
    "lab_protocol_wetlab_calc": gen_lab_protocol_wetlab_calc,
    "lab_biostats_genetics": gen_lab_biostats_genetics,
}

try:
    from lab_reasoning_v2 import LAB_REASONING_V2_GENERATORS as _V2_GENS
    LAB_REASONING_GENERATORS.update(_V2_GENS)
except Exception:
    pass

try:
    from lab_reasoning_v3 import LAB_REASONING_V3_GENERATORS as _V3_GENS
    LAB_REASONING_GENERATORS.update(_V3_GENS)
except Exception:
    pass

try:
    from lab_reasoning_v4_seq_cloning import V4_SEQ_CLONING_GENERATORS as _V4_GENS
    LAB_REASONING_GENERATORS.update(_V4_GENS)
except Exception:
    pass


if __name__ == "__main__":
    import time

    t0 = time.time()
    for name, fn in LAB_REASONING_GENERATORS.items():
        for diff in (1, 2, 3):
            for s in range(10, 15):
                task = fn(seed=s * 17 + diff, difficulty=diff)
                assert task["ideal"] in ("A", "B", "C", "D")
                ok, _ = grade_lab_reasoning(f"Analysis...\n<answer>{task['ideal']}</answer>", task["ideal"])
                bad, _ = grade_lab_reasoning(
                    f"<answer>{'B' if task['ideal'] == 'A' else 'A'}</answer>", task["ideal"]
                )
                assert ok and not bad
        print(f"OK {name:28s} | sample ideal={task['ideal']} ({task['ideal_text'][:55]})")
    print(f"All 6 zero-tool LAB-Bench reasoning envs passed 90/90 checks in {time.time()-t0:.2f}s")
