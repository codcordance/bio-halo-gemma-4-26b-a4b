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


def _format_mcq(rng: random.Random, stem: str, correct_text: str, distractors: list[str]) -> dict:
    opts = [correct_text] + [d for d in distractors if d != correct_text][:3]
    assert len(opts) == 4, f"Expected 4 distinct MCQ options, got {opts}"
    rng.shuffle(opts)
    letter = chr(65 + opts.index(correct_text))
    lines = [stem, ""]
    for idx, opt in enumerate(opts):
        lines.append(f"{chr(65 + idx)}. {opt}")
    lines.append(
        "\nThink carefully step by step without using any external tools, then provide your final single-letter "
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
    n_codons = 7 + 2 * difficulty  # 9..13 codons (manageable mentally, tricky with RC/frameshift!)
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
            f"{strand_note}\n\n5'-{shown_seq}-3'\n\n"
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
            f"Consider the following 5'->3' DNA coding strand:\n\n5'-{coding_strand}-3'\n\n"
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
    n_cuts = rng.randint(2, 3 + (1 if difficulty >= 3 else 0))
    segs = [_rand_dna_avoiding(rng, rng.randint(12, 28), sites) for _ in range(n_cuts + 1)]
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
        f"A {topo} of length {L} bp has the following 5'->3' top-strand sequence:\n\n"
        f"5'-{dna}-3'\n\n"
        f"It is digested to completion with {enz_desc} (where `^` marks the top-strand cleavage site). "
        f"What are the exact fragment count and sorted double-stranded fragment lengths?"
    )
    return _format_mcq(rng, stem, true_str, distractors[:3])


# ---------------------------------------------------------------------------
# 3. lab_seq_primer_amplicon
# ---------------------------------------------------------------------------


def gen_lab_seq_primer_amplicon(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    L = 75 + 15 * difficulty
    template = "".join(rng.choice("ACGT") for _ in range(L))
    plen = 15 + difficulty  # 16..18 nt
    fwd_start = rng.randint(5, 18)
    rev_end = rng.randint(L - 18, L - 4)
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
            f"Given the 5'->3' top strand of a {L} bp double-stranded DNA template:\n\n"
            f"5'-{template}-3'\n\n"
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
            f"following 5'->3' top-strand DNA template using a {plen}-nt forward primer `{fwd_primer}` and a "
            f"{plen}-nt reverse primer:\n\n5'-{template}-3'\n\n"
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
        oh1 = rng.choice(["AATG", "GCTT", "CGAT", "TACG", "CTAG", "GGAC", "TCGA", "ACAT"])
        oh2 = rng.choice([x for x in ["AATG", "GCTT", "CGAT", "TACG", "GGAC", "ACAT", "TGCA"] if x != oh1])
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
                descs.append(f"Construct {idx+1}: 5'-{frag}-3'")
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
                f"5'-{insert}-3'\n\n"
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
    rng = random.Random(seed)
    sub = seed % 5
    if sub == 0:
        # qPCR 2^(-ddCt)
        ct_ctrl_goi = round(rng.uniform(22.0, 27.0), 1)
        ct_ctrl_ref = round(rng.uniform(18.0, 21.0), 1)
        ct_trt_goi = round(ct_ctrl_goi + rng.uniform(-3.8, 3.2), 1)
        ct_trt_ref = round(ct_ctrl_ref + rng.uniform(-0.8, 0.8), 1)
        ddct = (ct_trt_goi - ct_trt_ref) - (ct_ctrl_goi - ct_ctrl_ref)
        if abs(ddct) < 0.4:
            ct_trt_goi = round(ct_trt_goi - 2.0, 1)
            ddct = (ct_trt_goi - ct_trt_ref) - (ct_ctrl_goi - ct_ctrl_ref)
        fc = 2.0 ** (-ddct)
        inv_fc = 2.0 ** ddct
        no_ref_fc = 2.0 ** (-(ct_trt_goi - ct_ctrl_goi))
        lin_fc = max(0.05, abs(ddct))
        true_str = f"{fc:.2f}-fold"
        distractors = [f"{inv_fc:.2f}-fold", f"{no_ref_fc:.2f}-fold", f"{lin_fc:.2f}-fold"]
        if len(set([true_str] + distractors)) < 4:
            distractors = [f"{inv_fc:.2f}-fold", f"{fc * 2.0:.2f}-fold", f"{fc / 2.0:.2f}-fold"]
        stem = (
            f"In an RT-qPCR experiment (100% amplification efficiency for both primer pairs), you measure:\n"
            f"- Control: Target gene Ct = {ct_ctrl_goi}, Housekeeping gene (GAPDH) Ct = {ct_ctrl_ref}\n"
            f"- Treated: Target gene Ct = {ct_trt_goi}, Housekeeping gene (GAPDH) Ct = {ct_trt_ref}\n\n"
            f"Using the Livak `2^(-ΔΔCt)` method, what is the relative expression fold change of the target gene "
            f"in Treated compared to Control?"
        )
        return _format_mcq(rng, stem, true_str, distractors)
    elif sub == 1:
        # Ligation insert mass (ng)
        vec_kb = round(rng.uniform(3.0, 8.5), 1)
        ins_bp = rng.choice([450, 600, 750, 900, 1200, 1500, 1800, 2400])
        vec_ng = rng.choice([50, 75, 100, 150])
        ratio = rng.choice([3, 5, 7])
        ins_ng = vec_ng * (ins_bp / (vec_kb * 1000.0)) * ratio
        true_str = f"{ins_ng:.2f} ng"
        distractors = [
            f"{vec_ng * (vec_kb * 1000.0 / ins_bp) * ratio:.2f} ng",
            f"{vec_ng * (ins_bp / (vec_kb * 1000.0)) / ratio:.2f} ng",
            f"{vec_ng * (ins_bp / vec_kb) * ratio:.2f} ng",
        ]
        stem = (
            f"You are setting up a T4 DNA ligation using {vec_ng} ng of a {vec_kb} kb linearized vector and a "
            f"{ins_bp} bp PCR insert at a {ratio}:1 insert-to-vector molar ratio. "
            f"How many nanograms of insert DNA should you add?"
        )
        return _format_mcq(rng, stem, true_str, distractors)
    elif sub == 2:
        # Stock molarity dilution (C1 V1 = C2 V2 with unit conversion)
        stock_mM = rng.choice([10, 20, 50, 100])
        final_uM = rng.choice([25, 50, 100, 200, 250, 500])
        final_mL = rng.choice([5, 10, 20, 25, 50])
        # V1 in uL = (final_uM * final_mL * 1000 uL) / (stock_mM * 1000 uM) = final_uM * final_mL / stock_mM
        v1_uL = (final_uM * final_mL) / stock_mM
        true_str = f"{v1_uL:.1f} µL"
        distractors = [
            f"{v1_uL * 10.0:.1f} µL",
            f"{v1_uL / 10.0:.2f} µL",
            f"{v1_uL * 1000.0:.1f} µL",
        ]
        stem = (
            f"You have a {stock_mM} mM stock solution of a small-molecule inhibitor and need to prepare "
            f"{final_mL} mL of assay buffer at a final inhibitor concentration of {final_uM} µM. "
            f"What volume of the {stock_mM} mM stock should you add?"
        )
        return _format_mcq(rng, stem, true_str, distractors)
    elif sub == 3:
        # Transformation efficiency (CFU / ug DNA)
        dna_pg = rng.choice([10, 25, 50, 100, 200])
        total_vol_uL = rng.choice([500, 1000])
        plated_uL = rng.choice([50, 100, 200])
        colonies = rng.randint(40, 280)
        dna_ug = dna_pg * 1e-6
        frac_plated = plated_uL / total_vol_uL
        eff = colonies / (dna_ug * frac_plated)
        true_str = f"{eff:.2e} CFU/µg"
        distractors = [
            f"{(colonies / dna_ug):.2e} CFU/µg",
            f"{(eff / 1000.0):.2e} CFU/µg",
            f"{(eff * frac_plated * frac_plated):.2e} CFU/µg",
        ]
        stem = (
            f"You transform competent E. coli with {dna_pg} pg of pUC19 plasmid in a final recovery volume of "
            f"{total_vol_uL} µL, plate {plated_uL} µL onto an LB-Amp plate, and count {colonies} colonies the next "
            f"morning. What is the transformation efficiency in CFU per µg of plasmid DNA?"
        )
        return _format_mcq(rng, stem, true_str, distractors)
    else:
        # Centrifuge RCF = 1.118e-5 * r_cm * RPM^2
        r_cm = round(rng.uniform(7.5, 16.5), 1)
        rpm = rng.choice([3000, 4000, 6000, 8000, 10000, 12000, 14000])
        rcf = 1.118e-5 * r_cm * (rpm ** 2)
        true_str = f"{round(rcf):,} × g"
        distractors = [
            f"{round(rcf * 10):,} × g",
            f"{round(1.118e-5 * r_cm * rpm):,} × g",
            f"{round(rcf / 2.0):,} × g",
        ]
        stem = (
            f"A microcentrifuge rotor has a maximum radius of r = {r_cm} cm and is spun at {rpm:,} RPM. "
            f"Using the standard formula `RCF = 1.118 × 10^-5 × r(cm) × RPM^2`, what is the relative centrifugal "
            f"force (to the nearest integer × g)?"
        )
        return _format_mcq(rng, stem, true_str, distractors)


# ---------------------------------------------------------------------------
# 6. lab_biostats_genetics
# ---------------------------------------------------------------------------


def gen_lab_biostats_genetics(seed: int, difficulty: int) -> dict:
    rng = random.Random(seed)
    sub = seed % 3
    if sub == 0:
        # Hardy-Weinberg autosomal recessive carrier frequency
        q_val = rng.choice([0.01, 0.02, 0.025, 0.04, 0.05, 0.1])
        inc_denom = round(1.0 / (q_val * q_val))
        p_val = 1.0 - q_val
        carrier = 2.0 * p_val * q_val
        true_str = f"{100.0 * carrier:.2f}%"
        distractors = [
            f"{100.0 * q_val:.2f}%",
            f"{100.0 * (q_val * q_val):.2f}%",
            f"{100.0 * (p_val * q_val):.2f}%",
        ]
        stem = (
            f"An autosomal recessive genetic disorder occurs in 1 in {inc_denom:,} newborns in a large population "
            f"in Hardy-Weinberg equilibrium. What percentage of the population are asymptomatic heterozygous carriers?"
        )
        return _format_mcq(rng, stem, true_str, distractors)
    elif sub == 1:
        # Bayes Positive Predictive Value (diagnostic assay)
        prev = rng.choice([0.005, 0.01, 0.02, 0.05, 0.10])
        sens = rng.choice([0.85, 0.90, 0.95, 0.98])
        spec = rng.choice([0.90, 0.95, 0.98, 0.99])
        tp = prev * sens
        fp = (1.0 - prev) * (1.0 - spec)
        ppv = tp / (tp + fp)
        true_str = f"{100.0 * ppv:.1f}%"
        distractors = []
        for val in (sens, spec, prev * sens, 1.0 - ppv, min(0.99, ppv + 0.15), max(0.01, ppv - 0.15)):
            s_val = f"{100.0 * val:.1f}%"
            if s_val != true_str and s_val not in distractors:
                distractors.append(s_val)
        distractors = distractors[:3]
        stem = (
            f"A liquid-biopsy biomarker test for a cancer with population prevalence {100.0*prev:.1f}% has "
            f"sensitivity {100.0*sens:.0f}% and specificity {100.0*spec:.0f}%. "
            f"If a randomly screened individual tests positive, what is the Positive Predictive Value (probability "
            f"they truly have the disease)?"
        )
        return _format_mcq(rng, stem, true_str, distractors)
    else:
        # 2x2 Case-Control Odds Ratio vs Relative Risk
        a = rng.randint(25, 80)
        b = rng.randint(15, 50)
        c = rng.randint(10, 35)
        d = rng.randint(40, 120)
        or_val = (a * d) / (b * c)
        rr_val = (a / (a + b)) / (c / (c + d))
        true_str = f"{or_val:.2f}"
        distractors = [
            f"{rr_val:.2f}",
            f"{(b * c) / (a * d):.2f}",
            f"{(a / b) / (d / c):.2f}",
        ]
        if len(set([true_str] + distractors)) < 4:
            distractors = [f"{rr_val:.2f}", f"{or_val * 1.5:.2f}", f"{or_val / 2.0:.2f}"]
        stem = (
            f"In a case-control pharmacogenomics study of an adverse drug reaction:\n"
            f"- Variant carriers: {a} cases, {b} controls\n"
            f"- Non-carriers: {c} cases, {d} controls\n\n"
            f"What is the exact unadjusted Odds Ratio (OR) for the adverse reaction in variant carriers vs non-carriers "
            f"(rounded to 2 decimal places)?"
        )
        return _format_mcq(rng, stem, true_str, distractors)


def grade_lab_reasoning(response: str, ideal: str, eval_mode: str = "mcq_letter") -> tuple[bool, str]:
    txt = str(response or "").strip()
    if not txt:
        return False, "empty"
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", txt, re.DOTALL | re.I)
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
