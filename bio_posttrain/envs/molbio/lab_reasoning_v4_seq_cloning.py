#!/usr/bin/env python3
"""Programmatic Verifiable DNA/RNA/Protein Sequence & Molecular Cloning Reasoning Suite (V4).

Targets the exact capability gap diagnosed on LAB-Bench (`SeqQA` 228/600 `none` & `CloningScenarios`
22/33 `none` under thinking mode): trains concise, accurate, zero-tool sequence & plasmid reasoning
across `low`, `medium`, and `high` reasoning_effort so the model always computes exact sequence
results and emits `[ANSWER]<LETTER>[/ANSWER]` cleanly within its thinking budget.

100% programmatically generated from deterministic seeded random DNA/plasmids — ZERO overlap with
LAB-Bench or any external benchmark.
"""

from __future__ import annotations

import math
import random
from typing import Any

CODON_TABLE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

SENSE_CODONS = [c for c, aa in CODON_TABLE.items() if aa != "*"]
STOP_CODONS = ["TAA", "TAG", "TGA"]
COMP = str.maketrans("ACGT", "TGCA")

ENZYMES: dict[str, tuple[str, int]] = {
    "EcoRI": ("GAATTC", 1),
    "BamHI": ("GGATCC", 1),
    "HindIII": ("AAGCTT", 1),
    "XhoI": ("CTCGAG", 1),
    "PstI": ("CTGCAG", 5),
    "SalI": ("GTCGAC", 1),
    "KpnI": ("GGTACC", 5),
    "SacI": ("GAGCTC", 5),
    "NcoI": ("CCATGG", 1),
    "NdeI": ("CATATG", 2),
    "NotI": ("GCGGCCGC", 2),
}


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def translate(dna: str) -> str:
    aa = []
    for i in range(0, len(dna) - 2, 3):
        c = CODON_TABLE.get(dna[i : i + 3], "X")
        if c == "*":
            break
        aa.append(c)
    return "".join(aa)


def rand_dna(rng: random.Random, n: int, forbid: list[str] | None = None) -> str:
    forbid = forbid or []
    for _ in range(50):
        s = "".join(rng.choice("ACGT") for _ in range(n))
        if all(f not in s for f in forbid):
            return s
    s = "".join(rng.choice("ACGT") for _ in range(n))
    for f in forbid:
        while f in s:
            idx = s.index(f)
            alt = rng.choice([b for b in "ACGT" if b != s[idx]])
            s = s[:idx] + alt + s[idx + 1 :]
    return s


def rand_orf(rng: random.Random, n_codons: int) -> str:
    body = [rng.choice(SENSE_CODONS) for _ in range(n_codons - 2)]
    return "ATG" + "".join(body) + rng.choice(STOP_CODONS)


def _format_mcq(
    rng: random.Random,
    question: str,
    correct_choice: str,
    distractors: list[str],
    family: str,
    seed: int,
    difficulty: int,
    reasoning_effort: str,
) -> dict[str, Any]:
    seen = {correct_choice}
    clean_dist = []
    for d in distractors:
        if d not in seen:
            seen.add(d)
            clean_dist.append(d)
    while len(clean_dist) < 3:
        clean_dist.append(f"None of the above (variant {len(clean_dist)+1})")
    choices = [correct_choice] + clean_dist[:3]
    rng.shuffle(choices)
    letters = ["A", "B", "C", "D"]
    gold = letters[choices.index(correct_choice)]
    opt_block = "\n".join(f"{ltr}) {txt}" for ltr, txt in zip(letters, choices))
    prompt = (
        f"Task: {family} (Difficulty {difficulty}/3)\n"
        f"{question}\n\n"
        f"Choices:\n{opt_block}\n\n"
        "Reason concisely and directly without unnecessary repetition. "
        "Conclude with your final choice wrapped as `<answer>X</answer>` (and `[ANSWER]X[/ANSWER]`) "
        "where X is the single uppercase letter."
    )
    return {
        "family": family,
        "seed": seed,
        "difficulty": difficulty,
        "reasoning_effort": reasoning_effort,
        "prompt": prompt,
        "expected": gold,
        "ideal": gold,
        "ideal_text": correct_choice,
        "eval_mode": "mcq_letter",
        "answer_type": "exact_mcq",
        "choices": dict(zip(letters, choices)),
    }


def gen_orf_mutation(seed: int, difficulty: int = 2, effort: str = "low") -> dict[str, Any]:
    rng = random.Random(seed)
    n_codons = rng.randint(18, 28) if difficulty <= 2 else rng.randint(28, 42)
    orf = rand_orf(rng, n_codons)
    utr5 = rand_dna(rng, rng.randint(6, 15), forbid=["ATG"])
    utr3 = rand_dna(rng, rng.randint(6, 15))
    seq = utr5 + orf + utr3
    wt_prot = translate(orf)

    mode = rng.choice(["frameshift_del", "frameshift_ins", "nonsense_snp"])
    if mode == "frameshift_del":
        pos_in_orf = rng.randint(9, len(orf) - 18)
        del_len = rng.choice([1, 2])
        mut_orf = orf[:pos_in_orf] + orf[pos_in_orf + del_len :] + utr3
        mut_prot = translate(mut_orf)
        mut_pos_1b = len(utr5) + pos_in_orf + 1
        q = (
            f"A transcript fragment (5'->3', 1-indexed) is:\n`{seq}`\n\n"
            f"Translation starts at the first `ATG` (1-based nucleotide position {len(utr5)+1}). "
            f"A deletion removes {del_len} nt starting at 1-based position {mut_pos_1b} (i.e., removing `{seq[mut_pos_1b-1:mut_pos_1b-1+del_len]}`). "
            "How many amino acids long is the resulting translated polypeptide (excluding the stop codon, stopping at the first in-frame stop codon or end of sequence)?"
        )
        ans = len(mut_prot)
        cands = [f"{ans} aa", f"{len(wt_prot)} aa", f"{max(1, ans - 2)} aa", f"{ans + 3} aa", f"{max(1, ans + 1)} aa"]
        return _format_mcq(rng, q, cands[0], cands[1:], "seq_orf_translation_mutation", seed, difficulty, effort)
    elif mode == "frameshift_ins":
        pos_in_orf = rng.randint(9, len(orf) - 18)
        ins = rng.choice(["A", "C", "G", "T", "AT", "CG"])
        mut_orf = orf[:pos_in_orf] + ins + orf[pos_in_orf:] + utr3
        mut_prot = translate(mut_orf)
        mut_pos_1b = len(utr5) + pos_in_orf
        q = (
            f"A transcript fragment (5'->3', 1-indexed) is:\n`{seq}`\n\n"
            f"Translation starts at the first `ATG` (position {len(utr5)+1}). "
            f"An insertion adds `{ins}` immediately AFTER 1-based nucleotide position {mut_pos_1b}. "
            "What is the exact length (in amino acids, excluding stop) of the mutant polypeptide?"
        )
        ans = len(mut_prot)
        cands = [f"{ans} aa", f"{len(wt_prot)} aa", f"{ans + 2} aa", f"{max(1, ans - 3)} aa", f"{max(1, ans - 1)} aa"]
        return _format_mcq(rng, q, cands[0], cands[1:], "seq_orf_translation_mutation", seed, difficulty, effort)
    else:
        # Pick a sense codon whose 1-bp mutation creates a stop or missense
        codon_idx = rng.randint(4, n_codons - 5)
        wt_c = orf[codon_idx * 3 : codon_idx * 3 + 3]
        wt_aa = CODON_TABLE[wt_c]
        sub_i = rng.randint(0, 2)
        new_b = rng.choice([b for b in "ACGT" if b != wt_c[sub_i]])
        mut_c = wt_c[:sub_i] + new_b + wt_c[sub_i + 1 :]
        mut_aa = CODON_TABLE[mut_c]
        pos_1b = len(utr5) + codon_idx * 3 + sub_i + 1
        effect = (
            f"Nonsense ({wt_aa}{codon_idx+1}*)"
            if mut_aa == "*"
            else (f"Synonymous ({wt_aa}{codon_idx+1}{mut_aa})" if mut_aa == wt_aa else f"Missense ({wt_aa}{codon_idx+1}{mut_aa})")
        )
        alt_aas = [a for a in "ACDEFGHIKLMNPQRSTVWY" if a not in (wt_aa, mut_aa)]
        rng.shuffle(alt_aas)
        dists = [
            f"Synonymous ({wt_aa}{codon_idx+1}{wt_aa})",
            f"Nonsense ({wt_aa}{codon_idx+1}*)",
            f"Missense ({wt_aa}{codon_idx+1}{alt_aas[0]})",
            f"Missense ({wt_aa}{codon_idx+1}{alt_aas[1]})",
            f"Missense ({alt_aas[2]}{codon_idx+1}{mut_aa})",
        ]
        q = (
            f"Given the coding sequence fragment (5'->3', 1-indexed):\n`{seq}`\n\n"
            f"Translation starts at the first `ATG` (position {len(utr5)+1}). "
            f"A single nucleotide substitution changes 1-based position {pos_1b} from `{wt_c[sub_i]}` to `{new_b}`. "
            "What is the exact protein-level consequence (1-indexed residue number)?"
        )
        return _format_mcq(rng, q, effect, dists, "seq_orf_translation_mutation", seed, difficulty, effort)


def gen_restriction_digest(seed: int, difficulty: int = 2, effort: str = "low") -> dict[str, Any]:
    rng = random.Random(seed)
    enz_names = rng.sample(list(ENZYMES.keys()), k=2 if difficulty <= 2 else 3)
    sites = [ENZYMES[e][0] for e in enz_names]
    circular = rng.choice([True, False])

    # Place exact known cut coordinates on a synthetic backbone
    n_cuts = rng.randint(3, 5)
    segs = [rng.randint(80, 320) for _ in range(n_cuts + (0 if circular else 1))]
    parts = []
    cut_positions = []
    cur = 0
    chosen_enz = [rng.choice(enz_names) for _ in range(n_cuts)]
    for i in range(n_cuts):
        seg = rand_dna(rng, segs[i], forbid=sites)
        parts.append(seg)
        cur += len(seg)
        ename = chosen_enz[i]
        motif, offset = ENZYMES[ename]
        cut_positions.append(cur + offset)
        parts.append(motif)
        cur += len(motif)
    if not circular:
        tail = rand_dna(rng, segs[-1], forbid=sites)
        parts.append(tail)
        cur += len(tail)
    total_len = cur
    cut_positions.sort()
    if circular:
        frags = [cut_positions[i + 1] - cut_positions[i] for i in range(len(cut_positions) - 1)]
        frags.append((total_len - cut_positions[-1]) + cut_positions[0])
    else:
        pts = [0] + cut_positions + [total_len]
        frags = [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]
    frags.sort(reverse=True)
    desc_sites = ", ".join(f"{e} (cut at {p} bp)" for e, p in sorted(zip(chosen_enz, cut_positions), key=lambda x: x[1]))
    ans_str = ", ".join(f"{x} bp" for x in frags)

    # Plausible wrong distractors (linear/circular confusion, off-by-one cut, wrong wrap-around)
    wrong_alt = []
    if circular:
        pts = [0] + cut_positions + [total_len]
        lin_f = sorted([pts[i + 1] - pts[i] for i in range(len(pts) - 1)], reverse=True)
        wrong_alt.append(", ".join(f"{x} bp" for x in lin_f))
    else:
        circ_f = sorted([cut_positions[i + 1] - cut_positions[i] for i in range(len(cut_positions) - 1)] + [(total_len - cut_positions[-1]) + cut_positions[0]], reverse=True)
        wrong_alt.append(", ".join(f"{x} bp" for x in circ_f))
    f2 = list(frags)
    f2[0] += 6
    f2[-1] = max(10, f2[-1] - 6)
    wrong_alt.append(", ".join(f"{x} bp" for x in sorted(f2, reverse=True)))
    f3 = list(frags)
    f3[0] = max(10, f3[0] - 12)
    f3[1] += 12
    wrong_alt.append(", ".join(f"{x} bp" for x in sorted(f3, reverse=True)))

    topo = "circular plasmid" if circular else "linear DNA fragment"
    q = (
        f"A {topo} of total length **{total_len} bp** is completely digested with {', '.join(enz_names)}. "
        f"The exact 5'->3' cleavage positions (top-strand nick coordinates, 0-based from origin) are: {desc_sites}.\n\n"
        "What are the exact sorted fragment sizes (largest to smallest) expected on an agarose gel?"
    )
    return _format_mcq(rng, q, ans_str, wrong_alt, "seq_restriction_digest_gel", seed, difficulty, effort)


def gen_pcr_amplicon(seed: int, difficulty: int = 2, effort: str = "low") -> dict[str, Any]:
    rng = random.Random(seed)
    L = rng.randint(140, 240)
    template = rand_dna(rng, L)
    f_start = rng.randint(10, 45)
    f_len = rng.randint(18, 22)
    r_len = rng.randint(18, 22)
    r_end = rng.randint(f_start + 65, L - 8)
    fwd_bind = template[f_start : f_start + f_len]
    rev_bind = revcomp(template[r_end - r_len : r_end])
    ov_f = rand_dna(rng, rng.choice([0, 6, 9, 12]))
    ov_r = rand_dna(rng, rng.choice([0, 6, 8, 10]))
    fwd = ov_f + fwd_bind
    rev = ov_r + rev_bind
    amp_len = (r_end - f_start) + len(ov_f) + len(ov_r)
    q = (
        f"Given the double-stranded DNA template top strand (5'->3', length {L} bp):\n`{template}`\n\n"
        f"PCR is performed with:\n"
        f"- Forward primer (5'->3'): `{fwd}` (includes a {len(ov_f)}-nt 5' overhang)\n"
        f"- Reverse primer (5'->3'): `{rev}` (includes a {len(ov_r)}-nt 5' overhang)\n\n"
        "What is the exact length (in bp) of the final double-stranded PCR amplicon (including any 5' primer overhangs)?"
    )
    dists = [
        f"{r_end - f_start} bp",
        f"{amp_len - len(ov_f)} bp",
        f"{amp_len + f_len} bp",
        f"{amp_len - r_len} bp",
        f"{amp_len + 4} bp",
        f"{max(20, amp_len - 6)} bp",
    ]
    return _format_mcq(rng, q, f"{amp_len} bp", dists, "seq_pcr_amplicon_primer", seed, difficulty, effort)


def gen_golden_gate_cloning(seed: int, difficulty: int = 2, effort: str = "medium") -> dict[str, Any]:
    rng = random.Random(seed)
    # 4-nt overhangs for 3-part Golden Gate (Vector -> Insert1 -> Insert2 -> Vector)
    ov_pool = ["AATG", "GCTT", "CGTA", "TCCG", "GGAC", "TCAG", "CTGA", "AGTC", "GATG", "CCTA"]
    ovs = rng.sample(ov_pool, 4)
    # Introduce a deliberate defect OR valid scarless assembly
    defect = rng.choice(["ok", "mismatch_j2", "inverted_site", "internal_bsai", "frameshift_scar"])
    ins1_len = rng.choice([300, 450, 600])  # divisible by 3
    ins2_len = rng.choice([240, 360, 510])
    if defect == "frameshift_scar":
        ins1_len += rng.choice([1, 2])
    j1_l, j1_r = ovs[0], ovs[1]
    j2_l, j2_r = ovs[1], ovs[2]
    j3_l, j3_r = ovs[2], ovs[3]
    if defect == "mismatch_j2":
        j2_l = ovs[3] if ovs[3] != ovs[1] else "TTAA"

    vec_desc = f"Backbone linearized by BsaI leaving 5'-overhangs `{j1_l}` (upstream) and `{j3_r}` (downstream)."
    i1_desc = f"Insert 1 ({ins1_len} bp coding region, starts in-frame at `{j1_l}`, flanked by outward BsaI sites producing `{j1_l}` and `{j1_r}`" + (
        ", and contains an UNMUTATED internal `GGTCTC` site at bp 120)." if defect == "internal_bsai" else ")."
    )
    i2_desc = (
        f"Insert 2 ({ins2_len} bp coding region, flanked by BsaI sites with `{j2_l}` and `{j2_r}`, "
        + ("but the downstream BsaI site is oriented INWARD so it remains inside the assembled plasmid)." if defect == "inverted_site" else "both outward-facing).")
    )
    i3_desc = f"Insert 3 (terminator tag, flanked by outward BsaI sites producing `{j3_l}` and `{j3_r}`)."

    label_map = {
        "ok": "Clean scarless in-frame assembly succeeds with high efficiency",
        "mismatch_j2": f"Ligation fails between Insert 1 (`{j1_r}`) and Insert 2 (`{j2_l}`) due to non-complementary 4-nt overhangs",
        "inverted_site": "Downstream BsaI site on Insert 2 is retained inside the product, causing repeated re-cleavage during cycling",
        "internal_bsai": "Internal BsaI recognition site (`GGTCTC`) in Insert 1 causes internal cleavage and truncated/failed assembly",
        "frameshift_scar": f"Assembly ligates cleanly, but Insert 1 length ({ins1_len} bp, not divisible by 3) causes a downstream reading frameshift",
    }
    ans = label_map[defect]
    dists = [v for k, v in label_map.items() if k != defect]
    rng.shuffle(dists)
    q = (
        "You are auditing a 3-insert BsaI Golden Gate assembly designed to express an in-frame fusion protein:\n"
        f"- {vec_desc}\n"
        f"- {i1_desc}\n"
        f"- {i2_desc}\n"
        f"- {i3_desc}\n\n"
        "What is the exact predicted outcome of this one-pot BsaI + T4 DNA ligase thermocycling reaction?"
    )
    return _format_mcq(rng, q, ans, dists[:3], "seq_golden_gate_gibson", seed, difficulty, effort)


def gen_splicing_isoform(seed: int, difficulty: int = 2, effort: str = "medium") -> dict[str, Any]:
    rng = random.Random(seed)
    n_exons = rng.randint(4, 6)
    exons = []
    cur = 100
    for i in range(n_exons):
        elen = rng.randint(45, 195)
        exons.append((i + 1, cur, cur + elen - 1, elen))
        cur += elen + rng.randint(250, 900)
    skip_idx = rng.randint(2, n_exons - 1)
    skipped_len = exons[skip_idx - 1][3]
    wt_mrna = sum(e[3] for e in exons)
    mut_mrna = wt_mrna - skipped_len
    frameshift = (skipped_len % 3) != 0
    wt_aa = wt_mrna // 3
    if not frameshift:
        ans = f"In-frame deletion of {skipped_len // 3} aa; mutant mRNA = {mut_mrna} nt"
    else:
        ans = f"Frameshift ({skipped_len} nt mod 3 = {skipped_len % 3}); mutant mRNA = {mut_mrna} nt"

    ex_lines = "\n".join(f"- Exon {i}: {s}–{e} ({l} nt)" for i, s, e, l in exons)
    dists = [
        f"In-frame deletion of {skipped_len // 3} aa; mutant mRNA = {mut_mrna} nt",
        f"Frameshift ({skipped_len} nt mod 3 = {1 if skipped_len % 3 == 0 else (skipped_len % 3)}); mutant mRNA = {mut_mrna} nt",
        f"In-frame deletion of {(skipped_len // 3) + 1} aa; mutant mRNA = {wt_mrna - skipped_len + 3} nt",
        f"Frameshift ({skipped_len} nt mod 3 = {(skipped_len + 1) % 3 or 1}); mutant mRNA = {wt_mrna} nt",
        f"No change in coding frame; mutant mRNA = {wt_mrna + skipped_len} nt",
    ]
    q = (
        f"A multi-exon gene has the following coding exons (1-based inclusive genomic coordinates, full CDS starts at base 1 of Exon 1, WT CDS = {wt_mrna} nt = {wt_aa} codons):\n"
        f"{ex_lines}\n\n"
        f"A splice-donor mutation at the 5' end of Intron {skip_idx} causes complete skipping of **Exon {skip_idx}**.\n"
        "What is the exact effect on the mature mRNA length and reading frame?"
    )
    return _format_mcq(rng, q, ans, dists, "seq_splicing_exon_isoform", seed, difficulty, effort)


def gen_crispr_cut_site(seed: int, difficulty: int = 2, effort: str = "high") -> dict[str, Any]:
    rng = random.Random(seed)
    L = rng.randint(90, 140)
    seq = rand_dna(rng, L)
    # Plant a clean unique 20-nt protospacer + NGG PAM on top or bottom strand
    strand = rng.choice(["top", "bottom"])
    spacer_start = rng.randint(25, L - 35)
    protospacer = seq[spacer_start : spacer_start + 20]
    pam_base = rng.choice("ACGT")
    if strand == "top":
        seq = seq[: spacer_start + 20] + pam_base + "GG" + seq[spacer_start + 23 :]
        sgrna = protospacer
        # SpCas9 cuts 3 bp upstream of PAM -> between 1-based (spacer_start + 17) and (spacer_start + 18)
        cut_left = spacer_start + 17
        cut_right = spacer_start + 18
    else:
        # Bottom strand 5'->3' protospacer + NGG corresponds on top strand to CCN + revcomp(sgrna)
        seq = seq[:spacer_start] + "CC" + pam_base + seq[spacer_start + 3 :]
        sgrna = revcomp(seq[spacer_start + 3 : spacer_start + 23])
        # Cut is 3 bp upstream of PAM on bottom strand = 3 bp downstream of CCN on top strand -> between (spacer_start + 6) and (spacer_start + 7)
        cut_left = spacer_start + 6
        cut_right = spacer_start + 7

    ans = f"Between 1-based positions {cut_left} and {cut_right} ({strand} strand PAM)"
    dists = [
        f"Between 1-based positions {cut_left + 3} and {cut_right + 3} ({strand} strand PAM)",
        f"Between 1-based positions {max(1, cut_left - 3)} and {max(2, cut_right - 3)} ({strand} strand PAM)",
        f"Between 1-based positions {cut_left} and {cut_right} ({'bottom' if strand == 'top' else 'top'} strand PAM)",
        f"Between 1-based positions {spacer_start + 1} and {spacer_start + 2} ({strand} strand PAM)",
    ]
    q = (
        f"Given the double-stranded genomic target (top strand 5'->3', 1-indexed, length {len(seq)} bp):\n`{seq}`\n\n"
        f"Wild-type SpCas9 (5'-NGG-3' PAM; blunt DSB exactly 3 bp upstream of the PAM) is programmed with the 20-nt spacer (5'->3'):\n`{sgrna}`\n\n"
        "Where on the 1-indexed top-strand coordinate system does SpCas9 introduce the double-strand break?"
    )
    return _format_mcq(rng, q, ans, dists, "seq_crispr_sgrna_offtarget", seed, difficulty, effort)


def gen_six_frame_peptide(seed: int, difficulty: int = 3, effort: str = "high") -> dict[str, Any]:
    rng = random.Random(seed)
    # Build a 96-126 bp DNA sequence and embed a unique 6-aa motif in a known frame (+1/+2/+3/-1/-2/-3)
    target_aa = "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(6))
    aa_to_codons: dict[str, list[str]] = {}
    for c, a in CODON_TABLE.items():
        if a != "*":
            aa_to_codons.setdefault(a, []).append(c)
    motif_dna = "".join(rng.choice(aa_to_codons[a]) for a in target_aa)

    frame_label = rng.choice(["+1", "+2", "+3", "-1", "-2", "-3"])
    offset = int(frame_label[1]) - 1
    pre_codons = rng.randint(4, 8)
    post_codons = rng.randint(4, 8)
    body = (
        rand_dna(rng, offset)
        + "".join(rng.choice(SENSE_CODONS) for _ in range(pre_codons))
        + motif_dna
        + "".join(rng.choice(SENSE_CODONS) for _ in range(post_codons))
    )
    dna = body if frame_label.startswith("+") else revcomp(body)
    # Verify exact frame uniqueness across all 6 frames
    hits = []
    for sign, s in [("+", dna), ("-", revcomp(dna))]:
        for off in range(3):
            prot = "".join(CODON_TABLE.get(s[i : i + 3], "X") for i in range(off, len(s) - 2, 3))
            if target_aa in prot:
                hits.append(f"{sign}{off+1}")
    ans = hits[0] if len(hits) == 1 else frame_label
    all_frames = ["+1", "+2", "+3", "-1", "-2", "-3"]
    dists = [f for f in all_frames if f != ans]
    rng.shuffle(dists)
    q = (
        f"Given the double-stranded DNA sequence (top strand 5'->3', length {len(dna)} bp):\n`{dna}`\n\n"
        f"In which reading frame (`+1`, `+2`, `+3` on the top strand 5'->3', or `-1`, `-2`, `-3` on the reverse-complement strand 5'->3') "
        f"is the exact hexapeptide motif **`{target_aa}`** encoded?"
    )
    return _format_mcq(rng, q, ans, dists[:3], "seq_six_frame_motif", seed, difficulty, effort)


V4_SEQ_CLONING_GENERATORS = {
    "seq_orf_translation_mutation": gen_orf_mutation,
    "seq_restriction_digest_gel": gen_restriction_digest,
    "seq_pcr_amplicon_primer": gen_pcr_amplicon,
    "seq_golden_gate_gibson": gen_golden_gate_cloning,
    "seq_splicing_exon_isoform": gen_splicing_isoform,
    "seq_crispr_sgrna_offtarget": gen_crispr_cut_site,
    "seq_six_frame_motif": gen_six_frame_peptide,
}


def build_task(family: str, difficulty: int, seed: int, reasoning_effort: str = "low") -> dict[str, Any]:
    return V4_SEQ_CLONING_GENERATORS[family](seed=seed, difficulty=difficulty, effort=reasoning_effort)


if __name__ == "__main__":
    for fam in V4_SEQ_CLONING_GENERATORS:
        t = build_task(fam, 2, 42, "medium")
        print(f"[OK] {fam:30s} -> gold={t['expected']} | prompt_len={len(t['prompt'])}")
