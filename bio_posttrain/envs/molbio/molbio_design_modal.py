"""
MolBio-Design-RL: 4 Multi-Turn Molecular Biology & Synthetic Biology Design RL Environments!
Runs on fast CPU Modal sandboxes with 100% deterministic biophysical & sequence verifiers (Biopython):
  1. pcr_primer_design         : Design Fwd+Rev PCR primers spanning a target mutation (NN Tm, GC clamp, no dimer/off-targets)
  2. codon_optimization_cloning: Optimize CDS for host CAI, GC window balance, zero forbidden Golden-Gate/Gibson sites & homopolymers
  3. amp_peptide_design        : Iteratively mutate a parent peptide to hit therapeutic charge, pI, GRAVY, hydrophobic moment μH, stability
  4. crispr_grna_hdr_design    : Select optimal SpCas9 20nt+NGG spacer near mutation (0 off-targets) + synonymous PAM-disrupting HDR donor

Supports pass@8 Gemma 4 calibration, Nebius teacher rollout generation, and large RL task-pool export!
"""

import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

app = modal.App("molbio-design-rl-factory")

molbio_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("biopython", "numpy", "scipy")
)

BASE = str(Path(__file__).resolve().parents[1])
CPU_COST_PER_SEC = 2.0 * 0.0000131 + 4.0 * 0.00000222

ECOLI_CODON_WEIGHTS = {
    "A": {"GCG": 1.00, "GCC": 0.76, "GCA": 0.60, "GCT": 0.45},
    "C": {"TGC": 1.00, "TGT": 0.78},
    "D": {"GAT": 1.00, "GAC": 0.59},
    "E": {"GAA": 1.00, "GAG": 0.45},
    "F": {"TTT": 1.00, "TTC": 0.74},
    "G": {"GGC": 1.00, "GGT": 0.84, "GGG": 0.37, "GGA": 0.27},
    "H": {"CAT": 1.00, "CAC": 0.75},
    "I": {"ATT": 1.00, "ATC": 0.83, "ATA": 0.14},
    "K": {"AAA": 1.00, "AAG": 0.31},
    "L": {"CTG": 1.00, "TTA": 0.26, "TTG": 0.26, "CTT": 0.21, "CTC": 0.21, "CTA": 0.07},
    "M": {"ATG": 1.00},
    "N": {"AAC": 1.00, "AAT": 0.82},
    "P": {"CCG": 1.00, "CCA": 0.36, "CCT": 0.30, "CCC": 0.24},
    "Q": {"CAG": 1.00, "CAA": 0.53},
    "R": {"CGT": 1.00, "CGC": 1.05, "CGG": 0.26, "CGA": 0.17, "AGA": 0.10, "AGG": 0.06},
    "S": {"AGC": 1.00, "TCT": 0.53, "TCC": 0.54, "TCG": 0.56, "AGT": 0.55, "TCA": 0.45},
    "T": {"ACC": 1.00, "ACG": 0.62, "ACT": 0.38, "ACA": 0.30},
    "V": {"GTG": 1.00, "GTT": 0.70, "GTC": 0.58, "GTA": 0.41},
    "W": {"TGG": 1.00},
    "Y": {"TAT": 1.00, "TAC": 0.75},
}
# Normalize max weight per AA to 1.0
for _aa, _d in ECOLI_CODON_WEIGHTS.items():
    _mx = max(_d.values())
    for _c in _d:
        _d[_c] = round(_d[_c] / _mx, 4)

CODON_TO_AA = {c: aa for aa, d in ECOLI_CODON_WEIGHTS.items() for c in d}
CODON_TO_AA.update({"TAA": "*", "TAG": "*", "TGA": "*"})

RESTRICTION_SITES = {
    "EcoRI": "GAATTC",
    "BamHI": "GGATCC",
    "BsaI": "GGTCTC",
    "BsmBI": "CGTCTC",
    "HindIII": "AAGCTT",
    "NotI": "GCGGCCGC",
    "XhoI": "CTCGAG",
}

EISENBERG_H = {
    "A": 0.62, "C": 0.29, "D": -0.90, "E": -0.74, "F": 1.19, "G": 0.48, "H": -0.40,
    "I": 1.38, "K": -1.50, "L": 1.06, "M": 0.64, "N": -0.78, "P": 0.12, "Q": -0.85,
    "R": -2.53, "S": -0.18, "T": -0.05, "V": 1.08, "W": 0.81, "Y": 0.26,
}


def _revcomp(seq: str) -> str:
    tr = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(tr)[::-1]


def _translate(dna: str) -> str:
    dna = dna.upper()
    return "".join(CODON_TO_AA.get(dna[i : i + 3], "?") for i in range(0, len(dna) - 2, 3))


def _gc_pct(seq: str) -> float:
    s = seq.upper()
    return 100.0 * (s.count("G") + s.count("C")) / max(1, len(s))


def _max_3p_complementarity(s1: str, s2: str) -> int:
    """Max contiguous complementary match anchored at the 3' end of s1 against any window of s2."""
    rc2 = _revcomp(s2.upper())
    s1u = s1.upper()
    best = 0
    for k in range(1, min(len(s1u), len(rc2)) + 1):
        tail = s1u[-k:]
        if tail in rc2:
            best = k
    return best


def _build_task(env_name: str, difficulty: int, seed: int) -> dict:
    rng = random.Random(seed)
    bases = "ACGT"

    if env_name == "pcr_primer_design":
        seq_len = 800
        # Generate realistic DNA template with ~50% GC
        tpl = "".join(rng.choices(bases, weights=[0.25, 0.25, 0.25, 0.25], k=seq_len))
        mut_pos = rng.randint(330, 470)  # 0-based target site that amplicon MUST span
        # Generate 5 background off-target genomic contigs (including a decoy partial match near mut_pos!)
        bg_seqs = ["".join(rng.choices(bases, k=600)) for _ in range(5)]
        # Plant a 22-bp exact decoy copy of template region [mut_pos-130:mut_pos-108] into bg_seqs[0] so naive picks can hit off-target!
        bg_seqs[0] = bg_seqs[0][:100] + tpl[mut_pos - 130 : mut_pos - 108] + bg_seqs[0][122:]
        amp_min, amp_max = {1: (180, 420), 2: (220, 360), 3: (240, 320)}[difficulty]
        tm_lo, tm_hi = {1: (56.0, 64.0), 2: (58.0, 63.0), 3: (59.0, 62.5)}[difficulty]
        tm_diff_max = {1: 3.0, 2: 2.0, 3: 1.5}[difficulty]
        max_3p_dim = {1: 5, 2: 4, 3: 3}[difficulty]
        return {
            "task_id": f"pcr_d{difficulty}_s{seed}",
            "env_name": env_name,
            "difficulty": difficulty,
            "template_dna": tpl,
            "target_pos": mut_pos,
            "background_seqs": bg_seqs,
            "amp_min": amp_min,
            "amp_max": amp_max,
            "tm_lo": tm_lo,
            "tm_hi": tm_hi,
            "tm_diff_max": tm_diff_max,
            "max_3p_dim": max_3p_dim,
            "prompt": (
                f"Task: Wet-Lab PCR Primer Pair Design (Difficulty {difficulty}/3)\n"
                f"Design a forward (`fwd_primer`) and reverse (`rev_primer`, given 5'->3' on the antisense strand) PCR primer pair "
                f"for the 800-bp DNA template (use `inspect_target` to inspect the template and background off-target sequences).\n\n"
                f"Target position to span: 0-based index `{mut_pos}` (amplicon must strictly contain index `{mut_pos}` with at least 40 bp flanking on each side).\n"
                f"ALL criteria MUST pass:\n"
                f"1. Primer lengths in [18, 26] nt; exact 100% annealing match on sense (fwd) and antisense (rev) strands.\n"
                f"2. Amplicon length in [{amp_min}, {amp_max}] bp spanning index {mut_pos} (>=40 bp margin on both sides).\n"
                f"3. Nearest-Neighbor Tm (`Bio.SeqUtils.MeltingTemp.Tm_NN`) in [{tm_lo:.1f}, {tm_hi:.1f}] °C for BOTH primers AND `|Tm_fwd - Tm_rev| <= {tm_diff_max:.1f}` °C.\n"
                f"4. GC% in [40%, 60%] for both primers, 3' GC clamp (1-3 G/C in final 5 nt, not >3 consecutive G/C at 3' end), NO homopolymer runs >= 4 (`AAAA/TTTT/CCCC/GGGG`).\n"
                f"5. Low 3'-end dimerization: self-dimer AND cross-dimer 3'-anchored complementarity `<= {max_3p_dim}` bp.\n"
                f"6. ZERO off-target priming: neither primer's 3' 16-nt suffix may match any sequence (or revcomp) in the background off-target panel.\n"
                f"Use `inspect_target` and `evaluate_design` (budget 6 evaluations) then call `submit_design` with JSON `{{\"fwd_primer\": \"...\", \"rev_primer\": \"...\"}}`."
            ),
        }

    elif env_name == "codon_optimization_cloning":
        prot_len = {1: 30, 2: 45, 3: 60}[difficulty]
        aas = list(ECOLI_CODON_WEIGHTS.keys())
        prot = "M" + "".join(rng.choices(aas, k=prot_len - 1))
        # Ensure forbidden motifs could arise easily (plant AA motifs that encode EcoRI=EF, BamHI=GS, BsaI=GL/VS, HindIII=KL)
        inject_motifs = ["EF", "GS", "GL", "KL", "RL"]
        plist = list(prot)
        for idx_m, mot in enumerate(inject_motifs):
            p0 = 3 + idx_m * 5
            if p0 + 2 < len(plist):
                plist[p0] = mot[0]
                plist[p0 + 1] = mot[1]
        prot = "".join(plist)
        forb_names = ["EcoRI", "BamHI", "BsaI", "BsmBI", "HindIII"]
        cai_min = {1: 0.78, 2: 0.84, 3: 0.88}[difficulty]
        gc_lo, gc_hi = {1: (44.0, 60.0), 2: (46.0, 58.0), 3: (48.0, 56.0)}[difficulty]
        win_lo, win_hi = {1: (30.0, 72.0), 2: (33.0, 67.0), 3: (36.0, 64.0)}[difficulty]
        return {
            "task_id": f"codon_d{difficulty}_s{seed}",
            "env_name": env_name,
            "difficulty": difficulty,
            "target_protein": prot,
            "forbidden_enzymes": forb_names,
            "cai_min": cai_min,
            "gc_lo": gc_lo,
            "gc_hi": gc_hi,
            "win_lo": win_lo,
            "win_hi": win_hi,
            "prompt": (
                f"Task: E. coli Codon Optimization & Golden-Gate Cloning Compliance (Difficulty {difficulty}/3)\n"
                f"Target Protein Sequence ({len(prot)} aa): `{prot}`\n\n"
                f"Design a coding DNA sequence (length {len(prot)*3} nt, NO stop codon) satisfying ALL gates:\n"
                f"1. Exact 100% translation match to `{prot}` (valid DNA A/C/G/T, length {len(prot)*3}).\n"
                f"2. E. coli Codon Adaptation Index `CAI >= {cai_min:.2f}` (geometric mean of per-codon relative adaptiveness).\n"
                f"3. Global GC% in [{gc_lo:.1f}%, {gc_hi:.1f}%] AND every 30-nt sliding window GC% in [{win_lo:.1f}%, {win_hi:.1f}%].\n"
                f"4. ZERO forbidden restriction sites on EITHER forward or reverse-complement strand: `{', '.join(forb_names)}` "
                f"(EcoRI=GAATTC, BamHI=GGATCC, BsaI=GGTCTC, BsmBI=CGTCTC, HindIII=AAGCTT).\n"
                f"5. ZERO homopolymer runs of length >= 5 (`AAAAA`, `TTTTT`, `CCCCC`, `GGGGG`).\n"
                f"Use `inspect_target` (returns E. coli codon weights) and `evaluate_design` (budget 6), then call `submit_design` with `{{\"dna_sequence\": \"...\"}}`."
            ),
        }

    elif env_name == "amp_peptide_design":
        pep_len = 18
        # Build a weak/suboptimal neutral starting peptide (low charge & low hydrophobic moment, solvable in 3-5 edits!)
        parent = "".join(rng.choices("AADEEGGNNQQSSTTVVALI", weights=[2,2,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2], k=pep_len))
        max_muts = {1: 8, 2: 6, 3: 5}[difficulty]
        uh_min = {1: 0.35, 2: 0.45, 3: 0.52}[difficulty]
        instab_max = {1: 42.0, 2: 36.0, 3: 30.0}[difficulty]
        return {
            "task_id": f"amp_d{difficulty}_s{seed}",
            "env_name": env_name,
            "difficulty": difficulty,
            "parent_peptide": parent,
            "max_muts": max_muts,
            "uh_min": uh_min,
            "instab_max": instab_max,
            "prompt": (
                f"Task: Therapeutic Antimicrobial Peptide (AMP) Amphipathic Optimization (Difficulty {difficulty}/3)\n"
                f"Starting Parent Peptide ({pep_len} aa): `{parent}`\n\n"
                f"Redesign the parent peptide by introducing AT MOST `{max_muts}` single-residue substitutions (same length {pep_len} aa, >= 2 edits) "
                f"to satisfy ALL biophysical criteria:\n"
                f"1. Exact length {pep_len} aa, valid standard amino acids, NO Cysteine (`C`) and NO Proline (`P`), 2 <= mutations <= {max_muts}.\n"
                f"2. Net charge at pH 7.4 in `[+3.0, +6.5]`.\n"
                f"3. Isoelectric point `pI >= 9.5` and Kyte-Doolittle `GRAVY` in `[-0.50, +0.35]`.\n"
                f"4. Alpha-helix Eisenberg hydrophobic moment `muH >= {uh_min:.2f}` (angle=100°).\n"
                f"5. Biopython `instability_index <= {instab_max:.1f}` and NO triple-repeat motif (`KKK`, `RRR`, `VVV`, `III`, `LLL`).\n"
                f"Use `inspect_target` and `evaluate_design` (budget 6), then call `submit_design` with `{{\"peptide\": \"...\"}}`."
            ),
        }

    elif env_name == "crispr_grna_hdr_design":
        # Generate a 180-bp in-frame coding exon (60 codons) with a single pathogenic missense mutation at codon 30!
        aas = list(ECOLI_CODON_WEIGHTS.keys())
        codons = [rng.choice(list(ECOLI_CODON_WEIGHTS[rng.choice(aas)].keys())) for _ in range(60)]
        # Plant a clean pathogenic mutation at codon 30 (e.g., CGC Arg -> TGC Cys, or GAG Glu -> GTG Val)
        # AND plant a nearby NGG PAM on sense strand within 4-9 bp of codon 30!
        codons[29] = "GAG"  # WT Glu (pos 87..89)
        codons[30] = "CTG"  # Leu
        codons[31] = "AGG"  # Arg -> creates GG PAM at pos 94..95 -> SpCas9 cuts at 90 (1 bp from mut!)
        wt_dna = "".join(codons)
        # Mutate codon 29 GAG -> GTG (E30V pathogenic mutation at 0-based index 88: A -> T)
        mut_codons = list(codons)
        mut_codons[29] = "GTG"
        # Also plant a decoy PAM with an exact off-target match in background!
        mut_codons[27] = "TGG"  # creates another NGG PAM nearby
        mut_dna = "".join(mut_codons)
        # Create background off-target exome containing exact copy of spacer before codon 27's TGG PAM!
        decoy_spacer = mut_dna[81 - 21 : 81 - 1]
        bg_seqs = ["".join(rng.choices(bases, k=500)) for _ in range(4)]
        bg_seqs[0] = bg_seqs[0][:120] + decoy_spacer + "AGG" + bg_seqs[0][143:]
        cut_dist_max = {1: 12, 2: 9, 3: 7}[difficulty]
        return {
            "task_id": f"crispr_d{difficulty}_s{seed}",
            "env_name": env_name,
            "difficulty": difficulty,
            "mutant_exon_dna": mut_dna,
            "wt_exon_dna": wt_dna,
            "wt_protein": _translate(wt_dna),
            "mut_index": 88,
            "background_seqs": bg_seqs,
            "cut_dist_max": cut_dist_max,
            "prompt": (
                f"Task: CRISPR-Cas9 Guide RNA + Silent-PAM HDR Donor Design (Difficulty {difficulty}/3)\n"
                f"Correct the pathogenic point mutation at 0-based index `88` (`T -> A`, reversing `Val30 -> Glu30`) "
                f"in the 180-bp in-frame mutant exon sequence (inspect via `inspect_target`).\n\n"
                f"Submit BOTH a 20-nt SpCas9 guide RNA spacer (`grna_20nt`) AND a repaired 180-bp HDR exon sequence (`hdr_exon_dna`) satisfying ALL gates:\n"
                f"1. `grna_20nt` (20 nt) must immediately precede an `NGG` PAM on either sense or antisense strand of the mutant exon.\n"
                f"2. SpCas9 cut site (3 bp upstream of PAM) must be within `<= {cut_dist_max}` bp of index `88`.\n"
                f"3. Guide QC: GC% in [35%, 75%], NO `TTTT` Pol-III terminator, and ZERO off-target sites (<= 2 mismatches + NGG/NAG PAM) in the background exome.\n"
                f"4. `hdr_exon_dna` (180 bp) must translate to the EXACT wild-type protein (correcting Val30->Glu30 with ZERO unintended amino-acid changes!)\n"
                f"5. PAM Disruption: `hdr_exon_dna` must introduce a synonymous mutation that destroys the selected guide's `NGG` PAM (preventing Cas9 re-cutting after HDR) while making <= 4 total nucleotide changes from `mutant_exon_dna`.\n"
                f"Use `inspect_target` and `evaluate_design` (budget 6), then call `submit_design` with `{{\"grna_20nt\": \"...\", \"hdr_exon_dna\": \"...\"}}`."
            ),
        }
    elif env_name == "sirna_knockdown_design":
        # Generate a 360-nt target mRNA (DNA alphabet ACGT; agent may submit T or U) + 3 off-target 3'-UTR background sequences
        bases = "ACGT"
        mrna = "".join(rng.choices(bases, weights=[27, 23, 23, 27], k=360))
        # Guarantee at least 2 valid high-potency Reynolds siRNA target windows inside [60, 300]
        # Sense window (5'->3'): 5' G/C-rich (pos 0..3 >=3 GC), middle balanced, 3' A/T-rich (pos 15..18 >=3 AT, pos 18 in AT)
        good_sense_1 = "GGCGGCAGACAACTAATTT"  # 19 nt: GC=47.4%, asym=4, hairpin-free (decoy seed-blocked)
        good_sense_2 = "CCGGGCATGTATATCATTA"  # 19 nt: GC=42.1%, asym=4, hairpin-free (verified clean!)
        p1 = rng.randint(70, 140)
        p2 = rng.randint(190, 260)
        mrna = mrna[:p1] + good_sense_1 + mrna[p1 + 19 :]
        mrna = mrna[:p2] + good_sense_2 + mrna[p2 + 19 :]
        # Build off-target 3'-UTRs that deliberately block good_sense_1's seed (guide pos 2..8 -> RC of sense[11:18])!
        # So good_sense_1 is a trap, while good_sense_2 (and any natural clean windows) pass!
        g1 = _revcomp(good_sense_1)
        seed1_target = _revcomp(g1[1:8])
        g2 = _revcomp(good_sense_2)
        seed2_target = _revcomp(g2[1:8])
        utrs = []
        for ui in range(3):
            u = "".join(rng.choices(bases, k=400))
            while seed2_target in u:
                u = u.replace(seed2_target, "ACGTACG", 1)
            if ui == 0:
                u = u[:150] + seed1_target + u[157:]
            utrs.append(u)
        gc_lo, gc_hi = (36.0, 54.0) if difficulty == 1 else (38.0, 52.0)
        min_asym = 2 if difficulty == 1 else 3
        return {
            "task_id": f"sirna_d{difficulty}_s{seed}",
            "env_name": env_name,
            "difficulty": difficulty,
            "target_mrna_dna": mrna,
            "region_start": 50,
            "region_end": 310,
            "offtarget_utrs": utrs,
            "gc_lo": gc_lo,
            "gc_hi": gc_hi,
            "min_asym_diff": min_asym,
            "prompt": (
                f"Task: Rational siRNA Guide & Passenger Duplex Design (Difficulty {difficulty}/2)\n"
                f"Design a potent, off-target-free 19-nt siRNA targeting `target_mrna_dna` (360 nt, DNA alphabet T=U) "
                f"within coding window [50, 310) (read `task_data.json` via `run_python`).\n\n"
                f"Submit `{{\"sense_19nt\": \"...\", \"guide_19nt\": \"...\"}}` (19 nt, A/C/G/T or U) satisfying ALL gates:\n"
                f"1. `sense_19nt` must be an exact 19-nt substring of `target_mrna_dna[50:310]`, and `guide_19nt` must be its exact reverse complement (5'->3' antisense guide strand).\n"
                f"2. GC content of `guide_19nt` in [{gc_lo:.0f}%, {gc_hi:.0f}%], with NO >=4-nt homopolymer (`AAAA`/`TTTT`/`CCCC`/`GGGG`).\n"
                f"3. Thermodynamic 5'-end RISC-loading asymmetry: `guide_19nt[0]` must be A or T/U, and `(GC count in guide_19nt[15:19]) - (GC count in guide_19nt[0:4]) >= {min_asym}`.\n"
                f"4. Structural safety: NO internal 6-bp self-complementary hairpin/dimer inside `guide_19nt`.\n"
                f"5. Seed specificity: The 7-nt seed target (reverse complement of `guide_19nt[1:8]`) must have ZERO exact occurrences across all `offtarget_utrs`!\n"
                f"Read `task_data.json` using `run_python`, validate with `evaluate_design` (budget 4), then call `submit_design`."
            ),
        }
    elif env_name == "gibson_overhang_design":
        # Generate 3 realistic DNA fragments (Promoter 120bp, CDS 180bp, Terminator 120bp) with guaranteed clean Gibson junctions!
        bases = "ACGT"
        def clean_seq(n):
            s = "".join(rng.choices(bases, k=n))
            for bad in ("AAAA", "TTTT", "CCCC", "GGGG", "GGTCTC", "GAGACC", "CGTCTC", "GAGACG"):
                while bad in s:
                    s = s.replace(bad, "ATCGAT"[:len(bad)], 1)
            return s
        prom = clean_seq(120)
        cds = clean_seq(180)
        term = clean_seq(120)
        # Ensure clean ~50% GC junction flanks around prom[-20:]+cds[:20] and cds[-20:]+term[:20]
        j1_l = "GCTAGTCAGCATGCTAGCTA"[:18]
        j1_r = "ATGCGATCGATGCTAGTCAG"[:18]
        j2_l = "CGATGCTAGTCGATACGATC"[:18]
        j2_r = "TAGCTAGCTGACTGATCAGT"[:18]
        # Randomize mildly per seed while keeping ~50% GC & no homopolymers/typeIIS/6bp self-dimers
        def make_flank(length=18):
            for _ in range(500):
                cand = "".join(rng.choices(bases, k=length))
                gc = _gc_pct(cand)
                if not (42.0 <= gc <= 58.0):
                    continue
                if any(b in cand for b in ("AAAA", "TTTT", "CCCC", "GGGG", "GGTCTC", "GAGACC", "CGTCTC", "GAGACG")):
                    continue
                if any(_revcomp(cand[i : i + 6]) in cand for i in range(len(cand) - 5)):
                    continue
                return cand
            return j1_l
        p_tail = make_flank(20)
        c_head = make_flank(20)
        c_tail = make_flank(20)
        t_head = make_flank(20)
        prom = prom[:-20] + p_tail
        cds = c_head + cds[20:-20] + c_tail
        term = t_head + term[20:]
        tm_lo, tm_hi = (55.0, 65.0) if difficulty == 1 else (57.0, 63.0)
        dtm_max = 2.0 if difficulty == 1 else 1.2
        return {
            "task_id": f"gibson_d{difficulty}_s{seed}",
            "env_name": env_name,
            "difficulty": difficulty,
            "promoter_dna": prom,
            "cds_dna": cds,
            "terminator_dna": term,
            "tm_lo": tm_lo,
            "tm_hi": tm_hi,
            "dtm_max": dtm_max,
            "prompt": (
                f"Task: 3-Fragment Gibson Assembly Overlap Junction Design (Difficulty {difficulty}/2)\n"
                f"Design two scarless Gibson Assembly homology overlaps (`junc1_overlap` joining `promoter_dna` -> `cds_dna`, "
                f"and `junc2_overlap` joining `cds_dna` -> `terminator_dna`; read `task_data.json` via `run_python`).\n\n"
                f"Submit `{{\"junc1_overlap\": \"...\", \"junc2_overlap\": \"...\"}}` satisfying ALL gates:\n"
                f"1. Length of each overlap in [20, 34] bp.\n"
                f"2. `junc1_overlap` must be an exact substring of `promoter_dna + cds_dna` spanning the junction with >= 8 bp inside `promoter_dna` AND >= 8 bp inside `cds_dna`.\n"
                f"3. `junc2_overlap` must be an exact substring of `cds_dna + terminator_dna` spanning the junction with >= 8 bp inside `cds_dna` AND >= 8 bp inside `terminator_dna`.\n"
                f"4. Biopython nearest-neighbor `Tm_NN(Na=50)` of BOTH overlaps in [{tm_lo:.1f}, {tm_hi:.1f}] C, AND `|Tm1 - Tm2| <= {dtm_max:.1f}` C.\n"
                f"5. GC% of each overlap in [40%, 62%], NO >=4-nt homopolymers, NO BsaI/BsmBI sites (`GGTCTC`/`GAGACC`/`CGTCTC`/`GAGACG`), and NO >=6-bp exact cross-homology or self-complementarity (6-mer reverse-complement match) between/within the two overlaps!\n"
                f"Read `task_data.json` using `run_python`, validate with `evaluate_design` (budget 4), then call `submit_design`."
            ),
        }
    raise ValueError(env_name)


def _evaluate_molbio_design(task: dict, design: dict) -> dict:
    from Bio.SeqUtils import MeltingTemp as mt
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    env_name = task["env_name"]
    fails = []
    metrics = {}

    if env_name == "pcr_primer_design":
        fwd = str(design.get("fwd_primer", "")).strip().upper()
        rev = str(design.get("rev_primer", "")).strip().upper()
        tpl = task["template_dna"]
        if not re.fullmatch(r"[ACGT]{18,26}", fwd):
            fails.append(f"fwd_invalid_len_or_chars({len(fwd)})")
        if not re.fullmatch(r"[ACGT]{18,26}", rev):
            fails.append(f"rev_invalid_len_or_chars({len(rev)})")
        if fails:
            return {"all_pass": False, "failed_checks": fails, "metrics": metrics}

        f_pos = tpl.find(fwd)
        r_rc = _revcomp(rev)
        r_pos = tpl.find(r_rc)
        if f_pos < 0:
            fails.append("fwd_not_found_on_sense_template")
        if r_pos < 0:
            fails.append("rev_not_found_on_antisense_template")
        if f_pos >= 0 and r_pos >= 0:
            amp_end = r_pos + len(rev)
            amp_len = amp_end - f_pos
            metrics["f_pos"] = f_pos
            metrics["r_end"] = amp_end
            metrics["amplicon_len"] = amp_len
            if not (task["amp_min"] <= amp_len <= task["amp_max"]):
                fails.append(f"amp_len={amp_len}_outside_[{task['amp_min']},{task['amp_max']}]")
            tp = task["target_pos"]
            if not (f_pos + len(fwd) + 40 <= tp <= r_pos - 40):
                fails.append(f"target_pos_{tp}_not_flanked_by_40bp")

        tm_f = round(float(mt.Tm_NN(fwd)), 2)
        tm_r = round(float(mt.Tm_NN(rev)), 2)
        gc_f, gc_r = round(_gc_pct(fwd), 1), round(_gc_pct(rev), 1)
        metrics.update({"tm_fwd": tm_f, "tm_rev": tm_r, "tm_diff": round(abs(tm_f - tm_r), 2), "gc_fwd": gc_f, "gc_rev": gc_r})
        if not (task["tm_lo"] <= tm_f <= task["tm_hi"]):
            fails.append(f"tm_fwd={tm_f}_outside_[{task['tm_lo']},{task['tm_hi']}]")
        if not (task["tm_lo"] <= tm_r <= task["tm_hi"]):
            fails.append(f"tm_rev={tm_r}_outside_[{task['tm_lo']},{task['tm_hi']}]")
        if abs(tm_f - tm_r) > task["tm_diff_max"]:
            fails.append(f"tm_diff={abs(tm_f - tm_r):.2f}>{task['tm_diff_max']}")
        for tag_p, p in [("fwd", fwd), ("rev", rev)]:
            gc = _gc_pct(p)
            if not (40.0 <= gc <= 60.0):
                fails.append(f"{tag_p}_gc={gc:.1f}_outside_[40,60]")
            clamp = p[-5:].count("G") + p[-5:].count("C")
            if not (1 <= clamp <= 3):
                fails.append(f"{tag_p}_3p_clamp={clamp}_not_in_[1,3]")
            if re.search(r"[GC]{4}$", p):
                fails.append(f"{tag_p}_3p_gc_run>=4")
            if re.search(r"(A{4}|T{4}|C{4}|G{4})", p):
                fails.append(f"{tag_p}_homopolymer>=4")

        sd_f = _max_3p_complementarity(fwd, fwd)
        sd_r = _max_3p_complementarity(rev, rev)
        cd1 = _max_3p_complementarity(fwd, rev)
        cd2 = _max_3p_complementarity(rev, fwd)
        max_dim = max(sd_f, sd_r, cd1, cd2)
        metrics["max_3p_dimer_bp"] = max_dim
        if max_dim > task["max_3p_dim"]:
            fails.append(f"3p_dimer={max_dim}>{task['max_3p_dim']}")

        # Off-target check (16-nt 3' suffix)
        bg_all = task["background_seqs"] + [_revcomp(b) for b in task["background_seqs"]]
        for tag_p, p in [("fwd", fwd), ("rev", rev)]:
            suf = p[-16:]
            if any(suf in bg for bg in bg_all):
                fails.append(f"{tag_p}_offtarget_3p16_match")

    elif env_name == "codon_optimization_cloning":
        dna = str(design.get("dna_sequence", "")).strip().upper()
        prot = task["target_protein"]
        if not re.fullmatch(r"[ACGT]+", dna) or len(dna) != len(prot) * 3:
            return {"all_pass": False, "failed_checks": [f"invalid_dna_len({len(dna)}_vs_{len(prot)*3})"], "metrics": {}}
        tr = _translate(dna)
        if tr != prot:
            mism = sum(1 for a, b in zip(tr, prot) if a != b)
            fails.append(f"translation_mismatch({mism}_aa_diff)")
        # CAI
        weights = []
        for i in range(0, len(dna), 3):
            cod = dna[i : i + 3]
            aa = CODON_TO_AA.get(cod, "?")
            w = ECOLI_CODON_WEIGHTS.get(aa, {}).get(cod, 0.01)
            weights.append(w)
        cai = float(math.exp(sum(math.log(max(1e-6, w)) for w in weights) / len(weights)))
        gc = _gc_pct(dna)
        w_gcs = [_gc_pct(dna[i : i + 30]) for i in range(0, max(1, len(dna) - 29))]
        min_wgc, max_wgc = min(w_gcs), max(w_gcs)
        metrics = {"cai": round(cai, 4), "gc_pct": round(gc, 2), "min_30bp_gc": round(min_wgc, 1), "max_30bp_gc": round(max_wgc, 1)}
        if cai < task["cai_min"]:
            fails.append(f"cai={cai:.3f}<{task['cai_min']}")
        if not (task["gc_lo"] <= gc <= task["gc_hi"]):
            fails.append(f"gc={gc:.1f}_outside_[{task['gc_lo']},{task['gc_hi']}]")
        if min_wgc < task["win_lo"] or max_wgc > task["win_hi"]:
            fails.append(f"window30_gc=[{min_wgc:.1f},{max_wgc:.1f}]_outside_[{task['win_lo']},{task['win_hi']}]")
        dna_rc = _revcomp(dna)
        for enz in task["forbidden_enzymes"]:
            site = RESTRICTION_SITES[enz]
            if site in dna or site in dna_rc:
                fails.append(f"forbidden_site_{enz}({site})")
        if re.search(r"(A{5}|T{5}|C{5}|G{5})", dna):
            fails.append("homopolymer>=5")

    elif env_name == "amp_peptide_design":
        pep = str(design.get("peptide", "")).strip().upper()
        parent = task["parent_peptide"]
        if len(pep) != len(parent) or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", pep):
            return {"all_pass": False, "failed_checks": [f"invalid_peptide_len_or_chars({len(pep)})"], "metrics": {}}
        n_mut = sum(1 for a, b in zip(pep, parent) if a != b)
        pa = ProteinAnalysis(pep)
        chg = round(float(pa.charge_at_pH(7.4)), 2)
        pi = round(float(pa.isoelectric_point()), 2)
        gravy = round(float(pa.gravy()), 3)
        instab = round(float(pa.instability_index()), 2)
        # Eisenberg alpha-helix hydrophobic moment (100 deg per residue)
        sx = sum(EISENBERG_H[a] * math.sin(math.radians(100.0 * i)) for i, a in enumerate(pep))
        cx = sum(EISENBERG_H[a] * math.cos(math.radians(100.0 * i)) for i, a in enumerate(pep))
        mu_h = round(math.sqrt(sx * sx + cx * cx) / len(pep), 3)
        metrics = {"n_muts": n_mut, "charge_pH74": chg, "pI": pi, "gravy": gravy, "muH": mu_h, "instability": instab}
        if not (2 <= n_mut <= task["max_muts"]):
            fails.append(f"n_muts={n_mut}_outside_[2,{task['max_muts']}]")
        if "C" in pep or "P" in pep:
            fails.append("contains_forbidden_C_or_P")
        if not (3.0 <= chg <= 6.5):
            fails.append(f"charge={chg}_outside_[3.0,6.5]")
        if pi < 9.5:
            fails.append(f"pI={pi}<9.5")
        if not (-0.50 <= gravy <= 0.35):
            fails.append(f"gravy={gravy}_outside_[-0.50,0.35]")
        if mu_h < task["uh_min"]:
            fails.append(f"muH={mu_h}<{task['uh_min']}")
        if instab > task["instab_max"]:
            fails.append(f"instability={instab}>{task['instab_max']}")
        for mot in ["KKK", "RRR", "VVV", "III", "LLL"]:
            if mot in pep:
                fails.append(f"forbidden_repeat_{mot}")

    elif env_name == "crispr_grna_hdr_design":
        grna = str(design.get("grna_20nt", "")).strip().upper()
        hdr = str(design.get("hdr_exon_dna", "")).strip().upper()
        mut_dna = task["mutant_exon_dna"]
        if not re.fullmatch(r"[ACGT]{20}", grna):
            fails.append(f"grna_invalid({len(grna)})")
        if not re.fullmatch(r"[ACGT]{180}", hdr):
            fails.append(f"hdr_invalid_len({len(hdr)})")
        if fails:
            return {"all_pass": False, "failed_checks": fails, "metrics": metrics}

        # Find grna + NGG PAM on sense or antisense of mut_dna
        found_strand = None
        pam_start_sense = None
        cut_site = None
        # Sense check
        idx_s = mut_dna.find(grna)
        if idx_s >= 0 and idx_s + 23 <= len(mut_dna) and mut_dna[idx_s + 21 : idx_s + 23] == "GG":
            found_strand = "+"
            pam_start_sense = idx_s + 20
            cut_site = idx_s + 17
        else:
            rc_mut = _revcomp(mut_dna)
            idx_a = rc_mut.find(grna)
            if idx_a >= 0 and idx_a + 23 <= len(rc_mut) and rc_mut[idx_a + 21 : idx_a + 23] == "GG":
                found_strand = "-"
                # PAM in sense coords: rc_mut[idx_a+20 : idx_a+23] -> sense [180-(idx_a+23) : 180-(idx_a+20)]
                pam_start_sense = 180 - (idx_a + 23)
                cut_site = 180 - (idx_a + 17)
        if found_strand is None:
            fails.append("grna_with_NGG_PAM_not_found_on_mutant_exon")
        else:
            dist = abs(cut_site - task["mut_index"])
            metrics.update({"strand": found_strand, "cut_site": cut_site, "dist_to_mut": dist})
            if dist > task["cut_dist_max"]:
                fails.append(f"cut_dist={dist}>{task['cut_dist_max']}")
        gc = _gc_pct(grna)
        metrics["grna_gc"] = round(gc, 1)
        if not (35.0 <= gc <= 75.0):
            fails.append(f"grna_gc={gc:.1f}_outside_[35,75]")
        if "TTTT" in grna:
            fails.append("grna_has_TTTT_terminator")

        # Off-target scan in background_seqs (+ and -) for <= 2 mismatches + NGG/NAG PAM
        off_hits = 0
        for bg in task["background_seqs"]:
            for s_bg in (bg, _revcomp(bg)):
                for i in range(0, len(s_bg) - 23):
                    pam = s_bg[i + 20 : i + 23]
                    if pam[1:] in ("GG", "AG"):
                        cand = s_bg[i : i + 20]
                        mm = sum(1 for a, b in zip(grna, cand) if a != b)
                        if mm <= 2:
                            off_hits += 1
        metrics["offtarget_hits_le2mm"] = off_hits
        if off_hits > 0:
            fails.append(f"offtarget_hits={off_hits}")

        # HDR donor verification
        hdr_prot = _translate(hdr)
        if hdr_prot != task["wt_protein"]:
            mism = sum(1 for a, b in zip(hdr_prot, task["wt_protein"]) if a != b)
            fails.append(f"hdr_translation_mismatch({mism}_aa_diff_from_WT)")
        n_edits = sum(1 for a, b in zip(hdr, mut_dna) if a != b)
        metrics["hdr_nt_edits"] = n_edits
        if not (2 <= n_edits <= 4):
            fails.append(f"hdr_nt_edits={n_edits}_outside_[2,4]")
        if found_strand == "+" and pam_start_sense is not None:
            if hdr[pam_start_sense + 1 : pam_start_sense + 3] == "GG":
                fails.append("pam_not_disrupted_in_hdr")
        elif found_strand == "-" and pam_start_sense is not None:
            if hdr[pam_start_sense : pam_start_sense + 2] == "CC":
                fails.append("pam_not_disrupted_in_hdr")

    elif env_name == "sirna_knockdown_design":
        sense = str(design.get("sense_19nt", "")).strip().upper().replace("U", "T")
        guide = str(design.get("guide_19nt", "")).strip().upper().replace("U", "T")
        if not re.fullmatch(r"[ACGT]{19}", sense):
            fails.append(f"sense_invalid({len(sense)})")
        if not re.fullmatch(r"[ACGT]{19}", guide):
            fails.append(f"guide_invalid({len(guide)})")
        if fails:
            return {"all_pass": False, "failed_checks": fails, "metrics": metrics}
        win = task["target_mrna_dna"][task["region_start"] : task["region_end"]]
        if sense not in win:
            fails.append("sense_not_in_target_window")
        if guide != _revcomp(sense):
            fails.append("guide_not_revcomp_of_sense")
        gc = _gc_pct(guide)
        metrics["guide_gc"] = round(gc, 2)
        if not (task["gc_lo"] <= gc <= task["gc_hi"]):
            fails.append(f"gc={gc:.1f}_outside_[{task['gc_lo']},{task['gc_hi']}]")
        if any(h in guide for h in ("AAAA", "TTTT", "CCCC", "GGGG")):
            fails.append("homopolymer_ge4")
        if guide[0] not in ("A", "T"):
            fails.append(f"guide_5p_not_AU({guide[0]})")
        gc_5p = sum(1 for c in guide[:4] if c in "GC")
        gc_3p = sum(1 for c in guide[15:19] if c in "GC")
        asym = gc_3p - gc_5p
        metrics["asym_diff"] = asym
        if asym < task["min_asym_diff"]:
            fails.append(f"asym_diff={asym}<{task['min_asym_diff']}")
        # Internal 6-bp hairpin check
        has_hp = False
        for i in range(0, len(guide) - 6 + 1):
            kmer = guide[i : i + 6]
            if _revcomp(kmer) in guide[i + 6 :]:
                has_hp = True
                break
        if has_hp:
            fails.append("internal_6bp_hairpin")
        # Seed off-target check
        seed_target = _revcomp(guide[1:8])
        ot_hits = sum(u.count(seed_target) for u in task["offtarget_utrs"])
        metrics["seed_offtarget_hits"] = ot_hits
        if ot_hits > 0:
            fails.append(f"seed_offtarget_hits={ot_hits}")

    elif env_name == "gibson_overhang_design":
        j1 = str(design.get("junc1_overlap", "")).strip().upper()
        j2 = str(design.get("junc2_overlap", "")).strip().upper()
        if not re.fullmatch(r"[ACGT]{20,34}", j1):
            fails.append(f"j1_invalid_len({len(j1)})")
        if not re.fullmatch(r"[ACGT]{20,34}", j2):
            fails.append(f"j2_invalid_len({len(j2)})")
        if fails:
            return {"all_pass": False, "failed_checks": fails, "metrics": metrics}
        prom, cds, term = task["promoter_dna"], task["cds_dna"], task["terminator_dna"]
        c1 = prom + cds
        idx1 = c1.find(j1)
        if idx1 < 0:
            fails.append("j1_not_in_promoter_cds")
        else:
            left1 = len(prom) - idx1
            right1 = (idx1 + len(j1)) - len(prom)
            metrics["j1_flanks"] = [left1, right1]
            if left1 < 8 or right1 < 8:
                fails.append(f"j1_flanks_lt8({left1},{right1})")
        c2 = cds + term
        idx2 = c2.find(j2)
        if idx2 < 0:
            fails.append("j2_not_in_cds_terminator")
        else:
            left2 = len(cds) - idx2
            right2 = (idx2 + len(j2)) - len(cds)
            metrics["j2_flanks"] = [left2, right2]
            if left2 < 8 or right2 < 8:
                fails.append(f"j2_flanks_lt8({left2},{right2})")
        tm1 = float(mt.Tm_NN(j1, Na=50))
        tm2 = float(mt.Tm_NN(j2, Na=50))
        metrics.update({"tm1": round(tm1, 2), "tm2": round(tm2, 2), "dtm": round(abs(tm1 - tm2), 2)})
        if not (task["tm_lo"] <= tm1 <= task["tm_hi"]):
            fails.append(f"tm1={tm1:.1f}_outside_[{task['tm_lo']},{task['tm_hi']}]")
        if not (task["tm_lo"] <= tm2 <= task["tm_hi"]):
            fails.append(f"tm2={tm2:.1f}_outside_[{task['tm_lo']},{task['tm_hi']}]")
        if abs(tm1 - tm2) > task["dtm_max"]:
            fails.append(f"dtm={abs(tm1-tm2):.2f}>{task['dtm_max']}")
        for nm, seq in (("j1", j1), ("j2", j2)):
            gc = _gc_pct(seq)
            metrics[f"{nm}_gc"] = round(gc, 1)
            if not (40.0 <= gc <= 62.0):
                fails.append(f"{nm}_gc={gc:.1f}_outside_[40,62]")
            if any(h in seq for h in ("AAAA", "TTTT", "CCCC", "GGGG")):
                fails.append(f"{nm}_homopolymer")
            if any(rs in seq for rs in ("GGTCTC", "GAGACC", "CGTCTC", "GAGACG")):
                fails.append(f"{nm}_typeIIS_site")
        # 6-mer self-dimer or cross-dimer check
        def has_6mer_rc(a, b):
            for i in range(len(a) - 5):
                if _revcomp(a[i : i + 6]) in b:
                    return True
            return False
        if has_6mer_rc(j1, j1):
            fails.append("j1_self_6mer_dimer")
        if has_6mer_rc(j2, j2):
            fails.append("j2_self_6mer_dimer")
        if has_6mer_rc(j1, j2):
            fails.append("j1_j2_cross_6mer_dimer")

    return {"all_pass": len(fails) == 0, "failed_checks": fails, "metrics": metrics}


SYSTEM_PROMPT = (
    "You are an expert molecular biologist and synthetic biology engineer. "
    "Use `inspect_target` to retrieve exact template sequences and parameters, `evaluate_design` to test candidate designs "
    "(limited budget of 6 evaluations), and `submit_design` to submit your final verified JSON design. "
    "Be precise with DNA/protein indices, reverse complements, codons, and biophysical constraints."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_target",
            "description": "Inspect the target biological sequence(s), parameters, and reference tables for this design task.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_design",
            "description": "Evaluate a candidate design JSON against all biophysical & sequence gates. Consumes 1 evaluation from your budget.",
            "parameters": {
                "type": "object",
                "properties": {
                    "design_json": {
                        "type": "string",
                        "description": "JSON string with the required design fields (e.g. '{\"fwd_primer\": \"...\", \"rev_primer\": \"...\"}').",
                    }
                },
                "required": ["design_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_design",
            "description": "Submit your final verified design JSON and finish the task.",
            "parameters": {
                "type": "object",
                "properties": {
                    "design_json": {
                        "type": "string",
                        "description": "Final JSON string with the required design fields.",
                    }
                },
                "required": ["design_json"],
            },
        },
    },
]


def _chat_completion(base_url, api_key, model, messages, tools, temperature, max_tokens, reasoning_effort):
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort and "openrouter.ai" in base_url:
        payload["reasoning"] = {"effort": reasoning_effort}
    data = json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(5):
        req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=110) as r:
                body = json.loads(r.read().decode("utf-8"))
            if body.get("choices"):
                return body
            last_err = f"Empty choices: {str(body)[:200]}"
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {e.code}: {err_txt}"
            if e.code in (429, 500, 502, 503, 504, 529):
                time.sleep(min(15, 2 ** (attempt + 1)))
                continue
            raise RuntimeError(last_err)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(last_err)


@app.function(image=molbio_image, cpu=2.0, memory=4096, timeout=900, scaledown_window=15)
def run_molbio_task(
    env_name: str,
    difficulty: int,
    seed: int,
    n_rollouts: int,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.7,
    max_turns: int = 10,
    reasoning_effort: str = "low",
) -> dict:
    import concurrent.futures

    t0 = time.time()
    task = _build_task(env_name, difficulty, seed)
    task_id = task["task_id"]

    # Build clean inspect_target payload
    inspect_payload = {k: v for k, v in task.items() if k != "prompt"}
    if env_name == "codon_optimization_cloning":
        inspect_payload["ecoli_codon_weights"] = ECOLI_CODON_WEIGHTS
        inspect_payload["restriction_sites"] = {k: RESTRICTION_SITES[k] for k in task["forbidden_enzymes"]}

    def one_rollout(r_idx: int) -> dict:
        r_start = time.time()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task["prompt"]},
        ]
        halo_messages = list(messages)
        evals_used = 0
        submitted_design = {}
        finish_reason = "max_turns"
        turns = 0
        prompt_tokens = completion_tokens = reasoning_tokens = 0
        api_cost = 0.0
        err_msg = None

        try:
            for turn in range(1, max_turns + 1):
                turns = turn
                if turn == max_turns:
                    nudge = {"role": "user", "content": "FINAL TURN: Call `submit_design` right now with your best design_json."}
                    messages.append(nudge)
                    halo_messages.append(nudge)
                body = _chat_completion(base_url, api_key, model, messages, TOOLS, temperature, 2600, reasoning_effort)
                u = body.get("usage", {}) or {}
                prompt_tokens += int(u.get("prompt_tokens") or 0)
                completion_tokens += int(u.get("completion_tokens") or 0)
                r_tok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or u.get("reasoning_tokens") or 0
                reasoning_tokens += int(r_tok)
                api_cost += float(u.get("cost") or 0.0)

                msg = body["choices"][0]["message"]
                content = msg.get("content") or ""
                reasoning_txt = msg.get("reasoning_content") or msg.get("reasoning") or ""
                tcs = msg.get("tool_calls") or []

                api_asst = {"role": "assistant", "content": content}
                if msg.get("reasoning_details"):
                    api_asst["reasoning_details"] = msg["reasoning_details"]
                if tcs:
                    api_asst["tool_calls"] = tcs
                messages.append(api_asst)

                halo_asst = {"role": "assistant", "content": content}
                if reasoning_txt:
                    halo_asst["reasoning_content"] = reasoning_txt
                if tcs:
                    parsed = []
                    for tc in tcs:
                        fo = tc.get("function") or {}
                        ra = fo.get("arguments", "{}")
                        try:
                            ad = json.loads(ra) if isinstance(ra, str) else (ra or {})
                        except Exception:
                            ad = {"_raw": str(ra)}
                        parsed.append({"id": tc.get("id", f"c_{turn}"), "type": "function", "function": {"name": fo.get("name", ""), "arguments": ad}})
                    halo_asst["tool_calls"] = parsed
                halo_messages.append(halo_asst)

                if not tcs:
                    if turn == max_turns:
                        finish_reason = "no_submit"
                        break
                    nudge = {"role": "user", "content": "Call `inspect_target`, `evaluate_design`, or `submit_design`."}
                    messages.append(nudge)
                    halo_messages.append(nudge)
                    continue

                submitted = False
                for tc in tcs:
                    tc_id = tc.get("id", f"c_{turn}")
                    fn = (tc.get("function") or {}).get("name", "")
                    ra = (tc.get("function") or {}).get("arguments", "{}")
                    try:
                        args = json.loads(ra) if isinstance(ra, str) else (ra or {})
                    except Exception:
                        args = {}
                    if fn == "inspect_target":
                        out_obj = inspect_payload
                    elif fn == "evaluate_design":
                        if evals_used >= 6:
                            out_obj = {"error": "Evaluation budget (6/6) exhausted. Call submit_design with your best design."}
                        else:
                            evals_used += 1
                            dj = args.get("design_json", "{}")
                            try:
                                d_parsed = json.loads(dj) if isinstance(dj, str) else (dj or {})
                            except Exception as ex:
                                d_parsed = {}
                                out_obj = {"all_pass": False, "failed_checks": [f"json_parse_err({ex})"], "evals_remaining": 6 - evals_used}
                            else:
                                out_obj = _evaluate_molbio_design(task, d_parsed)
                                out_obj["evals_remaining"] = 6 - evals_used
                    elif fn == "submit_design":
                        dj = args.get("design_json", "{}")
                        try:
                            submitted_design = json.loads(dj) if isinstance(dj, str) else (dj or {})
                        except Exception:
                            submitted_design = {}
                        finish_reason = "submit_design"
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"status": "submitted"})}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                        submitted = True
                        break
                    else:
                        out_obj = {"error": f"Unknown tool: {fn}"}
                    tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps(out_obj)}
                    messages.append(tmsg)
                    halo_messages.append(tmsg)
                if submitted:
                    break
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            finish_reason = "error"

        ev = _evaluate_molbio_design(task, submitted_design) if finish_reason == "submit_design" else {"all_pass": False, "failed_checks": [finish_reason], "metrics": {}}
        grade = 1 if ev["all_pass"] else 0
        if grade == 1:
            eff = max(0.0, 1.0 - (evals_used - 1) / 6.0)
            reward = round(0.70 + 0.30 * eff, 4)
        else:
            n_f = len(ev.get("failed_checks", []))
            reward = round((0.10 if finish_reason == "submit_design" else 0.0) + (0.15 if n_f == 1 else (0.08 if n_f == 2 else 0.0)), 4)

        return {
            "task_id": task_id,
            "env_suite": "molbio_design",
            "rollout_idx": r_idx,
            "family": env_name,
            "difficulty": difficulty,
            "seed": seed,
            "provider": provider,
            "model": model,
            "grade": grade,
            "reward": reward,
            "failed_checks": ev.get("failed_checks", []),
            "metrics": ev.get("metrics", {}),
            "submitted_design": submitted_design,
            "finish_reason": finish_reason,
            "turns": turns,
            "evals_used": evals_used,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "api_cost": api_cost,
            "elapsed_sec": round(time.time() - r_start, 2),
            "error": err_msg,
            "messages": halo_messages,
            "tools": TOOLS,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, n_rollouts)) as ex:
        rollouts = list(ex.map(one_rollout, range(n_rollouts)))

    c_sec = round(time.time() - t0, 2)
    n_pass = sum(r["grade"] for r in rollouts)
    pr = n_pass / max(1, len(rollouts))
    return {
        "task_id": task_id,
        "env_suite": "molbio_design",
        "family": env_name,
        "difficulty": difficulty,
        "seed": seed,
        "n_rollouts": len(rollouts),
        "n_pass": n_pass,
        "pass_rate": round(pr, 4),
        "in_grpo_band": (2 <= n_pass <= 6) if n_rollouts == 8 else (0.15 <= pr <= 0.85),
        "container_sec": c_sec,
        "est_modal_usd": round(c_sec * CPU_COST_PER_SEC, 5),
        "total_api_cost": round(sum(r["api_cost"] for r in rollouts), 5),
        "rollouts": rollouts,
    }


def _load_env() -> dict[str, str]:
    d = {}
    p = (Path(__file__).resolve().parents[3] / ".env" if (Path(__file__).resolve().parents[3] / ".env").exists() else Path.home() / ".env.bixbench")
    if p.exists():
        for l in p.read_text().splitlines():
            if "=" in l and not l.startswith("#"):
                k, v = l.split("=", 1)
                d[k.strip()] = v.strip()
    return d


@app.local_entrypoint()
def main(
    mode: str = "run",
    provider: str = "openrouter",
    model: str = "google/gemma-4-26b-a4b-it",
    envs: str = "pcr_primer_design,codon_optimization_cloning,amp_peptide_design,crispr_grna_hdr_design",
    difficulties: str = "1,2,3",
    seeds_per_cell: int = 1,
    seed_offset: int = 2000,
    n_rollouts: int = 8,
    temperature: float = 0.7,
    max_turns: int = 10,
    reasoning_effort: str = "low",
    concurrency: int = 6,
    tag: str = "molbio_calib_v1",
):
    out_dir = Path(f"{BASE}/molbio/runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    env_list = [e.strip() for e in envs.split(",") if e.strip()]
    diff_list = [int(x.strip()) for x in difficulties.split(",") if x.strip()]

    if mode == "build_pool":
        pool_path = out_dir / f"molbio_task_pool_{tag}.jsonl"
        tot = 0
        with open(pool_path, "w") as fp:
            for ei, e in enumerate(env_list):
                for d in diff_list:
                    for s in range(seeds_per_cell):
                        seed = seed_offset + ei * 1000 + d * 100 + s
                        t = _build_task(e, d, seed)
                        fp.write(json.dumps({
                            "task_id": t["task_id"],
                            "env_suite": "molbio_design",
                            "family": e,
                            "difficulty": d,
                            "seed": seed,
                            "prompt": t["prompt"],
                        }) + "\n")
                        tot += 1
        print(f"Exported {tot} MolBio-Design RL tasks -> {pool_path}", flush=True)
        return

    env = _load_env()
    if provider == "openrouter":
        base_url = "https://openrouter.ai/api/v1"
        api_key = env["OPENROUTER_API_KEY"]
    elif provider == "nebius":
        base_url = "https://api.tokenfactory.nebius.com/v1"
        api_key = env["NEBIUS_API_KEY"]
    else:
        raise ValueError(provider)

    specs = []
    for ei, e in enumerate(env_list):
        for d in diff_list:
            for s in range(seeds_per_cell):
                specs.append((e, d, seed_offset + ei * 1000 + d * 100 + s))

    summary_path = out_dir / f"molbio_{tag}_summary.jsonl"
    traces_path = out_dir / f"molbio_{tag}_trajectories.jsonl"
    sft_path = out_dir / f"molbio_{tag}_winning_sft.jsonl"

    print(f"Running MolBio-Design [{tag}]: {len(specs)} tasks x {n_rollouts} = {len(specs)*n_rollouts} rollouts | {provider} {model}", flush=True)
    tot_modal = tot_api = 0.0
    tot_pass = tot_roll = in_band = win_sft = 0

    for i in range(0, len(specs), concurrency):
        wave = specs[i : i + concurrency]
        handles = [
            (
                sp,
                run_molbio_task.spawn(
                    env_name=sp[0], difficulty=sp[1], seed=sp[2],
                    n_rollouts=n_rollouts, provider=provider, base_url=base_url, api_key=api_key,
                    model=model, temperature=temperature, max_turns=max_turns, reasoning_effort=reasoning_effort,
                ),
            )
            for sp in wave
        ]
        for sp, h in handles:
            try:
                res = h.get()
            except Exception as e:
                print(f"  [ERR {sp}]: {e}", flush=True)
                continue
            tot_modal += res["est_modal_usd"]
            tot_api += res["total_api_cost"]
            tot_pass += res["n_pass"]
            tot_roll += res["n_rollouts"]
            if res["in_grpo_band"]:
                in_band += 1
            with open(summary_path, "a") as fs:
                fs.write(json.dumps({k: v for k, v in res.items() if k != "rollouts"}) + "\n")
            with open(traces_path, "a") as ft, open(sft_path, "a") as fw:
                for r in res["rollouts"]:
                    ft.write(json.dumps(r) + "\n")
                    if r["grade"] == 1 and r["finish_reason"] == "submit_design":
                        fw.write(json.dumps({
                            "task_id": r["task_id"],
                            "env_suite": "molbio_design",
                            "family": r["family"],
                            "difficulty": r["difficulty"],
                            "model": r["model"],
                            "provider": r["provider"],
                            "reward": r["reward"],
                            "turns": r["turns"],
                            "prompt": r["messages"],
                            "tools": r["tools"],
                        }) + "\n")
                        win_sft += 1
            bt = "SWEET_SPOT" if res["in_grpo_band"] else ("TOO_HARD" if res["n_pass"] <= 1 else "TOO_EASY")
            print(
                f"  [{res['task_id']:24s}] pass={res['n_pass']}/{res['n_rollouts']} ({100*res['pass_rate']:5.1f}%) "
                f"[{bt:10s}] t={res['container_sec']:5.1f}s modal=${res['est_modal_usd']:.4f} api=${res['total_api_cost']:.4f}",
                flush=True,
            )

    print(
        f"\n=== DONE MolBio [{tag}]: tasks={len(specs)} | in_4of8_band={in_band}/{len(specs)} | "
        f"rollouts={tot_pass}/{tot_roll} ({100*tot_pass/max(1,tot_roll):.1f}%) | "
        f"winning_sft={win_sft} | Modal=${tot_modal:.4f} | API=${tot_api:.4f} ===",
        flush=True,
    )
