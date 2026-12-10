"""Stage 5 MolBio V7 design families (100% deterministic Biopython/NumPy verifiers):
  1. molbio_prime_base_edit       - ABE/CBE guide design installing a target AA change w/ 0 nonsynonymous bystanders
  2. molbio_silent_rs_mutagenesis - Site-directed missense mutagenesis + silent diagnostic restriction site within +-30bp
  3. molbio_qpcr_taqman           - Exon-junction isoform-specific qPCR TaqMan primers + hydrolysis probe
"""

from __future__ import annotations

import json
import math
import random
import re

from Bio.Seq import Seq
from Bio.SeqUtils import MeltingTemp

PRIME_BASE_EDIT_ENV = "molbio_prime_base_edit"
SILENT_RS_ENV = "molbio_silent_rs_mutagenesis"
QPCR_TAQMAN_ENV = "molbio_qpcr_taqman"
MOLBIO_V7_ENVS = (PRIME_BASE_EDIT_ENV, SILENT_RS_ENV, QPCR_TAQMAN_ENV)

_DNA_COMP = str.maketrans("ACGT", "TGCA")

ECOLI_CODON_WEIGHTS: dict[str, float] = {
    "TTT": 0.58, "TTC": 1.00, "TTA": 0.14, "TTG": 0.13, "CTT": 0.12, "CTC": 0.10, "CTA": 0.04, "CTG": 1.00,
    "ATT": 0.50, "ATC": 1.00, "ATA": 0.07, "ATG": 1.00, "GTT": 0.72, "GTC": 0.20, "GTA": 0.49, "GTG": 1.00,
    "TCT": 0.75, "TCC": 0.74, "TCA": 0.30, "TCG": 0.38, "AGT": 0.37, "AGC": 1.00,
    "CCT": 0.25, "CCC": 0.12, "CCA": 0.35, "CCG": 1.00, "ACT": 0.54, "ACC": 1.00, "ACA": 0.20, "ACG": 0.45,
    "GCT": 0.70, "GCC": 0.68, "GCA": 0.78, "GCG": 1.00, "TAT": 0.59, "TAC": 1.00,
    "CAT": 0.57, "CAC": 1.00, "CAA": 0.34, "CAG": 1.00, "AAT": 0.49, "AAC": 1.00,
    "AAA": 1.00, "AAG": 0.25, "GAT": 0.63, "GAC": 1.00, "GAA": 1.00, "GAG": 0.31,
    "TGT": 0.46, "TGC": 1.00, "TGG": 1.00, "CGT": 1.00, "CGC": 0.88, "CGA": 0.06, "CGG": 0.08, "AGA": 0.04, "AGG": 0.02,
    "GGT": 0.90, "GGC": 1.00, "GGA": 0.13, "GGG": 0.18,
}
AA_TO_CODONS: dict[str, list[str]] = {}
for _c in ECOLI_CODON_WEIGHTS:
    _aa = str(Seq(_c).translate())
    AA_TO_CODONS.setdefault(_aa, []).append(_c)

DIAG_ENZYMES: dict[str, str] = {
    "EcoRI": "GAATTC",
    "BamHI": "GGATCC",
    "HindIII": "AAGCTT",
    "NheI": "GCTAGC",
    "XhoI": "CTCGAG",
    "SalI": "GTCGAC",
    "PstI": "CTGCAG",
    "KpnI": "GGTACC",
    "XbaI": "TCTAGA",
    "SpeI": "ACTAGT",
}


def _rc(s: str) -> str:
    return s.translate(_DNA_COMP)[::-1]


def _gc_pct(s: str) -> float:
    return 100.0 * sum(b in "GC" for b in s) / max(1, len(s))


def _tm_nn(s: str) -> float:
    return float(MeltingTemp.Tm_NN(Seq(s), Na=50, Mg=1.5, dNTPs=0.2))


def _has_homopolymer(s: str, k: int = 4) -> bool:
    return bool(re.search(rf"(A{{{k},}}|C{{{k},}}|G{{{k},}}|T{{{k},}})", s))


def _max_3p_comp(a: str, b: str, tail: int = 8) -> int:
    """Longest exact Watson-Crick complementary match anchored near 3' end of a against b."""
    a_t = a[-tail:]
    rb = _rc(b)
    best = 0
    for L in range(1, len(a_t) + 1):
        if a_t[-L:] in rb:
            best = L
    return best


def _cai(dna: str) -> float:
    ws = [ECOLI_CODON_WEIGHTS.get(dna[i : i + 3], 0.01) for i in range(0, len(dna), 3)]
    return math.exp(sum(math.log(max(w, 1e-6)) for w in ws) / len(ws))


def _apply_base_edit(cds: str, editor: str, strand: str, spacer: str) -> tuple[str | None, str]:
    """Locate 20-nt spacer + NGG PAM on cds (+ or -) and edit all window nt 4..8 (1-indexed).
    ABE converts A->G on protospacer strand; CBE converts C->T on protospacer strand.
    Returns (edited_cds, pam) or (None, error_msg).
    """
    src_b, dst_b = ("A", "G") if editor == "ABE" else ("C", "T")
    if strand == "+":
        hits = [m.start() for m in re.finditer(f"(?={re.escape(spacer)})", cds)]
        valid = [pos for pos in hits if pos + 23 <= len(cds) and cds[pos + 21 : pos + 23] == "GG"]
        if not valid:
            return None, "spacer_with_NGG_not_found_on_plus"
        pos = valid[0]
        pam = cds[pos + 20 : pos + 23]
        arr = list(cds)
        for offset in range(3, 8):  # positions 4..8 (1-indexed)
            if arr[pos + offset] == src_b:
                arr[pos + offset] = dst_b
        return "".join(arr), pam
    elif strand == "-":
        rc_cds = _rc(cds)
        hits = [m.start() for m in re.finditer(f"(?={re.escape(spacer)})", rc_cds)]
        valid = [pos for pos in hits if pos + 23 <= len(rc_cds) and rc_cds[pos + 21 : pos + 23] == "GG"]
        if not valid:
            return None, "spacer_with_NGG_not_found_on_minus"
        pos = valid[0]
        pam = rc_cds[pos + 20 : pos + 23]
        arr = list(rc_cds)
        for offset in range(3, 8):
            if arr[pos + offset] == src_b:
                arr[pos + offset] = dst_b
        return _rc("".join(arr)), pam
    return None, "invalid_strand"


# ---------------------------------------------------------------------------
# 1. molbio_prime_base_edit
# ---------------------------------------------------------------------------

def _enumerate_valid_base_edits(task: dict) -> list[dict]:
    cds = task["cds"]
    wt_prot = str(Seq(cds).translate())
    mut_idx = int(task["mut_codon_idx"])
    target_aa = task["target_aa"]
    expected_prot = wt_prot[:mut_idx] + target_aa + wt_prot[mut_idx + 1 :]
    gc_lo, gc_hi = float(task["gc_lo"]), float(task["gc_hi"])
    bg_seqs = task["background_seqs"]
    bg_rc = [_rc(s) for s in bg_seqs]

    valid: list[dict] = []
    for editor in ("ABE", "CBE"):
        for strand in ("+", "-"):
            seq = cds if strand == "+" else _rc(cds)
            for pos in range(0, len(seq) - 22):
                if seq[pos + 21 : pos + 23] != "GG":
                    continue
                spacer = seq[pos : pos + 20]
                if "TTTT" in spacer:
                    continue
                gc = _gc_pct(spacer)
                if not (gc_lo <= gc <= gc_hi):
                    continue
                edited_cds, pam = _apply_base_edit(cds, editor, strand, spacer)
                if edited_cds is None:
                    continue
                if str(Seq(edited_cds).translate()) != expected_prot:
                    continue
                seed12 = spacer[8:]
                off_hit = False
                for bs in bg_seqs + bg_rc:
                    for m in re.finditer(f"(?={re.escape(seed12)})", bs):
                        p = m.start()
                        if p + 15 <= len(bs) and bs[p + 13 : p + 15] == "GG":
                            off_hit = True
                            break
                    if off_hit:
                        break
                if off_hit:
                    continue
                valid.append({"editor": editor, "strand": strand, "spacer": spacer, "pam": pam})
    return valid


def build_prime_base_edit_task(difficulty: int, seed: int) -> dict:
    rng = random.Random(seed)
    gc_lo, gc_hi = {1: (35.0, 70.0), 2: (40.0, 65.0), 3: (42.0, 62.0)}[difficulty]
    n_bg = {1: 2, 2: 4, 3: 6}[difficulty]

    # Pick a clean, biologically realistic editable codon transition:
    # ABE (+) ATG->GTG (M->V), TAT->TGT (Y->C), CAT->CGT (H->R), ACT->GCT (T->A), ATC->GTC (I->V)
    # CBE (+) CAG->TAG? no stop; CGT->TGT (R->C), CCA->CTA (P->L), ACT->ATT (T->I), TCT->TTT (S->F)
    transitions = [
        ("ABE", "TAT", "TGT", "Y", "C"),
        ("ABE", "CAT", "CGT", "H", "R"),
        ("ABE", "ACT", "GCT", "T", "A"),
        ("ABE", "ATC", "GTC", "I", "V"),
        ("CBE", "CGT", "TGT", "R", "C"),
        ("CBE", "TCT", "TTT", "S", "F"),
        ("CBE", "ACT", "ATT", "T", "I"),
        ("CBE", "CCT", "CTT", "P", "L"),
    ]
    for attempt in range(40):
        editor_hint, wt_cod, mut_cod, wt_aa, target_aa = rng.choice(transitions)
        # Build 36-codon CDS where flanking codons around mut_idx avoid extra editable bases in window
        # and include at least one NGG PAM downstream at distance 13..16 nt (so target base sits in nt 4..8!).
        n_codons = 36
        mut_idx = 18
        # Safe codons without A (for ABE) or without C (for CBE) so window has clean solution + decoy PAMs with bystanders!
        if editor_hint == "ABE":
            clean_cods = ["GCT", "GGT", "CTG", "TTT", "TTC", "TGG", "GTG", "GTC", "TCG", "TCT", "CCG", "CCT"]
            byst_cods = ["AAA", "CAA", "GAA", "AAT", "CAT", "GAT"]
        else:
            clean_cods = ["GGT", "GGA", "GGG", "TTG", "TTT", "ATG", "GTG", "GTA", "TGG", "GAT", "GAA", "AAA"]
            byst_cods = ["CCC", "CCA", "CCT", "ACC", "TCC", "GCC"]
        codons = [rng.choice(clean_cods) for _ in range(n_codons)]
        codons[0] = "ATG"
        codons[mut_idx] = wt_cod
        # Guarantee an NGG PAM 5 codons downstream (15 nt from start of mut_idx -> target base sits at pos 5-6 in 20-nt spacer!)
        codons[mut_idx + 5] = rng.choice(["TGG", "GGG", "AGG", "CGG"])
        # Inject decoy PAMs nearby with bystander codons to make naive selection fail!
        codons[mut_idx - 2] = rng.choice(byst_cods)
        codons[mut_idx + 3] = rng.choice(clean_cods)
        cds = "".join(codons)
        bg_seqs = ["".join(rng.choice("ACGT") for _ in range(180)) for _ in range(n_bg)]
        task = {
            "task_id": f"baseedit_d{difficulty}_s{seed}",
            "env_name": PRIME_BASE_EDIT_ENV,
            "difficulty": difficulty,
            "cds": cds,
            "mut_codon_idx": mut_idx,
            "wt_aa": wt_aa,
            "target_aa": target_aa,
            "gc_lo": gc_lo,
            "gc_hi": gc_hi,
            "editing_window_1idx": [4, 8],
            "background_seqs": bg_seqs,
        }
        sols = _enumerate_valid_base_edits(task)
        if sols:
            # At difficulty >= 2, plant an off-target trap for one decoy solution if >= 2 solutions exist!
            if difficulty >= 2 and len(sols) >= 2:
                trap_sp = sols[0]["spacer"]
                bg_seqs[0] = bg_seqs[0][:50] + trap_sp[8:] + "AGG" + bg_seqs[0][65:]
                task["background_seqs"] = bg_seqs
                sols2 = _enumerate_valid_base_edits(task)
                if not sols2:
                    bg_seqs[0] = "".join(rng.choice("ACGT") for _ in range(180))
                    task["background_seqs"] = bg_seqs
            task["prompt"] = (
                f"Design a base-editing guide (SpCas9 ABE [A->G] or CBE [C->T], NGG PAM, editing window positions 4..8 1-indexed) "
                f"for the coding sequence in `task_data.json` to install the missense substitution {wt_aa}{mut_idx + 1}{target_aa} "
                f"(0-indexed codon {mut_idx}). Constraints: (1) editing ALL editable bases in window positions 4..8 on the protospacer "
                f"strand must produce the exact target protein with ZERO nonsynonymous bystander edits; (2) no Pol-III 'TTTT' terminator; "
                f"(3) spacer GC% in [{gc_lo:.0f}%, {gc_hi:.0f}%]; (4) no exact 12-nt 3'-seed + NGG off-target match in `background_seqs` "
                f"(either strand). Submit JSON: {{\"editor\": \"ABE\"|\"CBE\", \"strand\": \"+\"|\"-\", \"spacer\": \"<20nt>\", \"pam\": \"<NGG>\"}}."
            )
            return task
    raise RuntimeError(f"Failed to build valid {PRIME_BASE_EDIT_ENV} task for seed={seed}")


def evaluate_prime_base_edit(task: dict, design: dict) -> dict:
    fails: list[str] = []
    editor = str(design.get("editor", "")).upper().strip()
    strand = str(design.get("strand", "")).strip()
    spacer = str(design.get("spacer", "")).upper().strip()
    pam_in = str(design.get("pam", "")).upper().strip()

    if editor not in ("ABE", "CBE"):
        fails.append("invalid_editor")
    if strand not in ("+", "-"):
        fails.append("invalid_strand")
    if len(spacer) != 20 or not set(spacer) <= set("ACGT"):
        fails.append("invalid_spacer_len_or_chars")
    if "TTTT" in spacer:
        fails.append("pol3_tttt_terminator")
    gc = _gc_pct(spacer) if spacer else 0.0
    if not (float(task["gc_lo"]) <= gc <= float(task["gc_hi"])):
        fails.append(f"gc_out_of_range({gc:.1f})")

    if not fails:
        cds = task["cds"]
        edited_cds, real_pam = _apply_base_edit(cds, editor, strand, spacer)
        if edited_cds is None:
            fails.append(real_pam)
        else:
            if pam_in and pam_in != real_pam:
                fails.append(f"pam_mismatch({pam_in}!={real_pam})")
            wt_prot = str(Seq(cds).translate())
            mut_idx = int(task["mut_codon_idx"])
            expected_prot = wt_prot[:mut_idx] + task["target_aa"] + wt_prot[mut_idx + 1 :]
            got_prot = str(Seq(edited_cds).translate())
            if got_prot != expected_prot:
                diffs = [
                    f"{wt_prot[i]}{i + 1}{got_prot[i]}"
                    for i in range(len(wt_prot))
                    if wt_prot[i] != got_prot[i]
                ]
                fails.append(f"protein_mismatch(diffs={diffs[:5]})")
            seed12 = spacer[8:]
            for bs in task["background_seqs"] + [_rc(s) for s in task["background_seqs"]]:
                for m in re.finditer(f"(?={re.escape(seed12)})", bs):
                    p = m.start()
                    if p + 15 <= len(bs) and bs[p + 13 : p + 15] == "GG":
                        fails.append("off_target_seed_ngg_hit")
                        break
                if "off_target_seed_ngg_hit" in fails:
                    break

    return {"all_pass": len(fails) == 0, "failed_checks": fails, "gc_pct": round(gc, 2)}


# ---------------------------------------------------------------------------
# 2. molbio_silent_rs_mutagenesis
# ---------------------------------------------------------------------------

def _find_silent_rs_solutions(task: dict) -> list[dict]:
    parent_dna = task["parent_dna"]
    mut_idx = int(task["mut_codon_idx"])
    target_aa = task["target_aa"]
    wt_prot = str(Seq(parent_dna).translate())
    target_prot = wt_prot[:mut_idx] + target_aa + wt_prot[mut_idx + 1 :]
    max_nt = int(task["max_nt_changes"])
    cai_min = float(task["cai_min"])
    forb_sites = [DIAG_ENZYMES[e] for e in task["forbidden_enzymes"]]
    diag_names = list(task["candidate_diagnostic_enzymes"])

    sols: list[dict] = []
    # Try planting each diagnostic enzyme site within +-30 bp of mut_idx*3 via minimal local codon edits
    mut_nt = mut_idx * 3
    for ename in diag_names:
        site = DIAG_ENZYMES[ename]
        if site in parent_dna:
            continue
        for pos in range(max(3, mut_nt - 30), min(len(parent_dna) - 9, mut_nt + 30)):
            # Determine affected codons spanning [pos, pos+6) plus mut_idx
            c_start = pos // 3
            c_end = (pos + 5) // 3
            # Check if every codon in [c_start..c_end] has a valid codon for target_prot that matches site!
            cand_lists = []
            ok_pos = True
            for ci in range(c_start, c_end + 1):
                aa = target_prot[ci]
                cands = []
                for cod in AA_TO_CODONS[aa]:
                    # Check overlap with site
                    match = True
                    for bi in range(3):
                        gp = ci * 3 + bi
                        if pos <= gp < pos + 6 and cod[bi] != site[gp - pos]:
                            match = False
                            break
                    if match:
                        cands.append(cod)
                if not cands:
                    ok_pos = False
                    break
                cand_lists.append((ci, cands))
            if not ok_pos:
                continue
            # Also pick best codon for mut_idx if outside [c_start..c_end]
            parent_cods = [parent_dna[i : i + 3] for i in range(0, len(parent_dna), 3)]
            new_cods = list(parent_cods)
            for ci, cands in cand_lists:
                # Choose codon minimizing Hamming distance to parent_cods[ci] (tie-break highest CAI weight)
                best_c = min(cands, key=lambda c: (sum(x != y for x, y in zip(c, parent_cods[ci])), -ECOLI_CODON_WEIGHTS[c]))
                new_cods[ci] = best_c
            if not (c_start <= mut_idx <= c_end):
                best_m = min(
                    AA_TO_CODONS[target_aa],
                    key=lambda c: (sum(x != y for x, y in zip(c, parent_cods[mut_idx])), -ECOLI_CODON_WEIGHTS[c]),
                )
                new_cods[mut_idx] = best_m
            cand_dna = "".join(new_cods)
            nt_diffs = sum(x != y for x, y in zip(cand_dna, parent_dna))
            if nt_diffs > max_nt:
                continue
            if cand_dna.count(site) != 1:
                continue
            if any(fs in cand_dna for fs in forb_sites):
                continue
            if _has_homopolymer(cand_dna, 6):
                continue
            if _cai(cand_dna) < cai_min:
                continue
            sols.append({"mutant_dna": cand_dna, "diagnostic_enzyme": ename, "site_pos_nt": pos})
            break
    return sols


def build_silent_rs_task(difficulty: int, seed: int) -> dict:
    rng = random.Random(seed)
    n_aa = {1: 42, 2: 50, 3: 58}[difficulty]
    max_nt = {1: 8, 2: 6, 3: 5}[difficulty]
    cai_min = {1: 0.78, 2: 0.82, 3: 0.85}[difficulty]
    all_e = list(DIAG_ENZYMES.keys())
    for _ in range(40):
        rng.shuffle(all_e)
        cand_diag = sorted(all_e[:5])
        forb = sorted(all_e[5:8])
        aas = [a for a in AA_TO_CODONS if a not in ("M", "W")]
        prot = ["M"] + [rng.choice(aas) for _ in range(n_aa - 1)]
        cods = [max(AA_TO_CODONS[a], key=lambda c: ECOLI_CODON_WEIGHTS[c]) for a in prot]
        mut_idx = n_aa // 2
        # Plant a silent-site-ready dipeptide within +-18 bp of mut_idx (e.g., Glu-Phe = GAA TTC -> EcoRI, Gly-Ser = GGA TCC -> BamHI, Ala-Ser = GCT AGC -> NheI)
        # Keep parent codons different from the restriction site so site does NOT exist in WT!
        plant_map = {
            "EcoRI": ("E", "F", "GAG", "TTT"),
            "BamHI": ("G", "S", "GGC", "AGC"),
            "HindIII": ("K", "L", "AAA", "CTG"),
            "NheI": ("A", "S", "GCG", "AGC"),
            "XhoI": ("L", "E", "CTG", "GAA"),
            "SalI": ("V", "D", "GTG", "GAT"),
            "PstI": ("L", "Q", "CTG", "CAA"),
            "KpnI": ("G", "T", "GGC", "ACG"),
            "XbaI": ("S", "R", "AGC", "CGT"),
            "SpeI": ("T", "S", "ACG", "AGC"),
        }
        chosen_e = rng.choice(cand_diag)
        a1, a2, c1, c2 = plant_map[chosen_e]
        offset_cod = rng.choice([-4, -3, 2, 3, 4])
        p_idx = mut_idx + offset_cod
        prot[p_idx], prot[p_idx + 1] = a1, a2
        cods[p_idx], cods[p_idx + 1] = c1, c2
        # Pick target missense mutation reachable in 1 nt change
        wt_aa = prot[mut_idx]
        wt_c = cods[mut_idx]
        one_nt_alts = []
        for i in range(3):
            for b in "ACGT":
                if b == wt_c[i]:
                    continue
                nc = wt_c[:i] + b + wt_c[i + 1 :]
                na = str(Seq(nc).translate())
                if na != "*" and na != wt_aa:
                    one_nt_alts.append(na)
        if not one_nt_alts:
            continue
        target_aa = rng.choice(sorted(set(one_nt_alts)))
        parent_dna = "".join(cods)
        # Ensure parent has none of candidate_diagnostic_enzymes or forbidden_enzymes
        if any(DIAG_ENZYMES[e] in parent_dna for e in cand_diag + forb) or _has_homopolymer(parent_dna, 6):
            continue
        task = {
            "task_id": f"silentrs_d{difficulty}_s{seed}",
            "env_name": SILENT_RS_ENV,
            "difficulty": difficulty,
            "parent_dna": parent_dna,
            "mut_codon_idx": mut_idx,
            "wt_aa": wt_aa,
            "target_aa": target_aa,
            "candidate_diagnostic_enzymes": cand_diag,
            "forbidden_enzymes": forb,
            "enzyme_sites": {e: DIAG_ENZYMES[e] for e in cand_diag + forb},
            "ecoli_codon_weights": ECOLI_CODON_WEIGHTS,
            "max_nt_changes": max_nt,
            "max_site_distance_bp": 30,
            "cai_min": cai_min,
        }
        if _find_silent_rs_solutions(task):
            task["prompt"] = (
                f"Perform site-directed mutagenesis + silent diagnostic restriction-site engineering on `parent_dna` in `task_data.json`. "
                f"Install the missense mutation {wt_aa}{mut_idx + 1}{target_aa} (0-indexed codon {mut_idx}) AND introduce a UNIQUE cut site "
                f"(count == 1 across full CDS) for ONE enzyme from `candidate_diagnostic_enzymes` within ±30 bp of nt {mut_idx * 3} "
                f"using ONLY silent changes elsewhere. Constraints: (1) exact target protein sequence; (2) <= {max_nt} total nucleotide "
                f"changes from `parent_dna`; (3) CAI >= {cai_min:.2f}; (4) ZERO sites from `forbidden_enzymes` and no homopolymers >= 6 nt. "
                f"Submit JSON: {{\"mutant_dna\": \"<CDS>\", \"diagnostic_enzyme\": \"<name>\", \"site_pos_nt\": <0-based nt index>}}."
            )
            return task
    raise RuntimeError(f"Failed to build valid {SILENT_RS_ENV} task for seed={seed}")


def evaluate_silent_rs(task: dict, design: dict) -> dict:
    fails: list[str] = []
    parent_dna = task["parent_dna"]
    mut_dna = str(design.get("mutant_dna", "")).upper().strip()
    ename = str(design.get("diagnostic_enzyme", "")).strip()
    site_pos = design.get("site_pos_nt")

    if len(mut_dna) != len(parent_dna) or not set(mut_dna) <= set("ACGT"):
        fails.append("invalid_mutant_dna_len_or_chars")
    if ename not in task["candidate_diagnostic_enzymes"]:
        fails.append("invalid_diagnostic_enzyme")

    if not fails:
        wt_prot = str(Seq(parent_dna).translate())
        mut_idx = int(task["mut_codon_idx"])
        expected_prot = wt_prot[:mut_idx] + task["target_aa"] + wt_prot[mut_idx + 1 :]
        if str(Seq(mut_dna).translate()) != expected_prot:
            fails.append("protein_mismatch")
        nt_diffs = sum(x != y for x, y in zip(mut_dna, parent_dna))
        if nt_diffs > int(task["max_nt_changes"]):
            fails.append(f"too_many_nt_changes({nt_diffs}>{task['max_nt_changes']})")
        site = DIAG_ENZYMES[ename]
        hits = [m.start() for m in re.finditer(f"(?={re.escape(site)})", mut_dna)]
        if len(hits) != 1:
            fails.append(f"diagnostic_site_count({len(hits)}!=1)")
        else:
            p = hits[0]
            if abs(p - mut_idx * 3) > int(task["max_site_distance_bp"]):
                fails.append(f"site_too_far({abs(p - mut_idx * 3)}>30)")
            if site_pos is not None and int(site_pos) != p:
                fails.append(f"site_pos_mismatch({site_pos}!={p})")
        for fe in task["forbidden_enzymes"]:
            if DIAG_ENZYMES[fe] in mut_dna:
                fails.append(f"forbidden_site_{fe}")
        if _has_homopolymer(mut_dna, 6):
            fails.append("homopolymer_ge_6")
        cval = _cai(mut_dna)
        if cval < float(task["cai_min"]):
            fails.append(f"cai_low({cval:.3f}<{task['cai_min']})")
        return {"all_pass": len(fails) == 0, "failed_checks": fails, "nt_changes": nt_diffs, "cai": round(cval, 4)}
    return {"all_pass": False, "failed_checks": fails}


# ---------------------------------------------------------------------------
# 3. molbio_qpcr_taqman
# ---------------------------------------------------------------------------

def _min_mismatches_in_seq(query: str, target: str) -> int:
    L = len(query)
    if len(target) < L:
        return L
    best = L
    for seq in (target, _rc(target)):
        for i in range(0, len(seq) - L + 1):
            mm = sum(a != b for a, b in zip(query, seq[i : i + L]))
            if mm < best:
                best = mm
                if best == 0:
                    return 0
    return best


def _find_qpcr_solution(task: dict) -> dict | None:
    tx = task["target_transcript"]
    jpos = int(task["junction_pos"])
    alts = task["alt_isoforms"]
    min_mm = int(task["min_probe_mismatches_alt"])

    # 1. Find junction-spanning probes (22..28 nt, no 5'-G, Tm in [68.5, 74.0], GC in [38, 65], no homopolymer>=4)
    probes = []
    for L in range(22, 29):
        for start in range(max(0, jpos - L + 4), min(len(tx) - L, jpos - 3) + 1):
            sub = tx[start : start + L]
            for strand, cand in (("+", sub), ("-", _rc(sub))):
                if cand.startswith("G"):
                    continue
                if _has_homopolymer(cand, 4):
                    continue
                gc = _gc_pct(cand)
                if not (35.0 <= gc <= 65.0):
                    continue
                tm = _tm_nn(cand)
                if not (68.0 <= tm <= 74.5):
                    continue
                if all(_min_mismatches_in_seq(cand, a) >= min_mm for a in alts):
                    probes.append((start, start + L, cand, tm))
            if len(probes) >= 24:
                break
        if len(probes) >= 24:
            break
    if not probes:
        return None

    # 2. Find valid forward primers upstream of probe & reverse primers downstream of probe
    for p_s, p_e, probe, p_tm in probes:
        fwds = []
        for f_s in range(max(0, p_s - 55), max(0, p_s - 18)):
            for f_L in (19, 20, 21, 22):
                if f_s + f_L > p_s - 2:
                    continue
                f_seq = tx[f_s : f_s + f_L]
                if _has_homopolymer(f_seq, 4):
                    continue
                gc = _gc_pct(f_seq)
                if not (40.0 <= gc <= 60.0):
                    continue
                tm = _tm_nn(f_seq)
                if 57.5 <= tm <= min(62.5, p_tm - 8.0) and _max_3p_comp(f_seq, f_seq) <= 4:
                    fwds.append((f_s, f_seq, tm))
        if not fwds:
            continue
        for r_e in range(min(len(tx), p_e + 20), min(len(tx), p_e + 65) + 1):
            for r_L in (19, 20, 21, 22):
                r_s = r_e - r_L
                if r_s < p_e + 2:
                    continue
                r_seq = _rc(tx[r_s:r_e])
                if _has_homopolymer(r_seq, 4):
                    continue
                gc = _gc_pct(r_seq)
                if not (40.0 <= gc <= 60.0):
                    continue
                tm_r = _tm_nn(r_seq)
                if not (57.5 <= tm_r <= min(62.5, p_tm - 8.0)) or _max_3p_comp(r_seq, r_seq) > 4:
                    continue
                for f_s, f_seq, tm_f in fwds:
                    amp = r_e - f_s
                    if 70 <= amp <= 150 and abs(tm_f - tm_r) <= 2.0 and _max_3p_comp(f_seq, r_seq) <= 4:
                        return {"forward_primer": f_seq, "reverse_primer": r_seq, "probe": probe}
    return None


def build_qpcr_taqman_task(difficulty: int, seed: int) -> dict:
    rng = random.Random(seed)
    min_mm = {1: 3, 2: 4, 3: 5}[difficulty]
    for _ in range(40):
        # Generate random balanced GC (~52%) exon1 (140bp) + exon2 (140bp) + alt_exon (140bp)
        def _rand_dna(n: int, gc_prob: float) -> str:
            out = []
            for _i in range(n):
                out.append(rng.choice("GC") if rng.random() < gc_prob else rng.choice("AT"))
            return "".join(out)

        exon1 = _rand_dna(130, 0.50) + _rand_dna(20, 0.62)  # GC-richer junction region for high-Tm probe!
        exon2 = _rand_dna(20, 0.62) + _rand_dna(130, 0.50)
        alt_exon = _rand_dna(140, 0.52)
        intron = _rand_dna(90, 0.48)
        target_tx = exon1 + exon2
        alts = [exon1 + alt_exon, alt_exon + exon2]
        if difficulty >= 2:
            alts.append(exon1 + intron + exon2)  # intron retention isoform!
        task = {
            "task_id": f"qpcr_d{difficulty}_s{seed}",
            "env_name": QPCR_TAQMAN_ENV,
            "difficulty": difficulty,
            "target_transcript": target_tx,
            "junction_pos": len(exon1),
            "alt_isoforms": alts,
            "amplicon_range_bp": [70, 150],
            "primer_tm_range_c": [57.5, 62.5],
            "max_primer_tm_diff_c": 2.0,
            "min_probe_tm_delta_c": 8.0,
            "max_probe_tm_c": 74.5,
            "min_junction_flank_nt": 4,
            "min_probe_mismatches_alt": min_mm,
        }
        if _find_qpcr_solution(task) is not None:
            task["prompt"] = (
                f"Design an isoform-specific exon-junction TaqMan qPCR assay for `target_transcript` in `task_data.json` "
                f"(exon1-exon2 junction at 0-based index {len(exon1)}). Constraints: (1) forward primer (18-24 nt) in exon1, "
                f"reverse primer (18-24 nt, 5'->3' antisense) in exon2, amplicon length 70-150 bp; (2) internal probe (20-30 nt, "
                f"+ or - strand strictly between primers) spanning junction index {len(exon1)} with >= 4 nt on each exon; "
                f"(3) Tm_NN(Na=50, Mg=1.5, dNTPs=0.2): primers in [57.5, 62.5]°C with |Tm_fwd - Tm_rev| <= 2.0°C, and "
                f"Tm(probe) >= max(Tm_fwd, Tm_rev) + 8.0°C (<= 74.5°C); (4) NO 5'-G on probe; (5) GC 40-60% (primers) / 35-65% (probe), "
                f"no homopolymer >= 4 nt, 3'-end dimer overlap <= 4 bp; (6) probe has >= {min_mm} mismatches against every window "
                f"of every sequence in `alt_isoforms`. Submit JSON: {{\"forward_primer\": \"...\", \"reverse_primer\": \"...\", \"probe\": \"...\"}}."
            )
            return task
    raise RuntimeError(f"Failed to build valid {QPCR_TAQMAN_ENV} task for seed={seed}")


def evaluate_qpcr_taqman(task: dict, design: dict) -> dict:
    fails: list[str] = []
    tx = task["target_transcript"]
    jpos = int(task["junction_pos"])
    fwd = str(design.get("forward_primer", "")).upper().strip()
    rev = str(design.get("reverse_primer", "")).upper().strip()
    probe = str(design.get("probe", "")).upper().strip()

    for name, s, lo, hi in (("fwd", fwd, 18, 24), ("rev", rev, 18, 24), ("probe", probe, 20, 30)):
        if not (lo <= len(s) <= hi) or not set(s) <= set("ACGT"):
            fails.append(f"invalid_{name}_len_or_chars")
    if fails:
        return {"all_pass": False, "failed_checks": fails}

    f_idx = tx.find(fwd)
    r_rc = _rc(rev)
    r_idx = tx.find(r_rc)
    if f_idx < 0 or f_idx + len(fwd) > jpos:
        fails.append("fwd_not_in_exon1")
    if r_idx < 0 or r_idx < jpos:
        fails.append("rev_not_in_exon2")
    amp = (r_idx + len(rev)) - f_idx if (f_idx >= 0 and r_idx >= 0) else -1
    if not (70 <= amp <= 150):
        fails.append(f"amplicon_len({amp})")

    p_idx = tx.find(probe)
    if p_idx < 0:
        p_idx = tx.find(_rc(probe))
    if p_idx < 0:
        fails.append("probe_not_in_transcript")
    else:
        p_end = p_idx + len(probe)
        if f_idx >= 0 and p_idx < f_idx + len(fwd):
            fails.append("probe_overlaps_fwd")
        if r_idx >= 0 and p_end > r_idx:
            fails.append("probe_overlaps_rev")
        if not (p_idx <= jpos - 4 and p_end >= jpos + 4):
            fails.append("probe_does_not_span_junction_4nt")

    if probe.startswith("G"):
        fails.append("probe_5prime_G_quenching")
    for name, s, glo, ghi in (("fwd", fwd, 40.0, 60.0), ("rev", rev, 40.0, 60.0), ("probe", probe, 35.0, 65.0)):
        gc = _gc_pct(s)
        if not (glo <= gc <= ghi):
            fails.append(f"{name}_gc({gc:.1f})")
        if _has_homopolymer(s, 4):
            fails.append(f"{name}_homopolymer_ge4")

    tm_f, tm_r, tm_p = _tm_nn(fwd), _tm_nn(rev), _tm_nn(probe)
    if not (57.5 <= tm_f <= 62.5):
        fails.append(f"tm_fwd({tm_f:.1f})")
    if not (57.5 <= tm_r <= 62.5):
        fails.append(f"tm_rev({tm_r:.1f})")
    if abs(tm_f - tm_r) > 2.0:
        fails.append(f"tm_diff({abs(tm_f - tm_r):.1f})")
    if tm_p < max(tm_f, tm_r) + 8.0 or tm_p > 74.5:
        fails.append(f"tm_probe({tm_p:.1f}_vs_max_primer_{max(tm_f, tm_r):.1f})")

    if max(_max_3p_comp(fwd, fwd), _max_3p_comp(rev, rev), _max_3p_comp(fwd, rev)) > 4:
        fails.append("primer_3p_dimer_gt4")

    min_mm = int(task["min_probe_mismatches_alt"])
    for idx_a, alt in enumerate(task["alt_isoforms"]):
        mm = _min_mismatches_in_seq(probe, alt)
        if mm < min_mm:
            fails.append(f"probe_offtarget_alt{idx_a}(mm={mm}<{min_mm})")

    return {
        "all_pass": len(fails) == 0,
        "failed_checks": fails,
        "amplicon_bp": amp,
        "tm_fwd": round(tm_f, 2),
        "tm_rev": round(tm_r, 2),
        "tm_probe": round(tm_p, 2),
    }


# ---------------------------------------------------------------------------
# Unified dispatch + selftest
# ---------------------------------------------------------------------------

def build_task(env_name: str, difficulty: int, seed: int) -> dict:
    if env_name == PRIME_BASE_EDIT_ENV:
        return build_prime_base_edit_task(difficulty, seed)
    if env_name == SILENT_RS_ENV:
        return build_silent_rs_task(difficulty, seed)
    if env_name == QPCR_TAQMAN_ENV:
        return build_qpcr_taqman_task(difficulty, seed)
    raise ValueError(f"Unknown MolBio V7 env: {env_name}")


def evaluate_design(task: dict, design: dict) -> dict:
    en = task["env_name"]
    if en == PRIME_BASE_EDIT_ENV:
        return evaluate_prime_base_edit(task, design)
    if en == SILENT_RS_ENV:
        return evaluate_silent_rs(task, design)
    if en == QPCR_TAQMAN_ENV:
        return evaluate_qpcr_taqman(task, design)
    raise ValueError(f"Unknown MolBio V7 env: {en}")


def solve_reference(task: dict) -> dict:
    en = task["env_name"]
    if en == PRIME_BASE_EDIT_ENV:
        return _enumerate_valid_base_edits(task)[0]
    if en == SILENT_RS_ENV:
        return _find_silent_rs_solutions(task)[0]
    if en == QPCR_TAQMAN_ENV:
        sol = _find_qpcr_solution(task)
        assert sol is not None
        return sol
    raise ValueError(f"Unknown MolBio V7 env: {en}")


def selftest(n_seeds: int = 12, seed_offset: int = 61000) -> dict:
    report = {}
    for env_name in MOLBIO_V7_ENVS:
        checked = 0
        for diff in (1, 2, 3):
            for i in range(n_seeds):
                s = seed_offset + diff * 100 + i
                t = build_task(env_name, diff, s)
                assert t == build_task(env_name, diff, s), f"Non-deterministic {env_name}"
                sol = solve_reference(t)
                res = evaluate_design(t, sol)
                assert res["all_pass"], f"Reference failed {env_name} d{diff} s{s}: {res}"
                checked += 1
        report[env_name] = {"ok": True, "checked": checked}
    return report


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
