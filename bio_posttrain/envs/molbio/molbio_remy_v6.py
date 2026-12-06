"""New MolBio v6 design families: 4-part Golden Gate domestication + Dual-Isoform siRNA."""

from __future__ import annotations

import itertools
import json
import math
import random
import re

from Bio.Seq import Seq
from Bio.SeqUtils import MeltingTemp

GOLDEN_GATE_ENV = "golden_gate_4part_remy_v6"
SIRNA_DUAL_ENV = "sirna_dual_isoform_remy_v6"
REMY_V6_ENVS = (GOLDEN_GATE_ENV, SIRNA_DUAL_ENV)

# Standard E. coli CAI weights (matches molbio_design_modal.py)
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

TYPE_IIS_SITES = ["GGTCTC", "GAGACC", "CGTCTC", "GAGACG", "GAAGAC", "GTCTTC"]
_DNA_COMP = str.maketrans("ACGT", "TGCA")
_RNA_COMP = str.maketrans("ACGU", "UGCA")


def _rc_dna(s: str) -> str:
    return s.translate(_DNA_COMP)[::-1]


def _rc_rna(s: str) -> str:
    return s.translate(_RNA_COMP)[::-1]


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b, strict=True))


def _cai(dna: str) -> float:
    ws = [ECOLI_CODON_WEIGHTS.get(dna[i : i + 3], 0.01) for i in range(0, len(dna), 3)]
    return math.exp(sum(math.log(max(w, 1e-6)) for w in ws) / len(ws))


# ---------------------------------------------------------------------------
# 1. golden_gate_4part_remy_v6
# ---------------------------------------------------------------------------
def build_golden_gate_task(difficulty: int, seed: int) -> dict:
    rng = random.Random(seed)
    n_aa = {1: 42, 2: 52, 3: 60}[difficulty]
    cai_min = {1: 0.80, 2: 0.84, 3: 0.87}[difficulty]
    min_ham = {1: 2, 2: 2, 3: 3}[difficulty]
    valid_4mers = [
        "".join(t)
        for t in itertools.product("ACGT", repeat=4)
        if ("".join(t) != _rc_dna("".join(t))) and (1 <= sum(b in "GC" for b in t) <= 3) and len(set(t)) > 1
    ]
    left_scar = rng.choice(valid_4mers)
    right_candidates = [
        o for o in valid_4mers if _hamming(o, left_scar) >= min_ham and _hamming(o, _rc_dna(left_scar)) >= min_ham
    ]
    right_scar = rng.choice(right_candidates)

    # Construct a parent CDS guaranteed to contain 3 internal Type IIS restriction sites!
    aas = [aa for aa in AA_TO_CODONS if aa not in ("M", "W")]
    prot_list = ["M"] + [rng.choice(aas) for _ in range(n_aa - 1)]
    parent_codons = [max(AA_TO_CODONS[aa], key=lambda c: ECOLI_CODON_WEIGHTS[c]) for aa in prot_list]
    # Inject 3 Type IIS sites in-frame by picking codons that spell GGTCTC (Gly-Leu), CGTCTC (Arg-Leu), GAAGAC (Glu-Asp)
    injections = [
        (max(3, n_aa // 4), ("G", "L"), ("GGT", "CTC")),
        (max(8, n_aa // 2), ("R", "L"), ("CGT", "CTC")),
        (max(13, (3 * n_aa) // 4), ("E", "D"), ("GAA", "GAC")),
    ]
    for pos, (a1, a2), (c1, c2) in injections:
        prot_list[pos], prot_list[pos + 1] = a1, a2
        parent_codons[pos], parent_codons[pos + 1] = c1, c2

    protein_seq = "".join(prot_list)
    parent_dna = "".join(parent_codons)
    task = {
        "task_id": f"remy_gg4_d{difficulty}_s{seed}",
        "env_name": GOLDEN_GATE_ENV,
        "difficulty": difficulty,
        "seed": seed,
        "protein_seq": protein_seq,
        "parent_dna": parent_dna,
        "vector_left_overhang": left_scar,
        "vector_right_overhang": right_scar,
        "forbidden_sites": list(TYPE_IIS_SITES),
        "ecoli_codon_weights": ECOLI_CODON_WEIGHTS,
        "constraints": {
            "cai_min": cai_min,
            "gc_min_pct": 45.0,
            "gc_max_pct": 60.0,
            "window_gc_len": 30,
            "window_gc_min_pct": 33.0,
            "window_gc_max_pct": 70.0,
            "max_homopolymer": 4,
            "min_overhang_hamming": min_ham,
        },
        "protocol": (
            "Design BOTH (1) a domesticated coding DNA sequence `domesticated_dna` for `protein_seq` and "
            "(2) three internal 4-nt Golden Gate fusion overhangs `internal_overhangs` (list of 3 uppercase ACGT 4-mers) "
            "for assembling 4 parts between `vector_left_overhang` and `vector_right_overhang`.\n"
            "CDS gates: `domesticated_dna` must be uppercase ACGT of length 3*len(protein_seq), translate identically "
            "to `protein_seq` (standard table, no stop codon), contain ZERO occurrences of any motif in `forbidden_sites` "
            "(BsaI/BsmBI/BbsI), contain no homopolymer >= 5 bases (max run length <= 4), have global GC% in [gc_min_pct, gc_max_pct], "
            "every 30-nt sliding window GC% in [window_gc_min_pct, window_gc_max_pct], and E. coli CAI (geometric mean of "
            "`ecoli_codon_weights` over all codons) >= `cai_min`.\n"
            "Overhang gates: form the 5-overhang set [vector_left_overhang, *internal_overhangs, vector_right_overhang]. "
            "Every overhang must be 4 uppercase ACGT bases, non-palindromic (oh != revcomp(oh)), have 1 to 3 G/C bases "
            "(25%–75% GC), and EVERY unordered pair (a, b) among all 5 overhangs must satisfy Hamming(a, b) >= min_overhang_hamming "
            "AND Hamming(a, revcomp(b)) >= min_overhang_hamming.\n"
            "Submit JSON: {\"domesticated_dna\": \"...\", \"internal_overhangs\": [\"NNNN\", \"NNNN\", \"NNNN\"]}."
        ),
        "prompt": (
            "Domesticate the coding sequence to remove all Type IIS restriction sites while preserving protein translation and "
            "expression metrics, and design three orthogonal 4-nt Golden Gate overhangs compatible with the fixed vector scars. "
            "Read task_data.json via run_python, validate with evaluate_design (budget 4), and submit via submit_design."
        ),
    }
    design = solve_golden_gate_reference(task)
    ev = evaluate_golden_gate(task, design)
    if not ev["all_pass"]:
        raise RuntimeError(f"Golden Gate reference failed: {ev}")
    return task


def evaluate_golden_gate(task: dict, design: dict) -> dict:
    if task.get("env_name") != GOLDEN_GATE_ENV:
        raise ValueError(f"Unsupported env_name {task.get('env_name')!r}")
    if not isinstance(design, dict):
        return {"all_pass": False, "failed_checks": ["design_must_be_object"], "metrics": {}}
    dna = str(design.get("domesticated_dna", "")).strip().upper()
    ohs = design.get("internal_overhangs")
    c = task["constraints"]
    prot = task["protein_seq"]
    fails = []
    metrics: dict = {}

    if re.fullmatch(r"[ACGT]+", dna) is None or len(dna) != 3 * len(prot):
        fails.append(f"invalid_dna_len({len(dna)}_vs_{3*len(prot)})")
    else:
        trans = str(Seq(dna).translate())
        if trans != prot:
            fails.append("translation_mismatch")
        for site in task["forbidden_sites"]:
            if site in dna:
                fails.append(f"forbidden_site_{site}")
        if re.search(r"A{5}|C{5}|G{5}|T{5}", dna):
            fails.append("homopolymer_ge_5")
        gc = 100.0 * (dna.count("G") + dna.count("C")) / len(dna)
        metrics["gc_pct"] = round(gc, 3)
        if not (c["gc_min_pct"] <= gc <= c["gc_max_pct"]):
            fails.append(f"gc_pct={gc:.2f}")
        w = c["window_gc_len"]
        w_gcs = [100.0 * (dna[i : i + w].count("G") + dna[i : i + w].count("C")) / w for i in range(len(dna) - w + 1)]
        metrics["min_win_gc"] = round(min(w_gcs), 2)
        metrics["max_win_gc"] = round(max(w_gcs), 2)
        if min(w_gcs) < c["window_gc_min_pct"] or max(w_gcs) > c["window_gc_max_pct"]:
            fails.append("window_gc_out_of_range")
        cai = _cai(dna)
        metrics["cai"] = round(cai, 4)
        if cai < c["cai_min"]:
            fails.append(f"cai={cai:.4f}<{c['cai_min']}")

    if not isinstance(ohs, list) or len(ohs) != 3 or not all(isinstance(x, str) for x in ohs):
        fails.append("internal_overhangs_must_be_3_strings")
    else:
        clean_ohs = [x.strip().upper() for x in ohs]
        all_ohs = [task["vector_left_overhang"], *clean_ohs, task["vector_right_overhang"]]
        bad_oh = False
        for i, oh in enumerate(clean_ohs):
            if re.fullmatch(r"[ACGT]{4}", oh) is None:
                fails.append(f"oh_{i+1}_invalid")
                bad_oh = True
            else:
                if oh == _rc_dna(oh):
                    fails.append(f"oh_{i+1}_palindromic")
                gcn = oh.count("G") + oh.count("C")
                if not (1 <= gcn <= 3):
                    fails.append(f"oh_{i+1}_gc_extreme")
        if not bad_oh:
            min_h = 4
            for i, j in itertools.combinations(range(5), 2):
                d = min(_hamming(all_ohs[i], all_ohs[j]), _hamming(all_ohs[i], _rc_dna(all_ohs[j])))
                min_h = min(min_h, d)
                if d < c["min_overhang_hamming"]:
                    fails.append(f"oh_pair_{i}_{j}_hamming={d}<{c['min_overhang_hamming']}")
            metrics["min_overhang_hamming"] = min_h

    return {"all_pass": not fails, "failed_checks": fails, "metrics": metrics}


def solve_golden_gate_reference(task: dict) -> dict:
    prot = task["protein_seq"]
    c = task["constraints"]
    rng = random.Random(task["seed"] + 99991)
    # Optimize CDS by greedy high-CAI + stochastic repair of sites/GC/homopolymers
    codons = [max(AA_TO_CODONS[aa], key=lambda x: ECOLI_CODON_WEIGHTS[x]) for aa in prot]

    def _bad_score(cs: list[str]) -> tuple[int, int, float, float]:
        s = "".join(cs)
        sites = sum(s.count(m) for m in task["forbidden_sites"])
        homo = len(re.findall(r"A{5}|C{5}|G{5}|T{5}", s))
        w = c["window_gc_len"]
        wg = [100.0 * (s[i : i + w].count("G") + s[i : i + w].count("C")) / w for i in range(len(s) - w + 1)]
        w_pen = sum(max(0.0, c["window_gc_min_pct"] - g) + max(0.0, g - c["window_gc_max_pct"]) for g in wg)
        gc = 100.0 * (s.count("G") + s.count("C")) / len(s)
        gc_pen = max(0.0, c["gc_min_pct"] - gc) + max(0.0, gc - c["gc_max_pct"])
        cai_pen = max(0.0, c["cai_min"] - _cai(s)) * 200.0
        return (sites + homo, int(w_pen > 0 or gc_pen > 0 or cai_pen > 0), w_pen + gc_pen + cai_pen, -_cai(s))

    cur = _bad_score(codons)
    for _ in range(4000):
        if cur[0] == 0 and cur[1] == 0:
            break
        pos = rng.randrange(len(prot))
        alts = AA_TO_CODONS[prot[pos]]
        if len(alts) == 1:
            continue
        old = codons[pos]
        best_c, best_sc = old, cur
        for cand in alts:
            codons[pos] = cand
            sc = _bad_score(codons)
            if sc < best_sc:
                best_sc, best_c = sc, cand
        codons[pos] = best_c
        cur = best_sc
    dna = "".join(codons)

    # Backtracking search for 3 orthogonal 4-nt overhangs
    min_h = c["min_overhang_hamming"]
    pool = [
        "".join(t)
        for t in itertools.product("ACGT", repeat=4)
        if "".join(t) != _rc_dna("".join(t)) and 1 <= sum(b in "GC" for b in t) <= 3
    ]
    fixed = [task["vector_left_overhang"], task["vector_right_overhang"]]
    pool = [o for o in pool if all(min(_hamming(o, f), _hamming(o, _rc_dna(f))) >= min_h for f in fixed)]
    chosen: list[str] = []
    for i, o1 in enumerate(pool):
        for j in range(i + 1, len(pool)):
            o2 = pool[j]
            if min(_hamming(o1, o2), _hamming(o1, _rc_dna(o2))) < min_h:
                continue
            for k in range(j + 1, len(pool)):
                o3 = pool[k]
                if (
                    min(_hamming(o1, o3), _hamming(o1, _rc_dna(o3))) >= min_h
                    and min(_hamming(o2, o3), _hamming(o2, _rc_dna(o3))) >= min_h
                ):
                    chosen = [o1, o2, o3]
                    break
            if chosen:
                break
        if chosen:
            break
    if not chosen:
        raise ValueError(f"No orthogonal overhangs for {task['task_id']}")
    return {"domesticated_dna": dna, "internal_overhangs": chosen}


# ---------------------------------------------------------------------------
# 2. sirna_dual_isoform_remy_v6 (Hardened dual-isoform siRNA design)
# ---------------------------------------------------------------------------
def _sirna_metrics(guide_rna: str, task: dict) -> tuple[bool, list[str], dict]:
    g = guide_rna.strip().upper()
    c = task["constraints"]
    fails = []
    metrics: dict = {}
    if re.fullmatch(r"[ACGU]{19}", g) is None:
        return False, ["guide_must_be_19nt_ACGU"], metrics
    sense_dna = _rc_dna(g.replace("U", "T"))
    in_a = sense_dna in task["isoform_a_dna"]
    in_b = sense_dna in task["isoform_b_dna"]
    metrics["in_isoform_a"] = in_a
    metrics["in_isoform_b"] = in_b
    if not (in_a and in_b):
        fails.append("does_not_target_both_isoforms")
    gc = 100.0 * (g.count("G") + g.count("C")) / 19.0
    metrics["gc_pct"] = round(gc, 2)
    if not (c["gc_min_pct"] <= gc <= c["gc_max_pct"]):
        fails.append(f"gc_pct={gc:.2f}")
    if g[0] not in ("A", "U"):
        fails.append("guide_5p_nt1_must_be_AU")
    gc_5p = sum(b in "GC" for b in g[:4])
    gc_3p = sum(b in "GC" for b in g[-4:])
    metrics["gc_5p4"] = gc_5p
    metrics["gc_3p4"] = gc_3p
    if gc_5p > c["max_5p4_gc"]:
        fails.append(f"5p4_gc={gc_5p}>{c['max_5p4_gc']}")
    if gc_3p < c["min_3p4_gc"]:
        fails.append(f"3p4_gc={gc_3p}<{c['min_3p4_gc']}")
    g_dna = g.replace("U", "T")
    tm_5p = float(MeltingTemp.Tm_NN(g_dna[:6], Na=c["sodium_mm"]))
    tm_3p = float(MeltingTemp.Tm_NN(g_dna[-6:], Na=c["sodium_mm"]))
    dtm = tm_3p - tm_5p
    metrics["tm_5p6"] = round(tm_5p, 2)
    metrics["tm_3p6"] = round(tm_3p, 2)
    metrics["delta_tm_3p_minus_5p"] = round(dtm, 2)
    if dtm < c["min_delta_tm_c"]:
        fails.append(f"delta_tm={dtm:.2f}<{c['min_delta_tm_c']}")
    seed_rc = _rc_dna(g[1:8].replace("U", "T"))
    ot_hits = sum(1 for utr in task["offtarget_utrs_dna"] if seed_rc in utr)
    metrics["offtarget_seed_hits"] = ot_hits
    if ot_hits > 0:
        fails.append(f"seed_offtarget_hits={ot_hits}")
    for motif in c["forbidden_motifs"]:
        if motif in g:
            fails.append(f"forbidden_motif_{motif}")
    # Internal 5-mer self-complement hairpin check
    has_hp = any(_rc_rna(g[i : i + 5]) in g[i + 8 :] for i in range(len(g) - 12))
    metrics["internal_hairpin_5mer"] = has_hp
    if has_hp:
        fails.append("internal_hairpin_5mer")
    return (not fails), fails, metrics


def build_sirna_dual_task(difficulty: int, seed: int) -> dict:
    rng = random.Random(seed)
    n_ot = {1: 6, 2: 8, 3: 10}[difficulty]
    min_dtm = {1: 4.5, 2: 6.5, 3: 8.5}[difficulty]
    constraints = {
        "gc_min_pct": 31.5,
        "gc_max_pct": 52.7,
        "max_5p4_gc": 1,
        "min_3p4_gc": 3,
        "sodium_mm": 50,
        "min_delta_tm_c": min_dtm,
        "forbidden_motifs": ["UGUGU", "GUCCUUCAA", "AAAA", "UUUU", "GGGG", "CCCC"],
    }
    for attempt in range(80):
        shared = "".join(rng.choices("ACGT", k=320))
        iso_a = "".join(rng.choices("ACGT", k=140)) + shared + "".join(rng.choices("ACGT", k=140))
        iso_b = "".join(rng.choices("ACGT", k=160)) + shared + "".join(rng.choices("ACGT", k=120))
        # Off-target 3'-UTRs include random sequences plus mutated homolog fragments of shared exon
        ots = []
        for k in range(n_ot):
            if k < 3:
                frag = list(shared[k * 80 : k * 80 + 140])
                for m in range(18):
                    idx = rng.randrange(len(frag))
                    frag[idx] = rng.choice("ACGT")
                ots.append("".join(rng.choices("ACGT", k=150)) + "".join(frag) + "".join(rng.choices("ACGT", k=150)))
            else:
                ots.append("".join(rng.choices("ACGT", k=440)))
        task = {
            "task_id": f"remy_sirna_dual_d{difficulty}_s{seed}",
            "env_name": SIRNA_DUAL_ENV,
            "difficulty": difficulty,
            "seed": seed,
            "isoform_a_dna": iso_a,
            "isoform_b_dna": iso_b,
            "offtarget_utrs_dna": ots,
            "constraints": constraints,
            "protocol": (
                "Design a 19-nt antisense siRNA guide strand (`guide_rna`, uppercase ACGU, 5'->3') that knocks down BOTH "
                "`isoform_a_dna` and `isoform_b_dna` while avoiding seed off-targets in `offtarget_utrs_dna`.\n"
                "Gates (all unrounded unless noted, inclusive):\n"
                "1. Exact reverse complement of `guide_rna` (with U->T) must occur as an exact substring in BOTH `isoform_a_dna` and `isoform_b_dna`.\n"
                "2. Global GC% of `guide_rna` in [gc_min_pct, gc_max_pct].\n"
                "3. Thermodynamic asymmetry: `guide_rna[0]` must be A or U; count(G,C in guide_rna[:4]) <= max_5p4_gc; "
                "count(G,C in guide_rna[-4:]) >= min_3p4_gc; and Tm_NN(dna_equiv[-6:], Na=sodium_mm) - Tm_NN(dna_equiv[:6], Na=sodium_mm) >= min_delta_tm_c "
                "(using Bio.SeqUtils.MeltingTemp.Tm_NN with U->T and Na=sodium_mm, all other defaults).\n"
                "4. Seed off-target gate: reverse complement of seed `guide_rna[1:8]` (7-mer, U->T) must occur 0 times across all `offtarget_utrs_dna`.\n"
                "5. Motif gate: none of `forbidden_motifs` may occur in `guide_rna`.\n"
                "6. Hairpin gate: no 5-mer `guide_rna[i:i+5]` may have its RNA reverse complement occur in `guide_rna[i+8:]`.\n"
                "Submit JSON: {\"guide_rna\": \"19-nt ACGU string\"}."
            ),
            "prompt": (
                "Design a thermodynamically asymmetric 19-nt siRNA guide targeting a conserved region shared by both mRNA isoforms "
                "while avoiding all 3'-UTR seed off-targets and immunostimulatory motifs. "
                "Read task_data.json via run_python, validate with evaluate_design (budget 4), and submit via submit_design."
            ),
        }
        valids = enumerate_valid_sirnas(task)
        if len(valids) >= 3:
            return task
    raise RuntimeError(f"Could not generate feasible dual-isoform siRNA task d={difficulty} s={seed}")


def enumerate_valid_sirnas(task: dict) -> list[str]:
    iso_a = task["isoform_a_dna"]
    iso_b = task["isoform_b_dna"]
    b_19 = {iso_b[i : i + 19] for i in range(len(iso_b) - 18)}
    out = []
    seen = set()
    for i in range(len(iso_a) - 18):
        seg = iso_a[i : i + 19]
        if seg not in b_19 or seg in seen:
            continue
        seen.add(seg)
        guide = _rc_dna(seg).replace("T", "U")
        ok, _, _ = _sirna_metrics(guide, task)
        if ok:
            out.append(guide)
    return out


def evaluate_sirna_dual(task: dict, design: dict) -> dict:
    if task.get("env_name") != SIRNA_DUAL_ENV:
        raise ValueError(f"Unsupported env_name {task.get('env_name')!r}")
    if not isinstance(design, dict):
        return {"all_pass": False, "failed_checks": ["design_must_be_object"], "metrics": {}}
    ok, fails, metrics = _sirna_metrics(str(design.get("guide_rna", "")), task)
    return {"all_pass": ok, "failed_checks": fails, "metrics": metrics}


def build_task(env_name: str, difficulty: int, seed: int) -> dict:
    if env_name == GOLDEN_GATE_ENV:
        return build_golden_gate_task(difficulty, seed)
    if env_name == SIRNA_DUAL_ENV:
        return build_sirna_dual_task(difficulty, seed)
    raise ValueError(f"Unsupported env_name {env_name!r}")


def evaluate_design(task: dict, design: dict) -> dict:
    env_name = task.get("env_name")
    if env_name == GOLDEN_GATE_ENV:
        return evaluate_golden_gate(task, design)
    if env_name == SIRNA_DUAL_ENV:
        return evaluate_sirna_dual(task, design)
    raise ValueError(f"Unsupported env_name {env_name!r}")


def solve_reference(task: dict) -> dict:
    env_name = task.get("env_name")
    if env_name == GOLDEN_GATE_ENV:
        return solve_golden_gate_reference(task)
    if env_name == SIRNA_DUAL_ENV:
        valids = enumerate_valid_sirnas(task)
        if not valids:
            raise ValueError("No valid dual-isoform siRNA found")
        return {"guide_rna": valids[0]}
    raise ValueError(f"Unsupported env_name {env_name!r}")


def selftest(n_seeds: int = 12, seed_offset: int = 26500) -> dict:
    report = {}
    for env_name in REMY_V6_ENVS:
        checked = 0
        min_designs = 999
        for diff in (1, 2, 3):
            for seed in range(seed_offset, seed_offset + n_seeds):
                t1 = build_task(env_name, diff, seed)
                assert t1 == build_task(env_name, diff, seed), f"Non-deterministic {env_name}"
                t1 = json.loads(json.dumps(t1))
                design = solve_reference(t1)
                ev = evaluate_design(t1, design)
                assert ev["all_pass"], f"Reference failed {env_name} d={diff} s={seed}: {ev}"
                # Boundary rejection checks
                assert not evaluate_design(t1, {})["all_pass"]
                if env_name == GOLDEN_GATE_ENV:
                    bad_site = dict(design)
                    bad_site["domesticated_dna"] = t1["parent_dna"]
                    assert not evaluate_design(t1, bad_site)["all_pass"]
                    bad_oh = dict(design)
                    bad_oh["internal_overhangs"] = ["AATT", design["internal_overhangs"][1], design["internal_overhangs"][2]]
                    assert not evaluate_design(t1, bad_oh)["all_pass"]
                else:
                    valids = enumerate_valid_sirnas(t1)
                    min_designs = min(min_designs, len(valids))
                    # Inject off-target seed hit -> must fail!
                    t_ot = json.loads(json.dumps(t1))
                    t_ot["offtarget_utrs_dna"].append("AAAA" + _rc_dna(design["guide_rna"][1:8].replace("U", "T")) + "TTTT")
                    assert not evaluate_design(t_ot, design)["all_pass"]
                checked += 1
        report[env_name] = {"ok": True, "checked": checked, "min_valid_designs": None if env_name == GOLDEN_GATE_ENV else min_designs}
    return report
