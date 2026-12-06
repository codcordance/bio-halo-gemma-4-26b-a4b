"""High-diversity BioLab v7 capsules fixing v5/v6/v2 limitations and adding new domains.

Six independent, stdlib-only, ablation-verified bioinformatics & clinical-pharmacology capsules:
  1. remy_v7_scrna_de_audit    - 10x scRNA-seq QC (UMI/MT/doublet) + pseudobulk exact permutation DE (diverse counts 3..14)
  2. remy_v7_flow_comp_v2      - Compensated flow cytometry with non-vacuous offsets, randomized spillover/sign/traps
  3. remy_v7_methyl_clock_v2   - Epigenetic age acceleration with true chronological age + batch signal & mixed scales
  4. remy_v7_spatial_niche_moran - Spatial transcriptomics FOV registration, QC, row-standardized k-radius Moran's I
  5. remy_v7_atac_motif_da     - ATAC-seq 0-based BED blacklist, TSS/dup QC, GC-bin normalization, motif DA
  6. remy_v7_pk_pd_nca_audit   - Clinical PK Non-Compartmental Analysis (unit harmonization, BLQ, lin-up/log-down AUC, CL/F)
"""

from __future__ import annotations

import argparse
import ast
import csv
import itertools
import json
import math
import random
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    if lam > 35.0:
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    limit = math.exp(-lam)
    k = 0
    prod = 1.0
    while prod > limit:
        k += 1
        prod *= rng.random()
    return k - 1


def _ols_solve(design: list[list[float]], response: list[float]) -> list[float]:
    p = len(design[0])
    aug = [
        [sum(x[i] * x[j] for x in design) for j in range(p)]
        + [sum(x[i] * y for x, y in zip(design, response, strict=True))]
        for i in range(p)
    ]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        fac = aug[col][col]
        if abs(fac) < 1e-12:
            raise ValueError("Rank-deficient OLS design")
        aug[col] = [v / fac for v in aug[col]]
        for r in range(p):
            if r != col:
                f = aug[r][col]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[col], strict=True)]
    return [row[-1] for row in aug]


def _bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        prev = min(prev, pvals[idx] * m / rank)
        adj[idx] = prev
    return adj


def _range_meta(question: str, answer: float, half_width: float) -> dict:
    if not math.isfinite(answer):
        raise ValueError("Reference answer must be finite")
    return {
        "question": question,
        "ideal": str((answer - half_width, answer + half_width)),
        "exact_value": round(answer, 8),
        "eval_mode": "range_verifier",
    }


# ---------------------------------------------------------------------------
# 1. remy_v7_scrna_de_audit (fixes hardcoded size=8 collapse in capsule_10x)
# ---------------------------------------------------------------------------
def gen_remy_v7_scrna_de_audit(seed: int, difficulty: int, out_dir: Path | str) -> dict:
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_genes = {1: 42, 2: 52, 3: 64}[difficulty]
    n_mt = rng.randint(5, 7)
    n_per_grp = {1: 5, 2: 6, 3: 6}[difficulty]
    cells_per_donor = {1: 28, 2: 34, 3: 40}[difficulty]
    mt_max = rng.choice([12.0, 15.0, 18.0])
    doublet_max = rng.choice([0.20, 0.25, 0.30])
    min_umi = rng.choice([70, 85, 100])
    clusters = ["Macrophage", "T_cell", "Fibroblast", "B_cell"]
    target_ct = rng.choice(clusters)
    n_de_planted = rng.randint(3, 14)

    gene_ids = [f"G{1000 + i}" for i in range(n_genes)]
    features = [
        {"gene_id": gene_ids[i], "gene_symbol": f"MT-ND{i+1}" if i < n_mt else f"GENE_{i-n_mt:03d}", "is_mt": int(i < n_mt)}
        for i in range(n_genes)
    ]
    de_idxs = set(rng.sample(range(n_mt, n_genes), n_de_planted))
    de_lfc = {gi: rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 2.8) for gi in de_idxs}
    # Plant doublet-only false DE genes so skipping doublet filter changes count!
    non_de_pool = [i for i in range(n_mt, n_genes) if i not in de_idxs]
    doublet_fake_de = set(rng.sample(non_de_pool, min(5, len(non_de_pool))))
    mt_fake_pool = [i for i in non_de_pool if i not in doublet_fake_de]
    mt_fake_de = set(rng.sample(mt_fake_pool, min(5, len(mt_fake_pool))))

    base_mu = [rng.uniform(3.0, 9.0) if i >= n_mt else rng.uniform(1.2, 2.5) for i in range(n_genes)]
    donors = [(f"D{i:02d}", "control" if i < n_per_grp else "disease") for i in range(2 * n_per_grp)]
    swapped_donors = set(rng.sample([d[0] for d in donors], 2))

    audit_rows, nominal_rows, count_cols = [], [], []
    cid = 0
    for donor_id, cond in donors:
        nom_cond = ("disease" if cond == "control" else "control") if donor_id in swapped_donors else cond
        for _ in range(cells_per_donor):
            cid += 1
            bc = f"CELL_{cid:05d}"
            ct = target_ct if rng.random() < 0.55 else rng.choice([c for c in clusters if c != target_ct])
            dead = rng.random() < 0.22
            doublet = (not dead) and (rng.random() < 0.20)
            low_umi = (not dead) and (not doublet) and (rng.random() < 0.12)
            dscore = rng.uniform(doublet_max + 0.08, 0.85) if doublet else rng.uniform(0.01, doublet_max - 0.04)
            mu = list(base_mu)
            if dead:
                for i in range(n_mt):
                    mu[i] *= 22.0
                for i in range(n_mt, n_genes):
                    mu[i] *= 0.4
                if ct == target_ct and cond == "disease":
                    for gi in mt_fake_de:
                        mu[gi] = 90.0
            elif low_umi:
                mu = [0.18 * v for v in mu]
            elif doublet:
                if ct == target_ct and cond == "disease":
                    for gi in doublet_fake_de:
                        mu[gi] *= 16.0
            if (not dead) and (not doublet) and (not low_umi) and ct == target_ct and cond == "disease":
                for gi, lfc in de_lfc.items():
                    mu[gi] *= 2.0 ** lfc
            cnts = [_poisson(rng, v) for v in mu]
            count_cols.append((bc, cnts))
            audit_rows.append({
                "barcode": bc,
                "donor_id": donor_id,
                "verified_cluster": ct,
                "verified_condition": cond,
                "doublet_score": f"{dscore:.4f}",
            })
            nominal_rows.append({"barcode": bc, "donor_id": donor_id, "nominal_condition": nom_cond, "cluster": ct})

    rng.shuffle(audit_rows)
    rng.shuffle(nominal_rows)
    rng.shuffle(features)
    rng.shuffle(count_cols)

    _write_rows(out_dir / "features.tsv", features)
    _write_rows(out_dir / "barcodes_audit.tsv", audit_rows)
    _write_rows(out_dir / "nominal_barcodes.tsv", nominal_rows)
    bcs = [b for b, _ in count_cols]
    count_rows = []
    for gi, gid in enumerate(gene_ids):
        row = {"gene_id": gid}
        for bc, vec in count_cols:
            row[bc] = vec[gi]
        count_rows.append(row)
    rng.shuffle(count_rows)
    _write_rows(out_dir / "counts.tsv", count_rows)

    (out_dir / "PROTOCOL.txt").write_text(
        f"barcodes_audit.tsv supersedes nominal_barcodes.tsv for cluster and condition labels.\n"
        f"Using features.tsv (is_mt=1), compute total_umi across ALL genes and pct_mt = 100 * sum(MT) / total_umi per cell.\n"
        f"Retain cells with total_umi >= {min_umi}, pct_mt < {mt_max}, doublet_score <= {doublet_max}, and verified_cluster == '{target_ct}'.\n"
        f"Drop all is_mt=1 genes AFTER cell QC before pseudobulk normalization.\n"
        f"Sum raw counts across retained cells per donor_id. Normalize each donor to log2(1e6 * count / donor_total_non_mt + 1).\n"
        f"For each non-MT gene, compute exact two-sided label-permutation p-value across ALL C(N, n_disease) donor-condition splits:\n"
        f"p = fraction of all splits with |mean(disease) - mean(control)| >= |observed_diff| - 1e-12 (include observed split).\n"
        f"Apply Benjamini-Hochberg across ALL non-MT genes. Count genes with BH_FDR < 0.05 AND |mean(disease) - mean(control)| >= 1.0.\n"
    )
    answer = solve_scrna_de_audit(out_dir)
    return {
        "question": (
            f"How many non-mitochondrial genes show significant differential expression in {target_ct} "
            "pseudobulk profiles after applying the full single-cell QC and permutation protocol? Submit the integer count."
        ),
        "ideal": str(answer),
        "exact_value": answer,
        "eval_mode": "str_verifier",
    }


def solve_scrna_de_audit(out_dir: Path | str, *, ignore_doublet: bool = False, ignore_mt: bool = False, use_nominal: bool = False) -> int:
    out_dir = Path(out_dir)
    proto = (out_dir / "PROTOCOL.txt").read_text()
    min_umi = int(proto.split("total_umi >= ")[1].split(",")[0])
    mt_max = float(proto.split("pct_mt < ")[1].split(",")[0])
    doublet_max = float(proto.split("doublet_score <= ")[1].split(",")[0])
    target_ct = proto.split("verified_cluster == '")[1].split("'")[0]

    mt_genes = {r["gene_id"] for r in _read_rows(out_dir / "features.tsv") if r["is_mt"] == "1"}
    audit = {r["barcode"]: r for r in _read_rows(out_dir / "barcodes_audit.tsv")}
    nom = {r["barcode"]: r for r in _read_rows(out_dir / "nominal_barcodes.tsv")}
    rows = _read_rows(out_dir / "counts.tsv")
    bcs = [k for k in rows[0] if k != "gene_id"]

    tot_umi = {bc: 0 for bc in bcs}
    mt_umi = {bc: 0 for bc in bcs}
    non_mt_rows = []
    for r in rows:
        gid = r["gene_id"]
        is_mt = gid in mt_genes
        for bc in bcs:
            c = int(r[bc])
            tot_umi[bc] += c
            if is_mt:
                mt_umi[bc] += c
        if not is_mt:
            non_mt_rows.append(r)

    keep_bcs = []
    donor_cond = {}
    for bc in bcs:
        a = audit[bc]
        if a["verified_cluster"] != target_ct:
            continue
        if tot_umi[bc] < min_umi:
            continue
        pct_mt = 100.0 * mt_umi[bc] / max(1, tot_umi[bc])
        if (not ignore_mt) and pct_mt >= mt_max:
            continue
        if (not ignore_doublet) and float(a["doublet_score"]) > doublet_max:
            continue
        keep_bcs.append(bc)
        donor_cond[a["donor_id"]] = nom[bc]["nominal_condition"] if use_nominal else a["verified_condition"]

    donors = sorted(donor_cond)
    donor_idx = {d: i for i, d in enumerate(donors)}
    bc_to_d = {bc: donor_idx[audit[bc]["donor_id"]] for bc in keep_bcs}

    pb = [[0] * len(donors) for _ in non_mt_rows]
    donor_tot = [0] * len(donors)
    for gi, r in enumerate(non_mt_rows):
        for bc in keep_bcs:
            c = int(r[bc])
            di = bc_to_d[bc]
            pb[gi][di] += c
            donor_tot[di] += c

    dis_idxs = tuple(i for i, d in enumerate(donors) if donor_cond[d] == "disease")
    n_dis = len(dis_idxs)
    n_tot = len(donors)
    n_ctrl = n_tot - n_dis
    splits = list(itertools.combinations(range(n_tot), n_dis))

    pvals, diffs = [], []
    for gi in range(len(non_mt_rows)):
        vals = [math.log2(1e6 * pb[gi][i] / max(1, donor_tot[i]) + 1.0) for i in range(n_tot)]
        s_all = sum(vals)
        s_dis = sum(vals[i] for i in dis_idxs)
        obs = s_dis / n_dis - (s_all - s_dis) / n_ctrl
        abs_obs = abs(obs)
        ext = 0
        for comb in splits:
            sd = sum(vals[i] for i in comb)
            dval = sd / n_dis - (s_all - sd) / n_ctrl
            if abs(dval) >= abs_obs - 1e-12:
                ext += 1
        pvals.append(ext / len(splits))
        diffs.append(obs)
    adj = _bh_adjust(pvals)
    return sum(1 for a, d in zip(adj, diffs, strict=True) if a < 0.05 and abs(d) >= 1.0)


# ---------------------------------------------------------------------------
# 2. remy_v7_flow_comp_v2 (fixes vacuous offsets & hardcoded regimes in v5)
# ---------------------------------------------------------------------------
def gen_remy_v7_flow_comp_v2(seed: int, difficulty: int, out_dir: Path | str) -> dict:
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_samples = {1: 12, 2: 18, 3: 24}[difficulty]
    effect_sign = rng.choice([-1.0, 1.0])
    gate_cd = rng.choice([1100.0, 1200.0, 1300.0])
    batches = {
        "A": {
            "a": round(rng.uniform(0.18, 0.30), 3),
            "b": round(rng.uniform(0.12, 0.24), 3),
            "cd4_offset": round(rng.uniform(280.0, 420.0), 1),
            "cd8_offset": round(rng.uniform(240.0, 380.0), 1),
        },
        "B": {
            "a": round(rng.uniform(0.28, 0.42), 3),
            "b": round(rng.uniform(0.18, 0.30), 3),
            "cd4_offset": round(rng.uniform(320.0, 480.0), 1),
            "cd8_offset": round(rng.uniform(260.0, 420.0), 1),
        },
    }
    excluded_idxs = set(rng.sample(range(n_samples), 2 if difficulty == 1 else 3))
    usable_pool = [i for i in range(n_samples) if i not in excluded_idxs]
    swapped_idxs = set(rng.sample(usable_pool, 2 if difficulty == 1 else 3))

    events, audit, nominal = [], [], []
    # Keep case/control balanced among usable samples
    groups = ["case" if i % 2 == 0 else "control" for i in range(n_samples)]
    rng.shuffle(groups)
    for idx in range(n_samples):
        sample = f"SMPL_{idx:03d}"
        acq = f"ACQ{rng.randrange(100000, 999999)}_{idx}"
        batch = rng.choice(["A", "B"])
        grp = groups[idx]
        usable = idx not in excluded_idxs
        audit.append({"acquisition_id": acq, "sample_id": sample, "verified_group": grp, "include": int(usable), "batch": batch})
        nom_grp = ("control" if grp == "case" else "case") if idx in swapped_idxs else grp
        nominal.append({"sample_id": sample, "nominal_group": nom_grp})
        p = batches[batch]
        n_ev = 220 + difficulty * 80 + idx * 5
        for eid in range(n_ev):
            # Continuous overlapping distributions crossing gate_cd so offsets strongly matter!
            if rng.random() < 0.55:
                cd4 = rng.uniform(gate_cd - 550.0, gate_cd + 320.0)
                cd8 = rng.uniform(gate_cd - 320.0, gate_cd + 2400.0)
            else:
                cd4 = rng.uniform(gate_cd - 150.0, gate_cd + 3500.0)
                cd8 = rng.uniform(50.0, gate_cd + 250.0)
            live = rng.uniform(20.0, 1750.0) if rng.random() < 0.80 else rng.uniform(2100.0, 4800.0)
            cd3 = rng.uniform(1350.0, 7500.0) if rng.random() < 0.78 else rng.uniform(50.0, 1050.0)
            ratio = rng.uniform(0.88, 1.26) if rng.random() < 0.84 else rng.uniform(1.36, 1.65)
            # Make near-boundary CD4/CD8 cells have distinct exhaustion probability so offset shift changes %!
            near_boundary = (cd4 < gate_cd) and (cd8 >= gate_cd) and (cd4 > gate_cd - 380.0 or cd8 < gate_cd + 380.0)
            base_p = 0.52 + (0.14 * effect_sign if grp == "case" else -0.14 * effect_sign)
            if near_boundary:
                base_p = max(0.08, min(0.92, base_p + (0.28 if grp == "case" else -0.28)))
            if not usable:
                base_p = 0.92 if grp == "control" else 0.08
            pd1 = rng.uniform(1350.0, 5800.0) if rng.random() < base_p else rng.uniform(20.0, 950.0)
            tim3 = rng.uniform(1350.0, 5800.0) if rng.random() < 0.72 else rng.uniform(20.0, 950.0)
            h = rng.uniform(40000.0, 90000.0)
            raw4 = cd4 + p["a"] * cd8 + p["cd4_offset"]
            raw8 = p["b"] * cd4 + cd8 + p["cd8_offset"]
            events.append({
                "acquisition_id": acq, "event_id": eid,
                "FSC_A": f"{ratio * h:.4f}", "FSC_H": f"{h:.4f}", "LiveDead": f"{live:.4f}",
                "CD3": f"{cd3:.4f}", "CD4_raw": f"{raw4:.4f}", "CD8_raw": f"{raw8:.4f}",
                "PD1": f"{pd1:.4f}", "TIM3": f"{tim3:.4f}",
            })
    rng.shuffle(events)
    rng.shuffle(audit)
    rng.shuffle(nominal)
    _write_rows(out_dir / "events.tsv", events)
    _write_rows(out_dir / "acquisition_audit.tsv", audit)
    _write_rows(out_dir / "nominal_samples.tsv", nominal)
    (out_dir / "instrument.json").write_text(json.dumps({"batches": batches, "cd_gate": gate_cd}, indent=2))
    (out_dir / "PROTOCOL.txt").write_text(
        "acquisition_audit.tsv supersedes nominal_samples.tsv for inclusion and verified_group.\n"
        "Join events.tsv to acquisition_audit.tsv by acquisition_id (row order is shuffled).\n"
        "For each batch in instrument.json, raw signals follow:\n"
        "  CD4_raw = true_CD4 + a * true_CD8 + cd4_offset\n"
        "  CD8_raw = b * true_CD4 + true_CD8 + cd8_offset\n"
        "Subtract batch offsets first, then invert [[1, a], [b, 1]] to recover true_CD4 and true_CD8.\n"
        f"Keep include=1 acquisitions. Gate singlets (0.85 <= FSC_A/FSC_H <= 1.30), live (LiveDead < 2000), CD3 >= 1200,\n"
        f"true_CD8 >= {gate_cd}, and true_CD4 < {gate_cd}.\n"
        "For each retained sample, exhausted_% = 100 * count(PD1 >= 1200 AND TIM3 >= 1200) / count(gated CD8 cells).\n"
        "Report unweighted mean(case) - mean(control) in percentage points to three decimal places.\n"
    )
    ans = solve_flow_comp_v2(out_dir)
    return _range_meta(
        "Quantify the case minus control difference in exhausted CD8 T-cell percentage in this audited flow cytometry study. "
        "Apply batch offset subtraction, spillover compensation, and acquisition QC per PROTOCOL.txt; report in percentage points to three decimals.",
        ans,
        0.015,
    )


def solve_flow_comp_v2(out_dir: Path | str, *, skip_offsets: bool = False, skip_spill: bool = False, use_nominal: bool = False, keep_excluded: bool = False) -> float:
    out_dir = Path(out_dir)
    inst = json.loads((out_dir / "instrument.json").read_text())
    gate = float(inst["cd_gate"])
    audit = {r["acquisition_id"]: r for r in _read_rows(out_dir / "acquisition_audit.tsv")}
    nom = {r["sample_id"]: r["nominal_group"] for r in _read_rows(out_dir / "nominal_samples.tsv")}
    counts = {k: [0, 0] for k, r in audit.items() if keep_excluded or r["include"] == "1"}
    for row in _read_rows(out_dir / "events.tsv"):
        k = row["acquisition_id"]
        if k not in counts:
            continue
        p = inst["batches"][audit[k]["batch"]]
        r4 = float(row["CD4_raw"]) - (0.0 if skip_offsets else p["cd4_offset"])
        r8 = float(row["CD8_raw"]) - (0.0 if skip_offsets else p["cd8_offset"])
        if skip_spill:
            t4, t8 = r4, r8
        else:
            det = 1.0 - p["a"] * p["b"]
            t4 = (r4 - p["a"] * r8) / det
            t8 = (r8 - p["b"] * r4) / det
        if (
            0.85 <= float(row["FSC_A"]) / float(row["FSC_H"]) <= 1.30
            and float(row["LiveDead"]) < 2000.0
            and float(row["CD3"]) >= 1200.0
            and t8 >= gate
            and t4 < gate
        ):
            counts[k][1] += 1
            counts[k][0] += int(float(row["PD1"]) >= 1200.0 and float(row["TIM3"]) >= 1200.0)
    groups = {"case": [], "control": []}
    for k, (num, den) in counts.items():
        if den == 0:
            raise ValueError(f"Zero gated cells for {k}")
        grp = nom[audit[k]["sample_id"]] if use_nominal else audit[k]["verified_group"]
        groups[grp].append(100.0 * num / den)
    return statistics.fmean(groups["case"]) - statistics.fmean(groups["control"])


# ---------------------------------------------------------------------------
# 3. remy_v7_methyl_clock_v2 (true age slope + true batch shift + randomized QC)
# ---------------------------------------------------------------------------
def gen_remy_v7_methyl_clock_v2(seed: int, difficulty: int, out_dir: Path | str) -> dict:
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_donors = {1: 28, 2: 38, 3: 48}[difficulty]
    n_probes = 32 + difficulty * 14
    accel_sign = rng.choice([-1.0, 1.0])
    batch_effect_sign = rng.choice([-1.0, 1.0])
    fail_idxs = set(rng.sample(range(n_donors), 3 if difficulty == 1 else 4))
    usable_d = [i for i in range(n_donors) if i not in fail_idxs]
    swap_idxs = set(rng.sample(usable_d, 3))

    donors, audit = [], []
    # Introduce real confounding between batch & case AND chronological age & case so OLS matters!
    for idx in range(n_donors):
        grp = "case" if idx % 2 == 0 else "control"
        batch = "B" if (rng.random() < (0.72 if grp == "case" else 0.28)) else "A"
        age = rng.uniform(35.0, 75.0) + (6.0 if grp == "case" else -4.0)
        age = max(22.0, min(84.0, age))
        fail = idx in fail_idxs
        donors.append({
            "array_id": f"ARR{idx:03d}",
            "donor_id": f"DN{n_donors - idx:03d}",
            "nominal_group": ("control" if grp == "case" else "case") if idx in swap_idxs else grp,
            "age": f"{age:.3f}",
            "batch": batch,
            "detection_fail_fraction": f"{rng.uniform(0.08, 0.19):.4f}" if fail else f"{rng.uniform(0.002, 0.035):.4f}",
        })
        audit.append({"array_id": f"ARR{idx:03d}", "verified_group": grp})

    bad_xr = set(rng.sample(range(n_probes), max(4, n_probes // 7)))
    rem = [i for i in range(n_probes) if i not in bad_xr]
    bad_snp = set(rng.sample(rem, max(3, n_probes // 10)))

    probes, meas = [], []
    for pidx in range(n_probes):
        pid = f"cg{100000 + pidx:06d}"
        scale = rng.choice(["beta", "M_log2", "M_ln"])
        w = rng.uniform(1.5, 4.5) * rng.choice([-1.0, 1.0])
        is_xr = pidx in bad_xr
        is_snp = pidx in bad_snp
        probes.append({"probe_id": pid, "scale": scale, "weight": f"{w:.5f}", "cross_reactive": int(is_xr), "snp_overlap": int(is_snp)})
        sign_w = 1.0 if w > 0 else -1.0
        row = {"probe_id": pid}
        for j, d in enumerate(donors):
            age_v = float(d["age"])
            is_b = 1.0 if d["batch"] == "B" else 0.0
            is_case = 1.0 if audit[j]["verified_group"] == "case" else 0.0
            # True biological age signal + true batch shift + true case acceleration!
            beta = (
                0.48
                + sign_w * 0.0055 * (age_v - 50.0)
                + sign_w * batch_effect_sign * 0.045 * is_b
                + sign_w * accel_sign * 0.032 * is_case
                + rng.gauss(0.0, 0.035)
            )
            if is_xr or is_snp:
                beta += sign_w * (0.18 if is_case else -0.12)
            if j in fail_idxs:
                beta = 0.85 if not is_case else 0.15
            beta = max(0.04, min(0.96, beta))
            if scale == "beta":
                raw = beta
            elif scale == "M_log2":
                raw = math.log2(beta / (1.0 - beta))
            else:
                raw = math.log(beta / (1.0 - beta))
            row[d["array_id"]] = f"{raw:.6f}"
        meas.append(row)

    intercept = round(rng.uniform(14.0, 24.0), 1)
    rng.shuffle(probes)
    rng.shuffle(meas)
    rng.shuffle(donors)
    rng.shuffle(audit)
    _write_rows(out_dir / "probe_manifest.tsv", probes)
    _write_rows(out_dir / "methylation.tsv", meas)
    _write_rows(out_dir / "arrays.tsv", donors)
    _write_rows(out_dir / "label_audit.tsv", audit)
    (out_dir / "PROTOCOL.txt").write_text(
        "Join all tables by array_id and probe_id (row order is shuffled). label_audit.tsv supersedes nominal_group.\n"
        "Exclude arrays with detection_fail_fraction > 0.05 and probes with cross_reactive=1 OR snp_overlap=1.\n"
        "Convert M_log2 via beta = 2^M / (1 + 2^M), M_ln via beta = exp(M) / (1 + exp(M)); keep beta rows unchanged.\n"
        f"Compute clock_age = {intercept} + sum(weight * beta) over retained clean probes only.\n"
        "Fit OLS clock_age ~ 1 + age + I(batch == 'B') across all retained arrays together.\n"
        "Epigenetic age acceleration = residual (clock_age - fitted). Report mean(verified case) - mean(verified control) in years to three decimals.\n"
    )
    ans = solve_methyl_clock_v2(out_dir)
    return _range_meta(
        "Estimate case-associated epigenetic age acceleration in this audited DNA methylation cohort. "
        "Follow PROTOCOL.txt for scale conversion, QC, and batch-adjusted OLS; report case minus control in years to three decimals.",
        ans,
        0.015,
    )


def solve_methyl_clock_v2(out_dir: Path | str, *, drop_batch: bool = False, drop_age: bool = False, skip_probe_qc: bool = False, skip_array_qc: bool = False, use_nominal: bool = False) -> float:
    out_dir = Path(out_dir)
    proto = (out_dir / "PROTOCOL.txt").read_text()
    intercept = float(proto.split("clock_age = ")[1].split(" +")[0])
    probes = {
        r["probe_id"]: r
        for r in _read_rows(out_dir / "probe_manifest.tsv")
        if skip_probe_qc or (r["cross_reactive"] == "0" and r["snp_overlap"] == "0")
    }
    donors = [r for r in _read_rows(out_dir / "arrays.tsv") if skip_array_qc or float(r["detection_fail_fraction"]) <= 0.05]
    labels = {r["array_id"]: r["verified_group"] for r in _read_rows(out_dir / "label_audit.tsv")}
    clock = {r["array_id"]: intercept for r in donors}
    for row in _read_rows(out_dir / "methylation.tsv"):
        pid = row["probe_id"]
        if pid not in probes:
            continue
        pr = probes[pid]
        w = float(pr["weight"])
        sc = pr["scale"]
        for aid in clock:
            val = float(row[aid])
            if sc == "M_log2":
                val = 1.0 / (1.0 + math.exp(-val * math.log(2.0)))
            elif sc == "M_ln":
                val = 1.0 / (1.0 + math.exp(-val))
            clock[aid] += w * val
    design = []
    for d in donors:
        row_x = [1.0]
        if not drop_age:
            row_x.append(float(d["age"]))
        if not drop_batch:
            row_x.append(1.0 if d["batch"] == "B" else 0.0)
        design.append(row_x)
    y = [clock[d["array_id"]] for d in donors]
    coef = _ols_solve(design, y)
    res = {"case": [], "control": []}
    for d, x, yv in zip(donors, design, y, strict=True):
        grp = d["nominal_group"] if use_nominal else labels[d["array_id"]]
        res[grp].append(yv - sum(a * b for a, b in zip(x, coef, strict=True)))
    return statistics.fmean(res["case"]) - statistics.fmean(res["control"])


# ---------------------------------------------------------------------------
# 4. remy_v7_spatial_niche_moran (Brand-new Spatial Transcriptomics domain)
# ---------------------------------------------------------------------------
def gen_remy_v7_spatial_niche_moran(seed: int, difficulty: int, out_dir: Path | str) -> dict:
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_fovs = {1: 4, 2: 5, 3: 6}[difficulty]
    grid_side = {1: 6, 2: 7, 3: 8}[difficulty]
    spacing = 35.0
    radius_um = rng.choice([42.0, 52.0, 62.0])
    min_umi = rng.choice([120, 150, 180])
    pattern = rng.choice(["clustered", "dispersed"])  # positive OR negative Moran's I!

    bad_fov_idx = rng.randrange(n_fovs)
    fov_rows = []
    # Lay FOVs in a 2-row mosaic so registration stitches adjacent FOVs into one tissue!
    tile_w = grid_side * spacing
    for fi in range(n_fovs):
        fid = f"FOV_{fi+1:02d}"
        dx = (fi % 3) * tile_w + rng.uniform(-10.0, 10.0)
        dy = (fi // 3) * tile_w + rng.uniform(-10.0, 10.0)
        sf = round(rng.uniform(0.65, 1.85), 4)
        fov_rows.append({
            "fov": fid,
            "dx_um": f"{dx:.3f}",
            "dy_um": f"{dy:.3f}",
            "qc_pass": int(fi != bad_fov_idx),
            "scale_factor": f"{sf:.4f}",
        })

    # Choose two niche centers in global tissue coordinates
    cx = tile_w * 1.15
    cy = tile_w * 0.65
    spots = []
    sid = 0
    for fi, fr in enumerate(fov_rows):
        dx, dy, sf = float(fr["dx_um"]), float(fr["dy_um"]), float(fr["scale_factor"])
        for gx in range(grid_side):
            for gy in range(grid_side):
                sid += 1
                lx = gx * spacing + rng.uniform(-4.0, 4.0)
                ly = gy * spacing + rng.uniform(-4.0, 4.0)
                gx_pos, gy_pos = lx + dx, ly + dy
                in_tissue = int(rng.random() < 0.88)
                umi = rng.randint(30, min_umi - 15) if rng.random() < 0.12 else rng.randint(min_umi + 20, 900)
                if pattern == "clustered":
                    dist_c = math.hypot(gx_pos - cx, gy_pos - cy)
                    true_log = 6.0 * math.exp(-(dist_c ** 2) / (2.0 * (tile_w * 0.45) ** 2)) + rng.gauss(2.0, 0.7)
                else:
                    # Checkerboard alternation -> negative spatial autocorrelation!
                    parity = 1.0 if (gx + gy) % 2 == 0 else -1.0
                    true_log = 4.2 + 2.4 * parity + rng.gauss(0.0, 0.65)
                if fi == bad_fov_idx:
                    true_log = rng.uniform(0.5, 9.5)
                expr_norm_target = max(0.1, true_log)
                expr_raw = max(0.0, (2.0 ** expr_norm_target - 1.0) / sf)
                spots.append({
                    "spot_id": f"SP_{sid:05d}",
                    "fov": fr["fov"],
                    "x_um": f"{lx:.3f}",
                    "y_um": f"{ly:.3f}",
                    "total_umi": umi,
                    "tissue_mask": in_tissue,
                    "expr_raw": f"{expr_raw:.4f}",
                })

    rng.shuffle(spots)
    rng.shuffle(fov_rows)
    _write_rows(out_dir / "spots.tsv", spots)
    _write_rows(out_dir / "fov_registration.tsv", fov_rows)
    (out_dir / "PROTOCOL.txt").write_text(
        "Join spots.tsv to fov_registration.tsv by fov (row order is shuffled).\n"
        f"Retain spots with qc_pass=1, tissue_mask=1, and total_umi >= {min_umi}.\n"
        "Compute global tissue coordinates: X = x_um + dx_um, Y = y_um + dy_um.\n"
        "Compute normalized expression: expr_norm = log2(1 + expr_raw * scale_factor).\n"
        f"Build an undirected spatial graph connecting distinct retained spots i != j with Euclidean distance <= {radius_um} um.\n"
        "Drop isolated spots with degree 0. Row-standardize weights: w_ij = 1 / deg(i) for connected neighbors, else 0.\n"
        "Compute global Moran's I over the N connected spots: I = (N / S0) * sum_{i,j} w_ij*(z_i)*(z_j) / sum_i (z_i^2),\n"
        "where z_i = expr_norm_i - mean(expr_norm) and S0 = sum_{i,j} w_ij (= N after row-standardization).\n"
        "Report global Moran's I to four decimal places.\n"
    )
    ans = solve_spatial_niche_moran(out_dir)
    return _range_meta(
        "Compute global spatial autocorrelation (Moran's I) of normalized marker expression across stitched tissue spots "
        "after FOV registration, QC filtering, and row-standardized neighborhood construction per PROTOCOL.txt. Report to four decimals.",
        ans,
        0.0006,
    )


def solve_spatial_niche_moran(out_dir: Path | str, *, skip_reg: bool = False, skip_scale: bool = False, skip_qc: bool = False, skip_row_std: bool = False) -> float:
    out_dir = Path(out_dir)
    proto = (out_dir / "PROTOCOL.txt").read_text()
    min_umi = int(proto.split("total_umi >= ")[1].split(".")[0])
    radius = float(proto.split("distance <= ")[1].split(" um")[0])
    fovs = {r["fov"]: r for r in _read_rows(out_dir / "fov_registration.tsv")}
    pts = []
    for r in _read_rows(out_dir / "spots.tsv"):
        f = fovs[r["fov"]]
        if not skip_qc:
            if f["qc_pass"] != "1" or r["tissue_mask"] != "1" or int(r["total_umi"]) < min_umi:
                continue
        x = float(r["x_um"]) + (0.0 if skip_reg else float(f["dx_um"]))
        y = float(r["y_um"]) + (0.0 if skip_reg else float(f["dy_um"]))
        sf = 1.0 if skip_scale else float(f["scale_factor"])
        val = math.log2(1.0 + float(r["expr_raw"]) * sf)
        pts.append((x, y, val))
    r2 = radius * radius
    adj = [[] for _ in pts]
    for i in range(len(pts)):
        xi, yi, _ = pts[i]
        for j in range(i + 1, len(pts)):
            dx = xi - pts[j][0]
            dy = yi - pts[j][1]
            if dx * dx + dy * dy <= r2:
                adj[i].append(j)
                adj[j].append(i)
    keep = [i for i, nbrs in enumerate(adj) if nbrs]
    idx_map = {old: new for new, old in enumerate(keep)}
    vals = [pts[i][2] for i in keep]
    n = len(vals)
    mean_v = sum(vals) / n
    z = [v - mean_v for v in vals]
    denom = sum(v * v for v in z)
    num = 0.0
    s0 = 0.0
    for old_i in keep:
        ni = idx_map[old_i]
        nbrs = adj[old_i]
        w = 1.0 if skip_row_std else (1.0 / len(nbrs))
        for old_j in nbrs:
            nj = idx_map[old_j]
            num += w * z[ni] * z[nj]
            s0 += w
    return (n / s0) * (num / denom)


# ---------------------------------------------------------------------------
# 5. remy_v7_atac_motif_da (Brand-new ATAC-seq 0-based BED + GC-bias domain)
# ---------------------------------------------------------------------------
def gen_remy_v7_atac_motif_da(seed: int, difficulty: int, out_dir: Path | str) -> dict:
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_peaks = {1: 80, 2: 110, 3: 140}[difficulty]
    n_samples = {1: 10, 2: 14, 3: 18}[difficulty]
    tss_min = rng.choice([5.5, 6.0, 6.5])
    dup_max = rng.choice([0.22, 0.25, 0.28])
    da_sign = rng.choice([-1.0, 1.0])
    chroms = ["chr1", "chr2", "chr3"]

    # Create blacklist regions; deliberately include exact-touching non-overlapping peaks!
    bl_rows = []
    for ch in chroms:
        for k in range(3):
            st = (k + 1) * 100000
            bl_rows.append({"chrom": ch, "start": st, "end": st + 4000})

    peaks = []
    for i in range(n_peaks):
        ch = chroms[i % len(chroms)]
        if i < 9:
            # True overlap with blacklist
            b = bl_rows[i]
            st = b["end"] - rng.randint(150, 900)
            en = st + 1000
            ch = b["chrom"]
        elif i < 18:
            # Exact boundary touch (p_end == b_start or p_start == b_end): NOT an overlap in 0-based half-open!
            b = bl_rows[i - 9]
            ch = b["chrom"]
            if i % 2 == 0:
                en = b["start"]
                st = en - 800
            else:
                st = b["end"]
                en = st + 800
        else:
            st = 20000 + i * 3500
            en = st + rng.randint(400, 900)
        gc = rng.uniform(0.24, 0.80)
        # Motif peaks skew slightly higher GC so GC-bias correction genuinely shifts the estimate!
        has_motif = int(rng.random() < (0.55 if gc >= 0.55 else 0.18))
        peaks.append({"chrom": ch, "start": st, "end": en, "peak_id": f"PK_{i:04d}", "gc_frac": f"{gc:.4f}", "has_motif": has_motif})

    bad_s = set(rng.sample(range(n_samples), 2 if difficulty == 1 else 3))
    samples = []
    for s in range(n_samples):
        cond = "case" if s % 2 == 0 else "control"
        is_bad = s in bad_s
        tss = rng.uniform(3.0, tss_min - 0.5) if (is_bad and s % 2 == 0) else rng.uniform(tss_min + 0.8, 12.0)
        dup = rng.uniform(dup_max + 0.06, 0.48) if (is_bad and s % 2 == 1) else rng.uniform(0.05, dup_max - 0.04)
        samples.append({
            "sample_id": f"ATAC_{s:02d}",
            "verified_condition": cond,
            "tss_enrichment": f"{tss:.3f}",
            "dup_rate": f"{dup:.4f}",
        })

    # Strong sample-specific GC bias correlated with condition so GC normalization matters!
    count_rows = []
    for pk in peaks:
        gc = float(pk["gc_frac"])
        motif = pk["has_motif"]
        row = {"peak_id": pk["peak_id"]}
        base_mu = rng.uniform(40.0, 160.0)
        for idx, sm in enumerate(samples):
            is_case = sm["verified_condition"] == "case"
            # Case samples have opposite GC bias slope to create a true GC confounder
            gc_slope = (2.6 if is_case else -1.8) * (gc - 0.50)
            da_lfc = (da_sign * rng.uniform(0.45, 0.95)) if (motif and is_case) else 0.0
            if idx in bad_s:
                da_lfc = -2.2 * da_sign if motif else 0.0
            # Blacklisted peaks have massive artificial spike in case
            if any(pk["chrom"] == b["chrom"] and pk["start"] < b["end"] and b["start"] < pk["end"] for b in bl_rows):
                da_lfc += 3.5 if is_case else 0.0
            mu = base_mu * (2.0 ** (gc_slope + da_lfc))
            row[sm["sample_id"]] = _poisson(rng, max(1.0, mu))
        count_rows.append(row)

    rng.shuffle(peaks)
    rng.shuffle(bl_rows)
    rng.shuffle(samples)
    rng.shuffle(count_rows)
    _write_rows(out_dir / "peaks.bed", peaks)
    _write_rows(out_dir / "blacklist.bed", bl_rows)
    _write_rows(out_dir / "sample_audit.tsv", samples)
    _write_rows(out_dir / "peak_counts.tsv", count_rows)
    (out_dir / "PROTOCOL.txt").write_text(
        "peaks.bed and blacklist.bed use 0-based half-open intervals [start, end).\n"
        "Exclude any peak overlapping ANY blacklist region on the same chrom (overlap iff peak_start < bl_end AND bl_start < peak_end;\n"
        "exact boundary touch peak_end == bl_start is NOT an overlap).\n"
        f"Exclude samples with tss_enrichment < {tss_min} OR dup_rate > {dup_max}.\n"
        "For each retained sample, normalize retained non-blacklisted peak counts to log2(1e6 * count / sample_total_retained + 1).\n"
        "Assign each retained peak to one of 5 GC bins: [0.0,0.35), [0.35,0.45), [0.45,0.55), [0.55,0.65), [0.65,1.01).\n"
        "GC-bias normalization: for each GC bin b and retained sample s, let m_{s,b} be the median log2(CPM+1) of peaks in bin b for sample s,\n"
        "and let M_b be the median of log2(CPM+1) pooled across all (peak, retained sample) entries in bin b. Set norm_{p,s} = raw_{p,s} - m_{s,b} + M_b.\n"
        "Among retained non-blacklisted peaks with has_motif=1, compute mean(case) - mean(control) of norm_{p,s} for each peak,\n"
        "and report the arithmetic mean of those per-peak differences across all retained motif peaks to four decimal places.\n"
    )
    ans = solve_atac_motif_da(out_dir)
    return _range_meta(
        "Quantify the mean GC-normalized differential chromatin accessibility (case minus control, in log2-CPM units) "
        "across retained motif-positive ATAC-seq peaks after 0-based blacklist filtering and sample QC per PROTOCOL.txt. Report to four decimals.",
        ans,
        0.0006,
    )


def _gc_bin(gc: float) -> int:
    if gc < 0.35:
        return 0
    if gc < 0.45:
        return 1
    if gc < 0.55:
        return 2
    if gc < 0.65:
        return 3
    return 4


def solve_atac_motif_da(out_dir: Path | str, *, closed_overlap: bool = False, skip_bl: bool = False, skip_qc: bool = False, skip_gc: bool = False) -> float:
    out_dir = Path(out_dir)
    proto = (out_dir / "PROTOCOL.txt").read_text()
    tss_min = float(proto.split("tss_enrichment < ")[1].split(" OR")[0])
    dup_max = float(proto.split("dup_rate > ")[1].split(".")[0] + "." + proto.split("dup_rate > ")[1].split(".")[1])
    bl = [(r["chrom"], int(r["start"]), int(r["end"])) for r in _read_rows(out_dir / "blacklist.bed")]
    keep_peaks = {}
    for r in _read_rows(out_dir / "peaks.bed"):
        ch, st, en = r["chrom"], int(r["start"]), int(r["end"])
        if not skip_bl:
            if closed_overlap:
                hit = any(ch == bc and st <= be and bs <= en for bc, bs, be in bl)
            else:
                hit = any(ch == bc and st < be and bs < en for bc, bs, be in bl)
            if hit:
                continue
        keep_peaks[r["peak_id"]] = (_gc_bin(float(r["gc_frac"])), r["has_motif"] == "1")
    keep_samples = {}
    for r in _read_rows(out_dir / "sample_audit.tsv"):
        if not skip_qc:
            if float(r["tss_enrichment"]) < tss_min or float(r["dup_rate"]) > dup_max:
                continue
        keep_samples[r["sample_id"]] = r["verified_condition"]

    raw_counts = {}
    s_tot = {s: 0 for s in keep_samples}
    for r in _read_rows(out_dir / "peak_counts.tsv"):
        pid = r["peak_id"]
        if pid not in keep_peaks:
            continue
        raw_counts[pid] = {}
        for s in keep_samples:
            c = int(r[s])
            raw_counts[pid][s] = c
            s_tot[s] += c

    log_mat = {pid: {s: math.log2(1e6 * raw_counts[pid][s] / s_tot[s] + 1.0) for s in keep_samples} for pid in keep_peaks}
    if not skip_gc:
        bin_peaks = defaultdict(list)
        for pid, (b, _) in keep_peaks.items():
            bin_peaks[b].append(pid)
        for b, pids in bin_peaks.items():
            pooled = [log_mat[pid][s] for pid in pids for s in keep_samples]
            m_glob = statistics.median(pooled)
            for s in keep_samples:
                m_sb = statistics.median(log_mat[pid][s] for pid in pids)
                for pid in pids:
                    log_mat[pid][s] = log_mat[pid][s] - m_sb + m_glob

    cases = [s for s, c in keep_samples.items() if c == "case"]
    ctrls = [s for s, c in keep_samples.items() if c == "control"]
    diffs = []
    for pid, (_, is_motif) in keep_peaks.items():
        if not is_motif:
            continue
        mc = sum(log_mat[pid][s] for s in cases) / len(cases)
        m0 = sum(log_mat[pid][s] for s in ctrls) / len(ctrls)
        diffs.append(mc - m0)
    return sum(diffs) / len(diffs)


# ---------------------------------------------------------------------------
# 6. remy_v7_pk_pd_nca_audit (Brand-new Clinical Pharmacology / NCA domain)
# ---------------------------------------------------------------------------
def gen_remy_v7_pk_pd_nca_audit(seed: int, difficulty: int, out_dir: Path | str) -> dict:
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_subj = {1: 12, 2: 18, 3: 24}[difficulty]
    times = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 36.0]
    dev_idxs = set(rng.sample(range(n_subj), 2 if difficulty == 1 else 3))
    lloq = rng.choice([2.0, 3.0, 5.0])

    subjects, pk_rows = [], []
    for idx in range(n_subj):
        sid = f"SUBJ_{idx+1:03d}"
        status = "EM" if idx % 2 == 0 else "PM"
        is_dev = idx in dev_idxs
        dose_mg = rng.choice([50.0, 100.0, 150.0])
        dose_in_ug = rng.random() < 0.4
        subjects.append({
            "subject_id": sid,
            "metabolizer_status": status,
            "dose_value": f"{dose_mg * 1000.0:.1f}" if dose_in_ug else f"{dose_mg:.1f}",
            "dose_unit": "ug" if dose_in_ug else "mg",
            "protocol_deviation": int(is_dev),
        })
        # One-compartment oral PK: C(t) = A * (exp(-ke*t) - exp(-ka*t))
        ka = rng.uniform(1.1, 1.8)
        ke = rng.uniform(0.14, 0.22) if status == "EM" else rng.uniform(0.06, 0.11)
        if is_dev:
            ke = 0.04 if status == "EM" else 0.30
        vd_l = rng.uniform(35.0, 65.0)
        # Scale so C is in ng/mL (dose_mg * 1e6 ng / (vd_l * 1000 mL) = dose_mg * 1000 / vd_l)
        scale = (dose_mg * 1000.0 / vd_l) * (ka / (ka - ke))
        conc_unit = rng.choice(["ng/mL", "ug/L", "ug/mL"])
        for t in times:
            if t == 0.0:
                c_ng_ml = 0.0
                blq = 1
            else:
                c_ng_ml = max(0.0, scale * (math.exp(-ke * t) - math.exp(-ka * t)) * rng.uniform(0.92, 1.08))
                blq = int(c_ng_ml < lloq)
            if blq:
                raw_c = lloq * 0.5 / (1000.0 if conc_unit == "ug/mL" else 1.0)
            else:
                raw_c = c_ng_ml / (1000.0 if conc_unit == "ug/mL" else 1.0)
            pk_rows.append({
                "subject_id": sid,
                "time_hr": f"{t:.1f}",
                "conc_raw": f"{raw_c:.5f}",
                "conc_unit": conc_unit,
                "blq_flag": blq,
            })

    rng.shuffle(subjects)
    rng.shuffle(pk_rows)
    _write_rows(out_dir / "subjects_audit.tsv", subjects)
    _write_rows(out_dir / "pk_samples.tsv", pk_rows)
    (out_dir / "PROTOCOL.txt").write_text(
        "Exclude subjects with protocol_deviation=1 in subjects_audit.tsv.\n"
        "Harmonize units: convert dose_value to mg (ug -> /1000, mg -> unchanged); convert conc_raw to ng/mL\n"
        "(ng/mL -> unchanged, ug/L -> unchanged, ug/mL -> *1000).\n"
        "For each retained subject, sort samples by time_hr ascending.\n"
        "Identify Tmax as the time_hr of maximum concentration among samples with blq_flag=0 (tie-break earliest time).\n"
        "BLQ handling: for blq_flag=1 samples with time_hr < Tmax, set concentration to 0.0; DROP all blq_flag=1 samples with time_hr > Tmax.\n"
        "Compute AUC_0_last over the remaining sorted timepoints using the linear-up / log-down trapezoidal rule:\n"
        "  - if C2 >= C1 OR C1 <= 0 OR C2 <= 0: area = 0.5 * (C1 + C2) * (t2 - t1)\n"
        "  - if C2 < C1 AND C1 > 0 AND C2 > 0: area = ((C1 - C2) / ln(C1 / C2)) * (t2 - t1)\n"
        "Estimate terminal elimination rate lambda_z = -slope from OLS regression of ln(C) ~ intercept + slope * time_hr\n"
        "using the last 3 retained non-zero post-Tmax (time_hr > Tmax) observations.\n"
        "Compute AUC_0_inf = AUC_0_last + C_last / lambda_z (hr*ng/mL), where C_last is the last retained concentration.\n"
        "Compute apparent clearance CL/F = (dose_mg * 1000.0) / AUC_0_inf (in L/hr).\n"
        "Report the ratio of geometric mean CL/F in EM divided by geometric mean CL/F in PM (EM/PM) to three decimal places.\n"
    )
    ans = solve_pk_pd_nca_audit(out_dir)
    return _range_meta(
        "Perform Non-Compartmental Analysis (NCA) on this clinical pharmacokinetic study to estimate the geometric mean "
        "apparent clearance (CL/F) ratio between extensive (EM) and poor (PM) metabolizers per PROTOCOL.txt. Report EM/PM to three decimals.",
        ans,
        0.003,
    )


def solve_pk_pd_nca_audit(out_dir: Path | str, *, all_linear: bool = False, skip_dose_unit: bool = False, skip_conc_unit: bool = False, skip_dev: bool = False) -> float:
    out_dir = Path(out_dir)
    subjs = {
        r["subject_id"]: r
        for r in _read_rows(out_dir / "subjects_audit.tsv")
        if skip_dev or r["protocol_deviation"] == "0"
    }
    by_s = defaultdict(list)
    for r in _read_rows(out_dir / "pk_samples.tsv"):
        if r["subject_id"] not in subjs:
            continue
        c = float(r["conc_raw"])
        if (not skip_conc_unit) and r["conc_unit"] == "ug/mL":
            c *= 1000.0
        by_s[r["subject_id"]].append((float(r["time_hr"]), c, r["blq_flag"] == "1"))

    cl_by_grp = {"EM": [], "PM": []}
    for sid, sinfo in subjs.items():
        pts = sorted(by_s[sid], key=lambda x: x[0])
        non_blq = [(t, c) for t, c, b in pts if not b]
        tmax = max(non_blq, key=lambda x: (x[1], -x[0]))[0]
        clean = []
        for t, c, b in pts:
            if b:
                if t < tmax:
                    clean.append((t, 0.0))
            else:
                clean.append((t, c))
        auc_last = 0.0
        for (t1, c1), (t2, c2) in itertools.pairwise(clean):
            dt = t2 - t1
            if (not all_linear) and c2 < c1 and c1 > 0.0 and c2 > 0.0:
                auc_last += ((c1 - c2) / math.log(c1 / c2)) * dt
            else:
                auc_last += 0.5 * (c1 + c2) * dt
        term = [(t, c) for t, c in clean if t > tmax and c > 0.0][-3:]
        if len(term) < 3:
            raise ValueError(f"Subject {sid} has <3 terminal points")
        xs = [[1.0, t] for t, _ in term]
        ys = [math.log(c) for _, c in term]
        _, slope = _ols_solve(xs, ys)
        lam_z = -slope
        if lam_z <= 0:
            raise ValueError(f"Non-positive lambda_z for {sid}")
        auc_inf = auc_last + clean[-1][1] / lam_z
        dose_mg = float(sinfo["dose_value"])
        if (not skip_dose_unit) and sinfo["dose_unit"] == "ug":
            dose_mg /= 1000.0
        cl_f = (dose_mg * 1000.0) / auc_inf
        cl_by_grp[sinfo["metabolizer_status"]].append(cl_f)
    gm_em = math.exp(sum(math.log(v) for v in cl_by_grp["EM"]) / len(cl_by_grp["EM"]))
    gm_pm = math.exp(sum(math.log(v) for v in cl_by_grp["PM"]) / len(cl_by_grp["PM"]))
    return gm_em / gm_pm


REMY_V7_GENERATORS = {
    "remy_v7_scrna_de_audit": gen_remy_v7_scrna_de_audit,
    "remy_v7_flow_comp_v2": gen_remy_v7_flow_comp_v2,
    "remy_v7_methyl_clock_v2": gen_remy_v7_methyl_clock_v2,
    "remy_v7_spatial_niche_moran": gen_remy_v7_spatial_niche_moran,
    "remy_v7_atac_motif_da": gen_remy_v7_atac_motif_da,
    "remy_v7_pk_pd_nca_audit": gen_remy_v7_pk_pd_nca_audit,
}


def selftest(n_seeds: int = 12, seed_offset: int = 22000) -> dict:
    """Verify determinism, independent solvers, answer diversity, and non-vacuous ablations."""
    solvers = {
        "remy_v7_scrna_de_audit": solve_scrna_de_audit,
        "remy_v7_flow_comp_v2": solve_flow_comp_v2,
        "remy_v7_methyl_clock_v2": solve_methyl_clock_v2,
        "remy_v7_spatial_niche_moran": solve_spatial_niche_moran,
        "remy_v7_atac_motif_da": solve_atac_motif_da,
        "remy_v7_pk_pd_nca_audit": solve_pk_pd_nca_audit,
    }
    report = {}
    with tempfile.TemporaryDirectory(prefix="remy_v7_selftest_") as root:
        for fam, gen in REMY_V7_GENERATORS.items():
            answers = []
            for diff in (1, 2, 3):
                for s in range(seed_offset, seed_offset + n_seeds):
                    d1 = Path(root) / f"{fam}_{diff}_{s}"
                    meta = gen(s, diff, d1)
                    if s == seed_offset:
                        d2 = Path(root) / f"{fam}_{diff}_{s}_rep"
                        meta2 = gen(s, diff, d2)
                        assert meta == meta2, f"{fam} non-deterministic"
                        assert {p.name: p.read_bytes() for p in d1.iterdir()} == {
                            p.name: p.read_bytes() for p in d2.iterdir()
                        }, f"{fam} file bytes non-deterministic"
                    val = solvers[fam](d1)
                    if meta["eval_mode"] == "range_verifier":
                        assert math.isclose(val, meta["exact_value"], rel_tol=0, abs_tol=1e-7)
                        lo, hi = ast.literal_eval(meta["ideal"])
                        ndec = 4 if hi - lo < 0.002 else 3
                        assert lo <= round(val, ndec) <= hi
                    else:
                        assert val == meta["exact_value"]
                    answers.append(val)
            report[fam] = {
                "ok": True,
                "n_checked": len(answers),
                "unique_answers": len(set(answers)),
                "min": min(answers),
                "max": max(answers),
            }

        # Non-vacuous ablation checks across 6 seeds per family!
        ablation_summary = {}
        for fam in REMY_V7_GENERATORS:
            ablation_summary[fam] = {}
        for s in range(seed_offset, seed_offset + 6):
            # 1. scRNA ablations
            p = Path(root) / f"remy_v7_scrna_de_audit_2_{s}"
            base = solve_scrna_de_audit(p)
            for name, kw in [("ignore_doublet", {"ignore_doublet": True}), ("ignore_mt", {"ignore_mt": True}), ("use_nominal", {"use_nominal": True})]:
                ablation_summary["remy_v7_scrna_de_audit"][name] = ablation_summary["remy_v7_scrna_de_audit"].get(name, 0) + int(solve_scrna_de_audit(p, **kw) != base)
            # 2. Flow ablations (verify offsets are NON-VACUOUS!)
            p = Path(root) / f"remy_v7_flow_comp_v2_2_{s}"
            base = solve_flow_comp_v2(p)
            for name, kw in [("skip_offsets", {"skip_offsets": True}), ("skip_spill", {"skip_spill": True}), ("use_nominal", {"use_nominal": True}), ("keep_excluded", {"keep_excluded": True})]:
                try:
                    changed = abs(solve_flow_comp_v2(p, **kw) - base) > 0.015
                except ValueError:
                    changed = True
                ablation_summary["remy_v7_flow_comp_v2"][name] = ablation_summary["remy_v7_flow_comp_v2"].get(name, 0) + int(changed)
            # 3. Methyl ablations (verify age AND batch matter!)
            p = Path(root) / f"remy_v7_methyl_clock_v2_2_{s}"
            base = solve_methyl_clock_v2(p)
            for name, kw in [("drop_batch", {"drop_batch": True}), ("drop_age", {"drop_age": True}), ("skip_probe_qc", {"skip_probe_qc": True}), ("skip_array_qc", {"skip_array_qc": True}), ("use_nominal", {"use_nominal": True})]:
                ablation_summary["remy_v7_methyl_clock_v2"][name] = ablation_summary["remy_v7_methyl_clock_v2"].get(name, 0) + int(abs(solve_methyl_clock_v2(p, **kw) - base) > 0.015)
            # 4. Spatial ablations
            p = Path(root) / f"remy_v7_spatial_niche_moran_2_{s}"
            base = solve_spatial_niche_moran(p)
            for name, kw in [("skip_reg", {"skip_reg": True}), ("skip_scale", {"skip_scale": True}), ("skip_qc", {"skip_qc": True}), ("skip_row_std", {"skip_row_std": True})]:
                ablation_summary["remy_v7_spatial_niche_moran"][name] = ablation_summary["remy_v7_spatial_niche_moran"].get(name, 0) + int(abs(solve_spatial_niche_moran(p, **kw) - base) > 0.0006)
            # 5. ATAC ablations
            p = Path(root) / f"remy_v7_atac_motif_da_2_{s}"
            base = solve_atac_motif_da(p)
            for name, kw in [("closed_overlap", {"closed_overlap": True}), ("skip_bl", {"skip_bl": True}), ("skip_qc", {"skip_qc": True}), ("skip_gc", {"skip_gc": True})]:
                ablation_summary["remy_v7_atac_motif_da"][name] = ablation_summary["remy_v7_atac_motif_da"].get(name, 0) + int(abs(solve_atac_motif_da(p, **kw) - base) > 0.0006)
            # 6. PK/NCA ablations
            p = Path(root) / f"remy_v7_pk_pd_nca_audit_2_{s}"
            base = solve_pk_pd_nca_audit(p)
            for name, kw in [("all_linear", {"all_linear": True}), ("skip_dose_unit", {"skip_dose_unit": True}), ("skip_conc_unit", {"skip_conc_unit": True}), ("skip_dev", {"skip_dev": True})]:
                ablation_summary["remy_v7_pk_pd_nca_audit"][name] = ablation_summary["remy_v7_pk_pd_nca_audit"].get(name, 0) + int(abs(solve_pk_pd_nca_audit(p, **kw) - base) > 0.003)

        for fam, ab in ablation_summary.items():
            report[fam]["ablations_changed_of_6"] = ab
            for k, cnt in ab.items():
                assert cnt >= 4, f"Vacuous ablation in {fam}.{k}: only {cnt}/6 changed!"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest",), default="selftest")
    parser.add_argument("--n-seeds", type=int, default=12)
    args = parser.parse_args()
    json.dump(selftest(n_seeds=args.n_seeds), sys.stdout, indent=2)
    sys.stdout.write("\n")
