"""Synthetic flow-cytometry and methylation capsules with acquisition audits."""

import argparse
import csv
import json
import math
import random
import statistics
import sys
import tempfile
from pathlib import Path


def _write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _metadata(question, answer):
    if not math.isfinite(answer):
        raise ValueError("Reference answer must be finite")
    return {
        "question": question,
        "ideal": str((answer - 0.015, answer + 0.015)),
        "exact_value": answer,
        "eval_mode": "range_verifier",
    }


def gen_remy_v5_flow_audit(seed, difficulty, out_dir):
    """Build a compensated flow assay with acquisition and sample-label audits."""
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_samples = {1: 10, 2: 16, 3: 22}[difficulty]
    events, audit, nominal, fractions = [], [], [], {"case": [], "control": []}
    spill = {"A": [0.23, 0.14], "B": [0.34, 0.21]}
    for index in range(n_samples):
        sample = f"S{index:03d}"
        acquisition = f"ACQ{rng.randrange(100000, 999999)}_{index}"
        batch = "AB"[index % 2]
        group = "case" if (index // 2) % 2 else "control"
        usable = index not in (1, n_samples - 2)
        audit.append({"acquisition_id": acquisition, "sample_id": sample,
                      "verified_group": group, "include": int(usable), "batch": batch})
        nominal_group = group
        if index in (0, 2):
            nominal_group = "control" if group == "case" else "case"
        nominal.append({"sample_id": sample, "nominal_group": nominal_group})
        numerator = denominator = 0
        for event_id in range(160 + difficulty * 80 + index * 7):
            cd4 = rng.uniform(20, 950) if rng.random() < 0.65 else rng.uniform(1350, 6800)
            cd8 = rng.uniform(1400, 7500) if rng.random() < 0.60 else rng.uniform(10, 900)
            live = rng.uniform(20, 1700) if rng.random() < 0.82 else rng.uniform(2300, 5000)
            cd3 = rng.uniform(1450, 8200) if rng.random() < 0.78 else rng.uniform(10, 950)
            ratio = rng.uniform(0.90, 1.24) if rng.random() < 0.85 else rng.uniform(1.38, 1.65)
            pd1 = rng.uniform(1350, 6000) if rng.random() < (0.63 if group == "case" else 0.36) else rng.uniform(10, 950)
            tim3 = rng.uniform(1350, 6000) if rng.random() < 0.66 else rng.uniform(10, 950)
            h = rng.uniform(40000, 90000)
            a, b = spill[batch]
            events.append({"acquisition_id": acquisition, "event_id": event_id,
                           "FSC_A": ratio * h, "FSC_H": h, "LiveDead": live,
                           "CD3": cd3, "CD4_raw": cd4 + a * cd8 + 120,
                           "CD8_raw": b * cd4 + cd8 + 80, "PD1": pd1, "TIM3": tim3})
            if usable and 0.85 <= ratio <= 1.30 and live < 2000 and cd3 >= 1200 and cd8 >= 1200 and cd4 < 1200:
                denominator += 1
                numerator += int(pd1 >= 1200 and tim3 >= 1200)
        if usable:
            if denominator == 0:
                raise ValueError("A usable sample has no gated cells")
            fractions[group].append(100 * numerator / denominator)
    rng.shuffle(events)
    rng.shuffle(audit)
    _write_rows(out_dir / "events.tsv", events)
    _write_rows(out_dir / "acquisition_audit.tsv", audit)
    _write_rows(out_dir / "nominal_samples.tsv", nominal)
    (out_dir / "instrument.json").write_text(json.dumps({"spillover": spill, "offsets": [120, 80]}))
    (out_dir / "PROTOCOL.txt").write_text(
        "Acquisition audit is authoritative for inclusion and verified groups. Nominal labels are superseded.\n"
        "Join events by acquisition_id, never by row position. Each acquisition is one sample.\n"
        "Raw CD4/CD8 equal [[1,a],[b,1]] times true CD4/CD8 plus the offsets in instrument.json;\n"
        "a,b depend on batch. Subtract offsets and invert the matrix before gating.\n"
        "Retain include=1 acquisitions. Sequential gates are 0.85<=FSC_A/FSC_H<=1.30, LiveDead<2000,\n"
        "CD3>=1200, compensated CD8>=1200 and compensated CD4<1200.\n"
        "For each included sample, percentage exhausted=100*count(PD1>=1200 AND TIM3>=1200)/count(gated cells).\n"
        "Report unweighted mean sample percentage in case minus control, in percentage points.\n"
    )
    answer = statistics.fmean(fractions["case"]) - statistics.fmean(fractions["control"])
    return _metadata(
        "Estimate the case-associated difference in exhausted CD8-cell fraction in this audited flow study. "
        "Use the acquisition records and instrument notes, and report case minus control in percentage points to three decimals.",
        answer,
    )


def solve_flow_audit(out_dir):
    """Solve the flow capsule using only its serialized public workspace."""
    out_dir = Path(out_dir)
    instrument = json.loads((out_dir / "instrument.json").read_text())
    audit = {row["acquisition_id"]: row for row in _read_rows(out_dir / "acquisition_audit.tsv")}
    counts = {key: [0, 0] for key, row in audit.items() if row["include"] == "1"}
    for row in _read_rows(out_dir / "events.tsv"):
        key = row["acquisition_id"]
        if key not in counts:
            continue
        a, b = instrument["spillover"][audit[key]["batch"]]
        raw4 = float(row["CD4_raw"]) - instrument["offsets"][0]
        raw8 = float(row["CD8_raw"]) - instrument["offsets"][1]
        true4 = (raw4 - a * raw8) / (1 - a * b)
        true8 = (raw8 - b * raw4) / (1 - a * b)
        keep = (0.85 <= float(row["FSC_A"]) / float(row["FSC_H"]) <= 1.30
                and float(row["LiveDead"]) < 2000 and float(row["CD3"]) >= 1200
                and true8 >= 1200 and true4 < 1200)
        if keep:
            counts[key][1] += 1
            counts[key][0] += int(float(row["PD1"]) >= 1200 and float(row["TIM3"]) >= 1200)
    groups = {"case": [], "control": []}
    for key, (numerator, denominator) in counts.items():
        if not denominator:
            raise ValueError("A usable sample has no gated cells")
        groups[audit[key]["verified_group"]].append(100 * numerator / denominator)
    return sum(groups["case"]) / len(groups["case"]) - sum(groups["control"]) / len(groups["control"])


def gen_remy_v5_methyl_audit(seed, difficulty, out_dir):
    """Build a methylation-clock analysis with scale and donor-QC audits."""
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_donors = {1: 24, 2: 36, 3: 48}[difficulty]
    n_probes = 30 + difficulty * 15
    probes, measurements, donors, corrected = [], [], [], []
    clean_values = [[] for _ in range(n_donors)]
    for index in range(n_donors):
        group = "case" if index % 4 >= 2 else "control"
        donors.append({"array_id": f"ARR{index:03d}", "donor_id": f"D{n_donors-index:03d}",
                       "group": group, "age": rng.uniform(25, 75),
                       "batch": "AB"[index % 2], "detection_fail_fraction": 0.12 if index % 11 == 0 else 0.01})
        corrected.append({"array_id": f"ARR{index:03d}", "verified_group": "control" if index in (2, 6) else group})
    for index in range(n_probes):
        probe = f"cg{index:06d}"
        scale = ("beta", "M_log2", "M_ln")[index % 3]
        weight = rng.uniform(-5, 8)
        clean = index % 7 != 0 and index % 13 != 0
        probes.append({"probe_id": probe, "scale": scale, "weight": weight,
                       "cross_reactive": int(index % 7 == 0), "snp_overlap": int(index % 13 == 0)})
        row = {"probe_id": probe}
        for j, donor in enumerate(donors):
            beta = max(0.05, min(0.95, rng.uniform(0.20, 0.75) + 0.06 * (corrected[j]["verified_group"] == "case")))
            raw = beta if scale == "beta" else math.log(beta / (1 - beta), 2 if scale == "M_log2" else math.e)
            row[donor["array_id"]] = raw
            if clean:
                clean_values[j].append(weight * beta)
        measurements.append(row)
    included = [j for j, row in enumerate(donors) if row["detection_fail_fraction"] <= 0.05]
    predicted = {j: 18.5 + sum(clean_values[j]) for j in included}
    age_means = {batch: statistics.fmean(donors[j]["age"] for j in included if donors[j]["batch"] == batch) for batch in "AB"}
    pred_means = {batch: statistics.fmean(predicted[j] for j in included if donors[j]["batch"] == batch) for batch in "AB"}
    x = {j: donors[j]["age"] - age_means[donors[j]["batch"]] for j in included}
    y = {j: predicted[j] - pred_means[donors[j]["batch"]] for j in included}
    slope = sum(x[j] * y[j] for j in included) / sum(x[j] ** 2 for j in included)
    residuals = {group: [y[j] - slope * x[j] for j in included if corrected[j]["verified_group"] == group] for group in ("case", "control")}
    answer = statistics.fmean(residuals["case"]) - statistics.fmean(residuals["control"])
    rng.shuffle(probes)
    rng.shuffle(measurements)
    rng.shuffle(donors)
    rng.shuffle(corrected)
    _write_rows(out_dir / "probe_manifest.tsv", probes)
    _write_rows(out_dir / "methylation.tsv", measurements)
    _write_rows(out_dir / "arrays.tsv", donors)
    _write_rows(out_dir / "label_audit.tsv", corrected)
    (out_dir / "PROTOCOL.txt").write_text(
        "Join all tables by identifiers. label_audit.tsv supersedes array group labels.\n"
        "Exclude arrays with detection_fail_fraction>0.05 and probes with cross_reactive=1 OR snp_overlap=1.\n"
        "Convert M_log2 using beta=2^M/(1+2^M), M_ln using beta=exp(M)/(1+exp(M)); beta rows are unchanged.\n"
        "Clock age=18.5+sum(clean probe weight*beta). Missing excluded probes contribute zero; do not rescale weights.\n"
        "Fit OLS clock age ~ intercept + chronological age + batch indicator over all included arrays together.\n"
        "Age acceleration is the residual. Report mean residual in verified case minus verified control, in years.\n"
    )
    return _metadata(
        "Estimate case-associated epigenetic age acceleration in the audited methylation cohort. "
        "Apply the workspace assay and analysis notes and report the case minus control difference in years to three decimals.",
        answer,
    )


def solve_methyl_audit(out_dir):
    """Solve the serialized methylation capsule using a three-column OLS fit."""
    out_dir = Path(out_dir)
    probes = {row["probe_id"]: row for row in _read_rows(out_dir / "probe_manifest.tsv")
              if row["cross_reactive"] == "0" and row["snp_overlap"] == "0"}
    donors = [row for row in _read_rows(out_dir / "arrays.tsv") if float(row["detection_fail_fraction"]) <= 0.05]
    labels = {row["array_id"]: row["verified_group"] for row in _read_rows(out_dir / "label_audit.tsv")}
    ages = {row["array_id"]: 18.5 for row in donors}
    for row in _read_rows(out_dir / "methylation.tsv"):
        if row["probe_id"] not in probes:
            continue
        probe = probes[row["probe_id"]]
        for donor in ages:
            value = float(row[donor])
            if probe["scale"] != "beta":
                value = 1 / (1 + math.exp(-value * (math.log(2) if probe["scale"] == "M_log2" else 1)))
            ages[donor] += float(probe["weight"]) * value
    design = [[1.0, float(row["age"]), float(row["batch"] == "B")] for row in donors]
    response = [ages[row["array_id"]] for row in donors]
    augmented = [[sum(x[i] * x[j] for x in design) for j in range(3)]
                 + [sum(x[i] * value for x, value in zip(design, response, strict=True))] for i in range(3)]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(augmented[row][column]))
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        factor = augmented[column][column]
        if abs(factor) < 1e-10:
            raise ValueError("Clock model design is rank deficient")
        augmented[column] = [v / factor for v in augmented[column]]
        for row in range(3):
            if row != column:
                factor = augmented[row][column]
                augmented[row] = [a - factor * b for a, b in zip(augmented[row], augmented[column], strict=True)]
    coefficients = [row[-1] for row in augmented]
    residuals = {"case": [], "control": []}
    for donor, x, value in zip(donors, design, response, strict=True):
        residuals[labels[donor["array_id"]]].append(value - sum(a * b for a, b in zip(x, coefficients, strict=True)))
    return statistics.fmean(residuals["case"]) - statistics.fmean(residuals["control"])


REMY_V5_GENERATORS = {
    "remy_v5_flow_audit": gen_remy_v5_flow_audit,
    "remy_v5_methyl_audit": gen_remy_v5_methyl_audit,
}


def selftest():
    """Compare latent reference answers with public-file solvers for nine cases per family."""
    solvers = {"remy_v5_flow_audit": solve_flow_audit, "remy_v5_methyl_audit": solve_methyl_audit}
    report = {}
    with tempfile.TemporaryDirectory(prefix="remy_v5_selftest_") as root:
        for family, generator in REMY_V5_GENERATORS.items():
            checked = 0
            for difficulty in (1, 2, 3):
                for seed in (25001, 25002, 25003):
                    path = Path(root) / f"{family}_{difficulty}_{seed}"
                    meta = generator(seed, difficulty, path)
                    actual = solvers[family](path)
                    if not math.isclose(actual, meta["exact_value"], rel_tol=0, abs_tol=1e-7):
                        raise AssertionError(f"{family} d={difficulty} seed={seed}: solver mismatch")
                    checked += 1
            report[family] = {"ok": True, "n_checked": checked}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["selftest"], required=True)
    parser.parse_args()
    json.dump(selftest(), sys.stdout, indent=2)
    sys.stdout.write("\n")
