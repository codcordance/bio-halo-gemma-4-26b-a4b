"""Synthetic paired-splicing and comparative Hi-C analysis capsules."""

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


def _write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def gen_remy_v6_paired_splicing(seed, difficulty, out_dir):
    """Build paired splicing data with library-label and export-column audits."""
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_pairs = {1: 8, 2: 10, 3: 12}[difficulty]
    n_events = 20 + 10 * difficulty
    libraries, nominal = [], []
    library_ids = iter(rng.sample(range(10000, 100000), 4 * n_pairs))
    for donor in range(n_pairs):
        for condition in ("control", "case"):
            for replicate in (1, 2):
                library = f"LIB{next(library_ids)}"
                libraries.append(
                    {
                        "library_id": library,
                        "donor_id": f"D{donor:02d}",
                        "verified_condition": condition,
                        "export_order": rng.choice(("IS", "SI")),
                        "rin": 6.0 if donor == 1 and replicate == 2 else 8.5,
                    }
                )
                nominal.append(
                    {
                        "library_id": library,
                        "nominal_condition": ("case" if condition == "control" else "control")
                        if donor == 2
                        else condition,
                    }
                )
    annotations, counts, tested = [], [], []
    for event_index in range(n_events):
        event = f"SE_{event_index:04d}"
        inc_len, skip_len = rng.randint(200, 400), rng.randint(70, 130)
        usable = event_index % 11 != 0
        annotations.append(
            {
                "event_id": event,
                "inclusion_length": inc_len,
                "skipping_length": skip_len,
                "unique_mapping": int(usable),
            }
        )
        base = rng.uniform(0.25, 0.60)
        shift = rng.choice((-1, 1)) * rng.uniform(0.10, 0.32) if rng.random() < 0.35 else rng.uniform(-0.09, 0.09)
        pooled = defaultdict(lambda: [0, 0])
        donor_effect = {f"D{i:02d}": rng.gauss(0, 0.035) for i in range(n_pairs)}
        for library in libraries:
            donor, condition = library["donor_id"], library["verified_condition"]
            psi = max(
                0.03,
                min(0.97, base + donor_effect[donor] + (shift if condition == "case" else 0) + rng.gauss(0, 0.025)),
            )
            if library["rin"] < 7:
                psi = 1 - psi
            depth = rng.randint(120, 280)
            if event_index % 7 == 0 and donor in ("D00", "D03", "D05"):
                depth = rng.randint(2, 6)
            probability = psi * inc_len / (psi * inc_len + (1 - psi) * skip_len)
            inclusion = max(
                0,
                min(depth, round(rng.gauss(depth * probability, math.sqrt(depth * probability * (1 - probability))))),
            )
            skipping = depth - inclusion
            first, second = (inclusion, skipping) if library["export_order"] == "IS" else (skipping, inclusion)
            counts.append(
                {"event_id": event, "library_id": library["library_id"], "junction_1": first, "junction_2": second}
            )
            if library["rin"] >= 7:
                pooled[donor, condition][0] += inclusion
                pooled[donor, condition][1] += skipping
        differences = []
        for donor in donor_effect:
            values = []
            for condition in ("control", "case"):
                inc, skip = pooled[donor, condition]
                if inc + skip < 40:
                    break
                values.append((inc / inc_len) / (inc / inc_len + skip / skip_len))
            if len(values) == 2:
                differences.append(values[1] - values[0])
        if usable and len(differences) >= 6:
            observed = abs(sum(differences))
            extreme = sum(
                abs(sum(sign * value for sign, value in zip(signs, differences, strict=True))) >= observed - 1e-12
                for signs in itertools.product((-1, 1), repeat=len(differences))
            )
            tested.append((extreme / (2 ** len(differences)), statistics.fmean(differences)))
    order = sorted(range(len(tested)), key=lambda index: tested[index][0])
    adjusted, previous = {}, 1.0
    for rank in range(len(order), 0, -1):
        index = order[rank - 1]
        previous = min(previous, tested[index][0] * len(order) / rank)
        adjusted[index] = previous
    answer = sum(adjusted[index] < 0.05 and abs(effect) >= 0.15 for index, (_, effect) in enumerate(tested))
    rng.shuffle(libraries)
    rng.shuffle(annotations)
    rng.shuffle(counts)
    _write_rows(out_dir / "library_audit.tsv", libraries)
    _write_rows(out_dir / "nominal_samples.tsv", nominal)
    _write_rows(out_dir / "event_annotation.tsv", annotations)
    _write_rows(out_dir / "junction_counts.tsv", counts)
    (out_dir / "PROTOCOL.txt").write_text(
        "Library audit supersedes nominal labels and identifies paired donors and column orientation.\n"
        "Exclude libraries with RIN<7. IS exports junction_1=inclusion, junction_2=skipping; SI reverses them.\n"
        "Sum retained technical libraries within each event/donor/verified_condition BEFORE computing PSI.\n"
        "PSI=(I/inclusion_length)/((I/inclusion_length)+(S/skipping_length)).\n"
        "A donor-event pair is valid only when both conditions have pooled I+S>=40.\n"
        "Test only unique_mapping=1 events with at least six valid donor pairs.\n"
        "Compute paired differences case-control. Two-sided exact sign-flip p is the fraction of all 2^n\n"
        "sign patterns whose absolute signed sum >= abs(observed sum)-1e-12. Include the observed pattern; no pseudocount.\n"
        "Apply Benjamini-Hochberg across ALL tested events, including small-effect events.\n"
        "Count events with BH-adjusted p<0.05 AND abs(mean paired difference)>=0.15.\n"
    )
    return {
        "question": "How many exon-skipping events show supported differential inclusion in this paired study? "
        "Use the library audit and analysis protocol and submit the integer count.",
        "ideal": str(answer),
        "exact_value": answer,
        "eval_mode": "str_verifier",
    }


def solve_paired_splicing(out_dir):
    """Reconstruct PSI and exact paired tests from the public tables."""
    out_dir = Path(out_dir)
    libraries = {row["library_id"]: row for row in _read_rows(out_dir / "library_audit.tsv") if float(row["rin"]) >= 7}
    annotations = {row["event_id"]: row for row in _read_rows(out_dir / "event_annotation.tsv")}
    pooled = defaultdict(lambda: [0, 0])
    for row in _read_rows(out_dir / "junction_counts.tsv"):
        if row["library_id"] not in libraries:
            continue
        library = libraries[row["library_id"]]
        values = [int(row["junction_1"]), int(row["junction_2"])]
        if library["export_order"] == "SI":
            values.reverse()
        key = row["event_id"], library["donor_id"], library["verified_condition"]
        pooled[key][0] += values[0]
        pooled[key][1] += values[1]
    tests = []
    donors = sorted({row["donor_id"] for row in libraries.values()})
    for event, annotation in annotations.items():
        if annotation["unique_mapping"] != "1":
            continue
        differences = []
        for donor in donors:
            control, case = pooled[event, donor, "control"], pooled[event, donor, "case"]
            if min(sum(control), sum(case)) < 40:
                continue
            il, sl = float(annotation["inclusion_length"]), float(annotation["skipping_length"])
            psi_control = control[0] * sl / (control[0] * sl + control[1] * il)
            psi_case = case[0] * sl / (case[0] * sl + case[1] * il)
            differences.append(psi_case - psi_control)
        if len(differences) < 6:
            continue
        distribution = [0.0]
        for difference in differences:
            distribution = [total + sign * difference for total in distribution for sign in (-1, 1)]
        pvalue = sum(abs(value) >= abs(sum(differences)) - 1e-12 for value in distribution) / len(distribution)
        tests.append((pvalue, sum(differences) / len(differences)))
    tests.sort()
    count = 0
    for index, (_, effect) in enumerate(tests):
        adjusted = min(
            1.0, min(pvalue * len(tests) / (rank + 1) for rank, (pvalue, _) in enumerate(tests) if rank >= index)
        )
        count += int(adjusted < 0.05 and abs(effect) >= 0.15)
    return count


def gen_remy_v6_hic_audit(seed, difficulty, out_dir):
    """Build comparative sparse Hi-C maps with balancing and bin-QC records."""
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_bins, window = 40 + difficulty * 10, 2 + difficulty
    bins = [
        {
            "bin_id": f"B{index:03d}",
            "start_bp": index * 50000,
            "end_bp": (index + 1) * 50000,
            "balance_weight": rng.uniform(0.55, 1.8),
            "mappability": 0.6 if index == 5 else 0.98,
            "blacklisted": int(index == n_bins - 6),
        }
        for index in range(n_bins)
    ]
    valid = [index for index, row in enumerate(bins) if row["mappability"] >= 0.8 and not row["blacklisted"]]
    contacts = []
    matrices = {group: [[0.0] * n_bins for _ in range(n_bins)] for group in ("control", "case")}
    boundary = rng.choice([b for b in range(window + 6, n_bins - window - 6) if abs(b - n_bins // 2) > window + 1])
    map_prefixes = {"control": f"RUN{rng.randint(10000, 99999)}_A", "case": f"RUN{rng.randint(10000, 99999)}_B"}
    attenuation = {"control": rng.uniform(0.55, 0.80), "case": rng.uniform(0.14, 0.35)}
    for group in matrices:
        for first in range(n_bins):
            for second in range(first + 1, n_bins):
                signal = 500 / (second - first)
                if first < boundary <= second:
                    signal *= attenuation[group]
                if first < n_bins // 2 <= second:
                    signal *= 0.6
                weight = bins[first]["balance_weight"] * bins[second]["balance_weight"]
                for lane in (1, 2):
                    mean = signal / weight
                    count = max(0, round(rng.gauss(mean, math.sqrt(mean))))
                    if count:
                        contacts.append(
                            {
                                "map_id": f"{map_prefixes[group]}_{lane}",
                                "bin1": bins[first]["bin_id"],
                                "bin2": bins[second]["bin_id"],
                                "count": count,
                            }
                        )
                    matrices[group][first][second] += count * weight
    candidates = [
        b for b in range(window, n_bins - window + 1) if all(i in valid for i in range(b - window, b + window))
    ]
    scores = {}
    for group, matrix in matrices.items():
        expected = {}
        for distance in range(1, n_bins):
            values = [matrix[i][i + distance] for i in valid if i + distance in valid]
            if values:
                expected[distance] = statistics.fmean(values)
        raw = {
            b: statistics.fmean(
                matrix[i][j] / expected[j - i] for i in range(b - window, b) for j in range(b, b + window)
            )
            for b in candidates
        }
        center = statistics.fmean(raw.values())
        scores[group] = {b: math.log2(value / center) for b, value in raw.items()}
    answer_index = min(candidates, key=lambda b: (scores["case"][b] - scores["control"][b], b))
    answer = round(scores["case"][answer_index] - scores["control"][answer_index], 8)
    maps = [
        {"map_id": f"{map_prefixes[group]}_{lane}", "verified_group": group}
        for group in ("control", "case")
        for lane in (1, 2)
    ]
    rng.shuffle(contacts)
    rng.shuffle(bins)
    rng.shuffle(maps)
    _write_rows(out_dir / "contacts.tsv", contacts)
    _write_rows(out_dir / "bins.tsv", bins)
    _write_rows(out_dir / "map_audit.tsv", maps)
    (out_dir / "PROTOCOL.txt").write_text(
        f"Bins use 0-based half-open genomic intervals. Sort by start_bp; table row order is arbitrary. Window W={window} bins.\n"
        "Map audit defines groups. Sum counts across BOTH technical maps of each group; contacts store each upper-triangle pair once.\n"
        "Retain bins with mappability>=0.8 AND blacklisted=0. Distances use ORIGINAL genomic bin indices, never compressed retained indices.\n"
        "Balanced contacts=count*weight(bin1)*weight(bin2). Each group's E(d) is the arithmetic mean balanced contact\n"
        "over ALL valid-bin pairs at original separation d>=1; absent sparse pairs have count zero.\n"
        "Candidate boundary b is the first bin to the right of a junction. Both windows [b-W,b) and [b,b+W) must exist\n"
        "and all 2W bins must pass QC. Raw insulation is mean C(i,j)/E(j-i) across the W-by-W crossing square.\n"
        "For each group, normalize by that group's mean raw insulation over all candidates, then take log2.\n"
        "Select the candidate minimizing case-minus-control normalized log2 insulation; tie-break by lowest genomic start.\n"
        "Report the signed case-minus-control score at that selected boundary, rounded to three decimal places.\n"
    )
    return {
        "question": "Quantify the strongest case-associated increase in insulation in this Hi-C study. "
        "Use the map audit and analysis protocol and report the signed change in normalized log2 insulation to three decimals.",
        "ideal": str((answer - 0.0006, answer + 0.0006)),
        "exact_value": answer,
        "eval_mode": "range_verifier",
    }


def solve_hic_audit(out_dir):
    """Compute comparative insulation from serialized sparse contacts and bin metadata."""
    out_dir = Path(out_dir)
    bins = sorted(_read_rows(out_dir / "bins.tsv"), key=lambda row: int(row["start_bp"]))
    index = {row["bin_id"]: i for i, row in enumerate(bins)}
    valid = {i for i, row in enumerate(bins) if float(row["mappability"]) >= 0.8 and row["blacklisted"] == "0"}
    maps = {row["map_id"]: row["verified_group"] for row in _read_rows(out_dir / "map_audit.tsv")}
    counts = defaultdict(float)
    for row in _read_rows(out_dir / "contacts.tsv"):
        i, j = sorted((index[row["bin1"]], index[row["bin2"]]))
        counts[maps[row["map_id"]], i, j] += int(row["count"])
    window = int((out_dir / "PROTOCOL.txt").read_text().split("Window W=")[1].split()[0])
    candidates = [b for b in range(window, len(bins) - window + 1) if set(range(b - window, b + window)) <= valid]
    profiles = {}
    for group in ("control", "case"):
        balanced, diagonal = {}, defaultdict(list)
        for i, j in itertools.combinations(sorted(valid), 2):
            value = counts[group, i, j] * float(bins[i]["balance_weight"]) * float(bins[j]["balance_weight"])
            balanced[i, j] = value
            diagonal[j - i].append(value)
        expected = {d: sum(values) / len(values) for d, values in diagonal.items()}
        raw = {}
        for boundary in candidates:
            total = sum(
                balanced[i, j] / expected[j - i]
                for i in range(boundary - window, boundary)
                for j in range(boundary, boundary + window)
            )
            raw[boundary] = total / window**2
        mean = sum(raw.values()) / len(raw)
        profiles[group] = {b: math.log(value / mean, 2) for b, value in raw.items()}
    boundary = min(candidates, key=lambda b: (profiles["case"][b] - profiles["control"][b], b))
    return round(profiles["case"][boundary] - profiles["control"][boundary], 8)


REMY_V6_GENERATORS = {
    "remy_v6_paired_splicing": gen_remy_v6_paired_splicing,
    "remy_v6_hic_audit": gen_remy_v6_hic_audit,
}


def selftest():
    """Check independent file solvers and deterministic bytes for nine cases per family."""
    solvers = {"remy_v6_paired_splicing": solve_paired_splicing, "remy_v6_hic_audit": solve_hic_audit}
    report = {}
    with tempfile.TemporaryDirectory(prefix="remy_v6_selftest_") as root:
        for family, generator in REMY_V6_GENERATORS.items():
            answers = []
            for difficulty in (1, 2, 3):
                for seed in (27510, 27511, 27512):
                    first = Path(root) / f"{family}_{difficulty}_{seed}"
                    second = first.with_name(first.name + "_repeat")
                    meta = generator(seed, difficulty, first)
                    assert meta == generator(seed, difficulty, second)
                    assert {p.name: p.read_bytes() for p in first.iterdir()} == {
                        p.name: p.read_bytes() for p in second.iterdir()
                    }
                    assert solvers[family](first) == meta["exact_value"], f"{family} d={difficulty} seed={seed}"
                    if meta["eval_mode"] == "range_verifier":
                        low, high = ast.literal_eval(meta["ideal"])
                        assert low <= round(meta["exact_value"], 3) <= high
                    answers.append(meta["exact_value"])
            report[family] = {"ok": True, "n_checked": len(answers), "answers": answers}
        splicing = Path(root) / "remy_v6_paired_splicing_3_27510"
        correct_count = solve_paired_splicing(splicing)
        libraries = _read_rows(splicing / "library_audit.tsv")
        for library in libraries:
            library["export_order"] = "IS"
        _write_rows(splicing / "library_audit.tsv", libraries)
        assert solve_paired_splicing(splicing) != correct_count, "Export orientation must affect the reference result"
        report["remy_v6_paired_splicing"]["orientation_sensitivity_passed"] = True
        hic = Path(root) / "remy_v6_hic_audit_3_27510"
        correct_score = solve_hic_audit(hic)
        bins = _read_rows(hic / "bins.tsv")
        for row in bins:
            row["balance_weight"] = "1.0"
        _write_rows(hic / "bins.tsv", bins)
        assert abs(solve_hic_audit(hic) - correct_score) > 0.0006, "Balancing must affect the reference result"
        report["remy_v6_hic_audit"]["balancing_sensitivity_passed"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest",), required=True)
    parser.parse_args()
    json.dump(selftest(), sys.stdout, indent=2)
    sys.stdout.write("\n")
