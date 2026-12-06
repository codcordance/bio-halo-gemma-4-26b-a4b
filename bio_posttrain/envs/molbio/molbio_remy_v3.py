"""Synthetic four-fragment assembly tasks with coupled overlap constraints."""

import argparse
import itertools
import json
import math
import random
import re
import sys

from Bio.Seq import Seq
from Bio.SeqUtils import MeltingTemp

ENV_NAME = "gibson_four_fragment_remy_v3"


def _reverse_complement(sequence: str) -> str:
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _oriented_fragments(task: dict) -> list[str]:
    return [
        task["fragments"][entry["fragment_id"]]
        if entry["orientation"] == "+"
        else _reverse_complement(task["fragments"][entry["fragment_id"]])
        for entry in task["assembly_order"]
    ]


def _kmers(sequence: str, length: int) -> set[str]:
    return {sequence[start : start + length] for start in range(len(sequence) - length + 1)}


def _sequence_metrics(sequence: str, constraints: dict) -> dict:
    return {
        "tm_c": float(MeltingTemp.Tm_NN(sequence, Na=constraints["sodium_mm"])),
        "gc_pct": 100.0 * (sequence.count("G") + sequence.count("C")) / len(sequence),
        "homopolymer": re.search(r"A{4}|C{4}|G{4}|T{4}", sequence) is not None,
        "forbidden_site": any(site in sequence for site in constraints["forbidden_sites"]),
        "self_complement": bool(_kmers(sequence, 6) & _kmers(_reverse_complement(sequence), 6)),
    }


def _passes_sequence(metrics: dict, constraints: dict) -> bool:
    return (
        constraints["tm_min_c"] <= metrics["tm_c"] <= constraints["tm_max_c"]
        and constraints["gc_min_pct"] <= metrics["gc_pct"] <= constraints["gc_max_pct"]
        and not metrics["homopolymer"]
        and not metrics["forbidden_site"]
        and not metrics["self_complement"]
    )


def _compatible(first: str, second: str) -> bool:
    return not (
        _kmers(first, 8) & _kmers(second, 8)
        or _kmers(first, 6) & _kmers(_reverse_complement(second), 6)
    )


def evaluate_design(task: dict, design: dict) -> dict:
    """Verify three overlaps against the oriented fragments and documented gates."""
    if task.get("env_name") != ENV_NAME:
        raise ValueError(f"Unsupported env_name {task.get('env_name')!r}")
    if not isinstance(design, dict):
        return {"all_pass": False, "failed_checks": ["design_must_be_object"], "metrics": {}}
    overlaps = design.get("overlaps")
    if not isinstance(overlaps, list) or len(overlaps) != 3:
        return {"all_pass": False, "failed_checks": ["overlaps_must_be_three_strings"], "metrics": {}}
    constraints = task["constraints"]
    fragments = _oriented_fragments(task)
    failures = []
    metrics = {"overlaps": []}
    sequences = []
    for index, overlap in enumerate(overlaps):
        if (
            not isinstance(overlap, str)
            or re.fullmatch(r"[ACGT]+", overlap) is None
            or not constraints["length_min_nt"] <= len(overlap) <= constraints["length_max_nt"]
        ):
            failures.append(f"overlap_{index + 1}_invalid_sequence")
            continue
        sequences.append(overlap)
        left, right = fragments[index : index + 2]
        junction = len(left)
        combined = left + right
        flank = constraints["min_flank_nt"]
        spanning = any(
            combined[start : start + len(overlap)] == overlap
            for start in range(junction + flank - len(overlap), junction - flank + 1)
        )
        if not spanning:
            failures.append(f"overlap_{index + 1}_does_not_span_oriented_junction")
        values = _sequence_metrics(overlap, constraints)
        metrics["overlaps"].append(values)
        if not _passes_sequence(values, constraints):
            failures.append(f"overlap_{index + 1}_sequence_gate")
    if len(sequences) == 3:
        temperatures = [values["tm_c"] for values in metrics["overlaps"]]
        metrics["tm_spread_c"] = max(temperatures) - min(temperatures)
        if metrics["tm_spread_c"] > constraints["max_tm_spread_c"]:
            failures.append("overlap_tm_spread")
        for first, second in itertools.combinations(range(3), 2):
            if not _compatible(sequences[first], sequences[second]):
                failures.append(f"overlap_{first + 1}_{second + 1}_cross_homology")
    return {"all_pass": not failures, "failed_checks": failures, "metrics": metrics}


def solve_reference(task: dict) -> dict:
    """Find a feasible overlap triple by enumerating each oriented junction."""
    fragments = _oriented_fragments(task)
    constraints = task["constraints"]
    candidates = []
    for left, right in itertools.pairwise(fragments):
        choices = []
        flank = constraints["min_flank_nt"]
        for length in range(constraints["length_min_nt"], constraints["length_max_nt"] + 1):
            for left_length in range(flank, length - flank + 1):
                overlap = left[-left_length:] + right[: length - left_length]
                values = _sequence_metrics(overlap, constraints)
                if _passes_sequence(values, constraints):
                    choices.append((values["tm_c"], overlap))
        candidates.append(sorted(choices))
    for first_tm, first in candidates[0]:
        for second_tm, second in candidates[1]:
            if abs(first_tm - second_tm) > constraints["max_tm_spread_c"] or not _compatible(first, second):
                continue
            for third_tm, third in candidates[2]:
                spread = max(first_tm, second_tm, third_tm) - min(first_tm, second_tm, third_tm)
                if spread > constraints["max_tm_spread_c"]:
                    continue
                if _compatible(first, third) and _compatible(second, third):
                    return {"overlaps": [first, second, third]}
    raise ValueError("No feasible overlap triple for the supplied fragments")


def build_task(env_name: str, difficulty: int, seed: int) -> dict:
    """Build a reproducible synthetic assembly with a verified feasible design."""
    if env_name != ENV_NAME:
        raise ValueError(f"Unsupported env_name {env_name!r}")
    if difficulty not in (1, 2, 3):
        raise ValueError("difficulty must be 1, 2 or 3")
    rng = random.Random(seed)
    identifiers = ["fragment_A", "fragment_B", "fragment_C", "fragment_D"]
    rng.shuffle(identifiers)
    order = [{"fragment_id": identifier, "orientation": rng.choice(("+", "-"))} for identifier in identifiers]
    constraints = {
        "length_min_nt": 20,
        "length_max_nt": 34,
        "min_flank_nt": 8,
        "sodium_mm": 50,
        "tm_min_c": 57.0,
        "tm_max_c": 63.0,
        "max_tm_spread_c": {1: 1.2, 2: 0.8, 3: 0.5}[difficulty],
        "gc_min_pct": 40.0,
        "gc_max_pct": 62.0,
        "forbidden_sites": ["GGTCTC", "GAGACC", "CGTCTC", "GAGACG"],
    }
    for _ in range(100):
        task = {
            "task_id": f"remy_gibson4_d{difficulty}_s{seed}",
            "env_name": env_name,
            "difficulty": difficulty,
            "seed": seed,
            "fragments": {identifier: "".join(rng.choices("ACGT", k=120)) for identifier in identifiers},
            "assembly_order": order,
            "constraints": constraints,
            "protocol": (
                "Fragments are synthetic strings stored 5'-to-3'. Orient each fragment according to assembly_order "
                "before constructing the three adjacent junctions. A minus orientation means reverse complement. "
                "Each overlap is an exact substring spanning its oriented junction, with at least min_flank_nt bases "
                "on both sides. Use Biopython MeltingTemp.Tm_NN with Na=sodium_mm and all other defaults. "
                "Apply all numeric bounds to unrounded values, inclusive. The maximum-minus-minimum Tm across "
                "all three overlaps must be at most max_tm_spread_c. Each overlap must contain no homopolymer "
                "of four bases, no forbidden_sites motif, and no six-mer whose reverse complement also occurs "
                "in that same overlap. Across every pair, forbid any shared exact eight-mer and any six-mer "
                "reverse-complement match. Submit three uppercase DNA strings in junction order as overlaps. "
                "These sequence gates define a computational exercise and do not predict assembly yield."
            ),
            "prompt": (
                "Choose three compatible homology overlaps for the ordered four-fragment synthetic assembly. "
                "Read the orientation records and protocol in task_data.json, then submit "
                '{"overlaps": ["junction_1_DNA", "junction_2_DNA", "junction_3_DNA"]}.'
            ),
        }
        try:
            design = solve_reference(task)
        except ValueError:
            continue
        if not evaluate_design(task, design)["all_pass"]:
            raise RuntimeError("Reference design disagrees with assembly verifier")
        return task
    raise RuntimeError(f"Could not build a feasible assembly for difficulty={difficulty}, seed={seed}")


def _verify_reference_independently(task: dict, design: dict) -> None:
    limits = task["constraints"]
    fragments = []
    for entry in task["assembly_order"]:
        fragment = task["fragments"][entry["fragment_id"]]
        fragments.append(fragment if entry["orientation"] == "+" else str(Seq(fragment).reverse_complement()))
    temperatures = []
    for index, sequence in enumerate(design["overlaps"]):
        assert set(sequence) <= set("ACGT")
        assert limits["length_min_nt"] <= len(sequence) <= limits["length_max_nt"]
        left, right = fragments[index : index + 2]
        flank = limits["min_flank_nt"]
        assert any(
            sequence == left[-length:] + right[: len(sequence) - length]
            for length in range(flank, len(sequence) - flank + 1)
        )
        tm = float(MeltingTemp.Tm_NN(sequence, Na=limits["sodium_mm"]))
        temperatures.append(tm)
        assert limits["tm_min_c"] <= tm <= limits["tm_max_c"]
        gc = 100.0 * sum(base in "GC" for base in sequence) / len(sequence)
        assert limits["gc_min_pct"] <= gc <= limits["gc_max_pct"]
        assert all(base * 4 not in sequence for base in "ACGT")
        assert all(motif not in sequence for motif in limits["forbidden_sites"])
        assert all(str(Seq(sequence[start : start + 6]).reverse_complement()) not in sequence for start in range(len(sequence) - 5))
    assert max(temperatures) - min(temperatures) <= limits["max_tm_spread_c"]
    for first, second in itertools.combinations(design["overlaps"], 2):
        assert all(first[start : start + 8] not in second for start in range(len(first) - 7))
        assert all(str(Seq(first[start : start + 6]).reverse_complement()) not in second for start in range(len(first) - 5))


def _boundary_fixture(overlaps: list[str]) -> tuple[dict, dict]:
    fragments = [
        "T" * 40 + overlaps[0][:15],
        overlaps[0][15:] + "A" * 40 + overlaps[1][:15],
        overlaps[1][15:] + "C" * 40 + overlaps[2][:15],
        overlaps[2][15:] + "G" * 40,
    ]
    task = {
        "env_name": ENV_NAME,
        "fragments": {str(index): fragment for index, fragment in enumerate(fragments)},
        "assembly_order": [{"fragment_id": str(index), "orientation": "+"} for index in range(4)],
        "constraints": {
            "length_min_nt": 20, "length_max_nt": 34, "min_flank_nt": 15,
            "sodium_mm": 50, "tm_min_c": -100.0, "tm_max_c": 200.0,
            "max_tm_spread_c": 200.0, "gc_min_pct": 40.0, "gc_max_pct": 62.0,
            "forbidden_sites": ["GGTCTC", "GAGACC", "CGTCTC", "GAGACG"],
        },
    }
    return task, {"overlaps": list(overlaps)}


def _verify_boundaries() -> int:
    overlaps = [
        "ACCTGAACTCTGTCCCTCATCGAAACACTC",
        "ATCAGGCGTCCAGCGTCGTATCTACACTGC",
        "AATGGTCGCGTCGTCATGCCAATGTATGTC",
    ]
    task, design = _boundary_fixture(overlaps)
    _verify_reference_independently(task, design)
    assert evaluate_design(task, design)["all_pass"]
    temperatures = [float(MeltingTemp.Tm_NN(sequence, Na=50)) for sequence in overlaps]
    limits = task["constraints"]
    limits["tm_min_c"] = min(temperatures)
    limits["tm_max_c"] = max(temperatures)
    limits["max_tm_spread_c"] = max(temperatures) - min(temperatures)
    assert evaluate_design(task, design)["all_pass"]
    limits["max_tm_spread_c"] = math.nextafter(limits["max_tm_spread_c"], -math.inf)
    assert evaluate_design(task, design)["failed_checks"] == ["overlap_tm_spread"]
    limits["max_tm_spread_c"] = 200.0
    limits["tm_min_c"] = math.nextafter(min(temperatures), math.inf)
    assert any("sequence_gate" in failure for failure in evaluate_design(task, design)["failed_checks"])
    limits["tm_min_c"] = -100.0
    limits["tm_max_c"] = math.nextafter(max(temperatures), -math.inf)
    assert any("sequence_gate" in failure for failure in evaluate_design(task, design)["failed_checks"])
    limits["tm_max_c"] = 200.0
    limits["min_flank_nt"] = 16
    assert evaluate_design(task, design)["failed_checks"] == [
        f"overlap_{index}_does_not_span_oriented_junction" for index in (1, 2, 3)
    ]
    limits["min_flank_nt"] = 15
    task["fragments"]["1"] = str(Seq(task["fragments"]["1"]).reverse_complement())
    task["assembly_order"][1]["orientation"] = "-"
    assert evaluate_design(task, design)["all_pass"]
    task["assembly_order"][1]["orientation"] = "+"
    assert not evaluate_design(task, design)["all_pass"]
    task, design = _boundary_fixture(overlaps)
    task["constraints"]["forbidden_sites"].append("ACCTGAA")
    assert evaluate_design(task, design)["failed_checks"] == ["overlap_1_sequence_gate"]
    for second in (overlaps[0], str(Seq(overlaps[0]).reverse_complement())):
        task, design = _boundary_fixture([overlaps[0], second, overlaps[2]])
        assert evaluate_design(task, design)["failed_checks"] == ["overlap_1_2_cross_homology"]
    return 11


def selftest(n_seeds: int = 20, seed_offset: int = 25000) -> dict:
    """Check reproducibility, feasible designs and rejection gates across all difficulties."""
    if n_seeds < 20:
        raise ValueError("selftest requires at least 20 seeds")
    if seed_offset < 1000 or seed_offset + n_seeds > 30000:
        raise ValueError("selftest seeds must stay within the 1000–29999 calibration lane")
    boundary_checks = _verify_boundaries()
    checked = 0
    for difficulty in (1, 2, 3):
        for seed in range(seed_offset, seed_offset + n_seeds):
            task = build_task(ENV_NAME, difficulty, seed)
            assert task == build_task(ENV_NAME, difficulty, seed)
            task = json.loads(json.dumps(task))
            design = solve_reference(task)
            _verify_reference_independently(task, design)
            assert evaluate_design(task, design)["all_pass"]
            for invalid in ({}, {"overlaps": ["A" * 25] * 3}, {"overlaps": design["overlaps"][::-1]}):
                assert not evaluate_design(task, invalid)["all_pass"]
            for index in range(3):
                invalid = {"overlaps": list(design["overlaps"])}
                overlap = invalid["overlaps"][index]
                invalid["overlaps"][index] = ("A" if overlap[0] != "A" else "C") + overlap[1:]
                assert not evaluate_design(task, invalid)["all_pass"]
            checked += 1
    return {"family": ENV_NAME, "checked": checked, "boundary_checks": boundary_checks, "all_pass": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest",), default="selftest")
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--seed-offset", type=int, default=25000)
    args = parser.parse_args()
    json.dump(selftest(args.n_seeds, args.seed_offset), sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
