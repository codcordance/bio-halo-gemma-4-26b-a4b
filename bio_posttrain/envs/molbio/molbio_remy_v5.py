"""Synthetic two-amplicon PCR tasks with coupled primer constraints."""

import copy
import itertools
import math

import molbio_remy_v4 as pcr
from Bio.Seq import Seq
from Bio.SeqUtils import MeltingTemp

ENV_NAME = "multiplex_pcr_remy_v5"


def _individual_tasks(task):
    return [
        {**task, "env_name": pcr.ENV_NAME, "target_pos": target["target_pos"]}
        for target in task["targets"]
    ]


def _max_3p_match(first, second):
    first = str(first).strip().upper()
    second = str(second).strip().upper()
    reverse = str(Seq(second).reverse_complement())
    return max((length for length in range(1, len(first) + 1) if first[-length:] in reverse), default=0)


def _tm_spread(temperatures):
    hundredths = [int(round(value * 100)) for value in temperatures]
    return (max(hundredths) - min(hundredths)) / 100


def evaluate_design(task, design, base_verifier):
    """Verify each PCR pair with the core gates and then apply multiplex gates."""
    if task.get("env_name") != ENV_NAME:
        raise ValueError(f"Unsupported env_name {task.get('env_name')!r}")
    amplicons = design.get("amplicons") if isinstance(design, dict) else None
    if not isinstance(amplicons, list) or len(amplicons) != 2:
        return {"all_pass": False, "failed_checks": ["amplicons_must_be_two_objects"], "metrics": {}}
    failures, individuals = [], []
    for index, (individual, pair, target) in enumerate(zip(_individual_tasks(task), amplicons, task["targets"], strict=True)):
        evaluation = pcr.evaluate_design(individual, pair, base_verifier)
        individuals.append(evaluation)
        failures.extend(f"amplicon_{index + 1}_{failure}" for failure in evaluation["failed_checks"])
        values = evaluation["metrics"]
        if "f_pos" in values and "r_end" in values and (
            values["f_pos"] < target["amplicon_start_min"] or values["r_end"] > target["amplicon_end_max"]
        ):
            failures.append(f"amplicon_{index + 1}_outside_region")
    metrics = {"individual": individuals}
    if all(evaluation["all_pass"] for evaluation in individuals):
        temperatures = [evaluation["metrics"][name] for evaluation in individuals for name in ("tm_fwd", "tm_rev")]
        metrics["four_primer_tm_spread"] = _tm_spread(temperatures)
        if metrics["four_primer_tm_spread"] > task["max_four_primer_tm_spread"]:
            failures.append("four_primer_tm_spread")
        metrics["max_cross_amplicon_3p_match"] = max(
            _max_3p_match(amplicons[first][first_name], amplicons[second][second_name])
            for first, second in ((0, 1), (1, 0))
            for first_name, second_name in itertools.product(("fwd_primer", "rev_primer"), repeat=2)
        )
        if metrics["max_cross_amplicon_3p_match"] > task["max_cross_amplicon_3p_match"]:
            failures.append("cross_amplicon_3p_match")
    return {"all_pass": not failures, "failed_checks": failures, "metrics": metrics}


def _primer_pairs(task, target):
    template = task["template_dna"]
    forward, reverse = [], []
    for length in range(18, 27):
        for start in range(target["amplicon_start_min"], target["amplicon_end_max"] - length + 1):
            segment = template[start : start + length]
            if template.find(segment) != start:
                continue
            if start + length + 40 <= target["target_pos"]:
                values = pcr._primer_values(segment, task)
                if values is not None:
                    forward.append({**values, "start": start})
            if start - 40 >= target["target_pos"]:
                values = pcr._primer_values(str(Seq(segment).reverse_complement()), task)
                if values is not None:
                    reverse.append({**values, "end": start + length})
    pairs = []
    for first, second in itertools.product(forward, reverse):
        if not task["amp_min"] <= second["end"] - first["start"] <= task["amp_max"]:
            continue
        if abs(first["tm"] - second["tm"]) > task["tm_diff_max"]:
            continue
        if _tm_spread((first["tm"], second["tm"])) > task["max_four_primer_tm_spread"]:
            continue
        if max(_max_3p_match(first["sequence"], second["sequence"]), _max_3p_match(second["sequence"], first["sequence"])) > task["max_3p_dim"]:
            continue
        pairs.append({
            "design": {"fwd_primer": first["sequence"], "rev_primer": second["sequence"]},
            "temperatures": (first["tm"], second["tm"]),
        })
    return sorted(pairs, key=lambda pair: (min(pair["temperatures"]), max(pair["temperatures"])))


def solve_reference(task):
    """Search the finite joint primer-pair space and raise when no design is feasible."""
    if task.get("env_name") != ENV_NAME:
        raise ValueError(f"Unsupported env_name {task.get('env_name')!r}")
    candidates = [_primer_pairs(task, target) for target in task["targets"]]
    compatibility = {}
    for first, second in itertools.product(*candidates):
        temperatures = first["temperatures"] + second["temperatures"]
        if _tm_spread(temperatures) > task["max_four_primer_tm_spread"]:
            continue
        allowed = True
        for first_sequence, second_sequence in itertools.product(first["design"].values(), second["design"].values()):
            key = first_sequence, second_sequence
            if key not in compatibility:
                compatibility[key] = max(_max_3p_match(*key), _max_3p_match(*key[::-1]))
            if compatibility[key] > task["max_cross_amplicon_3p_match"]:
                allowed = False
                break
        if allowed:
            return {"amplicons": [first["design"], second["design"]]}
    raise ValueError(f"No feasible multiplex primer design for {task['task_id']}")


def build_task(base_task, seed):
    """Version one core template into a verified feasible two-target PCR task."""
    length = len(base_task["template_dna"])
    midpoint = length // 2
    task = pcr.build_task({**base_task, "target_pos": midpoint // 2}, seed)
    task.pop("target_pos")
    task.update({
        "task_id": f"multiplex_pcr_remy_v5_d{base_task['difficulty']}_s{seed}",
        "env_name": ENV_NAME,
        "targets": [
            {"target_pos": midpoint // 2, "amplicon_start_min": 0, "amplicon_end_max": midpoint},
            {"target_pos": midpoint + (length - midpoint) // 2, "amplicon_start_min": midpoint, "amplicon_end_max": length},
        ],
        "max_four_primer_tm_spread": {1: 2.0, 2: 1.2, 3: 0.8}[base_task["difficulty"]],
        "max_cross_amplicon_3p_match": 3,
        "prompt": (
            "Choose two compatible PCR primer pairs spanning the two specified targets on this synthetic template. "
            "Read task_data.json with run_python, satisfy the individual and multiplex protocols, and submit "
            'design_json containing {"amplicons": [{"fwd_primer": "...", "rev_primer": "..."}, '
            '{"fwd_primer": "...", "rev_primer": "..."}]} in target order. evaluate_design allows four calls.'
        ),
    })
    task["protocol"] = task["protocol"].replace(
        "The template_dna, target_pos and background_seqs are in this file.",
        "The template_dna and background_seqs are shared. Each targets entry supplies its own target_pos.",
    ) + (
        " Apply every individual PCR gate separately to both amplicons, using the corresponding target_pos. "
        "Each amplicon start must be >= its amplicon_start_min, and its exclusive end must be <= its "
        "amplicon_end_max. These adjacent regions enforce nonoverlapping amplicons. "
        "Compute the maximum-minus-minimum of all FOUR two-decimal Tm values, round that spread to two decimals, "
        "and require it to be <= max_four_primer_tm_spread. "
        "For each primer from one amplicon and each primer from the other, check BOTH ordered directions "
        "of the same 3'-anchored suffix-in-reverse-complement rule. The maximum match length must be "
        "<= max_cross_amplicon_3p_match. These cross-amplicon gates supplement all individual self/pair gates."
    )
    solve_reference(task)
    return task


def _verify_independently(task, design, base_verifier):
    temperatures, positions = [], []
    complement = str.maketrans("ACGT", "TGCA")
    for target, pair in zip(task["targets"], design["amplicons"], strict=True):
        individual = {**task, "env_name": "pcr_primer_design", "target_pos": target["target_pos"]}
        assert base_verifier(individual, pair)["all_pass"]
        start = task["template_dna"].index(pair["fwd_primer"])
        end = task["template_dna"].index(pair["rev_primer"].translate(complement)[::-1]) + len(pair["rev_primer"])
        positions.append((start, end))
        assert target["amplicon_start_min"] <= start < end <= target["amplicon_end_max"]
        temperatures.extend(round(float(MeltingTemp.Tm_NN(sequence)), 2) for sequence in pair.values())
    assert positions[0][1] <= positions[1][0]
    spread = round(max(temperatures) - min(temperatures), 2)
    assert spread <= task["max_four_primer_tm_spread"]
    cross = 0
    for first, second in itertools.product(design["amplicons"][0].values(), design["amplicons"][1].values()):
        for source, partner in ((first, second), (second, first)):
            reverse = partner.translate(complement)[::-1]
            for size in range(1, min(len(source), len(partner)) + 1):
                if reverse.find(source[-size:]) >= 0:
                    cross = max(cross, size)
    assert cross <= task["max_cross_amplicon_3p_match"]
    evaluation = evaluate_design(task, design, base_verifier)
    assert evaluation["all_pass"]
    assert evaluation["metrics"]["four_primer_tm_spread"] == spread
    assert evaluation["metrics"]["max_cross_amplicon_3p_match"] == cross
    return spread, cross, positions


def selftest(build_base_task, base_verifier, n_seeds=20, seed_offset=28600):
    """Check joint feasibility, unchanged core gates, and independent coupling boundaries."""
    if n_seeds < 20 or seed_offset < 5000 or seed_offset + n_seeds > 30000:
        raise ValueError("selftest requires at least twenty seeds within 5000–29999")
    checked, boundary_checks = 0, 0
    for temperatures, expected in (
        ((60.0, 60.8, 60.2, 60.5), 0.8),
        ((60.0, 61.2, 60.4, 60.9), 1.2),
    ):
        spread = _tm_spread(temperatures)
        assert spread == expected
        assert spread <= expected
        assert spread > math.nextafter(expected, -math.inf)
        boundary_checks += 1
    for difficulty in (1, 2, 3):
        for seed in range(seed_offset, seed_offset + n_seeds):
            base_task = build_base_task("pcr_primer_design", difficulty, seed)
            task = build_task(base_task, seed)
            assert task == build_task(build_base_task("pcr_primer_design", difficulty, seed), seed)
            for name in ("template_dna", "background_seqs", "amp_min", "amp_max", "tm_lo", "tm_hi", "tm_diff_max", "max_3p_dim"):
                assert task[name] == base_task[name], name
            design = solve_reference(task)
            spread, cross, positions = _verify_independently(task, design, base_verifier)
            if seed == seed_offset:
                assert evaluate_design({**task, "max_four_primer_tm_spread": spread}, design, base_verifier)["all_pass"]
                failed = evaluate_design({**task, "max_four_primer_tm_spread": math.nextafter(spread, -math.inf)}, design, base_verifier)
                assert failed["failed_checks"] == ["four_primer_tm_spread"]
                assert evaluate_design({**task, "max_cross_amplicon_3p_match": cross}, design, base_verifier)["all_pass"]
                failed = evaluate_design({**task, "max_cross_amplicon_3p_match": cross - 1}, design, base_verifier)
                assert failed["failed_checks"] == ["cross_amplicon_3p_match"]
                normalized = {"amplicons": [
                    {name: f" {sequence.lower()} " for name, sequence in design["amplicons"][0].items()},
                    dict(design["amplicons"][1]),
                ]}
                assert evaluate_design(task, normalized, base_verifier)["all_pass"]
                failed = evaluate_design({**task, "max_cross_amplicon_3p_match": cross - 1}, normalized, base_verifier)
                assert failed["failed_checks"] == ["cross_amplicon_3p_match"]
                narrowed = copy.deepcopy(task)
                narrowed["targets"][0]["amplicon_end_max"] = positions[0][1] - 1
                assert evaluate_design(narrowed, design, base_verifier)["failed_checks"] == ["amplicon_1_outside_region"]
                for invalid in ({}, {"amplicons": design["amplicons"][:1]}, {"amplicons": [None, None]}):
                    assert not evaluate_design(task, invalid, base_verifier)["all_pass"]
                swapped = {"amplicons": design["amplicons"][::-1]}
                assert not evaluate_design(task, swapped, base_verifier)["all_pass"]
                boundary_checks += 11
            checked += 1
    return {"family": ENV_NAME, "checked": checked, "boundary_checks": boundary_checks, "all_pass": True}
