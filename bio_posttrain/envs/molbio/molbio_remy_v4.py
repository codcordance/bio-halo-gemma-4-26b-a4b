"""PCR prompt-contract variants and independent constructive feasibility checks."""

import copy
import json
import math
import re

from Bio.Seq import Seq
from Bio.SeqUtils import MeltingTemp

ENV_NAME = "pcr_primer_design_remy_v4"


def build_task(base_task: dict, seed: int) -> dict:
    """Version a core PCR task while preserving its sequence data and physical gates."""
    if base_task.get("env_name") != "pcr_primer_design":
        raise ValueError("base_task must be a core pcr_primer_design task")
    if base_task.get("task_id") != f"pcr_d{base_task['difficulty']}_s{seed}":
        raise ValueError("seed disagrees with the base PCR task identity")
    task = copy.deepcopy(base_task)
    task.update({
        "task_id": f"pcr_remy_v4_d{task['difficulty']}_s{seed}",
        "base_task_id": base_task["task_id"],
        "seed": seed,
        "env_name": ENV_NAME,
        "prompt": (
            "Choose a forward and reverse PCR primer pair spanning the specified target in the synthetic template. "
            "Use run_python to read task_data.json and its protocol, validate with evaluate_design "
            "(at most four calls), and finish with submit_design containing a JSON string with "
            "fwd_primer and rev_primer."
        ),
        "protocol": (
            "The template_dna, target_pos and background_seqs are in this file. Submit fwd_primer on the "
            "sense strand and rev_primer as 5'-to-3' antisense DNA, each 18–26 uppercase A/C/G/T bases. "
            "The forward primer and reverse complement of the reverse primer must match template_dna exactly. "
            "Their first occurrences define f_pos and r_pos. The amplicon is template_dna[f_pos:r_pos+len(rev_primer)], "
            "with length in [amp_min,amp_max]. Require f_pos+len(fwd_primer)+40 <= target_pos <= r_pos-40. "
            "Compute each Tm using Bio.SeqUtils.MeltingTemp.Tm_NN with all defaults and round to two decimals "
            "before comparing against inclusive [tm_lo,tm_hi] and tm_diff_max. "
            "Each primer's unrounded GC percentage must lie in [40,60], with one to three G/C bases among "
            "its final five bases, no four consecutive G/C bases at its 3' end, and no homopolymer of four. "
            "For each ordered primer pair, including self pairs, the longest suffix of the first primer "
            "that occurs in the reverse complement of the second must be <= max_3p_dim. "
            "Neither primer's final sixteen bases may occur in any background sequence or its reverse complement. "
            "All gates must pass. evaluate_design accepts design_json as a JSON string and allows four calls. "
            "submit_design accepts the final design_json string. run_python executes Python in this directory."
        ),
    })
    solve_reference(task)
    return task


def evaluate_design(task: dict, design: dict, base_verifier) -> dict:
    """Apply the unchanged core PCR verifier under the versioned task identity."""
    if task.get("env_name") != ENV_NAME:
        raise ValueError(f"Unsupported env_name {task.get('env_name')!r}")
    if not isinstance(design, dict):
        return {"all_pass": False, "failed_checks": ["design_must_be_object"], "metrics": {}}
    return base_verifier({**task, "env_name": "pcr_primer_design"}, design)


def _primer_values(sequence: str, task: dict) -> dict | None:
    gc = 100.0 * sum(base in "GC" for base in sequence) / len(sequence)
    if not 40 <= gc <= 60:
        return None
    if not 1 <= sum(base in "GC" for base in sequence[-5:]) <= 3:
        return None
    if re.search(r"[GC]{4}$|A{4}|C{4}|G{4}|T{4}", sequence):
        return None
    reverse = str(Seq(sequence).reverse_complement())
    self_dimer = max((length for length in range(1, len(sequence) + 1) if sequence[-length:] in reverse), default=0)
    if self_dimer > task["max_3p_dim"]:
        return None
    suffix = sequence[-16:]
    if any(suffix in background or suffix in str(Seq(background).reverse_complement()) for background in task["background_seqs"]):
        return None
    tm = round(float(MeltingTemp.Tm_NN(sequence)), 2)
    if not task["tm_lo"] <= tm <= task["tm_hi"]:
        return None
    return {"sequence": sequence, "tm": tm, "reverse_complement": reverse}


def solve_reference(task: dict) -> dict:
    """Enumerate all admissible primers and return a feasible pair, or raise."""
    if task.get("env_name") != ENV_NAME:
        raise ValueError(f"Unsupported env_name {task.get('env_name')!r}")
    template = task["template_dna"]
    target = task["target_pos"]
    forward, reverse = [], []
    for length in range(18, 27):
        for start in range(len(template) - length + 1):
            segment = template[start : start + length]
            if template.find(segment) != start:
                continue
            if start + length + 40 <= target:
                values = _primer_values(segment, task)
                if values is not None:
                    forward.append({**values, "start": start})
            if start - 40 >= target:
                values = _primer_values(str(Seq(segment).reverse_complement()), task)
                if values is not None:
                    reverse.append({**values, "end": start + length})
    for first in forward:
        for second in reverse:
            if not task["amp_min"] <= second["end"] - first["start"] <= task["amp_max"]:
                continue
            if abs(first["tm"] - second["tm"]) > task["tm_diff_max"]:
                continue
            first_to_second = any(
                first["sequence"][-length:] in second["reverse_complement"]
                for length in range(task["max_3p_dim"] + 1, len(first["sequence"]) + 1)
            )
            second_to_first = any(
                second["sequence"][-length:] in first["reverse_complement"]
                for length in range(task["max_3p_dim"] + 1, len(second["sequence"]) + 1)
            )
            if not first_to_second and not second_to_first:
                return {"fwd_primer": first["sequence"], "rev_primer": second["sequence"]}
    raise ValueError(f"No feasible primer pair for {task['task_id']}")


def _verify_boundaries(task: dict, design: dict, base_verifier) -> int:
    evaluation = evaluate_design(task, design, base_verifier)
    assert evaluation["all_pass"]
    metrics = evaluation["metrics"]
    assert metrics["tm_fwd"] == round(float(MeltingTemp.Tm_NN(design["fwd_primer"])), 2)
    assert metrics["tm_rev"] == round(float(MeltingTemp.Tm_NN(design["rev_primer"])), 2)
    assert metrics["f_pos"] == task["template_dna"].index(design["fwd_primer"])
    reverse_start = task["template_dna"].index(str(Seq(design["rev_primer"]).reverse_complement()))
    assert metrics["r_end"] == reverse_start + len(design["rev_primer"])
    assert metrics["amplicon_len"] == metrics["r_end"] - metrics["f_pos"]
    for field, boundary, rejected in (
        ("amp_min", metrics["amplicon_len"], metrics["amplicon_len"] + 1),
        ("amp_max", metrics["amplicon_len"], metrics["amplicon_len"] - 1),
        ("tm_lo", min(metrics["tm_fwd"], metrics["tm_rev"]), math.nextafter(min(metrics["tm_fwd"], metrics["tm_rev"]), math.inf)),
        ("tm_hi", max(metrics["tm_fwd"], metrics["tm_rev"]), math.nextafter(max(metrics["tm_fwd"], metrics["tm_rev"]), -math.inf)),
        ("tm_diff_max", abs(metrics["tm_fwd"] - metrics["tm_rev"]), math.nextafter(abs(metrics["tm_fwd"] - metrics["tm_rev"]), -math.inf)),
        ("max_3p_dim", metrics["max_3p_dimer_bp"], metrics["max_3p_dimer_bp"] - 1),
    ):
        assert evaluate_design({**task, field: boundary}, design, base_verifier)["all_pass"], field
        assert not evaluate_design({**task, field: rejected}, design, base_verifier)["all_pass"], field
    lower_target = metrics["f_pos"] + len(design["fwd_primer"]) + 40
    upper_target = reverse_start - 40
    for allowed, rejected in ((lower_target, lower_target - 1), (upper_target, upper_target + 1)):
        assert evaluate_design({**task, "target_pos": allowed}, design, base_verifier)["all_pass"]
        assert not evaluate_design({**task, "target_pos": rejected}, design, base_verifier)["all_pass"]
    background = [*task["background_seqs"], design["fwd_primer"][-16:]]
    blocked = evaluate_design({**task, "background_seqs": background}, design, base_verifier)
    assert not blocked["all_pass"] and "fwd_offtarget_3p16_match" in blocked["failed_checks"]
    for invalid in ({}, {"fwd_primer": "A" * 17, "rev_primer": design["rev_primer"]}, None):
        assert not evaluate_design(task, invalid, base_verifier)["all_pass"]
    return 12


def selftest(build_base_task, base_verifier, n_seeds: int = 20, seed_offset: int = 28000) -> dict:
    """Check unchanged constraints, independent feasibility and core-verifier boundaries."""
    if n_seeds < 20 or seed_offset < 5000 or seed_offset + n_seeds > 30000:
        raise ValueError("selftest requires at least twenty seeds within 5000–29999")
    checked = 0
    boundary_checks = 0
    for difficulty in (1, 2, 3):
        for seed in range(seed_offset, seed_offset + n_seeds):
            base_task = build_base_task("pcr_primer_design", difficulty, seed)
            task = build_task(base_task, seed)
            assert task == build_task(build_base_task("pcr_primer_design", difficulty, seed), seed)
            for name, value in base_task.items():
                if name not in ("task_id", "env_name", "prompt"):
                    assert task[name] == value, name
            assert "inspect_target" not in task["prompt"] and "budget 6" not in task["prompt"]
            task = json.loads(json.dumps(task))
            design = solve_reference(task)
            base_result = base_verifier(base_task, design)
            assert base_result["all_pass"]
            assert evaluate_design(task, design, base_verifier) == base_result
            if seed == seed_offset:
                boundary_checks += _verify_boundaries(task, design, base_verifier)
            checked += 1
    return {"family": ENV_NAME, "checked": checked, "boundary_checks": boundary_checks, "all_pass": True}
