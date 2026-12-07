"""
ChemOpt-MoLFormer-RL v2: Calibrated Multi-Turn Medicinal Chemistry RL Suite (4 Envs)
powered by 5-head `ibm/MoLFormer-XL-both-10pct` Ensembles + Mahalanobis OOD + Independent Oracle B!

Key v2 upgrade from empirical v1 trajectory analysis:
  - Replaces narrow single-SMARTS calls with `propose_analogs(smiles, strategy)` implementing
    10 broad, always-high-yield medchem strategies (`aza_scan`, `fluoro_scan`, `hydroxy_scan`,
    `cyano_scan`, `acid_zwitterion_scan`, `amide_cap_basic_amine`, `polar_heterocycle_hop`,
    `detox_reactive_groups`, `lipophilicity_trim`, `bbb_polar_trim`) returning RDKit-annotated
    analogs so Gemma 4 can stack 2-3 sequential edits in genuine DMTA cycles!
  - Calibrated difficulty tiers (d=1, 2, 3) with max_turns=14 and assay budget=8.
"""

import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

app = modal.App("chemopt-molformer-rl-v2")
vol = modal.Volume.from_name("bio-rl-molformer-oracles", create_if_missing=False)

chem_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "transformers>=4.53.0",
        "accelerate",
        "rdkit",
        "scikit-learn",
        "pandas",
        "numpy",
        "scipy",
        "requests",
        "joblib",
    )
)

BASE = str(Path(__file__).resolve().parents[1])
L4_COST_PER_SEC = 0.000222

SYSTEM_PROMPT = (
    "You are an expert medicinal chemist running a multi-turn DMTA lead optimization campaign.\n"
    "Tools:\n"
    "1. `inspect_molecule(smiles)`: RDKit descriptors, Tanimoto vs lead, Murcko scaffold, SA, QED, PAINS, medchem alerts.\n"
    "2. `propose_analogs(smiles, strategy)`: apply a medchem strategy to generate up to 6 valid RDKit-annotated analogs "
    "(strategies: `aza_scan`, `fluoro_scan`, `hydroxy_scan`, `cyano_scan`, `acid_zwitterion_scan`, "
    "`amide_cap_basic_amine`, `polar_heterocycle_hop`, `detox_reactive_groups`, `lipophilicity_trim`, `bbb_polar_trim`). "
    "You can chain/stack edits by feeding an improved analog SMILES back into `propose_analogs`, OR design custom SMILES directly!\n"
    "3. `run_admet_assay(smiles)`: measure 5-head MoLFormer-XL ADMET predictions (mean, std, pessimistic bound, OOD z-score) "
    "and exact gate pass/fail status (budget = 8 assays).\n"
    "4. `submit_candidate(smiles, rationale)`: submit your final passing candidate.\n\n"
    "WORKFLOW TIP: Usually 2-3 stacked edits are needed (e.g., `aza_scan` + `amide_cap_basic_amine` or `acid_zwitterion_scan` for hERG; "
    "`detox_reactive_groups` + `aza_scan` for Ames/CYP3A4; `bbb_polar_trim` + `fluoro_scan` for CNS BBB; `aza_scan` or `polar_heterocycle_hop` for Murcko scaffold hop). "
    "As soon as `run_admet_assay` returns `all_pass: true`, immediately call `submit_candidate`!"
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_molecule",
            "description": "Compute RDKit descriptors, Tanimoto vs lead, Murcko scaffold, SA, QED, PAINS, and structural liability alerts.",
            "parameters": {
                "type": "object",
                "properties": {"smiles": {"type": "string"}},
                "required": ["smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_analogs",
            "description": "Apply a medicinal chemistry edit strategy to `smiles` and return up to 6 valid unique analogs with RDKit descriptors.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {"type": "string", "description": "Parent or intermediate SMILES to modify."},
                    "strategy": {
                        "type": "string",
                        "enum": [
                            "aza_scan",
                            "fluoro_scan",
                            "hydroxy_scan",
                            "cyano_scan",
                            "acid_zwitterion_scan",
                            "amide_cap_basic_amine",
                            "polar_heterocycle_hop",
                            "detox_reactive_groups",
                            "lipophilicity_trim",
                            "bbb_polar_trim",
                        ],
                    },
                },
                "required": ["smiles", "strategy"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_admet_assay",
            "description": "Measure 5-head MoLFormer-XL ADMET predictions, Mahalanobis OOD z-score, and exact pass/fail check against all campaign gates (budget: 8 calls).",
            "parameters": {
                "type": "object",
                "properties": {"smiles": {"type": "string"}},
                "required": ["smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_candidate",
            "description": "Submit your final optimized candidate SMILES and finish.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {"type": "string"},
                    "rationale": {"type": "string"},
                },
                "required": ["smiles"],
            },
        },
    },
]

STRATEGY_SMARTS = {
    "aza_scan": [
        "[cH:1]>>[n:1]",
    ],
    "fluoro_scan": [
        "[cH:1]>>[c:1]F",
        "[c:1]Cl>>[c:1]F",
        "[c:1]Br>>[c:1]F",
    ],
    "hydroxy_scan": [
        "[cH:1]>>[c:1]O",
        "[c:1]OC>>[c:1]O",
        "[CH2;R:1]>>[CH:1](O)",
    ],
    "cyano_scan": [
        "[cH:1]>>[c:1]C#N",
        "[c:1]Cl>>[c:1]C#N",
        "[c:1][N+](=O)[O-]>>[c:1]C#N",
    ],
    "acid_zwitterion_scan": [
        "[cH:1]>>[c:1]C(=O)O",
        "[c:1][CH3]>>[c:1]C(=O)O",
        "[cH:1]>>[c:1]C(=O)N",
    ],
    "amide_cap_basic_amine": [
        "[NX3;H1;!$(NC=O);!$(NS=O):1]>>[N:1]C(=O)C",
        "[NX3;H2;!$(NC=O);!$(NS=O):1]>>[NH:1]C(=O)C",
        "[NX3;H0;!$(NC=O);!$(NS=O):1][CH2:2]>>[N:1][C:2](=O)",
        "[NX3;H0;!$(NC=O);!$(NS=O):1][CH3]>>[NH:1]C(=O)C",
    ],
    "polar_heterocycle_hop": [
        "[CH2;R;!$(C=O):1]>>[O:1]",
        "[CH2;R;!$(C=O):1]>>[C:1](=O)",
        "[cH;r6:1]>>[n:1]",
        "[c;r6:1]([cH;r6:2])>>[c:1]([n:2])",
    ],
    "detox_reactive_groups": [
        "[c:1][N+](=O)[O-]>>[c:1]C#N",
        "[c:1][N+](=O)[O-]>>[c:1]C(=O)N",
        "[c:1][N+](=O)[O-]>>[c:1]F",
        "[c:1][NH2]>>[c:1]NC(=O)C",
        "[c:1][NH2]>>[c:1]O",
        "[c:1][NH2]>>[cH:1]",
        "[c:1]Br>>[c:1]F",
        "[c:1]Cl>>[c:1]F",
        "[c:1]I>>[c:1]F",
    ],
    "lipophilicity_trim": [
        "[c:1][CH3]>>[cH:1]",
        "[c:1]Cl>>[cH:1]",
        "[c:1]Br>>[cH:1]",
        "[c:1]OC>>[c:1]O",
        "[cH:1]>>[n:1]",
        "[NX3:1][CH3]>>[NH:1]",
    ],
    "bbb_polar_trim": [
        "[c:1][OH]>>[c:1]OC",
        "[c:1][OH]>>[c:1]F",
        "[C:1](=O)[OH]>>[C:1](=O)N(C)C",
        "[C:1](=O)[NH2]>>[C:1](=O)N(C)C",
        "[c:1][NH2]>>[c:1]N(C)C",
        "[c:1][NH2]>>[c:1]F",
        "[N;H1:1]>>[N:1]C",
        "[C:1][OH]>>[C:1]OC",
        "[C:1][OH]>>[C:1]F",
    ],
}

LIABILITY_SMARTS = {
    "basic_aliphatic_amine": "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(Nc)]",
    "nitro_aromatic": "[c][N+](=O)[O-]",
    "primary_aniline": "[c][NH2]",
    "cyp_binding_azole": "[nX2]1[c,n][c,n][c,n][c,n]1",
    "polycyclic_aromatic": "c1ccc2ccccc2c1",
    "aryl_halide": "[c][Cl,Br,I]",
    "polar_oh_nh2": "[OH,NH2]",
}

# Beam-search strategies per family, ordered by how directly each one attacks that
# campaign's endpoints. Every family the suite exports needs an entry: a missing one left
# `pareto_tri_admet` and `cns_herg_bbb` unfiltered, shipping tasks with no solvability proof.
STRATS_BY_ENV = {
    "leadopt_herg_sol": ["aza_scan", "acid_zwitterion_scan", "amide_cap_basic_amine", "hydroxy_scan", "polar_heterocycle_hop"],
    "cns_bbb_safety": ["bbb_polar_trim", "fluoro_scan", "detox_reactive_groups", "lipophilicity_trim"],
    "detox_ames_cyp3a4": ["detox_reactive_groups", "aza_scan", "lipophilicity_trim", "hydroxy_scan", "acid_zwitterion_scan"],
    "metab_shield_scaffoldhop": ["aza_scan", "polar_heterocycle_hop", "lipophilicity_trim", "hydroxy_scan", "acid_zwitterion_scan"],
    # hERG + CYP3A4 + solubility: zwitterion/polar edits cut hERG and CYP while adding solubility.
    "pareto_tri_admet": ["acid_zwitterion_scan", "aza_scan", "hydroxy_scan", "polar_heterocycle_hop", "lipophilicity_trim"],
    # BBB up, hERG down: trim polarity for permeability, then kill the basic amine driving hERG.
    "cns_herg_bbb": ["bbb_polar_trim", "amide_cap_basic_amine", "fluoro_scan", "aza_scan", "lipophilicity_trim"],
}


MAX_DIFFICULTY = 4


def _headroom_above(lead: dict, difficulty: int) -> int:
    """How many tighter tiers this lead is also witnessed at.

    Measured pass@8 is governed by how much room a lead has above the tier being asked,
    not by the tier's own thresholds: leads witnessed at every tier averaged 6.2/8 while
    leads that stop one tier short averaged 3.6/8. Ordering a cell's candidates by this
    puts the marginal leads first, which is where the GRPO band is.
    """
    return sum(1 for d in range(difficulty + 1, MAX_DIFFICULTY + 1) if lead.get(f"solvable_d{d}"))


def _env_spec(env_name: str, lead: dict, difficulty: int) -> dict:
    if env_name == "leadopt_herg_sol":
        herg_max = {1: 0.55, 2: 0.45, 3: 0.35, 4: 0.30}[difficulty]
        sim_min = {1: 0.30, 2: 0.38, 3: 0.45, 4: 0.50}[difficulty]
        sol_min = round(max(-5.0, lead["solubility_mu"] - {1: 0.8, 2: 0.5, 3: 0.3, 4: 0.15}[difficulty]), 2)
        qed_min = {1: 0.35, 2: 0.42, 3: 0.48, 4: 0.52}[difficulty]
        max_assays = 6 if difficulty >= 4 else 8
        return {
            "env_name": env_name, "difficulty": difficulty, "lead": lead,
            "endpoints": ["herg", "solubility"],
            "sim_min": sim_min, "sim_max": 0.94, "sa_max": 4.8, "qed_min": qed_min, "mw_max": 550.0,
            "require_scaffold_hop": False, "herg_upper_max": herg_max, "sol_lower_min": sol_min,
            "ood_z_max": 3.5, "max_assays": max_assays,
            "prompt": (
                f"Campaign: hERG Cardiotoxicity Detoxification & Solubility Preservation (Difficulty {difficulty}/4)\n"
                f"Starting Lead: `{lead['smiles']}` (MW={lead['mw']}, LogP={lead['logp']}, TPSA={lead['tpsa']}, QED={lead['qed']}, "
                f"MoLFormer hERG={lead['herg_mu']:.3f}, LogS={lead['solubility_mu']:.2f})\n\n"
                f"Design an optimized analog satisfying ALL criteria:\n"
                f"1. RDKit Gates: valid single-component SMILES != lead, Tanimoto in [{sim_min:.2f}, 0.94], SA <= 4.8, QED >= {qed_min:.2f}, 0 PAINS, MW <= 550.\n"
                f"2. MoLFormer-XL Pessimistic Ensemble Targets (OOD z <= 3.5):\n"
                f"   - hERG upper bound (mean + 0.5*std) <= {herg_max:.2f}\n"
                f"   - LogS lower bound (mean - 0.5*std) >= {sol_min:.2f}\n"
                f"Assay budget: {max_assays} calls. Stack 2-3 edits via `propose_analogs` or custom SMILES, assay, and call `submit_candidate`."
            ),
        }
    elif env_name == "cns_bbb_safety":
        bbb_min = {1: 0.55, 2: 0.65, 3: 0.74, 4: 0.82}[difficulty]
        sim_min = {1: 0.30, 2: 0.38, 3: 0.45, 4: 0.52}[difficulty]
        qed_min = {1: 0.38, 2: 0.45, 3: 0.50, 4: 0.56}[difficulty]
        tpsa_max = 78.0 if difficulty >= 4 else 95.0
        max_assays = 6 if difficulty >= 4 else 8
        return {
            "env_name": env_name, "difficulty": difficulty, "lead": lead,
            "endpoints": ["bbb", "ames"],
            "sim_min": sim_min, "sim_max": 0.94, "sa_max": 4.8, "qed_min": qed_min, "mw_max": 480.0,
            "tpsa_max": tpsa_max, "hbd_max": 2 if difficulty >= 4 else 3, "require_scaffold_hop": False,
            "bbb_lower_min": bbb_min, "ames_upper_max": 0.42 if difficulty >= 4 else 0.48, "ood_z_max": 3.5, "max_assays": max_assays,
            "prompt": (
                f"Campaign: CNS Blood-Brain Barrier Penetration & Safety (Difficulty {difficulty}/4)\n"
                f"Starting Lead: `{lead['smiles']}` (MW={lead['mw']}, LogP={lead['logp']}, TPSA={lead['tpsa']}, QED={lead['qed']}, "
                f"MoLFormer BBB={lead['bbb_mu']:.3f}, Ames={lead['ames_mu']:.3f})\n\n"
                f"Design a CNS-penetrant analog satisfying ALL criteria:\n"
                f"1. RDKit & CNS Gates: valid single-component SMILES != lead, Tanimoto in [{sim_min:.2f}, 0.94], SA <= 4.8, QED >= {qed_min:.2f}, 0 PAINS, MW <= 480, TPSA <= {tpsa_max:.0f}, HBD <= {2 if difficulty >= 4 else 3}.\n"
                f"2. MoLFormer-XL Pessimistic Targets (OOD z <= 3.5):\n"
                f"   - BBB lower bound (mean - 0.5*std) >= {bbb_min:.2f}\n"
                f"   - Ames upper bound (mean + 0.5*std) <= {0.42 if difficulty >= 4 else 0.48:.2f}\n"
                f"Assay budget: {max_assays} calls. Trim HBD/TPSA via `bbb_polar_trim` or custom SMILES, assay, and call `submit_candidate`."
            ),
        }
    elif env_name == "detox_ames_cyp3a4":
        ames_max = {1: 0.50, 2: 0.38, 3: 0.28, 4: 0.22}[difficulty]
        cyp_max = {1: 0.52, 2: 0.42, 3: 0.32, 4: 0.26}[difficulty]
        sim_min = {1: 0.30, 2: 0.38, 3: 0.45, 4: 0.50}[difficulty]
        qed_min = {1: 0.36, 2: 0.42, 3: 0.48, 4: 0.52}[difficulty]
        max_assays = 6 if difficulty >= 4 else 8
        return {
            "env_name": env_name, "difficulty": difficulty, "lead": lead,
            "endpoints": ["ames", "cyp3a4"],
            "sim_min": sim_min, "sim_max": 0.94, "sa_max": 4.8, "qed_min": qed_min, "mw_max": 550.0,
            "require_scaffold_hop": False, "ames_upper_max": ames_max, "cyp3a4_upper_max": cyp_max,
            "ood_z_max": 3.5, "max_assays": max_assays,
            "prompt": (
                f"Campaign: Dual Ames Genotoxicity & CYP3A4 DDI Detoxification (Difficulty {difficulty}/4)\n"
                f"Starting Lead: `{lead['smiles']}` (MW={lead['mw']}, LogP={lead['logp']}, TPSA={lead['tpsa']}, QED={lead['qed']}, "
                f"MoLFormer Ames={lead['ames_mu']:.3f}, CYP3A4={lead['cyp3a4_mu']:.3f})\n\n"
                f"Detoxify both Ames mutagenicity and CYP3A4 inhibition:\n"
                f"1. RDKit Gates: valid single-component SMILES != lead, Tanimoto in [{sim_min:.2f}, 0.94], SA <= 4.8, QED >= {qed_min:.2f}, 0 PAINS, MW <= 550.\n"
                f"2. MoLFormer-XL Pessimistic Targets (OOD z <= 3.5):\n"
                f"   - Ames upper bound (mean + 0.5*std) <= {ames_max:.2f}\n"
                f"   - CYP3A4 upper bound (mean + 0.5*std) <= {cyp_max:.2f}\n"
                f"Assay budget: {max_assays} calls. Stack `detox_reactive_groups` + `aza_scan` / `lipophilicity_trim`, assay, and call `submit_candidate`."
            ),
        }
    elif env_name == "metab_shield_scaffoldhop":
        cyp_max = {1: 0.52, 2: 0.42, 3: 0.32, 4: 0.26}[difficulty]
        logp_max = round(lead["logp"] - {1: 0.4, 2: 0.8, 3: 1.2, 4: 1.5}[difficulty], 2)
        sim_min = {1: 0.25, 2: 0.33, 3: 0.40, 4: 0.50}[difficulty]
        qed_min = {1: 0.40, 2: 0.46, 3: 0.52, 4: 0.56}[difficulty]
        herg_max = 0.52 if difficulty >= 4 else 0.60
        max_assays = 6 if difficulty >= 4 else 8
        return {
            "env_name": env_name, "difficulty": difficulty, "lead": lead,
            "endpoints": ["cyp3a4", "herg", "hlm"],
            "sim_min": sim_min, "sim_max": 0.88, "sa_max": 4.8, "qed_min": qed_min, "mw_max": 520.0,
            "logp_max": logp_max, "require_scaffold_hop": True,
            "cyp3a4_upper_max": cyp_max, "herg_upper_max": herg_max, "ood_z_max": 3.5, "max_assays": max_assays,
            "prompt": (
                f"Campaign: Metabolic Shielding & Patent Murcko Scaffold Hop (Difficulty {difficulty}/4)\n"
                f"Starting Lead: `{lead['smiles']}`\n"
                f"Starting Murcko Scaffold (MUST CHANGE): `{lead['scaffold']}`\n"
                f"Profile: MW={lead['mw']}, LogP={lead['logp']}, TPSA={lead['tpsa']}, QED={lead['qed']}, MoLFormer CYP3A4={lead['cyp3a4_mu']:.3f}, hERG={lead['herg_mu']:.3f}.\n\n"
                f"Perform a Murcko scaffold hop while lowering LogP & CYP3A4 liability:\n"
                f"1. RDKit Gates: valid single-component SMILES, Murcko scaffold != `{lead['scaffold']}`, Tanimoto in [{sim_min:.2f}, 0.88], "
                f"LogP <= {logp_max:.2f}, SA <= 4.8, QED >= {qed_min:.2f}, 0 PAINS, MW <= 520.\n"
                f"2. MoLFormer-XL Pessimistic Targets (OOD z <= 3.5):\n"
                f"   - CYP3A4 upper bound (mean + 0.5*std) <= {cyp_max:.2f}\n"
                f"   - hERG upper bound (mean + 0.5*std) <= {herg_max:.2f}\n"
                f"Assay budget: {max_assays} calls. Use `aza_scan` or `polar_heterocycle_hop` to hop the ring core, assay, and call `submit_candidate`."
            ),
        }
    elif env_name == "pareto_tri_admet":
        herg_max = {1: 0.52, 2: 0.44, 3: 0.36, 4: 0.30}[difficulty]
        cyp_max = {1: 0.55, 2: 0.46, 3: 0.38, 4: 0.32}[difficulty]
        sol_min = round(max(-5.0, lead["solubility_mu"] - {1: 0.7, 2: 0.4, 3: 0.2, 4: 0.1}[difficulty]), 2)
        sim_min = {1: 0.32, 2: 0.40, 3: 0.46, 4: 0.50}[difficulty]
        qed_min = {1: 0.40, 2: 0.46, 3: 0.52, 4: 0.56}[difficulty]
        max_assays = 6 if difficulty >= 4 else 7
        return {
            "env_name": env_name, "difficulty": difficulty, "lead": lead,
            "endpoints": ["herg", "solubility", "cyp3a4"],
            "sim_min": sim_min, "sim_max": 0.93, "sa_max": 4.6, "qed_min": qed_min, "mw_max": 520.0,
            "require_scaffold_hop": False, "herg_upper_max": herg_max, "sol_lower_min": sol_min,
            "cyp3a4_upper_max": cyp_max, "ood_z_max": 3.5, "max_assays": max_assays,
            "prompt": (
                f"Campaign: Triple-Objective ADMET Pareto Optimization (hERG + Solubility + CYP3A4, Difficulty {difficulty}/4)\n"
                f"Starting Lead: `{lead['smiles']}` (MW={lead['mw']}, LogP={lead['logp']}, TPSA={lead['tpsa']}, QED={lead['qed']}, "
                f"MoLFormer hERG={lead['herg_mu']:.3f}, LogS={lead['solubility_mu']:.2f}, CYP3A4={lead['cyp3a4_mu']:.3f})\n\n"
                f"Simultaneously optimize THREE MoLFormer-XL ADMET endpoints:\n"
                f"1. RDKit Gates: valid single-component SMILES != lead, Tanimoto in [{sim_min:.2f}, 0.93], SA <= 4.6, QED >= {qed_min:.2f}, 0 PAINS, MW <= 520.\n"
                f"2. MoLFormer-XL Pessimistic Targets (OOD z <= 3.5):\n"
                f"   - hERG upper bound (mean + 0.5*std) <= {herg_max:.2f}\n"
                f"   - LogS lower bound (mean - 0.5*std) >= {sol_min:.2f}\n"
                f"   - CYP3A4 upper bound (mean + 0.5*std) <= {cyp_max:.2f}\n"
                f"Assay budget: {max_assays} calls. Stack edits strategically, assay, and call `submit_candidate`."
            ),
        }
    elif env_name == "cns_herg_bbb":
        bbb_min = {1: 0.58, 2: 0.68, 3: 0.76, 4: 0.82}[difficulty]
        herg_max = {1: 0.54, 2: 0.45, 3: 0.36, 4: 0.30}[difficulty]
        sim_min = {1: 0.30, 2: 0.38, 3: 0.45, 4: 0.50}[difficulty]
        qed_min = {1: 0.42, 2: 0.48, 3: 0.54, 4: 0.58}[difficulty]
        tpsa_max = 78.0 if difficulty >= 4 else 88.0
        hbd_max = 2 if difficulty >= 4 else 3
        max_assays = 6 if difficulty >= 4 else 7
        return {
            "env_name": env_name, "difficulty": difficulty, "lead": lead,
            "endpoints": ["bbb", "herg"],
            "sim_min": sim_min, "sim_max": 0.93, "sa_max": 4.6, "qed_min": qed_min, "mw_max": 480.0,
            "tpsa_max": tpsa_max, "hbd_max": hbd_max, "require_scaffold_hop": False,
            "bbb_lower_min": bbb_min, "herg_upper_max": herg_max, "ood_z_max": 3.5, "max_assays": max_assays,
            "prompt": (
                f"Campaign: CNS Blood-Brain Penetration with Cardiac hERG Safety (Difficulty {difficulty}/4)\n"
                f"Starting Lead: `{lead['smiles']}` (MW={lead['mw']}, LogP={lead['logp']}, TPSA={lead['tpsa']}, QED={lead['qed']}, "
                f"MoLFormer BBB={lead['bbb_mu']:.3f}, hERG={lead['herg_mu']:.3f})\n\n"
                f"Balance lipophilicity/polarity to penetrate the BBB WITHOUT triggering hERG cardiotoxicity:\n"
                f"1. RDKit & CNS Gates: valid single-component SMILES != lead, Tanimoto in [{sim_min:.2f}, 0.93], SA <= 4.6, QED >= {qed_min:.2f}, 0 PAINS, MW <= 480, TPSA <= {tpsa_max:.0f}, HBD <= {hbd_max}.\n"
                f"2. MoLFormer-XL Pessimistic Targets (OOD z <= 3.5):\n"
                f"   - BBB lower bound (mean - 0.5*std) >= {bbb_min:.2f}\n"
                f"   - hERG upper bound (mean + 0.5*std) <= {herg_max:.2f}\n"
                f"Assay budget: {max_assays} calls. Balance CNS permeability vs basicity/lipophilicity, assay, and call `submit_candidate`."
            ),
        }
    raise ValueError(env_name)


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
    elif reasoning_effort and ("modal.run" in base_url or "localhost" in base_url):
        payload["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": reasoning_effort}
    data = json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(5):
        req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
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


@app.cls(
    image=chem_image,
    gpu="L4",
    cpu=2.0,
    memory=8192,
    volumes={"/vol": vol},
    timeout=3600,
    scaledown_window=45,
)
class ChemOptWorkerV2:
    @modal.enter()
    def load_models(self):
        import joblib
        import torch
        import torch.nn as nn
        from rdkit import Chem, RDConfig, RDLogger
        from rdkit.Chem import AllChem, FilterCatalog, rdFingerprintGenerator
        from transformers import AutoModel, AutoTokenizer

        RDLogger.DisableLog("rdApp.*")
        sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if sa_dir not in sys.path:
            sys.path.insert(0, sa_dir)
        try:
            import sascorer
            self.sascorer = sascorer
        except Exception:
            self.sascorer = None

        self.lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        oracles_dir = Path("/vol/oracles_v1")

        mf_path = oracles_dir / "molformer_hf"
        self.tokenizer = AutoTokenizer.from_pretrained(str(mf_path), trust_remote_code=True)
        self.mf_model = AutoModel.from_pretrained(str(mf_path), trust_remote_code=True, deterministic_eval=True)
        self.mf_model.to(self.device).eval()

        class HeadMLP(nn.Module):
            def __init__(self, in_dim: int):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.25),
                    nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.15),
                    nn.Linear(64, 1),
                )
            def forward(self, x):
                return self.net(x).squeeze(-1)

        self.ensembles = {}
        self.oracle_b = {}
        for ep in ["herg", "solubility", "bbb", "ames", "cyp3a4", "hlm"]:
            ckpt = torch.load(oracles_dir / ep / "molformer_ensemble.pt", weights_only=False)
            heads = []
            for st in ckpt["heads"]:
                net = HeadMLP(ckpt["emb_dim"]).to(self.device)
                net.load_state_dict({k: v.to(self.device) for k, v in st.items()})
                net.eval()
                heads.append(net)
            self.ensembles[ep] = {
                "task_type": ckpt["task_type"], "x_mu": ckpt["x_mu"], "x_sd": ckpt["x_sd"],
                "y_mu": ckpt["y_mu"], "y_sd": ckpt["y_sd"], "prec": ckpt["prec"],
                "md_mean": ckpt["md_mean"], "md_std": ckpt["md_std"], "heads": heads,
            }
            self.oracle_b[ep] = joblib.load(oracles_dir / ep / "oracle_b_gbdt.joblib")

        # Pools are versioned so a task calibrated against v2 leads stays reproducible after
        # v3 widened the candidate base and added the two previously pool-less families.
        self.lead_pools = {}
        self.solvable_pools = {}
        for ver, leads_name, solv_name in (
            ("v2", "starting_leads.json", "solvable_leads_v2.json"),
            ("v3", "starting_leads_v3.json", "solvable_leads_v3.json"),
            ("v4", "starting_leads_v4.json", "solvable_leads_v4.json"),
        ):
            leads_p = oracles_dir / leads_name
            if not leads_p.exists():
                continue
            self.lead_pools[ver] = json.loads(leads_p.read_text())
            solv_p = oracles_dir / solv_name
            self.solvable_pools[ver] = json.loads(solv_p.read_text()) if solv_p.exists() else {}
        self.mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
        self.fp2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

        pains_params = FilterCatalog.FilterCatalogParams()
        pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        self.pains = FilterCatalog.FilterCatalog(pains_params)

        self.strat_rxns = {k: [AllChem.ReactionFromSmarts(sm) for sm in sm_list] for k, sm_list in STRATEGY_SMARTS.items()}
        self.alert_mols = {k: Chem.MolFromSmarts(v) for k, v in LIABILITY_SMARTS.items()}
        self._emb_cache = {}
        print("[ChemOptWorkerV2] Loaded MoLFormer-XL + 6x5 ensembles + 6 OracleB GBDTs.", flush=True)

    def _sa_score(self, mol) -> float:
        if self.sascorer is not None:
            try:
                return float(self.sascorer.calculateScore(mol))
            except Exception:
                pass
        from rdkit.Chem import Descriptors
        return min(9.0, 1.5 + 0.12 * Descriptors.RingCount(mol) + 0.04 * Descriptors.NumRotatableBonds(mol))

    def _rdkit_profile(self, smiles: str, lead_smiles: str, lead_fp) -> dict:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import Descriptors, QED
        from rdkit.Chem.Scaffolds import MurckoScaffold

        if not smiles or not isinstance(smiles, str):
            return {"valid": False, "error": "Empty SMILES"}
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return {"valid": False, "error": f"Invalid SMILES: {smiles}"}
        csmi = Chem.MolToSmiles(mol, canonical=True)
        fp = self.fp2048.GetFingerprint(mol)
        sim = float(DataStructs.TanimotoSimilarity(fp, lead_fp))
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        alerts = [name for name, pat in self.alert_mols.items() if pat is not None and mol.HasSubstructMatch(pat)]
        return {
            "valid": True, "canonical_smiles": csmi, "single_component": ("." not in csmi),
            "is_same_as_lead": (csmi == lead_smiles), "tanimoto_vs_lead": round(sim, 4),
            "murcko_scaffold": scaf, "mw": round(float(Descriptors.MolWt(mol)), 2),
            "logp": round(float(Descriptors.MolLogP(mol)), 2), "tpsa": round(float(Descriptors.TPSA(mol)), 2),
            "hbd": int(Descriptors.NumHDonors(mol)), "hba": int(Descriptors.NumHAcceptors(mol)),
            "heavy_atoms": int(mol.GetNumHeavyAtoms()), "qed": round(float(QED.qed(mol)), 4),
            "sa_score": round(self._sa_score(mol), 3), "pains_alert": bool(self.pains.HasMatch(mol)),
            "medchem_alerts": alerts,
        }

    def _propose_analogs(self, smiles: str, strategy: str, lead_smiles: str, lead_scaf: str, lead_fp) -> dict:
        from rdkit import Chem
        rxns = self.strat_rxns.get(strategy.strip())
        if not rxns:
            return {"error": f"Unknown strategy '{strategy}'. Available: {sorted(STRATEGY_SMARTS.keys())}"}
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return {"error": f"Invalid input SMILES: {smiles}"}
        in_csmi = Chem.MolToSmiles(mol, canonical=True)
        prods = {}
        for rxn in rxns:
            try:
                ps = rxn.RunReactants((mol,))
            except Exception:
                continue
            for tup in ps:
                p = tup[0]
                try:
                    Chem.SanitizeMol(p)
                    cs = Chem.MolToSmiles(p, canonical=True)
                    if "." in cs or cs == in_csmi or cs == lead_smiles or cs in prods:
                        continue
                    prof = self._rdkit_profile(cs, lead_smiles, lead_fp)
                    if prof["valid"] and not prof["pains_alert"] and prof["sa_score"] <= 5.2 and prof["mw"] <= 560:
                        prods[cs] = {
                            "smiles": cs,
                            "tanimoto": prof["tanimoto_vs_lead"],
                            "logp": prof["logp"],
                            "tpsa": prof["tpsa"],
                            "hbd": prof["hbd"],
                            "qed": prof["qed"],
                            "sa": prof["sa_score"],
                            "scaffold_changed": (prof["murcko_scaffold"] != lead_scaf),
                        }
                except Exception:
                    continue
        # Rank analogs by QED descending and return up to 6 diverse ones
        ranked = sorted(prods.values(), key=lambda x: (x["qed"] - 0.1 * x["sa"]), reverse=True)[:6]
        return {"strategy": strategy, "n_analogs": len(ranked), "analogs": ranked}

    def _predict_admet(self, csmi: str, endpoints: list[str], include_oracle_b: bool = False) -> dict:
        import numpy as np
        import torch
        from rdkit import Chem
        from rdkit.Chem import Descriptors, QED

        with self.lock:
            emb = self._emb_cache.get(csmi)
            if emb is None:
                enc = self.tokenizer([csmi], padding=True, truncation=True, max_length=202, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = self.mf_model(**enc)
                        emb = out.pooler_output[0].float().cpu().numpy()
                if len(self._emb_cache) < 20000:
                    self._emb_cache[csmi] = emb

            res = {}
            for ep in endpoints:
                e = self.ensembles[ep]
                xn = (emb[None, :] - e["x_mu"]) / e["x_sd"]
                md = float(math.sqrt(max(0.0, float((xn @ e["prec"] @ xn.T)[0, 0]))))
                ood_z = (md - e["md_mean"]) / e["md_std"]
                xt = torch.tensor(xn, dtype=torch.float32, device=self.device)
                ps = []
                with torch.no_grad():
                    for net in e["heads"]:
                        v = float(net(xt).item())
                        if e["task_type"] == "classification":
                            v = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, v))))
                        else:
                            v = v * e["y_sd"] + e["y_mu"]
                        ps.append(v)
                mu, sd = float(np.mean(ps)), float(np.std(ps))
                res[ep] = {"mean": round(mu, 4), "std": round(sd, 4), "upper": round(mu + 0.5 * sd, 4), "lower": round(mu - 0.5 * sd, 4), "ood_z": round(ood_z, 3)}

        if include_oracle_b:
            mol = Chem.MolFromSmiles(csmi)
            arr = np.zeros((1, 1024 + 8), dtype=np.float32)
            arr[0, :1024] = self.mfpgen.GetFingerprintAsNumPy(mol)
            arr[0, 1024] = Descriptors.MolWt(mol) / 500.0
            arr[0, 1025] = Descriptors.MolLogP(mol) / 5.0
            arr[0, 1026] = Descriptors.TPSA(mol) / 150.0
            arr[0, 1027] = Descriptors.NumHDonors(mol) / 5.0
            arr[0, 1028] = Descriptors.NumHAcceptors(mol) / 10.0
            arr[0, 1029] = Descriptors.NumRotatableBonds(mol) / 10.0
            arr[0, 1030] = Descriptors.RingCount(mol) / 5.0
            arr[0, 1031] = QED.qed(mol)
            for ep in endpoints:
                ob = self.oracle_b[ep]
                val = float(ob.predict_proba(arr)[0, 1]) if self.ensembles[ep]["task_type"] == "classification" else float(ob.predict(arr)[0])
                res[ep]["oracle_b"] = round(val, 4)
        return res

    def _evaluate_candidate(self, smiles: str, spec: dict, lead_fp, include_oracle_b: bool = False) -> dict:
        lead = spec["lead"]
        prof = self._rdkit_profile(smiles, lead["smiles"], lead_fp)
        if not prof["valid"]:
            return {"valid": False, "all_pass": False, "rdkit_pass": False, "admet_pass": False, "failed_checks": [prof["error"]], "profile": prof}

        failed_rdkit = []
        if not prof["single_component"]:
            failed_rdkit.append("must_be_single_component")
        if prof["is_same_as_lead"]:
            failed_rdkit.append("identical_to_lead")
        if prof["heavy_atoms"] < 12:
            failed_rdkit.append("heavy_atoms<12")
        if not (spec["sim_min"] <= prof["tanimoto_vs_lead"] <= spec["sim_max"]):
            failed_rdkit.append(f"tanimoto={prof['tanimoto_vs_lead']}_outside_[{spec['sim_min']},{spec['sim_max']}]")
        if prof["sa_score"] > spec["sa_max"]:
            failed_rdkit.append(f"sa={prof['sa_score']}>{spec['sa_max']}")
        if prof["qed"] < spec["qed_min"]:
            failed_rdkit.append(f"qed={prof['qed']}<{spec['qed_min']}")
        if prof["pains_alert"]:
            failed_rdkit.append("pains_alert")
        if prof["mw"] > spec["mw_max"]:
            failed_rdkit.append(f"mw={prof['mw']}>{spec['mw_max']}")
        if "tpsa_max" in spec and prof["tpsa"] > spec["tpsa_max"]:
            failed_rdkit.append(f"tpsa={prof['tpsa']}>{spec['tpsa_max']}")
        if "hbd_max" in spec and prof["hbd"] > spec["hbd_max"]:
            failed_rdkit.append(f"hbd={prof['hbd']}>{spec['hbd_max']}")
        if "logp_max" in spec and prof["logp"] > spec["logp_max"]:
            failed_rdkit.append(f"logp={prof['logp']}>{spec['logp_max']}")
        if spec.get("require_scaffold_hop") and prof["murcko_scaffold"] == lead["scaffold"]:
            failed_rdkit.append("scaffold_unchanged_must_hop")

        admet = self._predict_admet(prof["canonical_smiles"], spec["endpoints"], include_oracle_b=include_oracle_b)
        failed_admet = []
        for ep, vals in admet.items():
            if vals["ood_z"] > spec["ood_z_max"]:
                failed_admet.append(f"{ep}_ood_z={vals['ood_z']}>{spec['ood_z_max']}")
        if "herg_upper_max" in spec and admet["herg"]["upper"] > spec["herg_upper_max"]:
            failed_admet.append(f"herg_upper={admet['herg']['upper']}>{spec['herg_upper_max']}")
        if "sol_lower_min" in spec and admet["solubility"]["lower"] < spec["sol_lower_min"]:
            failed_admet.append(f"sol_lower={admet['solubility']['lower']}<{spec['sol_lower_min']}")
        if "bbb_lower_min" in spec and admet["bbb"]["lower"] < spec["bbb_lower_min"]:
            failed_admet.append(f"bbb_lower={admet['bbb']['lower']}<{spec['bbb_lower_min']}")
        if "ames_upper_max" in spec and admet["ames"]["upper"] > spec["ames_upper_max"]:
            failed_admet.append(f"ames_upper={admet['ames']['upper']}>{spec['ames_upper_max']}")
        if "cyp3a4_upper_max" in spec and admet["cyp3a4"]["upper"] > spec["cyp3a4_upper_max"]:
            failed_admet.append(f"cyp3a4_upper={admet['cyp3a4']['upper']}>{spec['cyp3a4_upper_max']}")

        rdkit_pass = (len(failed_rdkit) == 0)
        admet_pass = (len(failed_admet) == 0)
        all_pass = rdkit_pass and admet_pass

        oracle_b_agrees = None
        if include_oracle_b and all_pass:
            ob_ok = True
            if "herg_upper_max" in spec and admet["herg"]["oracle_b"] > spec["herg_upper_max"] + 0.15:
                ob_ok = False
            if "sol_lower_min" in spec and admet["solubility"]["oracle_b"] < spec["sol_lower_min"] - 0.6:
                ob_ok = False
            if "bbb_lower_min" in spec and admet["bbb"]["oracle_b"] < spec["bbb_lower_min"] - 0.15:
                ob_ok = False
            if "ames_upper_max" in spec and admet["ames"]["oracle_b"] > spec["ames_upper_max"] + 0.15:
                ob_ok = False
            if "cyp3a4_upper_max" in spec and admet["cyp3a4"]["oracle_b"] > spec["cyp3a4_upper_max"] + 0.15:
                ob_ok = False
            oracle_b_agrees = ob_ok

        return {
            "valid": True, "rdkit_pass": rdkit_pass, "admet_pass": admet_pass, "all_pass": all_pass,
            "failed_checks": failed_rdkit + failed_admet, "profile": prof, "admet": admet, "oracle_b_agrees": oracle_b_agrees,
        }

    def _witness_difficulties(self, smiles: str, specs: dict[int, dict], lead_fp) -> tuple[set[int], int]:
        """Difficulties `smiles` satisfies, and its closest-miss distance over all of them.

        Each tier is checked on its own spec rather than inferred from a neighbouring one,
        so a witness always proves the gates of the difficulty it is recorded against.
        """
        passed = set()
        best_miss = 10**6
        for d, spec in specs.items():
            ev = self._evaluate_candidate(smiles, spec, lead_fp, include_oracle_b=False)
            if ev["all_pass"]:
                passed.add(d)
            else:
                best_miss = min(best_miss, len(ev["failed_checks"]))
        return passed, best_miss

    @modal.method()
    def filter_solvable_one_env(
        self,
        env_name: str,
        difficulties: list[int],
        lead_offset: int = 0,
        max_leads: int = 200,
        pool_version: str = "v3",
    ) -> tuple[str, list[dict], dict]:
        """2-hop beam search proving a witness at EVERY difficulty that will be exported.

        A lead is kept once the easiest requested tier is witnessed; `solvable_d{d}` and
        `witness_d{d}` record each tier separately, so `export_task_pool` never ships a
        difficulty whose gates no molecule was shown to meet.
        """
        from rdkit import Chem

        strats = STRATS_BY_ENV[env_name]
        pool = self.lead_pools[pool_version][env_name]
        window = pool[lead_offset : lead_offset + max_leads]
        diffs = sorted(difficulties)
        kept = []

        for lead in window:
            lead_fp = self.fp2048.GetFingerprint(Chem.MolFromSmiles(lead["smiles"]))
            specs = {d: _env_spec(env_name, lead, d) for d in diffs}
            witnesses: dict[int, str] = {}
            scored: list[tuple[int, str]] = []

            hop1 = set()
            for st in strats:
                res = self._propose_analogs(lead["smiles"], st, lead["smiles"], lead["scaffold"], lead_fp)
                for a in res.get("analogs", [])[:3]:
                    hop1.add(a["smiles"])
            for sm in list(hop1)[:12]:
                passed, miss = self._witness_difficulties(sm, specs, lead_fp)
                for d in passed:
                    witnesses.setdefault(d, sm)
                scored.append((miss, sm))

            if len(witnesses) < len(diffs):
                scored.sort(key=lambda x: x[0])
                hop2 = set()
                for _, s1 in scored[:2]:
                    for st in strats[:3]:
                        res2 = self._propose_analogs(s1, st, lead["smiles"], lead["scaffold"], lead_fp)
                        for a in res2.get("analogs", [])[:3]:
                            hop2.add(a["smiles"])
                for sm in list(hop2)[:12]:
                    passed, _ = self._witness_difficulties(sm, specs, lead_fp)
                    for d in passed:
                        witnesses.setdefault(d, sm)
                    if len(witnesses) == len(diffs):
                        break

            if diffs[0] in witnesses:
                rec = dict(lead)
                for d in diffs:
                    rec[f"solvable_d{d}"] = d in witnesses
                    rec[f"witness_d{d}"] = witnesses.get(d)
                kept.append(rec)

        # Returned in scan order; the caller merges shards and orders the pool once, so
        # pool indices (and therefore every task_id) do not depend on how it was sharded.
        per_d = {f"solvable_d{d}": sum(1 for r in kept if r[f"solvable_d{d}"]) for d in diffs}
        st_rec = {
            "pool_version": pool_version,
            "pool_size": len(pool),
            "lead_offset": lead_offset,
            "scanned": len(window),
            "kept": len(kept),
            **per_d,
            **{f"rate_d{d}": round(per_d[f"solvable_d{d}"] / max(1, len(window)), 3) for d in diffs},
        }
        rates = " | ".join(f"d{d}={per_d[f'solvable_d{d}']:3d}" for d in diffs)
        print(f"[SOLVABLE] {env_name:26s}: scanned={len(window):4d} | {rates}", flush=True)
        return env_name, kept, st_rec

    @modal.method()
    def save_solvable_leads(self, solvable_dict: dict, pool_version: str = "v3") -> bool:
        out_p = Path(f"/vol/oracles_v1/solvable_leads_{pool_version}.json")
        out_p.write_text(json.dumps(solvable_dict, indent=2))
        vol.commit()
        return True

    @modal.method()
    def export_task_pool(
        self,
        env_names: list[str],
        difficulties: list[int],
        leads_per_env: int = 120,
        lead_offset: int = 0,
        lead_window: int = 50,
        leads_skip: int = 0,
        pool_version: str = "v3",
    ) -> list[dict]:
        """Export only (family, difficulty) cells witnessed solvable at that exact difficulty.

        `lead_idx` is absolute within the solvable pool and carries `lead_offset`, so a
        teammate's reserved window addresses distinct molecules instead of wrapping onto
        leads another window already used. `leads_skip` drops that many of each cell's
        most-marginal candidates, so a top-up pass continues the same ordering instead of
        recalibrating the leads an earlier pass already measured.
        """
        out = []
        skipped = []
        for env_name in env_names:
            pool = self.solvable_pools.get(pool_version, {}).get(env_name)
            if not pool:
                raise RuntimeError(
                    f"No solvable leads for {env_name} (pool {pool_version}) — "
                    "run --mode filter_solvable before build_pool."
                )
            for d in difficulties:
                key = f"solvable_d{d}"
                # The reserved range partitions molecules, so it is applied to pool indices
                # first; the marginal-first ordering then picks within this lane's own leads
                # rather than reaching across the window boundary for them.
                sub = [
                    (i, l)
                    for i, l in enumerate(pool)
                    if lead_offset <= i < lead_offset + lead_window and l.get(key)
                ]
                if not sub:
                    skipped.append(
                        f"{env_name}_d{d}(no witness in leads {lead_offset}-{lead_offset + lead_window - 1})"
                    )
                    continue
                sub.sort(key=lambda il: _headroom_above(il[1], d))
                window = sub[leads_skip : leads_skip + leads_per_env]
                for idx, lead in window:
                    spec = _env_spec(env_name, lead, d)
                    out.append({
                        # The pool version belongs in the id: a lead index addresses a
                        # different molecule in each pool, so an id without it names two
                        # distinct tasks and an audit dedups them into one.
                        "task_id": f"{env_name}_{pool_version}_d{d}_L{idx:03d}",
                        "env_suite": "chemopt_molformer_v2",
                        "family": env_name,
                        "difficulty": d,
                        "lead_idx": idx,
                        "pool_version": pool_version,
                        "lead_smiles": lead["smiles"],
                        "witness_smiles": lead.get(f"witness_d{d}"),
                        "prompt": spec["prompt"],
                        "targets": {k: v for k, v in spec.items() if k not in ("prompt", "lead")},
                    })
        if skipped:
            print(f"[EXPORT] no witness at difficulty, cells skipped: {', '.join(skipped)}", flush=True)
        return out

    @modal.method()
    def run_task_rollouts(
        self,
        env_name: str,
        difficulty: int,
        lead_idx: int,
        n_rollouts: int,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.7,
        max_turns: int = 14,
        reasoning_effort: str = "low",
        pool_version: str = "v3",
    ) -> dict:
        import concurrent.futures
        from rdkit import Chem

        t0 = time.time()
        pool = self.solvable_pools.get(pool_version, {}).get(env_name)
        if not pool:
            raise RuntimeError(
                f"No solvable leads for {env_name} (pool {pool_version}) — run --mode filter_solvable first."
            )
        if lead_idx >= len(pool):
            raise IndexError(
                f"lead_idx {lead_idx} outside {env_name} solvable pool of {len(pool)} "
                f"(pool {pool_version}); wrapping would recalibrate a lead another window owns."
            )
        lead = pool[lead_idx]
        if not lead.get(f"solvable_d{difficulty}"):
            raise RuntimeError(
                f"{env_name} lead {lead_idx} has no witness at difficulty {difficulty} — "
                "re-run filter_solvable over the difficulties being calibrated."
            )
        spec = _env_spec(env_name, lead, difficulty)
        lead_mol = Chem.MolFromSmiles(lead["smiles"])
        lead_fp = self.fp2048.GetFingerprint(lead_mol)
        task_id = f"{env_name}_d{difficulty}_L{lead_idx:03d}"

        def one_rollout(r_idx: int) -> dict:
            r_start = time.time()
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": spec["prompt"]},
            ]
            halo_messages = list(messages)
            assays_used = 0
            tool_calls_total = 0
            submitted_smiles = ""
            finish_reason = "max_turns"
            turns = 0
            prompt_tokens = completion_tokens = reasoning_tokens = 0
            api_cost = 0.0
            err_msg = None

            try:
                for turn in range(1, max_turns + 1):
                    turns = turn
                    if turn == max_turns:
                        nudge = {"role": "user", "content": "FINAL TURN: Call `submit_candidate` right now with your best analog SMILES."}
                        messages.append(nudge)
                        halo_messages.append(nudge)
                    body = _chat_completion(base_url, api_key, model, messages, TOOLS, temperature, 2400, reasoning_effort)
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
                        nudge = {"role": "user", "content": "Call `propose_analogs`, `run_admet_assay`, or `submit_candidate`."}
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
                        tool_calls_total += 1
                        if fn == "inspect_molecule":
                            out_obj = self._rdkit_profile(str(args.get("smiles", "")), lead["smiles"], lead_fp)
                        elif fn == "propose_analogs":
                            out_obj = self._propose_analogs(str(args.get("smiles", "")), str(args.get("strategy", "")), lead["smiles"], lead["scaffold"], lead_fp)
                        elif fn == "run_admet_assay":
                            if assays_used >= spec["max_assays"]:
                                out_obj = {"error": f"Assay budget exhausted ({spec['max_assays']}/{spec['max_assays']}). Call submit_candidate."}
                            else:
                                assays_used += 1
                                ev = self._evaluate_candidate(str(args.get("smiles", "")), spec, lead_fp, include_oracle_b=False)
                                ev["assays_remaining"] = spec["max_assays"] - assays_used
                                out_obj = ev
                        elif fn == "submit_candidate":
                            submitted_smiles = str(args.get("smiles", "")).strip()
                            finish_reason = "submit_candidate"
                            tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"status": "submitted", "smiles": submitted_smiles})}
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

            ev_final = self._evaluate_candidate(submitted_smiles, spec, lead_fp, include_oracle_b=True)
            grade = 1 if (finish_reason == "submit_candidate" and ev_final.get("all_pass")) else 0
            if grade == 1:
                eff = max(0.0, 1.0 - (assays_used - 1) / max(1, spec["max_assays"]))
                ob_bonus = 0.10 if ev_final.get("oracle_b_agrees") else 0.0
                reward = round(0.70 + 0.20 * eff + ob_bonus, 4)
            else:
                reward = round((0.10 if (ev_final.get("valid") and not ev_final.get("profile", {}).get("is_same_as_lead", True)) else 0.0) + (0.15 if ev_final.get("rdkit_pass") else 0.0), 4)

            return {
                "task_id": task_id, "env_suite": "chemopt_molformer_v2", "rollout_idx": r_idx,
                "family": env_name, "difficulty": difficulty, "lead_idx": lead_idx,
                "lead_smiles": lead["smiles"], "submitted_smiles": submitted_smiles,
                "provider": provider, "model": model, "grade": grade, "reward": reward,
                "rdkit_pass": ev_final.get("rdkit_pass", False), "admet_pass": ev_final.get("admet_pass", False),
                "oracle_b_agrees": ev_final.get("oracle_b_agrees"), "failed_checks": ev_final.get("failed_checks", []),
                "final_admet": ev_final.get("admet", {}), "finish_reason": finish_reason,
                "turns": turns, "assays_used": assays_used, "tool_calls": tool_calls_total,
                "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "reasoning_tokens": reasoning_tokens,
                "api_cost": api_cost, "elapsed_sec": round(time.time() - r_start, 2), "error": err_msg,
                "messages": halo_messages, "tools": TOOLS,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, n_rollouts)) as ex:
            rollouts = list(ex.map(one_rollout, range(n_rollouts)))

        c_sec = round(time.time() - t0, 2)
        n_pass = sum(r["grade"] for r in rollouts)
        ob_agree = [r["oracle_b_agrees"] for r in rollouts if r["grade"] == 1 and r["oracle_b_agrees"] is not None]
        pr = n_pass / max(1, len(rollouts))
        return {
            "task_id": task_id, "env_suite": "chemopt_molformer_v2", "family": env_name,
            "difficulty": difficulty, "lead_idx": lead_idx, "lead_smiles": lead["smiles"],
            "pool_version": pool_version, "witness_smiles": lead.get(f"witness_d{difficulty}"),
            "n_rollouts": len(rollouts), "n_pass": n_pass, "pass_rate": round(pr, 4),
            "oracle_b_agree_rate": round(sum(ob_agree) / len(ob_agree), 4) if ob_agree else None,
            "in_grpo_band": (2 <= n_pass <= 6) if n_rollouts == 8 else (0.15 <= pr <= 0.85),
            "container_sec": c_sec, "est_modal_usd": round(c_sec * L4_COST_PER_SEC, 5),
            "total_api_cost": round(sum(r["api_cost"] for r in rollouts), 5), "rollouts": rollouts,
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
    envs: str = ",".join(STRATS_BY_ENV),
    difficulties: str = "1,2",
    leads_per_cell: int = 2,
    leads_skip_per_cell: int = 0,
    lead_offset: int = 0,
    lead_window: int = 50,
    max_leads: int = 200,
    shard_size: int = 100,
    pool_version: str = "v3",
    n_rollouts: int = 8,
    temperature: float = 0.7,
    max_turns: int = 14,
    reasoning_effort: str = "low",
    concurrency: int = 4,
    tag: str = "chem_v2_calib",
):
    out_dir = Path(f"{BASE}/chemopt/runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    worker = ChemOptWorkerV2()
    env_list = [e.strip() for e in envs.split(",") if e.strip()]
    diff_list = [int(x.strip()) for x in difficulties.split(",") if x.strip()]

    if mode == "filter_solvable":
        # Shard each family's lead scan so the beam search over every requested difficulty
        # fits the container timeout and the families run concurrently.
        handles = []
        for e in env_list:
            for off in range(0, max_leads, shard_size):
                handles.append(
                    (e, off, worker.filter_solvable_one_env.spawn(e, diff_list, off, shard_size, pool_version))
                )
        shards: dict[str, list] = {e: [] for e in env_list}
        scanned: dict[str, int] = dict.fromkeys(env_list, 0)
        for ename, off, h in handles:
            _, kept, srec = h.get()
            shards[ename].append((off, kept))
            scanned[ename] += srec["scanned"]

        solvable = {}
        st = {}
        for e in env_list:
            # Scan order, deliberately not ranked by tiers witnessed: pool index is what the
            # reserved per-teammate ranges partition, so ordering it by solvability would put
            # every easy lead in the low indices and hand one lane the whole easy end.
            merged = [r for _, kept in sorted(shards[e], key=lambda x: x[0]) for r in kept]
            solvable[e] = merged
            per_d = {f"solvable_d{d}": sum(1 for r in merged if r[f"solvable_d{d}"]) for d in diff_list}
            st[e] = {
                "pool_version": pool_version,
                "scanned": scanned[e],
                "kept": len(merged),
                **per_d,
                **{f"rate_d{d}": round(per_d[f"solvable_d{d}"] / max(1, scanned[e]), 3) for d in diff_list},
            }
        worker.save_solvable_leads.remote(solvable, pool_version)
        stats_p = out_dir.parent / f"solvable_leads_stats_{pool_version}.json"
        stats_p.write_text(json.dumps(st, indent=2))
        print("Solvable lead stats:\n" + json.dumps(st, indent=2), flush=True)
        return

    if mode == "build_pool":
        tasks = worker.export_task_pool.remote(
            env_list, diff_list, leads_per_env=leads_per_cell, lead_offset=lead_offset,
            lead_window=lead_window, leads_skip=leads_skip_per_cell, pool_version=pool_version
        )
        p = out_dir / f"chemopt_v2_task_pool_{tag}.jsonl"
        with open(p, "w") as fp:
            for t in tasks:
                fp.write(json.dumps(t) + "\n")
        print(f"Exported {len(tasks)} ChemOpt-MoLFormer v2 RL tasks -> {p}", flush=True)
        return

    env = _load_env()
    if provider == "openrouter":
        base_url = "https://openrouter.ai/api/v1"
        api_key = env["OPENROUTER_API_KEY"]
    elif provider == "nebius":
        base_url = "https://api.tokenfactory.nebius.com/v1"
        api_key = env["NEBIUS_API_KEY"]
    elif provider.startswith("http://") or provider.startswith("https://"):
        base_url = provider.rstrip("/")
        api_key = env.get("MODAL_VLLM_API_KEY", "gemma4-modal-key")
    else:
        raise ValueError(provider)

    # Calibrate exactly the tasks the pool exports, rather than re-deriving lead indices:
    # the pool orders each cell's candidates by headroom, and a second ordering here would
    # calibrate different molecules than the ones that ship.
    tasks = worker.export_task_pool.remote(
        env_list, diff_list, leads_per_env=leads_per_cell, lead_offset=lead_offset,
        lead_window=lead_window, leads_skip=leads_skip_per_cell, pool_version=pool_version
    )
    specs = [(t["family"], t["difficulty"], t["lead_idx"]) for t in tasks]

    summary_path = out_dir / f"chemopt_{tag}_summary.jsonl"
    traces_path = out_dir / f"chemopt_{tag}_trajectories.jsonl"
    sft_path = out_dir / f"chemopt_{tag}_winning_sft.jsonl"

    print(f"Running ChemOpt-MoLFormer v2 [{tag}]: {len(specs)} tasks x {n_rollouts} = {len(specs)*n_rollouts} rollouts | {provider} {model}", flush=True)
    tot_modal = tot_api = 0.0
    tot_pass = tot_roll = in_band = win_sft = 0

    for i in range(0, len(specs), concurrency):
        wave = specs[i : i + concurrency]
        handles = [
            (
                sp,
                worker.run_task_rollouts.spawn(
                    env_name=sp[0], difficulty=sp[1], lead_idx=sp[2],
                    n_rollouts=n_rollouts, provider=provider, base_url=base_url, api_key=api_key,
                    model=model, temperature=temperature, max_turns=max_turns, reasoning_effort=reasoning_effort,
                    pool_version=pool_version,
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
                    if r["grade"] == 1 and r["finish_reason"] == "submit_candidate":
                        fw.write(json.dumps({
                            "task_id": r["task_id"], "env_suite": "chemopt_molformer_v2",
                            "family": r["family"], "difficulty": r["difficulty"],
                            "model": r["model"], "provider": r["provider"],
                            "reward": r["reward"], "turns": r["turns"],
                            "oracle_b_agrees": r["oracle_b_agrees"],
                            "prompt": r["messages"], "tools": r["tools"],
                        }) + "\n")
                        win_sft += 1
            bt = "SWEET_SPOT" if res["in_grpo_band"] else ("TOO_HARD" if res["n_pass"] <= 1 else "TOO_EASY")
            ob_s = f"{100*res['oracle_b_agree_rate']:.0f}%" if res["oracle_b_agree_rate"] is not None else "n/a"
            print(
                f"  [{res['task_id']:32s}] pass={res['n_pass']}/{res['n_rollouts']} ({100*res['pass_rate']:5.1f}%) "
                f"[{bt:10s}] OracleB={ob_s:4s} t={res['container_sec']:5.1f}s modal=${res['est_modal_usd']:.4f} api=${res['total_api_cost']:.4f}",
                flush=True,
            )

    print(
        f"\n=== DONE ChemOpt v2 [{tag}]: tasks={len(specs)} | in_4of8_band={in_band}/{len(specs)} | "
        f"rollouts={tot_pass}/{tot_roll} ({100*tot_pass/max(1,tot_roll):.1f}%) | "
        f"winning_sft={win_sft} | Modal=${tot_modal:.4f} | API=${tot_api:.4f} ===",
        flush=True,
    )
