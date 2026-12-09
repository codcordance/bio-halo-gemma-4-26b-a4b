# Stage 4 Curriculum & OPSD Knowledge-Injection Package (`V4`)

Prepared to close the exact two OOD gaps diagnosed after our Stage 3 `@step-55` evaluations while actively preserving all Stage 3 gains (`BioLab 63.0%`, `MolBio 53.7%`, `RetroGen 83.3%`, `RetroBench-150 21.3%`):

1. **BixBench OOD (`34.6%` Base vs `33.2%` `@step-55`)** → caused by a tool-interface mismatch (`run_shell` vs Jupyter `edit_cell`/`list_workdir`/`submit_answer`), guided README SOPs vs messy zero-README data, and empty `submit_answer=""` drops.
2. **LAB-Bench OOD (`37.95%` Base → `40.21%` `@step-30` / `38.97%` `@step-55`)** → caused by 100% tool-based RL rollouts vs LAB-Bench's 100% zero-tool text reasoning (`SeqQA`, `CloningScenarios`, `ProtocolQA`) and biomedical factual knowledge (`DbQA`, `LitQA2`).
3. **RetroBench-150 OOD (`2.0% → 21.3%`)** → official test set has 0 one-step targets and 86 two-to-four-step targets, whereas Stage 3 RL had only 12 multi-step routes.

---

## 1. New Environments Added to `BioChemEnvironment` (`bio_posttrain/training/halo_bio_env.py`)

| Domain | File | Families | Tools | Target Benchmark |
|---|---|---:|---|---|
| **`bix_notebook`** *(new)* | [`biolab_bix_messy_v8.py`](../envs/biolab/biolab_bix_messy_v8.py) + 18 hard BioLab families | 26 | `list_workdir`, `edit_cell(contents, idx)`, `submit_answer(answer)` *(non-empty enforced)* | **Official BixBench v1.5** |
| **`lab_reasoning`** *(new)* | [`lab_reasoning_env.py`](../envs/molbio/lab_reasoning_env.py) | 6 | **None** (zero-tool pure text, `<answer>X</answer>`) | **LAB-Bench** (`SeqQA`, `Cloning`, `Protocol`, `BioStats`) |
| **`retrogen`** *(expanded)* | `hf_jobs_cache/retrogen_v1/` (`task_idx < 180`) | 7 | `inspect_molecule`, `check_stock`, `search_disconnections`, `validate_disconnection`, `emit_route` | **RetroBench-150** (66× 2-step + 58× 3-step hard routes!) |
| **`biolab`** *(retained)* | `biolab_remy_v5..v7`, `open_bix`, `hard_capsules` | 12+ | `run_shell`, `submit_answer` | **BioLab Held-Out** retention |
| **`molbio`** *(retained)* | `molbio_design_modal`, `molbio_remy_v3..v6` | 7 | `run_python`, `evaluate_design`, `submit_design` | **MolBio Held-Out** retention |

### Eight New Zero-README Messy BixBench v8 Capsules (`biolab_bix_messy_v8.py`)
1. `bix_v8_messy_rnaseq_de`: whitespace headers, duplicate gene rows, FAIL QC sample, low-count filter, `log2(CPM+1)`, Welch + BH FDR
2. `bix_v8_survival_logrank`: mixed status strings (`Dead`/`1`/`LIVING`), NA/negative follow-up, dedup, median split, Mantel-Haenszel log-rank χ²
3. `bix_v8_phylo_alignment`: multi-FASTA mixed case + gaps `-` + `N`, pairwise Ts/Tv ratio & parsimony-informative site count
4. `bix_v8_gwas_eqtl_coloc`: mixed `chr` prefix, `NA` p-values, MAF >= 0.01, `P < 5e-8`, `eQTL FDR < 0.05`, `±50 kb` TSS colocalization
5. `bix_v8_scrna_marker_pathway`: doublet/MT/UMI QC, `log1p(CP10k)`, Welch+BH markers, two-sided Fisher exact pathway enrichment (`pathways.gmt`)
6. `bix_v8_flow_gating`: multi-replicate FCS CSVs, debris (`FSC_A`) + singlet (`FSC_A/FSC_H`) gating, double-positive `CD4+ CD25+` fold-change / delta
7. `bix_v8_metagenomics_diversity`: 16S ASV counts + taxonomy, Chloroplast/Mitochondria host removal, natural-log Shannon diversity delta
8. `bix_v8_somatic_tmb_fisher`: somatic MAF dedup + PASS + VAF>=0.05 + nonsynonymous filter + 0-based panel BED TMB ratio

### Six New Zero-Tool LAB-Bench RLVR Families (`lab_reasoning_env.py`)
1. `lab_seq_orf_mutation`: forward & reverse-complement ORFs, codon translation, SNV synonymous/missense/nonsense classification
2. `lab_seq_restriction_digest`: linear & circular plasmid single/double digests with 10 real enzymes (`EcoRI`, `BamHI`, `HindIII`, etc.)
3. `lab_seq_primer_amplicon`: 5'→3' forward + reverse-complement primer binding & exact PCR amplicon length / reverse primer selection
4. `lab_cloning_type2s_gibson`: Golden Gate `BsaI` 4-nt overhangs, internal cut-site traps, and 3-fragment Gibson homology junction debugging
5. `lab_protocol_wetlab_calc`: qPCR `2^(-ΔΔCt)`, ligation insert mass (ng), `C1V1=C2V2` unit conversions, `CFU/µg` transformation efficiency, `RCF`
6. `lab_biostats_genetics`: Hardy-Weinberg carrier frequency, Bayes PPV diagnostic testing, case-control Odds Ratio vs Relative Risk

---

## 2. Two-Stage Training Plan (Ready to Run — NOT Launched Yet)

### Stage 4a — Privileged-Context Self-Distillation / OPSD (Knowledge Injection Without RL Forgetting)
- **Dataset (HF org):** `hackhalogemmabio/halo-ft-gemma-bio-datasets/stage4_opsd_v4/{train,eval}.jsonl`
  - Generated via **Baseten (`deepseek-ai/DeepSeek-V4.1-Flash-Fast`)** + **blind independent cross-verification via Nebius (`openai/gpt-oss-120b`)** across 25 PhD-level biomedical knowledge tracks (`DbQA`, `LitQA2`, `ProtocolQA`, `CloningScenarios`, `BixBench` methods) + exact Python-verified procedural `lab_reasoning` derivations.
  - Strictly audited for **0% contamination** against `futurehouse/BixBench` (205 Qs) and `futurehouse/lab-bench` (1,460 Qs).
- **Recipe:** [`bio_posttrain/recipes/stage4a_opsd_gemma4_26b_ep8.yaml`](../recipes/stage4a_opsd_gemma4_26b_ep8.yaml)
  - Initialized from `hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3@step-55`
  - `sdpg_loss: jensen_shannon` (`sdpg_jsd_beta: 0.5`), `opd_exclude_eos: true`, **`reference_kl_coef: 0.05` (`unnormalized_kl` anchor to `@step-55`)**, `lr: 3e-6`, `1 epoch`.
- **Command:**
  ```bash
  torchrun --nproc_per_node=8 scripts/training/distillation/self_distill.py \
    bio_posttrain/recipes/stage4a_opsd_gemma4_26b_ep8.yaml
  ```

### Stage 4b — Recalibrated 5-Domain Online Environmental GRPO
- **Dataset (HF org):** `hackhalogemmabio/halo-ft-gemma-bio-datasets/stage4_curriculum_v4/{train,eval}.jsonl`
  - **`1,014` train + `50` stratified eval tasks** across **48 unique families** and **5 domains**:
    - `bix_notebook`: `30.6%` (`310` train / `10` eval)
    - `lab_reasoning`: `25.0%` (`254` train / `10` eval)
    - `retrogen`: `22.2%` (`225` train / `10` eval — incl. 66× 2-step + 58× 3-step hard!)
    - `biolab`: `12.3%` (`125` train / `10` eval)
    - `molbio`: `9.9%` (`100` train / `10` eval)
- **Recipe:** [`bio_posttrain/recipes/stage4b_env_grpo_gemma4_26b_v4_ep4.yaml`](../recipes/stage4b_env_grpo_gemma4_26b_v4_ep4.yaml)
- **Command:**
  ```bash
  torchrun --nproc_per_node=4 bio_posttrain/training/run_env_grpo_bio.py \
    bio_posttrain/recipes/stage4b_env_grpo_gemma4_26b_v4_ep4.yaml
  ```
- **Local Verification:**
  ```bash
  python3 bio_posttrain/training/test_stage4_envs.py
  ```
