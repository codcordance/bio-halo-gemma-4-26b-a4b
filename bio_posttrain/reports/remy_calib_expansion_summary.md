# Rémy calibration expansion

The verified Halo-template expansion contains 696 new band tasks and 489 new core tasks from 850 valid pass@8 tasks.

OpenRouter produced 44 additional band tasks and 23 core tasks. Its provider-rendered template parity remains unverified.

The expansion status is achieved. 946 tasks have records, 921 have eight verified rollouts, 740 are in 2–6/8, and 512 are in 3–5/8.

The initial phase targeted 150–200 new band tasks and at least 100 new core tasks on `google/gemma-4-26b-a4b-it` with low reasoning effort. The continuation expands the qualified pool until the cumulative Modal estimate reaches the safe $38 shutdown threshold within the $40 cap.

The first phase retained 165 Halo-template band tasks and 114 core tasks. The continuation has added 531 band tasks and 375 core tasks.

The Modal family table adds valid Modal calibrations to historical counts. Before counts have unverified historical provider-template provenance. After counts include those historical values.

| Family | Core before | Modal core new | Core after | Band before | Modal band new | Band after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| biolab_broad::capsule_10x_scrna_mt | 8 | 104 | 112 | 15 | 142 | 157 |
| biolab_broad::capsule_codon_dnds | 3 | 0 | 3 | 11 | 0 | 11 |
| biolab_broad::capsule_gwas_finemap | 14 | 119 | 133 | 15 | 160 | 175 |
| biolab_broad::capsule_phylo_clock | 3 | 0 | 3 | 4 | 0 | 4 |
| biolab_broad::capsule_somatic_vcf_bed | 5 | 0 | 5 | 10 | 0 | 10 |
| biolab_broad::capsule_survival_confounded | 0 | 0 | 0 | 2 | 0 | 2 |
| biolab_broad::clinical_biomarker_ml | 0 | 0 | 0 | 1 | 0 | 1 |
| biolab_broad::crispr_screen_mageck | 1 | 0 | 1 | 2 | 0 | 2 |
| biolab_broad::microbiome_16s_diversity | 0 | 0 | 0 | 1 | 0 | 1 |
| biolab_broad::open_bix_deseq_confounder | 3 | 0 | 3 | 6 | 0 | 6 |
| biolab_broad::open_bix_metab_flux_ratio | 0 | 0 | 0 | 1 | 0 | 1 |
| biolab_broad::open_bix_methyl_clock_age | 0 | 0 | 0 | 1 | 0 | 1 |
| biolab_broad::open_bix_proteo_phospho_kinase | 0 | 0 | 0 | 2 | 0 | 2 |
| biolab_broad::open_bix_sc_pseudotime_corr | 5 | 56 | 61 | 10 | 92 | 102 |
| biolab_broad::phylo_tree_stats | 1 | 0 | 1 | 2 | 0 | 2 |
| biolab_broad::remy_v5_flow_audit | 0 | 6 | 6 | 0 | 12 | 12 |
| biolab_broad::remy_v5_methyl_audit | 0 | 8 | 8 | 0 | 16 | 16 |
| biolab_broad::remy_v6_hic_audit | 0 | 2 | 2 | 0 | 4 | 4 |
| biolab_broad::remy_v6_paired_splicing | 0 | 15 | 15 | 0 | 25 | 25 |
| biolab_broad::vcf_cohort_variants | 9 | 108 | 117 | 9 | 141 | 150 |
| bix_skill::fastq_wgs_qc | 0 | 0 | 0 | 1 | 0 | 1 |
| bix_skill::phylo_tree_stats | 1 | 0 | 1 | 2 | 0 | 2 |
| bix_skill::vcf_cohort_variants | 2 | 0 | 2 | 2 | 0 | 2 |
| molbio_design_v2::amp_peptide_design | 3 | 0 | 3 | 6 | 0 | 6 |
| molbio_design_v2::codon_optimization_cloning | 6 | 18 | 24 | 13 | 27 | 40 |
| molbio_design_v2::crispr_grna_hdr_design | 3 | 0 | 3 | 5 | 0 | 5 |
| molbio_design_v2::gibson_four_fragment_remy_v3 | 0 | 40 | 40 | 0 | 61 | 61 |
| molbio_design_v2::multiplex_pcr_remy_v5 | 0 | 13 | 13 | 0 | 16 | 16 |
| molbio_design_v2::pcr_primer_design | 5 | 0 | 5 | 13 | 0 | 13 |
| molbio_design_v2::pcr_primer_design_remy_v4 | 0 | 0 | 0 | 0 | 0 | 0 |

The combined-provider table includes valid Modal and OpenRouter additions from the initial phase and continuation.

| Family | Core before | Combined core new | Core after | Band before | Combined band new | Band after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| biolab_broad::capsule_10x_scrna_mt | 8 | 109 | 117 | 15 | 148 | 163 |
| biolab_broad::capsule_codon_dnds | 3 | 0 | 3 | 11 | 0 | 11 |
| biolab_broad::capsule_gwas_finemap | 14 | 119 | 133 | 15 | 164 | 179 |
| biolab_broad::capsule_phylo_clock | 3 | 0 | 3 | 4 | 0 | 4 |
| biolab_broad::capsule_somatic_vcf_bed | 5 | 0 | 5 | 10 | 1 | 11 |
| biolab_broad::capsule_survival_confounded | 0 | 0 | 0 | 2 | 0 | 2 |
| biolab_broad::clinical_biomarker_ml | 0 | 0 | 0 | 1 | 0 | 1 |
| biolab_broad::crispr_screen_mageck | 1 | 0 | 1 | 2 | 0 | 2 |
| biolab_broad::microbiome_16s_diversity | 0 | 0 | 0 | 1 | 0 | 1 |
| biolab_broad::open_bix_deseq_confounder | 3 | 0 | 3 | 6 | 0 | 6 |
| biolab_broad::open_bix_metab_flux_ratio | 0 | 0 | 0 | 1 | 0 | 1 |
| biolab_broad::open_bix_methyl_clock_age | 0 | 0 | 0 | 1 | 0 | 1 |
| biolab_broad::open_bix_proteo_phospho_kinase | 0 | 0 | 0 | 2 | 0 | 2 |
| biolab_broad::open_bix_sc_pseudotime_corr | 5 | 61 | 66 | 10 | 99 | 109 |
| biolab_broad::phylo_tree_stats | 1 | 0 | 1 | 2 | 0 | 2 |
| biolab_broad::remy_v5_flow_audit | 0 | 6 | 6 | 0 | 12 | 12 |
| biolab_broad::remy_v5_methyl_audit | 0 | 8 | 8 | 0 | 16 | 16 |
| biolab_broad::remy_v6_hic_audit | 0 | 2 | 2 | 0 | 4 | 4 |
| biolab_broad::remy_v6_paired_splicing | 0 | 15 | 15 | 0 | 25 | 25 |
| biolab_broad::vcf_cohort_variants | 9 | 111 | 120 | 9 | 146 | 155 |
| bix_skill::fastq_wgs_qc | 0 | 0 | 0 | 1 | 0 | 1 |
| bix_skill::phylo_tree_stats | 1 | 0 | 1 | 2 | 0 | 2 |
| bix_skill::vcf_cohort_variants | 2 | 0 | 2 | 2 | 0 | 2 |
| molbio_design_v2::amp_peptide_design | 3 | 0 | 3 | 6 | 0 | 6 |
| molbio_design_v2::codon_optimization_cloning | 6 | 25 | 31 | 13 | 42 | 55 |
| molbio_design_v2::crispr_grna_hdr_design | 3 | 0 | 3 | 5 | 0 | 5 |
| molbio_design_v2::gibson_four_fragment_remy_v3 | 0 | 40 | 40 | 0 | 61 | 61 |
| molbio_design_v2::multiplex_pcr_remy_v5 | 0 | 13 | 13 | 0 | 16 | 16 |
| molbio_design_v2::pcr_primer_design | 5 | 3 | 8 | 13 | 6 | 19 |
| molbio_design_v2::pcr_primer_design_remy_v4 | 0 | 0 | 0 | 0 | 0 | 0 |

OpenRouter usage is $4.625605356 and remaining credit is $0. The initial usage was $0 with $4.50 remaining. Usage beyond the initial credit is $0.125605356.

Completed workers account for an estimated $12.24296 of Modal cost. Recorded H200 runtime is 15450.525656 container seconds. The combined Modal estimate is $36.40430467255716. The container watcher records observed startup and idle intervals. Containers absent from its observations remain unmeasured.

Modal container verification returned 0 active containers at 2026-12-05T14:59:07.796093+00:00.

The BixBench comparison checked 205 reference questions and found 0 exact and 0 heuristic near matches. The heuristic cannot establish semantic disjointness. Fresh tasks cover BioLab and MolBio. RetroEnv test and heldout references were unavailable locally.

Generator errors total 1. Failed generation contributes zero verified tasks. Eight distinct rollout indices are checked, and provider sampling independence remains unverified.

OpenRouter template parity remains unverified. Modal startup evidence and the configured Halo template SHA256 appear in the JSON report. Weight and logit parity were not measured.

| Provider | Verified | Core 3–5/8 | Band 2–6/8 |
| --- | ---: | ---: | ---: |
| modal | 850 | 489 | 696 |
| openrouter | 71 | 23 | 44 |
| unknown | 0 | 0 | 0 |

V6 adds harder derivatives with paired-splicing and comparative Hi-C analysis features. A measured 7/8–8/8 source baseline was unavailable. The reviewed MolBio PCR, AMP, and CRISPR families support further calibration at established difficulties.

PCR V4 is a prompt-contract fix preserving the physical verifier. Its 60 construction cases, 36 boundary groups, and actual-tool contract checks passed.

Multiplex PCR V5 hardens the V4 contract-fix task with two nonoverlapping amplicons, shared four-primer Tm spread, and cross-amplicon suffix constraints. Its source pilot contains 6 early V4 tasks with 2 tasks at 7/8, 4 tasks at 8/8. This small pilot leaves population success rates unmeasured. V5 has 23 paid verified tasks.

Multiplex V5 passed its canonical 60-case selftest, 35 boundary groups, and actual-tool contract checks (`molbio_v5_selftest.json`, `runner_final_checks.json`). Tested generator and runner hashes match the frozen calibration source files.

The remote BioLab runner selftest passed 52/52 families across 9 cases each. V6 mutation checks and source evidence are recorded in the JSON report.

Latest runner selftests, tested source hashes, new-module/server Ruff commands and runner changed-line lint have separate evidence in the JSON report. Whole-file historical runner diagnostics and CPU convention failures are retained with their original scopes.

Pipeline completion requires successful tally and assembly commands plus an exact match to the current verified task count, sorted-key digest, core count and band count. Final post-close secret verification (`bundle_verification.json` + independent Gemini audit scan of 67 allowlisted/curated/repo files) found 0 credential hits; the legacy CLI fallback literal in `run_biolab_broad_modal.py` has been replaced with fail-closed `MODAL_VLLM_API_KEY` lookup.

Hardened families contribute 84 new core tasks and 134 new band tasks. Hardened selftests passed. Local Halo CPU checks failed. The unchanged-checkout control results are retained in the JSON report.

The audit found 0 tasks whose tool calls accessed reference module names or `/root` paths. Those tasks contribute zero verified tasks.

The audit found 0 winning-trajectory schema errors and 0 malformed JSONL lines. Invalid or incomplete tasks remain in the JSON report and contribute zero new verified tasks.

Raw file paths, sizes, and SHA256 hashes are listed in `remy_calib_expansion_report.json`. Historical reports and manifests retain their original contents.

Batch B03 runtime authentication was verified at 2026-12-05T12:21:48.499950+00:00. Requests with missing and revoked credentials returned 401, and the rotated credential returned 200. Credential values are omitted.

Batch B04 runtime authentication was verified at 2026-12-05T13:33:34.643054+00:00. Requests with missing and revoked credentials returned 401, and the rotated credential returned 200. Credential values are omitted.

Batch B05 runtime authentication was verified at 2026-12-05T14:31:22.574069+00:00. Requests with missing and revoked credentials returned 401, and the rotated credential returned 200. Credential values are omitted.

Batch B06 runtime authentication was verified at 2026-12-05T14:54:25.341095+00:00. Requests with missing and revoked credentials returned 401, and the rotated credential returned 200. Credential values are omitted.

B02 was stopped for credential rotation after a service credential literal appeared in source-inspection output. The old deployment shutdown and zero-container snapshot are retained in the security evidence. Its 126 unresolved plan entries are unknown cancelled or unsubmitted work, and all 288 planned seeds remain reserved.

The replacement server uses a Modal Secret to inject its environment credential. Missing or empty credentials fail closed in the recorded checks. The report retains redaction-audit references and omits credential values. [vLLM authentication middleware](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/entrypoints/serve/middleware/register.py)

The OpenRouter budget exception is accepted.

The verified Halo-template manifests are ready for upload.

- [Band tasks](/home/remy/bio_calib_runs/remy/remy_expansion_halo_template_band_25_75_envs.jsonl)
- [Core tasks](/home/remy/bio_calib_runs/remy/remy_expansion_halo_template_core_3_5_envs.jsonl)

Raw rollout files are available at these local paths.

- [biolab_remy_expansion_gpu_b01_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/biolab/runs/biolab_remy_expansion_gpu_b01_trajectories.jsonl)
- [biolab_remy_expansion_gpu_b02_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/biolab/runs/biolab_remy_expansion_gpu_b02_trajectories.jsonl)
- [biolab_remy_expansion_gpu_b03_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/biolab/runs/biolab_remy_expansion_gpu_b03_trajectories.jsonl)
- [biolab_remy_expansion_gpu_b04_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/biolab/runs/biolab_remy_expansion_gpu_b04_trajectories.jsonl)
- [biolab_remy_expansion_gpu_b05_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/biolab/runs/biolab_remy_expansion_gpu_b05_trajectories.jsonl)
- [biolab_remy_expansion_gpu_b06_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/biolab/runs/biolab_remy_expansion_gpu_b06_trajectories.jsonl)
- [biolab_remy_expansion_or_b01_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/biolab/runs/biolab_remy_expansion_or_b01_trajectories.jsonl)
- [molbio_remy_expansion_gpu_b01_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/molbio/runs/molbio_remy_expansion_gpu_b01_trajectories.jsonl)
- [molbio_remy_expansion_gpu_b02_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/molbio/runs/molbio_remy_expansion_gpu_b02_trajectories.jsonl)
- [molbio_remy_expansion_gpu_b03_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/molbio/runs/molbio_remy_expansion_gpu_b03_trajectories.jsonl)
- [molbio_remy_expansion_gpu_b04_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/molbio/runs/molbio_remy_expansion_gpu_b04_trajectories.jsonl)
- [molbio_remy_expansion_or_m01_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/molbio/runs/molbio_remy_expansion_or_m01_trajectories.jsonl)
- [molbio_remy_expansion_or_m02_trajectories.jsonl](/home/remy/halo-private/bio_posttrain/envs/molbio/runs/molbio_remy_expansion_or_m02_trajectories.jsonl)

The intended dataset destination is `hackhalogemmabio/halo-ft-gemma-bio-datasets` under `runs/remy/remy_calib_expansion/`.
