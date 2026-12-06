# Halo `ft-gemma` Bio-Posttrain — Master V2 Calibrated Environment Summary

## 1. All Calibrated Environments by Domain & Validation Bracket (`pass@8` on `google/gemma-4-26B-A4B-it`)

| Domain | Total | `0/8` | `1/8` | `2/8` | **`3–5/8` (Core)** | `6/8` | **`2–6/8` (GRPO Band)** | `7–8/8` | Balanced RL Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BioLab (Bioinformatics & Omics) | 1075 | 29 | 50 | 100 | **545** | 146 | **791** | 205 | 348 |
| ChemOpt (ADMET Lead Optimization) | 100 | 35 | 7 | 3 | **17** | 4 | **24** | 34 | 24 |
| MolBio (Molecular & SynBio Design) | 357 | 43 | 33 | 46 | **111** | 43 | **200** | 81 | 184 |
| RetroGen (Retrosynthesis Planning) | 88 | 23 | 8 | 9 | **20** | 5 | **34** | 23 | 34 |
| **TOTAL (All 4 Domains)** | **1620** | **130** | **98** | **158** | **693** | **198** | **1049** | **343** | **590** |

## 2. Per-Family Breakdown (All Cohorts Combined, Deduplicated)

| Domain | Family | Total | Modal Halo | `0–1/8` | `2/8` | **`3–5/8`** | `6/8` | **`2–6/8`** | `7–8/8` | Balanced RL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BioLab | `capsule_10x_scrna_mt` | 179 | 155 | 9 | 33 | **117** | 13 | **163** | 7 | 15 |
| BioLab | `capsule_amplicon_fastq` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `capsule_amr_metagenomics` | 7 | 0 | 1 | 0 | **0** | 0 | **0** | 6 | 0 |
| BioLab | `capsule_batch_rnaseq` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `capsule_codon_dnds` | 32 | 18 | 2 | 6 | **14** | 8 | **28** | 2 | 28 |
| BioLab | `capsule_gwas_finemap` | 195 | 171 | 1 | 15 | **133** | 31 | **179** | 15 | 50 |
| BioLab | `capsule_hic_tad_insulation` | 4 | 0 | 0 | 0 | **0** | 0 | **0** | 4 | 0 |
| BioLab | `capsule_multiomics_integration` | 6 | 0 | 0 | 0 | **0** | 0 | **0** | 6 | 0 |
| BioLab | `capsule_pathway_ora_gmt` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `capsule_phylo_clock` | 28 | 20 | 3 | 1 | **19** | 3 | **23** | 2 | 23 |
| BioLab | `capsule_somatic_vcf_bed` | 38 | 20 | 15 | 10 | **12** | 1 | **23** | 0 | 23 |
| BioLab | `capsule_spatial_moran_i` | 4 | 0 | 0 | 0 | **0** | 0 | **0** | 4 | 0 |
| BioLab | `capsule_splice_psi_rnaseq` | 4 | 0 | 0 | 0 | **0** | 0 | **0** | 4 | 0 |
| BioLab | `capsule_survival_confounded` | 6 | 0 | 0 | 0 | **0** | 2 | **2** | 4 | 2 |
| BioLab | `capsule_tmt_irs_proteomics` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `chipseq_atac_peaks` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `clinical_biomarker_ml` | 6 | 0 | 0 | 0 | **0** | 1 | **1** | 5 | 1 |
| BioLab | `clinical_survival_reg` | 3 | 0 | 0 | 0 | **0** | 0 | **0** | 3 | 0 |
| BioLab | `crispr_screen_mageck` | 8 | 2 | 0 | 0 | **1** | 1 | **2** | 6 | 2 |
| BioLab | `dose_response_synergy` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `enzyme_kinetics_metabolomics` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `epigenetics_methylation_dmr` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `fastq_wgs_qc` | 8 | 0 | 0 | 0 | **0** | 1 | **1** | 7 | 1 |
| BioLab | `genomic_intervals_gff` | 3 | 0 | 0 | 0 | **0** | 0 | **0** | 3 | 0 |
| BioLab | `microbiome_16s_diversity` | 6 | 0 | 0 | 0 | **0** | 1 | **1** | 5 | 1 |
| BioLab | `open_bix_crispr_drug_syn` | 4 | 0 | 0 | 0 | **0** | 0 | **0** | 4 | 0 |
| BioLab | `open_bix_deseq_confounder` | 13 | 2 | 0 | 0 | **3** | 3 | **6** | 7 | 6 |
| BioLab | `open_bix_metab_flux_ratio` | 12 | 8 | 3 | 1 | **6** | 0 | **7** | 2 | 7 |
| BioLab | `open_bix_methyl_clock_age` | 4 | 0 | 0 | 0 | **0** | 1 | **1** | 3 | 1 |
| BioLab | `open_bix_proteo_phospho_kinase` | 16 | 12 | 0 | 0 | **1** | 3 | **4** | 12 | 4 |
| BioLab | `open_bix_sc_pseudotime_corr` | 135 | 116 | 6 | 14 | **66** | 29 | **109** | 20 | 50 |
| BioLab | `open_bix_variant_burden` | 4 | 0 | 0 | 0 | **0** | 0 | **0** | 4 | 0 |
| BioLab | `open_bix_viral_phylo_recomb` | 4 | 0 | 0 | 0 | **0** | 0 | **0** | 4 | 0 |
| BioLab | `phylo_tree_stats` | 8 | 0 | 0 | 0 | **2** | 2 | **4** | 4 | 4 |
| BioLab | `popgen_gwas_fst` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `protein_msa_evolution` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `proteomics_tmt_imputation` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `remy_v5_flow_audit` | 18 | 18 | 0 | 1 | **6** | 5 | **12** | 6 | 12 |
| BioLab | `remy_v5_methyl_audit` | 18 | 18 | 0 | 0 | **8** | 8 | **16** | 2 | 16 |
| BioLab | `remy_v6_hic_audit` | 29 | 29 | 25 | 2 | **2** | 0 | **4** | 0 | 4 |
| BioLab | `remy_v6_paired_splicing` | 39 | 39 | 1 | 0 | **15** | 10 | **25** | 13 | 25 |
| BioLab | `remy_v7_atac_motif_da` | 2 | 2 | 0 | 0 | **0** | 0 | **0** | 2 | 0 |
| BioLab | `remy_v7_flow_comp_v2` | 2 | 2 | 0 | 0 | **0** | 0 | **0** | 2 | 0 |
| BioLab | `remy_v7_methyl_clock_v2` | 2 | 2 | 0 | 0 | **0** | 0 | **0** | 2 | 0 |
| BioLab | `remy_v7_pk_pd_nca_audit` | 2 | 2 | 0 | 0 | **0** | 0 | **0** | 2 | 0 |
| BioLab | `remy_v7_scrna_de_audit` | 26 | 26 | 0 | 0 | **18** | 5 | **23** | 3 | 23 |
| BioLab | `remy_v7_spatial_niche_moran` | 3 | 3 | 0 | 0 | **0** | 0 | **0** | 3 | 0 |
| BioLab | `rnaseq_de_enrichment` | 3 | 0 | 0 | 0 | **0** | 0 | **0** | 3 | 0 |
| BioLab | `scrna_pseudobulk_markers` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| BioLab | `vcf_cohort_variants` | 181 | 158 | 13 | 17 | **122** | 18 | **157** | 11 | 50 |
| BioLab | `wgs_cnv_structural` | 1 | 0 | 0 | 0 | **0** | 0 | **0** | 1 | 0 |
| ChemOpt | `cns_bbb_safety` | 22 | 0 | 7 | 1 | **4** | 1 | **6** | 9 | 6 |
| ChemOpt | `cns_herg_bbb` | 12 | 0 | 6 | 0 | **4** | 0 | **4** | 2 | 4 |
| ChemOpt | `detox_ames_cyp3a4` | 16 | 0 | 13 | 2 | **1** | 0 | **3** | 0 | 3 |
| ChemOpt | `leadopt_herg_sol` | 16 | 0 | 3 | 0 | **1** | 1 | **2** | 11 | 2 |
| ChemOpt | `metab_shield_scaffoldhop` | 22 | 0 | 13 | 0 | **5** | 1 | **6** | 3 | 6 |
| ChemOpt | `pareto_tri_admet` | 12 | 0 | 0 | 0 | **2** | 1 | **3** | 9 | 3 |
| MolBio | `amp_peptide_design` | 25 | 10 | 10 | 6 | **6** | 3 | **15** | 0 | 15 |
| MolBio | `codon_optimization_cloning` | 70 | 33 | 4 | 8 | **31** | 16 | **55** | 11 | 50 |
| MolBio | `crispr_grna_hdr_design` | 29 | 15 | 19 | 5 | **5** | 0 | **10** | 0 | 10 |
| MolBio | `gibson_four_fragment_remy_v3` | 75 | 75 | 13 | 18 | **40** | 3 | **61** | 1 | 50 |
| MolBio | `gibson_overhang_design` | 12 | 0 | 4 | 0 | **0** | 0 | **0** | 8 | 0 |
| MolBio | `golden_gate_4part_remy_v6` | 10 | 10 | 0 | 0 | **2** | 1 | **3** | 7 | 3 |
| MolBio | `multiplex_pcr_remy_v5` | 42 | 42 | 6 | 1 | **18** | 11 | **30** | 6 | 30 |
| MolBio | `pcr_primer_design` | 43 | 0 | 20 | 8 | **8** | 3 | **19** | 4 | 19 |
| MolBio | `pcr_primer_design_remy_v4` | 16 | 16 | 0 | 0 | **0** | 0 | **0** | 16 | 0 |
| MolBio | `sirna_dual_isoform_remy_v6` | 23 | 23 | 0 | 0 | **1** | 6 | **7** | 16 | 7 |
| MolBio | `sirna_knockdown_design` | 12 | 0 | 0 | 0 | **0** | 0 | **0** | 12 | 0 |
| RetroGen | `retro_curriculum_1step` | 2 | 0 | 0 | 0 | **0** | 0 | **0** | 2 | 0 |
| RetroGen | `retro_curriculum_2step` | 20 | 0 | 11 | 3 | **5** | 1 | **9** | 0 | 9 |
| RetroGen | `retro_green_constrained` | 23 | 0 | 7 | 2 | **5** | 2 | **9** | 7 | 9 |
| RetroGen | `retro_reagent_partner` | 23 | 0 | 3 | 1 | **3** | 2 | **6** | 14 | 6 |
| RetroGen | `retro_route_repair` | 20 | 0 | 10 | 3 | **7** | 0 | **10** | 0 | 10 |
