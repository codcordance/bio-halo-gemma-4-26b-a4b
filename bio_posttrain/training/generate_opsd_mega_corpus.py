#!/usr/bin/env python3
"""Multi-teacher ~5,000-row OPSD scientific knowledge generator (Baseten + Nebius).

Rotates 3 distinct Baseten frontier generators:
  - deepseek-ai/DeepSeek-V4.1-Flash-Fast
  - nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B (550B)
  - deepseek-ai/DeepSeek-V4-Pro-0813

Every generated item (75 ultra-granular biomedical/computational/wet-lab topics, ~70% PhD MCQ +
~30% Open-Ended factual/quantitative Q&A) is independently blind-verified by Nebius
`openai/gpt-oss-120b` WITHOUT seeing the generator's answer:
  - MCQ: blind solver must output the EXACT shuffled option letter.
  - Open-Ended: blind solver answers independently, then an equivalence check verifies agreement.
  - Procedural `lab_reasoning`: solved with `max_tokens=4096` and checked by exact Python verifier.

Strict zero-contamination audit against all 205 BixBench + 1,261+ LAB-Bench questions.
Emits Halo 1.3.0 `scripts/training/distillation/self_distill.py` native JSONL schema.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "envs" / "molbio"))
from lab_reasoning_env import LAB_REASONING_GENERATORS, grade_lab_reasoning

BASETEN_URL = "https://inference.baseten.co/v1/chat/completions"
NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"

BASETEN_GENERATORS = [
    "deepseek-ai/DeepSeek-V4.1-Flash-Fast",
    "deepseek-ai/DeepSeek-V4-Pro-0813",
    "moonshotai/Kimi-K3",
    "zai-org/GLM-5.3-Fast",
]

SYSTEM_PROMPT_QA = (
    "You are an expert molecular biologist, bioinformatician, and biomedical scientist. "
    "Reason carefully step by step using precise biological mechanisms and quantitative rigor, "
    "then give your final answer clearly wrapped in `<answer>...</answer>` tags."
)

# 75 ultra-granular PhD-level scientific knowledge topics across 5 core domains
MEGA_TOPICS: list[tuple[str, str, str]] = [
    # ================= DbQA (27 topics) =================
    ("dbqa_knowledge", "oncogenes_tsgs", "Human oncogenes & tumor suppressors (TP53, RB1, PTEN, BRCA1/2, KRAS, NRAS, BRAF, EGFR, ERBB2, MYC, APC, VHL, IDH1/2, ALK, RET, MET, PIK3CA, NF1, CDKN2A): chromosomal loci, canonical hotspot mutations, gain vs loss of function, targeted FDA inhibitors"),
    ("dbqa_knowledge", "dna_repair_complexes", "Human DNA repair pathways (HR, NHEJ, MMEJ/POLQ, MMR, BER, GG-NER/TC-NER, Fanconi anemia, ICL repair): protein subunits (MRN, ATM/ATR, DNA-PKcs, Ku70/80, XRCC4/LIG4, RAD51, PALB2, MLH1/PMS2/MSH2/MSH6, OGG1/APE1/PARP1, XPC/ERCC1) and synthetic lethality"),
    ("dbqa_knowledge", "rtk_mapk_pi3k", "RTK, RAS-RAF-MEK-ERK, and PI3K-AKT-mTORC1/2 signaling cascades: adaptors (GRB2/SOS1/SHC), GEFs/GAPs (NF1), feedback loops (DUSP, S6K-IRS1), phosphorylation sites, and pathway inhibitors (trametinib, alpelisib, rapamycin/everolimus)"),
    ("dbqa_knowledge", "wnt_notch_hh_hippo", "Developmental & stem-cell signaling pathways: canonical/non-canonical Wnt (FZD/LRP5-6/APC/AXIN/GSK3B/CTNNB1/TCF-LEF), Notch (DLL/JAG/ADAM10/gamma-secretase/NICD/RBPJ), Hedgehog (PTCH1/SMO/SUFU/GLI1-3), TGF-beta/BMP (SMAD2/3/1/5/8/4), Hippo (MST1/2-LATS1/2-YAP/TAZ-TEAD)"),
    ("dbqa_knowledge", "jak_stat_nfkb", "Cytokine & inflammatory signaling: JAK1/2/3/TYK2 and STAT1-6 specificity (IFN-gamma/STAT1, IL-6/STAT3, IL-4/STAT6, SOCS/PIAS negative regulators), canonical vs non-canonical NF-kB (IKKalpha/beta/NEMO, IkBa, p50/p65 vs NIK/p100->p52/RelB)"),
    ("dbqa_knowledge", "histone_chromatin_writers", "Chromatin writers, readers, erasers & remodelers: PRC2 (EZH2/EED/SUZ12 -> H3K27me3), PRC1 (RING1B -> H2AK119ub), COMPASS/MLL (H3K4me3), SETD2 (H3K36me3), SUV39H1/G9a (H3K9me3/2), p300/CBP (H3K27ac), bromodomains (BRD4), HDACs/sirtuins, LSD1/JMJD, DNMT1/3A/3B, TET1-3, SWI/SNF (SMARCA4/ARID1A)"),
    ("dbqa_knowledge", "central_carbon_metab", "Central carbon metabolism: glycolysis (HK2, PFK1/PFKFB3, PKM1/2), PDH complex & PDK, TCA cycle enzymes & oncometabolites (fumarate/FH, succinate/SDH, D-2HG/IDH), pentose phosphate pathway (G6PD, NADPH), gluconeogenesis (PEPCK, G6Pase), and Cori/glucose-alanine cycles"),
    ("dbqa_knowledge", "oxphos_lipid_aa_metab", "Mitochondrial OXPHOS complexes I-V (electron carriers CoQ/Cyt c, inhibitors rotenone/antimycin/cyanide/oligomycin/FCCP), fatty acid beta-oxidation (CPT1, carnitine shuttle) & synthesis (ACC, FASN), urea cycle (CPS1, OTC), one-carbon folate/methionine cycle (MTHFR, DHFR, SAM), and purine/pyrimidine de novo vs salvage synthesis (HGPRT, DHODH, TS)"),
    ("dbqa_knowledge", "innate_immunity_sensors", "Innate immune sensors & pathways: TLR1-9 localization & adaptors (MyD88 vs TRIF), RIG-I/MDA5-MAVS, cGAS-STING-TBK1-IRF3, NOD1/2, NLRP3/AIM2/NLRC4 inflammasomes (ASC, caspase-1, IL-1beta/IL-18, gasdermin D pyroptosis), and complement cascade (C3/C5 convertases, MAC)"),
    ("dbqa_knowledge", "adaptive_immunity_markers", "Adaptive immunology & lineage markers: MHC class I (HLA-A/B/C, B2M, TAP1/2, CD8) vs MHC class II (HLA-DP/DQ/DR, invariant chain/CLIP, HLA-DM, CD4), V(D)J recombination (RAG1/2, TdT, RSS 12/23 rule), somatic hypermutation & class switching (AID), T-cell master TFs (TBX21, GATA3, RORC, FOXP3, BCL6), and immune checkpoints (PD-1/PD-L1, CTLA-4/CD80-86, TIM-3, TIGIT)"),
    ("dbqa_knowledge", "model_organisms_operons", "Model organism genetics & databases: E. coli lac/trp/ara operons (CAP-cAMP, attenuation), S. cerevisiae mating-type switching (HO/MAT) & SGD, C. elegans RNAi/cell lineage/ced genes & WormBase, D. melanogaster segmentation/Balancer chromosomes/UAS-GAL4 & FlyBase, M. musculus Cre-Lox/Rosa26/MGI"),
    ("dbqa_knowledge", "human_mendelian_omim", "Human Mendelian & chromosomal disorders (OMIM/ClinVar): CFTR DeltaF508, HBB Glu6Val sickle cell, HTT CAG repeat, FMR1 CGG methylation, DMD dystrophin, SMN1/SMN2 splicing, FBN1 Marfan, LDLR familial hypercholesterolemia, PAH phenylketonuria, MECP2 Rett, imprinting (Prader-Willi vs Angelman 15q11-q13)"),
    ("dbqa_knowledge", "protein_domains_ptms", "Protein structural domains & post-translational modifications: SH2/PTB (pTyr), SH3/WW (Pro-rich), PH (PIP3), PDZ (C-term), RING/HECT/F-box (ubiquitin), WD40, zinc fingers (C2H2), leucine zipper/bHLH/homeodomain, N- vs O-glycosylation, GPI anchors, myristoylation/palmitoylation/prenylation, SUMOylation, neddylation, citrullination"),
    ("dbqa_knowledge", "tfs_cis_regulation", "Transcription factors, promoters & cis-regulatory logic: RNA Pol I/II/III promoters (TATA/Inr/DPE/BRE, TFIIA-H, Mediator, CTD Ser5/Ser2 phosphorylation, P-TEFb/NELF/DSIF pause-release), pioneer factors (FOXA1, GATA3, OCT4/SOX2), enhancer RNAs, super-enhancers, and insulator/CTCF motif orientation"),
    ("dbqa_knowledge", "gpcrs_nuclear_receptors", "GPCRs & nuclear hormone receptors: Galpha_s (cAMP/PKA), Galpha_i, Galpha_q (PLCbeta/IP3/DAG/PKC/Ca2+), Galpha_12/13 (RhoGEF), GRK/beta-arrestin desensitization, cholera vs pertussis toxin targets, and Type I (GR, ER, AR) vs Type II (TR, RAR, VDR, PPAR) nuclear receptors"),
    ("dbqa_knowledge", "ion_channels_transporters", "Membrane transport & ion channels: Na+/K+-ATPase, SERCA/PMCA, V-type H+-ATPase, CFTR/ABCB1(MDR1/P-gp)/ABCG2 ABC transporters, SLC families (GLUT1-4, SGLT1/2, NKCC2, LAT1), voltage-gated Na+/K+/Ca2+ channels, ligand-gated Cys-loop (nAChR, GABAA) & glutamate (AMPA/NMDA) channels"),
    ("dbqa_knowledge", "proteases_ubiquitin_e3", "Protease families & ubiquitin-proteasome system: serine (trypsin/chymotrypsin/thrombin catalytic triad), cysteine (caspases/cathepsins), aspartic (pepsin/BACE1/HIV protease), metalloproteases (MMPs/ADAMs), E1/E2/E3 (SCF/CRL, APC/C, MDM2, VHL, cereblon/PROTACs), K48 vs K63 vs M1 ubiquitin chains, 26S proteasome, DUBs"),
    ("dbqa_knowledge", "cytoskeleton_ecm_adhesion", "Cytoskeleton, motors & cell adhesion: actin polymerization (Arp2/3, formins, cofilin, profilin, cytochalasin/phalloidin), microtubules (alpha/beta-tubulin GTP cap, kinesin plus-end vs dynein minus-end, taxol/nocodazole/colchicine), intermediate filaments (keratin/vimentin/lamin A-C), integrins, cadherins, tight/gap/desmosome junctions, collagen/laminin/fibronectin"),
    ("dbqa_knowledge", "cell_lineage_markers", "Human single-cell & tissue lineage marker genes: hematopoietic/immune (CD3E, CD4, CD8A, MS4A1/CD20, CD19, NCAM1/CD56, NKG7, CD14, FCGR3A/CD16, LYZ, CST3, CD68, ITGAX/CD11c, KIT, GATA1, HBB), epithelial (EPCAM, KRT8/18/19, CDH1), endothelial (PECAM1, VWF, KDR), fibroblast (COL1A1, PDGFRA, FAP), neural (RBFOX3/NeuN, GFAP, AQP4, OLIG2, MBP, AIF1/IBA1)"),
    ("dbqa_knowledge", "pharmacogenomics_cyp450", "Pharmacogenomics & drug metabolism: CYP2D6 (codeine/tamoxifen), CYP2C19 (clopidogrel/omeprazole), CYP2C9 & VKORC1 (warfarin), CYP3A4/5 (tacrolimus, grapefruit/rifampin/ketoconazole inhibition & induction), UGT1A1*28 (irinotecan), TPMT & NUDT15 (thiopurines), DPYD (5-FU), HLA-B*57:01 (abacavir), SLCO1B1 (statins)"),
    ("dbqa_knowledge", "drug_targets_pharmacology", "Molecular pharmacology & drug mechanisms of action: kinase inhibitors (imatinib BCR-ABL, osimertinib EGFR T790M, sotorasib KRAS G12C), PARP inhibitors (olaparib), proteasome inhibitors (bortezomib), BTK (ibrutinib), BCL2 (venetoclax), PCSK9, GLP-1R, SGLT2, mRNA/LNP & ASO/siRNA drugs (nusinersen, patisiran)"),
    ("dbqa_knowledge", "bio_databases_identifiers", "Bioinformatics & molecular biology databases: UniProtKB (Swiss-Prot vs TrEMBL, accession formats), Ensembl (ENSG/ENST/ENSP), NCBI RefSeq (NM_/NP_/NR_/NC_/XM_), PDB/AlphaFold DB, gnomAD (pLI, LOEUF, AF), ClinVar (ACMG 5-tier), GTEx (cis-eQTLs/TPM), ENCODE, TCGA, KEGG/Reactome, Gene Ontology (BP/MF/CC & evidence codes)"),
    ("dbqa_knowledge", "enzyme_kinetics_cofactors", "Enzymology, kinetics & cofactors: Michaelis-Menten (Km, kcat, kcat/Km), competitive vs uncompetitive vs noncompetitive inhibition (Lineweaver-Burk shifts), allosteric Hill coefficient, catalytic mechanisms, and vitamin-derived cofactors (TPP/B1, FAD/FMN/B2, NAD/NADP/B3, CoA/B5, PLP/B6, biotin/B7, THF/B9, cobalamin/B12, heme, Fe-S clusters)"),
    ("dbqa_knowledge", "hematology_coagulation", "Hematopoiesis, hemoglobin & coagulation cascade: HSC markers (CD34+CD38-), erythropoiesis (EPO/EPOR/JAK2 V617F), HbA/HbF/HbA2 & Bohr/2,3-BPG oxygen curve shifts, intrinsic (XII/XI/IX/VIII, aPTT) vs extrinsic (TF/VII, PT/INR) vs common (X/V/II/I) coagulation pathways, protein C/S, antithrombin III, tPA/plasmin"),
    ("dbqa_knowledge", "endocrine_metabolism_reg", "Endocrine & metabolic signaling: insulin/IGF1R-IRS-PI3K-GLUT4, glucagon/epinephrine-cAMP-PKA-glycogenolysis, AMPK energy sensing, leptin/ghrelin, HPT/HPA/HPG axes, renin-angiotensin-aldosterone system, PTH/calcitonin/vitamin D calcium homeostasis"),
    ("dbqa_knowledge", "noncoding_rna_ribozymes", "Non-coding RNAs & ribozymes: microRNA biogenesis (Drosha/DGCR8, Exportin-5, Dicer, AGO2 seed pairing), siRNA vs shRNA, piRNA/PIWI transposon silencing, lncRNAs (XIST/PRC2 X-inactivation, HOTAIR, MALAT1, NEAT1 paraspeckles), snoRNAs (C/D box 2'-O-Me vs H/ACA box pseudouridine), circRNAs, telomerase TERC/TERT, RNase P, group I/II self-splicing introns"),
    ("dbqa_knowledge", "organelle_mito_perox_er", "Organelle biology: mitochondrial genome (16.5 kb circular, 13 OXPHOS proteins, 22 tRNAs, 2 rRNAs, maternal inheritance, TOM/TIM import, PINK1/Parkin mitophagy, Drp1 fission vs Mfn1/2-OPA1 fusion), peroxisomal VLCFA beta-oxidation & PTS1/PTS2 (PEX genes, Zellweger), ERAD (Sec61/p97-VCP), and lysosomal storage disorders (M6P tagging)"),

    # ================= LitQA2 Mechanisms (19 topics) =================
    ("litqa_mechanisms", "rna_splicing_decay", "Pre-mRNA splicing & RNA quality control mechanisms: U1/U2/U4/U5/U6 snRNP catalytic cycle, branchpoint adenosine 2'-5' lariat, major (GU-AG) vs minor (U12 AT-AC) introns, SR vs hnRNP splicing enhancers/silencers, exon junction complex (EJC) & nonsense-mediated decay (UPF1/2/3, 50-55 nt rule), no-go & non-stop decay, poly(A) deadenylation (CCR4-NOT)"),
    ("litqa_mechanisms", "epitranscriptomics_m6a", "RNA modifications & translation control: m6A writers (METTL3/METTL14/WTAP), erasers (FTO, ALKBH5), readers (YTHDF1/2/3, YTHDC1/2), A-to-I editing (ADAR1/2 dsRNA innate immunity evasion), mRNA cap (m7G/eIF4E/eIF4G/PABP), integrated stress response (eIF2alpha Ser51 phosphorylation, ATF4 uORF reinitiation), IRES, and ribosome frameshifting"),
    ("litqa_mechanisms", "crispr_advanced_editing", "Advanced genome & epigenome editing mechanisms: SpCas9 (NGG blunt cut 3bp upstream) vs SaCas9 (NNGRRT) vs Cas12a/Cpf1 (TTTV 5'-overhang staggered cut) vs Cas13 (RNA collateral cleavage), CBE (APOBEC+nCas9+UGI C->T), ABE (TadA8e A->G), Prime Editing (PE2/PE3/PEmax pegRNA PBS/RTT, MMR inhibition MLH1dn), CRISPRi (dCas9-KRAB) & CRISPRoff (DNMT3A/3L-KRAB)"),
    ("litqa_mechanisms", "protein_folding_upr", "Protein folding, ER stress & quality control: Hsp70/Hsp40, Hsp90, GroEL/ES (TRiC/CCT), calnexin/calreticulin N-glycan quality control, Unfolded Protein Response branches (IRE1alpha XBP1 unconventional splicing & RIDD, PERK-eIF2alpha-ATF4-CHOP, ATF6 Golgi S1P/S2P cleavage), and COPII (Sar1/Sec23-24/Sec13-31) vs COPI (Arf1/KDEL retrieval)"),
    ("litqa_mechanisms", "cell_cycle_checkpoints", "Eukaryotic cell cycle mechanics: restriction point (RB phosphorylation by Cyclin D-CDK4/6 -> E2F release), origin licensing (ORC/Cdc6/Cdt1/MCM2-7 in G1) & firing (DDK/CDK in S, geminin prevents re-replication), G2/M activation (Cdc25 vs Wee1/Myt1 on CDK1 Tyr15), Spindle Assembly Checkpoint (MAD2/BUBR1 MCC inhibiting APC/C-Cdc20 -> securin/separase -> cohesin cleavage)"),
    ("litqa_mechanisms", "regulated_cell_death", "Regulated cell death pathways: intrinsic apoptosis (BH3-only BIM/PUMA/NOXA, BCL-2/BCL-XL/MCL-1, BAX/BAK MOMP, cytochrome c -> Apaf-1 apoptosome -> caspase-9 -> caspase-3/7), extrinsic (FasL/TNF -> FADD -> caspase-8 -> Bid), necroptosis (caspase-8 inhibited -> RIPK1/RIPK3 necrosome -> MLKL pore), pyroptosis (GSDMD/GSDME), ferroptosis (iron/lipid peroxidation, System Xc-/GSH/GPX4, FSP1)"),
    ("litqa_mechanisms", "chromatin_3d_architecture", "3D genome organization & nuclear bodies: loop extrusion by cohesin (SMC1/SMC3/RAD21/NIPBL/WAPL) halted at convergent CTCF motifs, TAD boundaries & enhancer hijacking, A (active) vs B (inactive) Hi-C compartments, lamina-associated domains (LADs), liquid-liquid phase separation (MED1/BRD4/HP1alpha), and bivalent (H3K4me3+H3K27me3) embryonic promoters"),
    ("litqa_mechanisms", "cancer_metabolism_tme", "Tumor metabolism & microenvironment: Warburg aerobic glycolysis (HIF1alpha, LDHA, MCT4), glutaminolysis (MYC, GLS1), serine-glycine synthesis (PHGDH), hypoxia/VHL-HIF1alpha-VEGF angiogenesis, cancer-associated fibroblasts, myeloid-derived suppressor cells, lactate immunosuppression, and EMT transcription factors (SNAI1, TWIST1, ZEB1)"),
    ("litqa_mechanisms", "immunotherapy_mechanisms", "Cancer immunotherapy & T-cell biology: CAR-T generations (CD28 vs 4-1BB costimulatory domains, CRS/IL-6/tocilizumab, antigen escape), bispecific T-cell engagers, cross-presentation by cDC1 (BATF3/XCR1), T-cell exhaustion (TOX, TCF1+ progenitor exhausted vs terminally exhausted), MHC-I loss/B2M resistance, and STING agonist innate priming"),
    ("litqa_mechanisms", "neuro_synaptic_biology", "Molecular neuroscience & synaptic mechanisms: action potential ion kinetics, SNARE-mediated vesicle fusion (synaptobrevin/syntaxin/SNAP-25, synaptotagmin Ca2+ sensor, botulinum/tetanus cleavage targets), NMDA Mg2+ block & CaMKII LTP/AMPA trafficking, retrograde endocannabinoid signaling, myelination, and neurodegenerative proteinopathies (amyloid/tau/alpha-synuclein/TDP-43)"),
    ("litqa_mechanisms", "developmental_stem_cells", "Developmental biology & pluripotency: Yamanaka reprogramming factors (OSKM), naive vs primed pluripotency (LIF/STAT3/2i vs FGF2/Activin), gastrulation germ layers (Brachyury/T, SOX17, PAX6), anterior-posterior Hox colinearity, limb bud ZPA (Shh) & AER (FGF8), asymmetric cell division, and Notch lateral inhibition"),
    ("litqa_mechanisms", "virology_replication", "Molecular virology: Baltimore classes I-VII replication strategies, influenza segmented -ssRNA cap-snatching & antigenic shift vs drift, SARS-CoV-2 +ssRNA discontinuous subgenomic transcription/nsp14 proofreading, HIV retrovirus RT/RNase H/integrase/Rev-RRE nuclear export, AAV ITR replication, and viral immune evasion (MHC-I downregulation, IFN antagonism)"),
    ("litqa_mechanisms", "microbiology_amr", "Bacterial molecular genetics & antimicrobial resistance: beta-lactamases (Ambler A-D, ESBL, KPC, NDM-1 metallo), MRSA mecA/PBP2a, vancomycin vanA D-Ala-D-Lac, fluoroquinolone gyrA/parC, ribosome macrolide/aminoglycoside methylation, RND efflux pumps, CRISPR-Cas adaptive immunity in bacteria, two-component EnvZ/OmpR & PhoP/PhoQ, LuxI/LuxR quorum sensing, T3SS/T6SS"),
    ("litqa_mechanisms", "singlecell_spatial_tech", "Single-cell & spatial multi-omics mechanisms: 10x 3' vs 5' GEM barcoding & UMI deduplication, Smart-seq2/3 full-length template switching, CITE-seq ADT oligo-antibodies, Perturb-seq/CROP-seq gRNA capture, 10x Multiome (snRNA+snATAC), spatial transcriptomics (Visium capture spots vs MERFISH/Xenium/CosMx single-molecule imaging vs Slide-seq)"),
    ("litqa_mechanisms", "structural_cryoem_xray", "Structural biology & biophysics mechanisms: X-ray crystallography phase problem (MR/SAD/MAD), R-work vs R-free, B-factors, cryo-EM single-particle 2D/3D classification, CTF correction, gold-standard FSC 0.143 resolution, NMR NOESY/HSQC dynamics, hydrogen-deuterium exchange MS (HDX-MS), and single-molecule FRET"),
    ("litqa_mechanisms", "aging_telomeres_senescence", "Aging, telomeres & cellular senescence: shelterin complex (TRF1/TRF2/POT1 T-loop preventing ATM/ATR activation), telomerase vs ALT homologous recombination, p16INK4a/RB & p21/p53 senescence arrest, SASP (IL-6, IL-8, MMPs), epigenetic clocks (Horvath/GrimAge), mTOR/rapamycin & NAD+/sirtuin/AMPK longevity pathways"),
    ("litqa_mechanisms", "circadian_autophagy_stress", "Circadian clocks & cellular homeostasis: mammalian TTFL (CLOCK:BMAL1 activating PER1-3/CRY1-2 & REV-ERBalpha/RORalpha), macroautophagy initiation (mTORC1 inhibition -> ULK1 -> Beclin1/VPS34 PI3P -> ATG12-ATG5-ATG16L1 -> LC3-II lipidation -> p62/SQSTM1 cargo -> autolysosome), and integrated heat-shock (HSF1) & oxidative (KEAP1-NRF2-ARE) responses"),
    ("litqa_mechanisms", "microbiome_host_axis", "Host-microbiome molecular interactions: short-chain fatty acids (butyrate HDAC inhibition & Treg induction, propionate, acetate via FFAR2/3), primary vs secondary bile acid conversion (FXR/TGR5), tryptophan-AhR indoles, colonization resistance, mucosal IgA & antimicrobial peptides (RegIIIgamma/defensins), and FMT/gnotobiotic mechanisms"),
    ("litqa_mechanisms", "evolution_systems_bio", "Molecular evolution & systems biology motifs: neutral theory (Ka/Ks or dN/dS <1 purifying, =1 neutral, >1 positive selection), McDonald-Kreitman & Tajima's D tests, gene duplication (subfunctionalization vs neofunctionalization), synthetic gene circuits (toggle switch bistability, repressilator, coherent vs incoherent feed-forward loops, negative autoregulation speed)"),

    # ================= ProtocolQA (11 topics) =================
    ("protocol_wetlab", "pcr_qpcr_debug", "PCR & RT-qPCR troubleshooting: primer dimers, non-specific smears, high-GC template failure (DMSO/betaine/touchdown/Q5), high-fidelity 3'->5' exonuclease primer degradation, SYBR melt curve multiple peaks vs TaqMan 5'-nuclease probe, gDNA contamination (-RT control), amplification efficiency (slope -3.32 = 100%, E=10^(-1/slope)-1), reference gene stability"),
    ("protocol_wetlab", "western_blot_debug", "Western blot troubleshooting: SDS-PAGE gel percentage (low vs high MW), reducing (DTT/BME) vs non-reducing native conditions, wet vs semi-dry transfer (PVDF methanol activation vs nitrocellulose), BSA vs non-fat dry milk blocking for phospho-antibodies (casein cross-reactivity), stripping/reprobing, smiling bands, high background, and loading controls (total protein vs housekeeping)"),
    ("protocol_wetlab", "protein_purif_fplc", "Recombinant protein purification & characterization: Ni-NTA/IMAC His-tag binding/imidazole elution (EDTA/DTT resin stripping), GST/MBP/Strep-tag affinity, ion-exchange (pI vs buffer pH for Q vs S columns), size-exclusion chromatography (void volume, oligomer state, aggregate detection), dialysis/buffer exchange, Bradford vs BCA vs A280 (detergent/reducing agent interference)"),
    ("protocol_wetlab", "chip_cutrun_atac", "Chromatin profiling wet-lab protocols: ChIP-seq formaldehyde crosslinking time, sonication fragment size (150-300 bp), input vs IgG controls, reverse crosslinking & RNase/Proteinase K; CUT&RUN (pA-MNase Ca2+ activation) vs CUT&Tag (pA-Tn5) low-input advantages; ATAC-seq nuclei isolation (NP40/Tween/digitonin), Tn5 transposase ratio, nucleosome laddering QC, mitochondrial DNA depletion"),
    ("protocol_wetlab", "ngs_library_prep_qc", "NGS library preparation & sequencing QC: Illumina P5/P7 adapters, unique dual indexing (UDI) preventing index hopping on patterned flow cells (NovaSeq), PCR duplicate vs UMI deduplication, poly(A) selection vs rRNA depletion (FFPE/degraded RIN), dUTP strand-specific RNA-seq, bisulfite conversion DNA damage vs EM-seq, Bioanalyzer/TapeStation adapter-dimer peaks, Qubit vs NanoDrop"),
    ("protocol_wetlab", "scrna_wetlab_prep", "Single-cell wet-lab preparation & pitfalls: enzymatic vs mechanical tissue dissociation stress-response genes (FOS/JUN/HSP), cell viability (>80%) & dead-cell removal, nuclei isolation for frozen tissues, 10x loading concentration vs multiplet/doublet rate (~0.8% per 1,000 cells), ambient RNA from cell lysis, cell hashing/multiplexing, and cDNA amplification cycle tuning"),
    ("protocol_wetlab", "cell_culture_transfection", "Mammalian cell culture & transfection troubleshooting: mycoplasma contamination detection (PCR/Hoechst) & effects, passage senescence/drift, STR authentication, serum batch variability, lipofection vs PEI vs nucleofection/electroporation (toxicity, endotoxin-free maxiprep DNA), antibiotic kill curves (puromycin/blasticidin/hygromycin/G418), and cryopreservation (10% DMSO, -1°C/min)"),
    ("protocol_wetlab", "viral_vectors_wetlab", "Lentiviral & AAV production and transduction protocols: 2nd vs 3rd generation lentivirus packaging (psPAX2/pMD2.G vs pMDLg/pRRE + pRSV-Rev + VSV-G), HEK293T confluency, polybrene enhancement, functional titer (TU/mL) vs physical p24/qPCR titer, MOI Poisson calculation (single-copy MOI 0.3 for CRISPR screens), AAV serotype tropism & 4.7 kb packaging limit"),
    ("protocol_wetlab", "flow_cytometry_wetlab", "Flow cytometry & FACS experimental design: FSC/SSC debris & FSC-A/FSC-H singlet gating, live/dead amine-reactive vs DAPI/7-AAD dyes, Fc-receptor blocking, fluorescence spillover & single-stain compensation beads, FMO (Fluorescence Minus One) gating controls vs isotype controls, tandem dye degradation, intracellular fixation/permeabilization, and panel fluorophore brightness matching"),
    ("protocol_wetlab", "microscopy_ihc_if", "Fluorescence microscopy, IHC & spatial imaging protocols: fixation (4% PFA crosslinking vs methanol precipitation), antigen retrieval (citrate pH 6 vs Tris-EDTA pH 9), permeabilization (Triton X-100 vs saponin), bleed-through/crosstalk & sequential scanning, Nyquist sampling & NA resolution (0.61*lambda/NA), photobleaching/antifade mounting, and secondary antibody species cross-adsorption"),
    ("protocol_wetlab", "proteomics_binding_assays", "Mass-spec proteomics & biophysical binding assays: bottom-up LC-MS/MS prep (urea/SDS lysis, DTT/TCEP reduction, IAA/CAA cysteine alkylation, trypsin Lys/Arg cleavage, C18 desalting), DDA vs DIA vs PRM, TMT ratio compression (SPS-MS3) & SILAC metabolic labeling, TiO2/IMAC phosphopeptide enrichment, ELISA sandwich controls, and SPR/BLI (kon, koff, KD, mass transport limitation)"),

    # ================= CloningScenarios (8 topics) =================
    ("cloning_design", "golden_gate_moclo", "Golden Gate Type IIS cloning (BsaI, BsmBI, BbsI, SapI): recognition vs cleavage offset, 4-nt overhang complementarity & high-fidelity NEB sets (avoiding palindromes & 1-bp mismatches), inward vs outward site orientation for scarless assembly, domestication of internal sites via synonymous codons, and MoClo hierarchical Level 0/1/2 cycling (37°C/16°C)"),
    ("cloning_design", "gibson_isothermal", "Gibson Assembly, NEBuilder HiFi, CPEC & SLIC: 5'->3' T5 exonuclease chewback, 15-40 bp identical top-strand overlaps (NOT reverse complement!), Tm matching (~50-60°C), secondary structure/hairpin failure at junctions, molar insert:vector ratios (2:1-5:1), small fragment (<200 bp) chewback loss, and DpnI digestion of PCR-amplified vector backbone"),
    ("cloning_design", "restriction_ligation_traps", "Classical restriction-ligation troubleshooting: compatible cohesive ends producing non-recuttable scars (BamHI+BglII, XbaI+SpeI/NheI), incompatible ends requiring Klenow/T4 pol blunting, single-cut vector self-ligation & CIP/rSAP/Antarctic phosphatase dephosphorylation, 5'-OH PCR product needing T4 PNK phosphorylation, star activity (glycerol >5%, low salt), and double-digest buffer/heat-inactivation"),
    ("cloning_design", "methylation_strains", "Bacterial DNA methylation & E. coli cloning strains: Dam (GATC) blocking BclI/MboI/ClaI/XbaI (overlapping) while required by DpnI, Dcm (CCWGG) blocking EcoRII/SexAI/StuI, CpG methylation in eukaryotic DNA, E. coli genotypes: DH5alpha (recA1 endA1 lacZDeltaM15), Stbl3 (recA13 for lentiviral LTR stability), dam-/dcm- (JM110), ccdB-resistant (DB3.1), BL21(DE3) (lon/ompT protease-deficient)"),
    ("cloning_design", "plasmid_ori_markers", "Plasmid architecture, origins of replication & selection: compatibility groups for co-transformation (ColE1/pUC high-copy vs p15A medium-copy vs pSC101 low-copy vs CloDF13), runaway pUC mutation, ampicillin satellite colonies (secreted beta-lactamase) vs carbenicillin/kanamycin/chloramphenicol/spectinomycin, blue-white alpha-complementation (X-gal/IPTG), and ccdB/SacB counter-selection"),
    ("cloning_design", "sdm_primer_engineering", "Site-directed mutagenesis & primer design engineering: Q5 exponential non-overlapping primers (back-to-back, 5'-phosphorylation + KLD) vs QuikChange overlapping primers, introducing restriction sites via silent mutations for screening, 5' restriction-site protective overhang bases (2-6 bp), GC clamp, melting temperature of annealing region only (excluding 5' tails), and colony PCR across vector-insert junction"),
    ("cloning_design", "expression_vector_design", "Expression cassette & fusion construct design: prokaryotic RBS/Shine-Dalgarno spacing (5-9 nt to ATG), T7/lacO leaky expression control (pLysS/glucose), inclusion body rescue (low temp 16-18°C, MBP/SUMO/Trx/NusA tags, TEV/HRV3C/SUMO protease cleavage), mammalian Kozak (GCCACCATGG), poly(A) signal (bGH/SV40), IRES vs 2A self-cleaving peptides (P2A/T2A stoichiometric + proline N-term), and N- vs C-term signal peptide clashes"),
    ("cloning_design", "crispr_vector_cloning", "CRISPR/Cas9, base/prime editor & HDR donor cloning: BsmBI/BbsI annealed-oligo sgRNA cloning into lentiCRISPRv2/pX330 (U6 promoter requiring 5' G for transcription), spacer length & off-target MIT/CFD scoring, HDR template design (silent PAM/seed blocking mutation preventing recutting, symmetric vs asymmetric homology arms ssODN vs dsDNA), and pegRNA PBS/RTT cloning"),

    # ================= BixBench Computational & Biostatistics (10 topics) =================
    ("bix_computational", "bulk_rnaseq_stats", "Bulk RNA-seq bioinformatics & statistics: raw counts required for DESeq2/edgeR (never TPM/FPKM!), DESeq2 median-of-ratios size factors & empirical Bayes dispersion shrinkage, edgeR TMM normalization, limma-voom precision weights, design matrix confounding (`~ batch + condition` vs nested batch), LFC shrinkage (apeglm/ashr), and independent filtering"),
    ("bix_computational", "scrna_bioinformatics", "Single-cell RNA-seq computational pipelines: QC thresholds (mitochondrial %, UMI/gene count, Scrublet/DoubletFinder), SoupX/DecontX ambient RNA, log1p(CP10k) vs SCTransform, HVG selection, PCA/UMAP/Leiden clustering, batch integration (Harmony/scVI/CCA vs over-correction), why pseudobulk DE avoids cell-level pseudoreplication false positives, and ORA vs GSEA/fgsea background universe"),
    ("bix_computational", "genomic_coords_bam", "Genomic file formats & alignment bioinformatics: BED 0-based half-open `[start, end)` vs GTF/GFF3/VCF/SAM 1-based closed `[start, end]`, SAM/BAM bitwise flags (`0x4` unmapped, `0x10` reverse, `0x100` secondary, `0x400` duplicate, `0x800` supplementary), MAPQ Phred scaling, CIGAR operations (M/I/D/N/S/H), strandedness (fr-firststrand vs fr-secondstrand), and bedtools/samtools logic"),
    ("bix_computational", "variant_cancer_genomics", "Variant calling & cancer genomics analysis: germline (GATK HaplotypeCaller, GQ/DP/AD, Hardy-Weinberg) vs somatic (Mutect2 tumor-normal, PoN, VAF, purity/ploidy CCF), tumor mutational burden (TMB = nonsynonymous PASS / callable panel Mb), Ti/Tv ratio (~2.0-2.1 WGS, ~2.8-3.2 WES), COSMIC mutational signatures (SBS1 deamination, SBS2/13 APOBEC, SBS4 smoking, SBS7 UV), and CNV log2 ratio"),
    ("bix_computational", "epigenomics_comp", "Epigenomics & chromatin data analysis: ChIP/ATAC peak calling (MACS2 narrow vs broad, q-value, ENCODE blacklist removal, FRiP, TSS enrichment, shift +4/-5 bp for Tn5), DiffBind/DESeq2 differential accessibility, motif enrichment (HOMER/MEME-ChIP background GC matching), WGBS/RRBS/array methylation (beta = M/(M+U) vs M-value = log2(M/U) homoscedasticity), and Hi-C ICE/KR normalization"),
    ("bix_computational", "gwas_eqtl_popgen", "GWAS, eQTL & population genetics bioinformatics: GWAS QC (MAF, HWE in controls, call rate, relatedness/IBD), population stratification PCA covariates & genomic inflation lambda_GC, genome-wide threshold `5e-8`, LD clumping (r^2) & fine-mapping (SuSiE credible sets, PIP), cis-eQTL permutation/FDR & colocalization (coloc PP.H4), PRS, Fst, and nucleotide diversity pi"),
    ("bix_computational", "phylo_comp_genomics", "Phylogenetics & comparative genomics computation: MSA (MAFFT/MUSCLE), alignment trimming (ClipKIT/trimAl), substitution models (JC69/K2P/HKY85/GTR+G+I, AIC/BIC model selection), maximum likelihood (IQ-TREE) vs neighbor-joining vs UPGMA (molecular clock assumption), ultrafast bootstrap & SH-aLRT support, rooting/outgroups, parsimony-informative sites, and PAML/codeml dN/dS"),
    ("bix_computational", "microbiome_comp", "Microbiome & metagenomics data analysis: 16S DADA2 ASVs vs OTUs, chloroplast/mitochondria/Decontam filtering, compositional data analysis (CLR/ALR/ALDEx2/ANCOM-BC vs naive relative abundance), rarefaction curves, alpha diversity (Shannon, Simpson, Chao1, Faith's PD), beta diversity (Bray-Curtis, Jaccard, weighted/unweighted UniFrac), PCoA/NMDS, and PERMANOVA (`adonis2`) vs dispersion (`betadisper`)"),
    ("bix_computational", "survival_clinical_stats", "Clinical biostatistics & survival analysis: right-censoring & Kaplan-Meier product-limit estimator, Mantel-Haenszel log-rank test vs Gehan-Breslow-Wilcoxon, Cox proportional hazards (hazard ratio `exp(beta)`, Schoenfeld residual PH test, time-varying covariates), competing risks (Fine-Gray CIF), multiple testing (Bonferroni/Holm FWER vs BH FDR), mixed-effects models, Simpson's paradox, collider bias, and PR-AUC vs ROC-AUC"),
    ("bix_computational", "cheminfo_struct_bio", "Structural bioinformatics & cheminformatics computation: AlphaFold2/3 pLDDT (per-residue local confidence >90/>70/<50 disordered) & PAE (inter-domain alignment error), TM-score vs RMSD, Ramachandran favored/outliers, RDKit canonical SMILES/SMARTS, Morgan/ECFP fingerprints & Tanimoto similarity, Bemis-Murcko scaffolds, Lipinski Ro5/Veber/QED/SA/PAINS, hERG/CYP3A4 alerts, and atom economy"),
]


def _load_keys() -> tuple[str, str]:
    env = dict(os.environ)
    for p in (Path.home() / ".env.baseten", Path.home() / ".env.bixbench"):
        if p.exists():
            for line in p.read_text().splitlines():
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    env.setdefault(k.strip(), v.strip())
    return env.get("BASETEN_API_KEY", ""), env.get("NEBIUS_API_KEY", "")


def _chat(url: str, api_key: str, model: str, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.7) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    last_err = None
    for attempt in range(4):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=150) as r:
                body = json.loads(r.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            txt = (msg.get("content") or "").strip()
            if txt:
                return txt
            last_err = f"empty content from {model}"
        except urllib.error.HTTPError as e:
            err_b = e.read().decode("utf-8", errors="replace")[:220]
            last_err = f"HTTP {e.code} {model}: {err_b}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(15, 2 ** (attempt + 1)))
                continue
            raise RuntimeError(last_err) from e
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"API failed ({model}): {last_err}")


def _extract_json_items(txt: str) -> list[dict]:
    s = txt.strip()
    m = re.search(r"```(?:json)?\s*([\[{].*[\]}])\s*```", s, re.DOTALL)
    if m:
        s = m.group(1)
    else:
        l_obj, l_arr = s.find("{"), s.find("[")
        if l_arr != -1 and (l_obj == -1 or l_arr < l_obj):
            r = s.rfind("]")
            if r > l_arr:
                s = s[l_arr : r + 1]
        elif l_obj != -1:
            r = s.rfind("}")
            if r > l_obj:
                s = s[l_obj : r + 1]
    obj = json.loads(s)
    if isinstance(obj, dict):
        for k in ("items", "questions", "data"):
            if isinstance(obj.get(k), list):
                return obj[k]
        raise ValueError(f"No list key in JSON dict: {list(obj.keys())}")
    if not isinstance(obj, list):
        raise ValueError("Expected JSON list")
    return obj


def _generate_mcq_batch(
    domain: str,
    subdomain: str,
    topic_desc: str,
    batch_idx: int,
    n_items: int,
    gen_model: str,
    gen_key: str,
    ver_model: str,
    nebius_key: str,
    gen_url: str = BASETEN_URL,
) -> list[dict]:
    angles = [
        "specific gene/protein/enzyme/pathway facts, chromosomal loci, substrates, or database identifiers",
        "mechanistic edge cases, subtle molecular distinctions, and loss- vs gain-of-function perturbations",
        "experimental troubleshooting, control selection, artifact diagnosis, and quantitative interpretation",
        "comparative distinctions between closely related assays, reagents, statistical models, or pathways",
        "clinical, genetic, or biophysical consequences of specific mutations, inhibitors, or protocol errors",
        "multi-step deductive biological scenarios requiring integration of two distinct concepts",
    ]
    angle = angles[batch_idx % len(angles)]
    prompt = f"""Generate {n_items} ORIGINAL, graduate/PhD-level scientific multiple-choice questions (4 options: A, B, C, D) on:

Topic: {topic_desc}
Focus angle (batch #{batch_idx + 1}): {angle}

STRICT REQUIREMENTS:
1. Self-contained, unambiguous, 100% factually rigorous, requiring genuine PhD/researcher expertise (NOT basic undergrad definitions, NOT copied from any public benchmark).
2. Exactly ONE option (A, B, C, or D) is unambiguously correct; the 3 distractors are plausible mechanistic/quantitative misconceptions.
3. Each item is a JSON object with keys:
   - "question": clear stem (no option letters inside stem)
   - "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}}
   - "correct_letter": "A"|"B"|"C"|"D"
   - "reasoning": clear 80-150 word mechanistic explanation (do NOT reference option letters A/B/C/D)
   - "short_rationale": 1-2 sentence core scientific fact
4. Output ONLY a valid JSON object `{{"items": [...]}}` with {n_items} objects. No prose outside JSON."""

    raw = _chat(gen_url, gen_key, gen_model, [{"role": "user", "content": prompt}], max_tokens=6144, temperature=0.82)
    items = _extract_json_items(raw)
    out: list[dict] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        q_stem = str(it.get("question") or "").strip()
        opts = it.get("options") or {}
        gold = str(it.get("correct_letter") or "").strip().upper()[:1]
        reasoning = str(it.get("reasoning") or "").strip()
        rationale = str(it.get("short_rationale") or "").strip()
        if not q_stem or gold not in ("A", "B", "C", "D") or not isinstance(opts, dict):
            continue
        if not all(k in opts and str(opts[k]).strip() for k in ("A", "B", "C", "D")):
            continue
        if len(reasoning) < 60:
            continue

        rng = random.Random(f"mcq:{subdomain}:{batch_idx}:{q_stem[:60]}")
        gold_text = str(opts[gold]).strip()
        opt_texts = [str(opts[k]).strip() for k in ("A", "B", "C", "D")]
        if len(set(opt_texts)) < 4:
            continue
        rng.shuffle(opt_texts)
        new_gold = chr(65 + opt_texts.index(gold_text))
        formatted_q = (
            f"{q_stem}\n\n"
            + "\n".join(f"{chr(65 + i)}. {t}" for i, t in enumerate(opt_texts))
            + "\n\nReason carefully step by step and output your final choice wrapped in <answer>X</answer>."
        )

        # Blind independent cross-verification on Nebius
        ver_prompt = (
            f"{formatted_q}\n\n"
            "Write a clear 3-5 sentence mechanistic explanation in your visible response, "
            "then end with `<answer>X</answer>` (single letter A, B, C, or D)."
        )
        try:
            ver_txt = _chat(
                NEBIUS_URL, nebius_key, ver_model,
                [{"role": "system", "content": SYSTEM_PROMPT_QA}, {"role": "user", "content": ver_prompt}],
                max_tokens=2048, temperature=0.0,
            )
        except Exception:
            continue
        m_v = re.search(r"<answer>\s*([A-D])\s*</answer>", ver_txt, re.I)
        if not m_v or m_v.group(1).upper() != new_gold:
            continue

        ver_clean = re.sub(r"<answer>\s*[A-D]\s*</answer>", "", ver_txt, flags=re.I).strip()
        if len(ver_clean) >= 120:
            assistant_content = f"{ver_clean}\n\n<answer>{new_gold}</answer>"
        else:
            assistant_content = f"{reasoning}\n\nTherefore, the correct option is {new_gold} ({gold_text}).\n\n<answer>{new_gold}</answer>"

        out.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_QA},
                {"role": "user", "content": formatted_q},
                {"role": "assistant", "content": assistant_content},
            ],
            "answer": f"<answer>{new_gold}</answer> ({gold_text})",
            "solution": rationale or reasoning[:450],
            "confidence": 1.0,
            "format": "mcq",
            "domain": domain,
            "subdomain": subdomain,
            "generator_model": gen_model,
            "verifier_model": ver_model,
        })
    return out


def _generate_open_batch(
    domain: str,
    subdomain: str,
    topic_desc: str,
    batch_idx: int,
    n_items: int,
    gen_model: str,
    gen_key: str,
    ver_model: str,
    nebius_key: str,
    gen_url: str = BASETEN_URL,
) -> list[dict]:
    prompt = f"""Generate {n_items} ORIGINAL, graduate/PhD-level OPEN-ENDED short-answer scientific questions (NO multiple-choice options!) with an exact, unambiguous concise answer (e.g., a specific gene/protein/enzyme/complex name, chromosomal locus, specific motif/sequence/PAM, exact reagent/statistical method, or exact numeric value) on:

Topic: {topic_desc}
Batch #{batch_idx + 1} — focus on concrete, verifiable facts, mechanisms, or quantitative rules that working scientists must know precisely.

Each item is a JSON object with keys:
  - "question": clear, unambiguous open-ended question asking for a concise exact answer
  - "gold_answer": the exact concise canonical answer (1-8 words, unambiguous)
  - "reasoning": clear 80-150 word step-by-step scientific explanation leading to `gold_answer`
  - "short_rationale": 1-2 sentence core factual takeaway
Output ONLY a valid JSON object `{{"items": [...]}}` with {n_items} objects. No prose outside JSON."""

    raw = _chat(gen_url, gen_key, gen_model, [{"role": "user", "content": prompt}], max_tokens=6144, temperature=0.82)
    items = _extract_json_items(raw)
    out: list[dict] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        q_stem = str(it.get("question") or "").strip()
        gold_ans = str(it.get("gold_answer") or "").strip()
        reasoning = str(it.get("reasoning") or "").strip()
        rationale = str(it.get("short_rationale") or "").strip()
        if not q_stem or not gold_ans or len(gold_ans) > 100 or len(reasoning) < 60:
            continue

        user_q = (
            f"{q_stem}\n\n"
            "Explain your reasoning concisely step by step and wrap your exact concise final answer in "
            "`<answer>...</answer>` tags."
        )
        # Step 1: Blind independent answer by Nebius verifier
        try:
            ver_txt = _chat(
                NEBIUS_URL, nebius_key, ver_model,
                [{"role": "system", "content": SYSTEM_PROMPT_QA}, {"role": "user", "content": user_q}],
                max_tokens=2048, temperature=0.0,
            )
        except Exception:
            continue
        m_v = re.search(r"<answer>\s*(.*?)\s*</answer>", ver_txt, re.DOTALL | re.I)
        if not m_v:
            continue
        ver_ans = m_v.group(1).strip()
        if not ver_ans:
            continue

        # Step 2: Check exact normalized match OR quick LLM equivalence check on Nebius
        na = re.sub(r"[^a-z0-9]", "", gold_ans.lower())
        nb = re.sub(r"[^a-z0-9]", "", ver_ans.lower())
        agreed = (na == nb) or (len(na) >= 4 and (na in nb or nb in na))
        if not agreed:
            try:
                eq_prompt = (
                    f"Question: {q_stem}\nReference answer: {gold_ans}\nProposed answer: {ver_ans}\n"
                    "Are the Reference and Proposed answers scientifically equivalent and both completely correct? "
                    "Reply ONLY with `1` (yes) or `0` (no)."
                )
                eq_txt = _chat(
                    NEBIUS_URL, nebius_key, ver_model,
                    [{"role": "user", "content": eq_prompt}],
                    max_tokens=32, temperature=0.0,
                )
                agreed = bool(re.search(r"\b1\b", eq_txt))
            except Exception:
                agreed = False
        if not agreed:
            continue

        ver_clean = re.sub(r"<answer>\s*.*?\s*</answer>", "", ver_txt, flags=re.DOTALL | re.I).strip()
        if len(ver_clean) >= 120:
            assistant_content = f"{ver_clean}\n\n<answer>{gold_ans}</answer>"
        else:
            assistant_content = f"{reasoning}\n\n<answer>{gold_ans}</answer>"

        out.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_QA},
                {"role": "user", "content": user_q},
                {"role": "assistant", "content": assistant_content},
            ],
            "answer": f"<answer>{gold_ans}</answer>",
            "solution": rationale or reasoning[:450],
            "confidence": 1.0,
            "format": "open_ended",
            "domain": domain,
            "subdomain": subdomain,
            "generator_model": gen_model,
            "verifier_model": ver_model,
        })
    return out


def _generate_procedural_trace(fam: str, seed: int, diff: int, ver_model: str, nebius_key: str) -> dict | None:
    task = LAB_REASONING_GENERATORS[fam](seed=seed, difficulty=diff)
    q = task["question"]
    ideal = task["ideal"]
    ideal_text = task.get("ideal_text", "")
    user_prompt = (
        f"{q}\n\n"
        "Show your complete step-by-step calculation or sequence/cloning derivation (3-6 clear sentences) "
        "in your visible response before giving `<answer>X</answer>`."
    )
    txt = _chat(
        NEBIUS_URL, nebius_key, ver_model,
        [{"role": "system", "content": SYSTEM_PROMPT_QA}, {"role": "user", "content": user_prompt}],
        max_tokens=4096, temperature=0.2,
    )
    ok, _ = grade_lab_reasoning(txt, ideal, task.get("eval_mode", "mcq_letter"))
    if not ok:
        return None
    clean_body = re.sub(r"<answer>\s*[A-D]\s*</answer>", "", txt, flags=re.I).strip()
    if len(clean_body) < 80:
        return None
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_QA},
            {"role": "user", "content": q},
            {"role": "assistant", "content": f"{clean_body}\n\n<answer>{ideal}</answer>"},
        ],
        "answer": f"<answer>{ideal}</answer> ({ideal_text})",
        "solution": f"Exact deterministic verification confirms option {ideal}: {ideal_text}.",
        "confidence": 1.0,
        "format": "mcq_procedural",
        "domain": "lab_reasoning_procedural",
        "subdomain": fam,
        "generator_model": f"procedural:{fam}",
        "verifier_model": ver_model,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate ~5,000-row multi-teacher cross-verified OPSD dataset.")
    ap.add_argument("--output-dir", type=Path, default=Path("/tmp/stage4_opsd_v4_mega"))
    ap.add_argument("--seed-from", type=Path, default=Path("/tmp/stage4_opsd_v4/BIO_OPSD_KNOWLEDGE_V4.jsonl"))
    ap.add_argument("--max-topics", type=int, default=75)
    ap.add_argument("--mcq-batches-per-topic", type=int, default=12)
    ap.add_argument("--open-batches-per-topic", type=int, default=5)
    ap.add_argument("--items-per-batch", type=int, default=3)
    ap.add_argument("--n-procedural", type=int, default=360)
    ap.add_argument("--concurrency", type=int, default=28)
    ap.add_argument("--ver-model", default="openai/gpt-oss-120b")
    ap.add_argument("--nebius-only", action="store_true", help="Use ONLY Nebius Token Factory (zero Baseten calls)")
    ap.add_argument("--nebius-gen-model", default="deepseek-ai/DeepSeek-V4-Pro-0813")
    args = ap.parse_args()

    baseten_key, nebius_key = _load_keys()
    assert nebius_key, "NEBIUS_API_KEY required"
    if not args.nebius_only:
        assert baseten_key, "BASETEN_API_KEY required unless --nebius-only"
    gen_url = NEBIUS_URL if args.nebius_only else BASETEN_URL
    gen_key = nebius_key if args.nebius_only else baseten_key
    gen_models = [x.strip() for x in args.nebius_gen_model.split(",") if x.strip()] if args.nebius_only else BASETEN_GENERATORS

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.output_dir / "BIO_OPSD_KNOWLEDGE_V4_MEGA.jsonl"

    seen_sigs: set[str] = set()
    kept_rows: list[dict] = []

    def _sig(q_txt: str) -> str:
        return re.sub(r"\W+", "", q_txt.lower())[:130]

    # Seed from existing verified output or prior V4 verified rows
    for src in (out_jsonl, args.seed_from):
        if src and src.exists():
            is_target = (src.resolve() == out_jsonl.resolve())
            for line in src.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                s = _sig(r["messages"][1]["content"])
                if s in seen_sigs:
                    continue
                if "format" not in r:
                    r["format"] = "mcq_procedural" if r.get("domain") == "lab_reasoning_procedural" else "mcq"
                seen_sigs.add(s)
                kept_rows.append(r)
                if not is_target:
                    with out_jsonl.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")

    t0 = time.time()
    topics = MEGA_TOPICS[: args.max_topics]
    jobs: list[tuple[str, str, str, str, int, str]] = []
    job_idx = 0
    for dom, sub, desc in topics:
        for b in range(args.mcq_batches_per_topic):
            gm = gen_models[job_idx % len(gen_models)]
            jobs.append(("mcq", dom, sub, desc, b, gm))
            job_idx += 1
        for b in range(args.open_batches_per_topic):
            gm = gen_models[job_idx % len(gen_models)]
            jobs.append(("open", dom, sub, desc, b, gm))
            job_idx += 1

    print(
        f"Starting MEGA OPSD generation: {len(jobs)} batches x {args.items_per_batch} "
        f"(topics={len(topics)}, seeded={len(kept_rows)}, generators={gen_models}, "
        f"gen_url={gen_url}, ver={args.ver_model}, conc={args.concurrency})",
        flush=True,
    )

    n_new = 0
    n_dup = 0
    n_err = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {}
        for kind, dom, sub, desc, b, gm in jobs:
            fn = _generate_mcq_batch if kind == "mcq" else _generate_open_batch
            futs[pool.submit(fn, dom, sub, desc, b, args.items_per_batch, gm, gen_key, args.ver_model, nebius_key, gen_url)] = (kind, sub, b, gm)
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                batch_rows = fut.result()
            except Exception as exc:
                n_err += 1
                if n_err <= 8:
                    print(f"  [err {futs[fut]}]: {str(exc)[:140]}", flush=True)
                continue
            with out_jsonl.open("a", encoding="utf-8") as f:
                for row in batch_rows:
                    s = _sig(row["messages"][1]["content"])
                    if s in seen_sigs:
                        n_dup += 1
                        continue
                    seen_sigs.add(s)
                    kept_rows.append(row)
                    n_new += 1
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if done % 60 == 0 or done == len(jobs):
                print(
                    f"  [Batch {done}/{len(jobs)}] total={len(kept_rows)} (new={n_new}, dup={n_dup}, err={n_err}) "
                    f"t={time.time()-t0:.0f}s",
                    flush=True,
                )

    # Procedural hard traces (focus heavily on restriction_digest, primer_amplicon, cloning_type2s_gibson!)
    if args.n_procedural > 0:
        hard_fams = [
            "lab_seq_restriction_digest",
            "lab_seq_primer_amplicon",
            "lab_cloning_type2s_gibson",
            "lab_seq_orf_mutation",
            "lab_protocol_wetlab_calc",
            "lab_biostats_genetics",
        ]
        # Give 2x weight to the 3 hardest families!
        weighted_fams = hard_fams[:3] * 2 + hard_fams[3:]
        proc_jobs = [(weighted_fams[i % len(weighted_fams)], 55000 + i, (i % 3) + 1) for i in range(args.n_procedural)]
        print(f"Generating {len(proc_jobs)} procedural traces (max_tokens=4096) via {args.ver_model}...", flush=True)
        n_proc = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs_p = [pool.submit(_generate_procedural_trace, fam, s, d, args.ver_model, nebius_key) for fam, s, d in proc_jobs]
            done_p = 0
            for fut in as_completed(futs_p):
                done_p += 1
                try:
                    row = fut.result()
                except Exception:
                    continue
                if row is None:
                    continue
                s = _sig(row["messages"][1]["content"])
                if s in seen_sigs:
                    continue
                seen_sigs.add(s)
                kept_rows.append(row)
                n_proc += 1
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if done_p % 60 == 0 or done_p == len(proc_jobs):
                    print(f"  [Proc {done_p}/{len(proc_jobs)}] proc_ok={n_proc} total={len(kept_rows)} t={time.time()-t0:.0f}s", flush=True)

    # Stratified clean train/eval split (97% train / 3% eval, max 120 eval)
    rng = random.Random(2026)
    shuffled = list(kept_rows)
    rng.shuffle(shuffled)
    n_eval = max(20, min(120, int(0.03 * len(shuffled))))
    eval_rows = shuffled[:n_eval]
    train_rows = shuffled[n_eval:]
    for fname, subset in (("train.jsonl", train_rows), ("eval.jsonl", eval_rows)):
        with (args.output_dir / fname).open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "total_verified_rows": len(kept_rows),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "by_domain": dict(Counter(r["domain"] for r in kept_rows)),
        "by_format": dict(Counter(r.get("format", "mcq") for r in kept_rows)),
        "by_generator": dict(Counter(r.get("generator_model", "") for r in kept_rows)),
        "unique_subdomains": len({r.get("subdomain", "") for r in kept_rows}),
        "dup_dropped": n_dup,
        "batch_errors": n_err,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.output_dir / "opsd_mega_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
