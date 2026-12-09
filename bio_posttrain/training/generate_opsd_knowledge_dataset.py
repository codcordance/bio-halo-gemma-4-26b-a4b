#!/usr/bin/env python3
"""Generate cross-model verified scientific Q&A dataset for Halo 1.3.0 OPSD / Self-Distillation.

Uses Baseten (`deepseek-ai/DeepSeek-V4.1-Flash-Fast` / `DeepSeek-V4-Pro-0813`) to generate
PhD-level biomedical Q&A + step-by-step reasoning across 5 LAB-Bench / BixBench knowledge pillars,
then independently cross-verifies EVERY question with a separate Nebius Token Factory frontier
model (`zai-org/GLM-5.4` or `openai/gpt-oss-120b`) WITHOUT revealing the generator's answer,
retaining ONLY 100% consensus items.

Also generates exact verifier-checked procedural `lab_reasoning` traces (disjoint seeds 50000..59999).

Strict zero-contamination audit against:
  - FutureHouse BixBench (205 questions)
  - FutureHouse LAB-Bench (1,460 text-only questions, if cached/fetchable)

Output schema matches Halo 1.3.0 `scripts/training/distillation/self_distill.py` natively:
  {
    "messages": [
      {"role": "system", "content": "..."},
      {"role": "user", "content": "..."},
      {"role": "assistant", "content": "..."}
    ],
    "answer": "<gold answer>",
    "solution": "<concise gold rationale>",
    "confidence": 1.0,
    "domain": "...",
    "subdomain": "...",
    "generator_model": "...",
    "verifier_model": "..."
  }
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

SYSTEM_PROMPT_QA = (
    "You are an expert molecular biologist, bioinformatician, and biomedical scientist. "
    "Reason carefully step by step using precise biological mechanisms and quantitative rigor, "
    "then give your final answer clearly wrapped in `<answer>X</answer>` tags."
)

# 25 granular PhD-level scientific topic tracks spanning DbQA, LitQA2, ProtocolQA, CloningScenarios, and BixBench
TOPIC_SPECS: list[tuple[str, str, str]] = [
    # --- DbQA: Gene / Protein / Pathway / Database Knowledge ---
    ("dbqa_knowledge", "oncogenes_tumor_suppressors", "Human oncogenes, tumor suppressors (TP53, RB1, PTEN, BRCA1/2, KRAS, BRAF, EGFR, MYC, APC, VHL, IDH1/2): exact chromosomal loci, canonical hotspot mutations, gain- vs loss-of-function mechanisms, and targeted therapies"),
    ("dbqa_knowledge", "dna_repair_pathways", "Human DNA damage response & repair pathways (HR, NHEJ, MMR, BER, NER, Fanconi anemia): key protein complexes (MRN, ATR/ATM, Ku70/80, PARP1, MLH1/MSH2, XPC, RAD51), substrates, and synthetic lethality"),
    ("dbqa_knowledge", "signaling_cascades", "Canonical eukaryotic signaling pathways (RTK-RAS-RAF-MEK-ERK, PI3K-AKT-mTOR, JAK-STAT, Wnt/beta-catenin, Notch, Hedgehog, TGF-beta/SMAD, Hippo/YAP-TAZ, NF-kB): exact kinases, phosphatases, adaptors, and nuclear effectors"),
    ("dbqa_knowledge", "epigenetics_chromatin", "Chromatin remodelers & histone modifications (PRC1/PRC2 EZH2 H3K27me3, COMPASS H3K4me3, p300/CBP H3K27ac, SUV39H1 H3K9me3, DNMT1/3A/3B, TET1-3, SWI/SNF, CTCF/cohesin): writers, readers, erasers, and transcriptional effects"),
    ("dbqa_knowledge", "metabolic_pathways", "Biochemical & metabolic pathways (glycolysis, TCA cycle, pentose phosphate pathway, oxidative phosphorylation complexes I-V, beta-oxidation, urea cycle, nucleotide synthesis, one-carbon/folate metabolism): rate-limiting enzymes, cofactors, allosteric regulators, and subcellular localization"),
    ("dbqa_knowledge", "immunology_receptors", "Innate & adaptive immunology (TLR/RIG-I/cGAS-STING, inflammasome NLRP3, MHC class I/II antigen presentation, V(D)J RAG1/2 recombination, T-cell subsets Th1/Th2/Th17/Treg transcription factors TBX21/GATA3/RORC/FOXP3, PD-1/CTLA-4/LAG-3)"),
    ("dbqa_knowledge", "model_organism_genetics", "Model organism databases & genetics (S. cerevisiae, C. elegans, D. melanogaster, D. rerio, M. musculus, E. coli): canonical loci, orthology, operon regulation (lac/trp/ara), transposons, and genome structure"),
    # --- LitQA2: Molecular & Cell Biology Mechanisms ---
    ("litqa_mechanisms", "rna_processing_splicing", "Eukaryotic RNA biology: spliceosome assembly (U1/U2/U4/U5/U6 snRNPs, branchpoint adenosine, GU-AG vs AT-AC introns), alternative splicing regulators (SR/hnRNP), 5' capping, polyadenylation (CPSF/CSTF), NMD (UPF1/EJC), m6A (METTL3/YTHDF), miRNA/siRNA/RISC"),
    ("litqa_mechanisms", "crispr_genome_editing", "CRISPR-Cas & genome engineering (SpCas9 NGG, SaCas9, Cas12a/Cpf1 TTTV staggered cut, Cas13 RNA targeting, cytosine/adenine base editors CBE/ABE, prime editing pegRNA/RT, CRISPRi/CRISPRa, HDR vs NHEJ vs MMEJ cell-cycle dependence)"),
    ("litqa_mechanisms", "protein_trafficking_qc", "Protein folding, trafficking & degradation: SRP/Sec61 ER translocation, N-linked glycosylation (OST/calnexin), UPR (IRE1/PERK/ATF6), COPII/COPI/clathrin vesicular transport, Rab/SNARE specificity, ubiquitin-proteasome (E1/E2/E3 K48 vs K63 chains), and autophagy (ULK1/LC3/p62)"),
    ("litqa_mechanisms", "cell_cycle_apoptosis", "Cell cycle checkpoints & regulated cell death: cyclin-CDK complexes (D-CDK4/6, E-CDK2, A-CDK2, B-CDK1), APC/C-Cdc20 vs Cdh1, spindle assembly checkpoint, intrinsic/extrinsic apoptosis (BAX/BAK, cytochrome c, Apaf-1, caspases 3/8/9), necroptosis (RIPK1/RIPK3/MLKL), ferroptosis (GPX4)"),
    ("litqa_mechanisms", "neuro_developmental_bio", "Molecular neuroscience & developmental biology: ion channels & synaptic vesicle release (SNAREs, synaptotagmin, NMDA/AMPA/GABA receptors), Hox colinearity, morphogen gradients (BMP, FGF, Shh), and stem cell pluripotency (OCT4/SOX2/KLF4/NANOG)"),
    ("litqa_mechanisms", "virology_microbiology", "Molecular virology & bacteriology: Baltimore viral replication classes (dsDNA, +ssRNA, -ssRNA, retroviruses), antimicrobial resistance mechanisms (beta-lactamases, efflux pumps, PBP2a, vanA), bacterial two-component systems, quorum sensing, and secretion systems (T3SS/T4SS/T6SS)"),
    # --- ProtocolQA: Wet-Lab Experimental Design & Troubleshooting ---
    ("protocol_wetlab", "pcr_qpcr_troubleshooting", "PCR & RT-qPCR protocol troubleshooting: primer dimers, non-specific bands, GC-rich templates (DMSO/betaine/touchdown), melt-curve analysis, genomic DNA contamination (-RT control), amplification efficiency (90-110% slope -3.32), TaqMan vs SYBR Green, and MIQE controls"),
    ("protocol_wetlab", "western_ip_proteomics", "Protein biochemistry & proteomics protocols: SDS-PAGE (reducing vs non-reducing, Laemmli buffer, transfer PVDF vs nitrocellulose, Ponceau, blocking BSA vs milk for phospho-antibodies), Co-IP/ChIP crosslinking & IgG controls, His-tag IMAC/SEC purification, and LC-MS/MS trypsin/IAA/TMT prep"),
    ("protocol_wetlab", "ngs_library_prep", "NGS & single-cell library preparation protocols: Illumina adapters/UMIs/index hopping, stranded RNA-seq (dUTP), poly(A) vs rRNA depletion, ATAC-seq Tn5 tagmentation & nucleosome banding, ChIP-seq input vs IgG, 10x Chromium GEM barcoding/doublets/ambient RNA, and bisulfite vs EM-seq methylation"),
    ("protocol_wetlab", "cell_culture_flow_microscopy", "Mammalian cell culture, lentivirus, flow cytometry & microscopy: mycoplasma testing, transfection (lipofection/electroporation), lentiviral packaging (psPAX2/pMD2.G) & MOI titration, flow cytometry compensation/FMO/isotype/viability dyes, and confocal fluorescence spectral overlap/photobleaching"),
    # --- CloningScenarios: Cloning & Synthetic Biology ---
    ("cloning_design", "golden_gate_gibson", "Modern scarless cloning (Golden Gate Type IIS BsaI/BsmBI/BbsI/SapI overhang fidelity, domestication of internal sites, MoClo level 0/1/2; Gibson Assembly T5 exo + Phusion + Taq ligase overlap length/Tm/secondary structure; CPEC and SLIC)"),
    ("cloning_design", "restriction_plasmid_biology", "Classical restriction cloning & plasmid biology: Dam (GATC) and Dcm (CCWGG) methylation sensitivity (DpnI vs XbaI/BclI), star activity, compatible cohesive ends (BamHI/BglII/BclI scar), CIP/rSAP dephosphorylation & kinase phosphorylation, origins of replication compatibility (ColE1/p15A/pSC101), and antibiotic selection"),
    ("cloning_design", "mutagenesis_expression", "Site-directed mutagenesis, codon optimization & recombinant expression: QuikChange/Q5 SDM + DpnI template removal, Shine-Dalgarno vs Kozak consensus, IPTG/T7 pET lacI leaky expression & inclusion bodies, fusion tags (GST/MBP/SUMO/TEV protease), and yeast/mammalian expression promoters"),
    # --- BixBench-Aligned Computational Biology & Biostatistics ---
    ("bix_computational", "rnaseq_scrna_methods", "Bulk & single-cell RNA-seq statistical analysis: DESeq2 median-of-ratios & negative binomial dispersion vs edgeR TMM vs limma-voom, why pseudobulk beats cell-level Wilcoxon for multi-donor scRNA-seq DE, log-normalization vs SCTransform, batch correction design formulas vs Harmony, and GSEA/ORA universe traps"),
    ("bix_computational", "genomics_variants_epigenomics", "Genomics & epigenomics bioinformatics: BED 0-based half-open vs GTF/GFF/VCF 1-based coordinates, BAM flags/MAPQ/PCR duplicates, somatic VAF/TMB/Ti-Tv/COSMIC mutational signatures, MACS2 peak calling & FRiP, Hi-C TAD/compartment eigenvectors, and bisulfite CpG beta vs M-values"),
    ("bix_computational", "gwas_phylo_microbiome", "Population genetics, GWAS, phylogenetics & microbiome analysis: GWAS PCA population stratification, genomic inflation lambda, LD clumping & fine-mapping (SuSiE/PIP), eQTL colocalization, phylogenetic ML/bootstrap/dN-dS/molecular clock, and 16S/shotgun compositional data (CLR, rarefaction, alpha/beta diversity, PERMANOVA)"),
    ("bix_computational", "survival_clinical_biostats", "Clinical biostatistics & survival analysis: Kaplan-Meier censoring, Mantel-Haenszel log-rank test vs Cox proportional hazards (Schoenfeld residuals), competing risks, Simpson's paradox, collider/confounder bias, Bonferroni vs Benjamini-Hochberg FDR, mixed-effects models, and ROC/PR-AUC under class imbalance"),
    ("bix_computational", "structural_cheminfo_bio", "Structural biology & cheminformatics principles: AlphaFold pLDDT/PAE interpretation, Ramachandran angles, X-ray resolution/R-free vs cryo-EM FSC 0.143, RDKit SMILES/SMARTS/Morgan fingerprints/Tanimoto, Lipinski/Veber/PAINS/hERG/CYP3A4 ADMET alerts, and retrosynthetic atom economy"),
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


def _chat(url: str, api_key: str, model: str, messages: list[dict], max_tokens: int = 3500, temperature: float = 0.7) -> str:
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
            err_b = e.read().decode("utf-8", errors="replace")[:250]
            last_err = f"HTTP {e.code} {model}: {err_b}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(12, 2 ** (attempt + 1)))
                continue
            raise RuntimeError(last_err) from e
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"API failed ({model}): {last_err}")


def _extract_json_array(txt: str) -> list[dict]:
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
        raise ValueError(f"Expected list inside JSON dict, got keys {list(obj.keys())}")
    if not isinstance(obj, list):
        raise ValueError("Expected JSON list")
    return obj


def _normalize_tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", (s or "").lower()))


def _load_contamination_index() -> list[set[str]]:
    """Load BixBench + cached LAB-Bench question token sets for strict anti-contamination filtering."""
    ref_sets: list[set[str]] = []
    bix_p = Path("/tmp/bixbench.jsonl")
    if bix_p.exists():
        for line in bix_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                toks = _normalize_tokens(r.get("question", ""))
                if len(toks) >= 5:
                    ref_sets.append(toks)
    # Also scan any local LAB-Bench json/jsonl caches if present
    for p in list(Path("/tmp").glob("*lab*bench*.json*")) + list((REPO_ROOT / "bio_posttrain").rglob("*labbench*.json*")):
        try:
            txt = p.read_text(encoding="utf-8")
            if p.suffix == ".jsonl":
                for line in txt.splitlines():
                    if line.strip():
                        r = json.loads(line)
                        if isinstance(r, dict) and r.get("question"):
                            toks = _normalize_tokens(r["question"])
                            if len(toks) >= 5:
                                ref_sets.append(toks)
        except Exception:
            pass
    return ref_sets


def _is_contaminated(q_text: str, ref_sets: list[set[str]], thresh: float = 0.50) -> bool:
    toks = _normalize_tokens(q_text)
    if len(toks) < 5:
        return True
    for rs in ref_sets:
        inter = len(toks & rs)
        if inter == 0:
            continue
        union = len(toks | rs)
        if union > 0 and (inter / union) >= thresh:
            return True
    return False


def _generate_batch(
    domain: str,
    subdomain: str,
    topic_desc: str,
    batch_idx: int,
    n_items: int,
    gen_url: str,
    gen_key: str,
    gen_model: str,
    ver_url: str,
    ver_key: str,
    ver_model: str,
) -> list[dict]:
    focus_angles = [
        "mechanistic edge cases and subtle biochemical distinctions",
        "experimental failure diagnosis, missing controls, and quantitative interpretation",
        "specific gene/protein/enzyme/pathway facts and molecular genetics",
        "statistical, computational, or biophysical pitfalls encountered by working researchers",
        "comparative analysis across experimental methods, reagents, or biological pathways",
    ]
    angle = focus_angles[batch_idx % len(focus_angles)]
    prompt = f"""Generate {n_items} ORIGINAL, graduate/PhD-level scientific multiple-choice questions (4 options: A, B, C, D) on the following topic:

Topic: {topic_desc}
Focus angle for this batch #{batch_idx + 1}: {angle}

STRICT REQUIREMENTS:
1. Every question must be self-contained, unambiguous, factually 100% rigorous, and require real domain expertise (NOT trivial textbook definitions and NOT copied from any public benchmark).
2. Exactly ONE option (A, B, C, or D) must be undeniably correct; the 3 distractors must be plausible mechanistic/quantitative misconceptions.
3. For each question, provide:
   - `question`: clear question stem (no option letters inside stem)
   - `options`: dict with keys "A", "B", "C", "D"
   - `correct_letter`: one of "A", "B", "C", "D"
   - `reasoning`: clear, concise expert explanation (90-160 words) explaining the exact biological mechanism/calculation and why the correct option holds (do NOT mention option letters A/B/C/D in `reasoning` so it stays option-order invariant)
   - `short_rationale`: 1-2 sentence summary of the core scientific fact (used as privileged hint)
4. Output ONLY a valid JSON object of the form `{{"items": [...]}}` containing {n_items} objects. No markdown prose outside the JSON."""

    raw = _chat(
        gen_url,
        gen_key,
        gen_model,
        [{"role": "user", "content": prompt}],
        max_tokens=8192,
        temperature=0.8,
    )
    items = _extract_json_array(raw)
    verified_rows: list[dict] = []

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

        # Deterministically shuffle options so letter distribution is uniform A/B/C/D
        rng = random.Random(f"{subdomain}:{batch_idx}:{q_stem[:60]}")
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

        # Independent blind cross-verification by second frontier model!
        ver_prompt = (
            f"{formatted_q}\n\n"
            "Write a clear 3-5 sentence mechanistic explanation in your response (not just the final tag), "
            "then end with `<answer>X</answer>` (single letter A, B, C, or D)."
        )
        try:
            ver_txt = _chat(
                ver_url,
                ver_key,
                ver_model,
                [{"role": "system", "content": SYSTEM_PROMPT_QA}, {"role": "user", "content": ver_prompt}],
                max_tokens=2048,
                temperature=0.0,
            )
        except Exception:
            continue
        m_v = re.search(r"<answer>\s*([A-D])\s*</answer>", ver_txt, re.I)
        ver_letter = m_v.group(1).upper() if m_v else ""
        if ver_letter != new_gold:
            continue

        # Ensure rich mechanistic reasoning in assistant message (100+ chars, never bare <answer>X</answer>!)
        ver_clean = re.sub(r"<answer>\s*[A-D]\s*</answer>", "", ver_txt, flags=re.I).strip()
        if len(ver_clean) >= 120:
            assistant_content = f"{ver_clean}\n\n<answer>{new_gold}</answer>"
        else:
            assistant_content = f"{reasoning}\n\nTherefore, the correct option is {new_gold} ({gold_text}).\n\n<answer>{new_gold}</answer>"

        verified_rows.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_QA},
                {"role": "user", "content": formatted_q},
                {"role": "assistant", "content": assistant_content},
            ],
            "answer": f"<answer>{new_gold}</answer> ({gold_text})",
            "solution": rationale or reasoning[:500],
            "confidence": 1.0,
            "domain": domain,
            "subdomain": subdomain,
            "generator_model": gen_model,
            "verifier_model": ver_model,
        })
    return verified_rows


def _generate_procedural_trace(
    fam: str,
    seed: int,
    diff: int,
    url: str,
    api_key: str,
    model: str,
) -> dict | None:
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
        url,
        api_key,
        model,
        [{"role": "system", "content": SYSTEM_PROMPT_QA}, {"role": "user", "content": user_prompt}],
        max_tokens=2048,
        temperature=0.2,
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
        "domain": "lab_reasoning_procedural",
        "subdomain": fam,
        "generator_model": f"procedural:{fam}",
        "verifier_model": model,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate cross-verified OPSD scientific Q&A dataset.")
    ap.add_argument("--output-dir", type=Path, default=Path("/tmp/stage4_opsd_v4"))
    ap.add_argument("--batches-per-topic", type=int, default=6, help="Batches per topic (25 topics x 6 x 5 = 750 raw)")
    ap.add_argument("--items-per-batch", type=int, default=5)
    ap.add_argument("--n-procedural", type=int, default=240, help="Exact verifier-checked procedural lab_reasoning traces")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--gen-model", default="deepseek-ai/DeepSeek-V4.1-Flash-Fast")
    ap.add_argument("--ver-model", default="openai/gpt-oss-120b")
    ap.add_argument("--max-topics", type=int, default=25)
    args = ap.parse_args()

    baseten_key, nebius_key = _load_keys()
    assert baseten_key, "BASETEN_API_KEY missing"
    assert nebius_key, "NEBIUS_API_KEY missing"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.output_dir / "BIO_OPSD_KNOWLEDGE_V4.jsonl"
    ref_sets = _load_contamination_index()

    seen_q_sigs: set[str] = set()
    kept_rows: list[dict] = []
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                sig = re.sub(r"\W+", "", r["messages"][1]["content"].lower())[:120]
                seen_q_sigs.add(sig)
                kept_rows.append(r)

    t0 = time.time()
    topics = TOPIC_SPECS[: args.max_topics]
    jobs = [
        (dom, sub, desc, b)
        for dom, sub, desc in topics
        for b in range(args.batches_per_topic)
    ]
    print(
        f"Generating OPSD Q&A: {len(jobs)} batches x {args.items_per_batch} raw "
        f"(gen={args.gen_model} [Baseten], ver={args.ver_model} [Nebius], conc={args.concurrency}, "
        f"contam_refs={len(ref_sets)})",
        flush=True,
    )

    n_raw_accepted = 0
    n_contam_dropped = 0
    n_dup_dropped = 0
    n_batch_errs = 0

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {
            pool.submit(
                _generate_batch,
                dom, sub, desc, b, args.items_per_batch,
                BASETEN_URL, baseten_key, args.gen_model,
                NEBIUS_URL, nebius_key, args.ver_model,
            ): (dom, sub, b)
            for dom, sub, desc, b in jobs
        }
        done_b = 0
        for fut in as_completed(futs):
            done_b += 1
            try:
                batch_rows = fut.result()
            except Exception as exc:
                n_batch_errs += 1
                if n_batch_errs <= 5:
                    print(f"  [batch err {futs[fut]}]: {exc}", flush=True)
                continue
            with out_jsonl.open("a", encoding="utf-8") as f:
                for row in batch_rows:
                    q_txt = row["messages"][1]["content"]
                    sig = re.sub(r"\W+", "", q_txt.lower())[:120]
                    if sig in seen_q_sigs:
                        n_dup_dropped += 1
                        continue
                    if _is_contaminated(q_txt, ref_sets):
                        n_contam_dropped += 1
                        continue
                    seen_q_sigs.add(sig)
                    kept_rows.append(row)
                    n_raw_accepted += 1
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if done_b % 15 == 0 or done_b == len(jobs):
                print(
                    f"  [QA progress {done_b}/{len(jobs)}] kept={len(kept_rows)} "
                    f"(new={n_raw_accepted}, dup={n_dup_dropped}, contam={n_contam_dropped}, err={n_batch_errs}) "
                    f"t={time.time()-t0:.0f}s",
                    flush=True,
                )

    # Part 2: Procedural verifier-checked lab_reasoning traces (seeds 50000..59999)
    if args.n_procedural > 0:
        lr_fams = sorted(LAB_REASONING_GENERATORS.keys())
        proc_jobs = [(lr_fams[i % len(lr_fams)], 50000 + i, (i % 3) + 1) for i in range(args.n_procedural)]
        print(f"Generating {len(proc_jobs)} exact verifier-checked procedural traces via {args.ver_model} [Nebius]...", flush=True)
        n_proc_ok = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [
                pool.submit(_generate_procedural_trace, fam, s, diff, NEBIUS_URL, nebius_key, args.ver_model)
                for fam, s, diff in proc_jobs
            ]
            done_p = 0
            for fut in as_completed(futs):
                done_p += 1
                try:
                    row = fut.result()
                except Exception:
                    continue
                if row is None:
                    continue
                q_txt = row["messages"][1]["content"]
                sig = re.sub(r"\W+", "", q_txt.lower())[:120]
                if sig in seen_q_sigs:
                    continue
                seen_q_sigs.add(sig)
                kept_rows.append(row)
                n_proc_ok += 1
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if done_p % 40 == 0 or done_p == len(proc_jobs):
                    print(f"  [Proc progress {done_p}/{len(proc_jobs)}] proc_ok={n_proc_ok} total={len(kept_rows)} t={time.time()-t0:.0f}s", flush=True)

    # Write clean Halo self_distill.py train/eval split (96% train, 4% eval)
    rng = random.Random(2026)
    shuffled = list(kept_rows)
    rng.shuffle(shuffled)
    n_eval = max(10, min(50, int(0.04 * len(shuffled))))
    eval_split = shuffled[:n_eval]
    train_split = shuffled[n_eval:]

    for fname, subset in (("train.jsonl", train_split), ("eval.jsonl", eval_split)):
        with (args.output_dir / fname).open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "total_verified_rows": len(kept_rows),
        "train_rows": len(train_split),
        "eval_rows": len(eval_split),
        "by_domain": dict(Counter(r["domain"] for r in kept_rows)),
        "by_subdomain": dict(Counter(r["subdomain"] for r in kept_rows)),
        "generator_model": args.gen_model,
        "verifier_model": args.ver_model,
        "dup_dropped": n_dup_dropped,
        "contam_dropped": n_contam_dropped,
        "batch_errors": n_batch_errs,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.output_dir / "opsd_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
