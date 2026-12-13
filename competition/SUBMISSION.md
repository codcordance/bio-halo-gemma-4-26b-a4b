# Submission

<!-- One page at most. Kept in sync with competition/submission.yaml. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Best-use tracks: `modal`, `nebius`, `openrouter`, `white-circle`
- Team lead: `@codcordance` (with `@ludocomito`, `@thecolorblue`, `@Just1777`)
- Branch of the public fork that holds the final code: `work`
- Champion checkpoint: `hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3` (`main` / `stage7-step55`, full `51.64 GB` `bf16` safetensors, `150` cumulative online RL steps)

## What changed and why

We built four verifiable multi-turn tool-use bio-chem RL environment suites under `bio_posttrain/` (`BioLab` multi-omics audits, `MolBio` synthetic biology design, `RetroGen` + official-tool `RetroEnv` retrosynthesis, and Oracle-B-validated `ChemOpt` MoLFormer-XL) with programmatic zero-contamination audits (`0` overlap against held-out/OOD tests), `pass@8`-calibrated task pools in the `2/8–5/8` learning band across `low`/`medium`/`high` reasoning efforts, and White Circle scientific-integrity scoring (`1,002` Offline-GRPO groups / `7,219` completions, `0` errors).

Using **Halo 1.3.0** (`bf16`, `hopper-1.3.0`, vLLM `0.32.0`, `gemma4-reasoning-effort.jinja`), we full-parameter post-trained `google/gemma-4-26B-A4B-it` along a clean pure-RL lineage: **Stage 1 Full-Param SFT** (`8× H200 EP=8`, `5,602` trajectories, `eval_acc 93.62%`) → **Stage 3 Online Env-GRPO** (`EP=4`, `55` steps) → **Stage 6 V7 Online Env-GRPO** (`EP=4`, `40` steps, `326` calibrated tasks, `submission_reward=0.0`, cum step `95`) → **Stage 7 V8 Multi-Effort Online Env-GRPO** (`EP=5` + `2× vLLM TP=2` on NVIDIA Brev `H100`, `55` steps, `458` multi-effort calibrated tasks, cum step `150`, `0` NaNs, live train pass strictly monotonic `45.25% → 57.00%`).

## Result

100% apples-to-apples evaluation (`0` errors on Base and Bio-Halo; Held-Out `20t`, `max_tokens=8192`, `effort=low`, `3` seeds; `RetroBench-150` `25t` & `Official RetroEnv-150` `30t` `effort=low`; `LAB-Bench 1,460` strict no-CoT `effort=off/none`, `T=0.0`; full 13-model tables in `bio_posttrain/reports/POSTTRAIN_EVAL_SUMMARY.md`):

| Benchmark | Base `Gemma-4-26B` | **Bio-Halo 26B (Ours)** | `Δ` vs Base | `GPT-6-Luna` (`low`) | `DeepSeek-V4.1` (`552B`) | `GLM-5.3` (`320B`) |
|---|---:|---:|---:|---:|---:|---:|
| **BioLab Held-Out (Primary, `54` eps)** | `74.07%` | **`81.48%`** | **`+7.41 pp`** | `75.93%` | `38.89%` | `24.07%` |
| **MolBio Held-Out (`54` eps)** | `51.85%` | **`57.41%`** *(sub `94.44%`)* | **`+5.56 pp`** | `59.26%` | `90.74%` | `62.96%` |
| **RetroGen Held-Out (`54` eps)** | `68.52%` | **`85.19%`** *(sub `100%`)* | **`+16.67 pp`** | `88.89%` | `90.74%` | `81.48%` |
| **3-Suite Held-Out Combined (`162` eps)** | `64.81%` | **`74.69%`** | **`+9.88 pp`** | `74.69%` | `73.46%` | `56.17%` |
| **RetroBench-150 RDKit-Cut (`25t`)** | `10.67%` | **`30.00%`** | **`2.81×`** | `22.67%` | `51.33%` | `28.67%` |
| **Official `RetroEnv-Curated` 150 (`30t`)** | `0.67%` | **`10.00%`** *(`11.33%` med)* | **`15.0×`** | `12.00%` | — | — |
| **LAB-Bench `1,460` OOD (no-CoT)** | `37.95%` *(mac `36.11%`)* | **`41.85%`** *(mac `42.39%`)* | **`+3.90 pp`** | `36.71%` | `49.11%` | — |

On BioLab Held-Out, Bio-Halo 26B also beats `GPT-6.1-Terra (low)` (`79.63%`) and `Qwen4-35B-A3B (low)` (`70.37%`). On LAB-Bench `effort=low`, Bio-Halo reaches `39.73%` overall (`ProtocolQA 71.30%` vs Base `70.37%`) and `40.14%` at `effort=high` across all `1,460` questions.

## How to reproduce

```bash
# 1) Launch vLLM 0.32.0 server (swap model ID for google/gemma-4-26B-A4B-it to reproduce Base):
vllm serve hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3 --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 65536 --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja

# 2) Run 1-command, 3-seed zero-contamination held-out eval (honors VLLM_SERVER_URL automatically):
python3 bio_posttrain/eval/run_heldout_eval.py --model hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3 --backend local --seeds 42,43,44 --max-turns 20 --max-tokens 8192 --concurrency 27 --output-dir /tmp/halo_biolab_eval
```

## What it builds on

- `google/gemma-4-26B-A4B-it` (base model) and `ibm/MoLFormer-XL-both-10pct` (Apache-2.0)
- `LiteFold/RetroEnv-Curated` (train split, PaRoutes stock leaves, visible templates; test split held strictly out for OOD eval) and `AdithyaSK/RetroEnv-SFT` (`chemist/train.jsonl`, audited against test/held-out blacklists)
- TDC ADMET datasets via `scikit-fingerprints` (`herg_karim`, `solubility_aqsoldb`, `bbb_martins`, `ames`, `cyp3a4_veith`, `hlm`)
- External OOD evals: FutureHouse `LAB-Bench` (`1,460` text-only Qs) and `BixBench` (`205` agentic Qs)

## Limits

- On BioLab `20t`, `remy_v5_methyl_audit` dipped from `100.0%` (`Base`) to `58.33%` (`Bio-Halo`, seed-44 variance), more than offset by gains on `hic_audit` (`0.0% → 44.44%`), `scrna_de_audit` (`66.67% → 100.0%`), and `flow_audit` (`91.67% → 100.0%`).
- On `LAB-Bench (effort=low)`, Base (`42.33%`) leads Bio-Halo (`39.73%`) overall even though Bio-Halo wins `effort=off` no-CoT across all 5 subsets (`41.85%` vs `37.95%`, macro `42.39%` vs `36.11%`) and wins `ProtocolQA` at `effort=low` (`71.30%` vs `70.37%`).
- On official 4-tool `LiteFold/RetroEnv-Curated 150`, `root_mismatch` remains the dominant failure mode (`102–105/150` vs `125/150` for Base). Full 205-question Stage 7 BixBench rerun was deferred (Stage 6 ref: `27.32%` all / `31.82%` runnable).

## Acknowledgment

<!-- To be confirmed by @codcordance before first push to halo-private -->

- Rules read and accepted by: @codcordance, 2026-12-04
- Rules read and accepted by: @ludocomito, 2026-12-05
- Rules read and accepted by: @thecolorblue, 2026-12-07
- Rules read and accepted by: @Just1777, 2026-12-11
