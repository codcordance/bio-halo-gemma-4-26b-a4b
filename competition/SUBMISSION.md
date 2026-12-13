# Submission

<!-- One page at most. Kept in sync with competition/submission.yaml. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Best-use tracks: `modal`, `nebius`, `openrouter`, `white-circle`
- Team lead: `@codcordance` (with `@ludocomito`, `@thecolorblue`, `@Just1777`)
- Branch of the public fork that holds the final code: `work`
- Champion checkpoint: `hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3@stage7-step55` (`bf16`, full `52 GB` safetensors, `150` cumulative online RL steps)

## What changed and why

We built four verifiable multi-turn tool-use bio-chem RL environment suites under `bio_posttrain/` (`BioLab` multi-omics audits, `MolBio` synthetic biology design, `RetroGen` + official-tool `RetroEnv` retrosynthesis, and Oracle-B-validated `ChemOpt` MoLFormer-XL) with strict train/eval zero-contamination audits, `pass@8`-calibrated task pools in the `2/8–5/8` learning band across `low` / `medium` / `high` reasoning efforts, and White Circle scientific-integrity scoring (`1,002` Offline-GRPO groups / `7,219` completions, `0` errors).

Using **Halo 1.3.0** (`bf16`, `hopper-1.3.0`, vLLM `0.32.0`, `gemma4-reasoning-effort.jinja`), we full-parameter post-trained `google/gemma-4-26B-A4B-it` along a clean pure-RL lineage: **Stage 1 Full-Param SFT** (`8× H200 EP=8`, `5,602` trajectories, `eval_acc 93.62%`) → **Stage 3 Online Env-GRPO** (`EP=4`, `55` steps) → **Stage 6 V7 Online Env-GRPO** (`EP=4`, `40` steps, `326` calibrated tasks, `submission_reward=0.0`, cum step `95`) → **Stage 7 V8 Multi-Effort Online Env-GRPO** (`EP=5` + `2× vLLM TP=2` on NVIDIA Brev `H100`, `55` steps, `458` multi-effort calibrated tasks, cum step `150`, `0` NaNs, live train pass strictly monotonic `45.25% → 57.00%`).

## Result

All numbers below are from `0`-error runs on `vLLM 0.32.0 bf16` (`2× H100 96GB NVL`, `T=0.7` held-out / `T=0.6` RetroBench / `T=0.0` LAB-Bench `off`; full tables in `bio_posttrain/reports/POSTTRAIN_EVAL_SUMMARY.md`):

| Benchmark | Baseline (`Base` / Ref) | Stage 6 `@step-40` (cum `95`) | **🏆 Stage 7 `@step-55` (cum `150`)** |
|---|---:|---:|---:|
| **BioLab Held-Out (Primary, `54` eps, 3 seeds)** | `35.19%` *(10t; 20t running)* | `74.07%` (`40/54`, 20t) | **`81.48%`** (`44/54`, 20t; `100%` flow/splicing/scrna_de, `44.4%` hic) |
| **MolBio Held-Out (`54` eps, 3 seeds)** | `37.04%` *(10t; 20t running)* | `51.85%` (`28/54`, 20t) | **`57.41%`** (`31/54`, 20t; `94.4%` submit, `100%` d2 Gibson) |
| **RetroGen Held-Out (`54` eps, 3 seeds)** | `53.70%` *(10t; 20t running)* | `83.33%` (`45/54`, 20t) | **`85.19%`** (`46/54`, 20t; `100%` submit) |
| **3-Suite Held-Out Combined (`162` eps)** | `41.98%` *(10t; 20t running)* | `69.75%` (`113/162`, 20t) | **`74.69%`** (**`121/162`**, `+4.94 pp` vs Stage 6 / `@stage7-step40`) |
| **RetroBench-150 RDKit-Cut (`25t`, `tb=6144`)** | `10.67%` (`16/150`) | `26.67%` (`40/150`) | **`30.00%`** (**`45/150`**, `100%` sub, `2.81×` Base) |
| **Official `LiteFold/RetroEnv-Curated` 150 (4 tools, `low` / `med`)** | `3.33%` / `6.67%` *(Stage 6 60-task)* | `3.33%` / `6.67%` | **`10.00%`** (`15/150`) / **`11.33%`** (**`17/150`**, `17/17` `<=16t`, `4.25×` `gpt-oss-120b`) |
| **LAB-Bench `1,460` OOD (`effort=off`)** | `37.95%` (macro `36.11%`) | `40.21%` (macro `39.85%`) | **`41.85%`** (**macro `42.39%`**, `+3.90 pp`, `Cloning 3.0×` Base, all 5 subsets `>=` Base) |
| **LAB-Bench `1,460` OOD (`effort=low` / `high`)** | `42.33%` *(low)* / — | `38.36%` *(low)* / `40.80%` *(250-Q high)* | **`39.73%`** *(low, **`ProtocolQA 71.30%`**)* / **`40.14%`** *(all 1,460 high)* |

## How to reproduce

```bash
# Serve google/gemma-4-26B-A4B-it or hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3@stage7-step55
# with vLLM 0.32.0 (--tool-call-parser gemma4 --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja), then run:
python3 bio_posttrain/eval/run_heldout_eval.py --model hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3 --base-url http://127.0.0.1:8000/v1 --backend local --seeds 42,43,44 --max-turns 20 --max-tokens 8192 --concurrency 27 --output-dir /tmp/halo_biolab_eval
```

## What it builds on

- `google/gemma-4-26B-A4B-it` (base model) and `ibm/MoLFormer-XL-both-10pct` (Apache-2.0)
- `LiteFold/RetroEnv-Curated` (train split, PaRoutes stock leaves, visible templates; test split held strictly out for OOD eval) and `AdithyaSK/RetroEnv-SFT` (`chemist/train.jsonl`, audited against test/held-out blacklists)
- TDC ADMET datasets via `scikit-fingerprints` (`herg_karim`, `solubility_aqsoldb`, `bbb_martins`, `ames`, `cyp3a4_veith`, `hlm`)
- External OOD evals: FutureHouse `LAB-Bench` (`1,460` text-only Qs) and `BixBench` (`205` agentic Qs)

## Limits

- Exact 20-turn held-out reruns for `Base`, `Stage 1 SFT`, and `Stage 3 @step-55` are currently finishing and will replace the legacy `10t` baseline row before final submission.
- On `LAB-Bench (effort=low, tb=6144)`, Base (`42.33%`) still leads Stage 7 (`39.73%`) overall even though Stage 7 leads `effort=off` (`41.85%` vs `37.95%`), `ProtocolQA` (`71.30%`), `DbQA`, and `CloningScenarios`.
- On official 4-tool `LiteFold/RetroEnv-Curated`, `root_mismatch` remains the dominant error mode (`102–105/150`). Full 205-question Stage 7 BixBench rerun was deferred to prioritize 6-checkpoint 20t held-out parity.

## Acknowledgment

<!-- To be confirmed by @codcordance before first push to halo-private -->

- Rules read and accepted by: @codcordance, 2026-12-04
- Rules read and accepted by: @ludocomito, 2026-12-05
- Rules read and accepted by: @thecolorblue, 2026-12-07
- Rules read and accepted by: @Just1777, 2026-12-11
