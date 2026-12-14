# Submission

<!-- One page at most. Kept in sync with competition/submission.yaml. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Best-use tracks: `modal`, `baseten`, `nebius`, `openrouter`, `white-circle`
- Team lead: `@codcordance` (with `@ludocomito`, `@thecolorblue`, `@Just1777`)
- Branch of the public fork that holds the final code: `work`
- Release checkpoint: `hackhalogemmabio/bio-halo-gemma-4-26b-a4b` (`main` / `stage7-step55`, `51.64 GB` `bf16`, `150` cumulative online RL steps)
- Writeup: `https://huggingface.co/spaces/hackhalogemmabio/bio-halo`
- X post: `https://x.com/Just1_rbr/status/2132288151813063102`

## What changed and why

We built four verifiable multi-turn biology and chemistry environments under `bio_posttrain/` (`BioLab` multi-omics audits, `MolBio` sequence design, `RetroGen` / `RetroEnv` retrosynthesis, and `ChemOpt` lead optimization) with programmatic contamination checks (`0` overlap against held-out/external tests), `pass@8`-calibrated task pools across `low`/`medium`/`high` reasoning efforts, and White Circle integrity scoring (`1,002` offline GRPO groups / `7,219` completions, plus a 150-trajectory Phase 6 audit).

Using **Halo 1.3.0** (`bf16`, `hopper-1.3.0`, vLLM `0.32.0`, `gemma4-reasoning-effort.jinja`), we fine-tuned all parameters of `google/gemma-4-26B-A4B-it`: **Phase 1 SFT** (`8× H200 EP=8`, `5,602` traces, 2 epochs, `eval_acc 93.62%`) → **Phase 3 Online Env-GRPO** (`EP=4`, `55` steps) → **Phase 6 Online Env-GRPO** (`EP=4`, `40` steps, `326` recalibrated tasks, `submission_reward=0.0`, cum step `95`) → **Phase 7 Multi-Effort Online Env-GRPO** (`DP=5 FSDP2 ZeRO-3, EP=1` + `1× vLLM TP=2` on NVIDIA Brev `7× H100`, `55` steps, `491` rows / `test_size=0.067`, cum step `150`, `0` NaNs, block train pass `45.25% → 57.00%`).

## Result

Held-out suites (`20` turns, `max_tokens=8192`, `effort=low`, `3` seeds), `RetroBench-150` (`25` turns, `low`), `Official RetroEnv-150` (`30` turns, `low`), and `LAB-Bench 1,460` (reasoning off / `T=0.0`):

| Benchmark | Base `Gemma-4-26B` | **Bio-Halo 26B** | `Δ` vs Base | `GPT-6-Luna` | `DeepSeek-V4.1` | `GLM-5.3` |
|---|---:|---:|---:|---:|---:|---:|
| **BioLab Held-Out (Primary, `54` eps)** | `74.07%` | **`81.48%`** | **`+7.41 pp`** | `75.93%` | `38.89%` | `24.07%` |
| **MolBio Held-Out (`54` eps)** | `51.85%` | **`57.41%`** *(sub `94.44%`)* | **`+5.56 pp`** | `59.26%` | `90.74%` | `62.96%` |
| **RetroGen Held-Out (`54` eps)** | `68.52%` | **`85.19%`** *(sub `100%`)* | **`+16.67 pp`** | `88.89%` | `90.74%` | `81.48%` |
| **3-Suite Held-Out Combined (`162` eps)** | `64.81%` | **`74.69%`** | **`+9.88 pp`** | `74.69%` | `73.46%` | `56.17%` |
| **RetroBench-150 (`25t`, RDKit-cut)** | `10.67%` | **`30.00%`** | **`2.81×`** | `22.67%` | `51.33%` | `28.67%` |
| **Official `RetroEnv-Curated` 150 (`30t`)** | `0.67%` | **`10.00%`** *(`11.33%` med)* | **`15.0×`** | `12.00%` | `25.33%`* | `0.67%`* |
| **LAB-Bench `1,460` (no-CoT, overall / macro)** | `37.95% / 36.11%` | **`41.85% / 42.39%`** | **`+3.90 / +6.28 pp`** | `36.71% / 35.56%` | `49.11% / 49.88%` | `47.12% / 44.24%`† |

*\*DeepSeek-V4.1-Flash and GLM-5.3-Flash used 16 turns on RetroEnv. †GLM-5.3-Flash used low effort on LAB-Bench.*

## How to reproduce

```bash
# 1) Launch vLLM 0.32.0 server (swap model ID for google/gemma-4-26B-A4B-it for Base):
vllm serve hackhalogemmabio/bio-halo-gemma-4-26b-a4b --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 65536 --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja

# 2) Run 1-command, 3-seed held-out eval (reads VLLM_SERVER_URL automatically):
python3 bio_posttrain/eval/run_heldout_eval.py --model hackhalogemmabio/bio-halo-gemma-4-26b-a4b --backend local --seeds 42,43,44 --max-turns 20 --max-tokens 8192 --concurrency 27 --output-dir /tmp/halo_biolab_eval
```

Full training commands and Halo 1.3.0 configs are in `bio_posttrain/training/README.md` and `bio_posttrain/recipes/`.

## What it builds on

- `google/gemma-4-26B-A4B-it` (base model) and `ibm/MoLFormer-XL-both-10pct` (Apache-2.0)
- `LiteFold/RetroEnv-Curated` (train split and PaRoutes stock; test split held out for OOD eval) and `AdithyaSK/RetroEnv-SFT` (`chemist/train.jsonl`)
- TDC ADMET datasets via `scikit-fingerprints` (`herg_karim`, `solubility_aqsoldb`, `bbb_martins`, `ames`, `cyp3a4_veith`, `hlm`)
- External evaluations: FutureHouse `LAB-Bench` (`1,460` questions) and `BixBench` (`205` questions)

## Limits

- On BioLab `20t`, `remy_v5_methyl_audit` fell from `100.0%` (`12/12`, Base) to `58.33%` (`7/12`, Bio-Halo) and seed 44 trailed Base (`12/18` vs `14/18`), offset by gains on `hic_audit` (`0/9 → 4/9`), `scrna_de_audit` (`8/12 → 12/12`), and `flow_audit` (`11/12 → 12/12`).
- On `LAB-Bench (effort=low)`, Base (`42.33%`) scored higher than Bio-Halo (`39.73%`) overall, even though Bio-Halo improved with reasoning off across 4/5 subsets (`+6.28 pp` macro) and tied on DbQA.
- On official 4-tool `LiteFold/RetroEnv-Curated 150`, `root_mismatch` remains the main failure mode (`102/135` failures at `low` effort). BixBench was not rerun on the final checkpoint.

## Acknowledgment

- Rules read and accepted by: @codcordance, 2026-12-04
- Rules read and accepted by: @ludocomito, 2026-12-05
- Rules read and accepted by: @thecolorblue, 2026-12-07
- Rules read and accepted by: @Just1777, 2026-12-11
