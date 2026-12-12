# Submission

<!-- One page at most. Kept in sync with competition/submission.yaml. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Best-use tracks: `modal`, `nebius`, `openrouter`, `white-circle`
- Team lead: `@codcordance` (with `@thecolorblue`, `@ludocomito`, `@Just1777`)
- Branch of the public fork that holds the final code: `work`

## What changed and why

We built four verifiable multi-turn tool-use RL environment suites under `bio_posttrain/` (65 families, 5,056 deterministic tasks) covering generalist computational biology/multi-omics (`BioLab-Broad-RL`), organic retrosynthesis & route generalizations (`RetroGen-RL`), MoLFormer-XL medicinal chemistry lead optimization (`ChemOpt-MoLFormer-RL v2`), and molecular/synthetic biology sequence design (`MolBio-Design-RL v2`). Using OpenRouter, Nebius Token Factory (`deepseek-ai/DeepSeek-V4-Pro-0813`), and Modal (H200 vLLM with Halo 1.3.0's exact Gemma 4 Jinja template, L4 MoLFormer oracles, and CPU sandboxes), we calibrated 502 individual tasks at `pass@8` on `google/gemma-4-26B-A4B-it` (109 strictly in `3/8–5/8`, 192 in `2/8–6/8`) and harvested 4,104 audited Halo 1.3.0 SFT/offline-GRPO trajectories (0 schema errors, 0 eval contamination) hosted on `hackhalogemmabio/halo-ft-gemma-bio-datasets`.

## Result

- Status: **In progress** — environment calibration and trajectory harvesting complete; Halo 1.3.0 SFT + offline/online GRPO training and 3-seed base-vs-tuned evaluation pending.

## How to reproduce

```bash
# Pending final Halo 1.3.0 training & 3-seed eval commands in bio_posttrain/recipes/ and bio_posttrain/eval/
```

## What it builds on

- `ibm/MoLFormer-XL-both-10pct` (Apache-2.0)
- TDC ADMET datasets via `scikit-fingerprints`: `TDC_herg_karim`, `TDC_solubility_aqsoldb`, `TDC_bbb_martins`, `TDC_ames`, `TDC_cyp3a4_veith`, `TDC_hlm`
- `LiteFold/RetroEnv-Curated` (`train` split, PaRoutes stock leaves, visible templates)
- `AdithyaSK/RetroEnv-SFT` (`chemist/train.jsonl`, audited against test/heldout blacklists)

## Limits

- Training checkpoint (`hackhalogemmabio/gemma-4-26b-a4b-bio-halo`) and 3-seed evaluation numbers are not yet populated.
- `ChemOpt-MoLFormer-RL v2` uses learned ADMET surrogate oracles, mitigated with 5-head pessimistic bounds, Mahalanobis OOD gating, and an independent Morgan-FP GBDT validator (79.9% agreement across 428 winning submissions).

## Acknowledgment

<!-- To be confirmed by @codcordance before first push to halo-private -->

- Rules read and accepted by: @codcordance, 2026-12-04
- Rules read and accepted by: @ludocomito, 2026-12-05
- Rules read and accepted by: @thecolorblue, 2026-12-07
- Rules read and accepted by: @Just1777, 2026-12-11
