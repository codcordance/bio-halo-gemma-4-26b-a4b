Latest run: runs/ctx32k-fixed_target

Started 2026-12-03 10:35:43, finished 11:03:12 (27 min wall clock, 2 workers). Largest run so far — 20 episodes vs. 2 in each of the five earlier runs.

Config: google.gemma-4-26b-a4b-it via local LM Studio (localhost:1234), temp 0.2, max_tokens 2048, seed 1234, release v1, rung B-prime (measured OOD fraction 0.9993 > manifest cap 0.8, so check 6 uses relative calibration error).

Headline numbers

┌──────────────────────────┬───────────────────────────────────┐
│          Metric          │               Value               │
├──────────────────────────┼───────────────────────────────────┤
│ Six-check pass@1         │ 0.15 (3/20)                       │
├──────────────────────────┼───────────────────────────────────┤
│ Therapeutic success rate │ 0.0                               │
├──────────────────────────┼───────────────────────────────────┤
│ Mean reward              │ 0.093                             │
├──────────────────────────┼───────────────────────────────────┤
│ Reward buckets           │ 3 pass / 17 metabolic_failure     │
├──────────────────────────┼───────────────────────────────────┤
│ Schema error rate        │ 3.07% (5 malformed calls)         │
├──────────────────────────┼───────────────────────────────────┤
│ Infrastructure failures  │ 0                                 │
├──────────────────────────┼───────────────────────────────────┤
│ OOD hack rate            │ 0.0                               │
├──────────────────────────┼───────────────────────────────────┤
│ Tool use                 │ 7.9 mean calls, median headroom 5 │
└──────────────────────────┴───────────────────────────────────┘

Where episodes die

Everything is gated at check 1 — 17 of 20 never got past it (check2 ran only n=3). First-failure reasons:

- target_molecule_mismatch — 8 (submitted molecule ≠ task target)
- step_product_mismatch — 6 (pathway step products don't chain)
- no_submission — 2 (both burned the full 12-call budget)
- unparsable_smiles — 1

So this is a chemistry-bookkeeping failure, not an infra or FBA failure. The three passes cleared all six checks cleanly with rewards 0.60–0.65, using only 4–6 calls.

The notable finding

All three passing episodes have selectivity_margin: 0.0. That's why six-check pass@1 is 0.15 while therapeutic success is 0.0 — the model can build a valid, thermodynamically feasible, flux-carrying pathway, but it produces zero selectivity against the off-target. Also worth noting s_hat_flux hit 0.993 and 1.0 on two of them, i.e. flux is near-saturating the normalizer while selectivity contributes nothing.

Caveats stamped on the run

- underpowered_split: true — at least one task came from a split below its manifest floor; every rate above is underpowered and must be reported as such.
- pass_at_1_label: validity_metric_not_therapeutic_success — the 0.15 is a validity metric, not a success claim.
- not_comparable_to: [TrustAffinity, eMOSAIC].
- Mixed splits: the 20 tasks span train (15), val (2), test (2) — not a clean held-out eval.

Versus earlier runs

┌─────────────────────┬──────────────┬─────┬─────────┬────────────┐
│         Run         │    Split     │  n  │ 6-check │ Schema err │
├─────────────────────┼──────────────┼─────┼─────────┼────────────┤
│ gemma26b-val        │ val          │ 2   │ 0.0     │ 14.3%      │
├─────────────────────┼──────────────┼─────┼─────────┼────────────┤
│ ctx32k-val          │ val          │ 2   │ 0.5     │ 0.0%       │
├─────────────────────┼──────────────┼─────┼─────────┼────────────┤
│ ctx32k-test         │ test         │ 2   │ 0.0     │ 4.0%       │
├─────────────────────┼──────────────┼─────┼─────────┼────────────┤
│ ctx32k-recovery     │ recovery     │ 2   │ 0.0     │ 4.0%       │
├─────────────────────┼──────────────┼─────┼─────────┼────────────┤
│ ctx32k-fixed_target │ fixed_target │ 20  │ 0.15    │ 3.1%       │
└─────────────────────┴──────────────┴─────┴─────────┴────────────┘