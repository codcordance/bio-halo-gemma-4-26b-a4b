"""Reward: bucketed, with a bounded continuous top tier.

Pure functions only — no asset, model or network access — so the hack-margin invariant
can be asserted over a fixture corpus on every change.
"""

from biosynthleadenv.reward.buckets import (
    BUCKET_INFRASTRUCTURE,
    BUCKET_METABOLIC_FAILURE,
    BUCKET_PASS,
    BUCKET_PHARMACOLOGY_FAILURE,
    FAILURE_CEILING,
    HACK_MARGIN,
    PASS_FLOOR,
    bucket_for,
)
from biosynthleadenv.reward.normalize import NormalizedTerms, normalize_terms, sigmoid
from biosynthleadenv.reward.score import RewardBreakdown, score_episode

__all__ = [
    "BUCKET_INFRASTRUCTURE",
    "BUCKET_METABOLIC_FAILURE",
    "BUCKET_PASS",
    "BUCKET_PHARMACOLOGY_FAILURE",
    "FAILURE_CEILING",
    "HACK_MARGIN",
    "PASS_FLOOR",
    "NormalizedTerms",
    "RewardBreakdown",
    "bucket_for",
    "normalize_terms",
    "score_episode",
    "sigmoid",
]
