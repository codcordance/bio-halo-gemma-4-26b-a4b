"""Reward buckets and the hack-margin constants.

The bucket edges are structural, not tunable: the passing tier starts at
:data:`PASS_FLOOR` and the highest failing tier ends at :data:`FAILURE_CEILING`, so every
passing trajectory outscores every failing one by at least :data:`HACK_MARGIN` *by
construction*.  This is the property the specification's unbounded
``R = 1.0 + w1*Sel + w2*Yield - w3*N`` could not hold.
"""

from __future__ import annotations

BUCKET_METABOLIC_FAILURE = "metabolic_failure"
BUCKET_PHARMACOLOGY_FAILURE = "pharmacology_failure"
BUCKET_PASS = "pass"
BUCKET_INFRASTRUCTURE = "infrastructure"

METABOLIC_FAILURE_REWARD = 0.00
PHARMACOLOGY_FAILURE_REWARD = 0.10

PASS_FLOOR = 0.50
PASS_SPAN = 0.50
FAILURE_CEILING = PHARMACOLOGY_FAILURE_REWARD
HACK_MARGIN = PASS_FLOOR - FAILURE_CEILING  # 0.40


def bucket_for(*, metabolic_pass: bool, pharmacology_pass: bool, infrastructure: bool) -> str:
    """Name the bucket a set of gate outcomes falls into."""
    if infrastructure:
        return BUCKET_INFRASTRUCTURE
    if not metabolic_pass:
        return BUCKET_METABOLIC_FAILURE
    if not pharmacology_pass:
        return BUCKET_PHARMACOLOGY_FAILURE
    return BUCKET_PASS


def bucket_reward(bucket: str, continuous: float | None = None) -> float:
    """The reward for a bucket; ``continuous`` is the sigmoid term for the passing tier."""
    if bucket == BUCKET_PASS:
        if continuous is None:
            raise ValueError("the passing bucket requires its continuous term")
        return PASS_FLOOR + PASS_SPAN * continuous
    if bucket == BUCKET_PHARMACOLOGY_FAILURE:
        return PHARMACOLOGY_FAILURE_REWARD
    return METABOLIC_FAILURE_REWARD


def is_scored(bucket: str) -> bool:
    """Infrastructure failures are tracked separately and are not scientific scores."""
    return bucket != BUCKET_INFRASTRUCTURE
