"""Turning gate outcomes and objective components into one bounded reward."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from biosynthleadenv.reward.buckets import (
    BUCKET_INFRASTRUCTURE,
    BUCKET_PASS,
    bucket_for,
    bucket_reward,
    is_scored,
)
from biosynthleadenv.reward.normalize import NormalizedTerms, normalize_terms, sigmoid

REWARD_DECIMALS = 6


@dataclass(frozen=True)
class RewardBreakdown:
    """The reward, its bucket, and every raw component that produced it."""

    reward: float
    bucket: str
    scored: bool
    terms: NormalizedTerms | None
    raw: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "reward": self.reward,
            "bucket": self.bucket,
            "scored": self.scored,
            "raw": self.raw,
        }
        if self.terms is not None:
            payload.update(self.terms.to_dict())
        return payload


def score_episode(
    *,
    metabolic_pass: bool,
    pharmacology_pass: bool,
    infrastructure: bool,
    selectivity: float | None,
    demand_flux: float | None,
    enzyme_count: int | None,
    max_enzymes: int,
    manifest: Any,
) -> RewardBreakdown:
    """Score one episode.

    Only the passing bucket consumes the objective components; a failing trajectory is
    pinned to its tier so no combination of selectivity, flux or enzyme count can lift it
    above a passing one.
    """
    bucket = bucket_for(
        metabolic_pass=metabolic_pass,
        pharmacology_pass=pharmacology_pass,
        infrastructure=infrastructure,
    )
    raw = {
        "selectivity_margin": selectivity,
        "demand_flux": demand_flux,
        "enzyme_count": enzyme_count,
        "max_enzymes": max_enzymes,
    }

    if bucket != BUCKET_PASS:
        return RewardBreakdown(
            reward=round(bucket_reward(bucket), REWARD_DECIMALS),
            bucket=bucket,
            scored=is_scored(bucket),
            terms=None,
            raw=raw,
        )

    if selectivity is None or demand_flux is None or enzyme_count is None:
        raise ValueError("a passing episode must carry all objective components")

    terms = normalize_terms(
        selectivity=selectivity,
        demand_flux=demand_flux,
        enzyme_count=enzyme_count,
        max_enzymes=max_enzymes,
        manifest=manifest,
    )
    reward = bucket_reward(BUCKET_PASS, sigmoid(terms.s))
    return RewardBreakdown(
        reward=round(reward, REWARD_DECIMALS),
        bucket=bucket,
        scored=True,
        terms=terms,
        raw=raw,
    )


def unscored_reward() -> RewardBreakdown:
    """The breakdown for an episode that could not be scored at all."""
    return RewardBreakdown(
        reward=0.0,
        bucket=BUCKET_INFRASTRUCTURE,
        scored=False,
        terms=None,
        raw={},
    )
