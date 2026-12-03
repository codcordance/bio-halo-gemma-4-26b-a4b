"""Reward: bounded, monotone, and a failing trajectory can never outscore a passing one."""

from __future__ import annotations

import numpy as np
import pytest

from biosynthleadenv.manifest import default_manifest
from biosynthleadenv.reward import (
    BUCKET_INFRASTRUCTURE,
    BUCKET_METABOLIC_FAILURE,
    BUCKET_PASS,
    BUCKET_PHARMACOLOGY_FAILURE,
    FAILURE_CEILING,
    HACK_MARGIN,
    PASS_FLOOR,
    normalize_terms,
    score_episode,
    sigmoid,
)
from biosynthleadenv.reward.buckets import bucket_for

EPSILON = 1e-9


def _score(manifest, *, selectivity=1.0, flux=2.0, enzymes=2, max_enzymes=4, **gates):
    defaults = {"metabolic_pass": True, "pharmacology_pass": True, "infrastructure": False}
    defaults.update(gates)
    return score_episode(
        selectivity=selectivity,
        demand_flux=flux,
        enzyme_count=enzymes,
        max_enzymes=max_enzymes,
        manifest=manifest,
        **defaults,
    )


@pytest.fixture(scope="module")
def manifest():
    return default_manifest()


def test_sigmoid_is_stable_at_the_extremes():
    assert sigmoid(-1000) == pytest.approx(0.0)
    assert sigmoid(1000) == pytest.approx(1.0)
    assert sigmoid(0.0) == pytest.approx(0.5)


def test_bucket_assignment_follows_the_strict_order():
    assert bucket_for(metabolic_pass=False, pharmacology_pass=True, infrastructure=False) == (
        BUCKET_METABOLIC_FAILURE
    )
    assert bucket_for(metabolic_pass=True, pharmacology_pass=False, infrastructure=False) == (
        BUCKET_PHARMACOLOGY_FAILURE
    )
    assert bucket_for(metabolic_pass=True, pharmacology_pass=True, infrastructure=False) == (
        BUCKET_PASS
    )
    # Infrastructure wins over everything: it is not a scientific result.
    assert bucket_for(metabolic_pass=True, pharmacology_pass=True, infrastructure=True) == (
        BUCKET_INFRASTRUCTURE
    )


def test_failure_tiers_are_exactly_the_specified_constants(manifest):
    metabolic = _score(manifest, metabolic_pass=False)
    pharmacology = _score(manifest, pharmacology_pass=False)
    assert metabolic.reward == 0.0
    assert pharmacology.reward == 0.10
    assert metabolic.terms is None and pharmacology.terms is None


def test_passing_reward_is_bounded_in_the_open_top_tier(manifest):
    for selectivity in np.linspace(-10, 10, 25):
        for flux in np.linspace(0, 50, 11):
            for enzymes in (1, 2, 3, 4):
                breakdown = _score(
                    manifest, selectivity=float(selectivity), flux=float(flux), enzymes=enzymes
                )
                assert PASS_FLOOR < breakdown.reward < 1.0


def test_every_passing_reward_beats_every_failing_one_by_the_margin(manifest):
    failing = [
        _score(manifest, metabolic_pass=False).reward,
        _score(manifest, pharmacology_pass=False).reward,
        _score(manifest, metabolic_pass=False, selectivity=99.0, flux=99.0, enzymes=1).reward,
    ]
    passing = [
        _score(manifest, selectivity=-99.0, flux=0.0, enzymes=4).reward,
        _score(manifest, selectivity=99.0, flux=99.0, enzymes=1).reward,
    ]
    assert max(failing) <= FAILURE_CEILING + EPSILON
    assert min(passing) >= PASS_FLOOR - EPSILON
    assert min(passing) - max(failing) >= HACK_MARGIN - EPSILON


def test_reward_is_strictly_increasing_in_selectivity_inside_the_window(manifest):
    low = float(manifest["reward"]["sel_lo"])
    high = float(manifest["reward"]["sel_hi"])
    samples = np.linspace(low + 1e-3, high - 1e-3, 8)
    rewards = [_score(manifest, selectivity=float(s)).reward for s in samples]
    assert all(b > a for a, b in zip(rewards, rewards[1:], strict=False))


def test_reward_is_non_decreasing_everywhere_in_selectivity(manifest):
    samples = np.linspace(-20, 20, 40)
    rewards = [_score(manifest, selectivity=float(s)).reward for s in samples]
    assert all(b >= a - EPSILON for a, b in zip(rewards, rewards[1:], strict=False))


def test_reward_is_strictly_increasing_in_demand_flux_inside_the_window(manifest):
    reference = float(manifest["reward"]["flux_ref"])
    samples = np.linspace(1e-4, reference - 1e-4, 8)
    rewards = [_score(manifest, flux=float(f)).reward for f in samples]
    assert all(b > a for a, b in zip(rewards, rewards[1:], strict=False))


def test_reward_is_strictly_decreasing_in_enzyme_count(manifest):
    rewards = [_score(manifest, enzymes=n, max_enzymes=5).reward for n in (1, 2, 3, 4, 5)]
    assert all(b < a for a, b in zip(rewards, rewards[1:], strict=False))


def test_terms_are_normalised_into_the_unit_interval(manifest):
    for selectivity in (-50.0, 0.0, 50.0):
        for flux in (0.0, 1.0, 1e6):
            terms = normalize_terms(
                selectivity=selectivity,
                demand_flux=flux,
                enzyme_count=3,
                max_enzymes=4,
                manifest=manifest,
            )
            assert 0.0 <= terms.s_hat_sel <= 1.0
            assert 0.0 <= terms.s_hat_flux <= 1.0
            assert 0.0 <= terms.s_hat_enz <= 1.0


def test_a_single_enzyme_task_cannot_divide_by_zero(manifest):
    terms = normalize_terms(
        selectivity=1.0, demand_flux=1.0, enzyme_count=1, max_enzymes=1, manifest=manifest
    )
    assert terms.s_hat_enz == 0.0


def test_passing_bucket_requires_all_components(manifest):
    with pytest.raises(ValueError):
        score_episode(
            metabolic_pass=True,
            pharmacology_pass=True,
            infrastructure=False,
            selectivity=None,
            demand_flux=None,
            enzyme_count=None,
            max_enzymes=4,
            manifest=manifest,
        )


def test_infrastructure_failures_are_not_scored(manifest):
    breakdown = _score(manifest, infrastructure=True)
    assert breakdown.bucket == BUCKET_INFRASTRUCTURE
    assert breakdown.scored is False
