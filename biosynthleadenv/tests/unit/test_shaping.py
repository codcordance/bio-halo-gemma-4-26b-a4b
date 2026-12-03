"""Response shaping: the agent-visible surface must not reveal a threshold."""

from __future__ import annotations

import math

import numpy as np
import pytest

from biosynthleadenv.manifest import default_manifest
from biosynthleadenv.pharmacology.surrogate import Prediction, TargetPanel
from biosynthleadenv.tools.shaping import (
    BAND_MODERATE,
    BAND_TIGHT,
    BAND_WIDE,
    quantize,
    shape_druglikeness,
    shape_pharmacology_response,
    shape_physics_response,
    uncertainty_band,
)


@pytest.fixture(scope="module")
def manifest():
    return default_manifest()


def _prediction(target: str, pki: float, err: float, in_distribution: bool = True) -> Prediction:
    return Prediction(
        target_id=target,
        pki=pki,
        predicted_abs_err=err,
        relative_err=err / pki if pki else 0.0,
        in_distribution=in_distribution,
        max_similarity=0.5,
        mean_topk_similarity=0.4,
        neighbor_count=5,
    )


def test_quantize_snaps_to_the_grid():
    assert quantize(7.24, 0.5) == 7.0
    assert quantize(7.25, 0.5) == 7.5
    assert quantize(-0.2, 0.5) == 0.0
    with pytest.raises(ValueError):
        quantize(1.0, 0.0)


def test_the_shaped_surface_is_constant_within_a_grid_cell():
    quantum = 0.5
    for cell in range(0, 20):
        low = (cell - 0.5) * quantum
        high = (cell + 0.5) * quantum
        samples = np.linspace(low + 1e-9, high - 1e-9, 50)
        assert len({quantize(float(v), quantum) for v in samples}) == 1


def test_a_threshold_inside_a_cell_is_invisible():
    """An arbitrary threshold cannot be located by probing: the response changes only at
    cell edges, which the manifest publishes anyway."""
    quantum = 0.5
    threshold = 7.0308
    cell = math.floor(threshold / quantum + 0.5)
    low, high = (cell - 0.5) * quantum, (cell + 0.5) * quantum
    assert low < threshold < high
    below = quantize(threshold - 1e-9, quantum)
    above = quantize(threshold + 1e-9, quantum)
    assert below == above


def test_uncertainty_is_a_band_not_a_number(manifest):
    bands = manifest["response_shaping"]["emosaic_bands"]
    assert uncertainty_band(0.0, bands) == BAND_TIGHT
    assert uncertainty_band(float(bands["tight"]), bands) == BAND_MODERATE
    assert uncertainty_band(float(bands["moderate"]), bands) == BAND_WIDE
    assert uncertainty_band(99.0, bands) == BAND_WIDE


def test_pharmacology_response_hides_every_continuous_uncertainty(manifest):
    panel = TargetPanel(on_target="ON", off_targets=("OFF",))
    predictions = {
        "ON": _prediction("ON", 7.37, 0.9123),
        "OFF": _prediction("OFF", 5.11, 1.4567, in_distribution=False),
    }
    response = shape_pharmacology_response(
        predictions,
        panel,
        {"mw": 272.2534, "qed": 0.5551, "logp": 2.2345, "pains_alerts": 0},
        manifest,
    )
    serialized = str(response)
    assert "0.9123" not in serialized
    assert "1.4567" not in serialized
    assert "7.37" not in serialized
    assert response["on_target"]["pki_q"] == 7.5
    assert response["off_targets"][0]["pki_q"] == 5.0
    assert set(response["on_target"]["emosaic"]) == {"in_distribution", "band"}
    assert response["selectivity_margin_q"] == quantize(7.37 - 5.11, 0.5)


def test_druglikeness_rounding_keeps_pains_exact(manifest):
    shaped = shape_druglikeness(
        {"mw": 272.2534, "qed": 0.55512, "logp": 2.23456, "pains_alerts": 2}, manifest
    )
    assert shaped == {"mw": 272.3, "qed": 0.56, "logp": 2.2, "pains_alerts": 2}


def test_physics_response_rounds_to_gate_precision(manifest):
    response = shape_physics_response(
        stoichiometry_valid=True,
        net_dg_kj_mol=-123.456789,
        max_step_dg_kj_mol=1.23456,
        lp_status="optimal",
        biomass_fraction=0.5000004,
        demand_flux=1.7065432109,
        manifest=manifest,
    )
    assert response["net_dg_kj_mol"] == -123.457
    assert response["biomass_fraction"] == 0.5
    assert response["demand_flux"] == 1.706543
    assert response["lp_status"] == "optimal"


def test_physics_response_tolerates_missing_values(manifest):
    response = shape_physics_response(
        stoichiometry_valid=False,
        net_dg_kj_mol=None,
        max_step_dg_kj_mol=None,
        lp_status="not_run",
        biomass_fraction=None,
        demand_flux=None,
        manifest=manifest,
        detail={"error": "dead end"},
    )
    assert response["net_dg_kj_mol"] is None
    assert response["detail"]["error"] == "dead end"
