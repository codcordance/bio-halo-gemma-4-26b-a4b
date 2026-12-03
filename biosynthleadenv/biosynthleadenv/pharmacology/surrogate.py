"""``surrogate_v1``: the Rung-B affinity and uncertainty substitute.

What it is
----------
For each protein target the release carries a reference set of real ChEMBL Ki records
(ligand SMILES plus pKi).  A prediction for a query molecule is a similarity-weighted
k-nearest-neighbour regression over that set in Morgan-fingerprint Tanimoto space.  The
predicted absolute error — the stand-in for eMOSAIC's uncertainty — is an affine
function of the query's distance from its neighbourhood, with the coefficients frozen in
the manifest and validated leave-one-out against the reference set at build time.

What it is not
--------------
It is not TrustAffinity and not eMOSAIC.  It sees no protein structure, no sequence and
no binding site: a target enters only through its own ligand set.  It therefore cannot
generalise across targets, cannot rank two targets' affinities for an unseen chemotype
on anything but ligand similarity, and its uncertainty is a chemical-neighbourhood
measure rather than a model-internal one.  Every number it produces is labelled
``rung: B`` in artifacts for exactly that reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import DataStructs

from biosynthleadenv.chem.smiles import ChemError, canonical_smiles
from biosynthleadenv.pharmacology.descriptors import (
    bulk_tanimoto,
    fingerprint_from_base64,
    morgan_fingerprint,
)


class PharmacologyError(ValueError):
    """Raised when the surrogate cannot score a molecule or target."""


@dataclass(frozen=True)
class Prediction:
    """One target's predicted affinity and uncertainty for one molecule.

    ``predicted_abs_err`` is the eMOSAIC substitute: the model's own estimate of how far
    ``pki`` may be from the truth, in pKi units.  ``in_distribution`` is the boolean the
    calibration gate reads.  All fields are verifier diagnostics; the agent sees only the
    quantized projection built in :mod:`biosynthleadenv.tools.shaping`.
    """

    target_id: str
    pki: float
    predicted_abs_err: float
    relative_err: float
    in_distribution: bool
    max_similarity: float
    mean_topk_similarity: float
    neighbor_count: int
    provider: str = "surrogate_v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "pki": self.pki,
            "predicted_abs_err": self.predicted_abs_err,
            "relative_err": self.relative_err,
            "in_distribution": self.in_distribution,
            "max_similarity": self.max_similarity,
            "mean_topk_similarity": self.mean_topk_similarity,
            "neighbor_count": self.neighbor_count,
            "provider": self.provider,
        }


@dataclass(frozen=True)
class TargetPanel:
    """The on-target plus off-target set a task is scored against."""

    on_target: str
    off_targets: tuple[str, ...]

    @property
    def all_targets(self) -> tuple[str, ...]:
        return (self.on_target, *self.off_targets)


@dataclass(frozen=True)
class _Reference:
    target_id: str
    fingerprints: list[DataStructs.ExplicitBitVect]
    pki: np.ndarray


class SurrogateOracle:
    """Similarity-based affinity prediction with distance-based uncertainty."""

    def __init__(self, pharmacology_payload: dict[str, Any], manifest: Any):
        settings = manifest["pharmacology"]
        self.provider = str(settings["provider"])
        self._k = int(settings["knn_k"])
        self._pki_low, self._pki_high = (float(x) for x in settings["pki_clip"])
        self._err_floor = float(settings["err_floor"])
        self._err_slope = float(settings["err_slope"])
        self._err_ceiling = float(settings["err_ceiling"])
        self._max_distance = float(settings["in_distribution_max_distance"])
        self._decimals = int(manifest["rounding"]["pki_decimals"])
        self._err_decimals = int(manifest["rounding"]["emosaic_decimals"])

        recorded = str(pharmacology_payload.get("provider", "surrogate_v1"))
        if recorded != self.provider:
            raise PharmacologyError(
                f"release was built with pharmacology provider {recorded!r} but the "
                f"manifest asks for {self.provider!r}"
            )

        self._references: dict[str, _Reference] = {}
        self._target_max_distance: dict[str, float] = {}
        for target_id, record in pharmacology_payload["targets"].items():
            fingerprints = [fingerprint_from_base64(fp) for fp in record["fingerprints"]]
            self._references[target_id] = _Reference(
                target_id=target_id,
                fingerprints=fingerprints,
                pki=np.asarray(record["pki"], dtype=float),
            )
            # Data-derived in-distribution cut: the p95 of nearest-neighbour distances
            # *within* the reference set.  A query further away than the set's own
            # members are from each other is out of distribution.
            cut = record.get("nn_distance_p95")
            if cut is not None:
                self._target_max_distance[target_id] = float(cut)
        self._cache: dict[tuple[str, str], Prediction] = {}

    @property
    def target_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._references))

    def reference_size(self, target_id: str) -> int:
        """Number of reference records for a target."""
        return len(self._references[target_id].pki)

    def reference_pki(self, target_id: str) -> np.ndarray:
        """The reference pKi values for a target (read-only copy)."""
        return self._references[target_id].pki.copy()

    def predict(self, target_id: str, smiles: str) -> Prediction:
        """Predict affinity and uncertainty for one target and molecule."""
        try:
            key = (target_id, canonical_smiles(smiles))
        except ChemError as exc:
            raise PharmacologyError(f"cannot score unparsable SMILES: {exc}") from exc
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        prediction = self._predict_uncached(target_id, key[1])
        self._cache[key] = prediction
        return prediction

    def predict_panel(self, panel: TargetPanel, smiles: str) -> dict[str, Prediction]:
        """Predictions for the on-target and every off-target in a panel."""
        return {target: self.predict(target, smiles) for target in panel.all_targets}

    def selectivity_margin(self, panel: TargetPanel, smiles: str) -> float:
        """``pKi_on - max_j pKi_off_j`` — the selectivity term of the reward."""
        predictions = self.predict_panel(panel, smiles)
        on = predictions[panel.on_target].pki
        if not panel.off_targets:
            return on
        worst_off = max(predictions[target].pki for target in panel.off_targets)
        return on - worst_off

    def _predict_uncached(self, target_id: str, smiles: str) -> Prediction:
        reference = self._references.get(target_id)
        if reference is None:
            raise PharmacologyError(
                f"target {target_id!r} is not in the release pharmacology panel "
                f"(have: {', '.join(self.target_ids)})"
            )
        similarities = bulk_tanimoto(morgan_fingerprint(smiles), reference.fingerprints)
        if similarities.size == 0:
            raise PharmacologyError(f"target {target_id!r} has an empty reference set")

        k = min(self._k, similarities.size)
        top = np.argsort(-similarities, kind="stable")[:k]
        top_similarities = similarities[top]
        top_pki = reference.pki[top]

        weights = top_similarities.copy()
        if float(weights.sum()) <= 0.0:
            # Nothing in the reference set resembles the query; fall back to the set
            # median so the prediction stays bounded, and let the error model say so.
            pki = float(np.median(reference.pki))
        else:
            pki = float(np.dot(weights, top_pki) / weights.sum())
        pki = float(np.clip(pki, self._pki_low, self._pki_high))

        max_similarity = float(top_similarities.max())
        mean_topk = float(top_similarities.mean())
        # The uncertainty feature is the *nearest-neighbour* distance, the standard
        # applicability-domain measure in QSAR: one close analogue anchors a prediction
        # even when the rest of the neighbourhood is remote.  The mean top-k distance is
        # kept as a diagnostic only.
        distance = 1.0 - max_similarity
        predicted_err = min(self._err_floor + self._err_slope * distance, self._err_ceiling)
        cut = self._target_max_distance.get(target_id, self._max_distance)
        in_distribution = (1.0 - max_similarity) <= cut
        relative = predicted_err / pki if pki > 0 else float("inf")

        return Prediction(
            target_id=target_id,
            pki=round(pki, self._decimals),
            predicted_abs_err=round(predicted_err, self._err_decimals),
            relative_err=round(relative, self._err_decimals),
            in_distribution=bool(in_distribution),
            max_similarity=round(max_similarity, self._err_decimals),
            mean_topk_similarity=round(mean_topk, self._err_decimals),
            neighbor_count=int(k),
        )


def leave_one_out_calibration(
    pharmacology_payload: dict[str, Any],
    manifest: Any,
) -> dict[str, Any]:
    """Validate the predicted-error model against the reference sets themselves.

    For every reference ligand we predict its pKi from the *other* references and
    compare the predicted error with the observed error.  The returned summary is
    written into the build report, so the manifest's ``err_floor``/``err_slope`` can be
    audited rather than asserted.
    """
    settings = manifest["pharmacology"]
    k = int(settings["knn_k"])
    floor = float(settings["err_floor"])
    slope = float(settings["err_slope"])
    ceiling = float(settings["err_ceiling"])

    summary: dict[str, Any] = {"targets": {}, "overall": {}}
    all_observed: list[float] = []
    all_distances: list[float] = []

    for target_id, record in pharmacology_payload["targets"].items():
        fingerprints = [fingerprint_from_base64(fp) for fp in record["fingerprints"]]
        pki = np.asarray(record["pki"], dtype=float)
        observed: list[float] = []
        distances: list[float] = []
        for index in range(len(pki)):
            similarities = bulk_tanimoto(fingerprints[index], fingerprints)
            similarities[index] = -1.0  # exclude self
            order = np.argsort(-similarities, kind="stable")[: min(k, len(pki) - 1)]
            weights = np.clip(similarities[order], 0.0, None)
            if float(weights.sum()) <= 0.0:
                continue
            estimate = float(np.dot(weights, pki[order]) / weights.sum())
            nearest = float(np.clip(similarities[order], 0.0, None).max())
            observed.append(abs(estimate - float(pki[index])))
            distances.append(1.0 - nearest)
        if not observed:
            continue
        observed_array = np.asarray(observed)
        predicted_array = np.minimum(floor + slope * np.asarray(distances), ceiling)
        summary["targets"][target_id] = {
            "n": int(len(observed)),
            "mae": round(float(observed_array.mean()), 4),
            "p90_abs_err": round(float(np.percentile(observed_array, 90)), 4),
            "mean_distance": round(float(np.mean(distances)), 4),
            "mean_predicted_err": round(float(predicted_array.mean()), 4),
            "coverage_at_predicted": round(
                float((observed_array <= predicted_array).mean()), 4
            ),
        }
        all_observed.extend(observed)
        all_distances.extend(distances)

    if all_observed:
        observed_array = np.asarray(all_observed)
        distance_array = np.asarray(all_distances)
        predicted_array = np.minimum(floor + slope * distance_array, ceiling)
        mean_fit = _linear_fit(distance_array, observed_array)
        q90_fit = _quantile_fit(distance_array, observed_array, quantile=0.90)
        summary["overall"] = {
            "n": int(observed_array.size),
            "mae": round(float(observed_array.mean()), 4),
            "p90_abs_err": round(float(np.percentile(observed_array, 90)), 4),
            "coverage_at_predicted": round(float((observed_array <= predicted_array).mean()), 4),
            "manifest_err_floor": floor,
            "manifest_err_slope": slope,
            "fitted_mean_err_floor": mean_fit[0],
            "fitted_mean_err_slope": mean_fit[1],
            # The manifest carries the q90 fit: `predicted_abs_err` is meant to be an
            # upper bound an episode can be gated on, not an average.
            "fitted_q90_err_floor": q90_fit[0],
            "fitted_q90_err_slope": q90_fit[1],
            "note": (
                "Leave-one-out over the reference sets themselves. The q90 fit means the "
                "predicted error covers about 90 percent of observed errors at that "
                "neighbourhood distance."
            ),
        }
    return summary


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least-squares intercept and slope, rounded for the report."""
    design = np.vstack([np.ones_like(x), x]).T
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    return round(float(coefficients[0]), 4), round(float(coefficients[1]), 4)


def _quantile_fit(
    x: np.ndarray,
    y: np.ndarray,
    *,
    quantile: float,
    bins: int = 10,
) -> tuple[float, float]:
    """Fit a line through per-bin quantiles of ``y`` against ``x``.

    Deterministic and dependency-free: bin by equal-count deciles of ``x``, take the
    requested quantile of ``y`` in each bin, then least-squares fit those points.
    """
    if x.size < bins * 2:
        return round(float(np.quantile(y, quantile)), 4), 0.0
    edges = np.quantile(x, np.linspace(0.0, 1.0, bins + 1))
    centres: list[float] = []
    levels: list[float] = []
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        mask = (x >= low) & (x <= high) if index == bins - 1 else (x >= low) & (x < high)
        if mask.sum() < 5:
            continue
        centres.append(float(x[mask].mean()))
        levels.append(float(np.quantile(y[mask], quantile)))
    if len(centres) < 2:
        return round(float(np.quantile(y, quantile)), 4), 0.0
    return _linear_fit(np.asarray(centres), np.asarray(levels))
