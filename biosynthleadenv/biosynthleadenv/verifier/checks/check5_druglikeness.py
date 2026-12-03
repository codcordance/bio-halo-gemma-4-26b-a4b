"""Check 5 — drug-likeness.

Sanitizable SMILES, PAINS alerts within the allowance, and MW/QED/LogP inside the
manifest's bounds.  Raw values are rounded to manifest precision before comparison and
kept in the diagnostics; the agent only ever sees the quantized projection.
"""

from __future__ import annotations

from typing import Any

from biosynthleadenv.chem.smiles import ChemError
from biosynthleadenv.pharmacology.descriptors import druglikeness, pains_alerts
from biosynthleadenv.verifier.types import CheckResult, Reason, failed, passed


def check_druglikeness(final_smiles: str, manifest: Any) -> CheckResult:
    """Gate the final product on the manifest's drug-likeness window."""
    index = 5
    bounds = manifest["checks"]["druglikeness"]

    try:
        raw = druglikeness(final_smiles)
        alerts = pains_alerts(final_smiles)
    except ChemError as exc:
        return failed(index, Reason.UNSANITIZABLE_PRODUCT, error=str(exc))

    mw = round(float(raw["mw"]), 4)
    qed = round(float(raw["qed"]), 4)
    logp = round(float(raw["logp"]), 4)
    detail: dict[str, Any] = {
        "mw": mw,
        "qed": qed,
        "logp": logp,
        "pains_alerts": len(alerts),
        "pains_alert_names": list(alerts),
    }

    if len(alerts) > int(bounds["pains_alerts_allowed"]):
        return failed(
            index,
            Reason.PAINS_ALERT,
            pains_alerts_allowed=int(bounds["pains_alerts_allowed"]),
            **detail,
        )
    if not float(bounds["mw_min"]) <= mw <= float(bounds["mw_max"]):
        return failed(
            index,
            Reason.MW_OUT_OF_RANGE,
            mw_min=float(bounds["mw_min"]),
            mw_max=float(bounds["mw_max"]),
            **detail,
        )
    if qed < float(bounds["qed_min"]):
        return failed(index, Reason.QED_BELOW_MIN, qed_min=float(bounds["qed_min"]), **detail)
    if not float(bounds["logp_min"]) <= logp <= float(bounds["logp_max"]):
        return failed(
            index,
            Reason.LOGP_OUT_OF_RANGE,
            logp_min=float(bounds["logp_min"]),
            logp_max=float(bounds["logp_max"]),
            **detail,
        )

    return passed(index, **detail)
