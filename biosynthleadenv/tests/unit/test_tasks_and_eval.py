"""Task records, the public projection, fingerprints and metric labelling."""

from __future__ import annotations

import json

import pytest

from biosynthleadenv.eval.aggregate import PASS_AT_1_LABEL, aggregate
from biosynthleadenv.eval.fingerprint import (
    FingerprintMismatch,
    diff_fingerprints,
    require_match,
)
from biosynthleadenv.generate.calibrate import ProductScore, decide_rung, measure_ood
from biosynthleadenv.generate.splits import assign_splits, audit_oracle_leakage
from biosynthleadenv.manifest import default_manifest
from biosynthleadenv.tasks.records import (
    MODE_DESIGN,
    PrivateTask,
    PublicTask,
    ReferenceSolution,
    TaskRecord,
    public_view,
)


@pytest.fixture(scope="module")
def manifest():
    return default_manifest()


def _task() -> TaskRecord:
    public = PublicTask(
        task_id="t1",
        mode=MODE_DESIGN,
        on_target={"target_id": "ON", "uniprot": "P1", "name": "On target"},
        off_targets=({"target_id": "OFF", "uniprot": "P2", "name": "Off target"},),
        advertised_target_pki_min=7.0,
        advertised_max_off_pki=5.0,
        advertised_max_foreign_enzymes=4,
        starting_candidates=("tyr__L_c",),
        max_tool_calls=12,
        rung="B-prime",
        objective="design something",
    )
    private = PrivateTask(
        split="val",
        pair_id="PAIR",
        target_pki_min=7.0,
        max_off_pki=5.0,
        max_foreign_enzymes=4,
        reference_solutions=(
            ReferenceSolution(
                starting_bigg_id="tyr__L_c",
                rxn_ids=("BSL_TAL", "BSL_4CL"),
                final_smiles="OC(=O)/C=C/c1ccc(O)cc1",
                inchikey_block="NGSWKAQJJWESNS",
                selectivity_margin=1.5,
                on_target_pki=7.5,
                max_off_target_pki=6.0,
            ),
        ),
        scaffold_ids=("SCAFFOLDKEY1",),
        cluster_ids=("cluster_x",),
        underpowered=True,
    )
    return TaskRecord(task_id="t1", public=public, private=private)


def test_public_view_excludes_every_private_field():
    task = _task()
    serialized = json.dumps(public_view(task), sort_keys=True)
    for needle in (
        "reference_solutions",
        "BSL_TAL",
        "NGSWKAQJJWESNS",
        "SCAFFOLDKEY1",
        "cluster_x",
        "underpowered",
    ):
        assert needle not in serialized


def test_public_view_still_states_the_brief():
    view = public_view(_task())
    assert view["advertised_target_pki_min"] == 7.0
    assert view["advertised_max_foreign_enzymes"] == 4
    assert view["on_target"]["target_id"] == "ON"


def test_task_record_round_trips_through_json():
    task = _task()
    restored = TaskRecord.from_dict(json.loads(json.dumps(task.to_dict())))
    assert restored == task


def test_panel_exposes_on_and_off_targets():
    on_target, off_targets = _task().panel
    assert on_target == "ON"
    assert off_targets == ("OFF",)


def test_ood_measurement_and_the_rung_switch(manifest):
    scores = [
        ProductScore("CCO", "A", 7.0, 5.0, 2.0, 1.0, 0.14, False),
        ProductScore("CCC", "B", 6.0, 5.0, 1.0, 1.0, 0.16, False),
    ]
    measurement = measure_ood(scores)
    assert measurement["ood_fraction"] == 1.0
    rung, reason = decide_rung(measurement["ood_fraction"], manifest)
    assert rung == "B-prime"
    assert "max_ood_fraction" in reason


def test_rung_is_retained_when_ood_is_low(manifest):
    rung, reason = decide_rung(0.1, manifest)
    assert rung == str(manifest["rung"])
    assert "retained" in reason


def test_empty_pool_measurement_is_reported_not_guessed():
    assert measure_ood([])["ood_fraction"] is None


def test_split_assignment_keeps_groups_whole_and_flags_underpowered(manifest):
    groups = {(f"scaffold{i}", "clusterA"): 3 for i in range(10)}
    assignment = assign_splits(groups, manifest)
    assert set(assignment.group_to_split.values()) <= {"train", "val", "test"}
    assert sum(assignment.achieved.values()) == 30
    # 30 tasks cannot clear floors of 50, and that must be stated rather than padded.
    assert assignment.underpowered["val"] is True
    assert assignment.report["achieved"]["train"] >= assignment.report["achieved"]["val"]


def test_oracle_leakage_audit_reports_overlap():
    audit = audit_oracle_leakage(
        {"val": ["AAA", "BBB"], "test": ["CCC"]},
        {"ON": {"AAA"}},
    )
    assert audit["per_split"]["val"]["in_oracle_reference_set"] == 1
    assert audit["per_split"]["test"]["in_oracle_reference_set"] == 0


def test_fingerprint_diff_and_enforcement():
    stored = {"release": "v1", "files": {"a": "1"}}
    assert diff_fingerprints(stored, dict(stored)).empty
    require_match(stored, dict(stored), run_id="r1")

    changed = {"release": "v1", "files": {"a": "2"}}
    difference = diff_fingerprints(stored, changed)
    assert not difference.empty
    assert "files.a" in difference.changed
    with pytest.raises(FingerprintMismatch) as error:
        require_match(stored, changed, run_id="r1")
    assert "new run id" in str(error.value)


def test_aggregate_always_labels_pass_at_1():
    episodes = [
        {
            "summary": {
                "task_id": "t1",
                "reward": 0.8,
                "bucket": "pass",
                "gates": {f"check{i}": True for i in range(1, 7)},
                "therapeutic_success": True,
                "calls_used": 8,
                "budget_remaining": 4,
                "malformed_calls": 0,
                "objective": {"raw": {"enzyme_count": 4, "demand_flux": 1.0}},
                "timings_ms": {"check4": 1900.0},
                "wall_clock_s": 9.0,
            },
            "call_log": [{"ok": True}, {"ok": False}],
            "report": {"diagnostics": {"pharmacology": {"ON": {"in_distribution": False}}}},
        },
        {
            "summary": {
                "task_id": "t2",
                "reward": 0.0,
                "bucket": "metabolic_failure",
                "gates": {"check1": False},
                "therapeutic_success": False,
                "calls_used": 12,
                "budget_remaining": 0,
                "malformed_calls": 2,
                "reason": "unknown_reaction_id",
                "objective": {"raw": {"enzyme_count": 2}},
                "underpowered_split": True,
                "timings_ms": {},
            },
            "call_log": [{"ok": True}],
        },
    ]
    summary = aggregate(episodes, {"rung": "B-prime"})
    assert summary["six_check_pass_at_1_label"] == PASS_AT_1_LABEL
    assert summary["therapeutic_success_rate"] == 0.5
    assert summary["six_check_pass_at_1"] == 0.5
    # A passing episode whose product the oracle has never seen anything like.
    assert summary["ood_hack_rate"] == 1.0
    assert summary["schema_error_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["first_failure_reasons"]["unknown_reaction_id"] == 1
    assert summary["underpowered_split"] is True
    assert "underpowered_warning" in summary
    assert summary["tool_efficiency"]["median_calls_used"] == 10.0


def test_aggregate_handles_an_empty_run():
    summary = aggregate([], {"rung": "B"})
    assert summary["episodes"] == 0
    assert summary["therapeutic_success_rate"] is None
