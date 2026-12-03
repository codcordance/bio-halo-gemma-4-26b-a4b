"""The manifest is the single source of truth, and it is immutable."""

from __future__ import annotations

import pytest

from biosynthleadenv.manifest import (
    FrozenDict,
    ManifestError,
    default_manifest,
    freeze,
    load_manifest,
    manifest_digest,
)
from biosynthleadenv.manifest.loader import DEFAULT_MANIFEST_PATH


def test_default_manifest_loads_and_validates():
    manifest = default_manifest()
    assert manifest["release"] == "v1"
    assert manifest["rung"] in {"A", "B", "B-prime", "C"}
    assert manifest["session"]["max_tool_calls"] >= 2


def test_manifest_is_deeply_immutable():
    manifest = default_manifest()
    with pytest.raises(TypeError):
        manifest["rung"] = "A"
    with pytest.raises(TypeError):
        manifest["checks"]["druglikeness"]["mw_min"] = 1.0
    with pytest.raises(TypeError):
        manifest.rung = "A"


def test_attribute_access_matches_item_access():
    manifest = default_manifest()
    assert manifest.session.max_tool_calls == manifest["session"]["max_tool_calls"]
    with pytest.raises(AttributeError):
        _ = manifest.not_a_field


def test_digest_is_stable_and_sensitive():
    manifest = default_manifest()
    assert manifest_digest(manifest) == manifest_digest(default_manifest())
    other = load_manifest(DEFAULT_MANIFEST_PATH, overlay={"rung": "C"})
    assert manifest_digest(other) != manifest_digest(manifest)


@pytest.mark.parametrize(
    ("overlay", "needle"),
    [
        ({"checks": {"druglikeness": {"mw_min": 900.0}}}, "mw_min"),
        ({"reward": {"sel_hi": -1.0}}, "sel_hi"),
        ({"reward": {"flux_ref": 0.0}}, "flux_ref"),
        ({"checks": {"min_pathway_length": 0}}, "min_pathway_length"),
        ({"generator": {"min_reference_solutions_per_task": 1}}, "one-solution needle"),
        ({"generator": {"max_ood_fraction": 0.0}}, "max_ood_fraction"),
        ({"response_shaping": {"emosaic_bands": {"tight": 0.9, "moderate": 0.5}}}, "tight"),
        ({"session": {"max_tool_calls": 1}}, "max_tool_calls"),
        ({"pharmacology": {"pki_clip": [9.0, 3.0]}}, "pki_clip"),
    ],
)
def test_semantic_validation_rejects_incoherent_manifests(overlay, needle):
    with pytest.raises(ManifestError) as error:
        load_manifest(DEFAULT_MANIFEST_PATH, overlay=overlay)
    assert needle in str(error.value)


def test_unknown_field_is_rejected():
    with pytest.raises(ManifestError):
        load_manifest(DEFAULT_MANIFEST_PATH, overlay={"not_a_section": {"x": 1}})


def test_freeze_round_trips_to_plain_data():
    frozen = freeze({"a": [1, {"b": 2}], "c": "d"})
    assert isinstance(frozen, FrozenDict)
    assert frozen.to_dict() == {"a": [1, {"b": 2}], "c": "d"}
    assert hash(frozen) == hash(freeze({"a": [1, {"b": 2}], "c": "d"}))


def test_reward_overlay_is_applied():
    manifest = load_manifest(DEFAULT_MANIFEST_PATH, overlay={"reward": {"w_sel": 9.0}})
    assert manifest["reward"]["w_sel"] == 9.0
    # Unrelated fields survive the merge.
    assert manifest["reward"]["n_min"] == default_manifest()["reward"]["n_min"]
